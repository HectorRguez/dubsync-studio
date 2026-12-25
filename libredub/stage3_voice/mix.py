"""Stage 3 — 10 Hz vocal envelope loudness matching, PCM16 timeline mixing & -16 LUFS mastering."""

from __future__ import annotations

import array
import math
import re
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Sequence

from libredub.common.ffmpeg import run_ffmpeg
from libredub.common.pcm import active_rms_db, audioop, fade_out, window_rms, write_pcm16
from libredub.types import AlignedClip

_EBUR128_I_RE = re.compile(r"\bI:\s*(-?\d+(?:\.\d+)?)\s*LUFS")


def _read_pcm16_stereo(wav_path: Path) -> bytes:
    """Read a 44.1 kHz stereo PCM16 WAV, the only format the pipeline writes."""
    with wave.open(str(wav_path), "rb") as wf:
        if (wf.getnchannels(), wf.getsampwidth(), wf.getframerate()) != (2, 2, 44100):
            raise ValueError(f"Not a 44.1 kHz stereo PCM16 WAV: {wav_path}")
        return wf.readframes(wf.getnframes())


def _pcm16_stereo_10hz_rms_db(raw: bytes, *, sample_rate: int = 44100) -> list[float]:
    hop_bytes = max(1, int(round(sample_rate * 0.1))) * 4  # stereo PCM16
    return [max(-80.0, 20.0 * math.log10(r + 1e-12)) for r in window_rms(raw, hop_bytes)]


def _apply_gain_peak_safe_pcm16(
    raw: bytes,
    gain_db: float,
    *,
    peak_ceiling: float = 0.891,  # -1.0 dBFS
) -> bytes:
    """Apply `gain_db` to stereo PCM16 bytes with smooth soft-knee peak protection below `-1.0 dBFS`."""
    if abs(gain_db) < 0.05 or not raw:
        return raw
    gain = 10.0 ** (gain_db / 20.0)
    ceiling_int = peak_ceiling * 32767.0
    if audioop is not None:
        peak_int = float(audioop.max(raw, 2))
        if peak_int * gain <= ceiling_int:
            return audioop.mul(raw, 2, gain)
    samps = array.array("h")
    samps.frombytes(raw)
    knee = peak_ceiling * 0.94  # ~-1.5 dBFS soft-knee start
    headroom = max(1e-4, peak_ceiling - knee)
    out = array.array("h", [0]) * len(samps)
    for i, s in enumerate(samps):
        x = (s / 32768.0) * gain
        ax = abs(x)
        if ax > knee:
            ax = knee + headroom * math.tanh((ax - knee) / headroom)
            x = ax if x >= 0.0 else -ax
        v = int(round(x * 32767.0))
        out[i] = 32767 if v > 32767 else (-32768 if v < -32768 else v)
    return out.tobytes()


def _fast_mix_pcm_timeline(
    clips: Sequence[AlignedClip],
    *,
    total_duration_s: float,
    output_wav: Path,
    sample_rate: int = 44100,
    source_vocal_rms_10hz_db: Sequence[float] | None = None,
    bg_rms_10hz_db: Sequence[float] | None = None,
) -> Path:
    """Single C-speed PCM16 stereo timeline mixer (~0.09s for 140s).

    When `source_vocal_rms_10hz_db` (10 Hz RMS envelope of Stage 1 denoised original vocals) is
    provided, each dubbed clip's 75th-percentile active RMS is matched to its original window's
    75th-percentile active RMS (`[-6.0, +10.0] dB`, gently damped `0.85x` for quieter speakers,
    peak-protected below `-1.0 dBFS`). When `bg_rms_10hz_db` is also provided, a local
    vocal-over-BG intelligibility floor (`local_bg_db + 3.0 dB`) prevents softer speakers from
    being buried under loud music/SFX stems.
    """
    total_frames = max(1, int(round(total_duration_s * sample_rate)))
    frame_bytes = 4  # stereo PCM16
    buf = bytearray(total_frames * frame_bytes)
    env_bins = [float(v) for v in source_vocal_rms_10hz_db or ()]
    bg_bins = [float(v) for v in bg_rms_10hz_db or ()]
    for clip in clips:
        raw = _read_pcm16_stereo(clip.audio_path)
        if env_bins:
            orig_db = active_rms_db(env_bins, clip.start_s, clip.end_s)
            dub_bins = _pcm16_stereo_10hz_rms_db(raw, sample_rate=sample_rate)
            dub_db = active_rms_db(dub_bins, 0.0, len(dub_bins) / 10.0)
            if orig_db is not None and dub_db is not None:
                target_db = orig_db
                if bg_bins:
                    local_bg_db = active_rms_db(bg_bins, clip.start_s, clip.end_s, floor_db=-55.0)
                    # Keep audible speakers clearly intelligible (+3 dB) above loud background music/SFX
                    if local_bg_db is not None and orig_db >= local_bg_db - 2.0:
                        target_db = max(target_db, local_bg_db + 3.0)
                delta_db = target_db - dub_db
                if delta_db > 0.0:
                    applied_db = min(10.0, delta_db)
                else:
                    applied_db = max(-6.0, 0.85 * delta_db)
                raw = _apply_gain_peak_safe_pcm16(raw, applied_db, peak_ceiling=0.891)

        clip_frames = len(raw) // frame_bytes
        if clip_frames <= 0:
            continue

        start_frame = max(0, int(round(clip.start_s * sample_rate)))
        if start_frame >= total_frames:
            continue

        slot_dur = clip.end_s - clip.start_s
        clip_dur = clip_frames / float(sample_rate)
        keep_frames = clip_frames
        apply_fade = False
        if slot_dur >= 0.05 and clip_dur > slot_dur + 0.025:
            keep_frames = max(1, min(clip_frames, int(round(slot_dur * sample_rate))))
            apply_fade = True

        keep_frames = min(keep_frames, total_frames - start_frame)
        seg_bytes = raw[: keep_frames * frame_bytes]
        if apply_fade:
            fade_d = min(0.03, slot_dur * 0.25)
            fade_frames = min(keep_frames, max(1, int(round(fade_d * sample_rate))))
            arr = array.array("h")
            arr.frombytes(seg_bytes)
            fade_out(arr, 2, fade_frames)
            seg_bytes = arr.tobytes()

        off = start_frame * frame_bytes
        end_off = off + len(seg_bytes)
        if audioop is not None:
            buf[off:end_off] = audioop.add(bytes(buf[off:end_off]), seg_bytes, 2)
        else:
            existing = array.array("h", bytes(buf[off:end_off]))
            incoming = array.array("h", seg_bytes)
            for k in range(len(incoming)):
                v = existing[k] + incoming[k]
                existing[k] = 32767 if v > 32767 else (-32768 if v < -32768 else v)
            buf[off:end_off] = existing.tobytes()

    write_pcm16(output_wav, buf, channels=2, sample_rate=sample_rate)
    return output_wav


def _measure_integrated_lufs(wav_path: Path, ffmpeg_bin: str = "ffmpeg") -> float | None:
    """Fast EBU R128 integrated loudness measurement (~0.65s for 140s stereo vs ~8.3s loudnorm)."""
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-nostats",
        "-i",
        str(wav_path),
        "-af",
        "ebur128=framelog=quiet",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return None
    matches = _EBUR128_I_RE.findall(proc.stderr)
    if not matches:
        return None
    return float(matches[-1])


def assemble_timeline_and_mix(
    clips: Sequence[AlignedClip],
    *,
    total_duration_s: float,
    output_wav: Path,
    dry_vocals_out: Path,
    bg_stem_wav: Path | None = None,
    target_lufs: float = -16.0,
    normalize_loudness: bool = True,
    source_vocal_rms_10hz_db: Sequence[float] | None = None,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Place the clips on the timeline, add the background stem, and master to `target_lufs`.

    1. Each clip is matched to the loudness of the original line it replaces (`source_vocal_rms_10hz_db`),
       with a local floor that keeps it intelligible over the background (`_fast_mix_pcm_timeline`).
    2. The background is added at 0 dB, so the original vocal-to-background balance is preserved.
    3. One gain (`[-12, +12] dB`) and limiter masters the mix; the dry vocals get the same gain.
    """
    duration = max(0.5, total_duration_s)
    has_bg = bool(bg_stem_wav and bg_stem_wav.exists())
    raw_vocals = output_wav.with_name(f"{output_wav.stem}_raw_timeline.wav")
    premaster = output_wav.with_name(f"{output_wav.stem}_premaster.wav")
    pcm_out = ["-t", f"{duration:.3f}", "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le"]
    dry_vocals_out.parent.mkdir(parents=True, exist_ok=True)

    try:
        bg_rms = None
        if has_bg and source_vocal_rms_10hz_db:
            bg_rms = _pcm16_stereo_10hz_rms_db(_read_pcm16_stereo(bg_stem_wav))
        _fast_mix_pcm_timeline(
            clips,
            total_duration_s=duration,
            output_wav=raw_vocals,
            source_vocal_rms_10hz_db=source_vocal_rms_10hz_db,
            bg_rms_10hz_db=bg_rms,
        )
        if has_bg:
            fmt = "aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo"
            run_ffmpeg(
                [
                    "-i", str(raw_vocals), "-i", str(bg_stem_wav),
                    "-filter_complex",
                    f"[0:a]{fmt}[vox];[1:a]{fmt}[bg];[vox][bg]amix=inputs=2:duration=first:normalize=0[pre]",
                    "-map", "[pre]", *pcm_out, str(premaster),
                ],
                ffmpeg_bin=ffmpeg_bin,
            )
        mix_in = premaster if has_bg else raw_vocals

        gain_db = 0.0
        if normalize_loudness:
            lufs = _measure_integrated_lufs(mix_in, ffmpeg_bin=ffmpeg_bin)
            if lufs is not None and lufs > -65.0:
                gain_db = max(-12.0, min(12.0, float(target_lufs) - lufs))
        master_af = f"volume={gain_db:+.2f}dB,alimiter=limit=0.95:level=disabled"
        if has_bg:
            run_ffmpeg(
                [
                    "-i", str(mix_in), "-i", str(raw_vocals),
                    "-filter_complex", f"[0:a]{master_af}[mix];[1:a]{master_af}[dry]",
                    "-map", "[mix]", *pcm_out, str(output_wav),
                    "-map", "[dry]", *pcm_out, str(dry_vocals_out),
                ],
                ffmpeg_bin=ffmpeg_bin,
            )
        else:
            run_ffmpeg(["-i", str(mix_in), "-af", master_af, *pcm_out, str(dry_vocals_out)], ffmpeg_bin=ffmpeg_bin)
            shutil.copy2(dry_vocals_out, output_wav)
    finally:
        raw_vocals.unlink(missing_ok=True)
        premaster.unlink(missing_ok=True)
    return output_wav


def isolate_speaker_audio_track(
    speaker_id: str,
    aligned_clips: Sequence[AlignedClip],
    *,
    total_duration_s: float,
    output_wav: Path,
) -> Path:
    """Write a dry timeline holding only `speaker_id`'s clips (lip-sync input and NLE stem).

    No loudness pass: HuBERT normalizes each utterance itself.
    """
    return _fast_mix_pcm_timeline(
        [clip for clip in aligned_clips if clip.speaker_id == speaker_id],
        total_duration_s=max(0.5, total_duration_s),
        output_wav=output_wav,
    )
