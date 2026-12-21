"""Stage 3 — 10 Hz vocal envelope loudness matching, PCM16 timeline mixing & -16 LUFS mastering."""

from __future__ import annotations

import array
import json
import math
import re
import shutil
import subprocess
import warnings
import wave
from pathlib import Path
from typing import Sequence

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    try:
        import audioop  # type: ignore
    except ImportError:
        audioop = None  # type: ignore

from dubsync.common.ffmpeg import run_ffmpeg
from dubsync.stage3_voice.timing import fast_wav_duration
from dubsync.types import AlignedClip, SpeechSegment

_EBUR128_I_RE = re.compile(r"\bI:\s*(-?\d+(?:\.\d+)?)\s*LUFS")

def _read_pcm16_stereo(
    wav_path: Path,
    *,
    sample_rate: int = 44100,
    ffmpeg_bin: str = "ffmpeg",
) -> bytes:
    """Read any audio clip as 44.1 kHz stereo PCM16 bytes (zero-copy for native WAV, 1-shot FFmpeg decode otherwise)."""
    try:
        with wave.open(str(wav_path), "rb") as wf:
            if wf.getsampwidth() == 2 and wf.getframerate() == sample_rate and wf.getnchannels() in (1, 2):
                raw = wf.readframes(wf.getnframes())
                if wf.getnchannels() == 1 and audioop is not None:
                    return audioop.tostereo(raw, 2, 1.0, 1.0)
                if wf.getnchannels() == 2:
                    return raw
    except Exception:
        pass
    res = subprocess.run(
        [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(wav_path),
            "-ar",
            str(sample_rate),
            "-ac",
            "2",
            "-f",
            "s16le",
            "-",
        ],
        capture_output=True,
        check=True,
    )
    return res.stdout


def _percentile_active_rms_db(
    bins_db: Sequence[float],
    *,
    active_floor_db: float = -48.0,
    pct: float = 0.75,
) -> float | None:
    """Return the `pct` percentile (default 75th) of active dBFS bins above `active_floor_db`."""
    active = sorted(float(v) for v in bins_db if float(v) > active_floor_db)
    if not active:
        return None
    idx = min(len(active) - 1, max(0, int(round((len(active) - 1) * pct))))
    return active[idx]


def _pcm16_stereo_10hz_rms_db(raw: bytes, *, sample_rate: int = 44100) -> list[float]:
    """Compute a 10 Hz (100 ms) RMS envelope in dBFS over stereo PCM16 bytes."""
    frame_bytes = 4  # stereo PCM16
    hop_frames = max(1, int(round(sample_rate * 0.1)))
    hop_bytes = hop_frames * frame_bytes
    if not raw:
        return []
    bins: list[float] = []
    if audioop is not None:
        for off in range(0, len(raw), hop_bytes):
            chunk = raw[off : off + hop_bytes]
            if len(chunk) < frame_bytes:
                continue
            r = float(audioop.rms(chunk, 2)) / 32768.0
            bins.append(max(-80.0, 20.0 * math.log10(r + 1e-12)))
    else:
        samps = array.array("h")
        samps.frombytes(raw)
        hop_samps = hop_frames * 2
        for off in range(0, len(samps), hop_samps):
            chunk = samps[off : off + hop_samps]
            if not chunk:
                continue
            r = math.sqrt(sum((v / 32768.0) ** 2 for v in chunk) / len(chunk))
            bins.append(max(-80.0, 20.0 * math.log10(r + 1e-12)))
    return bins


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
    ffmpeg_bin: str = "ffmpeg",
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
    use_env_match = bool(source_vocal_rms_10hz_db)

    loaded_clips: list[tuple[AlignedClip, bytes]] = []
    rms_by_spk: dict[str, list[float]] = {}
    for clip in clips:
        raw = _read_pcm16_stereo(clip.audio_path, sample_rate=sample_rate, ffmpeg_bin=ffmpeg_bin)
        if not raw:
            continue
        loaded_clips.append((clip, raw))
        if not use_env_match and clip.speaker_id and audioop is not None and len(raw) >= frame_bytes * 400:
            c_rms = float(audioop.rms(raw, 2))
            if c_rms > 120.0:
                rms_by_spk.setdefault(clip.speaker_id, []).append(c_rms)

    spk_gain: dict[str, float] = {}
    if not use_env_match and len(rms_by_spk) >= 2:
        spk_medians = {sid: sorted(vals)[len(vals) // 2] for sid, vals in rms_by_spk.items()}
        all_meds = sorted(spk_medians.values())
        target_rms = all_meds[len(all_meds) // 2]
        for sid, smed in spk_medians.items():
            if smed > 1e-3:
                # Clamp to [-3.1 dB, +3.5 dB] so natural emphasis/whisper offsets stay intact
                spk_gain[sid] = max(0.70, min(1.50, target_rms / smed))

    env_bins = [float(v) for v in source_vocal_rms_10hz_db] if use_env_match and source_vocal_rms_10hz_db is not None else []
    bg_bins = [float(v) for v in bg_rms_10hz_db] if bg_rms_10hz_db is not None else []
    for clip, raw in loaded_clips:
        if use_env_match and env_bins:
            i0 = max(0, min(len(env_bins) - 1, int(math.floor(clip.start_s * 10.0))))
            i1 = max(i0 + 1, min(len(env_bins), int(math.ceil(clip.end_s * 10.0))))
            orig_db = _percentile_active_rms_db(env_bins[i0:i1], active_floor_db=-48.0, pct=0.75)
            dub_db = _percentile_active_rms_db(
                _pcm16_stereo_10hz_rms_db(raw, sample_rate=sample_rate),
                active_floor_db=-48.0,
                pct=0.75,
            )
            if orig_db is not None and dub_db is not None:
                target_db = orig_db
                if bg_bins:
                    b0 = max(0, min(len(bg_bins) - 1, int(math.floor(clip.start_s * 10.0))))
                    b1 = max(b0 + 1, min(len(bg_bins), int(math.ceil(clip.end_s * 10.0))))
                    local_bg_db = _percentile_active_rms_db(bg_bins[b0:b1], active_floor_db=-55.0, pct=0.75)
                    # Keep audible speakers clearly intelligible (+3 dB) above loud background music/SFX
                    if local_bg_db is not None and orig_db >= local_bg_db - 2.0:
                        target_db = max(target_db, local_bg_db + 3.0)
                delta_db = target_db - dub_db
                if delta_db > 0.0:
                    applied_db = min(10.0, delta_db)
                else:
                    applied_db = max(-6.0, 0.85 * delta_db)
                raw = _apply_gain_peak_safe_pcm16(raw, applied_db, peak_ceiling=0.891)
        else:
            g_spk = spk_gain.get(clip.speaker_id, 1.0)
            if abs(g_spk - 1.0) > 0.03 and audioop is not None:
                raw = audioop.mul(raw, 2, g_spk)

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
        if keep_frames <= 0:
            continue

        seg_bytes = raw[: keep_frames * frame_bytes]
        if apply_fade:
            fade_d = min(0.03, slot_dur * 0.25)
            fade_frames = min(keep_frames, max(1, int(round(fade_d * sample_rate))))
            arr = array.array("h")
            arr.frombytes(seg_bytes)
            base_idx = (keep_frames - fade_frames) * 2
            denom = float(max(1, fade_frames))
            for i in range(fade_frames):
                gain = (fade_frames - 1 - i) / denom
                p = base_idx + i * 2
                arr[p] = int(round(arr[p] * gain))
                arr[p + 1] = int(round(arr[p + 1] * gain))
            seg_bytes = arr.tobytes()

        off = start_frame * frame_bytes
        end_off = off + len(seg_bytes)
        if audioop is not None:
            buf[off:end_off] = audioop.add(bytes(buf[off:end_off]), seg_bytes, 2)
        else:
            existing = array.array("h"); existing.frombytes(bytes(buf[off:end_off]))
            incoming = array.array("h"); incoming.frombytes(seg_bytes)
            for k in range(len(incoming)):
                v = existing[k] + incoming[k]
                existing[k] = 32767 if v > 32767 else (-32768 if v < -32768 else v)
            buf[off:end_off] = existing.tobytes()

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(buf)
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
    try:
        return float(matches[-1])
    except ValueError:
        return None


def assemble_timeline_and_mix(
    clips: Sequence[AlignedClip],
    *,
    total_duration_s: float,
    output_wav: Path,
    dry_vocals_out: Path | None = None,
    bg_stem_wav: Path | None = None,
    mix_room_tone: bool = True,
    target_lufs: float = -16.0,
    bg_gain_db: float = -2.0,
    normalize_loudness: bool = True,
    source_vocal_rms_10hz_db: Sequence[float] | None = None,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Place aligned speech clips on the master timeline, normalize to -16 LUFS, and mix room tone.

    When `source_vocal_rms_10hz_db` is supplied, dubbed vocals are envelope-matched to the
    original Pass-3 clean vocals on the exact original dBFS scale, summed with `bg_stem_wav` at
    `0.0 dB` (preserving original vocal-to-background ratio), and mastered with one gentle
    combined EBU R128 pass (`[-12, +12] dB`, `alimiter=limit=0.95:level=disabled`) mirrored onto
    `dry_vocals_out`. When `None`, preserves the legacy independent-vocal normalization path.
    """
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    if dry_vocals_out is not None:
        dry_vocals_out.parent.mkdir(parents=True, exist_ok=True)
    duration = max(0.5, total_duration_s)

    vocals_track_wav = (
        dry_vocals_out
        if dry_vocals_out is not None
        else output_wav.with_name(f"{output_wav.stem}_vocals_norm.wav")
    )
    has_bg = bool(mix_room_tone and bg_stem_wav and bg_stem_wav.exists())
    use_env_match = bool(source_vocal_rms_10hz_db)

    if not clips:
        # Generate silent stereo track if no speech clips exist
        run_ffmpeg(
            [
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=44100:cl=stereo",
                "-t",
                f"{duration:.3f}",
                "-c:a",
                "pcm_s16le",
                str(vocals_track_wav),
            ],
            ffmpeg_bin=ffmpeg_bin,
        )
    else:
        raw_mix_wav = output_wav.with_name(f"{output_wav.stem}_raw_timeline.wav")
        bg_rms_10hz: list[float] | None = None
        if use_env_match and has_bg and bg_stem_wav is not None:
            try:
                bg_raw = _read_pcm16_stereo(bg_stem_wav, sample_rate=44100, ffmpeg_bin=ffmpeg_bin)
                bg_rms_10hz = _pcm16_stereo_10hz_rms_db(bg_raw, sample_rate=44100)
            except Exception:
                bg_rms_10hz = None
        _fast_mix_pcm_timeline(
            clips,
            total_duration_s=duration,
            output_wav=raw_mix_wav,
            sample_rate=44100,
            source_vocal_rms_10hz_db=source_vocal_rms_10hz_db,
            bg_rms_10hz_db=bg_rms_10hz,
            ffmpeg_bin=ffmpeg_bin,
        )

        try:
            if use_env_match:
                if has_bg:
                    premaster_wav = output_wav.with_name(f"{output_wav.stem}_premaster.wav")
                    try:
                        # Mix envelope-matched vocals + bg_stem at 0.0 dB (exact original dBFS balance)
                        run_ffmpeg(
                            [
                                "-i", str(raw_mix_wav), "-i", str(bg_stem_wav),
                                "-filter_complex",
                                "[0:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo[vox];"
                                "[1:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo[bg];"
                                "[vox][bg]amix=inputs=2:duration=first:normalize=0[pre]",
                                "-map", "[pre]", "-t", f"{duration:.3f}",
                                "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le",
                                str(premaster_wav),
                            ],
                            ffmpeg_bin=ffmpeg_bin,
                        )
                        master_gain_db = 0.0
                        if normalize_loudness:
                            measured_lufs = _measure_integrated_lufs(premaster_wav, ffmpeg_bin=ffmpeg_bin)
                            if measured_lufs is not None and measured_lufs > -65.0:
                                master_gain_db = max(-12.0, min(12.0, float(target_lufs) - measured_lufs))
                        master_af = f"volume={master_gain_db:+.2f}dB,alimiter=limit=0.95:level=disabled"
                        if dry_vocals_out is not None:
                            run_ffmpeg(
                                [
                                    "-i", str(premaster_wav), "-i", str(raw_mix_wav),
                                    "-filter_complex",
                                    f"[0:a]{master_af}[mix];[1:a]{master_af}[dry]",
                                    "-map", "[mix]", "-t", f"{duration:.3f}", "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le", str(output_wav),
                                    "-map", "[dry]", "-t", f"{duration:.3f}", "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le", str(vocals_track_wav),
                                ],
                                ffmpeg_bin=ffmpeg_bin,
                            )
                        else:
                            run_ffmpeg(
                                [
                                    "-i", str(premaster_wav), "-af", master_af,
                                    "-t", f"{duration:.3f}", "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le", str(output_wav),
                                ],
                                ffmpeg_bin=ffmpeg_bin,
                            )
                        return output_wav
                    finally:
                        premaster_wav.unlink(missing_ok=True)
                else:
                    master_gain_db = 0.0
                    if normalize_loudness:
                        measured_lufs = _measure_integrated_lufs(raw_mix_wav, ffmpeg_bin=ffmpeg_bin)
                        if measured_lufs is not None and measured_lufs > -65.0:
                            master_gain_db = max(-12.0, min(12.0, float(target_lufs) - measured_lufs))
                    master_af = f"volume={master_gain_db:+.2f}dB,alimiter=limit=0.95:level=disabled"
                    run_ffmpeg(
                        [
                            "-i", str(raw_mix_wav), "-af", master_af,
                            "-t", f"{duration:.3f}", "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le", str(vocals_track_wav),
                        ],
                        ffmpeg_bin=ffmpeg_bin,
                    )
                    if dry_vocals_out is not None and vocals_track_wav.resolve() != output_wav.resolve():
                        shutil.copy2(vocals_track_wav, output_wav)
                    elif dry_vocals_out is None:
                        vocals_track_wav.replace(output_wav)
                    return output_wav

            if not normalize_loudness:
                if not has_bg:
                    raw_mix_wav.replace(vocals_track_wav)
                    if dry_vocals_out is not None and vocals_track_wav.resolve() != output_wav.resolve():
                        shutil.copy2(vocals_track_wav, output_wav)
                    elif dry_vocals_out is None:
                        vocals_track_wav.replace(output_wav)
                    return output_wav
                raw_mix_wav.replace(vocals_track_wav)
            else:
                measured_lufs = _measure_integrated_lufs(raw_mix_wav, ffmpeg_bin=ffmpeg_bin)
                gain_db = 0.0
                if measured_lufs is not None and measured_lufs > -65.0:
                    gain_db = max(-18.0, min(18.0, float(target_lufs) - measured_lufs))
                # `level=disabled` disables FFmpeg alimiter auto-makeup gain (`1/limit = +1.5 dB`),
                # preserving true -1.5 dBFS headroom and stopping BG transients from dimming speakers.
                norm_af = f"volume={gain_db:+.2f}dB,alimiter=limit=0.841:level=disabled"
                bg_af = f"volume={bg_gain_db:.1f}dB,alimiter=limit=0.50:level=disabled"
                if has_bg and dry_vocals_out is not None:
                    filter_complex = (
                        f"[0:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
                        f"{norm_af},asplit=2[dry][vox];"
                        f"[1:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
                        f"{bg_af}[bg];"
                        f"[vox][bg]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95:level=disabled[mix]"
                    )
                    run_ffmpeg(
                        [
                            "-i", str(raw_mix_wav), "-i", str(bg_stem_wav),
                            "-filter_complex", filter_complex,
                            "-map", "[dry]", "-t", f"{duration:.3f}", "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le", str(vocals_track_wav),
                            "-map", "[mix]", "-t", f"{duration:.3f}", "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le", str(output_wav),
                        ],
                        ffmpeg_bin=ffmpeg_bin,
                    )
                    return output_wav
                if has_bg and dry_vocals_out is None:
                    filter_complex = (
                        f"[0:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
                        f"{norm_af}[vox];"
                        f"[1:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
                        f"{bg_af}[bg];"
                        f"[vox][bg]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95:level=disabled[mix]"
                    )
                    run_ffmpeg(
                        [
                            "-i", str(raw_mix_wav), "-i", str(bg_stem_wav),
                            "-filter_complex", filter_complex,
                            "-map", "[mix]", "-t", f"{duration:.3f}", "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le", str(output_wav),
                        ],
                        ffmpeg_bin=ffmpeg_bin,
                    )
                    return output_wav
                run_ffmpeg(
                    [
                        "-i", str(raw_mix_wav), "-af", norm_af,
                        "-t", f"{duration:.3f}", "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le", str(vocals_track_wav),
                    ],
                    ffmpeg_bin=ffmpeg_bin,
                )
        finally:
            raw_mix_wav.unlink(missing_ok=True)

    if has_bg:
        # Mix normalized dubbed vocals with independently limited Music+SFX / ambience stem
        filter_complex = (
            f"[0:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo[vox];"
            f"[1:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
            f"volume={bg_gain_db:.1f}dB,alimiter=limit=0.50:level=disabled[bg];"
            f"[vox][bg]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95:level=disabled[mix]"
        )
        run_ffmpeg(
            [
                "-i",
                str(vocals_track_wav),
                "-i",
                str(bg_stem_wav),
                "-filter_complex",
                filter_complex,
                "-map",
                "[mix]",
                "-t",
                f"{duration:.3f}",
                "-ar",
                "44100",
                "-ac",
                "2",
                "-c:a",
                "pcm_s16le",
                str(output_wav),
            ],
            ffmpeg_bin=ffmpeg_bin,
        )
        if dry_vocals_out is None:
            vocals_track_wav.unlink(missing_ok=True)
    else:
        if dry_vocals_out is not None:
            if vocals_track_wav.resolve() != output_wav.resolve():
                shutil.copy2(vocals_track_wav, output_wav)
        else:
            vocals_track_wav.replace(output_wav)

    return output_wav


ISO639_1_TO_2: dict[str, str] = {
    "en": "eng",
    "es": "spa",
    "fr": "fra",
    "de": "deu",
    "it": "ita",
    "pt": "por",
    "ja": "jpn",
    "ko": "kor",
    "zh": "zho",
    "ru": "rus",
    "ar": "ara",
    "hi": "hin",
    "nl": "nld",
    "pl": "pol",
    "sv": "swe",
    "tr": "tur",
}


def isolate_speaker_audio_track(
    speaker_id: str,
    aligned_clips: Sequence[AlignedClip],
    segments: Sequence[SpeechSegment],
    *,
    total_duration_s: float,
    output_wav: Path,
    target_lufs: float = -16.0,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Assemble a DRY dubbed vocal track containing ONLY `speaker_id`'s aligned clips.

    Skips broadcast loudnorm (HuBERT performs per-utterance mean-variance normalization),
    making per-speaker dry isolation ~100x faster (~0.09s for 140s).
    """
    allowed_indices = {seg.index for seg in segments if seg.speaker_id == speaker_id}
    speaker_clips = [clip for clip in aligned_clips if clip.index in allowed_indices]
    return assemble_timeline_and_mix(
        speaker_clips,
        total_duration_s=total_duration_s,
        output_wav=output_wav,
        bg_stem_wav=None,
        mix_room_tone=False,
        target_lufs=target_lufs,
        normalize_loudness=False,
        ffmpeg_bin=ffmpeg_bin,
    )

