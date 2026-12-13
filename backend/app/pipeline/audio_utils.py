"""Pure FFmpeg/ffprobe and timing utilities for pause-aligned dubbing and studio mastering."""

from __future__ import annotations

import array
import json
import math
import re
import shutil
import subprocess
import warnings
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    try:
        import audioop  # type: ignore
    except ImportError:
        audioop = None  # type: ignore

from app.schemas import SpeechSegment, WordTimestamp


@dataclass(frozen=True)
class AlignedClip:
    """A synthesized segment audio file aligned to its exact timeline position."""

    index: int
    start_s: float
    end_s: float
    audio_path: Path
    applied_atempo: float = 1.0
    speaker_id: str = ""


def run_ffmpeg(args: list[str], ffmpeg_bin: str = "ffmpeg") -> subprocess.CompletedProcess[str]:
    cmd = [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error", *args]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg failed ({result.returncode}): {result.stderr.strip()}")
    return result


def probe_media_duration(media_path: Path, ffprobe_bin: str = "ffprobe") -> float:
    """Return duration in seconds using ffprobe."""
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(media_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {media_path}: {result.stderr.strip()}")
    data = json.loads(result.stdout)
    duration_str = data.get("format", {}).get("duration")
    if duration_str is None:
        raise RuntimeError(f"Could not determine duration for {media_path}")
    return max(0.0, float(duration_str))


def extract_audio_wav(
    video_path: Path,
    output_wav: Path,
    *,
    sample_rate: int = 44100,
    channels: int = 2,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Extract uncompressed PCM WAV from source video."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-i",
            str(video_path),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            str(channels),
            str(output_wav),
        ],
        ffmpeg_bin=ffmpeg_bin,
    )
    return output_wav


def split_words_on_pauses(
    words: Sequence[WordTimestamp],
    *,
    pause_threshold_s: float = 0.35,
    max_segment_duration_s: float = 12.0,
    min_words_before_punctuation_split: int = 3,
) -> list[SpeechSegment]:
    """Group word-level timestamps into pause-delimited clauses.

    Splitting on real acoustic speech pauses (>= 0.35s by default) prevents TTS from
    collapsing mid-sentence pauses into giant dead-air gaps when aligned back to video.
    """
    if not words:
        return []

    ordered = sorted(words, key=lambda w: (w.start, w.end))
    segments: list[SpeechSegment] = []
    current: list[WordTimestamp] = [ordered[0]]

    for prev_word, next_word in zip(ordered, ordered[1:]):
        gap = next_word.start - prev_word.end
        seg_duration = next_word.end - current[0].start
        prev_ends_sentence = prev_word.word.rstrip().endswith((".", "!", "?"))

        should_split = (
            gap >= pause_threshold_s
            or seg_duration > max_segment_duration_s
            or (
                prev_ends_sentence
                and len(current) >= min_words_before_punctuation_split
                and gap >= min(0.20, pause_threshold_s * 0.6)
            )
        )

        if should_split:
            segments.append(_build_segment(len(segments), current))
            current = [next_word]
        else:
            current.append(next_word)

    if current:
        segments.append(_build_segment(len(segments), current))

    return segments


def _build_segment(index: int, words: list[WordTimestamp]) -> SpeechSegment:
    text = " ".join(w.word.strip() for w in words if w.word.strip()).strip()
    return SpeechSegment(
        index=index,
        start=round(words[0].start, 3),
        end=round(max(words[-1].end, words[0].start + 0.05), 3),
        text=text,
        words=list(words),
    )


def compute_bounded_atempo(
    actual_duration_s: float,
    target_duration_s: float,
    *,
    min_ratio: float = 0.88,
    max_ratio: float = 1.18,
    deadband: float = 0.02,
) -> float:
    """Compute gentle bidirectional bounded atempo factor to align speech to original window.

    In FFmpeg, `atempo > 1.0` speeds up audio (shortens duration), while `atempo < 1.0`
    slows it down. Clamping to [0.88, 1.18] preserves natural vocal cadence without
    chipmunk or sluggish artifacts while preventing mid-sentence dead air.
    """
    if actual_duration_s <= 0.0 or target_duration_s <= 0.0:
        return 1.0
    if min_ratio > max_ratio:
        raise ValueError(f"min_ratio ({min_ratio}) must be <= max_ratio ({max_ratio})")

    raw_ratio = actual_duration_s / target_duration_s
    if abs(raw_ratio - 1.0) <= deadband:
        return 1.0

    clamped = max(min_ratio, min(max_ratio, raw_ratio))
    return round(clamped, 4)


def build_atempo_filter_chain(ratio: float) -> str:
    """Convert any positive tempo ratio into a valid chained FFmpeg atempo filter string."""
    if ratio <= 0.0:
        raise ValueError(f"atempo ratio must be > 0, got {ratio}")
    if math.isclose(ratio, 1.0, abs_tol=1e-3):
        return "anull"

    factors: list[float] = []
    remaining = ratio
    while remaining > 2.0:
        factors.append(2.0)
        remaining /= 2.0
    while remaining < 0.5:
        factors.append(0.5)
        remaining /= 0.5
    factors.append(remaining)
    return ",".join(f"atempo={f:.4f}" for f in factors)


def fast_wav_duration(wav_path: Path) -> float | None:
    """Fast stdlib WAV duration reader (0 subprocesses; returns None for non-WAV files)."""
    try:
        with wave.open(str(wav_path), "rb") as wf:
            rate = wf.getframerate()
            if rate > 0:
                return wf.getnframes() / float(rate)
    except Exception:
        return None
    return None


def _strip_runaway_silence_tail(
    wav_path: Path,
    *,
    max_gap_s: float = 1.5,
    silence_db: float = -48.0,
    tail_pad_s: float = 0.06,
) -> bool:
    """Cut off runaway dead-silence voids followed by EOS clicks/hallucinations in raw TTS WAVs.

    Returns True if the file was truncated cleanly.
    """
    try:
        with wave.open(str(wav_path), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            if sw != 2 or sr <= 0 or n_frames <= 0:
                return False
            raw = wf.readframes(n_frames)
    except Exception:
        return False

    win_frames = max(1, int(sr * 0.05))  # 50ms windows
    thresh_rms = 10.0 ** (silence_db / 20.0)
    bytes_per_win = win_frames * ch * 2
    n_wins = (len(raw) + bytes_per_win - 1) // bytes_per_win

    is_loud: list[bool] = []
    if audioop is not None:
        thresh_int = thresh_rms * 32768.0
        for wi in range(n_wins):
            chunk_b = raw[wi * bytes_per_win : (wi + 1) * bytes_per_win]
            if not chunk_b:
                is_loud.append(False)
            else:
                is_loud.append(audioop.rms(chunk_b, 2) >= thresh_int)
    else:
        samples = array.array("h")
        samples.frombytes(raw)
        step = win_frames * ch
        for wi in range(n_wins):
            chunk = samples[wi * step : (wi + 1) * step]
            if not chunk:
                is_loud.append(False)
                continue
            acc = 0.0
            for v in chunk:
                fv = v / 32768.0
                acc += fv * fv
            rms = math.sqrt(acc / len(chunk))
            is_loud.append(rms >= thresh_rms)

    first_loud = next((i for i, flag in enumerate(is_loud) if flag), None)
    if first_loud is None:
        return False

    gap_wins = max(1, int(round(max_gap_s / 0.05)))
    min_speech_wins = max(1, int(round(0.15 / 0.05)))
    quiet_run = 0
    cut_win: int | None = None
    for wi in range(first_loud + min_speech_wins, n_wins):
        if is_loud[wi]:
            quiet_run = 0
        else:
            quiet_run += 1
            if quiet_run >= gap_wins:
                void_start_win = wi - quiet_run + 1
                # Count how much loud audio remains after the void; if tiny click/hallucination
                # or void itself is massive (>= 3.0s), cut cleanly at void_start_win.
                rem_loud = sum(1 for x in is_loud[wi + 1 :] if x)
                rem_total = n_wins - void_start_win
                if rem_loud <= 10 or rem_total >= int(round(3.0 / 0.05)):
                    cut_win = void_start_win
                    break

    if cut_win is None:
        return False

    cut_frames = min(n_frames, int(round((cut_win * 0.05 + tail_pad_s) * sr)))
    if cut_frames <= 0 or cut_frames >= n_frames:
        return False

    trimmed = array.array("h")
    trimmed.frombytes(raw[: cut_frames * ch * 2])
    # 15ms linear fade-out at the truncation boundary to prevent clicks
    fade_frames = min(cut_frames, int(sr * 0.015))
    for i in range(fade_frames):
        gain = (fade_frames - 1 - i) / float(max(1, fade_frames))
        base = (cut_frames - fade_frames + i) * ch
        for c in range(ch):
            trimmed[base + c] = int(round(trimmed[base + c] * gain))

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(ch)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(trimmed.tobytes())
    return True


def _compress_internal_pauses_wav(
    wav_path: Path,
    *,
    max_pause_s: float = 0.14,
    silence_db: float = -38.0,
) -> bool:
    """Squeeze unnaturally long internal pauses inside an overlong TTS clause down to `max_pause_s`."""
    try:
        with wave.open(str(wav_path), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            if sw != 2 or sr <= 0 or n_frames <= 0:
                return False
            raw = wf.readframes(n_frames)
    except Exception:
        return False

    win_ms = 0.02  # 20ms windows for crisp consonant preservation
    win_frames = max(1, int(sr * win_ms))
    bytes_per_win = win_frames * ch * 2
    n_wins = (len(raw) + bytes_per_win - 1) // bytes_per_win
    thresh_rms = 10.0 ** (silence_db / 20.0)

    is_loud: list[bool] = []
    if audioop is not None:
        thresh_int = thresh_rms * 32768.0
        for wi in range(n_wins):
            chunk_b = raw[wi * bytes_per_win : (wi + 1) * bytes_per_win]
            if not chunk_b:
                is_loud.append(False)
            else:
                is_loud.append(audioop.rms(chunk_b, 2) >= thresh_int)
    else:
        samples = array.array("h")
        samples.frombytes(raw)
        step = win_frames * ch
        for wi in range(n_wins):
            chunk = samples[wi * step : (wi + 1) * step]
            if not chunk:
                is_loud.append(False)
                continue
            acc = 0.0
            for v in chunk:
                fv = v / 32768.0
                acc += fv * fv
            is_loud.append(math.sqrt(acc / len(chunk)) >= thresh_rms)

    keep_pause_wins = max(2, int(round(max_pause_s / win_ms)))
    out_bytes = bytearray()
    changed = False
    wi = 0
    while wi < n_wins:
        if is_loud[wi]:
            out_bytes.extend(raw[wi * bytes_per_win : (wi + 1) * bytes_per_win])
            wi += 1
        else:
            j = wi
            while j < n_wins and not is_loud[j]:
                j += 1
            run_len = j - wi
            if run_len > keep_pause_wins:
                changed = True
                half_a = keep_pause_wins // 2
                half_b = keep_pause_wins - half_a
                out_bytes.extend(raw[wi * bytes_per_win : (wi + half_a) * bytes_per_win])
                out_bytes.extend(raw[(j - half_b) * bytes_per_win : j * bytes_per_win])
            else:
                out_bytes.extend(raw[wi * bytes_per_win : j * bytes_per_win])
            wi = j

    if not changed or len(out_bytes) < int(sr * 0.08 * ch * 2):
        return False

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(ch)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(out_bytes)
    return True


def trim_tts_silence(
    input_wav: Path,
    output_wav: Path,
    *,
    threshold_db: float = -42.0,
    min_silence_s: float = 0.03,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Trim leading/trailing silence and strip runaway dead-silence voids from raw TTS output."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    af = (
        f"silenceremove=start_periods=1:start_duration={min_silence_s}:"
        f"start_threshold={threshold_db}dB,"
        f"areverse,"
        f"silenceremove=start_periods=1:start_duration={min_silence_s}:"
        f"start_threshold={threshold_db}dB,"
        f"areverse"
    )
    run_ffmpeg(
        [
            "-i",
            str(input_wav),
            "-af",
            af,
            "-ar",
            "44100",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(output_wav),
        ],
        ffmpeg_bin=ffmpeg_bin,
    )
    # Strip runaway dead-silence + EOS click tails (e.g. 159s silence + 0.1s click)
    _strip_runaway_silence_tail(output_wav)
    # Guard against aggressively quiet clips getting emptied out
    dur = fast_wav_duration(output_wav)
    if dur is None:
        try:
            dur = probe_media_duration(output_wav)
        except RuntimeError:
            dur = 0.0
    if dur < 0.05:
        run_ffmpeg(
            [
                "-i",
                str(input_wav),
                "-ar",
                "44100",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(output_wav),
            ],
            ffmpeg_bin=ffmpeg_bin,
        )
    return output_wav


def fit_segment_to_window(
    input_wav: Path,
    output_wav: Path,
    *,
    target_duration_s: float,
    min_atempo: float = 0.88,
    max_atempo: float = 1.18,
    max_duration_s: float | None = None,
    emergency_max_atempo: float = 1.38,
    energy_offset_db: float = 0.0,
    already_trimmed: bool = False,
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
) -> tuple[Path, float]:
    """Trim TTS silence, apply per-clause energy offset, and align tightly to original window.

    When `max_duration_s` is provided (strict non-overlap slot cap), overlong clauses first
    squeeze long internal pauses, then permit bounded emergency `atempo` up to
    `emergency_max_atempo`, and finally apply a smooth `atrim`+`afade` safety cap so a clause
    can never bleed over the next speaker or turn.
    """
    trimmed_wav = output_wav.with_name(f"{output_wav.stem}_trimmed.wav")
    if already_trimmed:
        shutil.copy2(input_wav, trimmed_wav)
    else:
        trim_tts_silence(input_wav, trimmed_wav, ffmpeg_bin=ffmpeg_bin)

    actual_duration_s = fast_wav_duration(trimmed_wav)
    if actual_duration_s is None:
        actual_duration_s = probe_media_duration(trimmed_wav, ffprobe_bin=ffprobe_bin)

    # If the clip would overflow its hard slot cap even at normal max_atempo, tighten long internal pauses first
    if max_duration_s is not None and max_duration_s > 0.08 and actual_duration_s > max_duration_s * max_atempo:
        if _compress_internal_pauses_wav(trimmed_wav, max_pause_s=0.14, silence_db=-38.0):
            new_dur = fast_wav_duration(trimmed_wav)
            if new_dur is not None and new_dur >= 0.05:
                actual_duration_s = new_dur

    effective_max_atempo = max_atempo
    fit_target_s = target_duration_s
    if max_duration_s is not None and max_duration_s > 0.08:
        if actual_duration_s / max(0.5, max_atempo) > max_duration_s + 0.01:
            effective_max_atempo = max(max_atempo, emergency_max_atempo)
            fit_target_s = min(target_duration_s, max_duration_s) if target_duration_s > max_duration_s else max_duration_s

    ratio = compute_bounded_atempo(
        actual_duration_s,
        fit_target_s,
        min_ratio=min_atempo,
        max_ratio=effective_max_atempo,
    )
    atempo_chain = build_atempo_filter_chain(ratio)
    # Apply subtle 8ms edge fade to prevent clicks when stitching onto timeline
    filters = [atempo_chain, "afade=t=in:d=0.008"]
    if abs(energy_offset_db) >= 0.05:
        clamped_db = max(-3.0, min(3.0, float(energy_offset_db)))
        filters.append(f"volume={clamped_db:+.2f}dB")

    predicted_dur = actual_duration_s / max(0.1, ratio)
    if max_duration_s is not None and max_duration_s > 0.08 and predicted_dur > max_duration_s + 0.01:
        fade_d = min(0.035, max_duration_s * 0.25)
        fade_st = max(0.0, max_duration_s - fade_d)
        filters.append(f"atrim=0:{max_duration_s:.3f}")
        filters.append(f"afade=t=out:st={fade_st:.3f}:d={fade_d:.3f}")

    af = ",".join(filters)

    run_ffmpeg(
        [
            "-i",
            str(trimmed_wav),
            "-af",
            af,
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
    trimmed_wav.unlink(missing_ok=True)
    return output_wav, ratio


def extract_clean_reference_clip(
    vocals_wav: Path,
    segments: Sequence[SpeechSegment],
    output_wav: Path,
    *,
    target_duration_s: float = 6.0,
    window: tuple[float, float] | None = None,
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
) -> Path:
    """Extract a clean speaker vocal reference clip (5-8s) for ChatterboxVC timbre bridging."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    total_dur = probe_media_duration(vocals_wav, ffprobe_bin=ffprobe_bin)

    if window is not None and window[1] > window[0]:
        start_s = max(0.0, float(window[0]))
        dur_s = min(max(0.5, float(window[1] - window[0])), 8.0)
    elif segments:
        # Pick the longest segment near target_duration_s, or start of first speech segment
        best = max(segments, key=lambda s: min(s.duration, target_duration_s))
        start_s = max(0.0, best.start)
        dur_s = min(max(best.duration, min(target_duration_s, total_dur - start_s)), 8.0)
    else:
        start_s = 0.0
        dur_s = min(target_duration_s, total_dur)

    dur_s = max(1.0, min(dur_s, max(1.0, total_dur - start_s)))
    run_ffmpeg(
        [
            "-ss",
            f"{start_s:.3f}",
            "-t",
            f"{dur_s:.3f}",
            "-i",
            str(vocals_wav),
            "-ar",
            "24000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(output_wav),
        ],
        ffmpeg_bin=ffmpeg_bin,
    )
    return output_wav


_EBUR128_I_RE = re.compile(r"\bI:\s*(-?\d+(?:\.\d+)?)\s*LUFS")


def _fast_mix_pcm_timeline(
    clips: Sequence[AlignedClip],
    *,
    total_duration_s: float,
    output_wav: Path,
    sample_rate: int = 44100,
) -> bool:
    """Place 44.1 kHz PCM16 WAV clips onto a stereo timeline in C-speed via audioop.add (~0.09s for 140s).

    Returns True on success, or False to signal fallback to FFmpeg amix for non-44.1kHz/non-PCM inputs.
    """
    if audioop is None:
        return False
    total_frames = max(1, int(round(total_duration_s * sample_rate)))
    frame_bytes = 4  # stereo PCM16
    buf = bytearray(total_frames * frame_bytes)

    # Pre-read clip PCM and gently match per-speaker loudness when >=2 speakers are present
    # (prevents natively quieter Vertex TTS voices from sitting 3-4 dB dimmer than co-hosts).
    loaded_clips: list[tuple[AlignedClip, bytes]] = []
    rms_by_spk: dict[str, list[float]] = {}
    for clip in clips:
        try:
            with wave.open(str(clip.audio_path), "rb") as wf:
                if wf.getsampwidth() != 2 or wf.getframerate() != sample_rate:
                    return False
                ch = wf.getnchannels()
                if ch not in (1, 2):
                    return False
                raw = wf.readframes(wf.getnframes())
        except Exception:
            return False

        if ch == 1:
            raw = audioop.tostereo(raw, 2, 1.0, 1.0)
        loaded_clips.append((clip, raw))
        if clip.speaker_id and len(raw) >= frame_bytes * 400:
            c_rms = float(audioop.rms(raw, 2))
            if c_rms > 120.0:
                rms_by_spk.setdefault(clip.speaker_id, []).append(c_rms)

    spk_gain: dict[str, float] = {}
    if len(rms_by_spk) >= 2:
        spk_medians: dict[str, float] = {}
        for sid, vals in rms_by_spk.items():
            svals = sorted(vals)
            spk_medians[sid] = svals[len(svals) // 2]
        all_meds = sorted(spk_medians.values())
        target_rms = all_meds[len(all_meds) // 2]
        for sid, smed in spk_medians.items():
            if smed > 1e-3:
                # Clamp to [-3.1 dB, +3.5 dB] so natural emphasis/whisper offsets stay intact
                spk_gain[sid] = max(0.70, min(1.50, target_rms / smed))

    for clip, raw in loaded_clips:
        g_spk = spk_gain.get(clip.speaker_id, 1.0)
        if abs(g_spk - 1.0) > 0.03:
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
        buf[off:end_off] = audioop.add(bytes(buf[off:end_off]), seg_bytes, 2)

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(buf)
    return True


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
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Place aligned speech clips on the master timeline, normalize to -16 LUFS, and mix room tone.

    Uses a C-speed PCM timeline mixer (`audioop.add`, ~0.09s for 140s) + fast EBU R128 integrated
    LUFS linear gain + `-1.5 dBTP` limiter (~0.65s vs ~8.3s single-pass `loudnorm`), falling back
    automatically to FFmpeg `amix` if inputs are non-44.1kHz PCM16.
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
        used_fast_pcm = _fast_mix_pcm_timeline(
            clips, total_duration_s=duration, output_wav=raw_mix_wav, sample_rate=44100
        )

        if used_fast_pcm:
            try:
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
                    # CRITICAL: `level=disabled` disables FFmpeg alimiter's default auto-makeup gain
                    # (`1/limit = +1.5 dB`), preserving true -1.5 dBFS vocal headroom AND stopping
                    # background/crowd transients from triggering bus-wide speaker volume ducking!
                    norm_af = f"volume={gain_db:+.2f}dB,alimiter=limit=0.841:level=disabled"
                    bg_af = f"volume={bg_gain_db:.1f}dB,alimiter=limit=0.50:level=disabled"
                    if has_bg and dry_vocals_out is not None:
                        # Single-pass FFmpeg graph writes BOTH normalized dry vocals and BG master mix!
                        filter_complex = (
                            f"[0:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
                            f"{norm_af},asplit=2[dry][vox];"
                            f"[1:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
                            f"{bg_af}[bg];"
                            f"[vox][bg]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95:level=disabled[mix]"
                        )
                        run_ffmpeg(
                            [
                                "-i",
                                str(raw_mix_wav),
                                "-i",
                                str(bg_stem_wav),
                                "-filter_complex",
                                filter_complex,
                                "-map",
                                "[dry]",
                                "-t",
                                f"{duration:.3f}",
                                "-ar",
                                "44100",
                                "-ac",
                                "2",
                                "-c:a",
                                "pcm_s16le",
                                str(vocals_track_wav),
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
                                "-i",
                                str(raw_mix_wav),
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
                        return output_wav
                    # No BG stem: normalize dry vocals in one fast pass
                    run_ffmpeg(
                        [
                            "-i",
                            str(raw_mix_wav),
                            "-af",
                            norm_af,
                            "-t",
                            f"{duration:.3f}",
                            "-ar",
                            "44100",
                            "-ac",
                            "2",
                            "-c:a",
                            "pcm_s16le",
                            str(vocals_track_wav),
                        ],
                        ffmpeg_bin=ffmpeg_bin,
                    )
            finally:
                raw_mix_wav.unlink(missing_ok=True)
        else:
            raw_mix_wav.unlink(missing_ok=True)
            # Fallback for non-44.1kHz or non-PCM16 inputs
            inputs: list[str] = [
                "-f",
                "lavfi",
                "-t",
                f"{duration:.3f}",
                "-i",
                "anullsrc=r=44100:cl=stereo",
            ]
            filter_parts: list[str] = []
            mix_labels = ["[0:a]"]

            for idx, clip in enumerate(clips, start=1):
                inputs.extend(["-i", str(clip.audio_path)])
                delay_ms = max(0, int(round(clip.start_s * 1000)))
                label = f"[s{idx}]"
                slot_dur = clip.end_s - clip.start_s
                clip_dur = fast_wav_duration(clip.audio_path)
                trim_clause = ""
                if slot_dur >= 0.05 and clip_dur is not None and clip_dur > slot_dur + 0.025:
                    fade_d = min(0.03, slot_dur * 0.25)
                    fade_st = max(0.0, slot_dur - fade_d)
                    trim_clause = f"atrim=0:{slot_dur:.3f},afade=t=out:st={fade_st:.3f}:d={fade_d:.3f},"
                filter_parts.append(
                    f"[{idx}:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
                    f"{trim_clause}adelay={delay_ms}|{delay_ms}{label}"
                )
                mix_labels.append(label)

            mix_inputs = "".join(mix_labels)
            ln_clause = f",loudnorm=I={target_lufs:.1f}:TP=-1.5:LRA=11" if normalize_loudness else ""
            filter_parts.append(
                f"{mix_inputs}amix=inputs={len(mix_labels)}:duration=first:normalize=0{ln_clause}[vout]"
            )
            filter_complex = ";".join(filter_parts)

            run_ffmpeg(
                [
                    *inputs,
                    "-filter_complex",
                    filter_complex,
                    "-map",
                    "[vout]",
                    "-t",
                    f"{duration:.3f}",
                    "-ar",
                    "44100",
                    "-ac",
                    "2",
                    "-c:a",
                    "pcm_s16le",
                    str(vocals_track_wav),
                ],
                ffmpeg_bin=ffmpeg_bin,
            )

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


def normalize_iso639_2(lang_code: str | None) -> str:
    """Convert ISO-639-1 language codes (e.g. 'es') to MP4-compliant ISO-639-2 codes ('spa')."""
    if not lang_code:
        return "und"
    cleaned = lang_code.strip().lower().split("-")[0].split("_")[0]
    if cleaned in ISO639_1_TO_2:
        return ISO639_1_TO_2[cleaned]
    if len(cleaned) == 3 and cleaned.isalpha():
        return cleaned
    return "und"


def _escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape filesystem path characters for FFmpeg libass ``subtitles=...`` filter."""
    raw = str(path.resolve())
    return (
        raw.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace("[", "\\[")
        .replace("]", "\\]")
    )


def remux_high_quality_audio(
    video_path: Path,
    audio_path: Path,
    output_mp4: Path,
    *,
    subtitle_srt: Path | None = None,
    burn_subtitles: bool = False,
    subtitle_lang: str = "und",
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Remux lip-synced video with 44.1 kHz stereo 192k AAC dubbed audio and optional subtitles.

    - Default (`burn_subtitles=False`): copies video frames (`-c:v copy`) with zero re-encoding.
      When `subtitle_srt` is provided, soft-muxes a selectable MP4 `mov_text` subtitle track
      tagged with its ISO-639-2 language code.
    - Burn-in (`burn_subtitles=True`): renders styled captions directly into the video via
      FFmpeg's `subtitles=` filter (libass) and re-encodes video with `libx264`.
    """
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    has_subtitles = (
        subtitle_srt is not None
        and subtitle_srt.exists()
        and subtitle_srt.stat().st_size > 0
    )

    if has_subtitles and burn_subtitles:
        assert subtitle_srt is not None
        escaped_srt = _escape_ffmpeg_filter_path(subtitle_srt)
        force_style = (
            "FontName=DejaVu Sans,FontSize=20,"
            "PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,"
            "BackColour=&H80000000,BorderStyle=1,Outline=2,Shadow=1,MarginV=24"
        )
        run_ffmpeg(
            [
                "-i",
                str(video_path),
                "-i",
                str(audio_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-vf",
                f"subtitles='{escaped_srt}':force_style='{force_style}'",
                "-c:v",
                "libx264",
                "-crf",
                "18",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "44100",
                "-ac",
                "2",
                "-movflags",
                "+faststart",
                "-shortest",
                str(output_mp4),
            ],
            ffmpeg_bin=ffmpeg_bin,
        )
        return output_mp4

    if has_subtitles:
        assert subtitle_srt is not None
        iso_lang = normalize_iso639_2(subtitle_lang)
        run_ffmpeg(
            [
                "-i",
                str(video_path),
                "-i",
                str(audio_path),
                "-i",
                str(subtitle_srt),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-map",
                "2:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "44100",
                "-ac",
                "2",
                "-c:s",
                "mov_text",
                "-metadata:s:s:0",
                f"language={iso_lang}",
                "-movflags",
                "+faststart",
                str(output_mp4),
            ],
            ffmpeg_bin=ffmpeg_bin,
        )
        return output_mp4

    run_ffmpeg(
        [
            "-i",
            str(video_path),
            "-i",
            str(audio_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "44100",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            "-shortest",
            str(output_mp4),
        ],
        ffmpeg_bin=ffmpeg_bin,
    )
    return output_mp4
