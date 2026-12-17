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
    max_pause_s: float = 0.16,
    silence_db: float = -46.0,
    crossfade_s: float = 0.015,
) -> bool:
    """Squeeze unnaturally long internal pauses inside an overlong TTS clause down to `max_pause_s`.

    Uses a conservative `-46 dB` threshold (so soft trailing consonants are untouched) and a
    smooth `15 ms` cosine crossfade across every splice to eliminate clicks or abrupt cutoffs.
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
    cf_frames = max(1, int(round(crossfade_s * sr)))
    all_samples = array.array("h")
    all_samples.frombytes(raw)
    total_samples = len(all_samples)
    out_samples = array.array("h")
    changed = False
    wi = 0
    while wi < n_wins:
        if is_loud[wi]:
            s0 = wi * win_frames * ch
            s1 = min(total_samples, (wi + 1) * win_frames * ch)
            out_samples.extend(all_samples[s0:s1])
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
                a0 = wi * win_frames * ch
                a1 = min(total_samples, (wi + half_a) * win_frames * ch)
                b0 = (j - half_b) * win_frames * ch
                b1 = min(total_samples, j * win_frames * ch)
                seg_a = all_samples[a0:a1]
                seg_b = all_samples[b0:b1]
                ov_frames = min(cf_frames, len(seg_a) // ch, len(seg_b) // ch)
                if ov_frames >= 2:
                    ov_samps = ov_frames * ch
                    out_samples.extend(seg_a[:-ov_samps])
                    tail_a = seg_a[-ov_samps:]
                    head_b = seg_b[:ov_samps]
                    denom = float(max(1, ov_frames - 1))
                    for fi in range(ov_frames):
                        w_b = 0.5 * (1.0 - math.cos(math.pi * fi / denom))
                        w_a = 1.0 - w_b
                        for c_i in range(ch):
                            idx_s = fi * ch + c_i
                            v = int(round(tail_a[idx_s] * w_a + head_b[idx_s] * w_b))
                            out_samples.append(32767 if v > 32767 else (-32768 if v < -32768 else v))
                    out_samples.extend(seg_b[ov_samps:])
                else:
                    out_samples.extend(seg_a)
                    out_samples.extend(seg_b)
            else:
                s0 = wi * win_frames * ch
                s1 = min(total_samples, j * win_frames * ch)
                out_samples.extend(all_samples[s0:s1])
            wi = j

    if not changed or len(out_samples) < int(sr * 0.08 * ch):
        return False

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(ch)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(out_samples.tobytes())
    return True


def trim_tts_silence(
    input_wav: Path,
    output_wav: Path,
    *,
    threshold_db: float = -50.0,
    min_silence_s: float = 0.03,
    lead_pad_s: float = 0.020,
    tail_pad_s: float = 0.045,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Trim leading/trailing silence while preserving natural consonant decay (`45 ms` tail pad) and smooth edges."""
    del min_silence_s  # kept in signature for backwards compatibility
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    # Normalize to 44.1 kHz mono PCM16 first (handles any input sample rate/channel layout cleanly)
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
    # Strip runaway dead-silence + EOS click tails (e.g. 159s silence + 0.1s click) before edge trim
    _strip_runaway_silence_tail(output_wav)

    try:
        with wave.open(str(output_wav), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames) if (sw == 2 and sr > 0 and n_frames > 0) else b""
    except Exception:
        raw = b""

    if raw and sr > 0:
        win_frames = max(1, int(round(sr * 0.010)))  # 10 ms windows
        bytes_per_win = win_frames * ch * 2
        n_wins = (len(raw) + bytes_per_win - 1) // bytes_per_win
        thresh_rms = 10.0 ** (float(threshold_db) / 20.0)
        first_loud: int | None = None
        last_loud: int | None = None
        if audioop is not None:
            thresh_int = thresh_rms * 32768.0
            for wi in range(n_wins):
                chunk_b = raw[wi * bytes_per_win : (wi + 1) * bytes_per_win]
                if chunk_b and audioop.rms(chunk_b, 2) >= thresh_int:
                    if first_loud is None:
                        first_loud = wi
                    last_loud = wi
        else:
            samps = array.array("h")
            samps.frombytes(raw)
            step = win_frames * ch
            for wi in range(n_wins):
                chunk = samps[wi * step : (wi + 1) * step]
                if not chunk:
                    continue
                acc = sum((v / 32768.0) ** 2 for v in chunk)
                if math.sqrt(acc / len(chunk)) >= thresh_rms:
                    if first_loud is None:
                        first_loud = wi
                    last_loud = wi

        if first_loud is not None and last_loud is not None:
            lead_frames = int(round(max(0.0, lead_pad_s) * sr))
            tail_frames = int(round(max(0.0, tail_pad_s) * sr))
            start_f = max(0, first_loud * win_frames - lead_frames)
            end_f = min(n_frames, (last_loud + 1) * win_frames + tail_frames)
            if end_f - start_f >= int(0.05 * sr):
                samps = array.array("h")
                samps.frombytes(raw[start_f * ch * 2 : end_f * ch * 2])
                kept_frames = len(samps) // ch
                fade_in_f = min(int(round(0.006 * sr)), kept_frames // 4)
                fade_out_f = min(int(round(0.018 * sr)), kept_frames // 4)
                for fi in range(fade_in_f):
                    g = fi / float(max(1, fade_in_f))
                    for c_i in range(ch):
                        samps[fi * ch + c_i] = int(round(samps[fi * ch + c_i] * g))
                for fi in range(fade_out_f):
                    g = (fade_out_f - 1 - fi) / float(max(1, fade_out_f))
                    idx_f = kept_frames - fade_out_f + fi
                    for c_i in range(ch):
                        samps[idx_f * ch + c_i] = int(round(samps[idx_f * ch + c_i] * g))
                with wave.open(str(output_wav), "wb") as wf:
                    wf.setnchannels(ch)
                    wf.setsampwidth(2)
                    wf.setframerate(sr)
                    wf.writeframes(samps.tobytes())
    return output_wav


def calibrate_anchor_pace(
    anchor_wav: Path,
    *,
    speech_units: float,
    target_units_per_s: float,
    min_ratio_before_fix: float = 0.90,
    max_ratio_before_fix: float = 1.22,
    min_atempo: float = 0.92,
    max_atempo: float = 1.32,
    max_pause_s: float = 0.18,
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
) -> tuple[float, float, float]:
    """Calibrate a Setup-B target-language speaker anchor WAV to match the speaker's natural pace.

    Because Fish Audio Drama 3 clones cadence/speaking speed directly from its reference anchor WAV,
    an artificially slow anchor (e.g. 2.6 w/s 'gravitas' narration with 2s of pauses) poisons every
    subsequent batch for that speaker. Squeezing long pauses and applying light pitch-preserving
    `atempo` to the short 4-8s anchor fixes Drama 3's native cadence at the source.

    Returns `(old_dur_s, new_dur_s, applied_atempo)`.
    """
    dur0 = fast_wav_duration(anchor_wav)
    if dur0 is None:
        dur0 = probe_media_duration(anchor_wav, ffprobe_bin=ffprobe_bin)
    if dur0 <= 0.35 or speech_units <= 2.0 or target_units_per_s <= 0.5:
        return round(float(dur0), 3), round(float(dur0), 3), 1.0

    actual_rate = speech_units / dur0
    rel = actual_rate / target_units_per_s
    if min_ratio_before_fix <= rel <= max_ratio_before_fix:
        return round(dur0, 3), round(dur0, 3), 1.0

    cur_dur = dur0
    # 1. If the anchor is sluggish, squeeze unnatural long internal pauses (> 180 ms) first
    if rel < min_ratio_before_fix:
        if _compress_internal_pauses_wav(anchor_wav, max_pause_s=max_pause_s, silence_db=-44.0):
            d_after = fast_wav_duration(anchor_wav)
            if d_after is not None and d_after >= 0.35:
                cur_dur = d_after

    actual_rate = speech_units / cur_dur
    rel = actual_rate / target_units_per_s
    if min_ratio_before_fix <= rel <= max_ratio_before_fix:
        return round(dur0, 3), round(cur_dur, 3), 1.0

    # 2. Apply bounded pitch-preserving atempo so the anchor sits cleanly at target_units_per_s
    desired_dur = speech_units / target_units_per_s
    ratio = compute_bounded_atempo(cur_dur, desired_dur, min_ratio=min_atempo, max_ratio=max_atempo)
    if abs(ratio - 1.0) < 0.03:
        return round(dur0, 3), round(cur_dur, 3), 1.0

    tmp_wav = anchor_wav.with_name(f"{anchor_wav.stem}_pace.wav")
    atempo_chain = build_atempo_filter_chain(ratio)
    run_ffmpeg(
        [
            "-i",
            str(anchor_wav),
            "-af",
            f"{atempo_chain},afade=t=in:d=0.006,areverse,afade=t=in:d=0.015,areverse",
            "-ar",
            "44100",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(tmp_wav),
        ],
        ffmpeg_bin=ffmpeg_bin,
    )
    tmp_wav.replace(anchor_wav)
    dur_final = fast_wav_duration(anchor_wav) or probe_media_duration(anchor_wav, ffprobe_bin=ffprobe_bin)
    return round(dur0, 3), round(float(dur_final), 3), round(float(ratio), 3)


def fit_segment_to_window(
    input_wav: Path,
    output_wav: Path,
    *,
    target_duration_s: float,
    min_atempo: float = 0.95,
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
        if _compress_internal_pauses_wav(trimmed_wav, max_pause_s=0.16, silence_db=-46.0):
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
    # Apply subtle 8ms fade-in and smooth 25ms fade-out on every fitted clip so word endings never clip abruptly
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
    else:
        filters.append("areverse,afade=t=in:d=0.025,areverse")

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
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Single C-speed PCM16 stereo timeline mixer (~0.09s for 140s).

    When `source_vocal_rms_10hz_db` (10 Hz RMS envelope of Stage 1 denoised original vocals) is
    provided, each dubbed clip's 75th-percentile active RMS is matched to its original window's
    75th-percentile active RMS (`[-12.0, +10.0] dB`, gently damped `0.85x` for quieter speakers,
    peak-protected below `-1.0 dBFS`), faithfully preserving shouting vs. subtle/distant mics.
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
                delta_db = orig_db - dub_db
                if delta_db > 0.0:
                    applied_db = min(10.0, delta_db)
                else:
                    applied_db = max(-12.0, 0.85 * delta_db)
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
        _fast_mix_pcm_timeline(
            clips,
            total_duration_s=duration,
            output_wav=raw_mix_wav,
            sample_rate=44100,
            source_vocal_rms_10hz_db=source_vocal_rms_10hz_db,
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
