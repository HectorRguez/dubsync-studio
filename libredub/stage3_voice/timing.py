"""Stage 3 — WAV duration, silence trimming, anchor pace calibration, and bounded atempo fitting."""

from __future__ import annotations

import array
import math
import shutil
import wave
from pathlib import Path

from libredub.common.ffmpeg import probe_media_duration, run_ffmpeg
from libredub.common.pcm import loud_windows, read_pcm16, write_pcm16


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


def wav_duration(wav_path: Path, *, ffprobe_bin: str = "ffprobe") -> float:
    """Duration of any audio file: WAV header when possible, `ffprobe` otherwise."""
    fast = fast_wav_duration(wav_path)
    return fast if fast is not None else probe_media_duration(wav_path, ffprobe_bin=ffprobe_bin)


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
    pcm = read_pcm16(wav_path)
    if pcm is None:
        return False
    raw, ch, sr = pcm
    n_frames = len(raw) // (ch * 2)
    is_loud = loud_windows(raw, max(1, int(sr * 0.05)) * ch * 2, silence_db)  # 50 ms windows
    n_wins = len(is_loud)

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

    write_pcm16(wav_path, trimmed.tobytes(), channels=ch, sample_rate=sr)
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
    pcm = read_pcm16(wav_path)
    if pcm is None:
        return False
    raw, ch, sr = pcm
    win_ms = 0.02  # 20ms windows for crisp consonant preservation
    win_frames = max(1, int(sr * win_ms))
    is_loud = loud_windows(raw, win_frames * ch * 2, silence_db)
    n_wins = len(is_loud)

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

    write_pcm16(wav_path, out_samples.tobytes(), channels=ch, sample_rate=sr)
    return True


def trim_tts_silence(
    input_wav: Path,
    output_wav: Path,
    *,
    threshold_db: float = -50.0,
    lead_pad_s: float = 0.020,
    tail_pad_s: float = 0.045,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Trim leading/trailing silence while preserving natural consonant decay (`45 ms` tail pad) and smooth edges."""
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

    pcm = read_pcm16(output_wav)
    if pcm is None:
        return output_wav
    raw, ch, sr = pcm
    n_frames = len(raw) // (ch * 2)
    win_frames = max(1, int(round(sr * 0.010)))  # 10 ms windows
    loud = [i for i, flag in enumerate(loud_windows(raw, win_frames * ch * 2, threshold_db)) if flag]
    if not loud:
        return output_wav

    start_f = max(0, loud[0] * win_frames - int(round(max(0.0, lead_pad_s) * sr)))
    end_f = min(n_frames, (loud[-1] + 1) * win_frames + int(round(max(0.0, tail_pad_s) * sr)))
    if end_f - start_f < int(0.05 * sr):
        return output_wav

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
    write_pcm16(output_wav, samps.tobytes(), channels=ch, sample_rate=sr)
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
    dur0 = wav_duration(anchor_wav, ffprobe_bin=ffprobe_bin)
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
    dur_final = wav_duration(anchor_wav, ffprobe_bin=ffprobe_bin)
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
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
) -> tuple[Path, float]:
    """Align one silence-trimmed clip tightly to its original window, with an optional energy offset.

    When `max_duration_s` is provided (strict non-overlap slot cap), overlong clauses first
    squeeze long internal pauses, then permit bounded emergency `atempo` up to
    `emergency_max_atempo`, and finally apply a smooth `atrim`+`afade` safety cap so a clause
    can never bleed over the next speaker or turn.
    """
    trimmed_wav = output_wav.with_name(f"{output_wav.stem}_trimmed.wav")  # scratch copy: pause squeeze edits it
    shutil.copy2(input_wav, trimmed_wav)

    actual_duration_s = wav_duration(trimmed_wav, ffprobe_bin=ffprobe_bin)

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

