"""Stage 3 — WAV duration, silence trimming, anchor pace calibration, atempo & Pass-2 duration feedback."""

from __future__ import annotations

import array
import concurrent.futures
import json
import math
import shutil
import time
import warnings
import wave
from pathlib import Path
from typing import Callable, Sequence

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    try:
        import audioop  # type: ignore
    except ImportError:
        audioop = None  # type: ignore

from dubsync.common.ffmpeg import probe_media_duration, run_ffmpeg
from dubsync.common.vertex import resolve_gcp_access_token, vertex_api_base, vertex_http_json
from dubsync.config import Settings
from dubsync.stage2_direct.director import _hedged_call
from dubsync.stage2_direct.parsing import (
    _LANG_NAMES,
    _extract_json_payload,
    estimate_speech_units,
    get_speech_pace,
    sanitize_vocal_tags,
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


def rewrite_mismatched_batches_with_hydrogen(
    flagged_batches: Sequence[dict],
    *,
    target_lang: str,
    accent: str,
    accent_style_prompt: str = "",
    settings: Settings,
    log_cb: Callable[[str], None] | None = None,
) -> tuple[dict[int, str], float, dict[str, int]]:
    """Closed-loop text-only Gemini 4 Hydrogen (`LOW`) rewrite for Pass-1 out-of-band TTS batches.

    Takes exact measured Pass-1 TTS durations and each cast voice's true speech rate, then
    rewrites ONLY the flagged short/long batches in ONE fast (~2.5-4s, ~$0.005) text-only JSON call.
    Returns `(rewrites_by_batch_index, estimated_cost_usd, usage)`.
    """
    if not flagged_batches :
        return {}, 0.0, {}
    project_id = settings.google_cloud_project.strip()
    if not project_id:
        return {}, 0.0, {}

    tgt_name = _LANG_NAMES.get(target_lang.lower(), target_lang)
    pace = get_speech_pace(target_lang)
    short_unit = pace.unit.split(" (")[0]
    cleaned_style = accent_style_prompt.strip()
    style_note = f"- Keep this custom dialect/style guidance: {cleaned_style}\n" if cleaned_style else ""

    items_payload = []
    for item in flagged_batches:
        items_payload.append(
            {
                "batch_index": int(item["batch_index"]),
                "speaker_id": str(item.get("speaker_id") or "SPEAKER_00"),
                "direction": str(item["direction"]),
                "target_duration_s": round(float(item["target_s"]), 2),
                "measured_tts_duration_s": round(float(item["actual_s"]), 2),
                "measured_voice_rate_units_per_s": round(float(item.get("voice_units_per_s", pace.units_per_s)), 2),
                "target_units": int(item["target_units"]),
                "current_units": round(float(item.get("current_units", 0.0)), 1),
                "source_text": str(item.get("source_text") or ""),
                "current_translated_text": str(item.get("current_text") or ""),
                "delivery_style": str(item.get("delivery_style") or ""),
            }
        )

    t0 = time.monotonic()
    token = resolve_gcp_access_token(settings.vertex_access_token)
    model_id = settings.vertex_hydrogen_model
    location = settings.vertex_location
    url = (
        f"{vertex_api_base(location)}/v1beta1/projects/{project_id}/locations/{location}"
        f"/publishers/google/models/{model_id}:generateContent"
    )

    def _rewrite_group(group: list[dict]) -> tuple[dict[int, str], int, int, int]:
        g_prompt = (
            f"You are a precision dubbing script doctor refining {tgt_name} ({accent}) dubbing lines after "
            "actual Stage 3 TTS timing measurement.\n"
            "Each item below missed its spoken duration window on Pass 1 (`measured_tts_duration_s` vs "
            "`target_duration_s`) using this specific voice actor's TRUE measured speaking rate "
            f"(`measured_voice_rate_units_per_s` {short_unit}/s).\n\n"
            "REWRITE RULES:\n"
            "- For `direction: \"expand\"` (Pass 1 finished TOO EARLY, leaving dead air while the speaker's "
            "mouth keeps moving): rewrite into fuller, richer, 100% natural idiomatic spoken "
            f"{tgt_name} ({accent}) that reaches `target_units` {short_unit}. Spell out implied meaning, "
            "restore conversational connectors and natural phrasing from `source_text`, and when the "
            "original speaker paused or paced thoughtfully you may insert `<short pause>` (~0.30s) or "
            "`<breath>` (~0.25s) at natural clause boundaries. NEVER invent false facts or robotic filler.\n"
            "- For `direction: \"tighten\"` (Pass 1 ran TOO LONG, forcing unnatural speedup): rewrite into "
            f"tighter, punchier, natural idiomatic {tgt_name} ({accent}) near `target_units` {short_unit} "
            "without dropping core meaning.\n"
            "- MUST preserve any `<laugh>`, `<chuckle>`, `<sigh>`, `<gasp>` tags already present in "
            "`current_translated_text` (never drop a real laugh or chuckle when tightening or expanding), and ONLY "
            "ever use these exact angle-bracket tags: `<laugh>`, `<chuckle>`, `<sigh>`, `<gasp>`, `<breath>`, "
            "`<short pause>`. NEVER use `[square brackets]` or trailing `...`.\n"
            f"{style_note}"
            "INPUT BATCHES:\n"
            f"{json.dumps(group, ensure_ascii=False)}\n\n"
            "Keep internal reasoning ultra-brief (under 25 words; do not compare multiple drafts). "
            'Output ONLY compact minified single-line JSON (no indentation) matching: {"rewrites":[{"batch_index":0,"translated_text":"..."}]}'
        )
        req_body = {
            "contents": [{"role": "user", "parts": [{"text": g_prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "thinkingConfig": {"thinkingLevel": "LOW"},
            },
        }
        resp = _hedged_call(
            lambda: vertex_http_json(url, method="POST", payload=req_body, access_token=token, timeout_s=35.0),
            hedge_after_s=5.5,
        )  # type: ignore[assignment]
        parts = resp.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        content = next((str(p.get("text", "")) for p in parts if p.get("text") and not p.get("thought")), "")
        if not content:
            content = next((str(p.get("text", "")) for p in parts if p.get("text")), "")
        if not content:
            raise RuntimeError(f"Hydrogen duration feedback returned empty text: {json.dumps(resp)[:300]}")

        parsed = _extract_json_payload(content)
        raw_list = parsed.get("rewrites", []) if isinstance(parsed, dict) else (parsed if isinstance(parsed, list) else [])
        allowed_indices = {int(it["batch_index"]) for it in group}
        g_rewrites: dict[int, str] = {}
        for entry in raw_list:
            if not isinstance(entry, dict) or "batch_index" not in entry:
                continue
            try:
                b_idx = int(entry["batch_index"])
            except (TypeError, ValueError):
                continue
            if b_idx not in allowed_indices:
                continue
            txt = sanitize_vocal_tags(str(entry.get("translated_text") or "").strip())
            if txt:
                g_rewrites[b_idx] = txt
        ru = resp.get("usageMetadata") or {}
        return (
            g_rewrites,
            int(ru.get("promptTokenCount", 0) or 0),
            int(ru.get("candidatesTokenCount", 0) or 0),
            int(ru.get("thoughtsTokenCount", 0) or 0),
        )

    # Split flagged sets into <=4 parallel mini-batches of <=2 items each -> ~5-7s on Hydrogen!
    if len(items_payload) <= 2:
        groups = [items_payload]
    else:
        n_groups = min(4, (len(items_payload) + 1) // 2)
        groups = [items_payload[i::n_groups] for i in range(n_groups)]

    rewrites: dict[int, str] = {}
    in_tok = 0
    out_tok = 0
    think_tok = 0
    if len(groups) == 1:
        g_rw, gi, go, gt = _rewrite_group(groups[0])
        rewrites.update(g_rw)
        in_tok, out_tok, think_tok = gi, go, gt
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(groups)) as fpool:
            for g_rw, gi, go, gt in fpool.map(_rewrite_group, groups):
                rewrites.update(g_rw)
                in_tok += gi
                out_tok += go
                think_tok += gt

    est_usd = round((in_tok * 1.50 + (out_tok + think_tok) * 7.50) / 1_000_000.0, 5)
    usage = {"prompt_tokens": in_tok, "output_tokens": out_tok, "thinking_tokens": think_tok}
    if log_cb:
        log_cb(
            f"Hydrogen closed-loop feedback ({len(groups)} grp) rewrote {len(rewrites)}/{len(flagged_batches)} out-of-band "
            f"batch(es) in {time.monotonic() - t0:.1f}s [in={in_tok}, out={out_tok}, think={think_tok}, ~${est_usd:.4f}]."
        )
    return rewrites, est_usd, usage

