"""Stage 3 — WAV duration, silence trimming, internal pause capping, and bounded atempo fitting."""

from __future__ import annotations

import array
import itertools
import math
import shutil
import wave
from pathlib import Path

from libredub.common.ffmpeg import run_ffmpeg
from libredub.common.pcm import fade_out, loud_windows, read_pcm16, write_pcm16

# Speed-up allowed only when a line would otherwise overrun its hard slot cap
_EMERGENCY_MAX_ATEMPO = 1.38


def compute_bounded_atempo(
    actual_duration_s: float,
    target_duration_s: float,
    *,
    min_ratio: float,
    max_ratio: float,
) -> float:
    """Tempo that fits a take to its window (`> 1.0` speeds up), within `[min_ratio, max_ratio]`; 1.0 within 2%."""
    raw_ratio = actual_duration_s / target_duration_s
    if abs(raw_ratio - 1.0) <= 0.02:
        return 1.0

    clamped = max(min_ratio, min(max_ratio, raw_ratio))
    return round(clamped, 4)


def wav_duration(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as wf:
        return wf.getnframes() / wf.getframerate()


def _strip_runaway_silence_tail(wav_path: Path) -> None:
    """Cut off runaway dead-silence voids followed by EOS clicks/hallucinations in raw TTS WAVs."""
    pcm = read_pcm16(wav_path)
    if pcm is None:
        return
    raw, ch, sr = pcm
    is_loud = loud_windows(raw, max(1, int(sr * 0.05)) * ch * 2, -48.0)  # 50 ms windows
    n_wins = len(is_loud)

    first_loud = next((i for i, flag in enumerate(is_loud) if flag), None)
    if first_loud is None:
        return

    gap_wins, min_speech_wins = 30, 3  # 1.5 s of silence, after at least 0.15 s of speech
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
        return

    cut_frames = int(round((cut_win * 0.05 + 0.06) * sr))  # keep a 60 ms tail
    trimmed = array.array("h")
    trimmed.frombytes(raw[: cut_frames * ch * 2])
    # 15ms linear fade-out at the truncation boundary to prevent clicks
    fade_frames = min(cut_frames, int(sr * 0.015))
    fade_out(trimmed, ch, fade_frames)

    write_pcm16(wav_path, trimmed.tobytes(), channels=ch, sample_rate=sr)


def _compress_internal_pauses_wav(wav_path: Path) -> bool:
    """Squeeze unnaturally long pauses inside an overlong mono TTS clause down to 160 ms; True if any were.

    Uses a conservative `-46 dB` threshold (so soft trailing consonants are untouched) and a
    smooth `15 ms` cosine crossfade across every splice to eliminate clicks or abrupt cutoffs.
    """
    pcm = read_pcm16(wav_path)
    if pcm is None:
        return False
    raw, _, sr = pcm
    win = int(sr * 0.02)  # 20 ms windows for crisp consonant preservation
    half_pause = 4 * win  # kept on each side of a squeezed pause
    fade = int(round(0.015 * sr))
    samples = array.array("h", raw)
    out = array.array("h")
    changed = False
    end = 0
    for is_loud, run in itertools.groupby(loud_windows(raw, win * 2, -46.0)):
        start = end
        end += win * len(list(run))
        if is_loud or end - start <= 2 * half_pause:
            out.extend(samples[start:end])
            continue
        changed = True
        before = samples[start : start + half_pause]
        after = samples[end - half_pause : end]
        out.extend(before[:-fade])
        for i in range(fade):
            w = 0.5 * (1.0 - math.cos(math.pi * i / (fade - 1)))
            out.append(int(round(before[i - fade] * (1.0 - w) + after[i] * w)))
        out.extend(after[fade:])
    if changed:
        write_pcm16(wav_path, out.tobytes(), channels=1, sample_rate=sr)
    return changed


def trim_tts_silence(
    input_wav: Path,
    output_wav: Path,
    *,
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
    loud = [i for i, flag in enumerate(loud_windows(raw, win_frames * ch * 2, -50.0)) if flag]
    if not loud:
        return output_wav

    start_f = max(0, loud[0] * win_frames - int(round(0.020 * sr)))
    end_f = min(n_frames, (loud[-1] + 1) * win_frames + int(round(0.045 * sr)))
    if end_f - start_f < int(0.05 * sr):
        return output_wav

    samps = array.array("h")
    samps.frombytes(raw[start_f * ch * 2 : end_f * ch * 2])
    fade_in_len = min(int(round(0.006 * sr)), len(samps) // 4)
    fade_out_len = min(int(round(0.018 * sr)), len(samps) // 4)
    for i in range(fade_in_len):
        samps[i] = int(round(samps[i] * (i / fade_in_len)))
    fade_out(samps, ch, fade_out_len)
    write_pcm16(output_wav, samps.tobytes(), channels=ch, sample_rate=sr)
    return output_wav


def fit_segment_to_window(
    input_wav: Path,
    output_wav: Path,
    *,
    target_duration_s: float,
    min_atempo: float,
    max_atempo: float,
    max_duration_s: float,
    energy_offset_db: float = 0.0,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Align one silence-trimmed clip tightly to its original window, with an optional energy offset.

    To respect `max_duration_s` (strict non-overlap slot cap), overlong clauses first
    squeeze long internal pauses, then permit bounded emergency `atempo` up to
    `_EMERGENCY_MAX_ATEMPO`, and finally apply a smooth `atrim`+`afade` safety cap so a clause
    can never bleed over the next speaker or turn.
    """
    trimmed_wav = output_wav.with_name(f"{output_wav.stem}_trimmed.wav")  # scratch copy: pause squeeze edits it
    shutil.copy2(input_wav, trimmed_wav)

    actual_duration_s = wav_duration(trimmed_wav)

    # If the clip would overflow its hard slot cap even at normal max_atempo, tighten long internal pauses first
    if actual_duration_s > max_duration_s * max_atempo:
        if _compress_internal_pauses_wav(trimmed_wav):
            actual_duration_s = wav_duration(trimmed_wav)

    effective_max_atempo = max_atempo
    fit_target_s = target_duration_s
    if actual_duration_s / max_atempo > max_duration_s + 0.01:
        effective_max_atempo = _EMERGENCY_MAX_ATEMPO
        fit_target_s = max_duration_s

    ratio = compute_bounded_atempo(
        actual_duration_s,
        fit_target_s,
        min_ratio=min_atempo,
        max_ratio=effective_max_atempo,
    )
    # Apply subtle 8ms fade-in and smooth 25ms fade-out on every fitted clip so word endings never clip abruptly
    filters = [f"atempo={ratio:.4f}"] if ratio != 1.0 else []
    filters.append("afade=t=in:d=0.008")
    if abs(energy_offset_db) >= 0.05:
        filters.append(f"volume={energy_offset_db:+.2f}dB")

    if actual_duration_s / ratio > max_duration_s + 0.01:
        fade_d = min(0.035, max_duration_s * 0.25)
        fade_st = max_duration_s - fade_d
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
    return output_wav

