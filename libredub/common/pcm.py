"""PCM16 WAV I/O and loudness helpers shared by Stage 1 and Stage 3 (stdlib only)."""

from __future__ import annotations

import array
import math
import warnings
import wave
from pathlib import Path
from typing import Sequence

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    try:
        import audioop  # type: ignore  # C speed; removed from the stdlib in Python 3.13
    except ImportError:
        audioop = None  # type: ignore


def read_pcm16(wav_path: Path) -> tuple[bytes, int, int] | None:
    """Return `(raw_pcm, channels, sample_rate)`, or `None` if the file is not a non-empty PCM16 WAV."""
    try:
        with wave.open(str(wav_path), "rb") as wf:
            if wf.getsampwidth() != 2 or wf.getframerate() <= 0 or wf.getnframes() <= 0:
                return None
            return wf.readframes(wf.getnframes()), wf.getnchannels(), wf.getframerate()
    except Exception:
        return None


def write_pcm16(wav_path: Path, raw: bytes | bytearray, *, channels: int, sample_rate: int) -> None:
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(raw)


def fade_out(samples: array.array, channels: int, frames: int) -> None:
    """Fade the last `frames` frames of interleaved PCM16 `samples` linearly to silence, in place."""
    start = len(samples) - frames * channels
    for i in range(frames):
        gain = (frames - 1 - i) / frames
        for p in range(start + i * channels, start + (i + 1) * channels):
            samples[p] = int(round(samples[p] * gain))


def window_rms(raw: bytes, win_bytes: int) -> list[float]:
    """RMS (0.0-1.0 full scale) of each consecutive `win_bytes` window, including a shorter last one."""
    if audioop is not None:
        return [audioop.rms(raw[off : off + win_bytes], 2) / 32768.0 for off in range(0, len(raw), win_bytes)]
    samples = array.array("h")
    samples.frombytes(raw)
    step = max(1, win_bytes // 2)
    out: list[float] = []
    for off in range(0, len(samples), step):
        chunk = samples[off : off + step]
        out.append(math.sqrt(sum((v / 32768.0) ** 2 for v in chunk) / len(chunk)))
    return out


def active_rms_db(
    bins_db: Sequence[float], start_s: float, end_s: float, *, floor_db: float = -48.0
) -> float | None:
    """75th percentile of the 10 Hz dBFS bins between `start_s` and `end_s` that are above `floor_db`."""
    i0 = max(0, min(len(bins_db) - 1, int(math.floor(start_s * 10.0))))
    i1 = max(i0 + 1, min(len(bins_db), int(math.ceil(end_s * 10.0))))
    active = sorted(float(v) for v in bins_db[i0:i1] if float(v) > floor_db)
    return active[round((len(active) - 1) * 0.75)] if active else None


def loud_windows(raw: bytes, win_bytes: int, threshold_db: float) -> list[bool]:
    """True for each window whose RMS reaches `threshold_db` dBFS."""
    threshold = 10.0 ** (threshold_db / 20.0)
    return [rms >= threshold for rms in window_rms(raw, win_bytes)]
