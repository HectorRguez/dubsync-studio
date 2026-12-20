"""Stage 2 — Video/audio proxy transcoding and silence-aligned chunk planning."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Sequence

from dubsync.common.ffmpeg import probe_media_duration, run_ffmpeg

def _longest_edge_scale_filter(max_dim: int) -> str:
    """Clamp the longest edge (`max(iw, ih)`) to `max_dim` while keeping both dimensions even.

    Handles both landscape (16:9, 21:9) and portrait (9:16) videos with equal pixel budgets.
    """
    d = max(160, int(max_dim))
    return f"scale='if(gte(iw,ih),min({d},iw),-2)':'if(gte(iw,ih),-2,min({d},ih))'"


def transcode_director_proxy(
    source_video: Path,
    proxy_mp4: Path,
    *,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Create a compact <=640px (longest edge) H.264 + 96k AAC proxy MP4 for fast Vertex inline upload."""
    proxy_mp4.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-i",
            str(source_video),
            "-vf",
            _longest_edge_scale_filter(640),
            "-c:v",
            "libx264",
            "-crf",
            "26",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
            str(proxy_mp4),
        ],
        ffmpeg_bin=ffmpeg_bin,
    )
    return proxy_mp4


_SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9.]+)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*([0-9.]+)\s*\|\s*silence_duration:\s*([0-9.]+)")


def detect_audio_silence_valleys(
    source_video: Path,
    *,
    noise_db: float = -32.0,
    min_silence_s: float = 0.18,
    ffmpeg_bin: str = "ffmpeg",
) -> list[tuple[float, float, float]]:
    """Return `[(start_s, end_s, dur_s), ...]` of acoustic silence valleys via fast FFmpeg silencedetect."""
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-nostats",
        "-i",
        str(source_video),
        "-vn",
        "-af",
        f"silencedetect=noise={noise_db:.1f}dB:d={min_silence_s:.2f}",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return []
    valleys: list[tuple[float, float, float]] = []
    cur_start: float | None = None
    for line in proc.stderr.splitlines():
        m_s = _SILENCE_START_RE.search(line)
        if m_s:
            try:
                cur_start = float(m_s.group(1))
            except ValueError:
                cur_start = None
            continue
        m_e = _SILENCE_END_RE.search(line)
        if m_e:
            try:
                end_s = float(m_e.group(1))
                dur_s = float(m_e.group(2))
                start_s = cur_start if cur_start is not None else max(0.0, end_s - dur_s)
                if dur_s > 0.0:
                    valleys.append((start_s, end_s, dur_s))
            except ValueError:
                pass
            cur_start = None
    return valleys


def plan_audio_chunk_boundaries(
    total_duration_s: float,
    num_chunks: int,
    *,
    silence_valleys: Sequence[tuple[float, float, float]] = (),
    search_window_s: float = 5.5,
    min_chunk_s: float = 12.0,
) -> list[tuple[float, float]]:
    """Split `[0.0, total_duration_s]` into `num_chunks` balanced chunks aligned to natural silence valleys."""
    dur = max(0.5, float(total_duration_s))
    k = max(1, int(num_chunks))
    if k == 1 or dur < min_chunk_s * 1.8:
        return [(0.0, round(dur, 3))]

    max_k = max(1, int(dur // min_chunk_s))
    k = min(k, max_k)
    if k == 1:
        return [(0.0, round(dur, 3))]

    cuts: list[float] = [0.0]
    for i in range(1, k):
        target = dur * (i / float(k))
        lo = max(cuts[-1] + min_chunk_s, target - search_window_s)
        hi = min(dur - min_chunk_s * (k - i), target + search_window_s)
        chosen = target
        if hi >= lo and silence_valleys:
            best_score = -1e9
            for s_start, s_end, s_dur in silence_valleys:
                mid = 0.5 * (s_start + s_end)
                if lo <= mid <= hi:
                    score = min(1.5, s_dur) - 0.06 * abs(mid - target)
                    if score > best_score:
                        best_score = score
                        chosen = mid
        chosen = round(max(cuts[-1] + 1.0, min(dur - 1.0, chosen)), 3)
        cuts.append(chosen)
    cuts.append(round(dur, 3))
    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] > cuts[i] + 0.25]


def transcode_global_speaker_proxy(
    source_video: Path,
    proxy_mp4: Path,
    *,
    fps: float = 1.0,
    max_width: int = 320,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Create a tiny 1.0 fps 320px + 32k mono AAC full-video proxy for Global Speaker Orchestration.

    Matches Gemini's fast native 1fps ingestion rate (~1.2 MB for 140s, zero timestamp quantization
    drift) so even brief 2s solo close-ups are pinpointed accurately for `speaker_anchor_spans`.
    """
    proxy_mp4.parent.mkdir(parents=True, exist_ok=True)
    eff_fps = max(0.2, float(fps))
    eff_w = max(160, int(max_width))
    run_ffmpeg(
        [
            "-threads",
            "2",
            "-i",
            str(source_video),
            "-vf",
            f"fps={eff_fps:.2f},{_longest_edge_scale_filter(eff_w)}",
            "-c:v",
            "libx264",
            "-crf",
            "32",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "aac",
            "-b:a",
            "32k",
            str(proxy_mp4),
        ],
        ffmpeg_bin=ffmpeg_bin,
    )
    return proxy_mp4


def transcode_director_chunk_proxy(
    source_video: Path,
    chunk_mp4: Path,
    *,
    start_s: float,
    end_s: float,
    fps: float = 1.0,
    max_width: int = 480,
    crf: int = 30,
    audio_bitrate: str = "48k",
    audio_rate: int = 16000,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Create a compact H.264 + mono AAC proxy for one exact `[start_s, end_s]` chunk.

    Supports adaptive FPS (`1.0` for 1-2 speaker close-ups, `2.0-3.0` + `640p` + `96k` AAC for
    3+ speaker / wide-shot banter chunks) matched to Vertex AI `videoMetadata.fps`.
    """
    chunk_mp4.parent.mkdir(parents=True, exist_ok=True)
    dur_s = max(0.25, float(end_s) - float(start_s))
    eff_fps = max(0.5, float(fps))
    eff_w = max(240, int(max_width))
    run_ffmpeg(
        [
            "-threads",
            "2",
            "-ss",
            f"{max(0.0, float(start_s)):.3f}",
            "-i",
            str(source_video),
            "-t",
            f"{dur_s:.3f}",
            "-vf",
            f"{_longest_edge_scale_filter(eff_w)},fps={eff_fps:.2f}",
            "-c:v",
            "libx264",
            "-crf",
            str(int(crf)),
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-ac",
            "1",
            "-ar",
            str(int(audio_rate)),
            "-c:a",
            "aac",
            "-b:a",
            str(audio_bitrate),
            "-avoid_negative_ts",
            "make_zero",
            str(chunk_mp4),
        ],
        ffmpeg_bin=ffmpeg_bin,
    )
    return chunk_mp4

