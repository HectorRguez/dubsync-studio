"""Stage 2 — Compact video proxy for the Director upload."""

from __future__ import annotations

from pathlib import Path

from libredub.common.ffmpeg import run_ffmpeg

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
