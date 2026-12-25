"""FFmpeg / ffprobe helpers shared across stages."""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from pathlib import Path

from libredub.config import FPS

# Convert to BT.709 limited range and tag it. `setparams` tags the frames themselves: newer FFmpeg (seen on 8.0)
# writes those tags and ignores the output flags, which older versions (6.x) still use.
BT709_FILTER = (
    "scale=out_color_matrix=bt709:out_range=tv,"
    "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv"
)
BT709_FLAGS = ("-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv")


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


def encode_wav_to_flac_bytes(wav_path: Path, *, ffmpeg_bin: str = "ffmpeg") -> bytes:
    """Compress a 44.1 kHz WAV to lossless FLAC bytes for compact GPU transport."""
    with tempfile.TemporaryDirectory(prefix="libredub_flac_") as tmp:
        out_flac = Path(tmp) / "audio.flac"
        run_ffmpeg(
            ["-i", str(wav_path), "-c:a", "flac", "-compression_level", "5", str(out_flac)],
            ffmpeg_bin=ffmpeg_bin,
        )
        return out_flac.read_bytes()


def normalize_video_to_25fps_bt709(source: Path, out_mp4: Path) -> float:
    """Re-encode the video track to 25 fps BT.709 H.264 and return the seconds it took.

    Uses hardware `h264_nvenc` (2.67x faster on RTX 5090) with automatic `libx264` fallback.
    """
    t0 = time.monotonic()
    plans = (
        ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "17", "-pix_fmt", "yuv420p",
         "-g", str(FPS), "-no-scenecut", "1"],
        ["-c:v", "libx264", "-crf", "17", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
         "-g", str(FPS), "-keyint_min", str(FPS), "-sc_threshold", "0"],
    )
    tmp = out_mp4.with_name(f"{out_mp4.stem}.partial.mp4")
    error = ""
    for codec in plans:
        try:
            run_ffmpeg(
                ["-i", str(source), "-an", "-vf", f"fps={FPS},{BT709_FILTER}", *codec, *BT709_FLAGS, str(tmp)]
            )
        except RuntimeError as exc:
            error = str(exc)
            continue
        if tmp.stat().st_size >= 1000:
            tmp.replace(out_mp4)
            return time.monotonic() - t0
    raise RuntimeError(f"25 fps normalization failed for {source}: {error}")


def _longest_edge_scale_filter(max_dim: int) -> str:
    """Clamp the longest edge (`max(iw, ih)`) to `max_dim` while keeping both dimensions even."""
    d = max(160, int(max_dim))
    return f"scale='if(gte(iw,ih),min({d},iw),-2)':'if(gte(iw,ih),-2,min({d},ih))'"


def transcode_director_proxy(
    source_video: Path,
    proxy_mp4: Path,
    *,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Create a compact <=640px (longest edge) H.264 + 96k AAC proxy MP4 for agent inspection.

    Uses hardware `h264_nvenc` with automatic `libx264` fallback.
    """
    proxy_mp4.parent.mkdir(parents=True, exist_ok=True)
    plans = (
        ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "26", "-pix_fmt", "yuv420p"],
        ["-c:v", "libx264", "-crf", "26", "-preset", "fast", "-pix_fmt", "yuv420p"],
    )
    tmp = proxy_mp4.with_name(f"{proxy_mp4.stem}.partial.mp4")
    error = ""
    try:
        for codec in plans:
            try:
                run_ffmpeg(
                    ["-i", str(source_video), "-vf", _longest_edge_scale_filter(640), *codec,
                     "-c:a", "aac", "-b:a", "96k", str(tmp)],
                    ffmpeg_bin=ffmpeg_bin,
                )
            except RuntimeError as exc:
                error = str(exc)
                continue
            if tmp.exists() and tmp.stat().st_size > 0:
                tmp.replace(proxy_mp4)
                return proxy_mp4
            error = "FFmpeg wrote no output"
    finally:
        tmp.unlink(missing_ok=True)
    raise RuntimeError(f"Proxy transcode failed for {source_video}: {error}")
