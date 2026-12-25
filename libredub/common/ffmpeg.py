"""FFmpeg / ffprobe helpers shared across stages."""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from pathlib import Path

from libredub.config import FPS

# FFmpeg counts MPEG-TS and VOB times from the earliest track it reads. This extra output that writes nothing makes it
# read all the playable ones, so that every output of the same source has the same time 0.
SOURCE_CLOCK = ("-map", "0:u", "-sn", "-dn", "-c", "copy", "-f", "null", "-")
# DV, DVD and broadcast video can have non-square pixels, whose shape the raw frames of Stage 4 cannot carry.
_SQUARE_PIXEL_FILTER = "scale='round(iw*max(1,sar))':'round(ih/min(1,sar))'"
# H.264 yuv420p needs even dimensions, so an odd size loses its last column or row.
FRAME_SIZE_FILTER = f"{_SQUARE_PIXEL_FILTER},crop=trunc(iw/2)*2:trunc(ih/2)*2:0:0"
# Convert to BT.709 limited range and tag it. `setparams` tags the frames themselves: newer FFmpeg (seen on 8.0)
# writes those tags and ignores the output flags, which older versions (6.x) still use.
BT709_FILTER = (
    "scale=out_color_matrix=bt709:out_range=tv,"
    "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv"
)
BT709_FLAGS = ("-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv")


def run_ffmpeg(args: list[str], ffmpeg_bin: str = "ffmpeg") -> None:
    cmd = [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error", *args]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg failed ({result.returncode}): {result.stderr.strip()}")


def escape_filter_value(text: str) -> str:
    """Escape `text` for a single-quoted FFmpeg filter value: once for the value, then once for the quotes."""
    escaped = text.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    return escaped.replace("'", r"'\''")  # nothing escapes a quote inside quotes: close, add it, reopen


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


def tone_map_filter(source: Path, ffprobe_bin: str = "ffprobe") -> str:
    """Return what to append to a filter chain to turn HDR `source` (HLG or PQ) into BT.709: nothing for SDR."""
    cmd = [ffprobe_bin, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=color_transfer", "-of", "csv=p=0"]
    probe = subprocess.run([*cmd, str(source)], capture_output=True, text=True, check=False)
    transfer = probe.stdout.split("\n")[0].strip(",")
    if transfer not in ("arib-std-b67", "smpte2084"):
        return ""
    # Files may leave out the BT.2020 tags. White at 203 nits (BT.2408) and `mobius` keep mid-grey where SDR has it.
    # Without `peak`, FFmpeg 6 takes it from the file's MaxCLL tag, on another scale than `npl`.
    return (
        f",zscale=tin={transfer}:pin=bt2020:min=bt2020nc:t=linear:p=bt709:npl=203,format=gbrpf32le,"
        "tonemap=mobius:desat=0:peak=10,zscale=t=bt709:m=bt709:r=tv,format=yuv420p"
    )


def encode_wav_to_flac_bytes(wav_path: Path, *, ffmpeg_bin: str = "ffmpeg") -> bytes:
    """Compress a 44.1 kHz WAV to lossless FLAC bytes for compact GPU transport."""
    with tempfile.TemporaryDirectory(prefix="libredub_flac_") as tmp:
        out_flac = Path(tmp) / "audio.flac"
        run_ffmpeg(
            ["-i", str(wav_path), "-c:a", "flac", "-compression_level", "5", str(out_flac)],
            ffmpeg_bin=ffmpeg_bin,
        )
        return out_flac.read_bytes()


def _first_working_encode(
    commands: list[list[str]], out_mp4: Path, *, failure: str, ffmpeg_bin: str = "ffmpeg"
) -> None:
    """Try each encode in order until one works. A partial file keeps `out_mp4` from ever being half-written."""
    tmp = out_mp4.with_name(f"{out_mp4.stem}.partial.mp4")
    error = ""
    try:
        for command in commands:
            try:
                run_ffmpeg([*command, str(tmp)], ffmpeg_bin=ffmpeg_bin)
            except RuntimeError as exc:
                error = str(exc)
                codec = command[command.index("-c:v") + 1]
                print(f"[libredub] {codec} failed for {out_mp4.name}: {error}", flush=True)
                continue
            if tmp.exists() and tmp.stat().st_size >= 1000:
                tmp.replace(out_mp4)
                return
            error = "FFmpeg wrote no usable output"
    finally:
        tmp.unlink(missing_ok=True)
    raise RuntimeError(f"{failure}: {error}")


def normalize_video_to_25fps_bt709(source: Path, out_mp4: Path) -> float:
    """Re-encode the video track to 25 fps BT.709 H.264 with square pixels and return the seconds it took.

    Uses hardware `h264_nvenc` (2.67x faster on RTX 5090) with automatic `libx264` fallback.
    """
    t0 = time.monotonic()
    tone_map = tone_map_filter(source)
    plans = (
        ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "17", "-pix_fmt", "yuv420p",
         "-g", str(FPS), "-no-scenecut", "1"],
        ["-c:v", "libx264", "-crf", "17", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
         "-g", str(FPS), "-keyint_min", str(FPS), "-sc_threshold", "0"],
    )
    _first_working_encode(
        [
            [
                "-i", str(source), *SOURCE_CLOCK,
                "-an", "-vf", f"fps={FPS},{FRAME_SIZE_FILTER}{tone_map},{BT709_FILTER}", *codec, *BT709_FLAGS,
            ]
            for codec in plans
        ],
        out_mp4,
        failure=f"25 fps normalization failed for {source}",
    )
    return time.monotonic() - t0


# Shrink the longest edge to at most 640 px, keeping the aspect ratio and even dimensions.
_PROXY_SCALE_FILTER = (
    f"{_SQUARE_PIXEL_FILTER},"
    "scale='if(gte(iw,ih),trunc(min(640,iw)/2)*2,-2)':'if(gte(iw,ih),-2,trunc(min(640,ih)/2)*2)'"
)


def transcode_director_proxy(
    source_video: Path,
    proxy_mp4: Path,
    *,
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
) -> Path:
    """Create a compact <=640px (longest edge) H.264 + 96k AAC proxy MP4 for agent inspection.

    Uses hardware `h264_nvenc` with automatic `libx264` fallback.
    """
    proxy_mp4.parent.mkdir(parents=True, exist_ok=True)
    scale = _PROXY_SCALE_FILTER + tone_map_filter(source_video, ffprobe_bin)
    plans = (
        ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "26", "-pix_fmt", "yuv420p"],
        ["-c:v", "libx264", "-crf", "26", "-preset", "fast", "-pix_fmt", "yuv420p"],
    )
    _first_working_encode(
        [
            ["-i", str(source_video), *SOURCE_CLOCK, "-vf", scale, *codec, "-c:a", "aac", "-b:a", "96k"]
            for codec in plans
        ],
        proxy_mp4,
        failure=f"Proxy transcode failed for {source_video}",
        ffmpeg_bin=ffmpeg_bin,
    )
    return proxy_mp4
