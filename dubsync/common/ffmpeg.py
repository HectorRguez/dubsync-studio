"""FFmpeg / ffprobe helpers shared across Stages 1, 3, and 5."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from dubsync.config import FPS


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
    """Extract uncompressed PCM16 WAV from a media file."""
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


def encode_wav_to_flac_bytes(wav_path: Path, *, ffmpeg_bin: str = "ffmpeg") -> bytes:
    """Compress a 44.1 kHz WAV to lossless FLAC bytes for compact GPU transport."""
    with tempfile.TemporaryDirectory(prefix="dubsync_flac_") as tmp:
        out_flac = Path(tmp) / "audio.flac"
        run_ffmpeg(
            ["-i", str(wav_path), "-c:a", "flac", "-compression_level", "5", str(out_flac)],
            ffmpeg_bin=ffmpeg_bin,
        )
        return out_flac.read_bytes()


def normalize_video_to_25fps_bt709(
    video_bytes: bytes,
    *,
    already_25fps: bool = False,
    stage_job_id: str | None = None,
    local_stage_dir: Path | None = None,
    fallback_work_dir: Path,
) -> tuple[Path, Path, float]:
    """Write source video & normalize to 25 fps BT.709 H.264 on NVMe.

    Uses Blackwell 9th-gen hardware `h264_nvenc` (2.67x faster on RTX 5090) with automatic
    `libx264` fallback. Returns `(in_mp4, video_25fps, norm_s)`.
    """
    if local_stage_dir is not None and stage_job_id:
        job_dir = local_stage_dir / stage_job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        in_mp4 = job_dir / "source.mp4"
        if video_bytes:
            in_mp4.write_bytes(video_bytes)
        video_25fps = job_dir / "source_25fps.mp4"
    else:
        in_mp4 = fallback_work_dir / "source.mp4"
        in_mp4.write_bytes(video_bytes)
        video_25fps = fallback_work_dir / "source_25fps.mp4"

    t0 = time.monotonic()
    if already_25fps:
        if in_mp4 != video_25fps:
            shutil.copy2(in_mp4, video_25fps)
        return in_mp4, video_25fps, 0.0

    nv_res = subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(in_mp4), "-an",
            "-vf", f"fps={FPS},scale=out_color_matrix=bt709:out_range=tv",
            "-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "17", "-pix_fmt", "yuv420p",
            "-g", str(FPS), "-no-scenecut", "1",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
            str(video_25fps),
        ],
        capture_output=True,
    )
    if nv_res.returncode != 0 or not video_25fps.exists() or video_25fps.stat().st_size < 1000:
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(in_mp4), "-an",
                "-vf", f"fps={FPS},scale=out_color_matrix=bt709:out_range=tv",
                "-c:v", "libx264", "-crf", "17", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-g", str(FPS), "-keyint_min", str(FPS), "-sc_threshold", "0",
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                str(video_25fps),
            ],
            check=True,
        )
    return in_mp4, video_25fps, time.monotonic() - t0
