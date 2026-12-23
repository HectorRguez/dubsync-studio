"""Minimal configuration for LibreDub (single 16 GB+ NVIDIA GPU worker, zero external API keys)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BUNDLED_ANCHOR_MODEL = "bundled-native"
AUDIO_TARGET_LUFS = -16.0
AUDIO_ATEMPO_MIN = 1.0
AUDIO_ATEMPO_MAX = 1.18
FPS = 25

# Estimated hourly GPU cost for metrics (override with LIBREDUB_GPU_HOURLY_USD)
RTX5090_EST_USD_PER_HR = float(
    os.environ.get("LIBREDUB_GPU_HOURLY_USD")
    or os.environ.get("DUBSYNC_GPU_HOURLY_USD")
    or "0.40"
)


def gpu_cost_usd(wall_s: float) -> float:
    """Estimated GPU cost of `wall_s` seconds."""
    return round(max(0.0, float(wall_s)) * RTX5090_EST_USD_PER_HR / 3600.0, 5)


def _load_dotenv(env_file: Path) -> None:
    if not env_file.exists():
        return
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the LibreDub GPU client & local stages."""

    worker_url: str = ""
    worker_token: str = ""
    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"
    audio_target_lufs: float = AUDIO_TARGET_LUFS
    audio_atempo_min: float = AUDIO_ATEMPO_MIN
    audio_atempo_max: float = AUDIO_ATEMPO_MAX
    active_anchor_model: str = BUNDLED_ANCHOR_MODEL

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> "Settings":
        """Load settings from environment variables (with optional `.env` fallback)."""
        if env_file is not None:
            _load_dotenv(env_file)
        else:
            _load_dotenv(Path.cwd() / ".env")

        return cls(
            worker_url=(
                os.environ.get("LIBREDUB_WORKER_URL")
                or os.environ.get("DUBSYNC_WORKER_URL")
                or ""
            ).strip().rstrip("/"),
            worker_token=(
                os.environ.get("LIBREDUB_WORKER_TOKEN")
                or os.environ.get("DUBSYNC_WORKER_TOKEN")
                or ""
            ).strip(),
            ffmpeg_bin=os.environ.get("FFMPEG_BIN", "ffmpeg").strip() or "ffmpeg",
            ffprobe_bin=os.environ.get("FFPROBE_BIN", "ffprobe").strip() or "ffprobe",
        )
