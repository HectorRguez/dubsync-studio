"""Minimal configuration for LibreDub (single 16 GB+ NVIDIA GPU worker, zero external API keys)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BUNDLED_ANCHOR_MODEL = "bundled-native"
AUDIO_TARGET_LUFS = -16.0
AUDIO_ATEMPO_MIN = 1.0
AUDIO_ATEMPO_MAX = 1.18
MIN_CLONE_REF_S = 0.8  # original speech OpenVoice needs to copy a voice
MIN_CLONE_REF_DB = -58.0  # quieter references hold no usable speech
FPS = 25


def gpu_hourly_usd() -> float:
    """Estimated hourly GPU cost for metrics, read on use because `.env` is loaded after import."""
    raw = os.environ.get("LIBREDUB_GPU_HOURLY_USD") or "0.40"
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"LIBREDUB_GPU_HOURLY_USD must be a number such as 0.40, not {raw!r}") from exc


def gpu_cost_usd(wall_s: float) -> float:
    return round(max(0.0, float(wall_s)) * gpu_hourly_usd() / 3600.0, 5)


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

    @classmethod
    def from_env(cls) -> "Settings":
        """Load settings from environment variables (with optional `.env` fallback)."""
        _load_dotenv(Path.cwd() / ".env")

        return cls(
            worker_url=os.environ.get("LIBREDUB_WORKER_URL", "").strip().rstrip("/"),
            worker_token=os.environ.get("LIBREDUB_WORKER_TOKEN", "").strip(),
            ffmpeg_bin=os.environ.get("FFMPEG_BIN", "ffmpeg").strip() or "ffmpeg",
            ffprobe_bin=os.environ.get("FFPROBE_BIN", "ffprobe").strip() or "ffprobe",
        )
