"""Minimal configuration for LibreDub (RTX 5090 + Vertex AI)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Hardcoded pipeline defaults (empirically tuned for single RTX 5090 32 GB)
VERTEX_LOCATION = "global"
VERTEX_HYDROGEN_MODEL = "gemini-4-hydrogen"
VERTEX_THINKING_LEVEL = "MEDIUM"
VERTEX_TTS_MODEL = "gemini-3.8-flash-lite-tts"

# Vertex AI list prices (USD per million tokens; thinking tokens bill as output)
HYDROGEN_USD_PER_M_INPUT = 1.50
HYDROGEN_USD_PER_M_OUTPUT = 7.50
TTS_USD_PER_M_INPUT = 0.50
TTS_USD_PER_M_AUDIO = 10.0

AUDIO_TARGET_LUFS = -16.0
AUDIO_ATEMPO_MIN = 0.95
AUDIO_ATEMPO_MAX = 1.18
FPS = 25
# One GPU price for every stage's cost estimate (override with LIBREDUB_GPU_HOURLY_USD)
RTX5090_EST_USD_PER_HR = float(
    os.environ.get("LIBREDUB_GPU_HOURLY_USD")
    or os.environ.get("DUBSYNC_GPU_HOURLY_USD")
    or "0.75"
)


def gpu_cost_usd(wall_s: float) -> float:
    """Estimated GPU cost of `wall_s` seconds."""
    return round(wall_s * RTX5090_EST_USD_PER_HR / 3600.0, 5)


def _load_dotenv(env_path: Path) -> None:
    """Populate `os.environ` from `.env` without overwriting existing environment variables."""
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


@dataclass(frozen=True)
class Settings:
    """Runtime settings for Vertex AI and optional local HTTP GPU worker."""

    google_cloud_project: str = ""
    vertex_access_token: str = ""
    worker_url: str = ""
    worker_token: str = ""

    # Constants exposed as attributes for convenient access across stages
    vertex_location: str = VERTEX_LOCATION
    vertex_hydrogen_model: str = VERTEX_HYDROGEN_MODEL
    vertex_thinking_level: str = VERTEX_THINKING_LEVEL
    vertex_tts_model: str = VERTEX_TTS_MODEL
    audio_target_lufs: float = AUDIO_TARGET_LUFS
    audio_atempo_min: float = AUDIO_ATEMPO_MIN
    audio_atempo_max: float = AUDIO_ATEMPO_MAX
    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> "Settings":
        """Load settings from environment variables (with optional `.env` fallback)."""
        if env_file is not None:
            _load_dotenv(env_file)
        else:
            _load_dotenv(Path.cwd() / ".env")
        return cls(
            google_cloud_project=os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip(),
            vertex_access_token=os.environ.get("VERTEX_ACCESS_TOKEN", "").strip(),
            worker_url=(
                os.environ.get("LIBREDUB_WORKER_URL")
                or os.environ.get("DUBSYNC_WORKER_URL")
                or ""
            ).strip(),
            worker_token=(
                os.environ.get("LIBREDUB_WORKER_TOKEN")
                or os.environ.get("DUBSYNC_WORKER_TOKEN")
                or ""
            ).strip(),
        )
