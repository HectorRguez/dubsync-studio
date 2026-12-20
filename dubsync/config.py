"""Minimal configuration for DubSync Studio (RTX 5090 + Vertex AI)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Hardcoded pipeline defaults (empirically tuned for single RTX 5090 32 GB)
VERTEX_LOCATION = "global"
VERTEX_HYDROGEN_MODEL = "gemini-4-hydrogen"
VERTEX_THINKING_LEVEL = "MEDIUM"
VERTEX_TTS_MODEL = "gemini-3.8-flash-lite-tts"

AUDIO_TARGET_LUFS = -16.0
AUDIO_ATEMPO_MIN = 0.95
AUDIO_ATEMPO_MAX = 1.18
AUDIO_BG_GAIN_DB = -2.0
FPS = 25
RUNPOD_5090_USD_PER_HR = 1.89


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
    """Six runtime settings for Vertex AI + RTX 5090 GPU worker transport."""

    google_cloud_project: str = ""
    vertex_access_token: str = ""
    runpod_endpoint_id: str = ""
    runpod_api_key: str = ""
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
    audio_bg_gain_db: float = AUDIO_BG_GAIN_DB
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
            runpod_endpoint_id=os.environ.get("RUNPOD_ENDPOINT_ID", "").strip(),
            runpod_api_key=os.environ.get("RUNPOD_API_KEY", "").strip(),
            worker_url=os.environ.get("DUBSYNC_WORKER_URL", "").strip(),
            worker_token=os.environ.get("DUBSYNC_WORKER_TOKEN", "").strip(),
        )
