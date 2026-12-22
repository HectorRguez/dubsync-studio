"""Minimal configuration for LibreDub (RTX 5090 + OpenRouter / OpenAI-compatible API or Vertex AI)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Hardcoded pipeline defaults (empirically tuned for single RTX 5090 32 GB)
VERTEX_LOCATION = "global"
VERTEX_HYDROGEN_MODEL = "gemini-4-hydrogen"
VERTEX_THINKING_LEVEL = "MEDIUM"
VERTEX_TTS_MODEL = "gemini-3.8-flash-lite-tts"

# OpenRouter / OpenAI-compatible defaults (zero GCP required)
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENAI_BASE_URL = "https://api.openai.com/v1"
OPENROUTER_LLM_MODEL = "google/gemini-4-hydrogen"
OPENROUTER_ANCHOR_MODEL = "openai/gpt-audio-mini"
OPENAI_ANCHOR_MODEL = "gpt-audio-mini"
OPENAI_TTS_MODEL = "gpt-4o-mini-tts"
DRAMA3_ANCHOR_MODEL = "drama-3"

# Fallback list prices (USD per million tokens; OpenRouter also returns exact usage.cost)
HYDROGEN_USD_PER_M_INPUT = 1.50
HYDROGEN_USD_PER_M_OUTPUT = 7.50
TTS_USD_PER_M_INPUT = 0.50
TTS_USD_PER_M_AUDIO = 10.0
OPENAI_AUDIO_MINI_USD_PER_M_INPUT = 0.60
OPENAI_AUDIO_MINI_USD_PER_M_AUDIO = 2.40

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
    """Runtime settings for OpenRouter / OpenAI-compatible endpoints, Vertex AI, and GPU worker."""

    google_cloud_project: str = ""
    vertex_access_token: str = ""
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    anchor_provider_override: str = ""
    anchor_model: str = ""
    tts_base_url: str = ""
    tts_api_key: str = ""
    tts_model: str = ""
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

    @property
    def llm_provider(self) -> str:
        """Active LLM backend: `'openai'` (OpenRouter / OpenAI-compatible), `'vertex'`, or `''`."""
        if self.llm_base_url.strip() or self.llm_api_key.strip():
            return "openai"
        if self.google_cloud_project.strip():
            return "vertex"
        return ""

    @property
    def has_llm_backend(self) -> bool:
        return bool(self.llm_provider)

    @property
    def effective_llm_base_url(self) -> str:
        return (self.llm_base_url.strip() or OPENROUTER_BASE_URL).rstrip("/")

    @property
    def is_openrouter(self) -> bool:
        return "openrouter.ai" in self.effective_llm_base_url.lower()

    @property
    def active_llm_model(self) -> str:
        if self.llm_model.strip():
            return self.llm_model.strip()
        if self.llm_provider == "openai":
            return OPENROUTER_LLM_MODEL if self.is_openrouter else self.vertex_hydrogen_model
        return self.vertex_hydrogen_model

    @property
    def anchor_provider(self) -> str:
        """Active Stage 3a native-anchor backend: `'drama3'`, `'openai_speech'`, `'openai_audio'`, or `'vertex'`."""
        override = self.anchor_provider_override.strip().lower()
        if override in ("drama3", "drama-3", "local"):
            return "drama3"
        if override in ("openai_speech", "openai_audio", "vertex"):
            return override
        if self.tts_base_url.strip():
            return "openai_speech"
        if self.llm_provider == "openai":
            return "openai_audio"
        if self.google_cloud_project.strip():
            return "vertex"
        # Zero-API-key default for agent-directed CLI mode: Drama 3 default native voice on the GPU worker!
        return "drama3"

    @property
    def active_anchor_model(self) -> str:
        if self.anchor_provider == "drama3":
            return self.anchor_model.strip() or DRAMA3_ANCHOR_MODEL
        if self.anchor_provider == "openai_speech":
            return self.tts_model.strip() or OPENAI_TTS_MODEL
        if self.anchor_provider == "openai_audio":
            if self.anchor_model.strip():
                return self.anchor_model.strip()
            return OPENROUTER_ANCHOR_MODEL if self.is_openrouter else OPENAI_ANCHOR_MODEL
        return self.vertex_tts_model

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> "Settings":
        """Load settings from environment variables (with optional `.env` fallback)."""
        if env_file is not None:
            _load_dotenv(env_file)
        else:
            _load_dotenv(Path.cwd() / ".env")

        openrouter_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
        explicit_base = (
            os.environ.get("LIBREDUB_LLM_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or ""
        ).strip().rstrip("/")
        explicit_key = os.environ.get("LIBREDUB_LLM_API_KEY", "").strip()

        if explicit_base:
            llm_base_url = explicit_base
            llm_api_key = explicit_key or openrouter_key or openai_key
        elif openrouter_key:
            llm_base_url = OPENROUTER_BASE_URL
            llm_api_key = explicit_key or openrouter_key
        elif explicit_key or openai_key:
            llm_base_url = OPENAI_BASE_URL
            llm_api_key = explicit_key or openai_key
        else:
            llm_base_url = ""
            llm_api_key = ""

        return cls(
            google_cloud_project=os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip(),
            vertex_access_token=os.environ.get("VERTEX_ACCESS_TOKEN", "").strip(),
            llm_base_url=llm_base_url,
            llm_api_key=llm_api_key,
            llm_model=os.environ.get("LIBREDUB_LLM_MODEL", "").strip(),
            anchor_provider_override=os.environ.get("LIBREDUB_ANCHOR_PROVIDER", "").strip(),
            anchor_model=os.environ.get("LIBREDUB_ANCHOR_MODEL", "").strip(),
            tts_base_url=os.environ.get("LIBREDUB_TTS_BASE_URL", "").strip().rstrip("/"),
            tts_api_key=os.environ.get("LIBREDUB_TTS_API_KEY", "").strip(),
            tts_model=os.environ.get("LIBREDUB_TTS_MODEL", "").strip(),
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
