"""Application configuration loaded strictly from backend/.env and environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Server
    host: str = Field(default="0.0.0.0", alias="HOST")
    port: int = Field(default=8000, alias="PORT")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    cors_origins: str = Field(
        default="http://localhost:5173,http://localhost:3000",
        alias="CORS_ORIGINS",
    )

    # Paths & Isolated Python 3.11 uv Venvs
    data_dir: Path = Field(default=BACKEND_ROOT / "data" / "jobs", alias="DUBSYNC_DATA_DIR")
    cache_dir: Path = Field(default=BACKEND_ROOT / "data" / "cache", alias="DUBSYNC_CACHE_DIR")
    venv_root: Path = Field(default=Path("/opt/dubsync/venvs"), alias="DUBSYNC_VENV_ROOT")
    repos_dir: Path = Field(default=Path("/opt/dubsync/repos"), alias="DUBSYNC_REPOS_DIR")
    models_dir: Path = Field(default=Path("/opt/dubsync/models"), alias="DUBSYNC_MODELS_DIR")

    # CPU-only / CI mock mode
    mock_pipeline: bool = Field(default=False, alias="DUBSYNC_MOCK_PIPELINE")

    # Stage 2: Qwen3-ASR + ForcedAligner pause splitting
    asr_pause_threshold_s: float = Field(default=0.35, alias="ASR_PAUSE_THRESHOLD_S")

    # Stage 3: Unified Multimodal Director (Vertex AI Gemini 4 Hydrogen or local Gemma 4 E4B)
    director_backend: str = Field(default="local", alias="DIRECTOR_BACKEND")
    google_cloud_project: str = Field(default="", alias="GOOGLE_CLOUD_PROJECT")
    vertex_location: str = Field(default="global", alias="VERTEX_LOCATION")
    vertex_hydrogen_model: str = Field(default="gemini-4-hydrogen", alias="VERTEX_HYDROGEN_MODEL")
    vertex_thinking_level: str = Field(default="MEDIUM", alias="VERTEX_THINKING_LEVEL")
    gemma4_model_id: str = Field(default="google/gemma-4-E4B-it", alias="GEMMA4_MODEL_ID")

    # Zero-cost Subtitles
    enable_subtitles_default: bool = Field(default=True, alias="ENABLE_SUBTITLES_DEFAULT")
    burn_subtitles_default: bool = Field(default=False, alias="BURN_SUBTITLES_DEFAULT")

    # Stage 4: Voice & Audio Mastering (VoiceDesign -> ChatterboxVC -> Qwen3-TTS ICL)
    audio_target_lufs: float = Field(default=-16.0, alias="AUDIO_TARGET_LUFS")
    audio_atempo_min: float = Field(default=0.88, alias="AUDIO_ATEMPO_MIN")
    audio_atempo_max: float = Field(default=1.15, alias="AUDIO_ATEMPO_MAX")
    audio_bg_gain_db: float = Field(default=-2.0, alias="AUDIO_BG_GAIN_DB")

    # Stage 5: LatentSync v1.6 (512x512) + MediaPipe FaceMesh drop-in
    lipsync_inference_steps: int = Field(default=20, alias="LIPSYNC_INFERENCE_STEPS")
    lipsync_guidance_scale: float = Field(default=1.5, alias="LIPSYNC_GUIDANCE_SCALE")
    latentsync_repo_dir: Path = Field(
        default=Path("/opt/dubsync/repos/LatentSync"),
        alias="LATENTSYNC_REPO_DIR",
    )

    # Binaries
    ffmpeg_bin: str = Field(default="ffmpeg", alias="FFMPEG_BIN")
    ffprobe_bin: str = Field(default="ffprobe", alias="FFPROBE_BIN")

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    def venv_python(self, env_name: str) -> Path:
        return self.venv_root / env_name / "bin" / "python"

    def venv_readiness(self) -> dict[str, bool]:
        envs = ["stems", "asr", "gemma4", "qtts", "cbvc", "lipsync"]
        return {name: self.venv_python(name).exists() for name in envs}

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
