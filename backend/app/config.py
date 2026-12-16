"""Application configuration loaded from backend/.env and Cloud Run environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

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
    port: int = Field(default=8080, alias="PORT")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    cors_origins: str = Field(
        default="http://localhost:5173,http://localhost:3000,https://dubsync-studio-hector.web.app,https://hectorr-lab.web.app",
        alias="CORS_ORIGINS",
    )

    # Serverless GCP Mode vs Local Dev Mode
    storage_backend: Literal["local", "gcp"] = Field(default="local", alias="DUBSYNC_STORAGE_BACKEND")
    auth_required: bool = Field(default=False, alias="DUBSYNC_AUTH_REQUIRED")
    billing_enabled: bool | None = Field(default=None, alias="DUBSYNC_BILLING_ENABLED")
    allowed_emails: str = Field(
        default="hectorrodriguezrodriguez52@gmail.com",
        alias="DUBSYNC_ALLOWED_EMAILS",
    )
    gcs_bucket: str = Field(default="dubsync-studio-hector-media", alias="DUBSYNC_GCS_BUCKET")
    models_gcs_prefix: str = Field(default="models/v3", alias="DUBSYNC_MODELS_GCS_PREFIX")
    firestore_collection: str = Field(default="dubsync_jobs", alias="DUBSYNC_FIRESTORE_COLLECTION")
    firestore_users_collection: str = Field(default="dubsync_users", alias="DUBSYNC_FIRESTORE_USERS_COLLECTION")
    cloud_run_region: str = Field(default="europe-west1", alias="DUBSYNC_CLOUD_RUN_REGION")
    cloud_run_worker_job: str = Field(default="dubsync-worker-l4", alias="DUBSYNC_CLOUD_RUN_WORKER_JOB")

    # Local Storage & Unified GPU Worker (Modal `dubsync-modal-engine` or Single-GPU HTTP Worker)
    data_dir: Path = Field(default=BACKEND_ROOT / "data" / "jobs", alias="DUBSYNC_DATA_DIR")
    cache_dir: Path = Field(default=BACKEND_ROOT / "data" / "cache", alias="DUBSYNC_CACHE_DIR")
    modal_app_name: str = Field(default="dubsync-modal-engine", alias="DUBSYNC_MODAL_APP_NAME")
    colab_worker_url: str = Field(default="", alias="DUBSYNC_COLAB_WORKER_URL")
    gpu_worker_url: str = Field(default="", alias="DUBSYNC_GPU_WORKER_URL")
    single_gpu_mode: bool = Field(default=True, alias="DUBSYNC_SINGLE_GPU_MODE")

    # CPU-only / CI mock mode
    mock_pipeline: bool = Field(default=False, alias="DUBSYNC_MOCK_PIPELINE")

    # Stage 2 & 4: Open-Weight Qwen4-35B-A3B Director (Single-GPU worker, Modal Qwen4DirectorWorker, or external vLLM URL)
    qwen4_base_url: str = Field(default="", alias="QWEN4_BASE_URL")
    qwen4_model: str = Field(default="Qwen/Qwen4-35B-A3B-FP8", alias="QWEN4_MODEL")
    qwen4_api_key: str = Field(default="EMPTY", alias="QWEN4_API_KEY")

    # Optional Google Cloud project (only used when DUBSYNC_STORAGE_BACKEND=gcp for Cloud Run/Firestore)
    google_cloud_project: str = Field(default="", alias="GOOGLE_CLOUD_PROJECT")

    # Zero-cost Subtitles
    enable_subtitles_default: bool = Field(default=True, alias="ENABLE_SUBTITLES_DEFAULT")
    burn_subtitles_default: bool = Field(default=False, alias="BURN_SUBTITLES_DEFAULT")

    # Stage 3: Studio Audio Mastering
    audio_target_lufs: float = Field(default=-16.0, alias="AUDIO_TARGET_LUFS")
    audio_atempo_min: float = Field(default=0.88, alias="AUDIO_ATEMPO_MIN")
    audio_atempo_max: float = Field(default=1.18, alias="AUDIO_ATEMPO_MAX")
    audio_bg_gain_db: float = Field(default=-2.0, alias="AUDIO_BG_GAIN_DB")

    # External binaries
    ffmpeg_bin: str = Field(default="ffmpeg", alias="FFMPEG_BIN")
    ffprobe_bin: str = Field(default="ffprobe", alias="FFPROBE_BIN")

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def allowed_email_set(self) -> set[str]:
        return {e.strip().lower() for e in self.allowed_emails.split(",") if e.strip()}

    @property
    def is_billing_enabled(self) -> bool:
        if self.billing_enabled is not None:
            return self.billing_enabled
        return self.storage_backend == "gcp"

    def venv_readiness(self) -> dict[str, bool]:
        gpu_configured = bool(self.colab_worker_url.strip() or self.modal_app_name.strip())
        return {"stems": gpu_configured, "tbdub": gpu_configured}

    def cpp_engine_readiness(self) -> dict[str, bool]:
        return {
            "modal_h100": bool(self.modal_app_name.strip()),
            "colab_http": bool(self.colab_worker_url.strip()),
        }

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
