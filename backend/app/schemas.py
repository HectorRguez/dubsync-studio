"""Pydantic schemas for DubSync Studio API and 5-stage dubbing pipeline."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class StageName(str, Enum):
    STEMS = "stems"
    ASR = "asr"
    TRANSLATE = "translate"
    VOICE = "voice"
    LIPSYNC = "lipsync"


class StageStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    SKIPPED = "skipped"
    FAILED = "failed"


class WordTimestamp(BaseModel):
    word: str
    start: float
    end: float


class SpeechSegment(BaseModel):
    index: int
    start: float
    end: float
    text: str
    translated_text: str | None = None
    words: list[WordTimestamp] = Field(default_factory=list)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


class SegmentOverride(BaseModel):
    start: float = Field(ge=0.0)
    end: float = Field(gt=0.0)
    text: str = Field(min_length=1)
    source_text: str | None = None


class PipelineOptions(BaseModel):
    source_lang: str = Field(default="en", description="ISO-639-1 source language code")
    target_lang: str = Field(default="es", description="ISO-639-1 target language code")
    accent: str = Field(
        default="Castilian Spanish (Spain)",
        description="Target regional accent / VoiceDesign style instruction",
    )
    stem_model: Literal["mel_band_roformer_ep3005", "bs_roformer_ep317"] = Field(
        default="mel_band_roformer_ep3005"
    )
    asr_engine: Literal["parakeet_qwen3_aligned", "parakeet_onnx", "qwen3_asr_aligned"] = Field(
        default="parakeet_qwen3_aligned"
    )
    pause_threshold_s: float = Field(default=0.35, ge=0.15, le=1.5)
    translation_provider: Literal["openai_compatible", "local_qwen25", "override_only"] = Field(
        default="openai_compatible"
    )
    voice_strategy: Literal[
        "bootstrap_seedvc_qwen3_icl",
        "native_chatterboxvc",
        "qwen3_direct_icl",
    ] = Field(default="bootstrap_seedvc_qwen3_icl")
    lipsync_engine: Literal["latentsync_v16", "musetalk_v15", "none"] = Field(
        default="latentsync_v16"
    )
    inference_steps: int = Field(default=20, ge=5, le=50)
    guidance_scale: float = Field(default=1.5, ge=1.0, le=5.0)
    face_sr: Literal["none", "codeformer", "gpen"] = Field(default="none")
    mix_room_tone: bool = Field(default=True)
    target_lufs: float = Field(default=-16.0, ge=-24.0, le=-10.0)
    speaker_gender_hint: Literal["auto", "male", "female"] = Field(default="auto")
    segments_override: list[SegmentOverride] | None = Field(default=None)


class StageState(BaseModel):
    name: StageName
    label: str
    status: StageStatus = StageStatus.PENDING
    progress: float = Field(default=0.0, ge=0.0, le=100.0)
    message: str = ""
    started_at: datetime | None = None
    completed_at: datetime | None = None
    duration_s: float | None = None


class JobRecord(BaseModel):
    id: str
    filename: str
    status: JobStatus = JobStatus.QUEUED
    progress: float = Field(default=0.0, ge=0.0, le=100.0)
    current_stage: StageName | None = None
    error: str | None = None
    mock_mode: bool = False
    options: PipelineOptions = Field(default_factory=PipelineOptions)
    stages: list[StageState] = Field(default_factory=list)
    segments: list[SpeechSegment] = Field(default_factory=list)
    artifacts: dict[str, str] = Field(default_factory=dict)
    logs: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str = "1.0.0"
    mock_pipeline: bool
    cuda_available: bool
    gpu_name: str | None = None
    ffmpeg_available: bool
    venvs: dict[str, bool]


class LanguageOption(BaseModel):
    code: str
    label: str
    accents: list[str]


class ModelOption(BaseModel):
    id: str
    label: str
    license: str
    description: str


class ConfigDefaultsResponse(BaseModel):
    languages: list[LanguageOption]
    stem_models: list[ModelOption]
    asr_engines: list[ModelOption]
    voice_strategies: list[ModelOption]
    lipsync_engines: list[ModelOption]
    face_sr_options: list[ModelOption]
    default_options: PipelineOptions
    mock_pipeline: bool


class SSEEvent(BaseModel):
    type: Literal["snapshot", "stage", "log", "completed", "failed", "heartbeat"]
    job_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    payload: dict[str, Any] = Field(default_factory=dict)


DEFAULT_STAGE_META: list[tuple[StageName, str]] = [
    (StageName.STEMS, "Stem Separation"),
    (StageName.ASR, "Pause-Aligned ASR"),
    (StageName.TRANSLATE, "Duration-Aware Translation"),
    (StageName.VOICE, "Zero-Accent-Bleed Voice"),
    (StageName.LIPSYNC, "512x512 Lip-Sync & Remux"),
]


def initial_stages() -> list[StageState]:
    return [StageState(name=stage_name, label=label) for stage_name, label in DEFAULT_STAGE_META]
