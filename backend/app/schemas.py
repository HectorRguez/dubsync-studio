"""Pydantic schemas for DubSync Studio API and the single commercial-safe 5-stage pipeline."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

FaceSlot = Literal["auto", "left", "right"]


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
    speaker_id: str = Field(default="SPEAKER_00")
    speaker_slot: FaceSlot = Field(default="auto")
    translated_text: str | None = None
    placed_start: float | None = None
    placed_end: float | None = None
    words: list[WordTimestamp] = Field(default_factory=list)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


class SegmentOverride(BaseModel):
    start: float = Field(ge=0.0)
    end: float = Field(gt=0.0)
    text: str = Field(min_length=1)
    source_text: str | None = None
    speaker_id: str = Field(default="SPEAKER_00")
    speaker_slot: FaceSlot = Field(default="auto")


class PipelineOptions(BaseModel):
    source_lang: str = Field(default="en", description="ISO-639-1 source language code")
    target_lang: str = Field(default="es", description="ISO-639-1 target language code")
    accent: str = Field(
        default="Spain (Castilian Madrid)",
        description="Target regional accent preset for Gemma 4 direction & VoiceDesign bootstrap",
    )
    accent_style_prompt: str = Field(
        default="",
        description=(
            "Optional free-form voice, dialect, idiom, and delivery guidance passed into both "
            "Stage 3 Gemma 4 Multimodal Director and Stage 4 Qwen3-TTS VoiceDesign."
        ),
    )
    dialect_anchor_path: str | None = Field(
        default=None,
        description=(
            "Optional path to a user-supplied ~5s native human dialect anchor audio clip "
            "to replace synthetic VoiceDesign bootstrap."
        ),
    )
    multi_speaker: bool = Field(
        default=False,
        description=(
            "Enable Multi-Speaker Podcast Mode: WavLM-SV acoustic clustering + MediaPipe FaceMesh "
            "[LEFT]/[RIGHT] tracking + Gemma 4 speaker verification + 2-pass per-face LatentSync."
        ),
    )
    speaker_gender_hint: Literal["auto", "male", "female"] = Field(default="auto")
    pause_threshold_s: float = Field(default=0.35, ge=0.15, le=1.5)
    inference_steps: int = Field(default=20, ge=5, le=50)
    guidance_scale: float = Field(default=1.5, ge=1.0, le=5.0)
    mix_room_tone: bool = Field(default=True)
    target_lufs: float = Field(default=-16.0, ge=-24.0, le=-10.0)
    enable_subtitles: bool = Field(default=True)
    burn_subtitles: bool = Field(default=False)
    segments_override: list[SegmentOverride] | None = Field(
        default=None,
        description="Optional human-in-the-loop edited turns bypassing Stage 3 Gemma 4 translation.",
    )


DubbingOptions = PipelineOptions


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
    version: str = "2.0.0"
    mock_pipeline: bool
    cuda_available: bool
    gpu_name: str | None = None
    ffmpeg_available: bool
    venvs: dict[str, bool]


class LanguageOption(BaseModel):
    code: str
    label: str
    accents: list[str]


class StackComponentInfo(BaseModel):
    stage: StageName
    name: str
    model: str
    license: str
    description: str


class SubtitleDefaults(BaseModel):
    enable_subtitles: bool = True
    burn_subtitles: bool = False
    max_chars_per_line: int = 42
    max_lines: int = 2
    formats: list[str] = Field(default_factory=lambda: ["srt", "vtt"])


class ConfigDefaultsResponse(BaseModel):
    languages: list[LanguageOption]
    stack: list[StackComponentInfo]
    subtitles: SubtitleDefaults
    default_options: PipelineOptions
    mock_pipeline: bool


class SSEEvent(BaseModel):
    type: Literal["snapshot", "stage", "log", "completed", "failed", "heartbeat"]
    job_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    payload: dict[str, Any] = Field(default_factory=dict)


DEFAULT_STAGE_META: list[tuple[StageName, str]] = [
    (StageName.STEMS, "BS-RoFormer Stems"),
    (StageName.ASR, "Qwen3 ASR & Faces"),
    (StageName.TRANSLATE, "Gemma 4 Director"),
    (StageName.VOICE, "Zero-Accent Voice"),
    (StageName.LIPSYNC, "LatentSync 512x512"),
]


def initial_stages() -> list[StageState]:
    return [StageState(name=stage_name, label=label) for stage_name, label in DEFAULT_STAGE_META]
