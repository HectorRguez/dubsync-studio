"""Pydantic schemas for DubSync Studio v3 API and the single commercial-safe 4-stage TBDub stack."""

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
    DIRECTOR = "director"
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
    energy_offset_db: float = Field(default=0.0, ge=-3.0, le=3.0)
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
        description="Target regional accent preset for Gemini 4 Hydrogen direction & Vertex TTS",
    )
    accent_style_prompt: str = Field(
        default="",
        description=(
            "Optional free-form dialect, idiom, and delivery guidance passed to Stage 2 "
            "Gemini 4 Hydrogen Director and Stage 3 Gemini 3.8 Flash-Lite TTS Voice Design."
        ),
    )
    multi_speaker: bool = Field(
        default=False,
        description=(
            "Enable Multi-Speaker Podcast/Interview Mode: Gemini 4 Hydrogen visual+audio "
            "[LEFT]/[RIGHT] attribution, per-speaker Vertex TTS voices, and active-span "
            "Alibaba TBDub V1.1 compositing."
        ),
    )
    mix_room_tone: bool = Field(
        default=True,
        description="Mix Stage 1 preserved Music + SFX + Crowd Ambience stem under dubbed vocals.",
    )
    target_lufs: float = Field(default=-16.0, ge=-24.0, le=-10.0)
    enable_subtitles: bool = Field(default=True)
    burn_subtitles: bool = Field(default=False)
    segments_override: list[SegmentOverride] | None = Field(
        default=None,
        description="Optional human-in-the-loop edited turns bypassing Stage 2 Gemini 4 Hydrogen.",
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
    version: str = "3.0.0"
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
    (StageName.STEMS, "Audio Separation"),
    (StageName.DIRECTOR, "Gemini 4 Director"),
    (StageName.VOICE, "Gemini 3.8 TTS"),
    (StageName.LIPSYNC, "TBDub V1.1 Lip-Sync"),
]


def initial_stages() -> list[StageState]:
    return [StageState(name=stage_name, label=label) for stage_name, label in DEFAULT_STAGE_META]
