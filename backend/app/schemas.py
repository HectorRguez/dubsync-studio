"""Pydantic schemas for DubSync Studio v3 Serverless API & Single 4-Stage C++20/CUDA TBDub Stack."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

FaceSlot = Literal["auto", "left", "right"]
LipsyncPreset = Literal["quality", "balanced", "fast_crisp", "fast", "turbo"]


class JobStatus(str, Enum):
    AWAITING_PAYMENT = "awaiting_payment"
    QUEUED = "queued"
    RUNNING = "running"
    AWAITING_REVIEW = "awaiting_review"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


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
    speaker_x: float | None = Field(default=None, ge=0.0, le=1.0)
    translated_text: str | None = None
    delivery_style: str = Field(default="")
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
    speaker_x: float | None = Field(default=None, ge=0.0, le=1.0)
    delivery_style: str = Field(default="")
    energy_offset_db: float = Field(default=0.0, ge=-3.0, le=3.0)


class PipelineOptions(BaseModel):
    source_lang: str = Field(default="en", description="ISO-639-1 source language code")
    target_lang: str = Field(default="es", description="ISO-639-1 target language code")
    accent: str = Field(
        default="Spain (Castilian Madrid)",
        description="Target regional accent preset for Gemini 4 Hydrogen direction & Vertex TTS",
    )
    accent_style_prompt: str = Field(
        default="",
        description="Optional dialect, idiom, and delivery guidance for Stage 2 Director & Stage 3 TTS.",
    )
    multi_speaker: bool = Field(
        default=False,
        description="Enable Multi-Speaker Podcast/Interview Mode ([LEFT]/[RIGHT] attribution & active-span compositing).",
    )
    mix_room_tone: bool = Field(
        default=True,
        description="Mix Stage 1 preserved Music + SFX + Crowd Ambience stem under dubbed vocals.",
    )
    enable_voice_cloning: bool = Field(
        default=True,
        description=(
            "Clone each original speaker's voice without cross-lingual accent bleed "
            "(Setup B: OpenVoice v2 target-language anchor -> Fish Audio Drama 3)."
        ),
    )
    voice_cloning_engine: Literal["fish_drama3_hybrid", "openvoice_v2"] = Field(
        default="fish_drama3_hybrid",
        description=(
            "Voice cloning strategy when `enable_voice_cloning=True`: "
            "'fish_drama3_hybrid' (Setup B: 1-line OpenVoice v2 target-language anchor -> Fish Audio Drama 3 44.1 kHz) "
            "or 'openvoice_v2' (fast single-H100 OpenVoice v2 tone-color adaptation)."
        ),
    )
    voice_cloning_tau: float = Field(
        default=0.3,
        ge=0.1,
        le=0.7,
        description="OpenVoice v2 tone-color conversion temperature for anchor/clip adaptation (0.3 recommended).",
    )
    lipsync_preset: LipsyncPreset = Field(
        default="fast",
        description=(
            "Stage 5 TBDub V1.1 speed/quality preset: 'fast' (default; 8-step Teacher Scheduled 3->2->1 CFG + "
            "LightTAE W2.2 v2 decode, 2.27x, <=16.5 GB VRAM), 'fast_crisp' (8-step Teacher Scheduled 3->2->1 CFG, "
            "17 NFEs, full Wan2.2_VAE, 1.80x), 'balanced' (8-step Teacher, 24 NFEs, 1.38x), "
            "'quality' (12-step Teacher, 36 NFEs, full Wan2.2_VAE), or "
            "'turbo' (2-step V1.1 Student + LightTAE W2.2 v2 decode, ~11x faster / faster than real time, <=14.5 GB VRAM)."
        ),
    )
    target_lufs: float = Field(default=-16.0, ge=-24.0, le=-10.0)
    enable_subtitles: bool = Field(default=True)
    burn_subtitles: bool = Field(default=False)
    start_from_stage: StageName = Field(
        default=StageName.STEMS,
        description="First stage to run (reuse earlier stage artifacts when resuming).",
    )
    stop_after_stage: StageName | None = Field(
        default=None,
        description="Optional checkpoint stage (e.g. 'director' to pause and review/edit script before Voice & TBDub).",
    )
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


class JobTelemetry(BaseModel):
    engine_mode: str = "cpp20_cuda_l4"
    cold_start_s: float | None = None
    vertex_director_cost_usd: float = 0.0
    vertex_tts_cost_usd: float = 0.0
    l4_gpu_s: float = 0.0
    l4_estimated_cost_usd: float = 0.0
    ambience_leveler_applied: bool | None = None
    music_rms_db: float | None = None
    crowd_rms_db: float | None = None
    spans_rendered: int | None = None


class VoicePreviewRecord(BaseModel):
    speaker_id: str
    speaker_slot: FaceSlot = "auto"
    artifact_name: str
    voice_id: str = ""
    sample_text: str = ""
    casting_prompt: str = ""
    duration_s: float = 0.0
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class JobRecord(BaseModel):
    id: str
    filename: str
    status: JobStatus = JobStatus.QUEUED
    progress: float = Field(default=0.0, ge=0.0, le=100.0)
    current_stage: StageName | None = None
    error: str | None = None
    mock_mode: bool = False
    owner_uid: str = ""
    owner_email: str = ""
    source_gcs_object: str = ""
    queue_state: str | None = None
    queue_position: int | None = None
    # Per-minute billing (audioepub-style prepaid EUR balance / Stripe Checkout)
    duration_s: float = 0.0
    billed_minutes: int = 0
    price_cents: int = 0
    currency: str = "eur"
    paid: bool = False
    balance_used_cents: int = 0
    stripe_session_id: str = ""
    # Guided Step 1 (Voice Audition) & Step 2 (Script Approval)
    voice_previews: list[VoicePreviewRecord] = Field(default_factory=list)
    locked_voice_ids: dict[str, str] = Field(default_factory=dict)
    voice_approved: bool = False
    script_approved: bool = False
    options: PipelineOptions = Field(default_factory=PipelineOptions)
    stages: list[StageState] = Field(default_factory=list)
    segments: list[SpeechSegment] = Field(default_factory=list)
    speaker_casting: dict[str, str] = Field(default_factory=dict)
    artifacts: dict[str, str] = Field(default_factory=dict)
    artifact_urls: dict[str, str] = Field(default_factory=dict)
    telemetry: JobTelemetry = Field(default_factory=JobTelemetry)
    logs: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class SignUploadRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    content_type: str = Field(default="video/mp4")
    size_bytes: int | None = Field(default=None, ge=1)


class SignUploadResponse(BaseModel):
    upload_id: str
    gcs_object: str
    upload_url: str
    content_type: str
    expires_in_s: int = 1800


class CreateCloudJobRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    gcs_object: str = Field(min_length=1)
    duration_s: float | None = Field(default=None, ge=0.0)
    options: PipelineOptions = Field(default_factory=PipelineOptions)


class UpdatePlanRequest(BaseModel):
    segments: list[SpeechSegment] | None = None
    speaker_casting: dict[str, str] | None = None
    options: PipelineOptions | None = None
    voice_approved: bool | None = None
    script_approved: bool | None = None


class VoicePreviewRequest(BaseModel):
    speaker_id: str | None = None
    casting_prompt: str | None = None
    sample_text: str | None = None
    accent: str | None = None
    accent_style_prompt: str | None = None


class RunStagesRequest(BaseModel):
    start_from_stage: StageName = StageName.VOICE
    stop_after_stage: StageName | None = None


class TopUpPackInfo(BaseModel):
    id: str
    label: str
    amount_cents: int
    price_cents: int
    estimated_minutes: int
    currency: str = "eur"


class PricingModelInfo(BaseModel):
    price_per_minute_cents: int = 100
    interval_minutes: int = 1
    min_topup_cents: int = 500
    max_topup_cents: int = 10_000
    welcome_bonus_cents: int = 500
    currency: str = "eur"


class QuoteRequest(BaseModel):
    duration_s: float = Field(gt=0.0)


class QuoteResponse(BaseModel):
    duration_s: float
    estimated_minutes: int
    billed_minutes: int
    billing_units: int
    price_per_minute_cents: int
    price_cents: int
    balance_price_cents: int
    currency: str = "eur"
    balance_cents: int = 0
    balance_to_apply_cents: int = 0
    missing_cents: int = 0
    has_enough_balance: bool = True


class BalanceTopUpRequest(BaseModel):
    pack_id: str | None = None
    amount_cents: int | None = None


class BalanceVerifyRequest(BaseModel):
    session_id: str = Field(min_length=1)


class CheckoutResponse(BaseModel):
    paid: bool = False
    paid_with_balance: bool = False
    already_paid: bool = False
    balance_cents: int = 0
    checkout_url: str | None = None
    job: JobRecord | None = None


class AuthConfigResponse(BaseModel):
    auth_required: bool
    storage_backend: str
    billing_enabled: bool = False
    firebase: dict[str, str] = Field(default_factory=dict)


class AuthUserResponse(BaseModel):
    uid: str
    email: str
    name: str = ""
    picture: str = ""
    allowed: bool = True
    balance_cents: int = 0
    currency: str = "eur"
    welcome_bonus_granted: bool = False
    billing_enabled: bool = False
    stripe_enabled: bool = False
    pricing: PricingModelInfo = Field(default_factory=PricingModelInfo)
    topup_packs: list[TopUpPackInfo] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str = "3.0.0"
    storage_backend: str = "local"
    auth_required: bool = False
    mock_pipeline: bool
    cuda_available: bool
    gpu_name: str | None = None
    ffmpeg_available: bool
    cpp_engines: dict[str, bool] = Field(default_factory=dict)
    venvs: dict[str, bool] = Field(default_factory=dict)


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
    storage_backend: str = "local"
    billing_enabled: bool = False
    stripe_enabled: bool = False
    pricing: PricingModelInfo = Field(default_factory=PricingModelInfo)
    topup_packs: list[TopUpPackInfo] = Field(default_factory=list)


class SSEEvent(BaseModel):
    type: Literal["snapshot", "stage", "log", "completed", "failed", "heartbeat"]
    job_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    payload: dict[str, Any] = Field(default_factory=dict)


DEFAULT_STAGE_META: list[tuple[StageName, str]] = [
    (StageName.STEMS, "Audio Separation (C++20)"),
    (StageName.DIRECTOR, "Gemini 4 Director"),
    (StageName.VOICE, "Gemini 3.8 TTS"),
    (StageName.LIPSYNC, "TBDub V1.1 (GGML CUDA)"),
]


def initial_stages() -> list[StageState]:
    return [StageState(name=stage_name, label=label) for stage_name, label in DEFAULT_STAGE_META]
