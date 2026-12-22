"""Core data types shared across Stages 1–5."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

FaceSlot = Literal["auto", "left", "right"]


@dataclass
class SpeechSegment:
    """A pause-aligned speech clause produced by Stage 2 and timed by Stage 3."""

    index: int
    start: float
    end: float
    text: str
    speaker_id: str = "SPEAKER_00"
    speaker_slot: FaceSlot = "auto"
    speaker_x: float | None = None
    translated_text: str | None = None
    delivery_style: str = ""
    energy_offset_db: float = 0.0
    placed_start: float | None = None
    placed_end: float | None = None

    @property
    def duration(self) -> float:
        return max(0.0, float(self.end) - float(self.start))

    def model_dump(self) -> dict[str, Any]:
        return asdict(self)

    def model_copy(self, *, update: dict[str, Any] | None = None) -> "SpeechSegment":
        return replace(self, **(update or {}))


@dataclass(frozen=True)
class AlignedClip:
    """A synthesized audio clip aligned to its exact timeline position."""

    index: int
    start_s: float
    end_s: float
    audio_path: Path
    applied_atempo: float = 1.0
    speaker_id: str = ""


@dataclass(frozen=True)
class DubOptions:
    """User-facing options for a dubbing run."""

    source_lang: str = "en"
    target_lang: str = "es"
    accent: str = "Spain (Castilian Madrid)"
    accent_style_prompt: str = ""
    multi_speaker: bool = True
    mix_room_tone: bool = True
    enable_subtitles: bool = True
    burn_subtitles: bool = False
    script_vtt: Path | None = None
    nle_bundle: bool = False
