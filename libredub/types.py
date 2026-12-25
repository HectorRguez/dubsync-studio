"""Core data types shared across Stages 1–5."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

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
    mix_room_tone: bool = True
