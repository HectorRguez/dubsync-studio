"""Stage 3 — Pause-preserving clause coalescing."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from libredub.types import SpeechSegment

@dataclass
class TTSBatch:
    """Coalesced continuous single-speaker utterance synthesized in one unbroken TTS take."""

    index: int  # anchor segment index (first segment in the batch)
    speaker_id: str
    start: float
    end: float
    text: str
    delivery_style: str
    energy_offset_db: float
    segments: tuple[SpeechSegment, ...]

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


_TAG_STRIP_RE = re.compile(r"<[^<>]{1,32}>")
# Latin, Chinese/Japanese, Arabic/Urdu and Hindi sentence marks, then any closing quotes (“ and « in German) or brackets
_SENTENCE_END_RE = re.compile(r"[.!?…。！？｡؟۔।][\s\"'”’“‘)\]」』）】»«]*$")


def _ends_sentence(text: str) -> bool:
    return bool(_SENTENCE_END_RE.search(_TAG_STRIP_RE.sub("", text)))


_NO_COMMA_AFTER_WORDS: frozenset[str] = frozenset({
    "a", "an", "the", "of", "to", "in", "with", "for", "on", "at", "by", "from",
    "that", "which", "who", "and", "or", "but", "as", "into", "about", "our", "your", "their", "my", "his", "her",
    "de", "del", "el", "la", "los", "las", "un", "una", "unos", "unas", "que", "y", "o", "con", "en", "por", "para", "al",
    "le", "les", "du", "des", "un", "une", "et", "ou", "dans", "pour", "avec", "sur", "au", "aux", "qui",
})


def _join_batch_texts(segs: Sequence[SpeechSegment]) -> str:
    pieces: list[str] = []
    for i, seg in enumerate(segs):
        txt = (seg.translated_text or seg.text).strip()
        if pieces:
            prev_seg = segs[i - 1]
            gap = seg.start - prev_seg.end
            prev_txt = pieces[-1]
            prev_plain = _TAG_STRIP_RE.sub("", prev_txt).rstrip()
            last_word = (prev_plain.split()[-1].strip(".,;:!?\"'”’()[]").lower()) if prev_plain.split() else ""
            # Real mid-sentence speaker pause (>= 0.55s) -> preserve as `<short pause>` inside one unbroken TTS take
            if gap >= 0.55 and not _ends_sentence(prev_txt):
                pieces[-1] = f"{prev_txt} <short pause>"
            # Brief breath (>= 0.28s) without punctuation -> add a light comma ONLY after content words (never "a," / "that,")
            elif (
                gap >= 0.28
                and prev_plain
                and not _ends_sentence(prev_txt)
                and prev_plain[-1] not in ",;:—-、，；：،؛"
                and last_word not in _NO_COMMA_AFTER_WORDS
            ):
                pieces[-1] = f"{prev_txt},"
        pieces.append(txt)
    return " ".join(pieces).strip()


def coalesce_tts_batches(
    segments: Sequence[SpeechSegment],
    *,
    min_pause_s: float = 0.35,
    max_batch_s: float = 15.0,
    max_mid_sentence_batch_s: float = 18.0,
    max_energy_jump_db: float = 1.5,
) -> list[TTSBatch]:
    """Merge micro-split same-speaker clauses into natural breath/sentence-bounded TTS batches.

    Coalesces per speaker so an overlapping cross-speaker backchannel (e.g. "Yeah!" / "En el aire")
    never slices another speaker's continuous sentence in half, while still splitting cleanly on
    real pauses (>= `min_pause_s` at sentence boundaries), intervening full turns by another speaker,
    large energy jumps, or comfortable duration ceilings.
    """
    ordered = sorted(segments, key=lambda s: (s.start, s.end, s.index))

    by_speaker: dict[str, list[SpeechSegment]] = {}
    for seg in ordered:
        by_speaker.setdefault(seg.speaker_id, []).append(seg)

    def _has_intervening_full_turn(spk_id: str, gap_start: float, gap_end: float) -> bool:
        """True if another speaker completed a distinct non-overlapping turn inside [gap_start, gap_end]."""
        if gap_end <= gap_start + 0.15:
            return False
        for other in ordered:
            if other.speaker_id == spk_id:
                continue
            if other.start >= gap_start - 0.05 and other.end <= gap_end + 0.05 and other.duration >= 0.25:
                return True
        return False

    all_groups: list[list[SpeechSegment]] = []
    for spk_id, spk_segs in by_speaker.items():
        groups: list[list[SpeechSegment]] = [[spk_segs[0]]]
        for nxt in spk_segs[1:]:
            cur_group = groups[-1]
            prev = cur_group[-1]
            gap = nxt.start - prev.end
            prev_text = (prev.translated_text or prev.text).strip()
            sent_complete = _ends_sentence(prev_text)
            merged_dur = nxt.end - cur_group[0].start
            avg_energy = sum(s.energy_offset_db for s in cur_group) / len(cur_group)
            energy_jump = abs(nxt.energy_offset_db - avg_energy)

            should_merge = False
            if energy_jump < max_energy_jump_db and not _has_intervening_full_turn(spk_id, prev.end, nxt.start):
                if not sent_complete and gap <= 1.25 and merged_dur <= max_mid_sentence_batch_s:
                    # Never slice mid-sentence across moderate speaker pauses (<= 1.25s); bridge with <short pause>
                    should_merge = True
                elif gap < min_pause_s and merged_dur <= max_batch_s:
                    # Micro-gap (< 0.35s) within one continuous thought -> keep in one vocal take
                    should_merge = True

            if should_merge:
                cur_group.append(nxt)
            else:
                groups.append([nxt])
        all_groups.extend(groups)

    batches: list[TTSBatch] = []
    for grp in all_groups:
        # Dominant emotional direction = delivery_style of the longest styled segment in the batch
        styled_segs = [s for s in grp if (s.delivery_style or "").strip()]
        dominant_style = (
            max(styled_segs, key=lambda s: s.duration).delivery_style.strip()
            if styled_segs
            else ""
        )
        total_w = sum(max(0.1, s.duration) for s in grp)
        weighted_energy = round(
            sum(s.energy_offset_db * max(0.1, s.duration) for s in grp) / max(0.1, total_w),
            2,
        )
        batches.append(
            TTSBatch(
                index=grp[0].index,
                speaker_id=grp[0].speaker_id,
                start=grp[0].start,
                end=grp[-1].end,
                text=_join_batch_texts(grp),
                delivery_style=dominant_style,
                energy_offset_db=max(-2.0, min(2.0, weighted_energy)),
                segments=tuple(grp),
            )
        )
    batches.sort(key=lambda b: (b.start, b.end, b.index))
    return batches
