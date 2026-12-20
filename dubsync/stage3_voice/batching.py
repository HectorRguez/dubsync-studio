"""Stage 3 — Pause-preserving clause coalescing and Drama 3 text/tag preparation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from dubsync.types import SpeechSegment

@dataclass
class TTSBatch:
    """Coalesced continuous single-speaker utterance synthesized in one unbroken TTS take."""

    index: int  # anchor segment index (first segment in the batch)
    speaker_id: str
    speaker_slot: str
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


def _ends_sentence(text: str) -> bool:
    plain = _TAG_STRIP_RE.sub("", text or "").rstrip(" \"'”’)]")
    return plain.endswith((".", "!", "?", "…"))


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
        if not txt:
            continue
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
                and prev_plain[-1] not in ",.;:!?—-"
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
    if not ordered:
        return []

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
                speaker_slot=grp[0].speaker_slot,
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


def _split_rewritten_text_across_segments(
    new_text: str,
    segs: Sequence[SpeechSegment],
) -> dict[int, str]:
    """Map a rewritten batch's `translated_text` cleanly back onto its constituent SpeechSegments."""
    cleaned = new_text.strip()
    if not segs or not cleaned:
        return {}
    if len(segs) == 1:
        return {segs[0].index: cleaned}
    words = cleaned.split()
    if len(words) <= len(segs):
        out: dict[int, str] = {}
        for i, seg in enumerate(segs):
            out[seg.index] = words[i] if i < len(words) else ""
        return {k: v for k, v in out.items() if v}

    weights = [max(0.1, float(s.duration)) for s in segs]
    total_w = sum(weights)
    out = {}
    cursor = 0
    for i, seg in enumerate(segs):
        if i == len(segs) - 1:
            chunk = words[cursor:]
        else:
            rem_segs = len(segs) - 1 - i
            rem_words = len(words) - cursor
            want = max(1, int(round(len(words) * (weights[i] / total_w))))
            take = min(want, max(1, rem_words - rem_segs))
            chunk = words[cursor : cursor + take]
            cursor += take
        out[seg.index] = " ".join(chunk).strip()
    return {k: v for k, v in out.items() if v}



def _clean_text_for_drama3(text: str) -> str:
    """Strip inline tags and brackets into clean verbatim speech text for anchor selection."""
    t = re.sub(r"\[[^\]]*\]", " ", text)
    t = re.sub(r"\s*<short pause>\s*", ", ", t, flags=re.IGNORECASE)
    t = re.sub(r"\s*<breath>\s*", ", ", t, flags=re.IGNORECASE)
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r",\s*,+", ",", t)
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)
    t = re.sub(r"([¡¿])\s+", r"\1", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _strip_scoped_tags_for_gemini_tts(text: str) -> str:
    """Unwrap Drama-3-only paired tags (`<whisper>`, `<emphasis>`) while keeping Gemini inline cues."""
    t = re.sub(r"</?(?:whisper|emphasis)>", "", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", t).strip()


_TARGET_LANG_ANCHOR_PAD: dict[str, str] = {
    "es": "Hoy vamos a repasar cada detalle paso a paso con total claridad y naturalidad.",
    "en": "Today we are going to walk through every detail clearly and naturally step by step.",
    "fr": "Aujourd'hui, nous allons passer en revue chaque détail avec clarté et naturel.",
    "de": "Heute gehen wir jedes Detail Schritt für Schritt klar und natürlich durch.",
    "pt": "Hoje vamos analisar cada detalhe passo a passo com toda a clareza e naturalidade.",
    "it": "Oggi vedremo ogni dettaglio passo dopo passo con grande chiarezza e naturalezza.",
    "zh": "今天我们将清晰自然地一步步了解每一个重要细节。",
    "ja": "今日はすべての重要なポイントをわかりやすく自然な口調で順番にご紹介します。",
    "ko": "오늘은 모든 중요한 내용을 자연스럽고 또렷하게 하나씩 살펴보겠습니다.",
}


def select_speaker_anchor_text(spk_batches: Sequence[TTSBatch], target_lang: str) -> str:
    """Pick a clean, complete-sentence ~5-8s target-language anchor text for Setup B cloning.

    Avoids mid-word/mid-sentence slicing (which causes onset stutters) and ensures speakers with
    only short exclamations still get a rich >=55-char anchor for high-fidelity Fish Drama 3 cloning.
    """
    lang_key = (target_lang or "en").strip().lower().split("-")[0].split("_")[0]
    min_chars = 22 if lang_key in {"zh", "ja", "ko"} else 55
    ideal_chars = 48 if lang_key in {"zh", "ja", "ko"} else 125
    max_chars = 95 if lang_key in {"zh", "ja", "ko"} else 230

    cleaned: list[str] = []
    for b in spk_batches:
        txt = _clean_text_for_drama3(b.text)
        if txt:
            cleaned.append(txt)

    # 1. Prefer a single COMPLETE sentence/batch already in the sweet spot [min_chars, max_chars]
    #    (avoiding trailing mid-sentence fragments like "... where I'd say, well" which trigger slow hesitant pacing)
    in_band = [t for t in cleaned if min_chars <= len(t) <= max_chars]
    if in_band:
        complete_in_band = [t for t in in_band if _ends_sentence(t)]
        pool = complete_in_band if complete_in_band else in_band
        return min(pool, key=lambda t: abs(len(t) - ideal_chars))

    # 2. If a single batch is longer than max_chars, cleanly take its first 1-2 complete sentences
    long_ones = [t for t in cleaned if len(t) > max_chars]
    if long_ones:
        best = long_ones[0]
        parts = re.split(r"(?<=[.!?。！？])\s+", best)
        acc = ""
        for p in parts:
            cand = f"{acc} {p}".strip() if acc else p.strip()
            if len(cand) <= max_chars:
                acc = cand
                if len(acc) >= min_chars:
                    return acc
            elif not acc:
                # Single very long clause: trim at comma/space boundary cleanly
                cut = p[:max_chars]
                comma = max(cut.rfind(","), cut.rfind("，"), cut.rfind(" "))
                return (cut[:comma] if comma >= min_chars else cut).strip().rstrip(",") + "."
        if acc:
            return acc

    # 3. Combine short batches up to max_chars on clean sentence boundaries
    combined = ""
    for t in cleaned:
        t_term = t if t[-1] in ".!?。！？" else f"{t}."
        cand = f"{combined} {t_term}".strip() if combined else t_term
        if len(cand) <= max_chars:
            combined = cand
        if len(combined) >= min_chars:
            return combined

    # 4. Speaker only has tiny lines (<min_chars): append a neutral native anchor sentence
    pad_sent = _TARGET_LANG_ANCHOR_PAD.get(lang_key, _TARGET_LANG_ANCHOR_PAD["en"])
    if combined:
        return f"{combined} {pad_sent}".strip()
    return pad_sent

