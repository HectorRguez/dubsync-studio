"""Language speech-pace tables and vocal-tag text helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class SpeechPace:
    """Typical spoken units per second for a language."""

    unit: str
    units_per_s: float


_SPEECH_PACE: dict[str, SpeechPace] = {
    "es": SpeechPace("syllables", 6.9),
    "en": SpeechPace("syllables", 5.2),
    "fr": SpeechPace("syllables", 6.5),
    "de": SpeechPace("syllables", 6.0),
    "it": SpeechPace("syllables", 6.9),
    "pt": SpeechPace("syllables", 5.9),
    "ja": SpeechPace("morae", 7.9),
    "ko": SpeechPace("syllable blocks", 6.6),
    "zh": SpeechPace("characters", 5.7),
}
_SPEECH_PACE_DEFAULT = SpeechPace("syllables", 6.3)
_COMMA_PAUSE_S = 0.15
_SENTENCE_PAUSE_S = 0.30

_ANGLE_TAG_RE = re.compile(r"<([^<>]{1,32})>")
_MULTI_SPACE_RE = re.compile(r"\s+")
_ALPHA_WORD_RE = re.compile(r"[a-zA-Záéíóúüñçàèìòùâêîôûäëïöœß']+")
_VOWEL_GROUP_RE = re.compile(r"[aeiouyáéíóúüàèìòùâêîôûäëïöœ]+", re.IGNORECASE)
_CJK_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")


def strip_vocal_tags(text: str) -> str:
    """Remove all `<...>` inline vocal/scoped tags for clean subtitle/caption display."""
    cleaned = _ANGLE_TAG_RE.sub(" ", text)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"([¡¿])\s+", r"\1", cleaned)
    return cleaned.strip()


def get_speech_pace(target_lang: str) -> SpeechPace:
    """Return the calibrated Stage 3 speech pace entry for `target_lang`."""
    return _SPEECH_PACE.get((target_lang or "").lower(), _SPEECH_PACE_DEFAULT)


def estimate_speech_units(text: str, target_lang: str) -> float:
    """Estimate spoken syllables/morae/characters (plus internal pauses and vocal tags) for `text`."""
    pace = get_speech_pace(target_lang)
    rate = pace.units_per_s
    lang = (target_lang or "").lower()

    tag_units = 0.0
    for m in _ANGLE_TAG_RE.finditer(text or ""):
        tag = _MULTI_SPACE_RE.sub(" ", m.group(1)).strip().lower()
        if tag == "laugh":
            tag_units += 0.55 * rate
        elif tag in ("chuckle", "sigh", "gasp"):
            tag_units += 0.40 * rate
        elif tag in ("breath", "short pause"):
            tag_units += 0.25 * rate

    plain = strip_vocal_tags(text or "")
    if not plain:
        return tag_units

    inner = plain.rstrip(" .!?…\"'”’)]")
    comma_count = inner.count(",") + inner.count(";")
    sent_count = inner.count(".") + inner.count("!") + inner.count("?")
    pause_units = comma_count * (_COMMA_PAUSE_S * rate) + sent_count * (_SENTENCE_PAUSE_S * rate)

    if lang in ("ja", "ko", "zh"):
        spoken = float(len(_CJK_CHAR_RE.findall(plain)))
        if spoken <= 0.0:
            spoken = float(len(plain.replace(" ", "")))
    else:
        spoken = 0.0
        for word in _ALPHA_WORD_RE.findall(plain):
            syls = len(_VOWEL_GROUP_RE.findall(word))
            if lang == "en" and syls > 1 and word.lower().endswith("e") and not word.lower().endswith("le"):
                syls -= 1
            spoken += max(1, syls)

    return max(1.0, round(spoken + pause_units + tag_units, 1))
