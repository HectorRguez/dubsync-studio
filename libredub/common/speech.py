"""Language speech-pace tables and vocal-tag text helpers."""

from __future__ import annotations

import re

# Typical spoken units per second: syllables, except morae (ja), syllable blocks (ko) and characters (zh)
_UNITS_PER_S: dict[str, float] = {
    "es": 6.9, "en": 5.2, "fr": 6.5, "de": 6.0, "it": 6.9, "pt": 5.9,
    "ja": 7.9, "ko": 6.6, "zh": 5.7,
}
_UNITS_PER_S_DEFAULT = 6.3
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


def _base_lang(target_lang: str) -> str:
    """Drop the region: "en-GB" and "en_gb" are spoken like "en"."""
    return re.split("[-_]", (target_lang or "").strip().lower())[0]


def get_speech_pace(target_lang: str) -> float:
    return _UNITS_PER_S.get(_base_lang(target_lang), _UNITS_PER_S_DEFAULT)


def estimate_speech_units(text: str, target_lang: str) -> float:
    """Estimate spoken syllables/morae/characters (plus internal pauses) for `text`, leaving out vocal tags."""
    rate = get_speech_pace(target_lang)
    lang = _base_lang(target_lang)

    plain = strip_vocal_tags(text or "")
    if not plain:
        return 0.0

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

    return max(1.0, round(spoken + pause_units, 1))
