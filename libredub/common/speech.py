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

_ANGLE_TAG_RE = re.compile(r"<[^<>]{1,32}>")
# Python's \w leaves out the vowel signs of Hindi and Arabic, so they are listed here
_WORD_RE = re.compile(r"[^\W\d_][\w'’\u064b-\u0652\u0900-\u0963]*")
_SYLLABLE_RE = re.compile(
    r"[aeiouyáéíóúüàèìòùâêîôûäëïöœãõåąęı]+"  # Latin: a vowel group
    r"|[аеёиоуыэюя]"  # Cyrillic: each vowel, as Russian has no diphthongs
    # Hindi: a consonant carries its own vowel, except before a virama and at the end of a word
    r"|[\u0904-\u0914]|[\u0915-\u0939\u0958-\u095f](?!\u093c?(?:\u094d|$))"
    r"|[\u0621-\u064a][\u064b-\u0652]*[\u0621-\u064a]?"  # Arabic: about two letters, as short vowels are unwritten
    r"|[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]",  # Japanese, Chinese, Korean: each character
    re.IGNORECASE,
)
_UNITS_PER_DIGIT = 2.0  # "1999" is 5 syllables in English and 11 in Spanish


def strip_vocal_tags(text: str) -> str:
    """Remove all `<...>` inline vocal/scoped tags for clean subtitle/caption display."""
    # A tag before punctuation takes its spaces along, but one between tag and mark may be French ("<laugh> ?")
    cleaned = re.sub(rf"(?:\s*{_ANGLE_TAG_RE.pattern})+(?:(?=[,.;:!?])|\s+(?=[,.](?!\.)))", "", text)
    cleaned = _ANGLE_TAG_RE.sub(" ", cleaned)
    # One space each, but a French non-breaking space wins over the ones around it
    cleaned = re.sub(r"\s*([\u00a0\u202f])\s*|\s+", lambda m: m[1] or " ", cleaned).strip()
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

    spoken = _UNITS_PER_DIGIT * len(re.findall(r"\d", plain))
    for word in _WORD_RE.findall(plain):
        syls = len(_SYLLABLE_RE.findall(word))
        if lang == "en" and syls > 1 and word.lower().endswith("e") and not word.lower().endswith("le"):
            syls -= 1
        spoken += max(1, syls)

    return max(1.0, round(spoken + pause_units, 1))
