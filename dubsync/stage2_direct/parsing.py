"""Stage 2 — Speech pace tables, vocal-tag sanitization, and Hydrogen JSON response parsing."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Sequence

from dubsync.types import FaceSlot, SpeechSegment


VERTEX_HYDROGEN_MODEL_DEFAULT = "gemini-4-hydrogen"

_LANG_NAMES: dict[str, str] = {
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Chinese (Mandarin)",
}

@dataclass(frozen=True)
class SpeechPace:
    """How much text the Stage 3 voice says per second in one language."""

    unit: str  # what Hydrogen counts for the budget
    units_per_s: float
    also: str  # the same pace in a measure that is easier to eyeball
    timed_lines: tuple[tuple[float, str], ...]  # (seconds, line) as spoken by the voice


# Measured on `gemini-3.8-flash-lite-tts` the way `scripts/calibrate_speech_rate.py` does it: six
# differently cast voices per language over two runs, created with a moderate pace prompt like
# `voice.VOICE_PACE_PROMPT`, each saying the same lines, with silence trimmed the way Stage 3
# trims it. The rate is the middle of those voices. They differ:
# from one voice to the next by about 10% (an energetic casting is faster, a calm or older one
# slower), and one voice by about 10% from line to line. So a translation that hits its budget
# exactly still needs the Stage 3 tempo stretch on roughly one clause in three; no wording here
# removes that. Measure again when the TTS model or the pace prompt changes.
_SPEECH_PACE: dict[str, SpeechPace] = {
    "es": SpeechPace("syllables", 6.9, "about 3.5 words", (
        (1.2, "Me gusta mucho este lugar."),
        (2.4, "Hoy vamos a hablar de un tema muy importante."),
        (4.7, "Cuando empezamos este proyecto nadie pensaba que llegaríamos tan lejos en tan poco tiempo."),
    )),
    "en": SpeechPace("syllables", 5.2, "about 4 words", (
        (2.8, "Today we are going to talk about something important."),
        (3.4, "Honestly I did not expect to see so many people here this morning."),
        (4.8, "When we started this project nobody thought we would get this far in such a short amount of time."),
    )),
    "fr": SpeechPace("syllables", 6.5, "about 4 words", (
        (1.3, "J'aime vraiment beaucoup cet endroit."),
        (2.6, "Aujourd'hui nous allons parler d'un sujet très important."),
        (4.6, "Quand nous avons commencé ce projet personne ne pensait que nous irions aussi loin en si peu de temps."),
    )),
    "de": SpeechPace("syllables", 6.0, "about 3.5 words", (
        (1.7, "Mir gefällt dieser Ort wirklich sehr."),
        (2.1, "Heute sprechen wir über ein sehr wichtiges Thema."),
        (5.5, "Als wir dieses Projekt begonnen haben dachte niemand dass wir in so kurzer Zeit so weit kommen würden."),
    )),
    "it": SpeechPace("syllables", 6.9, "about 3 words", (
        (1.4, "Mi piace molto questo posto."),
        (2.4, "Oggi parliamo di un argomento molto importante."),
        (5.9, "Quando abbiamo iniziato questo progetto nessuno pensava che saremmo arrivati così lontano in così poco tempo."),
    )),
    "pt": SpeechPace("syllables", 5.9, "about 3 words", (
        (1.6, "Eu gosto muito deste lugar."),
        (2.8, "Hoje vamos falar de um assunto muito importante."),
        (5.4, "Quando começamos este projeto ninguém pensava que chegaríamos tão longe em tão pouco tempo."),
    )),
    "ja": SpeechPace("morae (one per kana of the reading)", 7.9, "about 7 written characters", (
        (1.6, "この場所がとても好きです。"),
        (3.5, "ファンはいつも次の回で何が起こるのか知りたがっています。"),
        (6.0, "このプロジェクトを始めたとき誰もこんなに短い時間でここまで来られるとは思っていませんでした。"),
    )),
    "ko": SpeechPace("syllable blocks", 6.6, "about 2.5 words", (
        (3.0, "오늘은 아주 중요한 주제에 대해 이야기하겠습니다."),
        (3.6, "팬들은 항상 다음 회에서 무슨 일이 일어날지 알고 싶어 합니다."),
        (5.7, "우리가 이 프로젝트를 시작했을 때 이렇게 짧은 시간에 여기까지 올 줄은 아무도 몰랐습니다."),
    )),
    "zh": SpeechPace("characters", 5.7, "", (
        (1.6, "我真的很喜欢这个地方。"),
        (2.6, "今天我们要聊一个非常重要的话题。"),
        (5.7, "我们刚开始做这个项目的时候谁也没想到能在这么短的时间里走这么远。"),
    )),
}
# A language that has not been measured gets the middle of the measured range and no timed lines.
_SPEECH_PACE_DEFAULT = SpeechPace("syllables", 6.3, "", ())
# Rests inside one clause, measured on real dubs of conversational speech: about 0.35s at a comma
# that marks a hesitation, a list or an aside (a light grammatical comma costs less) and about
# 0.7s at a full stop.
_COMMA_PAUSE_S = 0.35
_SENTENCE_PAUSE_S = 0.7
# Clause lengths shown in the "how much text fits" table.
_FIT_TABLE_SECONDS = (1.0, 2.0, 3.0, 4.5, 6.0)

_THINK_BLOCK_RE = re.compile(r"<(?:think|thought)>.*?</(?:think|thought)>", re.DOTALL | re.IGNORECASE)

# Verified non-speech inline vocal tags emitted by Hydrogen Director:
# - Standalone cues (`<laugh>`, `<chuckle>`, `<sigh>`, `<gasp>`, `<breath>`, `<short pause>`):
#   supported natively by Gemini TTS and translated to `[cue]` for Fish Audio Drama 3.
# - Paired word-level tags (`<whisper>...</whisper>`, `<emphasis>...</emphasis>`):
#   passed natively to Fish Audio Drama 3 and unwrapped cleanly for Gemini TTS / subtitles.
ALLOWED_VOCAL_TAGS: tuple[str, ...] = (
    "laugh",
    "chuckle",
    "sigh",
    "gasp",
    "breath",
    "short pause",
)
ALLOWED_SCOPED_TAGS: tuple[str, ...] = (
    "whisper",
    "emphasis",
)
_ALLOWED_VOCAL_TAG_SET = frozenset(ALLOWED_VOCAL_TAGS)
_VOCAL_TAG_ALIASES: dict[str, str] = {
    "laughs": "laugh",
    "laughing": "laugh",
    "laughter": "laugh",
    "giggle": "chuckle",
    "giggles": "chuckle",
    "chuckles": "chuckle",
    "chuckling": "chuckle",
    "snicker": "chuckle",
    "sighs": "sigh",
    "sighing": "sigh",
    "gasps": "gasp",
    "gasping": "gasp",
    "breaths": "breath",
    "inhale": "breath",
    "exhale": "breath",
    "pause": "short pause",
}
_ALLOWED_SCOPED_TAG_SET = frozenset(ALLOWED_SCOPED_TAGS)
_ANGLE_TAG_RE = re.compile(r"<([^<>]{1,32})>")
_MULTI_SPACE_RE = re.compile(r"\s+")


def sanitize_vocal_tags(text: str) -> str:
    """Normalize whitelisted inline vocal & balanced scoped tags, dropping unknown `<...>` markup."""
    balanced_scoped: set[str] = set()
    for tag in _ALLOWED_SCOPED_TAG_SET:
        opens = len(re.findall(rf"<{tag}>", text, flags=re.IGNORECASE))
        closes = len(re.findall(rf"</{tag}>", text, flags=re.IGNORECASE))
        if opens > 0 and opens == closes:
            balanced_scoped.add(tag)

    def _repl(match: re.Match[str]) -> str:
        inner = _MULTI_SPACE_RE.sub(" ", match.group(1)).strip().lower()
        canonical = _VOCAL_TAG_ALIASES.get(inner, inner)
        if canonical in _ALLOWED_VOCAL_TAG_SET:
            return f"<{canonical}>"
        is_close = inner.startswith("/")
        tag_name = inner[1:].strip() if is_close else inner
        if tag_name in balanced_scoped:
            return f"</{tag_name}>" if is_close else f"<{tag_name}>"
        return " "

    cleaned = _ANGLE_TAG_RE.sub(_repl, text)
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def strip_vocal_tags(text: str) -> str:
    """Remove all `<...>` inline vocal/scoped tags for clean subtitle/caption display."""
    cleaned = _ANGLE_TAG_RE.sub(" ", text)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    # Fix space before punctuation or after opening Spanish punctuation left by stripped tags
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"([¡¿])\s+", r"\1", cleaned)
    return cleaned.strip()



def _extract_json_payload(raw_content: str) -> object:
    cleaned = _THINK_BLOCK_RE.sub("", raw_content).strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        obj_match = re.search(r"(\{.*\})", cleaned, re.DOTALL)
        if not obj_match:
            raise
        return json.loads(obj_match.group(1))


def _normalize_slot(raw_slot: object, default_slot: FaceSlot = "auto") -> FaceSlot:
    val = str(raw_slot or "").strip().lower()
    if val in ("left", "l", "speaker_left"):
        return "left"
    if val in ("right", "r", "speaker_right"):
        return "right"
    if val == "auto":
        return "auto"
    return default_slot


def _parse_optional_x(raw_val: object) -> float | None:
    if raw_val is None or raw_val == "":
        return None
    try:
        val = float(raw_val)
    except (TypeError, ValueError):
        return None
    if val != val:  # NaN
        return None
    return round(max(0.0, min(1.0, val)), 3)


def parse_hydrogen_director_payload(
    raw_content: str,
    *,
    multi_speaker: bool = False,
) -> tuple[list[SpeechSegment], dict[str, str], dict[str, float]]:
    """Parse Gemini 4 Hydrogen Director JSON into (segments, speaker_casting, speaker_layout)."""
    parsed = _extract_json_payload(raw_content)

    speaker_casting: dict[str, str] = {}
    speaker_layout: dict[str, float] = {}
    if isinstance(parsed, dict):
        raw_casting = parsed.get("speaker_casting") or {}
        if isinstance(raw_casting, dict):
            for spk, desc in raw_casting.items():
                txt = str(desc or "").strip()
                if txt:
                    speaker_casting[str(spk).strip()] = txt
        raw_layout = parsed.get("speaker_layout") or {}
        if isinstance(raw_layout, dict):
            for spk, pos_val in raw_layout.items():
                px = _parse_optional_x(pos_val)
                if px is not None:
                    speaker_layout[str(spk).strip()] = px
        items = parsed.get("segments", [])
    elif isinstance(parsed, list):
        items = parsed
    else:
        raise ValueError("Gemini 4 Hydrogen Director response did not contain a JSON object or list.")

    if not isinstance(items, list) or not items:
        raise ValueError("Gemini 4 Hydrogen Director returned no spoken segments.")

    # Enforce consistent 1-to-1 speaker_id <-> speaker_slot mapping in multi-speaker mode
    slot_by_speaker: dict[str, FaceSlot] = {}
    if multi_speaker:
        votes: dict[str, dict[str, int]] = {}
        for item in items:
            if not isinstance(item, dict):
                continue
            spk = str(item.get("speaker_id") or "SPEAKER_00").strip() or "SPEAKER_00"
            raw_s = _normalize_slot(item.get("speaker_slot"), "auto")
            if raw_s in ("left", "right"):
                votes.setdefault(spk, {"left": 0, "right": 0})[raw_s] += 1

        # Deterministic assignment preserving majority vote per speaker (or speaker_layout side)
        ordered_spks = list(dict.fromkeys(
            (str(it.get("speaker_id") or "SPEAKER_00").strip() or "SPEAKER_00")
            for it in items
            if isinstance(it, dict)
        ))
        used_slots: set[str] = set()
        for idx, spk in enumerate(ordered_spks):
            v = votes.get(spk)
            if v and v["left"] != v["right"]:
                chosen: FaceSlot = "left" if v["left"] > v["right"] else "right"
            elif spk in speaker_layout:
                chosen = "left" if speaker_layout[spk] < 0.5 else "right"
            else:
                chosen = "left" if "left" not in used_slots else ("right" if "right" not in used_slots else ("left" if idx % 2 == 0 else "right"))
            slot_by_speaker[spk] = chosen
            used_slots.add(chosen)

    segments: list[SpeechSegment] = []
    for pos, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"Expected segment object at position {pos}.")
        start_s = max(0.0, float(item.get("start", 0.0)))
        end_s = max(start_s + 0.15, float(item.get("end", start_s + 1.0)))
        src_text = str(item.get("source_text") or item.get("text") or "").strip()
        tr_text = sanitize_vocal_tags(str(item.get("translated_text") or "").strip())
        if not tr_text:
            raise ValueError(f"Gemini 4 Hydrogen Director returned empty translated_text at index {pos}.")
        if not src_text:
            src_text = strip_vocal_tags(tr_text) or tr_text

        spk_id = str(item.get("speaker_id") or "SPEAKER_00").strip() or "SPEAKER_00"
        slot: FaceSlot = slot_by_speaker.get(spk_id, "auto") if multi_speaker else "auto"
        speaker_x = _parse_optional_x(item.get("speaker_x"))
        delivery_style = _MULTI_SPACE_RE.sub(" ", str(item.get("delivery_style") or "")).strip()[:120]
        raw_energy = float(item.get("energy_offset_db", 0.0) or 0.0)
        energy_db = round(max(-2.0, min(2.0, raw_energy)), 2)

        segments.append(
            SpeechSegment(
                index=pos,
                start=round(start_s, 3),
                end=round(end_s, 3),
                text=src_text,
                speaker_id=spk_id,
                speaker_slot=slot,
                speaker_x=speaker_x,
                translated_text=tr_text,
                delivery_style=delivery_style,
                energy_offset_db=energy_db,
            )
        )

    # Sort chronologically and re-index cleanly
    segments.sort(key=lambda s: (s.start, s.end, s.index))
    reindexed = [seg.model_copy(update={"index": idx}) for idx, seg in enumerate(segments)]
    return reindexed, speaker_casting, speaker_layout


def parse_hydrogen_speaker_visuals(raw_content: str) -> dict[str, str]:
    """Extract optional `speaker_visuals` map from a Gemini 4 Hydrogen Director JSON payload."""
    try:
        parsed = _extract_json_payload(raw_content)
    except Exception:
        return {}
    out: dict[str, str] = {}
    if isinstance(parsed, dict):
        raw_vis = parsed.get("speaker_visuals") or {}
        if isinstance(raw_vis, dict):
            for spk, desc in raw_vis.items():
                txt = str(desc or "").strip()
                if txt:
                    out[str(spk).strip()] = txt
    return out


def parse_hydrogen_voice_refs(
    raw_content: str,
    *,
    max_duration_s: float | None = None,
) -> dict[str, list[float]]:
    """Extract optional `speaker_voice_refs` (`{SPEAKER_XX: [start_s, end_s]}`) chosen by Gemini 4 Hydrogen."""
    try:
        parsed = _extract_json_payload(raw_content)
    except Exception:
        return {}
    if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
        parsed = parsed[0]
    out: dict[str, list[float]] = {}
    if isinstance(parsed, dict):
        raw_refs = parsed.get("speaker_voice_refs") or {}
        if isinstance(raw_refs, dict):
            for spk, span in raw_refs.items():
                if not isinstance(span, (list, tuple)) or len(span) < 2:
                    continue
                try:
                    a = max(0.0, float(span[0]))
                    b = float(span[1])
                except (TypeError, ValueError):
                    continue
                if max_duration_s is not None and max_duration_s > 0:
                    b = min(float(max_duration_s), b)
                if b - a < 0.6:
                    continue
                if b - a > 9.5:
                    b = a + 9.5
                out[str(spk).strip()] = [round(a, 3), round(b, 3)]
    return out


_ALPHA_WORD_RE = re.compile(r"[a-zA-Záéíóúüñçàèìòùâêîôûäëïöœß']+")
_VOWEL_GROUP_RE = re.compile(r"[aeiouyáéíóúüàèìòùâêîôûäëïöœ]+", re.IGNORECASE)
_CJK_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")


def get_speech_pace(target_lang: str) -> SpeechPace:
    """Return the calibrated Stage 3 speech pace entry for `target_lang`."""
    return _SPEECH_PACE.get((target_lang or "").lower(), _SPEECH_PACE_DEFAULT)


def estimate_speech_units(text: str, target_lang: str) -> float:
    """Estimate spoken syllables/morae/characters (plus internal pauses and vocal tags) for `text`."""
    pace = get_speech_pace(target_lang)
    rate = pace.units_per_s
    lang = (target_lang or "").lower()

    # Count inline vocal tags first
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

    # Internal punctuation pauses (ignore terminal punctuation at the very end)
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
            # English silent trailing 'e' correction
            if lang == "en" and syls > 1 and word.lower().endswith("e") and not word.lower().endswith("le"):
                syls -= 1
            spoken += max(1, syls)

    return max(1.0, round(spoken + pause_units + tag_units, 1))
