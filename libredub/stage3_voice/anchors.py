"""Stage 3a — Bundled, brisk native target-language speaker anchors (zero fallback, zero GPU calls).

Each supported locale ships curated studio-clean male (`m`) and female (`f`) 24 kHz mono FLAC
recordings spoken at natural conversational cadence (see `libredub/assets/anchors/manifest.json`).
OpenVoice v2 then transfers the original actor's vocal timbre onto that native anchor (zero accent
bleed, zero sluggish TTS cadence).
"""

from __future__ import annotations

import functools
import json
import re
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping

from libredub.config import Settings
from libredub.stage3_voice.batching import TTSBatch

ANCHORS_DIR = Path(__file__).resolve().parents[1] / "assets" / "anchors"

_BASE_LANG_DEFAULTS: dict[str, str] = {
    "ar": "ar-EG",
    "ca": "ca-ES",
    "cmn": "zh-CN",
    "de": "de-DE",
    "en": "en-US",
    "es": "es-ES",
    "fr": "fr-FR",
    "hi": "hi-IN",
    "it": "it-IT",
    "ja": "ja-JP",
    "jp": "ja-JP",
    "ko": "ko-KR",
    "kr": "ko-KR",
    "nl": "nl-NL",
    "pl": "pl-PL",
    "pt": "pt-BR",
    "ru": "ru-RU",
    "sv": "sv-SE",
    "tr": "tr-TR",
    "zh": "zh-CN",
}

# Hints match from the start of a word, so "Mexican" counts as "mexic" but "Siberian" is not "iberian".
_ES_SPAIN_RE = re.compile(
    r"\b(spain|españa|espana|castilian|castellano|madrid|iberian|peninsular|es-es)",
    re.IGNORECASE,
)
_ES_LATAM_RE = re.compile(
    r"\b(latam|latin|mexic|méxic|colomb|argentin|chile|peru|perú|venezuel|ecuador|uruguay|paraguay|boliv|guatemal"
    r"|(afro)?(cuba|carib)|(419|(cd)?mx)\b)",
    re.IGNORECASE,
)
# The first region named wins. "English" alone is no hint: with tgt=en it only names the language.
_EN_REGION_RE = re.compile(
    r"\b(?:(?P<us>america|united states|new england|(?:u\.?s|usa)\b)"
    r"|british|britain|united kingdom|england|london|received pronunciation|scottish|scotland|irish|ireland"
    r"|welsh|wales|austral|new zealand|(?:u\.?k|gb|rp)\b)",
    re.IGNORECASE,
)

_FEMALE_RE = re.compile(
    r"\b(female|woman|women|girl|lady|alto|mezzo|soprano|mother|mom|daughter|sister|actress|feminine|mujer|chica|femenin[ao])\b",
    re.IGNORECASE,
)
_MALE_RE = re.compile(
    r"\b(male|man|men|boy|gentleman|baritone|tenor|bass|father|dad|son|brother|guy|actor|masculine|hombre|chico|var[oó]n|masculin[ao])\b",
    re.IGNORECASE,
)


@dataclass
class NativeAnchors:
    """One native-accent anchor audio file and its verbatim spoken text per speaker."""

    by_speaker: dict[str, tuple[Path, str]] = field(default_factory=dict)


@functools.lru_cache(maxsize=1)
def load_anchor_manifest() -> dict[str, dict[str, dict[str, str]]]:
    manifest_path = ANCHORS_DIR / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Bundled anchor manifest missing: {manifest_path}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def supported_anchor_locales() -> list[str]:
    return sorted(load_anchor_manifest().keys())


def resolve_anchor_locale(target_lang: str, accent: str = "") -> str:
    """Resolve `(target_lang, accent)` to an exact bundled locale key, or raise `ValueError`."""
    manifest = load_anchor_manifest()
    by_lower = {k.lower(): k for k in manifest}

    raw_lang = (target_lang or "").strip()
    norm = raw_lang.replace("_", "-").lower()
    acc = (accent or "").replace("_", "-")

    # 1. Exact locale match on target_lang (e.g. "es-ES", "es_419", "en-GB", "pt-BR")
    if norm in by_lower:
        return by_lower[norm]

    base = norm.split("-", 1)[0]

    # 2. Regional accent routing for languages with multiple bundled locales
    if base == "es":
        if _ES_SPAIN_RE.search(acc):
            return "es-ES"
        if _ES_LATAM_RE.search(acc):
            return "es-419"
        return _BASE_LANG_DEFAULTS["es"]

    if base == "en":
        region = _EN_REGION_RE.search(acc)
        if region and not region["us"]:
            return "en-GB"
        return _BASE_LANG_DEFAULTS["en"]

    # 3. Direct base-language mapping
    mapped = _BASE_LANG_DEFAULTS.get(base)
    if mapped and mapped in manifest:
        return mapped

    supported = ", ".join(sorted(manifest.keys()))
    raise ValueError(
        f"No bundled native anchor for target_lang={target_lang!r} (accent={accent!r}). "
        f"Supported locales: {supported}"
    )


def infer_speaker_gender(casting: str = "", visual: str = "") -> str:
    """Return `'f'` or `'m'` from speaker casting/visual descriptions (defaults to `'m'`)."""
    blob = f"{casting or ''} {visual or ''}".strip()
    if not blob:
        return "m"
    f_hits = len(_FEMALE_RE.findall(blob))
    m_hits = len(_MALE_RE.findall(blob))
    if f_hits > m_hits:
        return "f"
    if m_hits > f_hits:
        return "m"
    # Tie-breaker: check casting alone before visual
    if _FEMALE_RE.search(casting or ""):
        return "f"
    return "m"


def load_native_anchor(
    target_lang: str,
    accent: str = "",
    *,
    casting: str = "",
    visual: str = "",
) -> tuple[Path, str, str, str]:
    """Return `(flac_path, verbatim_text, locale, gender)` for a speaker from the bundled library."""
    manifest = load_anchor_manifest()
    locale = resolve_anchor_locale(target_lang, accent)
    gender = infer_speaker_gender(casting, visual)
    entry = manifest[locale].get(gender) or next(iter(manifest[locale].values()))
    audio_path = ANCHORS_DIR / entry["file"]
    if not audio_path.exists():
        raise FileNotFoundError(f"Bundled anchor audio missing: {audio_path}")
    return audio_path, entry["text"], locale, gender


def build_native_anchors(
    batches_by_speaker: dict[str, list[TTSBatch]],
    out_dir: Path,
    *,
    speaker_casting: Mapping[str, str],
    speaker_visuals: Mapping[str, str] | None = None,
    source_lang: str = "",
    target_lang: str,
    accent: str = "",
    accent_style_prompt: str = "",
    settings: Settings | None = None,
    log: Callable[[str], None] = lambda _m: None,
) -> NativeAnchors:
    """Select one bundled, natural-pace native anchor per speaker (no GPU, no fallback)."""
    del out_dir, source_lang, accent_style_prompt, settings
    if not batches_by_speaker:
        return NativeAnchors()

    visuals = speaker_visuals or {}
    by_speaker: dict[str, tuple[Path, str]] = {}
    for spk in sorted(batches_by_speaker):
        audio_path, text, locale, gender = load_native_anchor(
            target_lang,
            accent,
            casting=speaker_casting.get(spk, ""),
            visual=visuals.get(spk, ""),
        )
        log(f"[{spk}] Selected bundled native anchor {locale}_{gender} ({audio_path.name}).")
        by_speaker[spk] = (audio_path, text)
    return NativeAnchors(by_speaker=by_speaker)


def write_wav_bytes(audio_bytes: bytes, output_wav: Path) -> Path:
    """Write WAV or raw 24 kHz mono PCM16 bytes to a valid PCM16 WAV file."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    if audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        output_wav.write_bytes(audio_bytes)
        return output_wav

    with wave.open(str(output_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(audio_bytes)
    return output_wav


def safe_speaker_key(speaker_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", (speaker_id or "SPEAKER_00").strip()).strip("_")
    return cleaned or "SPEAKER_00"
