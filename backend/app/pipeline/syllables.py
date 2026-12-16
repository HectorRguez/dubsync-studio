"""Zero-dependency MIT spoken-syllable & dubbing-budget counter.

Replaces error-prone LLM mental syllable counting with deterministic <1 ms spoken
syllable, internal-pause, and vocal-tag unit accounting aligned with `director.py`'s
`build_timing_rules` rates across EN, ES, FR, DE, IT, PT, ZH, JA, and KO.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Sequence

# Matches `director.py` empirically measured speaking rates (units/s) and pause durations
SPEAKING_RATES: dict[str, float] = {
    "es": 6.9,
    "en": 5.2,
    "fr": 6.5,
    "de": 6.0,
    "it": 6.9,
    "pt": 5.9,
    "ja": 7.9,
    "zh": 5.7,
    "ko": 6.6,
}
_DEFAULT_RATE = 6.3

_COMMA_PAUSE_S = 0.35
_SENTENCE_PAUSE_S = 0.70
_LAUGH_TAG_S = 0.55
_MEDIUM_TAG_S = 0.40
_SHORT_TAG_S = 0.25

_DELIVERY_PREFIX_RE = re.compile(r"^\s*\[[^\]]{1,120}\]\s*")
_SCOPED_TAG_RE = re.compile(r"</?(?:whisper|emphasis)\s*>", re.IGNORECASE)
_VOCAL_TAG_RE = re.compile(
    r"[<\[]\s*(laugh|laughter|chuckle|sigh|gasp|breath|short pause)\s*[>\]]",
    re.IGNORECASE,
)
_ANY_ANGLE_TAG_RE = re.compile(r"<[^>]+>")
_TOKEN_RE = re.compile(r"[0-9]+(?:[.,][0-9]+)*|[A-Za-zÀ-ÖØ-öø-ÿŒœÆæ']+|[一-龥ぁ-んァ-ヶー가-힣]+")

# CJK / Kana / Hangul ranges
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\uac00-\ud7af]")
_KANA_CHAR_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff]")
_SMALL_KANA = set("ぁぃぅぇぉゃゅょゎっァィゥェォャュョヮッヵヶ")

# Common English spoken-syllable overrides (irregular silent vowels / acronyms)
_EN_EXCEPTIONS: dict[str, int] = {
    "a": 1,
    "i": 1,
    "actually": 3,
    "area": 3,
    "basically": 3,
    "beautiful": 3,
    "being": 2,
    "business": 2,
    "camera": 2,
    "chocolate": 2,
    "comfortable": 3,
    "different": 2,
    "evening": 2,
    "every": 2,
    "everyone": 3,
    "everything": 3,
    "everywhere": 3,
    "family": 2,
    "favorite": 2,
    "finally": 3,
    "fire": 1,
    "generally": 3,
    "going": 2,
    "hour": 1,
    "hours": 1,
    "idea": 3,
    "interesting": 3,
    "iss": 3,
    "little": 2,
    "maybe": 2,
    "memory": 3,
    "nasa": 2,
    "natural": 2,
    "naturally": 3,
    "nearly": 2,
    "only": 2,
    "our": 1,
    "ours": 1,
    "people": 2,
    "probably": 3,
    "quiet": 2,
    "ready": 2,
    "real": 1,
    "really": 2,
    "rockstar": 2,
    "science": 2,
    "several": 2,
    "should": 1,
    "could": 1,
    "would": 1,
    "sure": 1,
    "their": 1,
    "there": 1,
    "they're": 1,
    "though": 1,
    "thought": 1,
    "through": 1,
    "today": 2,
    "truly": 2,
    "us": 2,
    "usa": 3,
    "usually": 3,
    "very": 2,
    "video": 3,
    "we're": 1,
    "where": 1,
    "world": 1,
    "you're": 1,
    "you've": 1,
}

# Acronyms commonly pronounced letter-by-letter across languages
_ACRONYM_SYLLABLES: dict[str, int] = {
    "iss": 3,
    "nasa": 2,
    "eeuu": 4,
    "onu": 2,
    "fbi": 3,
    "cia": 3,
    "ai": 2,
    "ia": 2,
    "ceo": 3,
    "gdp": 3,
    "pib": 1,
}


def _norm_lang(lang: str) -> str:
    return (lang or "en").strip().lower().split("-")[0].split("_")[0]


def _count_number_syllables(token: str, lang: str) -> int:
    """Rough spoken syllable estimate for standalone numerals (e.g., 10, 2026, 3.5)."""
    digits = re.sub(r"[^0-9]", "", token)
    if not digits:
        return 1
    try:
        val = int(digits)
    except ValueError:
        return max(1, len(digits))
    if val == 0:
        return 2 if lang in ("en", "es", "fr") else 1
    if val < 10:
        if lang == "es":
            return {1: 2, 2: 1, 3: 1, 4: 2, 5: 2, 6: 1, 7: 2, 8: 2, 9: 2}.get(val, 2)
        if lang == "fr":
            return {1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1, 7: 1, 8: 1, 9: 1}.get(val, 1)
        return {7: 2}.get(val, 1)
    if val < 20:
        if lang == "es":
            return 1 if val == 10 else (2 if val <= 15 else 3)
        if lang == "fr":
            return 1 if val <= 16 else 2
        return 1 if val in (10, 12) else (3 if val == 11 else 2)
    if val < 100:
        tens, ones = divmod(val, 10)
        if lang == "es":
            return (2 if tens == 2 else 3) + (0 if ones == 0 else 2)
        if lang == "fr":
            return (1 if tens in (2, 3, 4, 5, 6) else 2) + (0 if ones == 0 else 1)
        return (2 if tens != 7 else 3) + (0 if ones == 0 else 1)
    if 1900 <= val <= 2099:
        return 4 if lang == "en" else (4 if lang == "fr" else 5)
    return max(2, min(8, len(digits) + 1))


def _count_es_word(word: str) -> int:
    """Deterministic RAE Spanish syllabification (diphthongs, triphthongs, hiatus, silent u/h)."""
    w = word.lower().strip("'")
    if not w:
        return 0
    if w in _ACRONYM_SYLLABLES:
        return _ACRONYM_SYLLABLES[w]
    # Treat trailing/standalone 'y' as vowel ('y', 'hoy', 'muy', 'rey')
    if w == "y":
        return 1
    # Remove silent u in que/qui/gue/gui (keep güe/güi!)
    w = re.sub(r"([qg])u([eéií])", r"\1\2", w)
    # Remove silent h (does not prevent diphthong/hiatus in speech)
    w = w.replace("h", "")
    # Trailing y acts as weak vowel 'i'
    if w.endswith("y"):
        w = w[:-1] + "i"

    strong = set("aeoáéóíú")  # accented í/ú act as strong (hiatus nuclei)
    weak = set("iuü")
    vowels = strong | weak

    # Scan vowel clusters and count syllabic nuclei
    count = 0
    i = 0
    n = len(w)
    while i < n:
        if w[i] not in vowels:
            i += 1
            continue
        j = i
        while j < n and w[j] in vowels:
            j += 1
        cluster = w[i:j]
        # Count nuclei inside this contiguous vowel cluster
        # Every strong/accented-weak vowel starts a nucleus; consecutive strong vowels split (hiatus)
        # Weak + strong (+ weak) merges into 1 diphthong/triphthong; weak+weak merges unless identical
        k = 0
        clen = len(cluster)
        while k < clen:
            c = cluster[k]
            if c in weak:
                # Weak followed by strong -> diphthong (consume both, plus optional trailing weak)
                if k + 1 < clen and cluster[k + 1] in strong:
                    count += 1
                    k += 2
                    if k < clen and cluster[k] in weak:
                        k += 1
                # Weak followed by different weak -> diphthong ('ciudad', 'cuidado', 'muy')
                elif k + 1 < clen and cluster[k + 1] in weak and cluster[k + 1] != c:
                    count += 1
                    k += 2
                else:
                    count += 1
                    k += 1
            else:
                # Strong vowel (or accented í/ú): consumes following unstressed weak (falling diphthong)
                count += 1
                k += 1
                if k < clen and cluster[k] in weak:
                    # Only attach weak if it isn't immediately before another strong vowel
                    if not (k + 1 < clen and cluster[k + 1] in strong):
                        k += 1
        i = j

    return max(1, count)


def _count_fr_word(word: str) -> int:
    """Spoken-dubbing French syllable counter (drops silent final -e/-es/-ent & qu/gu silent u)."""
    w = word.lower()
    # Handle elisions like "l'eau", "j'adore", "c'est", "qu'un", "d'accord", "t'es"
    if "'" in w:
        parts = [p for p in w.split("'") if p]
        if len(parts) > 1:
            # Leading single-consonant clitic ("l'", "d'", "j'", "c'", "t'", "n'", "s'", "m'", "qu'") = 0 extra
            rest = [p for idx, p in enumerate(parts) if not (idx < len(parts) - 1 and p in {"c", "d", "j", "l", "m", "n", "qu", "s", "t"})]
            if not rest:
                return 1
            return sum(_count_fr_word(p) for p in rest)
        w = w.replace("'", "")
    if not w:
        return 0
    if w in _ACRONYM_SYLLABLES:
        return _ACRONYM_SYLLABLES[w]

    # Monosyllabic clitics with pronounced e ('le', 'de', 'je', 'ce', 'ne', 'me', 'te', 'se', 'que')
    if w in {"le", "de", "je", "ce", "ne", "me", "te", "se", "que", "les", "des", "ces", "mes", "tes", "ses", "est", "es", "et"}:
        return 1

    # Silent u in qu / gu before vowel
    w = re.sub(r"([qg])u([aeiouyàâäéèêëîïôöùûüœæ])", r"\1\2", w)

    # Drop silent final -ent on verbs/plurals when preceded by consonant and word already has a vowel earlier
    # (keep 'cent', 'vent', 'lent', 'dent', 'ment', 'sent', 'gent', 'trente' handled via stem vowel check)
    vowels_re = re.compile(r"[aeiouyàâäéèêëîïôöùûüœæ]+")
    if len(w) > 4 and w.endswith("ent"):
        stem = w[:-3]
        # Avoid stripping adverbs ending in -ment ('vraiment', 'seulement', 'environ') or '-ient'
        if not w.endswith("ment") and not stem.endswith(("i", "a", "e", "o", "u")) and vowels_re.search(stem):
            w = stem
    elif len(w) > 2 and w.endswith("es") and not w.endswith(("ées", "ies", "ues", "oues")):
        stem = w[:-2]
        if vowels_re.search(stem):
            w = stem
    elif len(w) > 2 and w.endswith("e") and not w.endswith(("ée", "ie", "ue", "oue")):
        stem = w[:-1]
        if vowels_re.search(stem):
            w = stem

    # Count vowel groups, splitting clear French hiatuses (éa, éo, éi, ée, aé, oé, ié, io in -tion/-sion kept 1)
    groups = vowels_re.findall(w)
    count = 0
    for g in groups:
        count += 1
        # Split true multi-syllable vowel sequences like 'aé', 'éa', 'éo', 'ée', 'oé', 'ia' (not in -tion)
        if re.search(r"[éèê][aeio]|[aeo][éèê]", g):
            count += 1
        elif len(g) >= 2 and g in ("ia", "ié", "io", "iu", "ua", "ué") and not w.endswith(("tion", "sion", "tions", "sions")):
            # Common spoken syneresis keeps 'bien', 'rien', 'dix', 'puis', 'lui' = 1; 'di-a-na' = 3
            if g in ("ia", "ié", "ua", "ué"):
                count += 1

    return max(1, count)


def _count_en_word(word: str) -> int:
    """Spoken English syllable counter (exceptions + silent-e / -ed / -le / hiatus rules)."""
    w = word.lower()
    if w in _EN_EXCEPTIONS:
        return _EN_EXCEPTIONS[w]
    if w in _ACRONYM_SYLLABLES:
        return _ACRONYM_SYLLABLES[w]

    # Possessive / contractions
    clean = w.replace("'", "")
    if clean in _EN_EXCEPTIONS:
        return _EN_EXCEPTIONS[clean]
    if not clean:
        return 0
    if len(clean) <= 3:
        return 1

    # Strip silent trailing 'e' (but preserve syllabic consonant+'le' like 'table', 'people', 'handle')
    stem = clean
    if stem.endswith("es") and not re.search(r"(s|sh|ch|x|z|ge|ce)es$", stem):
        if len(stem) > 3:
            stem = stem[:-2]
    elif stem.endswith("ed") and not re.search(r"[td]ed$", stem):
        if len(stem) > 3:
            stem = stem[:-2]
    elif stem.endswith("e") and not stem.endswith("le"):
        stem = stem[:-1]
    elif stem.endswith("le") and len(stem) > 2 and stem[-3] in "aeiouy":
        stem = stem[:-1]

    # Remove silent u after q/g before vowel ('quick', 'guess', 'guard')
    stem = re.sub(r"([qg])u([aeiouy])", r"\1\2", stem)

    groups = re.findall(r"[aeiouy]+", stem)
    count = len(groups)

    # Common English hiatuses inside single vowel clusters ('ia', 'io' outside -tion/-sion, 'eo', 'ua', 'iu')
    for g in groups:
        if any(pair in g for pair in ("ia", "eo", "ua", "iu", "ao", "oe")):
            if not (g in ("ia", "io") and re.search(r"(?:tion|sion|cial|tial|cious|tious)", clean)):
                count += 1
        elif "io" in g and not re.search(r"(?:tion|sion|cion|gion)", clean):
            count += 1

    # Syllabic '-ism' ('realism' +1)
    if clean.endswith("ism"):
        count += 1

    return max(1, count)


def _count_generic_latin_word(word: str, lang: str) -> int:
    """Fallback vowel-group counter for DE / IT / PT and other Latin-script languages."""
    w = unicodedata.normalize("NFC", word.lower()).replace("'", "")
    if not w:
        return 0
    if w in _ACRONYM_SYLLABLES:
        return _ACRONYM_SYLLABLES[w]
    w = re.sub(r"([qg])u([eéií])", r"\1\2", w)
    groups = re.findall(r"[aeiouyàáâãäåèéêëìíîïòóôõöùúûüýÿœæ]+", w)
    count = len(groups)
    # In IT/PT/DE, consecutive strong vowels often split ('aé', 'ao', 'eo', 'ía')
    for g in groups:
        if re.search(r"[íú][aeo]|[aeo][íú]|a[eo]|e[ao]|o[ae]", g):
            count += 1
    return max(1, count)


def count_word_syllables(word: str, lang: str = "en") -> int:
    """Count spoken syllables/units for a single word token in `lang`."""
    if not word:
        return 0
    lg = _norm_lang(lang)

    # CJK / Kana / Hangul tokens
    cjk_hits = len(_CJK_CHAR_RE.findall(word))
    kana_hits = sum(1 for ch in _KANA_CHAR_RE.findall(word) if ch not in _SMALL_KANA)
    if cjk_hits or kana_hits:
        return max(1, cjk_hits + kana_hits)

    # Numeric tokens
    if word[0].isdigit():
        return _count_number_syllables(word, lg)

    # All-caps short acronyms (2–4 chars, e.g. "FBI", "ISS", "GDP")
    if word.isupper() and 2 <= len(word) <= 4 and word.isalpha():
        low = word.lower()
        if low in _ACRONYM_SYLLABLES:
            return _ACRONYM_SYLLABLES[low]
        if not re.search(r"[AEIOU]", word):
            return len(word)

    if lg == "es":
        return _count_es_word(word)
    if lg == "fr":
        return _count_fr_word(word)
    if lg == "en":
        return _count_en_word(word)
    return _count_generic_latin_word(word, lg)


def _pause_and_tag_weights(lang: str) -> dict[str, int]:
    """Compute discrete pause/tag unit weights matching `director.py:build_timing_rules`."""
    rate = SPEAKING_RATES.get(_norm_lang(lang), _DEFAULT_RATE)
    return {
        "comma": max(1, round(_COMMA_PAUSE_S * rate)),
        "sentence": max(2, round(_SENTENCE_PAUSE_S * rate)),
        "laugh": max(1, round(_LAUGH_TAG_S * rate)),
        "medium_tag": max(1, round(_MEDIUM_TAG_S * rate)),
        "short_tag": max(1, round(_SHORT_TAG_S * rate)),
    }


def count_dubbing_units(
    text: str,
    lang: str = "en",
    *,
    include_pauses: bool = True,
    include_tags: bool = True,
) -> dict[str, int]:
    """Count spoken syllables + internal pause units + Drama 3 vocal-tag units for a clause.

    Strips leading `[delivery_style]` brackets and `<whisper>`/`<emphasis>` scope markers so
    acting markup never inflates spoken syllable counts.
    """
    raw = (text or "").strip()
    if not raw:
        return {
            "spoken_syllables": 0,
            "pause_units": 0,
            "tag_units": 0,
            "total_units": 0,
            "word_count": 0,
        }

    weights = _pause_and_tag_weights(lang)

    # 1. Strip optional leading [delivery_style]
    cleaned = _DELIVERY_PREFIX_RE.sub("", raw)
    # 2. Strip scoped tags (<whisper>, </whisper>, <emphasis>, </emphasis>)
    cleaned = _SCOPED_TAG_RE.sub("", cleaned)

    # 3. Extract & score standalone vocal/pause tags (<laugh>, <chuckle>, <short pause>, etc.)
    tag_units = 0
    if include_tags:
        for m in _VOCAL_TAG_RE.finditer(cleaned):
            tag = m.group(1).strip().lower()
            if tag in ("laugh", "laughter"):
                tag_units += weights["laugh"]
            elif tag in ("chuckle", "sigh", "gasp"):
                tag_units += weights["medium_tag"]
            else:
                tag_units += weights["short_tag"]
    cleaned = _VOCAL_TAG_RE.sub(" ", cleaned)
    cleaned = _ANY_ANGLE_TAG_RE.sub(" ", cleaned).strip()

    # 4. Internal punctuation pauses (punctuation at the very end of the clause counts 0)
    pause_units = 0
    if include_pauses and cleaned:
        interior = cleaned.rstrip(" .,!?;:…\"'”’»)")
        # Collapse ellipses/repeated marks so "..." counts as one sentence break, not three
        interior_norm = re.sub(r"[.!?…]+", ".", interior)
        # Ignore decimal points inside numbers like "3.5"
        interior_norm = re.sub(r"(?<=\d)\.(?=\d)", "", interior_norm)
        commas = interior_norm.count(",") + interior_norm.count("、") + interior_norm.count(";")
        sent_breaks = (
            interior_norm.count(".")
            + interior_norm.count("。")
            + interior_norm.count("！")
            + interior_norm.count("？")
        )
        pause_units = commas * weights["comma"] + sent_breaks * weights["sentence"]

    # 5. Spoken syllables across all word/number/CJK tokens
    tokens = _TOKEN_RE.findall(cleaned)
    spoken_syllables = sum(count_word_syllables(tok, lang) for tok in tokens)

    total_units = spoken_syllables + pause_units + tag_units
    return {
        "spoken_syllables": spoken_syllables,
        "pause_units": pause_units,
        "tag_units": tag_units,
        "total_units": total_units,
        "word_count": len(tokens),
    }


def compute_clause_budget(duration_s: float, lang: str) -> int:
    """Compute target `syllable_budget = max(1, round(duration_s * rate))`."""
    rate = SPEAKING_RATES.get(_norm_lang(lang), _DEFAULT_RATE)
    return max(1, round(max(0.1, float(duration_s)) * rate))


def evaluate_segments_budget(
    segments: Sequence[dict[str, Any]],
    target_lang: str,
    *,
    low_ratio: float = 0.88,
    high_ratio: float = 1.12,
    pass2_low: float = 0.82,
    pass2_high: float = 1.18,
) -> dict[str, Any]:
    """Deterministically audit a list of translated segments against their syllable budgets.

    Returns aggregate accuracy metrics plus exact per-clause repair directives for any
    out-of-band clause outside `[low_ratio, high_ratio]`.
    """
    rows: list[dict[str, Any]] = []
    repairs: list[dict[str, Any]] = []
    abs_errs: list[float] = []
    pass2_oob = 0

    for idx, seg in enumerate(segments):
        text = str(seg.get("translated_text") or "")
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", start))
        dur = max(0.1, end - start)
        budget = int(seg.get("syllable_budget") or 0) or compute_clause_budget(dur, target_lang)

        counts = count_dubbing_units(text, target_lang)
        measured = counts["total_units"]
        ratio = measured / float(max(1, budget))
        err = abs(measured - budget) / float(max(1, budget))
        abs_errs.append(err)

        is_pass2_oob = ratio < pass2_low or ratio > pass2_high
        if is_pass2_oob:
            pass2_oob += 1

        row = {
            "index": idx,
            "start": round(start, 2),
            "end": round(end, 2),
            "budget": budget,
            "measured": measured,
            "spoken_syllables": counts["spoken_syllables"],
            "pause_units": counts["pause_units"],
            "tag_units": counts["tag_units"],
            "ratio": round(ratio, 3),
            "abs_err": round(err, 4),
            "pass2_oob": is_pass2_oob,
        }
        rows.append(row)

        if ratio < low_ratio or ratio > high_ratio:
            delta = measured - budget
            tol = max(1, round(budget * 0.10))
            if delta > 0:
                action = f"TOO LONG by ~{delta} units (trim ~{delta} syllables)"
            else:
                action = f"TOO SHORT by ~{-delta} units (expand by ~{-delta} syllables)"
            repairs.append(
                {
                    **row,
                    "source_text": str(seg.get("source_text") or ""),
                    "translated_text": text,
                    "delivery_style": str(seg.get("delivery_style") or ""),
                    "delta": delta,
                    "tolerance": tol,
                    "directive": (
                        f"Clause #{idx}: currently {measured} units "
                        f"({counts['spoken_syllables']} spoken + {counts['pause_units']} pause + {counts['tag_units']} tag), "
                        f"target {budget} (±{tol}) — {action}."
                    ),
                }
            )

    sorted_errs = sorted(abs_errs)
    mean_err = sum(abs_errs) / len(abs_errs) if abs_errs else 0.0
    p90_idx = min(len(sorted_errs) - 1, int(round(0.90 * (len(sorted_errs) - 1)))) if sorted_errs else 0
    p90_err = sorted_errs[p90_idx] if sorted_errs else 0.0

    return {
        "n_clauses": len(rows),
        "mean_err_pct": round(mean_err * 100.0, 2),
        "p90_err_pct": round(p90_err * 100.0, 2),
        "pass2_oob_count": pass2_oob,
        "pass2_oob_pct": round((pass2_oob / len(rows) * 100.0) if rows else 0.0, 2),
        "needs_repair_count": len(repairs),
        "repairs": repairs,
        "clauses": rows,
    }
