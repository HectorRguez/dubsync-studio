"""Agent-workflow tests: vocal-tail detection, native-anchor locale and gender, and AGENTS.md / `libredub guide` parity."""

from __future__ import annotations

from pathlib import Path

import pytest

from libredub.cli import main as cli_main
from libredub.guide import AGENT_GUIDE
from libredub.stage1_prepare.windows import find_untranscribed_vocal_tails
from libredub.stage3_voice.anchors import infer_speaker_gender, load_anchor_manifest, load_native_anchor, resolve_anchor_locale
from libredub.stage4_lipsync.remux import normalize_iso639_2


def test_find_untranscribed_vocal_tails_catches_tears_of_steel_chuckle() -> None:
    # Real Tears of Steel Stage 1 vocal window #0 [0.72, 3.68] vs Whisper word timestamps ending at 2.56s!
    vocal_windows = [(0.72, 3.68), (5.12, 6.24)]
    words = [
        {"w": "Of", "start": 0.72, "end": 0.90},
        {"w": "course", "start": 0.90, "end": 1.10},
        {"w": "you're", "start": 1.10, "end": 1.30},
        {"w": "ready.", "start": 1.30, "end": 1.55},
        {"w": "You're", "start": 1.60, "end": 1.85},
        {"w": "a", "start": 1.85, "end": 1.92},
        {"w": "rock", "start": 1.92, "end": 2.10},
        {"w": "star.", "start": 2.10, "end": 2.56},
        {"w": "How's", "start": 5.15, "end": 5.40},
        {"w": "it", "start": 5.40, "end": 5.55},
        {"w": "looking,", "start": 5.55, "end": 5.85},
        {"w": "Barley?", "start": 5.85, "end": 6.20},
    ]
    tails = find_untranscribed_vocal_tails(vocal_windows, words, min_tail_s=0.45)
    assert len(tails) == 1
    assert tails[0]["start_s"] == pytest.approx(2.56)
    assert tails[0]["end_s"] == pytest.approx(3.68)
    assert tails[0]["duration_s"] == pytest.approx(1.12)
    assert tails[0]["after_word"] == "star."


@pytest.mark.parametrize(("start", "end"), [(0.5, 0.9), (2.1, 2.4)])
def test_untranscribed_vocal_tail_stays_inside_its_window(start, end) -> None:
    (tail,) = find_untranscribed_vocal_tails([(1.0, 2.0)], [{"w": "hi", "start": start, "end": end}])
    assert (tail["start_s"], tail["end_s"], tail["duration_s"]) == (1.0, 2.0, 1.0)


def test_anchor_locale_and_gender_resolution() -> None:
    assert resolve_anchor_locale("es", "Spain (Castilian Madrid)") == "es-ES"
    assert resolve_anchor_locale("es", "Mexico (Latin America)") == "es-419"
    assert resolve_anchor_locale("es-MX", "neutral") == "es-419"
    assert resolve_anchor_locale("es-AR", "Buenos Aires") == "es-419"
    assert resolve_anchor_locale("es-US", "Spain") == "es-ES"
    assert resolve_anchor_locale("en", "British London") == "en-GB"
    assert resolve_anchor_locale("en-AU", "neutral") == "en-GB"
    assert resolve_anchor_locale("en-AU", "American") == "en-US"
    assert resolve_anchor_locale("en", "") == "en-US"
    assert infer_speaker_gender("Warm male baritone") == "m"
    assert infer_speaker_gender("Crisp poised female alto") == "f"
    assert len(load_native_anchor("es", "Spain (Castilian Madrid)")[1]) > 30


@pytest.mark.parametrize(
    ("lang", "locale", "accents"),
    [
        (
            "en",
            "en-US",
            "en|English|American English|US English|en_US|General American|New England|Sharp American"
            "|Milwaukee Midwestern|American, not British|U.S., not British|Ukrainian|English (United States)"
            "|not British|non-British|not a British accent|no British",
        ),
        (
            "en",
            "en-GB",
            "British English|RP|Received Pronunciation English|London|UK|U.K. English|en_GB|England|Scottish|Irish|Welsh"
            "|Australian|New Zealand English|British, not American|English (United Kingdom)|English (Ireland)"
            "|BBC English|Queen's English|King’s English|not American, British|not American but British|non-rhotic British",
        ),
        ("es", "es-ES", "es|Spanish|Castellano|España|Madrid|Iberian|es_ES|Platinum blonde voice"),
        (
            "es",
            "es-ES",
            "es-ES|Castellano de Madrid|Spain, not Latin American|Castellano, no latino|Castellano neutro, sin acento latino"
            "|Castellano (not Latin American)",
        ),
        (
            "es",
            "es-419",
            "Latino|LATAM|Mexican|México|es-MX|es_419|CDMX|Colombian|Cuban|Afrocaribeño|Caribbean|Mexican with a Siberian edge"
            "|es-AR|es_CO|Castellano rioplatense|Castellano argentino|Porteño|Venezolano|Ecuatoriano|Puerto Rican|Dominican"
            "|Honduran|Costa Rican|South American|Hispanoamérica|Mexican, not Castilian|Mexicano sin acento de Madrid",
        ),
        ("es-AR", "es-419", "Castellano rioplatense|Castellano"),
    ],
)
def test_accent_hints_match_words_not_substrings(lang: str, locale: str, accents: str) -> None:
    assert {a: resolve_anchor_locale(lang, a) for a in accents.split("|")} == dict.fromkeys(accents.split("|"), locale)


def test_every_dub_language_has_a_subtitle_language_tag() -> None:
    assert [locale for locale in load_anchor_manifest() if normalize_iso639_2(locale) == "und"] == []


def test_agents_md_matches_cli_guide(capsys: pytest.CaptureFixture[str]) -> None:
    agents_md = Path("AGENTS.md").read_text(encoding="utf-8")
    assert agents_md == AGENT_GUIDE
    assert cli_main(["guide"]) == 0
    assert capsys.readouterr().out == AGENT_GUIDE
    assert "vastai destroy instance <CONTRACT_ID> --yes" in agents_md
    assert "--direct " not in agents_md
    languages = sorted({locale.split("-")[0] for locale in load_anchor_manifest()})
    assert f"Target languages (`tgt`): {', '.join(languages)}." in agents_md


@pytest.mark.parametrize(
    ("command", "message"),
    [
        (["voice", "--script", "script.vtt"], "does not name its target language"),
        (["voice", "--script", "missing.vtt"], "missing.vtt"),
        (["render"], "Run `libredub prepare"),
    ],
)
def test_cli_explains_input_mistakes_without_a_traceback(
    command: list[str], message: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    Path("clip.mp4").touch()
    Path("script.vtt").write_text("WEBVTT\n\n00:00.200 --> 00:01.600\nTu es une star.\n", encoding="utf-8")
    assert cli_main([*command, "clip.mp4", "--out", "work"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("Error: ") and message in err
