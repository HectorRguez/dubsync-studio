"""Unit tests for the zero-dependency MIT spoken-syllable & dubbing-budget counter."""

from __future__ import annotations

from app.pipeline.syllables import (
    compute_clause_budget,
    count_dubbing_units,
    count_word_syllables,
    evaluate_segments_budget,
)


def test_spanish_rae_diphthongs_hiatus_and_silent_u() -> None:
    assert count_word_syllables("país", "es") == 2
    assert count_word_syllables("día", "es") == 2
    assert count_word_syllables("aéreo", "es") == 4
    assert count_word_syllables("ciudad", "es") == 2
    assert count_word_syllables("deberíamos", "es") == 5
    assert count_word_syllables("que", "es") == 1
    assert count_word_syllables("guerra", "es") == 2
    assert count_word_syllables("pingüino", "es") == 3
    assert count_word_syllables("ahora", "es") == 3
    assert count_word_syllables("translunar", "es") == 3


def test_french_spoken_dubbing_drops_silent_endings() -> None:
    assert count_word_syllables("parlent", "fr") == 1
    assert count_word_syllables("minutes", "fr") == 2
    assert count_word_syllables("systèmes", "fr") == 2
    assert count_word_syllables("fesses", "fr") == 1
    assert count_word_syllables("parfait", "fr") == 2
    assert count_word_syllables("l'eau", "fr") == 1
    assert count_word_syllables("j'adore", "fr") == 2
    assert count_word_syllables("c'est", "fr") == 1
    assert count_word_syllables("vraiment", "fr") == 2


def test_english_spoken_irregulars_and_acronyms() -> None:
    assert count_word_syllables("business", "en") == 2
    assert count_word_syllables("every", "en") == 2
    assert count_word_syllables("comfortable", "en") == 3
    assert count_word_syllables("rockstar", "en") == 2
    assert count_word_syllables("NASA", "en") == 2
    assert count_word_syllables("ISS", "en") == 3
    assert count_word_syllables("table", "en") == 2
    assert count_word_syllables("through", "en") == 1


def test_cjk_mora_and_char_counting() -> None:
    assert count_word_syllables("你好世界", "zh") == 4
    # きょう (kyo-u = 2 morae, small ょ doesn't add a mora) + は (1) = 3
    assert count_word_syllables("きょうは", "ja") == 3


def test_dubbing_units_strips_markup_and_scores_pauses_and_tags() -> None:
    # Scoped <emphasis>/<whisper> and [delivery_style] must NOT add syllables
    plain = count_dubbing_units("Deberíamos tener diez minutos.", "es")
    tagged = count_dubbing_units(
        "[Calm tactical report] <whisper>Deberíamos</whisper> tener <emphasis>diez</emphasis> minutos.",
        "es",
    )
    assert plain["spoken_syllables"] == tagged["spoken_syllables"] == 11
    assert plain["pause_units"] == 0  # trailing period counts 0
    assert tagged["tag_units"] == 0

    # Internal comma and <short pause> add pause/tag units
    with_pause = count_dubbing_units("Bueno, <short pause> vamos ya.", "es")
    assert with_pause["pause_units"] >= 1
    assert with_pause["tag_units"] >= 1
    assert with_pause["total_units"] == (
        with_pause["spoken_syllables"] + with_pause["pause_units"] + with_pause["tag_units"]
    )


def test_evaluate_segments_budget_flags_exact_repairs() -> None:
    segs = [
        {
            "start": 0.0,
            "end": 1.6,
            "syllable_budget": compute_clause_budget(1.6, "es"),  # 11
            "source_text": "We should have ten minutes.",
            "translated_text": "Deberíamos tener diez minutos.",  # 11 -> exact match!
        },
        {
            "start": 2.5,
            "end": 3.5,
            "syllable_budget": compute_clause_budget(1.0, "es"),  # 6
            "source_text": "Move it!",
            "translated_text": "Por favor señores muévanse todos rápidamente ahora mismo.",  # way too long
        },
        {
            "start": 4.0,
            "end": 6.0,
            "syllable_budget": compute_clause_budget(2.0, "es"),  # 11
            "source_text": "Well that is truly wonderful news.",
            "translated_text": "Bien.",  # way too short
        },
    ]
    report = evaluate_segments_budget(segs, "es")
    assert report["n_clauses"] == 3
    assert report["needs_repair_count"] == 2
    assert report["pass2_oob_count"] == 2
    assert [r["index"] for r in report["repairs"]] == [1, 2]
    assert "TOO LONG" in report["repairs"][0]["directive"]
    assert "TOO SHORT" in report["repairs"][1]["directive"]
