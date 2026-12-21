"""Stage 2 behavioral tests — syllables, vocal tag sanitization, chunking, and Hydrogen parsing."""

from __future__ import annotations

import json

from dubsync.stage2_direct.director import merge_chunked_director_segments
from dubsync.stage2_direct.parsing import (
    estimate_speech_units,
    parse_hydrogen_director_payload,
    parse_hydrogen_speaker_visuals,
    sanitize_vocal_tags,
    strip_vocal_tags,
)
from dubsync.stage2_direct.proxies import plan_audio_chunk_boundaries
from dubsync.stage2_direct.syllables import compute_clause_budget, count_dubbing_units, count_word_syllables
from dubsync.types import SpeechSegment


def test_multilingual_syllable_counting_and_budget() -> None:
    assert count_word_syllables("extraordinary", "en") >= 4
    assert count_word_syllables("comunicación", "es") == 5
    assert count_word_syllables("bonjour", "fr") == 2
    assert count_word_syllables("東京", "ja") >= 2

    units = count_dubbing_units("Hola, <laugh> ¿cómo estás?", "es")
    assert units["spoken_syllables"] >= 6
    assert units["tag_units"] > 0
    assert compute_clause_budget(2.0, "es") > compute_clause_budget(2.0, "en")


def test_vocal_tag_sanitization_and_stripping() -> None:
    raw = "Wait <laugh> <unknown_tag> <whisper>really</whisper> <short pause> yes!"
    sanitized = sanitize_vocal_tags(raw)
    assert "<laugh>" in sanitized
    assert "<short pause>" in sanitized
    assert "<whisper>really</whisper>" in sanitized
    assert "<unknown_tag>" not in sanitized
    stripped = strip_vocal_tags(sanitized)
    assert "<" not in stripped and "really" in stripped
    assert estimate_speech_units("Hello <laugh> world", "en") > estimate_speech_units("Hello world", "en")

    # Inflected/synonym vocal cues normalize instead of being dropped
    assert sanitize_vocal_tags("Eres una estrella. <chuckles>") == "Eres una estrella. <chuckle>"
    assert sanitize_vocal_tags("¡Qué bueno! <laughs> <pause>") == "¡Qué bueno! <laugh> <short pause>"


def test_plan_audio_chunk_boundaries_snaps_to_silence_valleys() -> None:
    bounds = plan_audio_chunk_boundaries(
        total_duration_s=140.0,
        num_chunks=4,
        silence_valleys=[(33.5, 34.5, 1.0), (71.2, 72.4, 1.2), (106.0, 107.2, 1.2)],
    )
    assert bounds[0][0] == 0.0
    assert bounds[-1][1] == 140.0
    assert len(bounds) == 4
    for a, b in zip(bounds, bounds[1:]):
        assert a[1] == b[0]


def test_parse_hydrogen_director_payload_and_visuals() -> None:
    payload = json.dumps({
        "speaker_casting": {"SPEAKER_00": "Deep warm baritone"},
        "speaker_visuals": {"SPEAKER_00": "Man in black cap with heavy beard"},
        "segments": [
            {
                "start": 0.5,
                "end": 3.2,
                "speaker_id": "SPEAKER_00",
                "speaker_slot": "left",
                "text": "Hola mundo",
                "translated_text": "Hello <chuckle> world",
                "delivery_style": "warm conversational",
            }
        ],
    })
    segs, casting, _layout = parse_hydrogen_director_payload(payload, multi_speaker=True)
    assert len(segs) == 1
    assert segs[0].translated_text == "Hello <chuckle> world"
    assert segs[0].speaker_slot == "left"
    assert casting["SPEAKER_00"] == "Deep warm baritone"
    assert parse_hydrogen_speaker_visuals(payload)["SPEAKER_00"].startswith("Man in black cap")


def test_merge_chunked_director_segments_reindexes_and_dedups() -> None:
    c0 = [
        SpeechSegment(index=0, start=0.5, end=3.0, text="one", translated_text="uno", speaker_id="SPEAKER_00"),
        SpeechSegment(index=1, start=34.0, end=36.0, text="overlap", translated_text="solape", speaker_id="SPEAKER_00"),
    ]
    c1 = [
        SpeechSegment(index=0, start=1.0, end=5.0, text="two", translated_text="dos", speaker_id="SPEAKER_01"),
    ]
    merged = merge_chunked_director_segments([(0.0, 36.0, c0), (36.0, 72.0, c1)], multi_speaker=True)
    assert len(merged) == 3
    assert [s.index for s in merged] == [0, 1, 2]
    assert merged[-1].start == 37.0 and merged[-1].speaker_id == "SPEAKER_01"
