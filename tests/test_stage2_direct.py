"""Stage 2 behavioral tests — vocal tag sanitization, the Director prompt, and Hydrogen parsing."""

from __future__ import annotations

import json

import pytest

import libredub.common.hydrogen as hydrogen
from libredub.config import Settings, gpu_cost_usd
from libredub.stage2_direct.parsing import (
    estimate_speech_units,
    parse_hydrogen_director_payload,
    parse_hydrogen_speaker_visuals,
    sanitize_vocal_tags,
    strip_vocal_tags,
)
from libredub.stage2_direct.prompts import build_hydrogen_director_prompt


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


def test_director_prompt_schema_example_is_compact_and_parses() -> None:
    prompt = build_hydrogen_director_prompt(
        source_lang="en",
        target_lang="es",
        accent="Spain (Castilian Madrid)",
        multi_speaker=True,
        acoustic_speech_windows=[(0.5, 2.25), (3.0, 3.1)],
    )
    assert "  - 0.50s – 2.25s (1.75s)\n" in prompt
    assert "3.00s" not in prompt  # blips under 0.2s are not speech
    for rule in ("speaker_voice_refs", "<chuckle>", "NEVER erase a real laugh", "TRUE observed gender"):
        assert rule in prompt
    example = prompt.splitlines()[-1]
    segs, casting, layout = parse_hydrogen_director_payload(example, multi_speaker=True)
    assert len(segs) == 1 and segs[0].end == 2.35
    assert set(casting) == set(layout) == {"SPEAKER_00"}


def test_hydrogen_reply_skips_thoughts_and_bills_thinking_as_output(monkeypatch: pytest.MonkeyPatch) -> None:
    def _reply(*_a, **_k):
        return {
            "candidates": [{"content": {"parts": [{"text": "hmm", "thought": True}, {"text": "{}"}]}}],
            "usageMetadata": {"promptTokenCount": 1_000_000, "candidatesTokenCount": 100_000, "thoughtsTokenCount": 100_000},
        }

    monkeypatch.setattr(hydrogen, "vertex_http_json", _reply)
    settings = Settings(google_cloud_project="p", vertex_access_token="t")
    reply = hydrogen.generate_json([{"text": "x"}], settings=settings, thinking_level="LOW", timeout_s=1.0)
    assert reply.text == "{}"
    assert reply.cost_usd == pytest.approx(1.50 + 0.2 * 7.50)

    monkeypatch.setattr(hydrogen, "vertex_http_json", lambda *_a, **_k: {"candidates": [{}]})
    assert hydrogen.generate_json([{"text": "x"}], settings=settings, thinking_level="LOW", timeout_s=1.0).text == ""


def test_hedged_call_returns_the_duplicate_when_the_first_call_fails_late() -> None:
    import threading

    calls: list[int] = []
    release = threading.Event()

    def _fn() -> str:
        calls.append(1)
        if len(calls) == 1:
            release.wait(5.0)
            raise RuntimeError("slow and broken")
        release.set()
        return "ok"

    assert hydrogen.hedged_call(_fn, hedge_after_s=1.0) == "ok"
    assert len(calls) == 2


def test_every_gpu_stage_shares_one_hourly_rate() -> None:
    assert gpu_cost_usd(3600.0) == pytest.approx(0.75)
