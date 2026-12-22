"""Stage 2 behavioral tests — vocal tag sanitization, the Director prompt, and Hydrogen parsing."""

from __future__ import annotations

import json
from pathlib import Path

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


def test_settings_from_env_provider_selection(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for var in (
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "LIBREDUB_LLM_BASE_URL",
        "LIBREDUB_LLM_API_KEY",
        "LIBREDUB_LLM_MODEL",
        "LIBREDUB_ANCHOR_MODEL",
        "LIBREDUB_TTS_BASE_URL",
        "LIBREDUB_TTS_API_KEY",
        "LIBREDUB_TTS_MODEL",
        "GOOGLE_CLOUD_PROJECT",
        "VERTEX_ACCESS_TOKEN",
    ):
        monkeypatch.delenv(var, raising=False)
    empty_env = tmp_path / ".env"

    # OpenRouter auto-configures multimodal LLM + chat-audio anchor without GCP
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    s_or = Settings.from_env(empty_env)
    assert s_or.llm_provider == "openai"
    assert s_or.is_openrouter is True
    assert s_or.active_llm_model == "google/gemini-4-hydrogen"
    assert s_or.anchor_provider == "openai_audio"
    assert s_or.active_anchor_model == "openai/gpt-audio-mini"

    # Custom OpenAI-compatible endpoint + dedicated /audio/speech server
    monkeypatch.delenv("OPENROUTER_API_KEY")
    monkeypatch.setenv("LIBREDUB_LLM_BASE_URL", "http://127.0.0.1:4000/v1/")
    monkeypatch.setenv("LIBREDUB_LLM_API_KEY", "sk-custom")
    monkeypatch.setenv("LIBREDUB_LLM_MODEL", "custom/video-model")
    monkeypatch.setenv("LIBREDUB_TTS_BASE_URL", "http://127.0.0.1:8880/v1")
    s_custom = Settings.from_env(empty_env)
    assert s_custom.llm_provider == "openai"
    assert s_custom.is_openrouter is False
    assert s_custom.effective_llm_base_url == "http://127.0.0.1:4000/v1"
    assert s_custom.active_llm_model == "custom/video-model"
    assert s_custom.anchor_provider == "openai_speech"
    assert s_custom.active_anchor_model == "gpt-4o-mini-tts"

    # Vertex AI fallback remains intact when no OpenRouter / OpenAI-compatible vars are set
    for var in ("LIBREDUB_LLM_BASE_URL", "LIBREDUB_LLM_API_KEY", "LIBREDUB_LLM_MODEL", "LIBREDUB_TTS_BASE_URL"):
        monkeypatch.delenv(var)
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "my-gcp-proj")
    s_v = Settings.from_env(empty_env)
    assert s_v.llm_provider == "vertex"
    assert s_v.anchor_provider == "vertex"


def test_openrouter_and_openai_compat_generate_json(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[tuple[str, dict, dict | None]] = []

    def _fake_openai(url: str, *, payload: dict, api_key: str = "", timeout_s: float = 0.0, extra_headers=None):
        captured.append((url, payload, extra_headers))
        return {
            "choices": [{"message": {"content": '{"segments":[]}'}}],
            "usage": {
                "prompt_tokens": 1200,
                "completion_tokens": 300,
                "completion_tokens_details": {"reasoning_tokens": 100},
                "cost": 0.0042,
            },
        }

    monkeypatch.setattr(hydrogen, "openai_http_json", _fake_openai)
    settings = Settings(llm_base_url="https://openrouter.ai/api/v1", llm_api_key="sk-or-test")
    reply = hydrogen.generate_json(
        [
            {"inlineData": {"mimeType": "video/mp4", "data": "QUFB"}},
            {"inlineData": {"mimeType": "image/jpeg", "data": "QkJC"}},
            {"text": "direct this clip"},
        ],
        settings=settings,
        thinking_level="MEDIUM",
        timeout_s=30.0,
    )
    assert reply.text == '{"segments":[]}'
    assert reply.prompt_tokens == 1200
    assert reply.output_tokens == 200
    assert reply.thinking_tokens == 100
    assert reply.cost_usd == pytest.approx(0.0042)

    url, body, headers = captured[0]
    assert url == "https://openrouter.ai/api/v1/chat/completions"
    assert body["model"] == "google/gemini-4-hydrogen"
    assert body["reasoning"] == {"effort": "medium"}
    assert body["response_format"] == {"type": "json_object"}
    assert headers and headers["X-Title"] == "LibreDub"
    blocks = body["messages"][0]["content"]
    assert blocks[0] == {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,QUFB"}}
    assert blocks[1] == {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QkJC"}}
    assert blocks[2] == {"type": "text", "text": "direct this clip"}

    # Strict custom OpenAI-compatible gateway that rejects response_format with 400 retries cleanly
    attempts: list[dict] = []

    def _reject_rf(url: str, *, payload: dict, **_kw):
        attempts.append(dict(payload))
        if "response_format" in payload:
            raise RuntimeError("OpenAI-compatible API error (400): unsupported parameter response_format")
        return {"choices": [{"message": {"content": '{"ok":true}'}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}

    monkeypatch.setattr(hydrogen, "openai_http_json", _reject_rf)
    custom = Settings(llm_base_url="http://localhost:8000/v1", llm_api_key="k", llm_model="my-model")
    reply2 = hydrogen.generate_json([{"text": "hi"}], settings=custom, thinking_level="LOW", timeout_s=10.0)
    assert reply2.text == '{"ok":true}'
    assert len(attempts) == 2
    assert "reasoning" not in attempts[0]
    assert "response_format" not in attempts[1]
    assert attempts[0]["messages"][0]["content"] == "hi"
