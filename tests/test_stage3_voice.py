"""Stage 3 behavioral tests — batching, Drama 3 tags, anchor selection/pace, silence trim, atempo & mixing."""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

from libredub.common.vertex import resolve_bcp47_language_code
from libredub.stage3_voice.anchors import write_vertex_audio_payload
from libredub.stage3_voice.batching import (
    TTSBatch,
    _clean_text_for_drama3,
    coalesce_tts_batches,
    select_speaker_anchor_text,
)
from libredub.stage3_voice.gpu_drama3 import AudioCppDrama3Engine, clean_text_for_drama3
from libredub.stage3_voice.mix import assemble_timeline_and_mix
from libredub.stage3_voice.timing import (
    calibrate_anchor_pace,
    compute_bounded_atempo,
    fast_wav_duration,
    trim_tts_silence,
)
from libredub.types import AlignedClip, SpeechSegment


def _write_tone_wav(path: Path, *, sr: int = 24000, lead_sil_s: float = 0.0, tone_s: float = 1.0, tail_sil_s: float = 0.0, amp: float = 0.35) -> Path:
    n_lead = int(sr * lead_sil_s)
    n_tone = int(sr * tone_s)
    n_tail = int(sr * tail_sil_s)
    samples = [0] * n_lead
    samples += [int(amp * 32767.0 * math.sin(2.0 * math.pi * 330.0 * i / sr)) for i in range(n_tone)]
    samples += [0] * n_tail
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return path


def test_bcp47_locale_and_l16_wav_wrapping(tmp_path: Path) -> None:
    assert resolve_bcp47_language_code("es", "Spain (Castilian Madrid)") == "es-ES"
    assert resolve_bcp47_language_code("en", "American (Natural US)") == "en-US"
    assert resolve_bcp47_language_code("fr", "Quebec") == "fr-CA"

    raw_pcm = struct.pack("<2400h", *([0] * 2400))
    out = write_vertex_audio_payload(raw_pcm, "audio/L16;rate=24000", tmp_path / "out.wav")
    assert abs((fast_wav_duration(out) or 0.0) - 0.1) < 0.01


def test_coalesce_tts_batches_and_drama3_tag_mapping() -> None:
    segs = [
        SpeechSegment(index=0, start=0.0, end=2.0, text="a", translated_text="Hello there", speaker_id="SPEAKER_00"),
        SpeechSegment(index=1, start=2.15, end=4.0, text="b", translated_text="how are you?", speaker_id="SPEAKER_00"),
        SpeechSegment(index=2, start=4.5, end=6.0, text="c", translated_text="Great!", speaker_id="SPEAKER_01"),
    ]
    batches = coalesce_tts_batches(segs)
    assert len(batches) == 2
    assert len(batches[0].segments) == 2
    assert batches[1].speaker_id == "SPEAKER_01"

    assert "[laughing]" in clean_text_for_drama3("Wait <laugh> really?", delivery_style="warm")
    assert clean_text_for_drama3("Hello", delivery_style="calm").startswith("[calm]")
    assert clean_text_for_drama3("<chuckle> Hello", delivery_style="warm") == "[warm] [chuckle] Hello"
    assert clean_text_for_drama3("Eres una estrella. <chuckle>", delivery_style="warm") == "[warm] Eres una estrella. [chuckle]"
    assert "<laugh>" not in _clean_text_for_drama3("Hi <laugh> there")


def test_select_speaker_anchor_text_prefers_complete_sentence() -> None:
    b0 = TTSBatch(
        index=0,
        start=0.0,
        end=4.0,
        speaker_id="SPEAKER_00",
        speaker_slot="left",
        text="You hear it a lot in headlines, and the industry is changing fast every single month.",
        delivery_style="warm",
        energy_offset_db=0.0,
        segments=(SpeechSegment(index=0, start=0.0, end=4.0, text="x", translated_text="x"),),
    )
    anchor = select_speaker_anchor_text([b0], "en")
    assert anchor.endswith(".")
    assert len(anchor.split()) >= 8


def test_trim_silence_atempo_bounds_and_anchor_pace_calibration(tmp_path: Path) -> None:
    raw = _write_tone_wav(tmp_path / "raw.wav", lead_sil_s=0.4, tone_s=1.0, tail_sil_s=0.6)
    trimmed = trim_tts_silence(raw, tmp_path / "trimmed.wav")
    dur = fast_wav_duration(trimmed) or 0.0
    assert 0.90 <= dur <= 1.25

    assert compute_bounded_atempo(2.0, 2.0, min_ratio=0.95, max_ratio=1.18) == 1.0
    assert compute_bounded_atempo(1.0, 2.0, min_ratio=0.95, max_ratio=1.18) == 0.95
    assert compute_bounded_atempo(3.0, 2.0, min_ratio=0.95, max_ratio=1.18) == 1.18

    # Slow anchor (20 syllables in 6.5s -> 3.08 syl/s vs 5.2 target) gets calibrated faster!
    slow_wav = _write_tone_wav(tmp_path / "slow_anc.wav", tone_s=6.5)
    orig_dur, new_dur, factor = calibrate_anchor_pace(
        slow_wav,
        speech_units=20.0,
        target_units_per_s=5.2,
    )
    assert orig_dur >= 6.4
    assert factor > 1.05
    assert new_dur < 6.0


def test_assemble_timeline_and_mix_with_10hz_envelope(tmp_path: Path) -> None:
    c0 = _write_tone_wav(tmp_path / "c0.wav", sr=44100, tone_s=1.0, amp=0.25)
    bg = _write_tone_wav(tmp_path / "bg.wav", sr=44100, tone_s=3.0, amp=0.05)
    out = tmp_path / "master.wav"
    dry = tmp_path / "dry.wav"
    assemble_timeline_and_mix(
        [AlignedClip(index=0, start_s=0.5, end_s=1.5, audio_path=c0, speaker_id="SPEAKER_00")],
        total_duration_s=3.0,
        output_wav=out,
        dry_vocals_out=dry,
        bg_stem_wav=bg,
        mix_room_tone=True,
        source_vocal_rms_10hz_db=[-18.0] * 30,
    )
    assert out.exists() and dry.exists()
    assert abs((fast_wav_duration(out) or 0.0) - 3.0) < 0.15


def test_assemble_timeline_and_mix_preserves_intelligibility_over_loud_bg(tmp_path: Path) -> None:
    """A softer secondary speaker over loud music must stay clearly above the local BG level."""
    from libredub.stage3_voice.mix import _pcm16_stereo_10hz_rms_db, _percentile_active_rms_db, _read_pcm16_stereo

    # Dubbed clip at ~-16 dB RMS; loud background music at ~-18 dB RMS (amp=0.18 -> ~-18 dB RMS)
    c0 = _write_tone_wav(tmp_path / "barley.wav", sr=44100, tone_s=1.2, amp=0.22)
    bg = _write_tone_wav(tmp_path / "loud_bg.wav", sr=44100, tone_s=3.0, amp=0.18)
    out = tmp_path / "master.wav"
    dry = tmp_path / "dry.wav"
    assemble_timeline_and_mix(
        [AlignedClip(index=0, start_s=0.5, end_s=1.7, audio_path=c0, speaker_id="SPEAKER_01")],
        total_duration_s=3.0,
        output_wav=out,
        dry_vocals_out=dry,
        bg_stem_wav=bg,
        mix_room_tone=True,
        normalize_loudness=False,
        # Original vocal was ~-19 dB (only ~1 dB below/near the -18 dB BG)
        source_vocal_rms_10hz_db=[-19.0] * 30,
    )
    dry_bins = _pcm16_stereo_10hz_rms_db(_read_pcm16_stereo(dry))
    bg_bins = _pcm16_stereo_10hz_rms_db(_read_pcm16_stereo(bg))
    dry_db = _percentile_active_rms_db(dry_bins[5:17], active_floor_db=-48.0, pct=0.75)
    bg_db = _percentile_active_rms_db(bg_bins[5:17], active_floor_db=-55.0, pct=0.75)
    assert dry_db is not None and bg_db is not None
    # Vocal-over-BG floor keeps the dubbed line at least ~+2.5 dB above the local BG stem
    assert dry_db >= bg_db + 2.5


def test_audiocpp_drama3_rtx5090_config_defaults() -> None:
    eng = AudioCppDrama3Engine(model_path="/models/drama3.gguf", port=8012)
    cfg = eng.build_server_config()
    assert cfg["backend"] == "cuda"
    assert 8 <= cfg["threads"] <= 16
    model = cfg["models"][0]
    assert model["family"] == "fish_drama3"
    assert model["task"] == "clon"
    opts = model["session_options"]
    assert opts["moe_cpu_expert_layers"] == 0
    assert opts["fish_drama3.context_length"] == 4096
    assert opts["fish_drama3.perf_mode"] == "cuda_perf"


def test_openrouter_and_openai_speech_native_anchors(tmp_path: Path, monkeypatch) -> None:
    import libredub.stage3_voice.anchors as anchors_mod
    from libredub.config import Settings

    assert anchors_mod.pick_openai_voice("Warm female mezzo voice", "SPEAKER_00") == "coral"
    assert anchors_mod.pick_openai_voice("Gravelly older male baritone", "SPEAKER_01") == "echo"

    # Build a 2.0s 24kHz PCM16 tone to return from the mocked OpenRouter audio stream
    tone_wav = _write_tone_wav(tmp_path / "sample.wav", sr=24000, tone_s=2.0, amp=0.3)
    with wave.open(str(tone_wav), "rb") as wf:
        raw_pcm = wf.readframes(wf.getnframes())

    seen_chat: list[dict] = []

    def _fake_stream(url: str, *, payload: dict, **_kw):
        seen_chat.append({"url": url, **payload})
        return raw_pcm, "audio/L16;rate=24000", {"prompt_tokens": 80, "completion_tokens": 120, "cost": 0.0004}

    monkeypatch.setattr(anchors_mod, "openai_stream_chat_audio", _fake_stream)
    batch = TTSBatch(
        index=0,
        start=0.0,
        end=2.5,
        speaker_id="SPEAKER_00",
        speaker_slot="center",
        text="Hola a todos, hoy vamos a probar esta nueva versión.",
        delivery_style="warm",
        energy_offset_db=0.0,
        segments=(SpeechSegment(index=0, start=0.0, end=2.5, text="Hello everyone", translated_text="Hola a todos"),),
    )
    settings_or = Settings(llm_base_url="https://openrouter.ai/api/v1", llm_api_key="sk-or-test")
    res = anchors_mod.build_native_anchors(
        {"SPEAKER_00": [batch]},
        tmp_path / "or_anchors",
        speaker_casting={"SPEAKER_00": "Young woman with bright clear voice"},
        source_lang="en",
        target_lang="es",
        accent="Spain (Castilian Madrid)",
        accent_style_prompt="",
        settings=settings_or,
        log=lambda _m: None,
    )
    assert "SPEAKER_00" in res.by_speaker
    assert res.by_speaker["SPEAKER_00"][0].exists()
    assert res.cost_usd == 0.0004
    assert seen_chat[0]["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert seen_chat[0]["model"] == "openai/gpt-audio-mini"
    assert seen_chat[0]["audio"] == {"voice": "coral", "format": "pcm16"}
    assert seen_chat[0]["stream"] is True

    # Dedicated OpenAI-compatible /audio/speech endpoint
    seen_speech: list[dict] = []

    def _fake_speech(url: str, *, payload: dict, **_kw):
        seen_speech.append({"url": url, **payload})
        return tone_wav.read_bytes()

    monkeypatch.setattr(anchors_mod, "openai_http_speech", _fake_speech)
    settings_tts = Settings(tts_base_url="http://127.0.0.1:8880/v1", tts_model="kokoro")
    res_tts = anchors_mod.build_native_anchors(
        {"SPEAKER_00": [batch]},
        tmp_path / "tts_anchors",
        speaker_casting={"SPEAKER_00": "Deep baritone man"},
        source_lang="en",
        target_lang="es",
        accent="Spain (Castilian Madrid)",
        accent_style_prompt="",
        settings=settings_tts,
        log=lambda _m: None,
    )
    assert "SPEAKER_00" in res_tts.by_speaker
    assert seen_speech[0]["url"] == "http://127.0.0.1:8880/v1/audio/speech"
    assert seen_speech[0]["model"] == "kokoro"
    assert seen_speech[0]["voice"] == "ash"
