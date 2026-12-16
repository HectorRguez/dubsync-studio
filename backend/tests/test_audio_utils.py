"""Unit tests for audio timing utilities, Vertex AI helpers, Hydrogen Director parsing, and TTS payload handling."""

from __future__ import annotations

import shutil
import wave
from pathlib import Path

import pytest

from app.pipeline.audio_utils import (
    AlignedClip,
    assemble_timeline_and_mix,
    build_atempo_filter_chain,
    compute_bounded_atempo,
    fit_segment_to_window,
    probe_media_duration,
    run_ffmpeg,
    split_words_on_pauses,
)
from app.pipeline.director import parse_hydrogen_director_json
from app.pipeline.vertex_auth import resolve_bcp47_language_code, vertex_api_base
from app.pipeline.voice import build_voice_design_prompt, write_vertex_audio_payload
from app.schemas import WordTimestamp


def test_split_words_on_pauses_splits_at_035s_gap() -> None:
    words = [
        WordTimestamp(word="Hello", start=0.10, end=0.45),
        WordTimestamp(word="world", start=0.50, end=0.90),
        WordTimestamp(word="this", start=1.35, end=1.60),
        WordTimestamp(word="is", start=1.65, end=1.80),
        WordTimestamp(word="clear", start=1.85, end=2.25),
    ]
    segments = split_words_on_pauses(words, pause_threshold_s=0.35)
    assert len(segments) == 2
    assert segments[0].text == "Hello world"
    assert segments[0].start == pytest.approx(0.10)
    assert segments[0].end == pytest.approx(0.90)
    assert segments[1].text == "this is clear"
    assert segments[1].start == pytest.approx(1.35)
    assert segments[1].end == pytest.approx(2.25)


def test_split_words_on_pauses_keeps_tight_clauses_together() -> None:
    words = [
        WordTimestamp(word="Zero", start=0.0, end=0.30),
        WordTimestamp(word="accent", start=0.35, end=0.70),
        WordTimestamp(word="bleed", start=0.80, end=1.15),
    ]
    segments = split_words_on_pauses(words, pause_threshold_s=0.35)
    assert len(segments) == 1
    assert segments[0].text == "Zero accent bleed"
    assert segments[0].duration == pytest.approx(1.15)


def test_split_words_on_pauses_handles_empty_input() -> None:
    assert split_words_on_pauses([]) == []


def test_compute_bounded_atempo_clamps_to_088_118() -> None:
    assert compute_bounded_atempo(2.0, 1.0) == pytest.approx(1.18)
    assert compute_bounded_atempo(0.5, 1.0) == pytest.approx(0.88)
    assert compute_bounded_atempo(1.01, 1.0) == pytest.approx(1.0)
    assert compute_bounded_atempo(1.10, 1.0) == pytest.approx(1.10)
    assert compute_bounded_atempo(0.0, 1.0) == pytest.approx(1.0)


def test_build_atempo_filter_chain_handles_normal_and_extreme_ratios() -> None:
    assert build_atempo_filter_chain(1.0) == "anull"
    assert build_atempo_filter_chain(1.12) == "atempo=1.1200"
    assert build_atempo_filter_chain(2.4) == "atempo=2.0000,atempo=1.2000"
    assert build_atempo_filter_chain(0.4) == "atempo=0.5000,atempo=0.8000"
    with pytest.raises(ValueError):
        build_atempo_filter_chain(0.0)


def test_parse_hydrogen_director_json_handles_thought_and_fences() -> None:
    raw = """<thought>Analyzing lip movement and pauses.</thought>
    ```json
    {
      "speaker_casting": {
        "SPEAKER_00": "Warm Madrid male host, measured pace."
      },
      "segments": [
        {
          "index": 0,
          "speaker_id": "SPEAKER_00",
          "speaker_slot": "auto",
          "start": 0.1,
          "end": 1.4,
          "source_text": "Hello world.",
          "translated_text": "Hola mundo.",
          "energy_offset_db": 0.5
        },
        {
          "index": 1,
          "speaker_id": "SPEAKER_00",
          "speaker_slot": "auto",
          "start": 1.8,
          "end": 3.2,
          "source_text": "Zero accent bleed.",
          "translated_text": "Sin acento extranjero.",
          "energy_offset_db": -5.0
        }
      ]
    }
    ```"""
    segs, casting = parse_hydrogen_director_json(raw, multi_speaker=False)
    assert len(segs) == 2
    assert segs[0].translated_text == "Hola mundo."
    assert segs[0].energy_offset_db == pytest.approx(0.5)
    assert segs[1].translated_text == "Sin acento extranjero."
    assert segs[1].energy_offset_db == pytest.approx(-2.0)  # Clamped to [-2, +2]
    assert "Madrid" in casting["SPEAKER_00"]


def test_vertex_bcp47_resolution_and_api_base() -> None:
    assert vertex_api_base("global") == "https://aiplatform.googleapis.com"
    assert vertex_api_base("us-central1") == "https://us-central1-aiplatform.googleapis.com"
    assert resolve_bcp47_language_code("es", "Spain (Castilian Madrid)") == "es-ES"
    assert resolve_bcp47_language_code("es", "Mexico (CDMX)") == "es-MX"
    assert resolve_bcp47_language_code("es", "Argentina (Rioplatense)") == "es-AR"
    assert resolve_bcp47_language_code("fr", "Metropolitan French (France)") == "fr-FR"
    assert resolve_bcp47_language_code("fr", "Quebec French (Canada)") == "fr-CA"
    assert resolve_bcp47_language_code("en", "British English (RP)") == "en-GB"
    assert resolve_bcp47_language_code("pt", "Brazilian Portuguese") == "pt-BR"


def test_voice_design_prompt_and_wav_payload_writer(tmp_path: Path) -> None:
    prompt = build_voice_design_prompt(
        accent="Mexico (CDMX)",
        accent_style_prompt="Warm documentary tone",
        casting_instruction="Adult female, 30s, crisp conversational cadence.",
    )
    assert "Adult female" in prompt
    assert "Mexico (CDMX)" in prompt
    assert "Warm documentary tone" in prompt

    # Raw L16 PCM payload gets wrapped cleanly into a valid 24 kHz mono WAV
    pcm_out = tmp_path / "pcm_wrapped.wav"
    write_vertex_audio_payload(b"\x00\x00" * 2400, "audio/L16;rate=24000", pcm_out)
    with wave.open(str(pcm_out), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 24000
        assert wf.getnframes() == 2400

    # Existing RIFF WAVE payload is written verbatim
    wav_bytes = pcm_out.read_bytes()
    direct_out = tmp_path / "wav_direct.wav"
    write_vertex_audio_payload(wav_bytes, "audio/wav", direct_out)
    assert direct_out.read_bytes() == wav_bytes


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_pcm_timeline_mix_handles_24khz_mono_clips_without_amix_fallback(tmp_path: Path) -> None:
    clip_24k = tmp_path / "tts_24k_mono.wav"
    run_ffmpeg(
        [
            "-f", "lavfi", "-i", "sine=frequency=520:duration=0.7:sample_rate=24000",
            "-ac", "1", "-c:a", "pcm_s16le", str(clip_24k),
        ]
    )
    out_wav = tmp_path / "mix_24k.wav"
    assemble_timeline_and_mix(
        [AlignedClip(index=0, start_s=0.3, end_s=1.0, audio_path=clip_24k, speaker_id="SPEAKER_00")],
        total_duration_s=1.6,
        output_wav=out_wav,
        mix_room_tone=False,
        target_lufs=-16.0,
    )
    assert out_wav.exists()
    assert probe_media_duration(out_wav) == pytest.approx(1.6, abs=0.1)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_fit_segment_and_room_tone_mix_with_real_ffmpeg(tmp_path: Path) -> None:
    raw_tts = tmp_path / "raw_tts.wav"
    run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1.0:sample_rate=44100",
            "-af",
            "adelay=300|300,apad=pad_dur=0.3",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(raw_tts),
        ]
    )

    aligned_wav = tmp_path / "aligned.wav"
    out_wav, ratio = fit_segment_to_window(
        raw_tts,
        aligned_wav,
        target_duration_s=0.90,
        energy_offset_db=-1.0,
    )
    assert out_wav.exists()
    assert 0.88 <= ratio <= 1.18
    trimmed_dur = probe_media_duration(out_wav)
    assert 0.70 <= trimmed_dur <= 1.15

    bg_stem = tmp_path / "bg_stem.wav"
    run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "anoisesrc=d=2.5:c=pink:r=44100:a=0.01",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(bg_stem),
        ]
    )

    master_wav = tmp_path / "dubbed_audio.wav"
    assemble_timeline_and_mix(
        [AlignedClip(index=0, start_s=0.5, end_s=1.4, audio_path=out_wav, applied_atempo=ratio)],
        total_duration_s=2.5,
        output_wav=master_wav,
        bg_stem_wav=bg_stem,
        mix_room_tone=True,
        target_lufs=-16.0,
    )
    assert master_wav.exists()
    assert probe_media_duration(master_wav) == pytest.approx(2.5, abs=0.15)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_runaway_silence_tail_with_eos_click_and_strict_slot_cap(tmp_path: Path) -> None:
    import array
    import math

    sr = 24000
    # 0.7s speech tone + 5.0s digital silence + 0.05s EOS click (reproduces TTS EOS hang)
    samples = array.array("h")
    for i in range(int(sr * 0.7)):
        samples.append(int(12000 * math.sin(2.0 * math.pi * 440.0 * i / sr)))
    samples.extend([0] * int(sr * 5.0))
    for i in range(int(sr * 0.05)):
        samples.append(int(16000 * math.sin(2.0 * math.pi * 880.0 * i / sr)))

    raw_runaway = tmp_path / "runaway.wav"
    with wave.open(str(raw_runaway), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())

    out_wav = tmp_path / "cleaned.wav"
    _, ratio = fit_segment_to_window(
        raw_runaway,
        out_wav,
        target_duration_s=0.65,
        max_duration_s=0.75,
    )
    cleaned_dur = probe_media_duration(out_wav)
    assert cleaned_dur <= 0.77
    assert cleaned_dur >= 0.45
    assert 0.88 <= ratio <= 1.38

    # Overlong clip with 0.8s internal pause gets compressed + capped strictly to max_duration_s
    paused = array.array("h")
    for _ in range(3):
        for i in range(int(sr * 0.5)):
            paused.append(int(12000 * math.sin(2.0 * math.pi * 330.0 * i / sr)))
        paused.extend([0] * int(sr * 0.7))
    raw_paused = tmp_path / "paused.wav"
    with wave.open(str(raw_paused), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(paused.tobytes())

    capped_wav = tmp_path / "capped.wav"
    _, ratio2 = fit_segment_to_window(
        raw_paused,
        capped_wav,
        target_duration_s=1.40,
        max_duration_s=1.50,
    )
    capped_dur = probe_media_duration(capped_wav)
    assert capped_dur <= 1.52
    assert capped_dur >= 1.00
    assert ratio2 <= 1.38


def test_run_voice_synthesis_retries_runaway_tts_clause(tmp_path: Path) -> None:
    import base64
    from unittest.mock import patch
    from app.config import Settings
    from app.pipeline.voice import run_voice_synthesis
    from app.schemas import SpeechSegment

    settings = Settings(
        DUBSYNC_DATA_DIR=tmp_path / "jobs",
        DUBSYNC_CACHE_DIR=tmp_path / "cache",
        DUBSYNC_VENV_ROOT=tmp_path / "venvs",
        GOOGLE_CLOUD_PROJECT="test-project",
        VERTEX_ACCESS_TOKEN="fake-token",
    )
    segs = [
        SpeechSegment(
            index=0, start=0.2, end=0.8, text="Right?", translated_text="¿Me sigues?",
            speaker_id="SPEAKER_00", speaker_slot="auto",
        )
    ]
    # Attempt 1 returns 12s runaway PCM; Attempt 2 returns 0.7s clean PCM
    long_b64 = base64.b64encode(b"\x01\x00" * (24000 * 12)).decode("ascii")
    short_b64 = base64.b64encode(b"\x01\x00" * int(24000 * 0.7)).decode("ascii")
    synth_attempts = []

    def fake_http(url: str, *, method: str = "POST", payload=None, **_kw):
        if method == "POST" and url.endswith("/voices"):
            return {"id": "v-retry-1"}
        if method == "POST" and ":generateContent" in url:
            synth_attempts.append(payload["contents"][0]["parts"][0]["text"])
            b64 = long_b64 if len(synth_attempts) == 1 else short_b64
            return {
                "candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "audio/L16;rate=24000", "data": b64}}]}}],
                "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 50},
            }
        if method == "DELETE":
            return {}
        raise AssertionError(f"Unexpected call {method} {url}")

    def fake_fit(raw_wav, aligned_wav, **_kw):
        aligned_wav.parent.mkdir(parents=True, exist_ok=True)
        aligned_wav.write_bytes(raw_wav.read_bytes())
        return aligned_wav, 1.0

    def fake_assemble(_clips, *, output_wav, dry_vocals_out=None, **_kw):
        output_wav.write_bytes(b"mix")
        if dry_vocals_out:
            dry_vocals_out.write_bytes(b"dry")
        return output_wav

    with (
        patch("app.pipeline.voice.vertex_http_json", side_effect=fake_http),
        patch("app.pipeline.voice.fit_segment_to_window", side_effect=fake_fit),
        patch("app.pipeline.voice.assemble_timeline_and_mix", side_effect=fake_assemble),
    ):
        res = run_voice_synthesis(
            segs, None, tmp_path / "job",
            target_lang="es", accent="Spain (Castilian Madrid)",
            total_duration_s=5.0, settings=settings,
        )
    assert len(synth_attempts) == 2
    assert res.aligned_clips[0].end_s - res.aligned_clips[0].start_s < 1.0
