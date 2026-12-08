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
from app.pipeline.stems import should_apply_ambience_leveler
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


def test_conditional_broadcast_ambience_leveler_rules() -> None:
    # Live convention interview: low music stem + audible crowd -> leveler ON
    assert should_apply_ambience_leveler(music_rms_db=-42.5, crowd_rms_db=-38.6) is True
    # Music + SFX video: loud music stem -> leveler OFF (preserve 100% musical dynamics)
    assert should_apply_ambience_leveler(music_rms_db=-18.0, crowd_rms_db=-40.0) is False
    # Clean studio podcast: quiet noise floor -> leveler OFF (never boost studio hiss)
    assert should_apply_ambience_leveler(music_rms_db=-56.0, crowd_rms_db=-58.0) is False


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
