"""Unit tests for audio timing utilities, Qwen4 Director JSON parsing, and open-weight voice synthesis."""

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
from app.pipeline.qwen4_director import _extract_json_payload, sanitize_vocal_tags
from app.pipeline.voice import build_voice_design_prompt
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


def test_extract_qwen4_json_handles_thought_and_fences() -> None:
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
        }
      ]
    }
    ```"""
    parsed, clean, err = _extract_json_payload(raw)
    assert clean is True and err == ""
    assert parsed["segments"][0]["translated_text"] == "Hola mundo."
    assert "Madrid" in parsed["speaker_casting"]["SPEAKER_00"]
    assert sanitize_vocal_tags("Hola <whisper>bajo</whisper> [bad] <unknown>") == "Hola <whisper>bajo</whisper>"


def test_voice_design_prompt_formatting() -> None:
    prompt = build_voice_design_prompt(
        accent="Mexico (CDMX)",
        accent_style_prompt="Warm documentary tone",
        casting_instruction="Adult female, 30s, crisp conversational cadence.",
    )
    assert "Adult female" in prompt
    assert "Mexico (CDMX)" in prompt
    assert "Warm documentary tone" in prompt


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


def test_run_voice_synthesis_open_weight_zero_gcp_flow(tmp_path: Path) -> None:
    from unittest.mock import patch
    from app.config import Settings
    from app.pipeline.voice import run_voice_synthesis
    from app.schemas import SpeechSegment

    settings = Settings(
        DUBSYNC_DATA_DIR=tmp_path / "jobs",
        DUBSYNC_CACHE_DIR=tmp_path / "cache",
        GOOGLE_CLOUD_PROJECT="",
    )
    segs = [
        SpeechSegment(
            index=0, start=0.2, end=0.9, text="Right?", translated_text="¿Me sigues?",
            speaker_id="SPEAKER_00", speaker_slot="auto",
        )
    ]

    def _mk_wav(p: Path, dur_s: float) -> Path:
        p.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(p), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            wf.writeframes(b"\x01\x00" * int(24000 * dur_s))
        return p

    def fake_stock(specs):
        return {str(s["speaker_id"]): _mk_wav(tmp_path / f"anc_{s['speaker_id']}.wav", 3.0) for s in specs}, {"usd": 0.0}

    def fake_ov2(native_anchors, _segs):
        return {spk: (p.read_bytes(), txt) for spk, (p, txt) in native_anchors.items()}, {"usd": 0.0, "wall_s": 0.2}

    def fake_drama3(_anchors, batches, suffix):
        return {b.index: _mk_wav(tmp_path / f"b_{b.index}{suffix}.wav", 0.65) for b in batches}, {"usd": 0.0, "clips_synthesized": len(batches)}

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
        patch("app.pipeline.voice.trim_tts_silence", side_effect=lambda src, dst, **_kw: dst.write_bytes(src.read_bytes()) or dst),
        patch("app.pipeline.voice.fit_segment_to_window", side_effect=fake_fit),
        patch("app.pipeline.voice.assemble_timeline_and_mix", side_effect=fake_assemble),
    ):
        res = run_voice_synthesis(
            segs, None, tmp_path / "job",
            target_lang="es", accent="Spain (Castilian Madrid)",
            total_duration_s=5.0,
            stock_anchor_synthesizer=fake_stock,
            hybrid_anchor_builder=fake_ov2,
            hybrid_batch_synthesizer=fake_drama3,
            enable_duration_feedback=False,
            settings=settings,
        )
    assert len(res.aligned_clips) == 1
    assert res.aligned_clips[0].end_s - res.aligned_clips[0].start_s < 1.0
