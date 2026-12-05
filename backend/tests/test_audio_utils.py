"""Unit tests for pause splitting, bounded atempo clamping, FFmpeg chains, and patching."""

from __future__ import annotations

import shutil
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
from app.pipeline.lipsync import ensure_latentsync_fp16_patch
from app.pipeline.translate import parse_llm_translation_json
from app.schemas import WordTimestamp


def test_split_words_on_pauses_splits_at_035s_gap() -> None:
    words = [
        WordTimestamp(word="Hello", start=0.10, end=0.45),
        WordTimestamp(word="world", start=0.50, end=0.90),
        # 0.45s acoustic pause (>= 0.35s) -> must split here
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


def test_compute_bounded_atempo_clamps_to_088_115() -> None:
    # Actual 2.0s vs target 1.0s -> raw 2.0x, must clamp to 1.15x
    assert compute_bounded_atempo(2.0, 1.0) == pytest.approx(1.15)
    # Actual 0.5s vs target 1.0s -> raw 0.5x, must clamp to 0.88x
    assert compute_bounded_atempo(0.5, 1.0) == pytest.approx(0.88)
    # Within deadband (1.01x) -> 1.0
    assert compute_bounded_atempo(1.01, 1.0) == pytest.approx(1.0)
    # In-range (1.10x) -> exact
    assert compute_bounded_atempo(1.10, 1.0) == pytest.approx(1.10)
    # Zero/negative safety
    assert compute_bounded_atempo(0.0, 1.0) == pytest.approx(1.0)


def test_build_atempo_filter_chain_handles_normal_and_extreme_ratios() -> None:
    assert build_atempo_filter_chain(1.0) == "anull"
    assert build_atempo_filter_chain(1.12) == "atempo=1.1200"
    assert build_atempo_filter_chain(2.4) == "atempo=2.0000,atempo=1.2000"
    assert build_atempo_filter_chain(0.4) == "atempo=0.5000,atempo=0.8000"
    with pytest.raises(ValueError):
        build_atempo_filter_chain(0.0)


def test_parse_llm_translation_json_handles_fenced_response() -> None:
    raw = """```json
    {
      "segments": [
        {"index": 0, "translated_text": "Hola mundo."},
        {"index": 1, "translated_text": "Sin acento extranjero."}
      ]
    }
    ```"""
    parsed = parse_llm_translation_json(raw, expected_count=2)
    assert parsed == {0: "Hola mundo.", 1: "Sin acento extranjero."}


def test_ensure_latentsync_fp16_patch(tmp_path: Path) -> None:
    repo = tmp_path / "LatentSync"
    inf = repo / "scripts" / "inference.py"
    inf.parent.mkdir(parents=True)
    inf.write_text(
        "is_fp16_supported = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8\n",
        encoding="utf-8",
    )
    assert ensure_latentsync_fp16_patch(repo) is True
    assert "get_device_capability()[0] >= 7" in inf.read_text(encoding="utf-8")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_fit_segment_and_room_tone_mix_with_real_ffmpeg(tmp_path: Path) -> None:
    # Create a 1.0s tone padded with 0.3s leading + 0.3s trailing silence (total 1.6s)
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
    out_wav, ratio = fit_segment_to_window(raw_tts, aligned_wav, target_duration_s=0.90)
    assert out_wav.exists()
    assert 0.88 <= ratio <= 1.15
    trimmed_dur = probe_media_duration(out_wav)
    # Silence was trimmed so duration is tightly aligned around ~0.90s (well below 1.6s)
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
