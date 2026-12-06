"""Unit tests for pause splitting, bounded atempo clamping, MediaPipe FaceMesh drop-in, and patching."""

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
from app.pipeline.lipsync import ensure_latentsync_fp16_patch, ensure_mediapipe_face_detector
from app.pipeline.mediapipe_face_detector import (
    DUBSYNC_MEDIAPIPE_DETECTOR_MARKER,
    build_106_landmarks_from_mediapipe,
    compute_half_frame_roi,
    normalize_face_slot,
    select_face_for_slot,
)
from app.pipeline.translate import parse_llm_translation_json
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


def test_compute_bounded_atempo_clamps_to_088_115() -> None:
    assert compute_bounded_atempo(2.0, 1.0) == pytest.approx(1.15)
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


def test_ensure_latentsync_fp16_patch_and_mediapipe_dropin(tmp_path: Path) -> None:
    repo = tmp_path / "LatentSync"
    inf = repo / "scripts" / "inference.py"
    inf.parent.mkdir(parents=True)
    inf.write_text(
        "is_fp16_supported = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8\n",
        encoding="utf-8",
    )
    assert ensure_latentsync_fp16_patch(repo) is True
    assert "get_device_capability()[0] >= 7" in inf.read_text(encoding="utf-8")

    # Simulate upstream InsightFace file being replaced cleanly by our Apache-2.0 MediaPipe drop-in
    upstream_fd = repo / "latentsync" / "utils" / "face_detector.py"
    upstream_fd.parent.mkdir(parents=True, exist_ok=True)
    upstream_fd.write_text("from insightface.app import FaceAnalysis\n", encoding="utf-8")

    assert ensure_mediapipe_face_detector(repo) is True
    replaced = upstream_fd.read_text(encoding="utf-8")
    assert DUBSYNC_MEDIAPIPE_DETECTOR_MARKER in replaced
    assert "from insightface" not in replaced


def test_mediapipe_face_detector_106_mapping_roi_and_slot_selection() -> None:
    # 468 synthetic landmarks with distinct eye positions
    pts = [(float(i), float(i * 2)) for i in range(468)]
    pts[33] = (100.0, 200.0)
    pts[133] = (140.0, 200.0)
    pts[159] = (120.0, 190.0)
    pts[145] = (120.0, 210.0)
    pts[362] = (260.0, 200.0)
    pts[263] = (300.0, 200.0)
    pts[386] = (280.0, 190.0)
    pts[374] = (280.0, 210.0)

    lmk106 = build_106_landmarks_from_mediapipe(pts)
    assert len(lmk106) == 106
    assert lmk106[38] == pytest.approx((120.0, 200.0))  # Viewer's left eye center
    assert lmk106[88] == pytest.approx((280.0, 200.0))  # Viewer's right eye center

    # Half-frame ROIs for 1920x1080 wide podcast shot include slight overlap across center
    assert compute_half_frame_roi(1920, 1080, "left") == (0, 0, 1114, 1080)
    assert compute_half_frame_roi(1920, 1080, "right") == (806, 0, 1920, 1080)
    assert compute_half_frame_roi(1920, 1080, "auto") == (0, 0, 1920, 1080)
    assert normalize_face_slot("LEFT") == "left"
    assert normalize_face_slot("speaker_right") == "right"
    assert normalize_face_slot("unknown") == "auto"

    # Slot selection picks left speaker, right speaker, or largest face in auto mode
    left_face = ((180.0, 120.0, 380.0, 360.0), "L")
    right_face = ((1320.0, 100.0, 1620.0, 420.0), "R")  # Larger bbox area
    assert select_face_for_slot([left_face, right_face], 1920, "left")[1] == "L"
    assert select_face_for_slot([left_face, right_face], 1920, "right")[1] == "R"
    assert select_face_for_slot([left_face, right_face], 1920, "auto")[1] == "R"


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
    out_wav, ratio = fit_segment_to_window(raw_tts, aligned_wav, target_duration_s=0.90)
    assert out_wav.exists()
    assert 0.88 <= ratio <= 1.15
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
