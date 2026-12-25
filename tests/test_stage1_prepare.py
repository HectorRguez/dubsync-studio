"""Stage 1 behavioral tests — vocal windows, calm baseline refs, OC-SORT, MFCC, and scene cuts."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from scipy.io import wavfile

from libredub.stage1_prepare.gpu_active_speaker import (
    _asd_crop_box,
    _asd_warp_matrix,
    _compute_mfcc_13,
    _extract_tracks_and_asd_gpu,
    _keyframe_dims,
    _LightASDScorer,
    _layout_track_labels,
    _pick_keyframe_rel,
)
from libredub.stage1_prepare.gpu_faces import _decode_retinaface_detections, _landmarks_plausible
from libredub.stage1_prepare.gpu_tracking import (
    _interpolate_track_landmarks,
    _merge_scene_cuts,
    _track_shot_ocsort,
)
from libredub.stage1_prepare.gpu_whisper import transcribe_whisper_turbo
from libredub.stage1_prepare.windows import (
    build_speaker_reference_windows,
    extract_vocal_windows_from_envelope,
)
from libredub.types import SpeechSegment


@pytest.mark.parametrize(
    ("source_lang", "asked"),
    [("en-US", "en"), ("zh_CN", "zh"), ("English", "english"), ("auto", None), ("", None)],
)
def test_whisper_gets_the_source_language_without_its_region(
    monkeypatch: pytest.MonkeyPatch, source_lang: str, asked: str | None
) -> None:
    seen: list[dict[str, Any]] = []

    def _pipe(_audio: dict[str, Any], *, generate_kwargs: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        seen.append(generate_kwargs)
        return {"text": "Hi", "chunks": [{"text": "Hi", "timestamp": (0.0, 0.4)}]}

    model = SimpleNamespace(from_pretrained=lambda *_a, **_k: SimpleNamespace(to=lambda _d: None))
    processor = SimpleNamespace(from_pretrained=lambda _id: SimpleNamespace(tokenizer=None, feature_extractor=None))
    transformers = SimpleNamespace(
        AutoModelForSpeechSeq2Seq=model, AutoProcessor=processor, pipeline=lambda *_a, **_k: _pipe
    )
    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False), float32=None)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "soundfile", SimpleNamespace(read=lambda *_a, **_k: ([0.0], 16000)))
    transcribe_whisper_turbo(Path("vocals.wav"), source_lang=source_lang)
    assert seen[0].get("language") == asked


def test_extract_vocal_windows_from_envelope_adaptive_threshold() -> None:
    # 5 seconds @ 25 fps = 125 frames; two quiet speech bursts with silence in between
    env = [-75.0] * 125
    for i in range(10, 45):
        env[i] = -48.0
    for i in range(70, 110):
        env[i] = -50.0
    windows = extract_vocal_windows_from_envelope(env, fps=25.0)
    assert len(windows) == 2
    assert 0.3 <= windows[0][0] <= 0.5 and 1.7 <= windows[0][1] <= 1.9
    assert 2.7 <= windows[1][0] <= 2.9 and 4.3 <= windows[1][1] <= 4.5


def test_extract_vocal_windows_finds_the_only_line_of_a_mostly_silent_clip() -> None:
    env = [-75.0] * 2500
    assert extract_vocal_windows_from_envelope(env) == []
    env[500:600] = [-15.0] * 100  # 4 s of 100 s
    assert extract_vocal_windows_from_envelope(env) == [(20.0, 24.0)]


def test_extract_vocal_windows_preserves_quiet_chuckle_despite_later_shouting() -> None:
    # 10 seconds @ 25 fps = 250 frames:
    # - 0.72s-2.56s (f18-f64): normal dialogue (-15 dB)
    # - 2.60s-2.80s (f65-f70): brief pause (-46 dB)
    # - 2.84s-3.40s (f71-f85): quiet chuckle (-34 dB)
    # - 3.44s-5.08s (f86-f127): pure silence (-55 dB)
    # - 6.00s-9.00s (f150-f225): loud shouting (-9 dB, drives p95 up to -9 dB!)
    env = [-55.0] * 250
    for i in range(18, 64):
        env[i] = -15.0
    for i in range(64, 71):
        env[i] = -46.0
    for i in range(71, 86):
        env[i] = -34.0
    for i in range(150, 225):
        env[i] = -9.0

    windows = extract_vocal_windows_from_envelope(env, fps=25.0)
    assert len(windows) == 2
    # Window 0 must extend past the quiet chuckle (~3.40s) instead of truncating at 2.56s
    assert 0.68 <= windows[0][0] <= 0.76
    assert windows[0][1] >= 3.36
    # Loud shouting window stays cleanly separate (silence 3.44s-5.96s excluded)
    assert 5.95 <= windows[1][0] <= 6.05


def test_build_speaker_reference_windows_excludes_overlaps() -> None:
    segs = [
        SpeechSegment(index=0, start=0.0, end=5.0, text="a", speaker_id="SPEAKER_00", speaker_slot="left"),
        SpeechSegment(index=1, start=4.0, end=8.0, text="b", speaker_id="SPEAKER_01", speaker_slot="right"),
        SpeechSegment(index=2, start=9.0, end=14.0, text="c", speaker_id="SPEAKER_00", speaker_slot="left"),
    ]
    # Overlap [4.0, 5.0] is excluded from both speakers, and every piece loses 0.05 s at each end
    assert build_speaker_reference_windows(segs, max_total_s=20.0) == {
        "SPEAKER_00": [[0.05, 3.95], [9.05, 13.95]],
        "SPEAKER_01": [[5.05, 7.95]],
    }


def test_build_speaker_reference_windows_prefers_calm_baseline_over_shouting() -> None:
    segs = [
        SpeechSegment(index=0, start=0.72, end=2.56, text="You're ready.", speaker_id="SPEAKER_00", delivery_style="Warm encouraging", energy_offset_db=0.5),
        SpeechSegment(index=1, start=5.12, end=6.20, text="How's it looking?", speaker_id="SPEAKER_00", delivery_style="Urgent radio check-in", energy_offset_db=1.0),
        SpeechSegment(index=2, start=11.0, end=24.0, text="Go go go!", speaker_id="SPEAKER_00", delivery_style="Intense hyped-up shouting", energy_offset_db=1.5),
    ]
    # 1. Shouting & radio lines are filtered out in favor of calm speech
    refs_calm = build_speaker_reference_windows(segs)
    assert len(refs_calm["SPEAKER_00"]) == 1
    assert refs_calm["SPEAKER_00"][0][1] <= 2.60

    # 2. Graceful fallback if all segments are shouting (never empty)
    only_shout = [segs[2]]
    refs_fb = build_speaker_reference_windows(only_shout, max_total_s=8.0)
    assert len(refs_fb["SPEAKER_00"]) == 1
    assert refs_fb["SPEAKER_00"][0][1] - refs_fb["SPEAKER_00"][0][0] <= 8.01


@pytest.mark.parametrize(
    ("style", "line_db", "calm"),
    [
        ("Sober, measured narration", -25.0, True),
        ("Cheerful, warm", -25.0, True),
        ("Cheering with the crowd", -25.0, False),
        ("Crystal-clear, calm", -25.0, True),
        ("She cries softly", -25.0, False),
        ("Sobbing", -25.0, False),
        ("", -8.0, False),  # shouted, though the script does not say so
        ("", -20.0, True),
    ],
)
def test_build_speaker_reference_windows_judges_a_line_by_style_and_loudness(style, line_db, calm) -> None:
    segs = [
        SpeechSegment(index=0, start=0.0, end=3.0, text="a", speaker_id="SPEAKER_00"),
        SpeechSegment(index=1, start=4.0, end=8.0, text="b", speaker_id="SPEAKER_00", delivery_style=style),
    ]
    rms_10hz_db = [-25.0] * 30 + [-70.0] * 10 + [line_db] * 40
    refs = build_speaker_reference_windows(segs, source_vocal_rms_10hz_db=rms_10hz_db)
    assert refs["SPEAKER_00"] == [[0.05, 2.95]] + [[4.05, 7.95]] * calm


def test_ocsort_tracks_two_distinct_faces_across_frames() -> None:
    # Two faces moving gently across 20 frames in 1280x720
    all_faces = []
    for f in range(20):
        dx = f * 2
        all_faces.append([_det(100 + dx, 120, 160, 180, 0.99), _det(800 - dx, 130, 160, 180, 0.98)])

    tracks = _track_shot_ocsort(all_faces, 0, 20, full_w=1280, full_h=720)
    assert len(tracks) == 2
    cx_vals = sorted(t["cx"] / 1280.0 for t in tracks)
    assert cx_vals[0] < 0.30 and cx_vals[1] > 0.55


def test_merge_scene_cuts_adds_face_jump_cut_and_enforces_minimum_gap() -> None:
    all_faces = [[(280, 190, 200, 100, 360, 280, 0.99)] for _ in range(30)]
    all_faces += [[(830, 190, 750, 100, 910, 280, 0.99)] for _ in range(30)]
    cuts = _merge_scene_cuts(
        raw_cuts=[45, 47],
        cand_diffs=[(30, 9.0), (45, 22.0), (47, 16.0)],
        all_frame_faces=all_faces,
        n_frames=60,
        full_w=1280,
    )
    # 30 comes only from the face jump; 47 is closer than the 8-frame minimum shot length
    assert cuts == [0, 30, 45]


def test_compute_mfcc_13_returns_expected_frame_shape() -> None:
    sr = 16000
    t = np.linspace(0.0, 1.0, sr, endpoint=False)
    pcm = (0.3 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    mfcc = _compute_mfcc_13(pcm)
    assert mfcc.shape == (99, 13)  # 100 fps (10 ms hop)
    # From a separate implementation of the python_speech_features.mfcc defaults, not from the package itself
    np.testing.assert_allclose(
        mfcc[50],
        [19.478, 19.51, 2.644, -13.184, -26.179, -32.508, -28.699, -17.654, -2.376, 10.798, 18.874, 18.701, 12.379],
        atol=0.01,
    )


@pytest.mark.parametrize("n_frames", [60, 3710])
def test_score_track_batches_long_tracks_and_keeps_frame_order(n_frames: int) -> None:
    torch = pytest.importorskip("torch")
    batch_frames: list[int] = []

    def _forward_av(aud, vid):
        batch_frames.append(vid.shape[0] * vid.shape[1])
        return vid[:, :, 0, 0].reshape(-1) + aud[:, ::4, 0].reshape(-1)

    scorer = object.__new__(_LightASDScorer)
    scorer.device = "cpu"
    scorer.net = SimpleNamespace(model=SimpleNamespace(forward_av=_forward_av), lossAV=torch.nn.Identity())
    ramp = np.arange(n_frames)
    # 0..249 fits the uint8 crops; the audio carries the rest of the frame index
    crops = np.broadcast_to((ramp % 250).astype(np.uint8)[:, None, None], (n_frames, 112, 112)).copy()
    mfcc = np.repeat((ramp - ramp % 250).astype(np.float32), 4)[:, None].repeat(13, axis=1)
    scores = scorer.score_track(mfcc, crops)
    assert np.allclose(scores[2:-2], ramp[2:-2])
    assert max(batch_frames) <= 1500


def test_decode_retinaface_detections_boxes_and_5pt_landmarks() -> None:
    # Single anchor centered at (0.5, 0.5) with normalized size (0.25, 0.50) on full=1280x720
    priors = np.array([[0.50, 0.50, 0.25, 0.50]], dtype=np.float32)
    locs = np.array([[1.0, -0.5, 1.0, -2.0]], dtype=np.float32)
    # 5 landmarks encoded with variance 0.1 relative to prior center & size
    landms = np.array(
        [[-2.0, -1.0, 2.0, -1.0, 0.0, 0.5, -1.5, 2.0, 1.5, 2.0]],
        dtype=np.float32,
    )
    boxes, lm = _decode_retinaface_detections(
        locs, landms, priors, full_w=1280, full_h=720
    )
    assert boxes.shape == (1, 4)
    assert lm.shape == (1, 5, 2)

    # Expected box center: cx_n = 0.5 + 1.0*0.1*0.25 = 0.525, cy_n = 0.5 - 0.5*0.1*0.5 = 0.475
    exp_cx, exp_cy = 0.525 * 1280.0, 0.475 * 720.0
    # Expected box size (variance 0.2): prior size * exp(pre * 0.2)
    exp_w, exp_h = 0.25 * np.exp(0.2) * 1280.0, 0.50 * np.exp(-0.4) * 720.0
    assert np.allclose(
        boxes[0],
        [exp_cx - 0.5 * exp_w, exp_cy - 0.5 * exp_h, exp_cx + 0.5 * exp_w, exp_cy + 0.5 * exp_h],
        atol=1e-3,
    )

    # Expected landmarks: pri_c + pre * 0.1 * pri_wh scaled to full_w x full_h
    exp_lm = np.array(
        [
            [(0.50 - 2.0 * 0.1 * 0.25) * 1280.0, (0.50 - 1.0 * 0.1 * 0.50) * 720.0],
            [(0.50 + 2.0 * 0.1 * 0.25) * 1280.0, (0.50 - 1.0 * 0.1 * 0.50) * 720.0],
            [(0.50 + 0.0 * 0.1 * 0.25) * 1280.0, (0.50 + 0.5 * 0.1 * 0.50) * 720.0],
            [(0.50 - 1.5 * 0.1 * 0.25) * 1280.0, (0.50 + 2.0 * 0.1 * 0.50) * 720.0],
            [(0.50 + 1.5 * 0.1 * 0.25) * 1280.0, (0.50 + 2.0 * 0.1 * 0.50) * 720.0],
        ],
        dtype=np.float32,
    )
    assert np.allclose(lm[0], exp_lm, atol=1e-3)


def test_ocsort_carries_landmarks_and_interpolates() -> None:
    # Build a 20-frame track with 8-tuple detections (including 5-pt landmarks) and a 2-frame gap (8..9)
    all_faces = []
    for f in range(20):
        if 8 <= f <= 9:
            all_faces.append([])
            continue
        dx = float(f * 3)
        # Add +/- 1.5 px jitter on alternating frames to verify smoothing
        jitter = 1.5 if (f % 2 == 0) else -1.5
        lm = (
            (150.0 + dx + jitter, 175.0),
            (210.0 + dx + jitter, 175.0),
            (180.0 + dx + jitter, 215.0),
            (158.0 + dx + jitter, 248.0),
            (202.0 + dx + jitter, 248.0),
        )
        all_faces.append([(180.0 + dx, 210.0, 100.0 + dx, 120.0, 260.0 + dx, 300.0, 0.99, lm)])

    tracks = _track_shot_ocsort(all_faces, 0, 20, full_w=1280, full_h=720)
    assert len(tracks) == 1
    obs = tracks[0]["obs"]
    assert all(len(v) == 8 for v in obs.values())

    interp = _interpolate_track_landmarks(obs, 20)
    assert interp is not None
    assert len(interp) == 20
    assert all(len(fr) == 5 and all(len(pt) == 2 for pt in fr) for fr in interp)

    # Gap frame 9 should interpolate cleanly near the true linear nose position (180 + 9*3 = 207)
    nose_x_9 = interp[9][2][0]
    assert abs(nose_x_9 - 207.0) < 2.0

    # Smoothing should reduce frame-to-frame alternating jitter vs raw (+/- 3 px diff -> < 1.5 px residual)
    nose_xs = np.array([fr[2][0] for fr in interp], dtype=np.float32)
    linear_trend = 180.0 + 3.0 * np.arange(20, dtype=np.float32)
    assert float(np.std(nose_xs[2:18] - linear_trend[2:18])) < 1.0


# ----------------------------------------------------------------------
# Face filters, keyframes and single-pass Light-ASD crops
# ----------------------------------------------------------------------
_FRONTAL = ((0.30, 0.38), (0.70, 0.38), (0.50, 0.58), (0.35, 0.78), (0.65, 0.78))


def _det(x: float, y: float, w: float, h: float, score: float = 0.99, layout=_FRONTAL) -> tuple:
    """8-tuple detection for a face box; `layout` holds box-relative landmarks."""
    return (x + w / 2, y + h / 2, x, y, x + w, y + h, score, tuple((x + lx * w, y + ly * h) for lx, ly in layout))


def _flipped(layout) -> tuple:
    return tuple((lx, 1.0 - ly) for lx, ly in layout)


def test_landmarks_plausible_accepts_real_poses_and_rejects_non_faces() -> None:
    box = (100.0, 50.0, 200.0, 180.0)

    def _ok(layout) -> bool:
        return _landmarks_plausible(box, [(100.0 + lx * 100.0, 50.0 + ly * 130.0) for lx, ly in layout])

    profile = ((0.20, 0.38), (0.20, 0.38), (-0.05, 0.56), (0.18, 0.78), (0.18, 0.78))
    three_quarter = ((0.15, 0.36), (0.45, 0.38), (0.15, 0.58), (0.20, 0.78), (0.42, 0.80))
    rolled_40deg = ((0.45, 0.22), (0.80, 0.50), (0.48, 0.55), (0.22, 0.62), (0.48, 0.85))
    assert _ok(_FRONTAL) and _ok(profile) and _ok(three_quarter) and _ok(rolled_40deg)

    assert not _ok(_flipped(_FRONTAL))  # upside-down
    assert not _ok(((0.5, 0.5),) * 5)  # collapsed to a point
    assert not _ok((*_FRONTAL[:2], (0.5, 0.10), *_FRONTAL[3:]))  # nose above the eyes
    assert not _ok((*_FRONTAL[:2], (0.5, 1.10), *_FRONTAL[3:]))  # nose below the mouth
    assert not _ok(((1.6, 0.38), *_FRONTAL[1:]))  # scattered far outside the box
    assert not _ok(((0.30, -0.5), *_FRONTAL[1:]))  # scattered far above the box


def test_ocsort_spawns_at_070_and_byte_keeps_low_confidence_profiles() -> None:
    def _run(scores: list[float]) -> list[dict]:
        faces = [[_det(400 + 2 * f, 200, 120, 150, sc)] for f, sc in enumerate(scores)]
        return _track_shot_ocsort(faces, 0, len(faces), 1280, 720)

    # Never reaching 0.70 spawns nothing, a steady 0.70 does
    assert _run([0.65] * 30) == []
    assert len(_run([0.70] * 30)) == 1
    # Once spawned, a face dropping to 0.30 (side profile, motion blur) stays on one track throughout
    tracks = _run([0.95] * 5 + [0.30] * 20 + [0.95] * 5)
    assert len(tracks) == 1
    assert sorted(tracks[0]["obs"]) == list(range(30))


def test_ocsort_only_gates_track_spawning_on_landmarks() -> None:
    inverted = _flipped(_FRONTAL)
    never_a_face = [[_det(400, 200, 120, 150, 0.95, inverted)] for _ in range(30)]
    assert _track_shot_ocsort(never_a_face, 0, 30, 1280, 720) == []
    # A running track keeps going through frames whose landmarks go bad
    mixed = [[_det(400, 200, 120, 150, 0.95, _FRONTAL if f < 5 else inverted)] for f in range(30)]
    tracks = _track_shot_ocsort(mixed, 0, 30, 1280, 720)
    assert len(tracks) == 1 and len(tracks[0]["obs"]) == 30


def test_ocsort_drops_edge_corner_track_beside_dominant_face() -> None:
    # Charade S01: 193x256 foreground face + chair corner in the top-right edge for 62% of the shot
    def _shot(corner: tuple, corner_frames: range, face: tuple = (602, 149, 193, 256)) -> list[dict]:
        faces = [[_det(*face)] + ([_det(*corner)] if f in corner_frames else []) for f in range(130)]
        return _track_shot_ocsort(faces, 0, 130, 1280, 720)

    corner = (1180, 0, 90, 115)
    assert [round(t["cx"]) for t in _shot(corner, range(32, 112))] == [698]
    # Kept: present all shot, away from the edge, or no dominant face to compare with
    assert len(_shot(corner, range(130))) == 2
    assert len(_shot((1100, 60, 90, 115), range(32, 112))) == 2
    assert len(_shot((1220, 0, 60, 55), range(32, 112), face=(602, 149, 110, 140))) == 2
    # Kept: a second speaker leaning in from the edge at a comparable size
    assert len(_shot((1100, 100, 178, 200), range(32, 112))) == 2


def test_ocsort_drops_tiny_flicker_but_keeps_mid_ground_speakers() -> None:
    # Charade S06 (127 frames): wide shot, mid-ground speakers, and passers-by of 14-21% coverage
    faces = []
    for f in range(127):
        fr = [_det(303, 86, 56, 90), _det(560, 300, 85, 124)]
        if f < 97:
            fr.append(_det(899, 311, 54, 50))  # tiny (2700 px) but present 76% of the shot
        if 90 <= f < 108:
            fr.append(_det(1060, 301, 32, 49))
        if 27 <= f < 54:
            fr.append(_det(760, 378, 47, 47))
        faces.append(fr)
    tracks = _track_shot_ocsort(faces, 0, 127, 1280, 720)
    assert [round(t["cx"]) for t in tracks] == [331, 602, 926]

    # The only face of a shot survives, however small and brief
    alone = [[_det(760, 378, 47, 47)] if 27 <= f < 54 else [] for f in range(127)]
    assert len(_track_shot_ocsort(alone, 0, 127, 1280, 720)) == 1


def test_ocsort_min_obs_rejects_four_frame_flicker_but_not_very_short_shots() -> None:
    faces = [[_det(400, 200, 120, 150)] if f < 4 else [] for f in range(30)]
    assert _track_shot_ocsort(faces, 0, 30, 1280, 720) == []
    assert len(_track_shot_ocsort(faces, 0, 4, 1280, 720)) == 1


def test_keyframe_prefers_midpoint_over_frame_zero_on_ties() -> None:
    face = {k: _det(500, 150, 190, 250) for k in range(100)}
    assert _pick_keyframe_rel([face], [[0, 99]], 100) == 50
    assert _pick_keyframe_rel([{0: face[0]}], [[0, 0]], 1) == 0

    # Most faces still wins over the midpoint, taking the tie closest to it
    late = {k: _det(900, 150, 190, 250) for k in range(80, 100)}
    assert _pick_keyframe_rel([face, late], [[0, 99], [80, 99]], 100) == 80


def test_keyframe_prefers_detected_plausible_and_larger_faces_in_middle_half() -> None:
    def _pick(face_at) -> int:
        obs = {k: fc for k in range(100) if (fc := face_at(k)) is not None}
        return _pick_keyframe_rel([obs], [[0, 99]], 100)

    # Midpoint falls in a detection gap / on implausible landmarks: step to the nearest good frame
    assert _pick(lambda k: None if 45 <= k <= 56 else _det(500, 150, 190, 250)) == 44
    bad = _flipped(_FRONTAL)
    assert _pick(lambda k: _det(500, 150, 190, 250, layout=bad if 45 <= k <= 56 else _FRONTAL)) == 44
    # A clearly larger face later in the middle half wins; one outside the middle half does not
    assert _pick(lambda k: _det(500, 150, 190 * (1.5 if k >= 65 else 1), 250)) == 65
    assert _pick(lambda k: _det(500, 150, 190 * (1.5 if k >= 90 else 1), 250)) == 50


def test_keyframe_dims_and_label_layout_keep_every_label_readable() -> None:
    assert [_keyframe_dims(n) for n in (1, 3, 4, 8)] == [(512, 288), (512, 288), (640, 360), (640, 360)]

    # Charade S06 keyframe boxes scaled to 640x360, plus faces in the image corners
    s06 = [(151, 43, 180, 88), (212, 192, 241, 234), (247, 203, 271, 242), (256, 173, 287, 215),
           (428, 189, 451, 214), (449, 156, 478, 197), (484, 151, 501, 175), (487, 147, 507, 179)]  # fmt: skip
    corners = [(1, 1, 40, 50), (600, 1, 638, 50), (1, 310, 40, 358), (600, 310, 638, 358)]
    crowd = [(300 + 4 * i, 160, 330 + 4 * i, 200) for i in range(8)]
    for boxes in (s06, corners, crowd):
        labels = _layout_track_labels(boxes, [(24, 20)] * len(boxes), 640, 360)
        for i, (x1, y1, x2, y2) in enumerate(labels):
            assert 0 <= x1 and 0 <= y1 and x2 <= 640 and y2 <= 360
            for ox1, oy1, ox2, oy2 in labels[:i]:
                assert x2 <= ox1 or ox2 <= x1 or y2 <= oy1 or oy2 <= y1


def test_asd_crop_from_detector_size_gray_matches_full_res_coordinates() -> None:
    full_w, full_h, det_w, det_h = 1280, 720, 640, 352  # sx=0.5 but sy=0.489: axes scale differently
    box = _asd_crop_box(700.3, 300.7, 128.4)
    assert box == (521, 172, 880, 532)

    def _source_xy(sx: float, sy: float) -> tuple[np.ndarray, np.ndarray]:
        m = _asd_warp_matrix(box, sx, sy)
        d = np.arange(112, dtype=np.float64)
        # Pixel index -> continuous full-frame position (pixel centres sit at +0.5)
        return (m[0, 0] * d + m[0, 2] + 0.5) / sx, (m[1, 1] * d + m[1, 2] + 0.5) / sy

    full_x, full_y = _source_xy(1.0, 1.0)
    det_x, det_y = _source_xy(det_w / full_w, det_h / full_h)
    assert np.allclose(full_x, det_x) and np.allclose(full_y, det_y)
    # The input is the central half of the crop box
    assert np.allclose([full_x.mean(), full_y.mean()], [(521 + 880) / 2, (172 + 532) / 2])
    assert np.isclose(full_x[-1] - full_x[0], 111 * (880 - 521) / 224)


def test_asd_crop_112_matches_resize_and_pads_off_frame() -> None:
    cv2 = pytest.importorskip("cv2")
    from libredub.stage1_prepare.gpu_active_speaker import _asd_crop_112

    rng = np.random.default_rng(0)
    full = cv2.GaussianBlur(rng.integers(0, 256, (720, 1280), dtype=np.uint8), (0, 0), 6)
    full = cv2.normalize(full, None, 0, 255, cv2.NORM_MINMAX)
    x1, y1, x2, y2 = box = _asd_crop_box(700.3, 300.7, 128.4)
    reference = cv2.resize(full[y1:y2, x1:x2], (224, 224), interpolation=cv2.INTER_LINEAR)[56:168, 56:168]
    crop = _asd_crop_112(full, box, 1280, 720)
    assert crop.shape == (112, 112) and crop.dtype == np.uint8
    assert np.mean(np.abs(crop.astype(int) - reference)) < 1.0

    det = cv2.resize(full, (640, 352), interpolation=cv2.INTER_AREA)
    assert np.mean(np.abs(_asd_crop_112(det, box, 1280, 720).astype(int) - reference)) < 3.0
    # Off-frame area uses the neutral 110 fill
    assert np.all(_asd_crop_112(full, _asd_crop_box(-900.0, 300.0, 100.0), 1280, 720) == 110)


def test_downscaled_gray_restores_full_res_sharpness() -> None:
    cv2 = pytest.importorskip("cv2")
    from libredub.stage1_prepare.gpu_active_speaker import _asd_crop_112, _downscaled_gray

    # Softened Light-ASD input reads as speech, so RAM crops must keep the detail level of full-res ones
    noise = np.random.default_rng(0).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    # sigma 1 loses about as much detail (~40%) in the downscale as real mid-ground film faces do
    full = cv2.normalize(cv2.GaussianBlur(noise, (0, 0), 1), None, 0, 255, cv2.NORM_MINMAX)
    det = cv2.resize(full, (640, 352), interpolation=cv2.INTER_AREA)
    box = _asd_crop_box(700.0, 300.0, 60.0)

    def _detail(gray: np.ndarray) -> float:
        return float(cv2.Laplacian(_asd_crop_112(gray, box, 1280, 720), cv2.CV_64F).std())

    target = _detail(cv2.cvtColor(full, cv2.COLOR_BGR2GRAY))
    plain = _detail(cv2.cvtColor(det, cv2.COLOR_BGR2GRAY))
    assert plain < target
    assert abs(_detail(_downscaled_gray(det)) - target) < abs(plain - target)
    flat = np.full((352, 640, 3), 140, dtype=np.uint8)
    assert np.all(_downscaled_gray(flat) == 140)


@pytest.mark.parametrize(("n_faces", "dims"), [(1, (512, 288)), (3, (512, 288)), (4, (640, 360)), (8, (640, 360))])
def test_render_keyframe_jpg_is_native_size(n_faces: int, dims: tuple[int, int]) -> None:
    pytest.importorskip("cv2")
    image = pytest.importorskip("PIL.Image")
    import io

    from libredub.stage1_prepare.gpu_active_speaker import _render_keyframe_jpg

    boxes = [[100.0 + 140 * i, 200.0, 190.0 + 140 * i, 320.0] for i in range(n_faces)]
    jpg = _render_keyframe_jpg(np.full((720, 1280, 3), 90, dtype=np.uint8), boxes, 1280, 720)
    img = image.open(io.BytesIO(jpg))
    assert img.format == "JPEG" and img.size == dims


@pytest.mark.parametrize(("full_w", "full_h"), [(720, 1280), (960, 720), (1280, 720), (2560, 1080)])
def test_render_keyframe_jpg_keeps_face_proportions(full_w: int, full_h: int) -> None:
    pytest.importorskip("cv2")
    image = pytest.importorskip("PIL.Image")
    import io

    from libredub.stage1_prepare.gpu_active_speaker import _render_keyframe_jpg

    frame = np.full((full_h, full_w, 3), 90, dtype=np.uint8)
    frame[200:600, 200:600] = 255  # a white square that the face box outlines
    jpg = _render_keyframe_jpg(frame, [[200.0, 200.0, 600.0, 600.0]], full_w, full_h)
    rgb = np.asarray(image.open(io.BytesIO(jpg)).convert("RGB")).astype(int)
    ys, xs = np.nonzero(rgb.min(axis=2) > 200)
    side = 400 * min(512 / full_w, 288 / full_h)
    # The box outline covers 2 px of the square on each side
    assert np.allclose([np.ptp(xs), np.ptp(ys)], side - 4, atol=2.5)


def test_extract_reads_video_once_and_streams_long_videos(tmp_path, monkeypatch) -> None:
    cv2 = pytest.importorskip("cv2")
    image = pytest.importorskip("PIL.Image")
    import io
    import wave

    # Frame brightness encodes the frame index, so crops and keyframes can be traced back to their frame
    n = 40
    video, vocals = tmp_path / "v.mp4", tmp_path / "a.wav"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (1280, 720))
    for f in range(n):
        writer.write(np.full((720, 1280, 3), 30 + 5 * f, dtype=np.uint8))
    writer.release()
    with wave.open(str(vocals), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * int(16000 * n / 25))

    reads = []
    real_capture = cv2.VideoCapture
    cap = real_capture(str(video))
    levels = [cv2.cvtColor(cap.read()[1], cv2.COLOR_BGR2GRAY).mean() for _ in range(n)]  # as decoded, ~5 apart
    cap.release()

    class _CountingCapture:
        def __init__(self, path: str) -> None:
            self._cap = real_capture(path)

        def read(self):
            reads.append(1)
            return self._cap.read()

        def __getattr__(self, name: str):
            return getattr(self._cap, name)

    monkeypatch.setattr(cv2, "VideoCapture", _CountingCapture)

    class _Faces:
        provider = "fake"

        def detect_dims(self, w: int, h: int) -> tuple[int, int]:
            return 640, 352

        def detect_batch(self, frames, *, full_w: int, full_h: int) -> list[list[tuple]]:
            return [[_det(500, 200, 190, 250)] for _ in frames]

    class _Asd:
        def __init__(self) -> None:
            self.crops: list[np.ndarray] = []

        def score_track(self, mfcc: np.ndarray, crops: np.ndarray) -> list[float]:
            assert mfcc.shape == (4 * len(crops), 13)
            self.crops.append(crops)
            return [1.0] * len(crops)

    def _run(max_ram: int) -> tuple[dict, np.ndarray, int]:
        reads.clear()
        asd = _Asd()
        out = _extract_tracks_and_asd_gpu(
            str(video), _Faces(), asd, wait_clean_vocals_fn=lambda: vocals, max_ram_gray_frames=max_ram
        )
        return out, asd.crops[0], len(reads)

    ram, ram_crops, ram_reads = _run(n)
    stream, stream_crops, stream_reads = _run(n - 1)
    assert ram["stats"]["asd_frames_from"] == "ram" and stream["stats"]["asd_frames_from"] == "stream"
    assert ram_reads == n + 1 + 1  # one pass (plus its end-of-file read) and a single keyframe
    assert stream_reads == 2 * n + 1

    for out, crops in ((ram, ram_crops), (stream, stream_crops)):
        assert crops.shape == (n, 112, 112)
        assert np.allclose(crops.mean(axis=(1, 2)), levels, atol=1.0)
        (shot,) = out["shots"]
        assert (shot["s0"], shot["s1"]) == (0, n)
        assert shot["tracks"][0]["asd_scores"] == [1.0] * n
        img = image.open(io.BytesIO(shot["keyframe_jpg"]))
        assert img.size == (512, 288)
        assert abs(img.convert("L").getpixel((20, 270)) - levels[n // 2]) <= 2.0


@pytest.mark.parametrize("failing", ["detector", "scorer"])
def test_extract_leaves_no_decoder_thread_behind_when_a_model_fails(tmp_path, failing) -> None:
    cv2 = pytest.importorskip("cv2")
    import threading

    # More frames than the detector queue holds, and more shots (a cut every 50 frames) than the scorer queue holds
    video, vocals = tmp_path / "v.mp4", tmp_path / "a.wav"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (160, 96))
    for f in range(450):
        writer.write(np.full((96, 160, 3), 40 if f // 50 % 2 else 200, dtype=np.uint8))
    writer.release()
    wavfile.write(vocals, 16000, np.zeros(16000 * 18, dtype=np.int16))

    def _out_of_memory(*_args, **_kwargs):
        raise RuntimeError("CUDA out of memory")

    def _detect(frames, **_kwargs):
        return [[_det(50, 20, 40, 50)] for _ in frames]

    faces = SimpleNamespace(
        detect_dims=lambda w, h: (w, h), detect_batch=_out_of_memory if failing == "detector" else _detect
    )
    before = threading.active_count()
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        _extract_tracks_and_asd_gpu(
            str(video), faces, SimpleNamespace(score_track=_out_of_memory), wait_clean_vocals_fn=lambda: vocals
        )
    assert threading.active_count() == before
