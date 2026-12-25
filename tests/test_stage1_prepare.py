"""Stage 1 behavioral tests — vocal windows, calm baseline refs, OC-SORT, MFCC, and scene cuts."""

from __future__ import annotations

import numpy as np
import pytest

from libredub.stage1_prepare.gpu_active_speaker import (
    _asd_crop_box,
    _asd_warp_matrix,
    _compute_mfcc_13,
    _extract_tracks_and_asd_gpu,
    _keyframe_dims,
    _layout_track_labels,
    _pick_keyframe_rel,
)
from libredub.stage1_prepare.gpu_faces import _decode_retinaface_detections, _landmarks_plausible
from libredub.stage1_prepare.gpu_tracking import (
    _interpolate_track_landmarks,
    _merge_scene_cuts,
    _track_shot_ocsort,
)
from libredub.stage1_prepare.windows import (
    build_speaker_reference_windows,
    extract_vocal_windows_from_envelope,
    vocal_envelope_db,
)
from libredub.types import SpeechSegment


def test_extract_vocal_windows_from_envelope_adaptive_threshold() -> None:
    # 5 seconds @ 25 fps = 125 frames; two clear speech bursts with silence in between
    env = [-75.0] * 125
    for i in range(10, 45):
        env[i] = -18.0
    for i in range(70, 110):
        env[i] = -20.0
    windows = extract_vocal_windows_from_envelope(env, fps=25.0)
    assert len(windows) == 2
    assert 0.3 <= windows[0][0] <= 0.5 and 1.7 <= windows[0][1] <= 1.9
    assert 2.7 <= windows[1][0] <= 2.9 and 4.3 <= windows[1][1] <= 4.5


def test_extract_vocal_windows_preserves_quiet_chuckle_despite_later_shouting() -> None:
    # 10 seconds @ 25 fps = 250 frames:
    # - 0.72s-2.56s (f18-f64): normal dialogue (-15 dB)
    # - 2.60s-2.80s (f65-f70): brief pause (-46 dB)
    # - 2.84s-3.40s (f71-f85): quiet chuckle (-34 dB to -30 dB)
    # - 3.44s-5.08s (f86-f127): pure silence (-55 dB)
    # - 6.00s-9.00s (f150-f225): loud shouting (-9 dB, drives p95 up to -9 dB!)
    env = [-55.0] * 250
    for i in range(18, 64):
        env[i] = -15.0
    for i in range(64, 71):
        env[i] = -46.0
    for i in range(71, 86):
        env[i] = -34.0 if i % 2 == 0 else -30.0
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
    refs = build_speaker_reference_windows(segs, max_total_s=20.0)
    assert "SPEAKER_00" in refs and "SPEAKER_01" in refs
    # Overlap [4.0, 5.0] must be excluded from both speakers
    for a, b in refs["SPEAKER_00"]:
        assert b <= 4.05 or a >= 4.95
    for a, b in refs["SPEAKER_01"]:
        assert a >= 4.95


def test_build_speaker_reference_windows_prefers_calm_baseline_over_shouting() -> None:
    segs = [
        SpeechSegment(index=0, start=0.72, end=2.56, text="You're ready.", speaker_id="SPEAKER_00", delivery_style="Warm encouraging", energy_offset_db=0.5),
        SpeechSegment(index=1, start=5.12, end=6.20, text="How's it looking?", speaker_id="SPEAKER_00", delivery_style="Urgent radio check-in", energy_offset_db=1.0),
        SpeechSegment(index=2, start=11.0, end=24.0, text="Go go go!", speaker_id="SPEAKER_00", delivery_style="Intense hyped-up shouting", energy_offset_db=1.5),
    ]
    # 1. Explicit Stage 2 calm speaker_voice_refs wins directly
    refs_pref = build_speaker_reference_windows(segs, preferred_voice_refs={"SPEAKER_00": [0.72, 2.56]})
    assert refs_pref["SPEAKER_00"] == [[0.77, 2.51]]

    # 2. Without preferred_voice_refs, shouting & radio lines are filtered out in favor of calm speech
    refs_calm = build_speaker_reference_windows(segs)
    assert len(refs_calm["SPEAKER_00"]) == 1
    assert refs_calm["SPEAKER_00"][0][1] <= 2.60

    # 3. Graceful fallback if all segments are shouting (never empty)
    only_shout = [segs[2]]
    refs_fb = build_speaker_reference_windows(only_shout, max_total_s=8.0)
    assert len(refs_fb["SPEAKER_00"]) == 1
    assert refs_fb["SPEAKER_00"][0][1] - refs_fb["SPEAKER_00"][0][0] <= 8.01


def test_ocsort_tracks_two_distinct_faces_across_frames() -> None:
    # Two faces moving gently across 20 frames in 1280x720: (cx, cy, x1, y1, x2, y2, score)
    all_faces = []
    for f in range(20):
        dx = f * 2
        f_left = (180 + dx, 210, 100 + dx, 120, 260 + dx, 300, 0.99)
        f_right = (880 - dx, 220, 800 - dx, 130, 960 - dx, 310, 0.98)
        all_faces.append([f_left, f_right])

    tracks = _track_shot_ocsort(all_faces, 0, 20, full_w=1280)
    assert len(tracks) == 2
    cx_vals = sorted(t["cx"] / 1280.0 for t in tracks)
    assert cx_vals[0] < 0.30 and cx_vals[1] > 0.55


def test_merge_scene_cuts_detects_real_cut_and_ignores_flash() -> None:
    all_faces = [[(280, 190, 200, 100, 360, 280, 0.99)] for _ in range(30)]
    all_faces += [[(830, 190, 750, 100, 910, 280, 0.99)] for _ in range(30)]
    cuts = _merge_scene_cuts(
        raw_cuts=[30, 32],
        cand_diffs=[(30, 22.0), (32, 16.0)],
        all_frame_faces=all_faces,
        n_frames=60,
        full_w=1280,
        min_cut_gap=8,
    )
    assert cuts[0] == 0
    assert 30 in cuts
    assert 32 not in cuts  # within min_cut_gap


def test_compute_mfcc_13_returns_expected_frame_shape() -> None:
    sr = 16000
    t = np.linspace(0.0, 1.0, sr, endpoint=False)
    pcm = (0.3 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    mfcc = _compute_mfcc_13(pcm, sample_rate=sr)
    assert mfcc.ndim == 2 and mfcc.shape[1] == 13
    assert 95 <= mfcc.shape[0] <= 105  # 100 fps (10 ms hop)


def test_vocal_envelope_is_the_source_minus_background_and_yields_speech_windows() -> None:
    sr = 8000
    t = np.arange(sr * 4) / sr
    music = 0.2 * np.sin(2.0 * np.pi * 110.0 * t)
    voice = np.where((t >= 1.0) & (t < 2.5), 0.25 * np.sin(2.0 * np.pi * 300.0 * t), 0.0)

    def _stereo(x: np.ndarray) -> np.ndarray:
        return (np.column_stack([x, x]) * 32767.0).astype(np.int16)

    env = vocal_envelope_db(_stereo(music + voice), _stereo(music), sr)
    assert len(env) == 100  # 25 fps
    assert env[10] < -70.0  # loud music alone is not voice
    assert -17.0 < env[40] < -13.0  # 0.25 sine = -15 dBFS RMS
    windows = extract_vocal_windows_from_envelope(env, fps=25.0)
    assert len(windows) == 1
    assert abs(windows[0][0] - 1.0) <= 0.1 and abs(windows[0][1] - 2.5) <= 0.1


def test_decode_retinaface_detections_boxes_and_5pt_landmarks() -> None:
    # Single anchor centered at (0.5, 0.5) with normalized size (0.25, 0.50) on det=640x352 -> full=1280x720
    priors = np.array([[0.50, 0.50, 0.25, 0.50]], dtype=np.float32)
    locs = np.array([[1.0, -0.5, 0.0, 0.0]], dtype=np.float32)
    # 5 landmarks encoded with variance 0.1 relative to prior center & size
    landms = np.array(
        [[-2.0, -1.0, 2.0, -1.0, 0.0, 0.5, -1.5, 2.0, 1.5, 2.0]],
        dtype=np.float32,
    )
    boxes, lm = _decode_retinaface_detections(
        locs, landms, priors, det_w=640, det_h=352, full_w=1280, full_h=720
    )
    assert boxes.shape == (1, 4)
    assert lm.shape == (1, 5, 2)

    # Expected box center: cx_n = 0.5 + 1.0*0.1*0.25 = 0.525, cy_n = 0.5 - 0.5*0.1*0.5 = 0.475
    exp_cx, exp_cy = 0.525 * 1280.0, 0.475 * 720.0
    exp_w, exp_h = 0.25 * 1280.0, 0.50 * 720.0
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


def test_ocsort_carries_landmarks_and_interpolates_with_legacy_fallback() -> None:
    import json

    from libredub.gpu.wire import _from_json_safe, _to_json_safe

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

    tracks = _track_shot_ocsort(all_faces, 0, 20, full_w=1280)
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

    # JSON roundtrip preserves exact landmarks
    payload = _from_json_safe(json.loads(json.dumps(_to_json_safe({"landmarks": interp}))))
    assert payload["landmarks"] == interp

    # Legacy 7-tuple observations (no landmarks) return None cleanly
    legacy_obs = {k: v[:7] for k, v in obs.items()}
    assert _interpolate_track_landmarks(legacy_obs, 20) is None


# ----------------------------------------------------------------------
# Face filters, keyframes and single-pass Light-ASD crops
# ----------------------------------------------------------------------
_FRONTAL = ((0.30, 0.38), (0.70, 0.38), (0.50, 0.58), (0.35, 0.78), (0.65, 0.78))


def _det(x: float, y: float, w: float, h: float, score: float = 0.99, layout=_FRONTAL) -> tuple:
    """8-tuple detection for a face box; `layout` holds box-relative landmarks (None = legacy 7-tuple)."""
    base = (x + w / 2, y + h / 2, x, y, x + w, y + h, score)
    return base if layout is None else (*base, tuple((x + lx * w, y + ly * h) for lx, ly in layout))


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
    assert not _ok(((float("nan"), 0.38), *_FRONTAL[1:]))
    assert not _landmarks_plausible(box, [1.0, 2.0])
    # Flat 10-value landmarks are accepted too
    assert _landmarks_plausible(box, [v for lx, ly in _FRONTAL for v in (100.0 + lx * 100.0, 50.0 + ly * 130.0)])


def test_ocsort_spawns_at_070_and_byte_keeps_low_confidence_profiles() -> None:
    def _run(scores: list[float], layout=_FRONTAL) -> list[dict]:
        faces = [[_det(400 + 2 * f, 200, 120, 150, sc, layout)] for f, sc in enumerate(scores)]
        return _track_shot_ocsort(faces, 0, len(faces), 1280, 720)

    # Never reaching 0.70 spawns nothing (0.55 used to be enough), with or without landmarks
    assert _run([0.65] * 30) == []
    assert _run([0.65] * 30, layout=None) == []
    # Once spawned, a face dropping to 0.30 (side profile, motion blur) stays on one track throughout
    tracks = _run([0.95] * 5 + [0.30] * 20 + [0.95] * 5)
    assert len(tracks) == 1
    assert sorted(tracks[0]["obs"]) == list(range(30))


def test_ocsort_only_gates_track_spawning_on_landmarks() -> None:
    inverted = _flipped(_FRONTAL)
    never_a_face = [[_det(400, 200, 120, 150, 0.95, inverted)] for _ in range(30)]
    assert _track_shot_ocsort(never_a_face, 0, 30, 1280, 720) == []
    # Legacy 7-tuples carry no landmarks and still spawn
    legacy = [[_det(400, 200, 120, 150, 0.95, None)] for _ in range(30)]
    assert len(_track_shot_ocsort(legacy, 0, 30, 1280, 720)) == 1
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
    assert len(_shot(corner, range(32, 112), face=(602, 149, 110, 140))) == 2
    # Kept: a second speaker leaning in from the edge at a comparable size
    assert len(_shot((1100, 100, 178, 200), range(32, 112))) == 2
    # Without `full_h` the frame geometry is unknown, so nothing is dropped
    faces = [[_det(602, 149, 193, 256)] + ([_det(*corner)] if 32 <= f < 112 else []) for f in range(130)]
    assert len(_track_shot_ocsort(faces, 0, 130, 1280)) == 2


def test_ocsort_drops_tiny_flicker_but_keeps_mid_ground_speakers() -> None:
    # Charade S06 (127 frames): wide shot, mid-ground speakers, and passers-by of 14-21% coverage
    faces = []
    for f in range(127):
        fr = [_det(303, 86, 56, 90), _det(560, 300, 85, 124)]
        if f < 97:
            fr.append(_det(897, 311, 59, 74))  # small (4366 px) but present 76% of the shot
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
    for boxes in (s06, corners):
        labels = _layout_track_labels(boxes, [(24, 20)] * len(boxes), 640, 360)
        for i, (x1, y1, x2, y2) in enumerate(labels):
            assert 0 <= x1 and 0 <= y1 and x2 <= 640 and y2 <= 360
            for ox1, oy1, ox2, oy2 in labels[:i]:
                assert x2 <= ox1 or ox2 <= x1 or y2 <= oy1 or oy2 <= y1


def test_asd_crop_from_detector_size_gray_matches_full_res_coordinates() -> None:
    from scipy.ndimage import map_coordinates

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

    # Same gray values, sampled from the same scene rendered at both sizes
    def _scene(w: int, h: int) -> np.ndarray:
        x = (np.arange(w) + 0.5) / w
        y = (np.arange(h) + 0.5) / h
        return 128.0 + 60.0 * np.sin(14.0 * x)[None, :] + 50.0 * np.cos(11.0 * y)[:, None]

    def _crop(w: int, h: int) -> np.ndarray:
        m = _asd_warp_matrix(box, w / full_w, h / full_h)
        d = np.arange(112, dtype=np.float64)
        yy, xx = np.meshgrid(m[1, 1] * d + m[1, 2], m[0, 0] * d + m[0, 2], indexing="ij")
        return map_coordinates(_scene(w, h), [yy, xx], order=1)

    assert np.max(np.abs(_crop(full_w, full_h) - _crop(det_w, det_h))) < 0.5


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
        out = _extract_tracks_and_asd_gpu(str(video), _Faces(), asd, vocals, max_ram_gray_frames=max_ram)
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
        assert (shot["s0"], shot["s1"], shot["keyframe_idx"]) == (0, n, n // 2)
        assert shot["tracks"][0]["asd_scores"] == [1.0] * n
        img = image.open(io.BytesIO(shot["keyframe_jpg"]))
        assert img.size == (512, 288)
        assert abs(img.convert("L").getpixel((20, 270)) - levels[n // 2]) <= 2.0
