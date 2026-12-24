"""Stage 1 behavioral tests — vocal windows, calm baseline refs, OC-SORT, MFCC, and scene cuts."""

from __future__ import annotations

import numpy as np

from libredub.stage1_prepare.gpu_active_speaker import _compute_mfcc_13
from libredub.stage1_prepare.gpu_faces import _decode_retinaface_detections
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
