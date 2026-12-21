"""Stage 1 behavioral tests — SNR reference gate, vocal windows, OC-SORT, MFCC, and scene cuts."""

from __future__ import annotations

import numpy as np

from dubsync.stage1_prepare.gpu_active_speaker import _compute_mfcc_13
from dubsync.stage1_prepare.gpu_stems import _apply_vocal_snr_reference_gate
from dubsync.stage1_prepare.gpu_tracking import _merge_scene_cuts, _track_shot_ocsort
from dubsync.stage1_prepare.windows import (
    build_speaker_profiles,
    build_speaker_reference_windows,
    extract_vocal_windows_from_envelope,
)
from dubsync.types import SpeechSegment


def test_vocal_snr_reference_gate_strips_noise_bursts_and_keeps_speech() -> None:
    sr = 44100
    n = sr * 2  # 2 seconds stereo
    t = np.linspace(0.0, 2.0, n, endpoint=False, dtype=np.float32)

    # First 1.0s: strong foreground speech (+20 dB above BG); second 1.0s: loud shutter/BG bleed (SNR <= 0 dB)
    vox = np.zeros((n, 2), dtype=np.float32)
    bg = np.zeros((n, 2), dtype=np.float32)
    speech = 0.25 * np.sin(2.0 * np.pi * 220.0 * t[:sr])
    bleed = 0.08 * np.sin(2.0 * np.pi * 800.0 * t[sr:])
    vox[:sr, 0] = vox[:sr, 1] = speech
    vox[sr:, 0] = vox[sr:, 1] = bleed
    bg[:sr, 0] = bg[:sr, 1] = 0.02 * np.sin(2.0 * np.pi * 110.0 * t[:sr])
    bg[sr:, 0] = bg[sr:, 1] = 0.20 * np.sin(2.0 * np.pi * 800.0 * t[sr:])

    gated, stats = _apply_vocal_snr_reference_gate(vox, bg, sr, frame_ms=50.0, min_snr_db=6.0)
    assert stats["applied"] is True
    assert stats["gated_active_frames"] >= 15
    assert stats["kept_active_frames"] >= 15
    # Speech half preserved; low-SNR bleed half heavily attenuated
    speech_rms = float(np.sqrt(np.mean(gated[: int(0.85 * sr)] ** 2)))
    bleed_rms = float(np.sqrt(np.mean(gated[int(1.15 * sr) :] ** 2)))
    assert speech_rms > 0.12
    assert bleed_rms < 0.01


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
    profiles = build_speaker_profiles(segs, multi_speaker=True)
    assert profiles["SPEAKER_00"].speaker_slot == "left"
    assert profiles["SPEAKER_01"].speaker_slot == "right"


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
