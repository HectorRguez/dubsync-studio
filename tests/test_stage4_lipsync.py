"""Stage 4 behavioral tests — 17-NFE CFG schedule, 5-frame pre-roll, Active-RMS HuBERT & 1.26x bbox smoothing."""

from __future__ import annotations

import json
import subprocess

import numpy as np

from libredub.common.ffmpeg import normalize_video_to_25fps_bt709
from libredub.stage4_lipsync.gpu_composite import _crop_virtual_padded, _smooth_track_bboxes
from libredub.stage4_lipsync.gpu_fast_dit import build_tbdub_rope_tables
from libredub.stage4_lipsync.gpu_tbdub import (
    TBDUB_NUM_STEPS,
    TBDUB_SIGMA_SHIFT,
    _compute_span_preroll,
    _normalize_audio_active_rms,
    _scheduled_cfg_branch,
)


def test_tbdub_fast_17nfe_cfg_schedule() -> None:
    assert TBDUB_NUM_STEPS == 8
    assert TBDUB_SIGMA_SHIFT == 5.0
    branches = [_scheduled_cfg_branch(s) for s in range(TBDUB_NUM_STEPS)]
    assert branches == [3, 3, 3, 2, 2, 2, 1, 1]
    assert sum(branches) == 17


def test_compute_span_preroll_at_cut_vs_start() -> None:
    # At frame 0, no preceding audio exists -> preroll=0
    pre0, st0, dur0 = _compute_span_preroll(0, 50, max_preroll=5, fps=25.0)
    assert pre0 == 0 and st0 == 0.0 and dur0 == 2.0

    # At mid-video cut (f0=100 = 4.0s), grabs 5 preceding frames (200 ms) of real audio context
    pre1, st1, dur1 = _compute_span_preroll(100, 150, max_preroll=5, fps=25.0)
    assert pre1 == 5
    assert abs(st1 - 3.8) < 1e-6
    assert abs(dur1 - 2.2) < 1e-6


def test_normalize_audio_active_rms_ignores_long_trailing_silence() -> None:
    sr = 16000
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    speech = 0.25 * np.sin(2.0 * np.pi * 250.0 * t)
    short_pad = np.concatenate([speech, np.zeros(sr, dtype=np.float32)])
    long_pad = np.concatenate([speech, np.zeros(sr * 10, dtype=np.float32)])

    n_short = _normalize_audio_active_rms(speech, short_pad, sample_rate=sr)
    n_long = _normalize_audio_active_rms(speech, long_pad, sample_rate=sr)
    # Active speech amplitude must be identical regardless of how much trailing silence is appended
    rms_s = float(np.sqrt(np.mean(n_short[:sr] ** 2)))
    rms_l = float(np.sqrt(np.mean(n_long[:sr] ** 2)))
    assert abs(rms_s - rms_l) < 1e-3


def test_smooth_track_bboxes_and_virtual_crop() -> None:
    raw = np.array([[400 + (i % 3), 120, 600 + (i % 3), 340] for i in range(30)], dtype=np.float32)
    smooth = _smooth_track_bboxes(raw, slot_width=1280, height=720, x_offset=0)
    assert len(smooth) == 30
    # 1.26x mouth-centered square framing: every box must be square, even-sized, and enclose the raw face
    for sbox, rbox in zip(smooth, raw):
        w = sbox[2] - sbox[0]
        h = sbox[3] - sbox[1]
        assert w == h and w % 2 == 0 and w >= 250
        assert sbox[0] <= rbox[0] and sbox[2] >= rbox[2]
        assert sbox[1] <= rbox[1] and sbox[3] >= rbox[3]


def test_tbdub_rope_tables_align_ref_and_target_temporally() -> None:
    """Guard against the RoPE regression where ref & target got separate temporal indices [0..2f-1]."""
    f, h, w = 4, 3, 3
    c_t, c_h, c_w = 4, 6, 6
    f0 = np.exp(1j * np.outer(np.arange(2 * f, dtype=np.float32), np.linspace(0.1, 1.0, c_t)))
    f1 = np.exp(1j * np.outer(np.arange(2 * h, dtype=np.float32), np.linspace(0.1, 1.0, c_h)))
    f2 = np.exp(1j * np.outer(np.arange(2 * w, dtype=np.float32), np.linspace(0.1, 1.0, c_w)))

    cos, sin = build_tbdub_rope_tables(f0, f1, f2, f=f, h=h, w=w)
    assert cos.shape == (1, 2 * f * h * w, 1, c_t + c_h + c_w)
    assert sin.shape == cos.shape

    half = f * h * w
    # Temporal slice [0:c_t] must match 1:1 between ref tokens and target tokens for every frame
    assert np.allclose(cos[0, :half, 0, :c_t], cos[0, half:, 0, :c_t])
    assert np.allclose(sin[0, :half, 0, :c_t], sin[0, half:, 0, :c_t])
    # Spatial slices [c_t:] must be shifted ([h..2h-1, w..2w-1] vs [0..h-1, 0..w-1]) so ref != tgt spatially
    assert not np.allclose(cos[0, :half, 0, c_t:], cos[0, half:, 0, c_t:])


def test_streaming_encoder_and_ffmpeg_rgb_decoder_roundtrip(tmp_path) -> None:
    """Verify `_StreamingVideoEncoder` and `_decode_video_frames_rgb` (full + frame_range) roundtrip cleanly."""
    from libredub.stage4_lipsync.gpu_tbdub import _StreamingVideoEncoder, _decode_video_frames_rgb

    h, w, n_frames = 64, 96, 20
    frames = []
    for i in range(n_frames):
        fr = np.zeros((h, w, 3), dtype=np.uint8)
        fr[:, :, 0] = (i * 12) % 256
        fr[:, :, 1] = 80
        fr[:, :, 2] = 200 - (i * 8) % 200
        frames.append(fr)

    out_mp4 = tmp_path / "streamed.mp4"
    enc = _StreamingVideoEncoder(out_mp4, w, h, fps=25, crf=12)
    for fr in frames:
        enc.write(fr)
    enc_name, exposed_s = enc.finish()
    assert enc_name in ("h264_nvenc", "libx264")
    assert exposed_s >= 0.0
    assert out_mp4.exists() and out_mp4.stat().st_size > 1000

    # Every encoder must tag BT.709 in the file itself, whatever the FFmpeg version
    normalized = tmp_path / "normalized.mp4"
    normalize_video_to_25fps_bt709(out_mp4, normalized)
    for video in (out_mp4, normalized):
        probe = subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0", "-of", "json",
                "-show_entries", "stream=color_space,color_primaries,color_transfer,color_range", str(video),
            ]
        )
        assert json.loads(probe)["streams"][0] == {
            "color_range": "tv", "color_space": "bt709", "color_transfer": "bt709", "color_primaries": "bt709",
        }

    decoded_all = _decode_video_frames_rgb(out_mp4)
    assert len(decoded_all) == n_frames
    assert decoded_all[0].shape == (h, w, 3)
    # Check mean color accuracy across frames (H.264 BT.709 4:2:0 roundtrip stays well within a few counts)
    for i in (0, 10, 19):
        assert abs(float(decoded_all[i][:, :, 0].mean()) - float(frames[i][:, :, 0].mean())) < 8.0

    decoded_slice = _decode_video_frames_rgb(out_mp4, frame_range=(5, 13))
    assert len(decoded_slice) == 8
    assert np.array_equal(decoded_slice[0], decoded_all[5])
    assert np.array_equal(decoded_slice[-1], decoded_all[12])
