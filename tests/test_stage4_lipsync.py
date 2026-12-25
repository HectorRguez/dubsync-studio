"""Stage 4 behavioral tests — 17-NFE CFG schedule, 5-frame pre-roll, Active-RMS HuBERT & bbox smoothing."""

from __future__ import annotations

import json
import math
import subprocess
import threading
import time

import numpy as np
import pytest

from libredub.common.ffmpeg import normalize_video_to_25fps_bt709, run_ffmpeg
from libredub.stage4_lipsync.gpu_composite import (
    _build_lower_face_prior_np,
    _paste_virtual_padded,
    _smooth_track_bboxes,
)
from libredub.stage4_lipsync.gpu_fast_dit import build_tbdub_rope_tables
from libredub.stage4_lipsync.gpu_tbdub import (
    TBDUB_NUM_STEPS,
    _compute_span_preroll,
    _normalize_audio_active_rms,
    _scheduled_cfg_branch,
)


def test_tbdub_fast_17nfe_cfg_schedule() -> None:
    branches = [_scheduled_cfg_branch(s) for s in range(TBDUB_NUM_STEPS)]
    assert branches == [3, 3, 3, 2, 2, 2, 1, 1]


def test_compute_span_preroll_at_cut_vs_start() -> None:
    # At frame 0, no preceding audio exists -> preroll=0
    pre0, st0, dur0 = _compute_span_preroll(0, 50)
    assert pre0 == 0 and st0 == 0.0 and dur0 == 2.0

    # At mid-video cut (f0=100 = 4.0s), grabs 5 preceding frames (200 ms) of real audio context
    pre1, st1, dur1 = _compute_span_preroll(100, 150)
    assert pre1 == 5
    assert abs(st1 - 3.8) < 1e-6
    assert abs(dur1 - 2.2) < 1e-6


def test_normalize_audio_active_rms_ignores_long_trailing_silence() -> None:
    sr = 16000
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    speech = 0.25 * np.sin(2.0 * np.pi * 250.0 * t)
    short_pad = np.concatenate([speech, np.zeros(sr, dtype=np.float32)])
    long_pad = np.concatenate([speech, np.zeros(sr * 10, dtype=np.float32)])

    # Active speech must reach unit RMS regardless of how much trailing silence is appended
    for padded in (short_pad, long_pad):
        normalized = _normalize_audio_active_rms(padded, padded, sample_rate=sr)
        assert float(np.sqrt(np.mean(normalized[:sr] ** 2))) == pytest.approx(1.0, abs=0.01)


@pytest.mark.parametrize(("face_w", "side"), [(200, 308), (280, 354)])  # 1.40x height; 1.26x width for wide boxes
def test_smooth_track_bboxes_are_square_and_contain_the_face(face_w, side) -> None:
    raw = np.array([[400 + (i % 3), 120, 400 + face_w + (i % 3), 340] for i in range(30)], dtype=np.float32)
    smooth = _smooth_track_bboxes(raw)
    assert len(smooth) == 30
    # Mouth-centered square framing: every box must be square, even-sized, and enclose the raw face
    for sbox, rbox in zip(smooth, raw):
        w = sbox[2] - sbox[0]
        h = sbox[3] - sbox[1]
        assert w == h and w % 2 == 0 and w == side
        assert (sbox[1] + sbox[3]) / 2 == pytest.approx(230 + 0.06 * 220, abs=1)  # shifted down to the mouth
        assert sbox[0] <= rbox[0] and sbox[2] >= rbox[2]
        assert sbox[1] <= rbox[1] and sbox[3] >= rbox[3]
    assert len({sbox[0] for sbox in smooth[3:-3]}) == 1  # the 0-2 px jitter is smoothed away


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
    # Reference tokens sit at spatial [h..2h-1, w..2w-1], target tokens at [0..h-1, 0..w-1]: check the last of each
    last_ref = np.concatenate([f0[f - 1], f1[2 * h - 1], f2[2 * w - 1]])
    last_tgt = np.concatenate([f0[f - 1], f1[h - 1], f2[w - 1]])
    assert np.allclose(cos[0, half - 1, 0] + 1j * sin[0, half - 1, 0], last_ref)
    assert np.allclose(cos[0, -1, 0] + 1j * sin[0, -1, 0], last_tgt)


def test_streaming_encoder_and_ffmpeg_rgb_decoder_roundtrip(tmp_path) -> None:
    """Verify `_StreamingVideoEncoder` and `_decode_video_frames_rgb` roundtrip cleanly."""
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
    enc.finish()

    # Every encoder must tag BT.709 in the file itself, whatever the FFmpeg version
    normalized = tmp_path / "normalized.mp4"
    untagged = tmp_path / "untagged.mp4"
    run_ffmpeg(["-f", "lavfi", "-i", "testsrc=s=96x64:r=30:d=1", str(untagged)])
    normalize_video_to_25fps_bt709(untagged, normalized)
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


def test_sources_larger_than_nvenc_can_encode_render_on_the_cpu(monkeypatch, tmp_path) -> None:
    from libredub.stage4_lipsync.gpu_tbdub import _StreamingVideoEncoder

    w, h = 5120, 1440

    def _nvenc_up_to_4096px(cmd, **_kwargs):
        size = next(arg for arg in cmd if arg.startswith("color=")).split("s=")[1].split(":")[0]
        return subprocess.CompletedProcess(cmd, returncode=int(max(map(int, size.split("x"))) > 4096))

    with monkeypatch.context() as patched:
        patched.setattr(subprocess, "run", _nvenc_up_to_4096px)
        enc = _StreamingVideoEncoder(tmp_path / "wide.mp4", w, h)
    enc.write(np.zeros((h, w, 3), dtype=np.uint8))
    assert enc.finish()[0] == "libx264"
    level = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "stream=level", "-of", "csv=p=0", str(enc.out_path)]
    )
    assert int(level) == 51  # 4.1, which NVENC refuses above 1080p, would be 41


def _start_stub_encoder(monkeypatch, tmp_path, script: str):
    from libredub.stage4_lipsync import gpu_tbdub

    monkeypatch.setattr(gpu_tbdub, "_build_h264_encode_cmd", lambda *_a: ["sh", "-c", script])
    return gpu_tbdub._StreamingVideoEncoder(tmp_path / "out.mp4", 256, 256)


def _call_in_thread(fn) -> tuple[threading.Thread, list[BaseException]]:
    errors: list[BaseException] = []

    def _run() -> None:
        try:
            fn()
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    return thread, errors


@pytest.mark.parametrize("blocked_in", ["write", "finish"])
def test_streaming_encoder_never_blocks_on_full_queue_when_ffmpeg_dies(monkeypatch, tmp_path, blocked_in) -> None:
    ready = tmp_path / "ready"
    enc = _start_stub_encoder(
        monkeypatch, tmp_path, f"echo 'No space left on device' >&2; touch '{ready}'; exec sleep 60"
    )
    frame = np.zeros((256, 256, 3), dtype=np.uint8)  # Larger than the pipe: the first frame blocks the writer

    def _write_forever() -> None:
        while True:
            enc.write(frame)

    if blocked_in == "write":
        producer, errors = _call_in_thread(_write_forever)
    else:
        for _ in range(65):
            enc.write(frame)
        producer, errors = _call_in_thread(enc.finish)
    deadline = time.monotonic() + 10.0
    while not (ready.exists() and enc._q.full()) and time.monotonic() < deadline:
        time.sleep(0.01)
    enc._proc.kill()
    producer.join(timeout=10.0)
    assert not producer.is_alive()

    assert "No space left on device" in str(errors[0])
    if blocked_in == "write":
        # Later spans keep flushing after the first failure
        with pytest.raises(RuntimeError, match="No space left on device"):
            _write_forever()
        enc.abort()
    enc._thread.join(timeout=10.0)
    assert not enc._thread.is_alive()


def test_streaming_encoder_abort_stops_writer_on_full_queue(monkeypatch, tmp_path) -> None:
    enc = _start_stub_encoder(monkeypatch, tmp_path, "exec sleep 60")
    for _ in range(65):
        enc.write(np.zeros((256, 256, 3), dtype=np.uint8))
    enc.abort()
    enc._thread.join(timeout=10.0)
    assert not enc._thread.is_alive()


def test_streaming_encoder_survives_more_stderr_than_the_pipe_holds(monkeypatch, tmp_path) -> None:
    enc = _start_stub_encoder(
        monkeypatch, tmp_path, "echo 'bad frame' >&2; head -c 200000 /dev/zero >&2; cat >/dev/null; exit 1"
    )
    enc.write(np.zeros((256, 256, 3), dtype=np.uint8))
    producer, errors = _call_in_thread(enc.finish)
    producer.join(timeout=10.0)
    enc._proc.kill()
    assert not producer.is_alive()
    assert "rc=1" in str(errors[0]) and "bad frame" in str(errors[0])


def _frontal_crop_landmarks(bbox: list[int]) -> list[list[float]]:
    x1, y1, x2, _ = bbox
    side = float(x2 - x1)
    return [
        [x1 + 0.37 * side, y1 + 0.37 * side],  # left eye
        [x1 + 0.63 * side, y1 + 0.37 * side],  # right eye
        [x1 + 0.50 * side, y1 + 0.55 * side],  # nose tip
        [x1 + 0.39 * side, y1 + 0.69 * side],  # left mouth corner
        [x1 + 0.61 * side, y1 + 0.69 * side],  # right mouth corner
    ]


def test_lower_face_prior_pose_geometry_frontal_tilted_profile_and_fallback() -> None:
    s = 256
    bbox = [200, 100, 200 + s, 100 + s]

    # 1. Frontal pose: tight lower-face footprint, full mouth/nasolabial/chin/jaw-drop coverage, zero eyes/ears/neck
    lm_front = _frontal_crop_landmarks(bbox)
    p_front = _build_lower_face_prior_np([bbox], [lm_front], size=s)[0, 0]
    front_area = float((p_front > 0.02).mean())
    assert 0.12 <= front_area <= 0.25
    assert p_front[int(0.69 * s), int(0.50 * s)] >= 0.99  # mouth center
    assert p_front[int(0.69 * s), int(0.39 * s)] >= 0.99  # mouth corner
    assert p_front[int(0.63 * s), int(0.37 * s)] >= 0.95  # nasolabial fold
    assert p_front[int(0.85 * s), int(0.50 * s)] >= 0.99  # resting chin
    assert p_front[int(0.93 * s), int(0.50 * s)] >= 0.95  # wide jaw drop / beard
    assert p_front[int(0.37 * s), int(0.37 * s)] == 0.0   # left eye
    assert p_front[int(0.37 * s), int(0.63 * s)] == 0.0   # right eye
    assert p_front[int(0.42 * s), int(0.50 * s)] == 0.0   # bridge / glasses rim
    assert p_front[int(0.56 * s), int(0.14 * s)] == 0.0   # left ear / outer cheek
    assert p_front[int(0.56 * s), int(0.86 * s)] == 0.0   # right ear / outer cheek

    # 2. 30-degree clockwise head tilt: right eye drops below y=0.45 and MUST still stay protected
    ang = math.radians(30.0)
    cx, cy = 0.50, 0.55

    def _rot(px: float, py: float) -> list[float]:
        dx, dy = px - cx, py - cy
        return [
            200.0 + (cx + dx * math.cos(ang) - dy * math.sin(ang)) * s,
            100.0 + (cy + dx * math.sin(ang) + dy * math.cos(ang)) * s,
        ]

    lm_tilt = [_rot(0.37, 0.37), _rot(0.63, 0.37), _rot(0.50, 0.55), _rot(0.39, 0.69), _rot(0.61, 0.69)]
    p_tilt = _build_lower_face_prior_np([bbox], [lm_tilt], size=s)[0, 0]
    r_eye_x, r_eye_y = int(round(lm_tilt[1][0] - 200.0)), int(round(lm_tilt[1][1] - 100.0))
    assert p_tilt[r_eye_y, r_eye_x] == 0.0
    m_tilt = _rot(0.50, 0.69)
    chin_tilt = _rot(0.50, 0.87)
    jaw_tilt = _rot(0.50, 0.92)
    assert p_tilt[int(round(m_tilt[1] - 100.0)), int(round(m_tilt[0] - 200.0))] >= 0.99
    assert p_tilt[int(round(chin_tilt[1] - 100.0)), int(round(chin_tilt[0] - 200.0))] >= 0.99
    assert p_tilt[int(round(jaw_tilt[1] - 100.0)), int(round(jaw_tilt[0] - 200.0))] >= 0.95
    low_cheek = _rot(0.70, 0.60)  # inside the landmark-blind default prior, outside the tilted one
    assert p_tilt[int(round(low_cheek[1] - 100.0)), int(round(low_cheek[0] - 200.0))] == 0.0

    # 3. 90-degree right side profile: covers protruding lips + back jaw, excludes back ear & eyes
    lm_profile = [
        [200.0 + 0.54 * s, 100.0 + 0.37 * s],
        [200.0 + 0.58 * s, 100.0 + 0.37 * s],
        [200.0 + 0.72 * s, 100.0 + 0.55 * s],
        [200.0 + 0.54 * s, 100.0 + 0.69 * s],
        [200.0 + 0.60 * s, 100.0 + 0.69 * s],
    ]
    p_prof = _build_lower_face_prior_np([bbox], [lm_profile], size=s)[0, 0]
    assert p_prof[int(0.69 * s), int(0.68 * s)] >= 0.95  # protruding lips
    assert p_prof[int(0.72 * s), int(0.42 * s)] >= 0.95  # back cheek / jaw
    assert p_prof[int(0.86 * s), int(0.60 * s)] >= 0.95  # chin
    assert p_prof[int(0.72 * s), int(0.25 * s)] == 0.0   # behind the jaw, inside the landmark-blind default prior
    assert p_prof[int(0.37 * s), int(0.56 * s)] == 0.0   # eyes

    # 4. Backward-compatible fallback when landmarks are missing or corrupted/degenerate
    p_none = _build_lower_face_prior_np([bbox], None, size=s)[0, 0]
    collapsed = [[200.0 + 0.5 * s, 100.0 + 0.5 * s]] * 5
    p_bad = _build_lower_face_prior_np([bbox], [collapsed], size=s)[0, 0]
    assert np.allclose(p_none, p_bad, atol=1e-6)
    assert float((p_none > 0.02).mean()) <= 0.28
    assert p_none[int(0.69 * s), int(0.50 * s)] >= 0.99  # mouth
    assert p_none[int(0.86 * s), int(0.50 * s)] >= 0.99  # chin
    assert p_none[int(0.93 * s), int(0.50 * s)] >= 0.95  # jaw drop
    assert p_none[int(0.40 * s), int(0.50 * s)] == 0.0   # eyes protected
    assert p_none[int(0.56 * s), int(0.10 * s)] == 0.0   # ears excluded


def test_gpu_seamless_composite_tighter_footprint_and_occlusion_safety() -> None:
    torch = pytest.importorskip("torch")

    from libredub.stage4_lipsync.gpu_composite import (
        _build_edge_tapers_gpu,
        _build_lower_face_prior_gpu,
        _gpu_seamless_composite_batch,
    )

    s = 256
    bbox = [200, 100, 200 + s, 100 + s]
    lm_front = _frontal_crop_landmarks(bbox)

    # Verify NumPy and PyTorch prior evaluators match identically
    p_np = _build_lower_face_prior_np([bbox], [lm_front], size=s)
    p_gpu = _build_lower_face_prior_gpu([bbox], [lm_front], size=s, device="cpu")
    assert np.allclose(p_np, p_gpu.numpy(), atol=1e-5)

    # Synthetic speaking frame: warm skin + strong mouth/jaw change + subtle VAE drift on cheeks/ears/neck/eyes
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32) / float(s)
    ref = np.zeros((1, 3, s, s), dtype=np.float32)
    ref[:, 0], ref[:, 1], ref[:, 2] = 0.72, 0.54, 0.45
    gen = ref.copy()

    mouth_blob = np.exp(-(((xx - 0.50) / 0.11) ** 2 + ((yy - 0.70) / 0.075) ** 2))
    jaw_blob = np.exp(-(((xx - 0.50) / 0.12) ** 2 + ((yy - 0.86) / 0.05) ** 2))
    gen[:, 0] -= 0.35 * mouth_blob + 0.14 * jaw_blob
    gen[:, 1] -= 0.32 * mouth_blob + 0.12 * jaw_blob
    gen[:, 2] -= 0.28 * mouth_blob + 0.10 * jaw_blob

    # Subtle outer-face/ear/neck/eye VAE drift (~0.03 OKLab)
    cheek_l = np.exp(-(((xx - 0.18) / 0.08) ** 2 + ((yy - 0.58) / 0.12) ** 2))
    cheek_r = np.exp(-(((xx - 0.82) / 0.08) ** 2 + ((yy - 0.58) / 0.12) ** 2))
    neck = np.exp(-(((xx - 0.50) / 0.25) ** 2 + ((yy - 0.98) / 0.05) ** 2))
    eye = np.exp(-(((xx - 0.37) / 0.05) ** 2 + ((yy - 0.37) / 0.03) ** 2))
    gen[:, 0] += 0.08 * (cheek_l + cheek_r + neck + eye)
    gen[:, 2] -= 0.06 * (cheek_l + cheek_r + neck + eye)

    ref_t = torch.from_numpy(ref).clamp(0.0, 1.0)
    gen_t = torch.from_numpy(gen).clamp(0.0, 1.0)
    edge_t = _build_edge_tapers_gpu([bbox], 1280, 720, size=s, device="cpu")

    _, mask_new_t = _gpu_seamless_composite_batch(gen_t, ref_t, edge_t, lower_face_prior=p_gpu)
    mask_new = mask_new_t[0].numpy()

    # The mask can never leave the lower-face prior, which covers ~18.5% of the crop
    assert float((mask_new > 0).mean()) <= 0.20

    # Mouth & chin stay solidly active while eyes, ears, and lower neck remain 0
    assert int(mask_new[int(0.70 * s), int(0.50 * s)]) >= 240
    assert int(mask_new[int(0.86 * s), int(0.50 * s)]) >= 200
    assert int(mask_new[int(0.37 * s), int(0.37 * s)]) == 0
    assert int(mask_new[int(0.58 * s), int(0.16 * s)]) == 0
    assert int(mask_new[int(0.99 * s), int(0.50 * s)]) == 0

    # Unchanged frame produces zero mask and bit-exact original pixels
    blended_same, mask_same_t = _gpu_seamless_composite_batch(ref_t, ref_t, edge_t, lower_face_prior=p_gpu)
    assert int(mask_same_t.max().item()) == 0
    ref_u8 = (ref_t[0].permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    assert np.array_equal(blended_same[0].numpy(), ref_u8)


def test_paste_changes_only_masked_pixels_next_to_another_speaker() -> None:
    frame = np.full((512, 768, 3), 120, dtype=np.uint8)
    patch = np.full((256, 256, 3), 200, dtype=np.uint8)
    mask = np.zeros((256, 256), dtype=np.uint8)
    mask[150:230, 70:160] = 255
    expected = frame.copy()
    expected[250:330, 130:220] = 200  # the box also covers x = 220..316 of the right speaker's box: untouched
    _paste_virtual_padded(frame, patch, [60, 100, 316, 356], alpha=1.0, mask_u8=mask)
    assert np.array_equal(frame, expected)


def test_paste_rounds_semi_transparent_pixels_to_the_nearest_level() -> None:
    level, mask = np.mgrid[0:256, 0:256].astype(np.uint8)  # every pixel level under every mask value
    original = np.repeat(level[:, :, None], 3, axis=2)
    for patch in (original, 255 - original):
        frame = original.copy()
        _paste_virtual_padded(frame, patch, [0, 0, 256, 256], alpha=1.0, mask_u8=mask)
        weight = mask[:, :, None] / 255.0
        exact = original * (1.0 - weight) + patch * weight
        assert np.abs(frame - exact).max() < 0.501
