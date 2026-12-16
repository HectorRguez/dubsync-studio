"""Unit tests for DubSync v5 high-throughput optimizations:
- Silence-aligned parallel chunked Stage 2 director + locked Global Speaker Registry
- Pure-Python N-speaker SFace + spatial shot router (`route_nspeaker_from_raw_tracks`)
- Shot-aligned + mega-shot-balanced Stage 4 GPU chunk partitioner (`partition_render_jobs_into_chunks`)
- Fast C-speed PCM timeline mixing + EBU R128 normalization
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from app.config import Settings
from app.pipeline.audio_utils import (
    AlignedClip,
    assemble_timeline_and_mix,
    probe_media_duration,
    run_ffmpeg,
)
from app.pipeline.qwen4_director import assign_shots_with_qwen4, sanitize_vocal_tags, strip_vocal_tags
from app.pipeline.shot_router import (
    build_shot_routing_candidates,
    resolve_render_jobs_from_vision,
    select_anchor_shots,
)
from app.schemas import SpeechSegment


def test_direct_vision_router_handles_cutaways_3hosts_and_sface_1nn_propagation() -> None:
    """Verify Direct Vision Routing skips cutaways, maps 3 hosts, and propagates Vision-verified SFace 1-NN."""
    emb_a = [1.0] + [0.0] * 127
    emb_b = [0.0, 1.0] + [0.0] * 126
    emb_c = [0.0, 0.0, 1.0] + [0.0] * 125

    raw_tracks = {
        "total_frames": 500,
        "width": 1280,
        "height": 720,
        "fps": 25.0,
        "cut_indices": [0, 100, 200, 300, 400],
        "shots": [
            # Shot 0: SPEAKER_00 speaking on T0 (Vision anchor)
            {
                "shot_id": 0, "s0": 0, "s1": 100, "keyframe_idx": 50,
                "tracks": [{"track_id": 0, "cx_norm": 0.5, "area": 40000.0, "embedding": emb_a, "bboxes": [[10, 10, 110, 110]] * 100, "keyframe_box": [10, 10, 110, 110]}],
            },
            # Shot 1: SPEAKER_01 speaking on T0 (Vision anchor)
            {
                "shot_id": 1, "s0": 100, "s1": 200, "keyframe_idx": 150,
                "tracks": [{"track_id": 0, "cx_norm": 0.5, "area": 40000.0, "embedding": emb_b, "bboxes": [[20, 20, 120, 120]] * 100, "keyframe_box": [20, 20, 120, 120]}],
            },
            # Shot 2: Cutaway of SPEAKER_00 while SPEAKER_01 speaks -> Vision explicitly returns None (skip)
            {
                "shot_id": 2, "s0": 200, "s1": 300, "keyframe_idx": 250,
                "tracks": [{"track_id": 0, "cx_norm": 0.5, "area": 40000.0, "embedding": emb_a, "bboxes": [[30, 30, 130, 130]] * 100, "keyframe_box": [30, 30, 130, 130]}],
            },
            # Shot 3: 3-host wide shot with simultaneous banter (Vision anchor)
            {
                "shot_id": 3, "s0": 300, "s1": 400, "keyframe_idx": 350,
                "tracks": [
                    {"track_id": 0, "cx_norm": 0.16, "area": 20000.0, "embedding": emb_a, "bboxes": [[10, 10, 90, 90]] * 100, "keyframe_box": [10, 10, 90, 90]},
                    {"track_id": 1, "cx_norm": 0.50, "area": 20000.0, "embedding": emb_c, "bboxes": [[200, 10, 280, 90]] * 100, "keyframe_box": [200, 10, 280, 90]},
                    {"track_id": 2, "cx_norm": 0.85, "area": 20000.0, "embedding": emb_b, "bboxes": [[400, 10, 480, 90]] * 100, "keyframe_box": [400, 10, 480, 90]},
                ],
            },
            # Shot 4: Non-anchor shot (>24-shot overflow simulation) -> propagated via Vision-verified SFace 1-NN!
            {
                "shot_id": 4, "s0": 400, "s1": 500, "keyframe_idx": 450,
                "tracks": [
                    {"track_id": 0, "cx_norm": 0.80, "area": 25000.0, "embedding": emb_a, "bboxes": [[400, 10, 480, 90]] * 100, "keyframe_box": [400, 10, 480, 90]},
                    {"track_id": 1, "cx_norm": 0.20, "area": 25000.0, "embedding": emb_b, "bboxes": [[10, 10, 90, 90]] * 100, "keyframe_box": [10, 10, 90, 90]},
                ],
            },
        ],
        "stats": {"tracker": "test"},
    }
    speaker_turns = [
        {"speaker_id": "SPEAKER_00", "audio_key": "s0.wav", "turns": [[0, 95], [305, 360], [410, 480]]},
        {"speaker_id": "SPEAKER_01", "audio_key": "s1.wav", "turns": [[105, 195], [210, 290], [320, 390], [420, 490]]},
        {"speaker_id": "SPEAKER_02", "audio_key": "s2.wav", "turns": [[340, 395]]},
    ]

    cands, prep_stats = build_shot_routing_candidates(raw_tracks, speaker_turns, fps=25.0)
    assert len(cands) == 5
    assert prep_stats["active_shots"] == 5
    anchors = select_anchor_shots(cands, max_panels=4)
    assert len(anchors) == 4

    # Direct Vision covers shots 0..3; shot 4 omitted to exercise Vision-verified SFace 1-NN propagation!
    vision_assignments = {
        (0, "SPEAKER_00"): 0,
        (1, "SPEAKER_01"): 0,
        (2, "SPEAKER_01"): None,  # cutaway explicitly skipped!
        (3, "SPEAKER_00"): 0,
        (3, "SPEAKER_02"): 1,
        (3, "SPEAKER_01"): 2,
    }
    rjs, stats = resolve_render_jobs_from_vision(cands, vision_assignments, total_frames=500, cut_indices=raw_tracks["cut_indices"])
    assert stats["vision_skipped_shots"] == 1
    assert stats["vision_rendered_shots"] == 5
    assert stats["sface_propagated_shots"] == 2
    assert not any(j["shot_id"] == 2 for j in rjs)
    shot3 = {j["speaker_id"]: j["track_id"] for j in rjs if j["shot_id"] == 3}
    assert shot3 == {"SPEAKER_00": 0, "SPEAKER_02": 1, "SPEAKER_01": 2}
    # Shot 4 has flipped x positions (emb_a on right T0, emb_b on left T1) -> SFace 1-NN maps by identity, NOT seat_x!
    shot4 = {j["speaker_id"]: j["track_id"] for j in rjs if j["shot_id"] == 4}
    assert shot4 == {"SPEAKER_00": 0, "SPEAKER_01": 1}


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_fast_pcm_mix_and_dry_isolation_without_loudnorm(tmp_path: Path) -> None:
    c1 = tmp_path / "c1.wav"
    c2 = tmp_path / "c2.wav"
    bg = tmp_path / "bg.wav"
    for p, freq in ((c1, 440), (c2, 660)):
        run_ffmpeg([
            "-f", "lavfi", "-i", f"sine=frequency={freq}:duration=0.8:sample_rate=44100",
            "-ac", "2", "-c:a", "pcm_s16le", str(p),
        ])
    run_ffmpeg([
        "-f", "lavfi", "-i", "anoisesrc=d=3.0:c=pink:r=44100:a=0.01",
        "-ac", "2", "-c:a", "pcm_s16le", str(bg),
    ])
    clips = [
        AlignedClip(index=0, start_s=0.2, end_s=1.0, audio_path=c1),
        AlignedClip(index=1, start_s=1.5, end_s=2.3, audio_path=c2),
    ]
    mix_wav = tmp_path / "mix.wav"
    dry_wav = tmp_path / "dry.wav"
    assemble_timeline_and_mix(
        clips, total_duration_s=3.0, output_wav=mix_wav, dry_vocals_out=dry_wav,
        bg_stem_wav=bg, mix_room_tone=True, target_lufs=-16.0, normalize_loudness=True,
    )
    assert probe_media_duration(mix_wav) == pytest.approx(3.0, abs=0.1)
    assert probe_media_duration(dry_wav) == pytest.approx(3.0, abs=0.1)

    # Non-normalized fast dry track
    iso_wav = tmp_path / "iso.wav"
    assemble_timeline_and_mix(
        clips, total_duration_s=3.0, output_wav=iso_wav,
        mix_room_tone=False, normalize_loudness=False,
    )
    assert probe_media_duration(iso_wav) == pytest.approx(3.0, abs=0.1)


def test_modal_h100_client_render_retries_with_video_bytes_on_cold_restart() -> None:
    """If the H100 container scaled down between prepare() and render(), ModalH100Client resends video_bytes once."""
    from app.pipeline.gpu_client import ModalH100Client

    render_calls: list[dict] = []

    class FakeRemote:
        def remote(self, video_slice_bytes, render_jobs, audio_map, **kw):
            render_calls.append({"len_vid": len(video_slice_bytes), "already_25fps": kw.get("already_25fps")})
            if not video_slice_bytes:
                raise FileNotFoundError("Staged 25fps video missing for job 'j1'")
            return b"mp4-ok", {"spans_rendered": len(render_jobs), "wall_total_s": 1.5, "actual_run_usd": 0.002}

    class FakeWorker:
        run_lipsync_slice = FakeRemote()

    client = ModalH100Client(_worker=FakeWorker())
    mp4, stats = client.render([{"f0": 0, "f1": 10}], {"s0.wav": b"flac"}, stage_job_id="j1", video_bytes=b"src-mp4")
    assert mp4 == b"mp4-ok"
    assert stats["spans_rendered"] == 1
    assert render_calls == [
        {"len_vid": 0, "already_25fps": True},
        {"len_vid": 7, "already_25fps": False},
    ]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_colab_dev_worker_imports_without_modal_and_health_ok(tmp_path: Path) -> None:
    """Verify deploy/colab_dev_worker.py imports deploy/modal_worker.py cleanly with zero Modal SDK & serves /health."""
    import importlib.util
    from fastapi.testclient import TestClient

    colab_path = Path(__file__).resolve().parents[2] / "deploy" / "colab_dev_worker.py"
    spec = importlib.util.spec_from_file_location("colab_dev_worker_test", str(colab_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    app = mod.create_app(tmp_path / "models", tmp_path / "jobs", eager_load_mw=True)
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["recommended_mode"] in ("fast_fp8_sage_compile", "fast_bf16_compile")
    assert data["models_dir"] == str(tmp_path / "models")


def _load_modal_worker_for_test(tmp_path: Path):
    import importlib.util

    colab_path = Path(__file__).resolve().parents[2] / "deploy" / "colab_dev_worker.py"
    spec = importlib.util.spec_from_file_location("colab_loader_test", str(colab_path))
    assert spec is not None and spec.loader is not None
    cmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cmod)
    return cmod.load_modal_worker_module(tmp_path / "models", tmp_path / "jobs")


def test_merge_scene_cuts_catches_dark_studio_zooms_without_false_positives(tmp_path: Path) -> None:
    """Dark-studio zoom cuts (scale jump + moderate L1) are caught while hand waves are ignored."""
    mw = _load_modal_worker_for_test(tmp_path)

    n_frames = 120
    all_faces: list[list[tuple]] = [[] for _ in range(n_frames)]
    # Frames 0..29: tight zoom camera (face width = 220px), sampled every 3 frames
    for f in range(0, 30, 3):
        all_faces[f] = [(640.0, 220.0, 530.0, 100.0, 750.0, 340.0, 0.95, [0.0] * 15)]
    # Frames 30..119: medium camera (face width = 150px) — subtle zoom cut at f=30 (diff=9.8 < 14.0)
    # Plus a hand wave at f=75 (diff=11.4, face width unchanged = 150px -> must NOT trigger cut!)
    for f in range(30, n_frames, 3):
        all_faces[f] = [(640.0, 210.0, 565.0, 110.0, 715.0, 310.0, 0.95, [0.0] * 15)]

    raw_cuts = [90]  # Hard pixel cut (> 14.0)
    cand_diffs = [(30, 9.8), (75, 11.4), (90, 17.9)]
    cuts = mw._merge_scene_cuts(raw_cuts, cand_diffs, all_faces, n_frames, 1280, frame_stride=3)
    assert cuts == [0, 30, 90]


def test_compute_span_preroll_camera_cut_alignment(tmp_path: Path) -> None:
    """Mid-speech camera cuts receive 5 frames (200ms) real pre-roll audio; video start receives 0."""
    mw = _load_modal_worker_for_test(tmp_path)

    pr0, s0, d0 = mw._compute_span_preroll(0, 63, max_preroll=5, audio_offset_frames=0, fps=25.0)
    assert pr0 == 0 and s0 == 0.0 and abs(d0 - 2.52) < 1e-6

    pr1, s1, d1 = mw._compute_span_preroll(880, 953, max_preroll=5, audio_offset_frames=0, fps=25.0)
    assert pr1 == 5 and abs(s1 - 35.0) < 1e-6 and abs(d1 - 3.12) < 1e-6

    # Sliced chunk starting at chunk boundary f0=0 with 5 frames of leading chunk audio offset
    pr2, s2, d2 = mw._compute_span_preroll(0, 70, max_preroll=5, audio_offset_frames=5, fps=25.0)
    assert pr2 == 5 and abs(s2 - 0.0) < 1e-6 and abs(d2 - 3.0) < 1e-6


def test_audio_mix_balances_speakers_and_prevents_bg_dimming(tmp_path: Path) -> None:
    """Multi-speaker mix balances natively quieter voices and prevents loud BG peaks from dimming speech."""
    import array
    import math
    import wave

    from app.pipeline.audio_utils import AlignedClip, assemble_timeline_and_mix

    sr = 44100

    def _write_tone(path: Path, amp: int, dur_s: float, freq: float = 440.0) -> None:
        n = int(sr * dur_s)
        arr = array.array("h", [int(amp * math.sin(2.0 * math.pi * freq * i / sr)) for i in range(n)])
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(arr.tobytes())

    spk_a = tmp_path / "spk_a.wav"
    spk_b = tmp_path / "spk_b.wav"
    bg_wav = tmp_path / "bg.wav"
    _write_tone(spk_a, 14000, 1.0, freq=300.0)
    _write_tone(spk_b, 7000, 1.0, freq=500.0)  # 6 dB quieter native TTS voice!
    _write_tone(bg_wav, 28000, 3.0, freq=120.0)  # Loud BG burst that used to slam master alimiter!

    out_wav = tmp_path / "mix.wav"
    dry_wav = tmp_path / "dry.wav"
    assemble_timeline_and_mix(
        [
            AlignedClip(index=0, start_s=0.2, end_s=1.2, audio_path=spk_a, speaker_id="SPEAKER_00"),
            AlignedClip(index=1, start_s=1.5, end_s=2.5, audio_path=spk_b, speaker_id="SPEAKER_01"),
        ],
        total_duration_s=3.0,
        output_wav=out_wav,
        dry_vocals_out=dry_wav,
        bg_stem_wav=bg_wav,
        mix_room_tone=True,
        target_lufs=-16.0,
        bg_gain_db=-2.0,
    )
    assert out_wav.exists() and dry_wav.exists()

    with wave.open(str(dry_wav), "rb") as wf:
        raw = array.array("h")
        raw.frombytes(wf.readframes(wf.getnframes()))
    # Stereo samples: measure RMS of SPEAKER_00 window [0.4..1.0s] vs SPEAKER_01 window [1.7..2.3s]
    seg_a = raw[int(0.4 * sr) * 2 : int(1.0 * sr) * 2]
    seg_b = raw[int(1.7 * sr) * 2 : int(2.3 * sr) * 2]
    rms_a = math.sqrt(sum(x * x for x in seg_a) / len(seg_a))
    rms_b = math.sqrt(sum(x * x for x in seg_b) / len(seg_b))
    diff_db = abs(20.0 * math.log10(max(rms_a, 1.0) / max(rms_b, 1.0)))
    # Before fix: 6.0 dB gap. After clamped per-speaker balancing (+/-3.5 dB): gap shrinks cleanly <= 3.0 dB!
    assert diff_db <= 3.0, f"Expected balanced speakers, got {diff_db:.2f} dB gap"


def test_unified_single_h100_dubsync_worker_architecture(tmp_path: Path) -> None:
    """Verify deploy/modal_worker.py exposes one unified H100 DubSyncWorker with zero legacy fallbacks."""
    mw = _load_modal_worker_for_test(tmp_path)
    assert hasattr(mw, "DubSyncWorker")
    assert hasattr(mw.DubSyncWorker, "prepare_media_and_stems")
    assert hasattr(mw.DubSyncWorker, "run_lipsync_slice")
    assert hasattr(mw, "ensure_weights")
    for removed in ("WarmStemsH100", "WarmStemsL40S", "WarmTBDubB200", "WarmTBDubRTXPro6000", "WarmTBDubH100"):
        assert not hasattr(mw, removed), f"Legacy class {removed} should be removed"
    src_text = (Path(__file__).resolve().parents[2] / "deploy" / "modal_worker.py").read_text(encoding="utf-8")
    for dead_token in ("_level_live_ambience", "bf16_eager", "h264_nvenc", "GPU_RATE_PER_S"):
        assert dead_token not in src_text, f"Legacy fallback token {dead_token} should be removed"


def test_speaker_visuals_injection_into_qwen4_vision_tiebreak() -> None:
    """Stage 2 speaker_visuals must inject as GROUND TRUTH into Qwen4 Direct Vision Routing."""
    captured_messages: list[list[dict]] = []

    def _fake_chat(messages, **_kw):
        captured_messages.append(messages)
        return {
            "content": json.dumps(
                {
                    "assignments": [
                        {
                            "shot_id": 3,
                            "speaker_id": "SPEAKER_00",
                            "track_id": 1,
                            "reason": "T1 is the red-jacket man with red eye implant",
                        }
                    ]
                }
            ),
            "prompt_tokens": 500,
            "completion_tokens": 40,
            "usd": 0.0015,
        }

    visuals = {
        "SPEAKER_00": "Stocky man in red jacket with mechanical red eye implant",
        "SPEAKER_01": "Young Black man behind stone columns aiming a rifle",
    }
    candidates = [
        {
            "shot_id": 3,
            "time_range": "9.2s-14.7s",
            "num_faces": 3,
            "tracks": [{"track_id": 0}, {"track_id": 1}, {"track_id": 2}],
            "active_speakers": [{"speaker_id": "SPEAKER_00"}],
        }
    ]
    assignments, usd, _ = assign_shots_with_qwen4(
        b"\xff\xd8\xff\xd9",
        candidates,
        chat_fn=_fake_chat,
        speaker_visuals=visuals,
        speaker_casting={"SPEAKER_00": "Gruff middle-aged male"},
    )
    assert assignments == {(3, "SPEAKER_00"): 1}
    assert usd == pytest.approx(0.0015)
    prompt_text = str(captured_messages[0])
    assert "mechanical red eye implant" in prompt_text


def test_ocsort_tracker_crossing_actor_and_pan_profile_no_hijack(tmp_path: Path) -> None:
    """25 fps OC-SORT tracker must preserve identity across actor crossings AND smooth camera pan/profile turns."""
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    mw = _load_modal_worker_for_test(tmp_path)
    full_w = 1280
    n_frames = 140
    all_faces: list[list[tuple]] = [[] for _ in range(n_frames)]

    def _mk_face(cx: float, cy: float, w: float, h: float, sc: float = 0.92) -> tuple:
        return (cx, cy, cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0, sc)

    # Reproduces Tears of Steel S3 (25 fps):
    # - Foreground speaker starts at x=310 (left) for 45 frames, turns briefly profile (low confidence 0.35),
    #   then walks right across stationary bystander at x=590 (occluding bystander during f=66..78) to x=800.
    # - Woman stands stationary on right at x=940.
    for f in range(n_frames):
        faces_f: list[tuple] = []
        if f < 45:
            wx, ww, sc = 310.0, 112.0, 0.92
        elif f < 57:
            frac = (f - 45) / 12.0
            wx, ww, sc = 310.0 + frac * 160.0, 115.0, 0.36  # Low-conf profile detection recovered by BYTE stage 2!
        else:
            frac = min(1.0, (f - 57) / 70.0)
            wx, ww, sc = 470.0 + frac * 340.0, 122.0 + frac * 14.0, 0.92
        faces_f.append(_mk_face(wx, 180.0, ww, ww * 1.25, sc=sc))

        if not (63 <= f <= 78):
            faces_f.append(_mk_face(590.0, 178.0, 88.0, 112.0, sc=0.90))
        faces_f.append(_mk_face(940.0, 210.0, 76.0, 96.0, sc=0.91))
        all_faces[f] = faces_f

    tracks = mw._track_shot_ocsort(all_faces, 0, n_frames, full_w)
    assert len(tracks) == 3, f"Expected 3 clean OC-SORT tracks, got {len(tracks)}"

    walker = min(tracks, key=lambda tr: abs(tr["obs"][0][0] - 310.0) if 0 in tr["obs"] else 9999.0)
    bystander = min(tracks, key=lambda tr: abs(tr["obs"][0][0] - 590.0) if 0 in tr["obs"] else 9999.0)
    assert walker is not bystander

    # Walker stays locked from f=0 (x=310) through f>=120 (x>750) across profile turn + crossing!
    assert 0 in walker["obs"] and abs(walker["obs"][0][0] - 310.0) < 5.0
    late_xs = [walker["obs"][k][0] for k in walker["obs"] if k >= 120]
    assert late_xs and min(late_xs) > 750.0, f"Walker lost track! late xs={late_xs}"

    # Bystander stays strictly anchored at x=590 across the occlusion — NEVER hijacks the walker!
    bystander_xs = [fc[0] for fc in bystander["obs"].values()]
    assert max(abs(x - 590.0) for x in bystander_xs) < 10.0, f"Bystander drifted/hijacked! xs={bystander_xs}"


def test_compute_mfcc_13_matches_light_asd_rate_and_finite(tmp_path: Path) -> None:
    """Pure NumPy/SciPy 13-dim MFCC extractor must produce 100 Hz finite features matching Light-ASD."""
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    mw = _load_modal_worker_for_test(tmp_path)
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / float(sr)  # 1.0s audio -> ~100 frames (4x video 25 fps)
    pcm_i16 = (8000.0 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.int16)
    mfcc = mw._compute_mfcc_13(pcm_i16, sample_rate=sr)
    assert mfcc.ndim == 2 and mfcc.shape[1] == 13
    assert 98 <= mfcc.shape[0] <= 102
    assert np.all(np.isfinite(mfcc))
    # Energy cepstral bin c0 must reflect non-zero int16 signal power (positive log-energy)
    assert float(np.mean(mfcc[:, 0])) > 5.0


def test_classify_shots_by_asd_routes_cutaways_handoffs_and_crosstalk() -> None:
    """ASD-first router must skip cutaways, solve sequential handoffs with 0 LLM calls, and escalate crosstalk."""
    from app.pipeline.shot_router import classify_shots_by_asd

    # Shot 0: Silent cutaway (smiling listener, ASD = -1.8) -> skipped directly!
    s0 = {
        "shot_id": 0,
        "s0": 0,
        "s1": 50,
        "num_faces": 1,
        "tracks": [{"track_id": 0, "obs_range": [0, 49], "asd_scores": [-1.8] * 50}],
        "active_speakers": [{"speaker_id": "SPEAKER_00", "spans": [(0, 50)], "src_spans": [(5, 45)], "total_f": 50}],
    }
    # Shot 1: NASA Mars Report pattern — SPEAKER_00 speaks 50..150 (T0 active), SPEAKER_01 speaks 160..250 (T1 active)
    t0_asd = [2.4] * 105 + [-1.6] * 95
    t1_asd = [-2.0] * 105 + [2.2] * 95
    s1 = {
        "shot_id": 1,
        "s0": 50,
        "s1": 250,
        "num_faces": 2,
        "tracks": [
            {"track_id": 0, "obs_range": [0, 199], "asd_scores": t0_asd},
            {"track_id": 1, "obs_range": [90, 199], "asd_scores": t1_asd},
        ],
        "active_speakers": [
            {"speaker_id": "SPEAKER_00", "spans": [(50, 155)], "src_spans": [(55, 145)], "total_f": 105},
            {"speaker_id": "SPEAKER_01", "spans": [(155, 250)], "src_spans": [(165, 245)], "total_f": 95},
        ],
    }
    # Shot 2: Simultaneous crosstalk (both SPEAKER_00 and SPEAKER_01 talk at 260..320 with both mouths moving) -> Vision!
    s2 = {
        "shot_id": 2,
        "s0": 250,
        "s1": 350,
        "num_faces": 2,
        "tracks": [
            {"track_id": 0, "obs_range": [0, 99], "asd_scores": [1.8] * 100},
            {"track_id": 1, "obs_range": [0, 99], "asd_scores": [1.5] * 100},
        ],
        "active_speakers": [
            {"speaker_id": "SPEAKER_00", "spans": [(250, 350)], "src_spans": [(260, 320)], "total_f": 100},
            {"speaker_id": "SPEAKER_01", "spans": [(250, 350)], "src_spans": [(265, 325)], "total_f": 100},
        ],
    }

    asd_assign, ambig, st = classify_shots_by_asd([s0, s1, s2])
    assert asd_assign[(0, "SPEAKER_00")] is None  # Cutaway skipped with 0 Vision calls!
    assert asd_assign[(1, "SPEAKER_00")] == 0     # Marina routed to T0 with 0 Vision calls!
    assert asd_assign[(1, "SPEAKER_01")] == 1     # Tina routed to T1 with 0 Vision calls!
    assert [c["shot_id"] for c in ambig] == [2]   # ONLY simultaneous crosstalk escalated to Vision!
    assert st["asd_resolved_shots"] == 2
    assert st["vision_tiebreak_shots"] == 1


def test_classify_shots_by_asd_escalates_gray_zone_and_missing_scores() -> None:
    """Borderline gray-zone ASD scores or legacy tracks without `asd_scores` must safely escalate to Vision."""
    from app.pipeline.shot_router import classify_shots_by_asd

    s_gray = {
        "shot_id": 10,
        "s0": 0,
        "s1": 50,
        "num_faces": 1,
        "tracks": [{"track_id": 0, "obs_range": [0, 49], "asd_scores": [-0.08] * 50}],
        "active_speakers": [{"speaker_id": "SPEAKER_00", "spans": [(0, 50)], "src_spans": [(5, 45)], "total_f": 50}],
    }
    s_legacy = {
        "shot_id": 11,
        "s0": 50,
        "s1": 100,
        "num_faces": 1,
        "tracks": [{"track_id": 0, "obs_range": [0, 49]}],  # No asd_scores key
        "active_speakers": [{"speaker_id": "SPEAKER_00", "spans": [(50, 100)], "src_spans": [(55, 95)], "total_f": 50}],
    }
    asd_assign, ambig, st = classify_shots_by_asd([s_gray, s_legacy])
    assert asd_assign == {}
    assert [c["shot_id"] for c in ambig] == [10, 11]
    assert st["vision_tiebreak_shots"] == 2


def test_build_speaker_render_turns_emits_unpadded_src_turns() -> None:
    """`build_speaker_render_turns` must keep `turns` padded (visual safety net) and `src_turns` unpadded for ASD."""
    from app.pipeline.multispeaker import build_speaker_render_turns

    segs = [
        SpeechSegment(
            index=0,
            start=2.0,
            end=4.0,
            placed_start=2.0,
            placed_end=4.5,
            text="Hello world",
            translated_text="Hola mundo",
            speaker_id="SPEAKER_00",
        )
    ]
    turns = build_speaker_render_turns(segs, total_frames=200, fps=25.0, pad_s=0.28)
    assert len(turns) == 1
    assert turns[0]["turns"] == [[43, 120]]      # padded union(raw 2..4, placed 2..4.5) +- 0.28s
    assert turns[0]["src_turns"] == [[50, 100]]  # exact unpadded original speech 2.0..4.0s


def test_resolve_render_jobs_clips_to_track_obs_range() -> None:
    """Mid-shot walk-in track must clip render spans to observed presence window (never render empty wall!)."""
    candidates = [
        {
            "shot_id": 0,
            "s0": 0,
            "s1": 200,
            "num_faces": 1,
            "tracks": [
                {
                    "track_id": 0,
                    "bboxes": [[100, 100, 200, 200]] * 200,
                    "obs_range": [100, 195],  # Person only entered frame at f=100!
                }
            ],
            "active_speakers": [
                {"speaker_id": "SPEAKER_00", "audio_key": "s0.wav", "spans": [(10, 180)], "total_f": 170}
            ],
        }
    ]
    rjs, _ = resolve_render_jobs_from_vision(candidates, {(0, "SPEAKER_00"): 0}, total_frames=200, cut_indices=[0])
    assert len(rjs) == 1
    assert rjs[0]["f0"] == 94  # obs_range[0]=100 minus 6-frame edge buffer
    assert rjs[0]["f1"] == 180
    assert len(rjs[0]["bboxes"]) == 86


def test_build_speaker_reference_windows_excludes_crosstalk_and_caps_duration() -> None:
    """Voice-cloning reference extractor must exclude multi-speaker overlaps and select up to `max_total_s`."""
    from app.pipeline.multispeaker import build_speaker_reference_windows

    segs = [
        # SPEAKER_00 speaks 0.0-10.0s, overlapped by SPEAKER_01 at 8.0-10.0s -> clean 0.05-7.95s (7.9s)
        SpeechSegment(index=0, start=0.0, end=10.0, text="Intro", speaker_id="SPEAKER_00"),
        # SPEAKER_01 speaks 8.0-15.0s -> clean 10.05-14.95s (4.9s)
        SpeechSegment(index=1, start=8.0, end=15.0, text="Reply", speaker_id="SPEAKER_01"),
        # SPEAKER_00 speaks 16.0-32.0s (15.9s clean) -> capped so SPEAKER_00 total <= 20.0s
        SpeechSegment(index=2, start=16.0, end=32.0, text="Long follow-up", speaker_id="SPEAKER_00"),
        # SPEAKER_02 only has 0.2s blurb -> skipped (< min_seg_s)
        SpeechSegment(index=3, start=33.0, end=33.2, text="Uh", speaker_id="SPEAKER_02"),
    ]
    refs = build_speaker_reference_windows(segs, max_total_s=20.0, min_seg_s=0.35, edge_trim_s=0.05)

    assert "SPEAKER_00" in refs
    assert "SPEAKER_01" in refs
    assert "SPEAKER_02" not in refs

    # Verify zero overlap with crosstalk [8.0, 10.0]
    for a, b in refs["SPEAKER_00"]:
        assert b <= 8.01 or a >= 9.99, f"SPEAKER_00 ref leaked into crosstalk: {[a, b]}"
    for a, b in refs["SPEAKER_01"]:
        assert b <= 8.01 or a >= 9.99, f"SPEAKER_01 ref leaked into crosstalk: {[a, b]}"

    # Total reference duration per speaker is strictly capped at max_total_s
    tot_0 = sum(b - a for a, b in refs["SPEAKER_00"])
    assert 19.5 <= tot_0 <= 20.05, f"Expected ~20s capped ref for SPEAKER_00, got {tot_0:.2f}s"
    # Chronological order preserved
    assert refs["SPEAKER_00"] == sorted(refs["SPEAKER_00"], key=lambda iv: iv[0])


def test_pipeline_options_voice_cloning_defaults() -> None:
    """Setup B (OpenVoice v2 anchor -> Fish Audio Drama 3) must be enabled by default."""
    from app.schemas import PipelineOptions

    opts = PipelineOptions()
    assert opts.enable_voice_cloning is True
    assert opts.voice_cloning_engine == "fish_drama3_hybrid"
    assert abs(opts.voice_cloning_tau - 0.3) < 1e-6


def test_extract_vocal_windows_from_clean_envelope() -> None:
    """Clean-vocal envelope yields exact speech windows for timing & reference analysis."""
    from app.pipeline.multispeaker import extract_vocal_windows_from_envelope

    fps = 25.0
    rms_db = [-75.0] * 250
    for f in range(int(0.72 * fps), int(2.60 * fps)):
        rms_db[f] = -18.0
    for f in range(int(3.16 * fps), int(3.36 * fps)):
        rms_db[f] = -25.0
    for f in range(int(5.20 * fps), int(6.20 * fps)):
        rms_db[f] = -16.0
    for f in range(int(6.84 * fps), int(8.48 * fps)):
        rms_db[f] = -20.0

    wins = extract_vocal_windows_from_envelope(rms_db, fps=fps, min_window_s=0.30, merge_gap_s=0.28)
    assert wins == [(0.72, 2.6), (5.2, 6.2), (6.84, 8.48)]


def test_tbdub_teacher_12step_config_and_wiring(tmp_path: Path) -> None:
    """Verify Stage 4 defaults to TBDub V1.1 Teacher 12-step (audio_cfg=5.0, ref_cfg=2.5) + Active-RMS HuBERT."""
    mw = _load_modal_worker_for_test(tmp_path)
    assert mw.TBDUB_TEACHER_CKPT == "tbdub_teacher.safetensors"
    assert mw.TBDUB_TEACHER_NUM_STEPS == 12
    assert abs(mw.TBDUB_TEACHER_REF_CFG_SCALE - 2.5) < 1e-6
    assert abs(mw.TBDUB_TEACHER_AUDIO_CFG_SCALE - 5.0) < 1e-6
    assert abs(mw.TBDUB_TEACHER_SIGMA_SHIFT - 5.0) < 1e-6
    assert hasattr(mw, "_normalize_audio_active_rms")
    assert hasattr(mw, "_extract_hubert_active_rms")

    src = (Path(__file__).resolve().parents[2] / "deploy" / "modal_worker.py").read_text(encoding="utf-8")
    assert "TBDUB_TEACHER_CKPT" in src
    assert "_extract_hubert_active_rms(pipeline, span_wav)" in src
    assert "get_ref_guidance_scale_schedule" in src
    assert "preroll_rgb=pre_rgb" in src


def test_active_rms_hubert_normalization_and_tight_crop(tmp_path: Path) -> None:
    """Active-RMS normalization must stay invariant to trailing silence padding, and 1.26x crop must contain face."""
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    mw = _load_modal_worker_for_test(tmp_path)

    sr = 16000
    t = np.arange(sr, dtype=np.float32) / float(sr)
    speech = 0.25 * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)
    # Compare continuous 1s speech vs 1s speech surrounded by 2s silence + 3.08s trailing zero pad
    sil_padded = np.concatenate([np.zeros(sr, dtype=np.float32), speech, np.zeros(sr, dtype=np.float32)])
    trail_pad = np.concatenate([sil_padded, np.zeros(int(3.08 * sr), dtype=np.float32)])

    n_cont = mw._normalize_audio_active_rms(speech, speech, sample_rate=sr)
    n_sil = mw._normalize_audio_active_rms(sil_padded, trail_pad, sample_rate=sr)
    rms_cont = float(np.sqrt(np.mean(n_cont ** 2)))
    rms_sil_speech = float(np.sqrt(np.mean(n_sil[sr : 2 * sr] ** 2)))
    assert abs(rms_cont - rms_sil_speech) < 0.08

    # Tighter 1.26x mouth-centered framing: box must contain raw face + chin margin and stay tighter than 1.45x
    raw_xyxy = np.tile(np.array([[400.0, 200.0, 560.0, 400.0]], dtype=np.float32), (25, 1))
    boxes = mw._smooth_track_bboxes(raw_xyxy, 1280, 720, 0)
    x1, y1, x2, y2 = boxes[12]
    side = x2 - x1
    assert 240 <= side <= 280  # ~1.26 * 200 = 252px (tighter than prior ~300px 1.50x)
    assert x1 < 400 and x2 > 560 and y1 < 200 and y2 > 400


def test_setup_b_anchor_selector_and_fish_drama3_wiring(tmp_path: Path) -> None:
    """Verify Setup B anchor text selection and FishDrama3Worker + Qwen4DirectorWorker wiring."""
    from app.pipeline.voice import TTSBatch, select_speaker_anchor_text

    b_sweet = TTSBatch(
        index=0,
        speaker_id="SPEAKER_00",
        speaker_slot="auto",
        start=0.0,
        end=6.0,
        text="Aquí en la zona de operaciones del róver <short pause> el equipo avanza cada día por terreno marciano.",
        delivery_style="warm",
        energy_offset_db=0.0,
        segments=(),
    )
    anc0 = select_speaker_anchor_text([b_sweet], "es")
    assert "<short pause>" not in anc0
    assert "terreno marciano." in anc0

    b_tiny = TTSBatch(
        index=1,
        speaker_id="SPEAKER_01",
        speaker_slot="auto",
        start=6.5,
        end=8.0,
        text="Pues eso es perfecto.",
        delivery_style="excited",
        energy_offset_db=0.0,
        segments=(),
    )
    anc1 = select_speaker_anchor_text([b_tiny], "es")
    assert anc1.startswith("Pues eso es perfecto.")
    assert len(anc1) >= 60

    mw = _load_modal_worker_for_test(tmp_path)
    assert hasattr(mw, "_OpenVoiceV2Converter")
    assert hasattr(mw, "FishDrama3Worker")
    assert hasattr(mw.FishDrama3Worker, "synthesize_stock_anchors")
    assert hasattr(mw.FishDrama3Worker, "synthesize_batch")
    assert hasattr(mw, "Qwen4DirectorWorker")
    assert hasattr(mw.Qwen4DirectorWorker, "chat_completion")
    patched = mw._patch_fish_omni_fastboot_yaml(
        "fish_speech_dac_cuda_graphs: true\nmax_num_seqs: 128\ncudagraph_capture_sizes: [1, 2, 4096]\n"
    )
    assert "fish_speech_dac_cuda_graphs: false" in patched
    assert "max_num_seqs: 32" in patched
    assert "cudagraph_capture_sizes: [1, 2, 4, 8, 16, 24, 32]" in patched


def test_setup_b_open_weight_stock_anchor_voice_synthesis_flow(tmp_path: Path) -> None:
    """Open-weight Setup B synthesizes stock Drama 3 anchors, adapts via OpenVoice v2, and clones all batches via Drama 3 with zero GCP."""
    import io
    import math
    import wave
    from app.pipeline import voice as vmod

    def _make_wav_bytes(dur_s: float = 1.5, sr: int = 24000) -> bytes:
        n = int(dur_s * sr)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            pcm = bytearray(n * 2)
            for i in range(n):
                v = int(8000 * math.sin(2.0 * math.pi * 220.0 * i / sr))
                pcm[2 * i : 2 * i + 2] = v.to_bytes(2, "little", signed=True)
            wf.writeframes(bytes(pcm))
        return buf.getvalue()

    stock_calls: list[str] = []
    anchor_built_for: list[str] = []
    drama3_calls: list[tuple[list[int], str]] = []

    def _fake_stock_anchors(specs):
        out = {}
        for s in specs:
            spk = str(s["speaker_id"])
            stock_calls.append(spk)
            p = tmp_path / f"stock_{spk}.wav"
            p.write_bytes(_make_wav_bytes(3.0))
            out[spk] = p
        return out, {"wall_s": 1.2, "usd": 0.002}

    def _fake_anchor_builder(native_anchors, ordered_segs):
        anchor_built_for.extend(sorted(native_anchors.keys()))
        # SPEAKER_01 skipped by OpenVoice v2 -> must fall back cleanly to its unadapted stock Drama 3 anchor!
        out = {}
        if "SPEAKER_00" in native_anchors:
            p, txt = native_anchors["SPEAKER_00"]
            out["SPEAKER_00"] = (p.read_bytes(), txt)
        return out, {"convert_s": 0.4, "usd": 0.0005, "speakers_cloned": ["SPEAKER_00"], "speakers_skipped": {"SPEAKER_01": "ref_too_short"}}

    def _fake_drama3_synth(anchors, batches, suffix):
        drama3_calls.append(([b.index for b in batches], suffix))
        out_dir = tmp_path / "voice" / "raw_segments"
        out_dir.mkdir(parents=True, exist_ok=True)
        out = {}
        for b in batches:
            p = out_dir / f"seg_{b.index:04d}{suffix}.wav"
            p.write_bytes(_make_wav_bytes(max(0.8, b.duration)))
            out[b.index] = p
        return out, {"clips_synthesized": len(batches), "total_audio_s": 6.0, "wall_s": 1.1, "rtf": 0.18, "usd": 0.0014}

    segs = [
        SpeechSegment(index=0, start=0.0, end=2.0, text="Line one", translated_text="Primera línea de prueba en español.", speaker_id="SPEAKER_00"),
        SpeechSegment(index=1, start=3.0, end=5.0, text="Line two", translated_text="Segunda línea del mismo hablante.", speaker_id="SPEAKER_00"),
        SpeechSegment(index=2, start=6.0, end=8.0, text="Other", translated_text="Línea del segundo hablante.", speaker_id="SPEAKER_01"),
    ]
    settings = Settings(GOOGLE_CLOUD_PROJECT="", DUBSYNC_MOCK_PIPELINE=False)
    res = vmod.run_voice_synthesis(
        segs,
        None,
        tmp_path,
        target_lang="es",
        accent="Spain (Castilian Madrid)",
        total_duration_s=9.0,
        enable_duration_feedback=False,
        multi_speaker=True,
        mix_room_tone=False,
        stock_anchor_synthesizer=_fake_stock_anchors,
        hybrid_anchor_builder=_fake_anchor_builder,
        hybrid_batch_synthesizer=_fake_drama3_synth,
        settings=settings,
    )

    assert sorted(stock_calls) == ["SPEAKER_00", "SPEAKER_01"]
    assert anchor_built_for == ["SPEAKER_00", "SPEAKER_01"]
    # Both SPEAKER_00 (OpenVoice-adapted) and SPEAKER_01 (unadapted stock fallback) synthesized via Drama 3!
    assert drama3_calls == [([0, 1, 2], "")]
    assert res.voice_cloning_stats["engine"] == "setup_b_openvoice_v2_fish_drama3"
    assert res.voice_cloning_stats["speakers_cloned"] == ["SPEAKER_00", "SPEAKER_01"]
    assert res.dubbed_audio_wav.exists()


def test_qwen4_to_fish_drama3_tag_and_delivery_style_mapping(tmp_path: Path) -> None:
    """Qwen4 delivery_style + inline vocal/scoped tags must translate cleanly to Fish Audio Drama 3 syntax."""
    raw = "Vale, <sigh> <short pause> <whisper>no digas nada</whisper> y ¡<emphasis>vamos</emphasis>! <bogus>"
    san = sanitize_vocal_tags(raw)
    assert "<sigh>" in san and "<short pause>" in san
    assert "<whisper>no digas nada</whisper>" in san
    assert "<emphasis>vamos</emphasis>" in san
    assert "<bogus>" not in san
    assert sanitize_vocal_tags("Hola <whisper>mundo") == "Hola mundo"
    assert strip_vocal_tags(san) == "Vale, no digas nada y ¡vamos!"

    mw = _load_modal_worker_for_test(tmp_path)
    formatted = mw._clean_text_for_drama3(san, delivery_style="Intense, hyped-up shouting", is_ref_text=False)
    assert formatted.startswith("[Intense, hyped-up shouting] ")
    assert "[sigh]" in formatted and "[short pause]" in formatted
    assert "<whisper>no digas nada</whisper>" in formatted
    assert "<emphasis>vamos</emphasis>" in formatted
    assert "<sigh>" not in formatted

    ref_clean = mw._clean_text_for_drama3(formatted, delivery_style="Ignored", is_ref_text=True)
    assert ref_clean == "Vale, no digas nada y ¡vamos!"

    leading_cue = mw._clean_text_for_drama3(
        "<chuckle> Oye, <whisper>esto va a ser increíble</whisper>!",
        delivery_style="Playful, conspiratorial excitement",
        is_ref_text=False,
    )
    assert leading_cue == "[Playful, conspiratorial excitement] [chuckle] Oye, <whisper>esto va a ser increíble</whisper>!"


def test_original_vocal_envelope_matching_preserves_dynamic_spread_and_peak_limit(tmp_path: Path) -> None:
    """Envelope matching must preserve loud vs. quiet dynamic spread, protect peaks, and keep None fallback intact."""
    import array
    import math
    import wave

    from app.pipeline.audio_utils import (
        AlignedClip,
        _apply_gain_peak_safe_pcm16,
        _fast_mix_pcm_timeline,
        assemble_timeline_and_mix,
    )

    sr = 44100

    def _write_tone(path: Path, dur_s: float, amp: float, freq: float = 220.0) -> Path:
        n = int(round(sr * dur_s))
        samps = array.array("h")
        for i in range(n):
            v = int(round(amp * 32767.0 * math.sin(2.0 * math.pi * freq * i / sr)))
            samps.append(v)
            samps.append(v)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(samps.tobytes())
        return path

    def _window_rms_db(wav_path: Path, t0: float, t1: float) -> float:
        with wave.open(str(wav_path), "rb") as wf:
            wf.setpos(int(round(t0 * sr)))
            raw = wf.readframes(int(round((t1 - t0) * sr)))
        samps = array.array("h")
        samps.frombytes(raw)
        rms = math.sqrt(sum((v / 32768.0) ** 2 for v in samps) / max(1, len(samps)))
        return 20.0 * math.log10(rms + 1e-12)

    # Two identically-loud dubbed clips (~-16 dBFS) placed at [0.5-2.0s] and [3.0-4.5s]
    c1 = _write_tone(tmp_path / "c1.wav", 1.5, amp=0.22)
    c2 = _write_tone(tmp_path / "c2.wav", 1.5, amp=0.22)
    clips = [
        AlignedClip(index=0, start_s=0.5, end_s=2.0, audio_path=c1, applied_atempo=1.0, speaker_id="SPEAKER_00"),
        AlignedClip(index=1, start_s=3.0, end_s=4.5, audio_path=c2, applied_atempo=1.0, speaker_id="SPEAKER_01"),
    ]

    # Source 10 Hz vocal envelope: loud shout (-10 dBFS) in [0.5-2.0s], quiet distant reporter (-26 dBFS) in [3.0-4.5s]
    env_10hz = [-80.0] * 50
    for i in range(5, 20):
        env_10hz[i] = -10.0
    for i in range(30, 45):
        env_10hz[i] = -26.0

    # 1. With envelope matching: loud vs quiet spread (~16 dB orig -> ~13-15 dB dubbed after 0.85x quiet damping)
    out_env = tmp_path / "mix_env.wav"
    _fast_mix_pcm_timeline(
        clips,
        total_duration_s=5.0,
        output_wav=out_env,
        sample_rate=sr,
        source_vocal_rms_10hz_db=env_10hz,
    )
    loud_db = _window_rms_db(out_env, 0.7, 1.8)
    quiet_db = _window_rms_db(out_env, 3.2, 4.3)
    spread_db = loud_db - quiet_db
    assert 10.0 <= spread_db <= 16.5, f"Expected 10-16.5 dB spread, got {spread_db:.2f} dB (loud={loud_db:.1f}, quiet={quiet_db:.1f})"

    # 2. Peak protection: boosting a loud -3 dBFS clip by +10 dB must never exceed -1.0 dBFS (~29250 int16)
    hot_wav = _write_tone(tmp_path / "hot.wav", 0.5, amp=0.70)
    with wave.open(str(hot_wav), "rb") as wf:
        hot_raw = wf.readframes(wf.getnframes())
    boosted = _apply_gain_peak_safe_pcm16(hot_raw, +10.0, peak_ceiling=0.891)
    boosted_samps = array.array("h")
    boosted_samps.frombytes(boosted)
    max_amp = max(abs(v) for v in boosted_samps) / 32767.0
    assert max_amp <= 0.895, f"Peak protection failed: max_amp={max_amp:.4f} > 0.895 (-1.0 dBFS)"

    # 3. Fallback (source_vocal_rms_10hz_db=None): two equal clips stay equal (spread ~0 dB)
    out_legacy = tmp_path / "mix_legacy.wav"
    assemble_timeline_and_mix(
        clips,
        total_duration_s=5.0,
        output_wav=out_legacy,
        mix_room_tone=False,
        normalize_loudness=False,
        source_vocal_rms_10hz_db=None,
    )
    leg_spread = abs(_window_rms_db(out_legacy, 0.7, 1.8) - _window_rms_db(out_legacy, 3.2, 4.3))
    assert leg_spread < 0.5, f"Legacy fallback unexpectedly altered equal clips: spread={leg_spread:.2f} dB"


def test_trim_tail_decay_and_mid_phrase_short_pause_coalescing(tmp_path: Path) -> None:
    """trim_tts_silence must keep soft trailing decay and coalesce_tts_batches must bridge <=1.25s mid-phrase pauses."""
    import array
    import math
    import wave

    from app.pipeline.audio_utils import fast_wav_duration, trim_tts_silence
    from app.pipeline.voice import coalesce_tts_batches

    # 1. Trailing soft consonant decay (-46 dBFS for 60 ms) after main speech (-14 dBFS) must NOT be chopped
    sr = 44100
    samps = array.array("h")
    samps.extend([0] * int(0.15 * sr))  # 150 ms leading silence
    for i in range(int(0.40 * sr)):
        samps.append(int(round(0.20 * 32767 * math.sin(2.0 * math.pi * 240 * i / sr))))
    for i in range(int(0.06 * sr)):
        samps.append(int(round(0.005 * 32767 * math.sin(2.0 * math.pi * 800 * i / sr))))  # -46 dBFS tail consonant
    samps.extend([0] * int(0.20 * sr))  # 200 ms trailing silence
    raw_wav = tmp_path / "soft_tail.wav"
    with wave.open(str(raw_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samps.tobytes())

    trimmed = tmp_path / "soft_tail_trim.wav"
    trim_tts_silence(raw_wav, trimmed)
    dur = fast_wav_duration(trimmed)
    assert dur is not None and dur >= 0.48, f"Expected >=0.48s keeping soft tail + pad, got {dur}"

    # 2. Incomplete mid-phrase pause (1.1s) stays in ONE batch bridged by `<short pause>`
    segs = [
        SpeechSegment(index=0, start=0.0, end=2.0, text="focused on the", translated_text="nos centramos en los", speaker_id="SPEAKER_04"),
        SpeechSegment(index=1, start=3.1, end=4.5, text="next ten days.", translated_text="próximos diez días.", speaker_id="SPEAKER_04"),
    ]
    batches = coalesce_tts_batches(segs)
    assert len(batches) == 1
    assert "<short pause>" in batches[0].text
    assert "nos centramos en los <short pause> próximos diez días." == batches[0].text













