"""Unit tests for the 100% open-weight 5-step TBDub stack: Qwen4-35B-A3B Director, Fish Drama 3 + OpenVoice v2,
multi-speaker active-span TBDub compositing, single-GPU orchestration, and strict zero-GCP stack hygiene."""

from __future__ import annotations

import shutil
from pathlib import Path
from unittest.mock import patch

import pytest

from app.config import Settings
from app.pipeline.audio_utils import AlignedClip, probe_media_duration, run_ffmpeg
from app.pipeline.multispeaker import (
    SpeakerProfile,
    build_speaker_audio_mask_intervals,
    build_speaker_profiles,
    detect_overlapping_intervals,
    group_segments_by_speaker,
    isolate_speaker_audio_track,
    merge_speaker_active_spans,
)
from app.pipeline.qwen4_director import (
    DEFAULT_QWEN4_MODEL,
    DirectorResult,
    estimate_speech_units,
    get_speech_pace,
)
from app.pipeline.voice import (
    OPEN_TTS_MODEL_DEFAULT,
    VOICE_PACE_PROMPT,
    build_voice_design_prompt,
)
from app.schemas import DubbingOptions, PipelineOptions, SpeechSegment


def test_single_commercial_safe_tbdub_stack_defaults() -> None:
    opts = PipelineOptions()
    assert DubbingOptions is PipelineOptions
    assert opts.accent == "Spain (Castilian Madrid)"
    assert opts.accent_style_prompt == ""
    assert opts.multi_speaker is False
    assert opts.mix_room_tone is True
    assert opts.enable_subtitles is True
    assert opts.burn_subtitles is False
    assert opts.director_engine == "qwen4_open"

    assert DEFAULT_QWEN4_MODEL == "Qwen/Qwen4-35B-A3B-FP8"
    assert OPEN_TTS_MODEL_DEFAULT == "fishaudio/drama-3 + openvoice-v2"

    seg = SpeechSegment(index=0, start=0.0, end=1.5, text="Hello")
    assert seg.speaker_id == "SPEAKER_00"
    assert seg.speaker_slot == "auto"
    assert seg.energy_offset_db == 0.0


def test_multispeaker_grouping_overlaps_and_tbdub_active_spans() -> None:
    segments = [
        SpeechSegment(index=0, start=0.5, end=2.5, text="Host line 1", speaker_id="SPEAKER_00", speaker_slot="left"),
        SpeechSegment(index=1, start=3.2, end=5.0, text="Host line 2", speaker_id="SPEAKER_00", speaker_slot="left"),
        SpeechSegment(index=2, start=8.0, end=10.5, text="Guest reply", speaker_id="SPEAKER_01", speaker_slot="right"),
        SpeechSegment(index=3, start=10.0, end=11.2, text="Host overlap", speaker_id="SPEAKER_00", speaker_slot="left"),
    ]

    grouped = group_segments_by_speaker(segments)
    assert set(grouped.keys()) == {"SPEAKER_00", "SPEAKER_01"}
    assert [s.index for s in grouped["SPEAKER_00"]] == [0, 1, 3]
    assert [s.index for s in grouped["SPEAKER_01"]] == [2]

    assert detect_overlapping_intervals(segments) == [(10.0, 10.5)]

    profiles = build_speaker_profiles(segments, multi_speaker=True)
    assert isinstance(profiles["SPEAKER_00"], SpeakerProfile)
    assert profiles["SPEAKER_00"].speaker_slot == "left"
    assert profiles["SPEAKER_01"].speaker_slot == "right"

    left_spans = merge_speaker_active_spans(
        segments, slot="left", total_frames=300, fps=25.0, pad_s=0.40, merge_gap_s=1.50
    )
    assert left_spans == [(2, 135), (240, 290)]

    right_spans = merge_speaker_active_spans(
        segments, slot="right", total_frames=300, fps=25.0, pad_s=0.40, merge_gap_s=1.50
    )
    assert right_spans == [(190, 273)]


def test_per_speaker_audio_mask_intervals() -> None:
    segments = [
        SpeechSegment(index=0, start=0.5, end=1.8, placed_start=0.5, placed_end=1.85, text="A1", speaker_id="SPEAKER_00"),
        SpeechSegment(index=1, start=1.9, end=3.0, placed_start=1.9, placed_end=3.05, text="A2", speaker_id="SPEAKER_00"),
        SpeechSegment(index=2, start=3.5, end=5.0, placed_start=3.5, placed_end=4.95, text="B1", speaker_id="SPEAKER_01"),
    ]
    assert build_speaker_audio_mask_intervals("SPEAKER_00", segments, total_duration_s=5.5, pad_s=0.04) == [(0.46, 3.09)]
    assert build_speaker_audio_mask_intervals("SPEAKER_01", segments, total_duration_s=5.5, pad_s=0.04) == [(3.46, 4.99)]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_isolate_speaker_audio_track_produces_per_speaker_dry_wav(tmp_path: Path) -> None:
    clip_a = tmp_path / "clip_a.wav"
    clip_b = tmp_path / "clip_b.wav"
    for p, freq in ((clip_a, 440), (clip_b, 660)):
        run_ffmpeg(
            [
                "-f", "lavfi", "-i", f"sine=frequency={freq}:duration=0.6:sample_rate=44100",
                "-ac", "2", "-c:a", "pcm_s16le", str(p),
            ]
        )

    segments = [
        SpeechSegment(index=0, start=0.2, end=0.8, text="Hi", speaker_id="SPEAKER_00", speaker_slot="left"),
        SpeechSegment(index=1, start=1.2, end=1.8, text="Hello", speaker_id="SPEAKER_01", speaker_slot="right"),
    ]
    clips = [
        AlignedClip(index=0, start_s=0.2, end_s=0.8, audio_path=clip_a),
        AlignedClip(index=1, start_s=1.2, end_s=1.8, audio_path=clip_b),
    ]

    out_left = tmp_path / "speaker_left_dry.wav"
    isolate_speaker_audio_track("SPEAKER_00", clips, segments, total_duration_s=2.2, output_wav=out_left)
    assert out_left.exists()
    assert probe_media_duration(out_left) == pytest.approx(2.2, abs=0.15)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_unified_runner_executes_single_gpu_open_weight_dag(tmp_path: Path) -> None:
    """Verify run_dubbing_pipeline runs Prepare -> Direct -> Vision (while Qwen4 hot) -> Voice -> Render+Remux+Cleanup with 0 GCP auth."""
    from app.pipeline.runner import run_dubbing_pipeline
    from app.pipeline.voice import VoiceResult

    src_mp4 = tmp_path / "src.mp4"
    run_ffmpeg(
        [
            "-f", "lavfi", "-i", "color=c=0x1e293b:s=320x180:r=25:d=2.0",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2.0:sample_rate=44100",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", str(src_mp4),
        ]
    )
    bg_flac_path = tmp_path / "bg.flac"
    run_ffmpeg(
        [
            "-f", "lavfi", "-i", "anoisesrc=d=2.0:c=pink:r=44100:a=0.01",
            "-ac", "2", "-c:a", "flac", str(bg_flac_path),
        ]
    )
    bg_flac_bytes = bg_flac_path.read_bytes()

    kf_jpg = tmp_path / "kf.jpg"
    run_ffmpeg(["-f", "lavfi", "-i", "color=c=0x334155:s=320x180:d=0.1", "-frames:v", "1", str(kf_jpg)])
    kf_bytes = kf_jpg.read_bytes()

    job_dir = tmp_path / "job_unified"
    job_dir.mkdir()
    calls: list[str] = []

    class FakeGPUClient:
        backend_name = "single_gpu_http"
        default_mode = "fast_fp8_sage_compile"

        def spawn_qwen4_warmup(self):
            calls.append("warmup_qwen4")

        def spawn_drama3_warmup(self):
            calls.append("warmup_drama3")

        def qwen4_chat(self, messages, **_kw):
            return {"content": "{}"}

        def prepare(self, video_bytes, *, stage_job_id, **_kw):
            calls.append(f"prepare:{stage_job_id}")
            raw_tracks = {
                "total_frames": 50,
                "width": 320,
                "height": 180,
                "fps": 25.0,
                "cut_indices": [0],
                "shots": [
                    {
                        "shot_id": 0,
                        "s0": 0,
                        "s1": 50,
                        "keyframe_idx": 25,
                        "keyframe_jpg": kf_bytes,
                        "tracks": [
                            {
                                "track_id": 0,
                                "cx_norm": 0.5,
                                "area": 4000.0,
                                "embedding": [1.0, 0.0, 0.0, 0.0],
                                "bboxes": [[80, 30, 180, 130]] * 50,
                                "keyframe_box": [80, 30, 180, 130],
                            }
                        ],
                    }
                ],
                "stats": {"wall_s": 0.5},
            }
            stems_stats = {
                "combined_prepare_s": 1.2,
                "usd": 0.0,
                "music_rms_db": -30.0,
                "crowd_rms_db": -50.0,
                "asr_diarization": {
                    "clauses": [{"index": 0, "start": 0.2, "end": 1.6, "speaker_id": "SPEAKER_00", "text": "Hello"}],
                    "speaker_voice_refs": {"SPEAKER_00": [0.2, 1.6]},
                    "speaker_f0_hz": {"SPEAKER_00": 132.0},
                },
            }
            return bg_flac_bytes, stems_stats, raw_tracks

        def render(self, render_jobs, audio_bytes_map, *, stage_job_id, video_bytes=b"", mode=None):
            calls.append(f"render:{len(render_jobs)}:{sorted(audio_bytes_map.keys())}")
            assert len(render_jobs) == 1
            assert render_jobs[0]["track_id"] == 0
            return src_mp4.read_bytes(), {"spans_rendered": len(render_jobs), "wall_total_s": 2.0, "actual_run_usd": 0.0}

        def cleanup(self, stage_job_id):
            calls.append(f"cleanup:{stage_job_id}")
            return True

    def fake_director(source_video, jdir, **_kw):
        calls.append("director")
        segs = [
            SpeechSegment(
                index=0, start=0.2, end=1.6, text="Hello", translated_text="Hola",
                speaker_id="SPEAKER_00",
            )
        ]
        return DirectorResult(
            segments=segs,
            speaker_casting={"SPEAKER_00": "Warm adult male baritone"},
            speaker_visuals={"SPEAKER_00": "Man in dark shirt"},
            estimated_cost_usd=0.0,
        )

    def fake_voice(segs, bg_wav, jdir, **_kw):
        calls.append("voice")
        dub = jdir / "dubbed_audio.wav"
        dry = jdir / "dubbed_vocals_dry.wav"
        spk = jdir / "speaker_speaker_00_dry.wav"
        for p in (dub, dry, spk):
            run_ffmpeg(["-f", "lavfi", "-i", "sine=frequency=440:duration=2.0:sample_rate=44100", "-ac", "2", "-c:a", "pcm_s16le", str(p)])
        return VoiceResult(
            dubbed_audio_wav=dub,
            dubbed_vocals_dry_wav=dry,
            aligned_clips=[AlignedClip(index=0, start_s=0.2, end_s=1.6, audio_path=spk, speaker_id="SPEAKER_00")],
            speaker_dry_tracks={"SPEAKER_00": spk},
            speaker_dry_tracks_by_id={"SPEAKER_00": spk},
            segment_placements={0: (0.2, 1.6)},
            estimated_cost_usd=0.0,
        )

    def fake_vision(sheet_jpg, anchors, *, speaker_visuals=None, **_kw):
        calls.append(f"vision:{len(anchors)}")
        assert speaker_visuals == {"SPEAKER_00": "Man in dark shirt"}
        return {(0, "SPEAKER_00"): 0}, 0.0, {"prompt_tokens": 300}

    settings = Settings(
        DUBSYNC_DATA_DIR=tmp_path / "jobs",
        DUBSYNC_CACHE_DIR=tmp_path / "cache",
        GOOGLE_CLOUD_PROJECT="",
        DUBSYNC_MOCK_PIPELINE=False,
        DUBSYNC_SINGLE_GPU_MODE=True,
    )
    opts = PipelineOptions(source_lang="en", target_lang="es", accent="Spain (Castilian Madrid)", multi_speaker=False)

    with (
        patch("app.pipeline.runner.run_qwen4_director", side_effect=fake_director),
        patch("app.pipeline.runner.run_voice_synthesis", side_effect=fake_voice),
        patch("app.pipeline.runner.assign_shots_with_qwen4", side_effect=fake_vision),
    ):
        res = run_dubbing_pipeline(
            src_mp4,
            job_dir,
            opts,
            settings,
            gpu_client=FakeGPUClient(),
            stage_job_id="job_test_01",
        )

    assert res.final_dubbed_mp4 is not None and res.final_dubbed_mp4.exists()
    assert res.telemetry.engine_mode == "single_gpu_http"
    assert res.telemetry.spans_rendered == 1
    assert res.speaker_visuals == {"SPEAKER_00": "Man in dark shirt"}
    # Single-GPU invariant: no premature concurrent warmups, and Stage 4 Vision runs BEFORE Stage 3 Voice while Qwen4 is hot!
    assert "warmup_qwen4" not in calls
    assert "warmup_drama3" not in calls
    assert calls.index("prepare:job_test_01") < calls.index("director") < calls.index("vision:1") < calls.index("voice")
    assert "render:1:['speaker_speaker_00_dry.wav']" in calls
    assert calls[-1] == "cleanup:job_test_01"


def test_commercial_safe_single_tbdub_stack_hygiene() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    assert not (repo_root / "cpp_engine").exists(), "Legacy cpp_engine directory must be removed"
    for retired in ("stems.py", "lipsync.py", "subprocess_utils.py", "director.py", "vertex_auth.py"):
        assert not (repo_root / "backend" / "app" / "pipeline" / retired).exists(), (
            f"Retired legacy module {retired} must be removed"
        )
    checked_files = [
        repo_root / "backend" / "app" / "config.py",
        repo_root / "backend" / "app" / "schemas.py",
        repo_root / "backend" / "app" / "main.py",
        repo_root / "backend" / "app" / "pipeline" / "qwen4_director.py",
        repo_root / "backend" / "app" / "pipeline" / "syllables.py",
        repo_root / "backend" / "app" / "pipeline" / "voice.py",
        repo_root / "backend" / "app" / "pipeline" / "shot_router.py",
        repo_root / "backend" / "app" / "pipeline" / "gpu_client.py",
        repo_root / "backend" / "app" / "pipeline" / "runner.py",
        repo_root / "deploy" / "modal_worker.py",
        repo_root / "deploy" / "colab_dev_worker.py",
        repo_root / "deploy" / "run_dubsync.py",
        repo_root / "LICENSES.md",
        repo_root / "README.md",
        repo_root / "assets" / "architecture-dark.svg",
        repo_root / "assets" / "architecture-light.svg",
    ]
    forbidden = (
        "latentsync",
        "gemma-4",
        "gemma4",
        "qwen3-tts",
        "qwen-tts",
        "qwen3-asr",
        "qwen-asr",
        "chatterboxtts",
        "wavlm",
        "seed-vc",
        "seedvc",
        "musetalk",
        "hy_mt_1_8b",
        "hy-mt",
        "parakeet",
        "insightface",
        "x-dub",
        "infinitetalk",
        "gemini-4-hydrogen",
        "gemini-3.8-flash-lite-tts",
    )
    for path in checked_files:
        text = path.read_text(encoding="utf-8").lower()
        for token in forbidden:
            assert token not in text, f"Forbidden legacy/non-commercial token '{token}' found in {path}"


def test_speech_pace_and_voice_design_prompt_defaults() -> None:
    assert get_speech_pace("es").units_per_s == pytest.approx(6.9)
    assert get_speech_pace("en").units_per_s == pytest.approx(5.2)
    assert get_speech_pace("fr").units_per_s == pytest.approx(6.5)
    assert get_speech_pace("zh").units_per_s == pytest.approx(5.7)
    assert estimate_speech_units("Hola mundo.", "es") >= 3.0

    cast = build_voice_design_prompt("Spain", casting_instruction="Adult female, 30s, warm alto, Spain.")
    assert cast.endswith(VOICE_PACE_PROMPT)
    assert build_voice_design_prompt("Spain").endswith(VOICE_PACE_PROMPT)
    styled = build_voice_design_prompt("Spain", accent_style_prompt="Fast sports commentary")
    assert styled.index(VOICE_PACE_PROMPT) < styled.index("Fast sports commentary")
