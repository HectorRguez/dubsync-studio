"""End-to-end 4-stage pipeline DAG, subtitle generation, and Vertex voice cleanup tests."""

from __future__ import annotations

import math
import struct
import threading
import wave
from pathlib import Path
from typing import Any

import pytest

from libredub.common.ffmpeg import run_ffmpeg
from libredub.common.subtitles import generate_subtitle_files, wrap_subtitle_text
from libredub.config import Settings
from libredub.gpu.client import GPUClient
from libredub.pipeline import run_dubbing_pipeline
from libredub.stage2_direct.director import DirectorResult
from libredub.stage3_voice.synthesize import VoiceResult
from libredub.types import AlignedClip, DubOptions, SpeechSegment


def _make_tiny_mp4(path: Path, duration_s: float = 2.0) -> Path:
    run_ffmpeg([
        "-f", "lavfi", "-i", f"color=c=black:s=320x180:r=25:d={duration_s}",
        "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=44100:duration={duration_s}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
        str(path),
    ])
    return path


def _make_wav(path: Path, duration_s: float = 2.0, sr: int = 44100) -> Path:
    n = int(sr * duration_s)
    data = struct.pack(f"<{n}h", *[int(8000 * math.sin(2 * math.pi * 220 * i / sr)) for i in range(n)])
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(data)
    return path


def test_subtitle_wrapping_and_srt_vtt_export(tmp_path: Path) -> None:
    wrapped = wrap_subtitle_text("This is a slightly longer broadcast caption line that should split evenly across two lines.")
    lines = wrapped.splitlines()
    assert len(lines) == 2

    segs = [
        SpeechSegment(index=0, start=0.0, end=2.0, text="Hello world", translated_text="Hola mundo", speaker_id="SPEAKER_00", speaker_slot="left", placed_start=0.1, placed_end=1.9),
        SpeechSegment(index=1, start=2.2, end=4.0, text="How are you?", translated_text="¿Cómo estás?", speaker_id="SPEAKER_01", speaker_slot="right", placed_start=2.3, placed_end=3.8),
    ]
    subs = generate_subtitle_files(segs, tmp_path)
    assert subs.target_srt.exists() and subs.target_vtt.exists()
    assert subs.source_srt.exists() and subs.source_vtt.exists()
    srt_txt = subs.target_srt.read_text(encoding="utf-8")
    assert "[LEFT] Hola mundo" in srt_txt and "[RIGHT] ¿Cómo estás?" in srt_txt
    assert subs.target_vtt.read_text(encoding="utf-8").startswith("WEBVTT")


def test_full_4stage_pipeline_dag_and_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src_mp4 = _make_tiny_mp4(tmp_path / "in.mp4", duration_s=2.0)
    bg_wav_src = _make_wav(tmp_path / "bg_src.wav", duration_s=2.0)
    bg_flac_path = tmp_path / "bg_src.flac"
    run_ffmpeg(["-i", str(bg_wav_src), "-c:a", "flac", str(bg_flac_path)])
    bg_flac_bytes = bg_flac_path.read_bytes()

    cleaned_jobs: list[str] = []

    class _FakeWorker:
        def prepare_media_and_stems(self, video_bytes: bytes, **kwargs: Any):
            return bg_flac_bytes, {"usd": 0.01, "vocals_rms_10hz_db": [-20.0] * 20}, {
                "total_frames": 50,
                "cut_indices": [0],
                "shots": [{
                    "shot_id": 0,
                    "s0": 0,
                    "s1": 50,
                    "tracks": [{
                        "track_id": 0,
                        "obs_range": [0, 50],
                        "bboxes": [[40, 20, 160, 140]] * 50,
                        "asd_scores": [2.0] * 50,
                        "mean_x": 0.5,
                    }],
                }],
            }

        def run_lipsync_slice(self, video_bytes: bytes, render_jobs, audio_map, **kwargs: Any):
            return src_mp4.read_bytes(), {"spans_rendered": len(render_jobs), "actual_run_usd": 0.04}

        def reset_timeline(self) -> None:
            pass

        def get_timeline(self) -> list[dict[str, Any]]:
            return [{"stage": "Stage 1"}, {"stage": "Stage 4"}]

        def cleanup_job(self, job_id: str) -> bool:
            cleaned_jobs.append(job_id)
            return True

    def _fake_director(*args, **kwargs):
        return DirectorResult(
            segments=[SpeechSegment(index=0, start=0.2, end=1.8, text="Hello", translated_text="Hola", speaker_id="SPEAKER_00")],
            speaker_casting={"SPEAKER_00": "Warm voice"},
            speaker_visuals={"SPEAKER_00": "Host"},
            estimated_cost_usd=0.005,
        )

    def _fake_voice(segments, bg_stem_wav, work_dir, **kwargs):
        dub_wav = _make_wav(work_dir / "dubbed_audio.wav", duration_s=2.0)
        dry_wav = _make_wav(work_dir / "dubbed_vocals_dry.wav", duration_s=2.0)
        return VoiceResult(
            dubbed_audio_wav=dub_wav,
            dubbed_vocals_dry_wav=dry_wav,
            aligned_clips=[AlignedClip(index=0, start_s=0.2, end_s=1.8, audio_path=dry_wav, speaker_id="SPEAKER_00")],
            speaker_dry_tracks={"SPEAKER_00": dry_wav},
            segment_placements={0: (0.2, 1.8)},
            updated_segment_texts={0: "Hola"},
            feedback_stats={},
            vertex_cost_usd=0.002,
            gpu_cost_usd=0.01,
        )

    import libredub.pipeline as pipe_mod

    real_assign_faces = pipe_mod.assign_faces
    faces_assigned = threading.Event()

    def _assign_faces(*args, **kwargs):
        faces = real_assign_faces(*args, **kwargs)
        faces_assigned.set()
        return faces

    def _voice_waiting_for_faces(*args, **kwargs):
        # Only passes if face routing runs behind Stage 3 instead of after it.
        assert faces_assigned.wait(5.0)
        return _fake_voice(*args, **kwargs)

    monkeypatch.setattr(pipe_mod, "assign_faces", _assign_faces)
    monkeypatch.setattr(pipe_mod, "run_hydrogen_director", _fake_director)
    monkeypatch.setattr(pipe_mod, "run_voice_synthesis", _voice_waiting_for_faces)

    out_dir = tmp_path / "out"
    res = run_dubbing_pipeline(
        src_mp4,
        out_dir,
        DubOptions(source_lang="en", target_lang="es", enable_subtitles=True),
        Settings(google_cloud_project="test-proj"),
        gpu_client=GPUClient(_worker=_FakeWorker(), backend_name="test_5090"),
    )
    assert res.final_dubbed_mp4 is not None and res.final_dubbed_mp4.exists()
    assert res.subtitles_target_srt is not None and res.subtitles_target_srt.exists()
    assert len(cleaned_jobs) == 1
    assert (out_dir / "metrics.json").exists()
    assert res.metrics["costs_usd"]["total"] > 0
    assert res.metrics["routing"]["routed_spans"] == 1 and res.metrics["costs_usd"]["vision_route"] == 0.0
