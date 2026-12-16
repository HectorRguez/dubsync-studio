"""Unit tests for the single 4-stage TBDub stack: Hydrogen Director, Vertex TTS cleanup,
multi-speaker active-span TBDub compositing, and strict commercial-safe single-stack hygiene."""

from __future__ import annotations

import base64
import json
import shutil
from pathlib import Path
from unittest.mock import patch

import pytest

from app.config import Settings
from app.pipeline.audio_utils import AlignedClip, probe_media_duration, run_ffmpeg
from app.pipeline.director import (
    VERTEX_HYDROGEN_MODEL_DEFAULT,
    build_hydrogen_director_prompt,
    parse_hydrogen_director_json,
)
from app.pipeline.multispeaker import (
    SpeakerProfile,
    build_speaker_audio_mask_intervals,
    build_speaker_profiles,
    detect_overlapping_intervals,
    group_segments_by_speaker,
    isolate_speaker_audio_track,
    merge_speaker_active_spans,
)
from app.pipeline.voice import (
    VERTEX_TTS_MODEL_DEFAULT,
    VOICE_PACE_PROMPT,
    build_voice_design_prompt,
    run_voice_synthesis,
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

    assert VERTEX_HYDROGEN_MODEL_DEFAULT == "gemini-4-hydrogen"
    assert VERTEX_TTS_MODEL_DEFAULT == "gemini-3.8-flash-lite-tts"

    seg = SpeechSegment(index=0, start=0.0, end=1.5, text="Hello")
    assert seg.speaker_id == "SPEAKER_00"
    assert seg.speaker_slot == "auto"
    assert seg.energy_offset_db == 0.0


def test_hydrogen_director_prompt_and_consistent_multispeaker_parsing() -> None:
    guidance = "Warm Madrid podcast hosts, natural Castilian idioms"
    prompt = build_hydrogen_director_prompt(
        source_lang="en",
        target_lang="es",
        accent="Spain (Castilian Madrid)",
        accent_style_prompt=guidance,
        multi_speaker=True,
    )
    assert "Multi-speaker mode" in prompt
    assert "0.30s" in prompt
    assert guidance in prompt

    raw_response = """<thought>Verifying left and right speakers visually.</thought>
    ```json
    {
      "speaker_casting": {
        "SPEAKER_00": "Warm adult male Madrid host, baritone, measured conversational pace.",
        "SPEAKER_01": "Bright adult female Madrid guest, clear articulate tone."
      },
      "segments": [
        {
          "index": 0,
          "speaker_id": "SPEAKER_00",
          "speaker_slot": "left",
          "start": 0.2,
          "end": 2.0,
          "source_text": "Hey guys, welcome back!",
          "translated_text": "¡Hola a todos, bienvenidos de nuevo!",
          "energy_offset_db": 0.5
        },
        {
          "index": 1,
          "speaker_id": "SPEAKER_01",
          "speaker_slot": "right",
          "start": 2.4,
          "end": 4.5,
          "source_text": "Thanks for having me.",
          "translated_text": "Gracias por invitarme.",
          "energy_offset_db": -0.5
        },
        {
          "index": 2,
          "speaker_id": "SPEAKER_00",
          "speaker_slot": "left",
          "start": 4.8,
          "end": 6.1,
          "source_text": "Let us dive in.",
          "translated_text": "Vamos al grano.",
          "energy_offset_db": 0.0
        }
      ]
    }
    ```"""
    directed, casting = parse_hydrogen_director_json(raw_response, multi_speaker=True)
    assert len(directed) == 3
    assert [s.speaker_slot for s in directed] == ["left", "right", "left"]
    assert directed[0].translated_text == "¡Hola a todos, bienvenidos de nuevo!"
    assert "baritone" in casting["SPEAKER_00"]
    assert "female" in casting["SPEAKER_01"]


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

    # Left speaker lines [0.5-2.5] & [3.2-5.0] merge (gap 0.7s <= 1.5s), separate from [10.0-11.2]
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


def test_vertex_tts_voice_synthesis_always_cleans_up_temp_voices(tmp_path: Path) -> None:
    bg = tmp_path / "bg_stem.wav"
    bg.write_bytes(b"bg-bytes")

    settings = Settings(
        DUBSYNC_DATA_DIR=tmp_path / "jobs",
        DUBSYNC_CACHE_DIR=tmp_path / "cache",
        DUBSYNC_VENV_ROOT=tmp_path / "venvs",
        GOOGLE_CLOUD_PROJECT="test-project",
        VERTEX_ACCESS_TOKEN="fake-token",
    )
    segments = [
        SpeechSegment(
            index=0,
            start=0.2,
            end=1.8,
            text="Hello world.",
            translated_text="Hola mundo.",
            speaker_id="SPEAKER_00",
            speaker_slot="auto",
        )
    ]

    http_calls: list[tuple[str, str]] = []
    pcm_b64 = base64.b64encode(b"\x00\x00" * 1200).decode("ascii")

    def fake_http(url: str, *, method: str = "POST", payload=None, **_kw):
        http_calls.append((method, url))
        if method == "POST" and url.endswith("/voices"):
            assert payload["voice"]["type"] == "VOICE_TYPE_PROMPTED"
            assert payload["voice"]["languageCode"] == "es-ES"
            return {"id": "temp-voice-123", "usage": {"promptTokenCount": 20}}
        if method == "POST" and ":generateContent" in url:
            assert payload["generationConfig"]["speechConfig"]["voiceConfig"]["voice"] == "temp-voice-123"
            return {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"inlineData": {"mimeType": "audio/L16;rate=24000", "data": pcm_b64}}
                            ]
                        }
                    }
                ],
                "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 120},
            }
        if method == "DELETE":
            assert url.endswith("/voices/temp-voice-123")
            return {}
        raise AssertionError(f"Unexpected HTTP call: {method} {url}")

    def fake_fit(raw_wav, aligned_wav, **_kw):
        aligned_wav.parent.mkdir(parents=True, exist_ok=True)
        aligned_wav.write_bytes(raw_wav.read_bytes())
        return aligned_wav, 1.0

    def fake_assemble(_clips, *, output_wav, dry_vocals_out=None, **_kw):
        output_wav.write_bytes(b"full-mix")
        if dry_vocals_out is not None:
            dry_vocals_out.write_bytes(b"dry-vocals")
        return output_wav

    with (
        patch("app.pipeline.voice.vertex_http_json", side_effect=fake_http),
        patch("app.pipeline.voice.fit_segment_to_window", side_effect=fake_fit),
        patch("app.pipeline.voice.probe_media_duration", return_value=1.5),
        patch("app.pipeline.voice.assemble_timeline_and_mix", side_effect=fake_assemble),
    ):
        res = run_voice_synthesis(
            segments,
            bg,
            tmp_path / "job1",
            target_lang="es",
            accent="Spain (Castilian Madrid)",
            speaker_casting={"SPEAKER_00": "Deep baritone adult male host"},
            mix_room_tone=True,
            target_lufs=-16.0,
            total_duration_s=2.0,
            settings=settings,
        )
        assert res.dubbed_audio_wav.exists()
        assert res.dubbed_vocals_dry_wav.exists()
        assert [m for m, _ in http_calls] == ["POST", "POST", "DELETE"]

    # Verify DELETE still fires even when synthesis raises midway
    http_calls.clear()

    def failing_http(url: str, *, method: str = "POST", payload=None, **_kw):
        http_calls.append((method, url))
        if method == "POST" and url.endswith("/voices"):
            return {"id": "temp-voice-err"}
        if method == "POST" and ":generateContent" in url:
            raise RuntimeError("Simulated TTS failure")
        if method == "DELETE":
            assert url.endswith("/voices/temp-voice-err")
            return {}
        return {}

    with (
        patch("app.pipeline.voice.vertex_http_json", side_effect=failing_http),
        pytest.raises(RuntimeError, match="Simulated TTS failure"),
    ):
        run_voice_synthesis(
            segments,
            bg,
            tmp_path / "job_fail",
            target_lang="es",
            accent="Spain (Castilian Madrid)",
            total_duration_s=2.0,
            settings=settings,
        )
    assert [m for m, _ in http_calls] == ["POST", "POST", "DELETE"]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_unified_runner_executes_single_5step_dag_with_gpu_client(tmp_path: Path) -> None:
    """Verify run_dubbing_pipeline runs Prepare||Direct -> Voice||Route -> Render+Remux+Cleanup on 1 GPU client."""
    from app.pipeline.director import DirectorResult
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
        backend_name = "modal_h100"
        default_mode = "fast_fp8_sage_compile"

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
            return bg_flac_bytes, {"combined_prepare_s": 1.2, "usd": 0.0015, "music_rms_db": -30.0, "crowd_rms_db": -50.0}, raw_tracks

        def render(self, render_jobs, audio_bytes_map, *, stage_job_id, video_bytes=b"", mode=None):
            calls.append(f"render:{len(render_jobs)}:{sorted(audio_bytes_map.keys())}")
            assert len(render_jobs) == 1
            assert render_jobs[0]["track_id"] == 0
            return src_mp4.read_bytes(), {"spans_rendered": len(render_jobs), "wall_total_s": 2.0, "actual_run_usd": 0.0025}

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
            estimated_cost_usd=0.01,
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
            estimated_cost_usd=0.015,
        )

    def fake_vision(sheet_jpg, anchors, *, speaker_visuals=None, **_kw):
        calls.append(f"vision:{len(anchors)}")
        assert speaker_visuals == {"SPEAKER_00": "Man in dark shirt"}
        return {(0, "SPEAKER_00"): 0}, 0.008, {"prompt_tokens": 300}

    settings = Settings(
        DUBSYNC_DATA_DIR=tmp_path / "jobs",
        DUBSYNC_CACHE_DIR=tmp_path / "cache",
        GOOGLE_CLOUD_PROJECT="test-proj",
        DUBSYNC_MOCK_PIPELINE=False,
    )
    opts = PipelineOptions(source_lang="en", target_lang="es", accent="Spain (Castilian Madrid)", multi_speaker=False)

    with (
        patch("app.pipeline.runner.run_hydrogen_director", side_effect=fake_director),
        patch("app.pipeline.runner.run_voice_synthesis", side_effect=fake_voice),
        patch("app.pipeline.runner.assign_shots_with_hydrogen", side_effect=fake_vision),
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
    assert res.telemetry.engine_mode == "modal_h100"
    assert res.telemetry.spans_rendered == 1
    assert res.speaker_visuals == {"SPEAKER_00": "Man in dark shirt"}
    assert "prepare:job_test_01" in calls
    assert "director" in calls
    assert "voice" in calls
    assert "vision:1" in calls
    assert "render:1:['speaker_speaker_00_dry.wav']" in calls
    assert calls[-1] == "cleanup:job_test_01"


def test_commercial_safe_single_tbdub_stack_hygiene() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    assert not (repo_root / "cpp_engine").exists(), "Legacy cpp_engine directory must be removed"
    for retired in ("stems.py", "lipsync.py", "subprocess_utils.py"):
        assert not (repo_root / "backend" / "app" / "pipeline" / retired).exists(), (
            f"Retired legacy module {retired} must be removed"
        )
    checked_files = [
        repo_root / "backend" / "app" / "config.py",
        repo_root / "backend" / "app" / "schemas.py",
        repo_root / "backend" / "app" / "main.py",
        repo_root / "backend" / "app" / "pipeline" / "director.py",
        repo_root / "backend" / "app" / "pipeline" / "voice.py",
        repo_root / "backend" / "app" / "pipeline" / "shot_router.py",
        repo_root / "backend" / "app" / "pipeline" / "gpu_client.py",
        repo_root / "backend" / "app" / "pipeline" / "runner.py",
        repo_root / "deploy" / "modal_worker.py",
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
    )
    for path in checked_files:
        text = path.read_text(encoding="utf-8").lower()
        for token in forbidden:
            assert token not in text, f"Forbidden legacy/non-commercial token '{token}' found in {path}"


def test_director_prompt_gives_each_clause_a_syllable_budget() -> None:
    es = build_hydrogen_director_prompt(
        source_lang="en", target_lang="es", accent="Spain (Castilian Madrid)"
    )
    assert "`syllable_budget` = round((end - start) x 6.9)" in es
    assert '"translated_syllables": 16' in es  # the schema example runs 2.25s at 6.9/s
    # It is told how much text fits: a table by clause length and lines timed on the voice.
    assert "3.0s of speech = 21 syllables" in es
    assert '1.2s: "Me gusta mucho este lugar."' in es
    assert "each comma (count 2)" in es
    assert "Do not use filler or hesitation words to reach the budget" in es

    # Languages that are not counted in syllables name their own unit and rate.
    zh = build_hydrogen_director_prompt(source_lang="en", target_lang="zh", accent="Mandarin")
    assert "5.7 characters per second" in zh
    assert "2.0s of speech = 11 characters" in zh

    # An unmeasured language still gets a budget, from the default rate, and no timed lines.
    nl = build_hydrogen_director_prompt(source_lang="en", target_lang="nl", accent="Dutch")
    assert "6.3 syllables per second" in nl
    assert "Lines timed on this voice" not in nl


def test_every_voice_is_created_at_the_pace_the_budget_assumes() -> None:
    # The director must not describe speed, because Stage 3 sets one pace for every voice.
    prompt = build_hydrogen_director_prompt(source_lang="en", target_lang="es", accent="Spain")
    assert "Do not describe how fast they speak" in prompt

    cast = build_voice_design_prompt("Spain", casting_instruction="Adult female, 30s, warm alto, Spain.")
    assert cast.endswith(VOICE_PACE_PROMPT)
    assert build_voice_design_prompt("Spain").endswith(VOICE_PACE_PROMPT)
    # User style guidance still comes last, so it can override the pace on purpose.
    styled = build_voice_design_prompt("Spain", accent_style_prompt="Fast sports commentary")
    assert styled.index(VOICE_PACE_PROMPT) < styled.index("Fast sports commentary")


def test_director_parser_accepts_the_budget_fields() -> None:
    raw = json.dumps(
        {
            "speaker_casting": {"SPEAKER_00": "Adult female, warm, unhurried."},
            "segments": [
                {
                    "index": 0,
                    "speaker_id": "SPEAKER_00",
                    "speaker_slot": "auto",
                    "start": 0.1,
                    "end": 2.35,
                    "source_text": "So thanks for joining us today.",
                    "syllable_budget": 17,
                    "translated_text": "Así que gracias por acompañarnos hoy.",
                    "translated_syllables": 16,
                    "energy_offset_db": 0.0,
                }
            ],
        }
    )
    segments, casting = parse_hydrogen_director_json(raw)
    assert [s.translated_text for s in segments] == ["Así que gracias por acompañarnos hoy."]
    assert casting == {"SPEAKER_00": "Adult female, warm, unhurried."}
