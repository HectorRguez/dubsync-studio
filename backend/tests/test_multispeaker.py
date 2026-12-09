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
from app.pipeline.lipsync import TBDUB_INFERENCE_STEPS, run_lipsync
from app.pipeline.multispeaker import (
    SpeakerProfile,
    build_speaker_audio_mask_intervals,
    build_speaker_profiles,
    detect_overlapping_intervals,
    group_segments_by_speaker,
    isolate_speaker_audio_track,
    merge_speaker_active_spans,
)
from app.pipeline.stems import BS_ROFORMER_CHECKPOINT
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

    assert BS_ROFORMER_CHECKPOINT == "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
    assert VERTEX_HYDROGEN_MODEL_DEFAULT == "gemini-4-hydrogen"
    assert VERTEX_TTS_MODEL_DEFAULT == "gemini-3.8-flash-lite-tts"
    assert TBDUB_INFERENCE_STEPS == 2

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


def test_tbdub_lipsync_single_and_multispeaker_active_spans(tmp_path: Path) -> None:
    source_video = tmp_path / "source.mp4"
    source_video.write_bytes(b"video")
    dry_wav = tmp_path / "dubbed_vocals_dry.wav"
    dry_wav.write_bytes(b"dry-vocals")
    left_wav = tmp_path / "speaker_left_dry.wav"
    left_wav.write_bytes(b"left-dry")
    right_wav = tmp_path / "speaker_right_dry.wav"
    right_wav.write_bytes(b"right-dry")
    mixed_wav = tmp_path / "dubbed_audio.wav"
    mixed_wav.write_bytes(b"mixed-audio")

    tbdub_repo = tmp_path / "TBDub"
    tbdub_repo.mkdir()
    tbdub_models = tmp_path / "tbdub_student"
    tbdub_models.mkdir()

    settings = Settings(
        DUBSYNC_DATA_DIR=tmp_path / "jobs",
        DUBSYNC_CACHE_DIR=tmp_path / "cache",
        DUBSYNC_VENV_ROOT=tmp_path / "venvs",
        TBDUB_REPO_DIR=tbdub_repo,
        TBDUB_MODELS_DIR=tbdub_models,
        TBDUB_CPU_OFFLOAD="auto",
    )

    worker_calls: list[tuple[str, dict]] = []
    remux_calls: list[dict] = []

    def fake_norm(_src, dst, **_kw):
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"25fps")
        return dst

    def fake_run_in_venv(_py, _script, payload, *, stage_label="", **_kw):
        worker_calls.append((stage_label, dict(payload)))
        if stage_label == "tbdub_preprocess":
            Path(payload["bboxes_json_out"]).write_text("{}", encoding="utf-8")
            return {"bboxes_json": payload["bboxes_json_out"], "total_frames": 250}
        if stage_label == "tbdub_student":
            Path(payload["raw_video_out"]).write_bytes(b"tbdub-raw")
            return {"raw_video": payload["raw_video_out"], "spans_rendered": len(payload["slot_jobs"]), "peak_vram_gib": 15.01}
        raise AssertionError(f"Unexpected worker stage: {stage_label}")

    def fake_remux(video_path, audio_path, output_mp4, **_kwargs):
        remux_calls.append({"video_path": video_path, "audio_path": audio_path})
        output_mp4.write_bytes(b"final-mp4")
        return output_mp4

    segs = [
        SpeechSegment(index=0, start=0.5, end=3.0, text="Hi", speaker_id="SPEAKER_00", speaker_slot="left"),
        SpeechSegment(index=1, start=4.0, end=7.0, text="Hello", speaker_id="SPEAKER_01", speaker_slot="right"),
    ]

    with (
        patch("app.pipeline.lipsync._normalize_video_to_25fps", side_effect=fake_norm),
        patch("app.pipeline.lipsync.run_in_venv", side_effect=fake_run_in_venv),
        patch("app.pipeline.lipsync.remux_high_quality_audio", side_effect=fake_remux),
    ):
        res = run_lipsync(
            source_video,
            mixed_wav,
            tmp_path / "multi",
            segments=segs,
            settings=settings,
            lipsync_audio_wav=dry_wav,
            multi_speaker=True,
            speaker_dry_tracks={"left": left_wav, "right": right_wav},
        )
        assert res.passes_run == 2
        assert res.peak_vram_gib == pytest.approx(15.01)
        assert [lbl for lbl, _ in worker_calls] == ["tbdub_preprocess", "tbdub_student"]
        assert worker_calls[0][1]["slots"] == ["left", "right"]
        slot_jobs = worker_calls[1][1]["slot_jobs"]
        assert [j["slot"] for j in slot_jobs] == ["left", "right"]
        assert Path(slot_jobs[0]["audio_wav"]) == left_wav
        assert Path(slot_jobs[1]["audio_wav"]) == right_wav
        assert remux_calls[0]["audio_path"] == mixed_wav


def test_commercial_safe_single_tbdub_stack_hygiene() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    assert not (repo_root / "cpp_engine").exists(), "Legacy cpp_engine directory must be removed"
    checked_files = [
        repo_root / "backend" / "app" / "config.py",
        repo_root / "backend" / "app" / "schemas.py",
        repo_root / "backend" / "app" / "main.py",
        repo_root / "backend" / "app" / "pipeline" / "stems.py",
        repo_root / "backend" / "app" / "pipeline" / "director.py",
        repo_root / "backend" / "app" / "pipeline" / "voice.py",
        repo_root / "backend" / "app" / "pipeline" / "lipsync.py",
        repo_root / "backend" / "app" / "pipeline" / "runner.py",
        repo_root / "backend" / "scripts" / "setup_venvs.sh",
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
        "chatterbox",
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
