"""Unit and integration tests for zero-cost SRT/VTT subtitles, MP4 mov_text mux/burn, and small local translators."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.pipeline.audio_utils import (
    AlignedClip,
    normalize_iso639_2,
    remux_high_quality_audio,
    run_ffmpeg,
)
from app.pipeline.subtitles import (
    build_subtitle_cues,
    format_srt_timestamp,
    format_vtt_timestamp,
    generate_subtitle_files,
    render_srt,
    render_vtt,
    wrap_subtitle_text,
)
from app.pipeline.translate import (
    LOCAL_TRANSLATOR_MODELS,
    parse_llm_translation_json,
    resolve_local_translator_model,
)
from app.schemas import DubbingOptions, PipelineOptions, SpeechSegment


def _ffprobe_json(media_path: Path) -> dict:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            str(media_path),
        ],
        text=True,
    )
    return json.loads(out)


def _make_sample_video_and_audio(tmp_path: Path) -> tuple[Path, Path]:
    video = tmp_path / "sample_video.mp4"
    audio = tmp_path / "sample_audio.wav"
    run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "color=c=0x0f172a:s=320x240:d=2.4",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(video),
        ]
    )
    run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2.4:sample_rate=44100",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(audio),
        ]
    )
    return video, audio


def test_srt_and_vtt_timestamp_formatting() -> None:
    assert format_srt_timestamp(0.0) == "00:00:00,000"
    assert format_vtt_timestamp(0.0) == "00:00:00.000"
    assert format_srt_timestamp(1.25) == "00:00:01,250"
    assert format_vtt_timestamp(1.25) == "00:00:01.250"
    assert format_srt_timestamp(3661.5) == "01:01:01,500"
    assert format_vtt_timestamp(3661.5) == "01:01:01.500"
    # Millisecond rollover must never emit ,1000 or .1000
    assert format_srt_timestamp(59.9999) == "00:01:00,000"
    assert format_vtt_timestamp(59.9999) == "00:01:00.000"
    # Negative values clamp cleanly to 0
    assert format_srt_timestamp(-2.5) == "00:00:00,000"
    assert format_vtt_timestamp(-2.5) == "00:00:00.000"


def test_wrap_subtitle_text_broadcast_grade() -> None:
    short = wrap_subtitle_text("Welcome to DubSync Studio.")
    assert short == "Welcome to DubSync Studio."
    assert "\n" not in short

    medium = wrap_subtitle_text(
        "Zero accent bleed with natural room tone and 512x512 lip-sync.",
        max_chars_per_line=42,
        max_lines=2,
    )
    lines = medium.splitlines()
    assert len(lines) == 2
    assert all(len(line) <= 42 for line in lines)
    assert " ".join(lines) == "Zero accent bleed with natural room tone and 512x512 lip-sync."


def test_oversized_clause_splits_into_proportional_broadcast_cues() -> None:
    long_text = (
        "This is a very long spoken paragraph that exceeds eighty four characters "
        "so the broadcast caption engine splits it cleanly into timed two-line cues."
    )
    seg = SpeechSegment(index=0, start=1.0, end=7.0, text=long_text, translated_text=long_text)
    cues = build_subtitle_cues([seg], use_translated=True, max_chars_per_line=42, max_lines=2)
    assert len(cues) >= 2
    assert cues[0].start_s == pytest.approx(1.0)
    assert cues[-1].end_s == pytest.approx(7.0)
    for cue in cues:
        lines = cue.text.splitlines()
        assert len(lines) <= 2
        assert all(len(line) <= 42 for line in lines)


def test_generate_subtitle_files_uses_stage4_target_and_stage2_source_timestamps(tmp_path: Path) -> None:
    segments = [
        SpeechSegment(
            index=0,
            start=0.20,
            end=1.40,
            text="Welcome to DubSync Studio.",
            translated_text="Bienvenido a DubSync Studio.",
        ),
        SpeechSegment(
            index=1,
            start=1.90,
            end=4.10,
            text="Zero accent bleed with natural room tone and crisp lip-sync.",
            translated_text="Cero acento extranjero, ambiente natural y labios sincronizados.",
        ),
    ]
    # Stage 4 placed target audio with slightly adjusted placed ends
    aligned_clips = [
        AlignedClip(index=0, start_s=0.20, end_s=1.55, audio_path=tmp_path / "c0.wav"),
        AlignedClip(index=1, start_s=1.90, end_s=4.35, audio_path=tmp_path / "c1.wav"),
    ]

    artifacts = generate_subtitle_files(segments, tmp_path, aligned_clips=aligned_clips)
    assert artifacts.target_srt.name == "subtitles_target.srt"
    assert artifacts.target_vtt.name == "subtitles_target.vtt"
    assert artifacts.source_srt.name == "subtitles_source.srt"
    assert artifacts.source_vtt.name == "subtitles_source.vtt"

    target_srt = artifacts.target_srt.read_text(encoding="utf-8")
    target_vtt = artifacts.target_vtt.read_text(encoding="utf-8")
    source_srt = artifacts.source_srt.read_text(encoding="utf-8")
    source_vtt = artifacts.source_vtt.read_text(encoding="utf-8")

    # Target tracks use Stage 4 placed timestamps (00:00:01,550 and 00:00:04,350)
    assert "00:00:00,200 --> 00:00:01,550" in target_srt
    assert "00:00:01,900 --> 00:00:04,350" in target_srt
    assert "Bienvenido a DubSync Studio." in target_srt

    assert target_vtt.startswith("WEBVTT\n\n")
    assert "00:00:00.200 --> 00:00:01.550" in target_vtt
    assert "00:00:01.900 --> 00:00:04.350" in target_vtt

    # Source tracks preserve original Stage 2 timestamps (00:00:01,400 and 00:00:04,100)
    assert "00:00:00,200 --> 00:00:01,400" in source_srt
    assert "00:00:01,900 --> 00:00:04,100" in source_srt
    assert "Welcome to DubSync Studio." in source_srt

    assert source_vtt.startswith("WEBVTT\n\n")
    assert "00:00:00.200 --> 00:00:01.400" in source_vtt


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed",
)
def test_remux_soft_mux_mov_text_and_burn_in_with_ffprobe(tmp_path: Path) -> None:
    video, audio = _make_sample_video_and_audio(tmp_path)
    srt_path = tmp_path / "subtitles_target.srt"
    cues = build_subtitle_cues(
        [
            SpeechSegment(
                index=0,
                start=0.2,
                end=1.4,
                text="Hello world.",
                translated_text="Hola mundo desde DubSync Studio.",
            )
        ],
        use_translated=True,
    )
    srt_path.write_text(render_srt(cues), encoding="utf-8")
    assert render_vtt(cues).startswith("WEBVTT\n\n")

    # 1. Default soft-mux: selectable mov_text stream with zero video re-encoding
    soft_mp4 = tmp_path / "soft_mux.mp4"
    remux_high_quality_audio(
        video,
        audio,
        soft_mp4,
        subtitle_srt=srt_path,
        burn_subtitles=False,
        subtitle_lang="es",
    )
    assert soft_mp4.exists()
    probe = _ffprobe_json(soft_mp4)
    assert float(probe["format"]["duration"]) == pytest.approx(2.4, abs=0.2)

    sub_streams = [s for s in probe["streams"] if s["codec_type"] == "subtitle"]
    assert len(sub_streams) == 1
    assert sub_streams[0]["codec_name"] == "mov_text"
    assert sub_streams[0].get("tags", {}).get("language") == "spa"

    audio_streams = [s for s in probe["streams"] if s["codec_type"] == "audio"]
    assert len(audio_streams) == 1
    assert audio_streams[0]["codec_name"] == "aac"
    assert int(audio_streams[0]["sample_rate"]) == 44100
    assert int(audio_streams[0]["channels"]) == 2

    # 2. Burn-in captions: styled subtitles burned cleanly via FFmpeg subtitles filter
    burn_mp4 = tmp_path / "burn_in.mp4"
    remux_high_quality_audio(
        video,
        audio,
        burn_mp4,
        subtitle_srt=srt_path,
        burn_subtitles=True,
        subtitle_lang="es",
    )
    assert burn_mp4.exists()
    burn_probe = _ffprobe_json(burn_mp4)
    assert float(burn_probe["format"]["duration"]) == pytest.approx(2.4, abs=0.2)
    assert [s["codec_type"] for s in burn_probe["streams"]] == ["video", "audio"]


def test_small_local_translator_models_and_options_defaults() -> None:
    assert DubbingOptions is PipelineOptions
    opts = DubbingOptions()
    assert opts.translator == "local_qwen3_4b"
    assert opts.stem_model == "bs_roformer"
    assert opts.stem_separator == "bs_roformer"
    assert opts.voice_strategy == "bootstrap_cbvc_qwen3_icl"
    assert opts.enable_subtitles is True
    assert opts.burn_subtitles is False

    # Legacy translation_provider & stem_model names migrate seamlessly
    migrated = DubbingOptions.model_validate(
        {"translation_provider": "local_qwen25", "stem_model": "mel_band_roformer_ep3005"}
    )
    assert migrated.translator == "local_qwen3_4b"
    assert migrated.stem_model == "mel_roformer"
    migrated_override = DubbingOptions.model_validate(
        {"translation_provider": "override_only", "stem_separator": "bs_roformer_ep317"}
    )
    assert migrated_override.translator == "segments_override"
    assert migrated_override.stem_model == "bs_roformer"

    assert LOCAL_TRANSLATOR_MODELS["local_qwen3_1_7b"] == "Qwen/Qwen3-1.7B"
    assert LOCAL_TRANSLATOR_MODELS["local_qwen3_4b"] == "Qwen/Qwen3-4B-Instruct-2507"
    assert LOCAL_TRANSLATOR_MODELS["local_hy_mt_1_8b"] == "tencent/HY-MT1.5-1.8B"
    assert resolve_local_translator_model("local_qwen3_1_7b") == "Qwen/Qwen3-1.7B"
    assert resolve_local_translator_model("local_qwen3_4b") == "Qwen/Qwen3-4B-Instruct-2507"
    assert resolve_local_translator_model("local_hy_mt_1_8b") == "tencent/HY-MT1.5-1.8B"

    # Non-thinking defense-in-depth strips accidental <think> blocks
    raw = '<think>internal reasoning</think>\n{"segments": [{"index": 0, "translated_text": "Hola."}]}'
    assert parse_llm_translation_json(raw, expected_count=1) == {0: "Hola."}

    assert normalize_iso639_2("es") == "spa"
    assert normalize_iso639_2("en") == "eng"
    assert normalize_iso639_2("fr-FR") == "fra"
    assert normalize_iso639_2("jpn") == "jpn"


def test_api_defaults_and_subtitle_artifact_downloads(tmp_path: Path) -> None:
    settings = Settings(
        DUBSYNC_DATA_DIR=tmp_path / "jobs",
        DUBSYNC_CACHE_DIR=tmp_path / "cache",
        DUBSYNC_VENV_ROOT=tmp_path / "venvs",
        DUBSYNC_MOCK_PIPELINE=True,
    )
    app = create_app(settings)

    with TestClient(app) as client:
        # Verify /api/config/defaults exposes small translator presets & subtitle defaults
        defaults_resp = client.get("/api/config/defaults")
        assert defaults_resp.status_code == 200
        defaults = defaults_resp.json()
        assert defaults["default_options"]["translator"] == "local_qwen3_4b"
        assert defaults["default_options"]["stem_model"] == "bs_roformer"
        assert defaults["default_options"]["voice_strategy"] == "bootstrap_cbvc_qwen3_icl"
        assert defaults["default_options"]["enable_subtitles"] is True
        assert defaults["default_options"]["burn_subtitles"] is False
        assert defaults["subtitles"]["enable_subtitles"] is True
        assert defaults["subtitles"]["burn_subtitles"] is False

        translator_by_id = {t["id"]: t for t in defaults["translators"]}
        assert set(translator_by_id.keys()) == {
            "local_qwen3_1_7b",
            "local_qwen3_4b",
            "local_hy_mt_1_8b",
            "openai_compatible",
            "segments_override",
        }
        assert translator_by_id["local_qwen3_1_7b"]["model_id"] == "Qwen/Qwen3-1.7B"
        assert translator_by_id["local_qwen3_1_7b"]["license"] == "Apache 2.0"
        assert translator_by_id["local_qwen3_4b"]["model_id"] == "Qwen/Qwen3-4B-Instruct-2507"
        assert translator_by_id["local_hy_mt_1_8b"]["model_id"] == "tencent/HY-MT1.5-1.8B"
        assert "Tencent HY Community License" in translator_by_id["local_hy_mt_1_8b"]["license"]

        # Submit a mock job and verify all 4 subtitle artifacts are downloadable with proper MIME types
        sample_mp4 = tmp_path / "clip.mp4"
        if shutil.which("ffmpeg"):
            run_ffmpeg(
                [
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=0x1e293b:s=320x240:d=1.5",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:duration=1.5:sample_rate=44100",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-shortest",
                    str(sample_mp4),
                ]
            )
            payload = sample_mp4.read_bytes()
        else:
            payload = b"\x00\x00\x00\x18ftypmp42" + (b"\x00" * 2048)

        create_resp = client.post(
            "/api/jobs",
            files={"file": ("clip.mp4", payload, "video/mp4")},
            data={
                "options": json.dumps(
                    {
                        "source_lang": "en",
                        "target_lang": "es",
                        "translator": "local_qwen3_1_7b",
                        "enable_subtitles": True,
                        "burn_subtitles": False,
                    }
                )
            },
        )
        assert create_resp.status_code == 201
        job_id = create_resp.json()["id"]

        deadline = time.time() + 15.0
        job = create_resp.json()
        while time.time() < deadline:
            job = client.get(f"/api/jobs/{job_id}").json()
            if job["status"] in ("completed", "failed"):
                break
            time.sleep(0.1)

        assert job["status"] == "completed", f"Job failed: {job.get('error')}"
        for name in (
            "subtitles_target.srt",
            "subtitles_target.vtt",
            "subtitles_source.srt",
            "subtitles_source.vtt",
        ):
            assert name in job["artifacts"]

        t_srt = client.get(f"/api/jobs/{job_id}/artifacts/subtitles_target.srt")
        assert t_srt.status_code == 200
        assert "application/x-subrip" in t_srt.headers["content-type"]
        assert "-->" in t_srt.text
        assert "Bienvenido a DubSync Studio." in t_srt.text

        t_vtt = client.get(f"/api/jobs/{job_id}/artifacts/subtitles_target.vtt")
        assert t_vtt.status_code == 200
        assert "text/vtt" in t_vtt.headers["content-type"]
        assert t_vtt.text.startswith("WEBVTT\n\n")
        assert "Bienvenido a DubSync Studio." in t_vtt.text

        s_srt = client.get(f"/api/jobs/{job_id}/artifacts/subtitles_source.srt")
        assert s_srt.status_code == 200
        assert "application/x-subrip" in s_srt.headers["content-type"]
        assert "Welcome to DubSync Studio." in s_srt.text

        s_vtt = client.get(f"/api/jobs/{job_id}/artifacts/subtitles_source.vtt")
        assert s_vtt.status_code == 200
        assert "text/vtt" in s_vtt.headers["content-type"]
        assert s_vtt.text.startswith("WEBVTT\n\n")
        assert "Welcome to DubSync Studio." in s_vtt.text

        if shutil.which("ffprobe") and shutil.which("ffmpeg"):
            final_mp4 = tmp_path / "jobs" / job_id / "final_dubbed.mp4"
            probe = _ffprobe_json(final_mp4)
            sub_streams = [s for s in probe["streams"] if s["codec_type"] == "subtitle"]
            assert len(sub_streams) == 1
            assert sub_streams[0]["codec_name"] == "mov_text"
            assert sub_streams[0].get("tags", {}).get("language") == "spa"
