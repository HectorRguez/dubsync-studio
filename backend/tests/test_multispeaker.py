"""Unit tests for multi-speaker scaffold, per-speaker audio isolation, accent guidance, and defaults."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from unittest.mock import patch

import pytest

from app.config import Settings
from app.pipeline.audio_utils import AlignedClip, probe_media_duration, run_ffmpeg
from app.pipeline.lipsync import run_lipsync
from app.pipeline.multispeaker import (
    DiarizationTurn,
    FaceTrack,
    FaceTrackAssociation,
    SpeakerProfile,
    assign_speakers_from_diarization,
    associate_speakers_to_face_tracks,
    build_speaker_audio_mask_intervals,
    build_speaker_profiles,
    detect_overlapping_intervals,
    group_segments_by_speaker,
    isolate_speaker_audio_track,
    select_solo_reference_window,
)
from app.pipeline.stems import STEM_MODEL_CHECKPOINTS
from app.pipeline.translate import build_translation_prompts
from app.pipeline.voice import build_voice_design_instruction
from app.schemas import DubbingOptions, PipelineOptions, SpeechSegment


def test_recommended_defaults_and_accent_guidance_fields() -> None:
    opts = PipelineOptions()
    assert DubbingOptions is PipelineOptions
    assert opts.stem_model == "bs_roformer"
    assert opts.stem_separator == "bs_roformer"
    assert opts.translator == "local_qwen3_4b"
    assert opts.voice_strategy == "bootstrap_cbvc_qwen3_icl"
    assert opts.accent == "Spain (Castilian Madrid)"
    assert opts.accent_style_prompt == ""
    assert opts.dialect_anchor_path is None
    assert opts.multi_speaker is False

    # Stem checkpoint resolution supports both canonical and legacy IDs
    assert STEM_MODEL_CHECKPOINTS["bs_roformer"] == "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
    assert STEM_MODEL_CHECKPOINTS["mel_roformer"] == "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt"

    # SpeechSegment defaults to SPEAKER_00
    seg = SpeechSegment(index=0, start=0.0, end=1.5, text="Hello")
    assert seg.speaker_id == "SPEAKER_00"


def test_accent_style_prompt_wired_into_translation_and_voice_design() -> None:
    segments = [
        SpeechSegment(index=0, start=0.2, end=2.0, text="Hey guys, let's dive right in!", speaker_id="SPEAKER_00")
    ]
    guidance = "Warm Madrid broadcaster, natural Castilian vosotros idioms, upbeat cadence"

    sys_prompt, user_prompt = build_translation_prompts(
        segments,
        source_lang="en",
        target_lang="es",
        accent="Spain (Castilian Madrid)",
        accent_style_prompt=guidance,
    )
    assert guidance in sys_prompt
    parsed_user = json.loads(user_prompt)
    assert parsed_user["accent_style_prompt"] == guidance
    assert parsed_user["segments"][0]["speaker_id"] == "SPEAKER_00"

    vd_instruct = build_voice_design_instruction(
        "Spain (Castilian Madrid)",
        gender_hint="male",
        accent_style_prompt=guidance,
    )
    assert "Spain (Castilian Madrid)" in vd_instruct
    assert "adult male speaker" in vd_instruct
    assert guidance in vd_instruct


def test_multispeaker_segment_grouping_and_solo_reference_selection() -> None:
    segments = [
        SpeechSegment(index=0, start=0.0, end=3.0, text="First speaker starts.", speaker_id="SPEAKER_00"),
        # Crosstalk overlap from 2.2s to 3.0s
        SpeechSegment(index=1, start=2.2, end=4.0, text="Second speaker interrupts.", speaker_id="SPEAKER_01"),
        # Clean solo window for SPEAKER_01 from 5.0s to 10.5s
        SpeechSegment(index=2, start=5.0, end=10.5, text="Now speaker one talks solo cleanly.", speaker_id="SPEAKER_01"),
        SpeechSegment(index=3, start=11.0, end=14.5, text="Speaker zero replies.", speaker_id="SPEAKER_00"),
    ]

    grouped = group_segments_by_speaker(segments)
    assert set(grouped.keys()) == {"SPEAKER_00", "SPEAKER_01"}
    assert [s.index for s in grouped["SPEAKER_00"]] == [0, 3]
    assert [s.index for s in grouped["SPEAKER_01"]] == [1, 2]

    overlaps = detect_overlapping_intervals(segments)
    assert overlaps == [(2.2, 3.0)]

    # SPEAKER_00's cleanest longest solo window is [11.0, 14.5] (3.5s) vs [0.0, 2.2] (2.2s)
    solo_0 = select_solo_reference_window("SPEAKER_00", segments, target_duration_s=6.0)
    assert solo_0 == (11.0, 14.5)

    # SPEAKER_01's cleanest longest solo window is [5.0, 10.5] (5.5s, zero overlap!)
    solo_1 = select_solo_reference_window("SPEAKER_01", segments, target_duration_s=6.0)
    assert solo_1 == (5.0, 10.5)

    profiles = build_speaker_profiles(segments)
    assert isinstance(profiles["SPEAKER_00"], SpeakerProfile)
    assert profiles["SPEAKER_00"].segment_indices == [0, 3]
    assert profiles["SPEAKER_00"].total_speech_s == pytest.approx(6.5)
    assert profiles["SPEAKER_00"].solo_reference_window == (11.0, 14.5)
    assert profiles["SPEAKER_01"].solo_reference_window == (5.0, 10.5)


def test_assign_speakers_from_diarization_and_face_track_association() -> None:
    segments = [
        SpeechSegment(index=0, start=0.5, end=2.5, text="Hello there."),
        SpeechSegment(index=1, start=3.0, end=5.5, text="Nice to meet you."),
    ]
    turns = [
        DiarizationTurn(start_s=0.0, end_s=2.8, speaker_id="SPEAKER_00"),
        DiarizationTurn(start_s=2.9, end_s=6.0, speaker_id="SPEAKER_01"),
    ]
    diarized = assign_speakers_from_diarization(segments, turns)
    assert [s.speaker_id for s in diarized] == ["SPEAKER_00", "SPEAKER_01"]

    face_tracks = [
        FaceTrack(
            track_id="face_left",
            start_s=0.0,
            end_s=6.0,
            bbox_xyxy=(50.0, 60.0, 250.0, 260.0),
            asd_scores_by_speaker={"SPEAKER_00": 0.92, "SPEAKER_01": 0.08},
        ),
        FaceTrack(
            track_id="face_right",
            start_s=0.0,
            end_s=6.0,
            bbox_xyxy=(400.0, 60.0, 600.0, 260.0),
            asd_scores_by_speaker={"SPEAKER_00": 0.05, "SPEAKER_01": 0.95},
        ),
    ]
    associations = associate_speakers_to_face_tracks(face_tracks, diarized)
    assert len(associations) == 2
    assert isinstance(associations[0], FaceTrackAssociation)
    by_track = {a.track_id: a for a in associations}
    assert by_track["face_left"].speaker_id == "SPEAKER_00"
    assert by_track["face_right"].speaker_id == "SPEAKER_01"


def test_per_speaker_solo_audio_mask_generation() -> None:
    segments = [
        SpeechSegment(
            index=0,
            start=0.5,
            end=1.8,
            placed_start=0.5,
            placed_end=1.85,
            text="Line A1",
            speaker_id="SPEAKER_00",
        ),
        SpeechSegment(
            index=1,
            start=1.9,
            end=3.0,
            placed_start=1.9,
            placed_end=3.05,
            text="Line A2",
            speaker_id="SPEAKER_00",
        ),
        SpeechSegment(
            index=2,
            start=3.5,
            end=5.0,
            placed_start=3.5,
            placed_end=4.95,
            text="Line B1",
            speaker_id="SPEAKER_01",
        ),
    ]

    # Adjacent padded SPEAKER_00 windows [0.46, 1.89] and [1.86, 3.09] merge cleanly
    mask_0 = build_speaker_audio_mask_intervals("SPEAKER_00", segments, total_duration_s=5.5, pad_s=0.04)
    assert mask_0 == [(0.46, 3.09)]

    # SPEAKER_01 mask excludes SPEAKER_00 completely
    mask_1 = build_speaker_audio_mask_intervals("SPEAKER_01", segments, total_duration_s=5.5, pad_s=0.04)
    assert mask_1 == [(3.46, 4.99)]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_isolate_speaker_audio_track_produces_per_speaker_dry_wav(tmp_path: Path) -> None:
    clip_a = tmp_path / "clip_a.wav"
    clip_b = tmp_path / "clip_b.wav"
    for p, freq in ((clip_a, 440), (clip_b, 660)):
        run_ffmpeg(
            [
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency={freq}:duration=0.6:sample_rate=44100",
                "-ac",
                "2",
                "-c:a",
                "pcm_s16le",
                str(p),
            ]
        )

    segments = [
        SpeechSegment(index=0, start=0.2, end=0.8, text="Hi", speaker_id="SPEAKER_00"),
        SpeechSegment(index=1, start=1.2, end=1.8, text="Hello", speaker_id="SPEAKER_01"),
    ]
    clips = [
        AlignedClip(index=0, start_s=0.2, end_s=0.8, audio_path=clip_a),
        AlignedClip(index=1, start_s=1.2, end_s=1.8, audio_path=clip_b),
    ]

    out_spk0 = tmp_path / "speaker_00_dry.wav"
    isolate_speaker_audio_track(
        "SPEAKER_00",
        clips,
        segments,
        total_duration_s=2.2,
        output_wav=out_spk0,
    )
    assert out_spk0.exists()
    assert probe_media_duration(out_spk0) == pytest.approx(2.2, abs=0.15)


def test_lipsync_drives_with_dry_vocals_and_remuxes_full_mixed_audio(tmp_path: Path) -> None:
    source_video = tmp_path / "source.mp4"
    source_video.write_bytes(b"video")
    dry_wav = tmp_path / "dubbed_vocals_dry.wav"
    dry_wav.write_bytes(b"dry-vocals")
    mixed_wav = tmp_path / "dubbed_audio.wav"
    mixed_wav.write_bytes(b"mixed-audio")

    ls_repo = tmp_path / "LatentSync"
    (ls_repo / "scripts").mkdir(parents=True)
    (ls_repo / "scripts" / "inference.py").write_text(
        "is_fp16 = torch.cuda.get_device_capability()[0] >= 7\n",
        encoding="utf-8",
    )

    settings = Settings(
        DUBSYNC_DATA_DIR=tmp_path / "jobs",
        DUBSYNC_CACHE_DIR=tmp_path / "cache",
        DUBSYNC_VENV_ROOT=tmp_path / "venvs",
        LATENTSYNC_REPO_DIR=ls_repo,
    )

    captured_worker_cfg: dict = {}
    captured_remux_args: dict = {}

    def fake_run_in_venv(_py, _script, payload, **_kwargs):
        captured_worker_cfg.update(payload)
        Path(payload["raw_out"]).parent.mkdir(parents=True, exist_ok=True)
        Path(payload["raw_out"]).write_bytes(b"synced-video")
        return {"raw_video": payload["raw_out"]}

    def fake_remux(video_path, audio_path, output_mp4, **_kwargs):
        captured_remux_args["video_path"] = video_path
        captured_remux_args["audio_path"] = audio_path
        captured_remux_args["output_mp4"] = output_mp4
        output_mp4.write_bytes(b"final-mp4")
        return output_mp4

    with (
        patch("app.pipeline.lipsync.run_in_venv", side_effect=fake_run_in_venv),
        patch("app.pipeline.lipsync.remux_high_quality_audio", side_effect=fake_remux),
    ):
        res = run_lipsync(
            source_video,
            mixed_wav,
            tmp_path,
            lipsync_engine="latentsync_v16",
            inference_steps=20,
            guidance_scale=1.5,
            face_sr="none",
            settings=settings,
            lipsync_audio_wav=dry_wav,
        )

    assert res.final_video_mp4.exists()
    # LatentSync MUST be driven by DRY vocals, NOT the mixed audio with Music+SFX
    assert Path(captured_worker_cfg["audio_in"]) == dry_wav
    # Final remux MUST use the full mixed audio (dubbed vocals + preserved BS-RoFormer Music+SFX)
    assert captured_remux_args["audio_path"] == mixed_wav


def test_bootstrap_cbvc_qwen3_icl_path_caching_and_dialect_anchor(tmp_path: Path) -> None:
    from app.pipeline.voice import run_voice_synthesis

    vocals = tmp_path / "vocals_stem.wav"
    bg = tmp_path / "bg_stem.wav"
    vocals.write_bytes(b"vocals-bytes")
    bg.write_bytes(b"bg-bytes")

    settings = Settings(
        DUBSYNC_DATA_DIR=tmp_path / "jobs",
        DUBSYNC_CACHE_DIR=tmp_path / "cache",
        DUBSYNC_VENV_ROOT=tmp_path / "venvs",
    )
    segments = [
        SpeechSegment(
            index=0,
            start=0.2,
            end=1.8,
            text="Hello world.",
            translated_text="Hola mundo.",
        )
    ]

    stage_calls: list[tuple[str, dict]] = []

    def fake_extract(_v, _s, out_wav, **_kw):
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        out_wav.write_bytes(b"speaker-ref")
        return out_wav

    def fake_run_in_venv(venv_py, _script, payload, *, stage_label="", **_kw):
        stage_calls.append((stage_label, payload))
        if stage_label == "qtts_bootstrap":
            assert venv_py == settings.venv_python("qtts")
            for item in payload["items"]:
                Path(item["output_wav"]).parent.mkdir(parents=True, exist_ok=True)
                Path(item["output_wav"]).write_bytes(b"native-5s")
        elif stage_label == "cbvc_bootstrap":
            assert venv_py == settings.venv_python("cbvc")
            for item in payload["items"]:
                Path(item["output_wav"]).parent.mkdir(parents=True, exist_ok=True)
                Path(item["output_wav"]).write_bytes(b"cbvc-converted-5s")
        elif stage_label == "qtts_icl":
            assert venv_py == settings.venv_python("qtts")
            for item in payload["items"]:
                Path(item["output_wav"]).parent.mkdir(parents=True, exist_ok=True)
                Path(item["output_wav"]).write_bytes(b"icl-seg")
        return {"outputs": []}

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
        patch("app.pipeline.voice.extract_clean_reference_clip", side_effect=fake_extract),
        patch("app.pipeline.voice.run_in_venv", side_effect=fake_run_in_venv),
        patch("app.pipeline.voice.fit_segment_to_window", side_effect=fake_fit),
        patch("app.pipeline.voice.probe_media_duration", return_value=2.0),
        patch("app.pipeline.voice.assemble_timeline_and_mix", side_effect=fake_assemble),
    ):
        # First run: VoiceDesign -> ChatterboxVC (cbvc venv) -> Qwen3 ICL
        job1 = tmp_path / "job1"
        res1 = run_voice_synthesis(
            segments,
            vocals,
            bg,
            job1,
            target_lang="es",
            accent="Spain (Castilian Madrid)",
            accent_style_prompt="Warm Madrid broadcaster",
            voice_strategy="bootstrap_cbvc_qwen3_icl",
            mix_room_tone=True,
            target_lufs=-16.0,
            speaker_gender_hint="male",
            total_duration_s=2.0,
            settings=settings,
        )
        assert res1.prompt_cache_hit is False
        assert res1.dubbed_vocals_dry_wav.exists()
        assert res1.dubbed_audio_wav.exists()
        assert [lbl for lbl, _ in stage_calls] == ["qtts_bootstrap", "cbvc_bootstrap", "qtts_icl"]
        assert "Warm Madrid broadcaster" in stage_calls[0][1]["instruct"]
        assert stage_calls[2][1]["x_vector_only_mode"] is False

        # Second run: Cache HIT skips VoiceDesign and ChatterboxVC
        stage_calls.clear()
        job2 = tmp_path / "job2"
        res2 = run_voice_synthesis(
            segments,
            vocals,
            bg,
            job2,
            target_lang="es",
            accent="Spain (Castilian Madrid)",
            accent_style_prompt="Warm Madrid broadcaster",
            voice_strategy="bootstrap_cbvc_qwen3_icl",
            mix_room_tone=True,
            target_lufs=-16.0,
            speaker_gender_hint="male",
            total_duration_s=2.0,
            settings=settings,
        )
        assert res2.prompt_cache_hit is True
        assert [lbl for lbl, _ in stage_calls] == ["qtts_icl"]

        # Third run with user-supplied dialect_anchor_path: skips VoiceDesign, runs cbvc + ICL
        stage_calls.clear()
        custom_anchor = tmp_path / "native_human_anchor.wav"
        custom_anchor.write_bytes(b"real-human-madrid-5s")
        job3 = tmp_path / "job3"
        res3 = run_voice_synthesis(
            segments,
            vocals,
            bg,
            job3,
            target_lang="es",
            accent="Spain (Castilian Madrid)",
            dialect_anchor_path=str(custom_anchor),
            voice_strategy="bootstrap_cbvc_qwen3_icl",
            mix_room_tone=True,
            target_lufs=-16.0,
            speaker_gender_hint="auto",
            total_duration_s=2.0,
            settings=settings,
        )
        assert res3.prompt_cache_hit is False
        assert [lbl for lbl, _ in stage_calls] == ["cbvc_bootstrap", "qtts_icl"]
        assert stage_calls[1][1]["x_vector_only_mode"] is True

