"""Unit tests for Gemma 4 Director, WavLM-SV clustering, per-speaker VoiceDesign->ChatterboxVC->ICL,
2-pass multi-speaker LatentSync, and commercial-safe stack hygiene."""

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
    cluster_speaker_embeddings_cosine,
    detect_overlapping_intervals,
    group_segments_by_speaker,
    isolate_speaker_audio_track,
    select_solo_reference_window,
)
from app.pipeline.stems import BS_ROFORMER_CHECKPOINT
from app.pipeline.translate import (
    GEMMA4_MODEL_ID,
    build_director_prompts,
    parse_director_json,
)
from app.pipeline.voice import build_voice_design_instruction, run_voice_synthesis
from app.schemas import DubbingOptions, PipelineOptions, SpeechSegment


def test_single_commercial_safe_stack_defaults() -> None:
    opts = PipelineOptions()
    assert DubbingOptions is PipelineOptions
    assert opts.accent == "Spain (Castilian Madrid)"
    assert opts.accent_style_prompt == ""
    assert opts.dialect_anchor_path is None
    assert opts.multi_speaker is False
    assert opts.inference_steps == 20
    assert opts.enable_subtitles is True
    assert opts.burn_subtitles is False

    assert BS_ROFORMER_CHECKPOINT == "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
    assert GEMMA4_MODEL_ID == "google/gemma-4-E4B-it"

    seg = SpeechSegment(index=0, start=0.0, end=1.5, text="Hello")
    assert seg.speaker_id == "SPEAKER_00"
    assert seg.speaker_slot == "auto"


def test_wavlm_cosine_clustering_separates_two_speakers_and_collapses_solo() -> None:
    # Two distinct clusters (orthogonal directions)
    two_speaker_embs = [
        [1.0, 0.05, 0.0],
        [0.02, 0.98, 0.0],
        [0.97, 0.08, 0.0],
        [0.0, 1.0, 0.04],
    ]
    labels = cluster_speaker_embeddings_cosine(two_speaker_embs, num_speakers=2)
    assert labels == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_00", "SPEAKER_01"]

    # Tight solo speaker embeddings should NOT false-split
    solo_embs = [
        [1.0, 0.05, 0.01],
        [0.99, 0.07, 0.02],
        [0.98, 0.04, 0.01],
    ]
    assert cluster_speaker_embeddings_cosine(solo_embs, num_speakers=2) == [
        "SPEAKER_00",
        "SPEAKER_00",
        "SPEAKER_00",
    ]


def test_gemma4_director_prompts_and_multimodal_json_parsing() -> None:
    segments = [
        SpeechSegment(
            index=0,
            start=0.2,
            end=2.0,
            text="Hey guys, welcome back to the show!",
            speaker_id="SPEAKER_00",
            speaker_slot="left",
        ),
        SpeechSegment(
            index=1,
            start=2.4,
            end=4.5,
            text="Thanks for having me, excited to talk AI.",
            speaker_id="SPEAKER_01",
            speaker_slot="right",
        ),
    ]
    guidance = "Warm Madrid podcast hosts, natural Castilian idioms"

    sys_prompt, user_prompt = build_director_prompts(
        segments,
        source_lang="en",
        target_lang="es",
        accent="Spain (Castilian Madrid)",
        accent_style_prompt=guidance,
        multi_speaker=True,
    )
    assert "[LEFT]/[RIGHT]" in sys_prompt
    assert guidance in sys_prompt
    parsed_user = json.loads(user_prompt)
    assert parsed_user["multi_speaker"] is True
    assert parsed_user["accent_style_prompt"] == guidance

    raw_response = """<thought>Verifying left and right podcast speakers from frames and audio.</thought>
    ```json
    {
      "speaker_casting": {
        "SPEAKER_00": "Warm adult male Madrid host, baritone, relaxed studio podcast energy.",
        "SPEAKER_01": "Bright adult female Madrid guest, clear articulate conversational tone."
      },
      "segments": [
        {
          "index": 0,
          "speaker_id": "SPEAKER_00",
          "speaker_slot": "left",
          "translated_text": "¡Hola a todos, bienvenidos de nuevo!"
        },
        {
          "index": 1,
          "speaker_id": "SPEAKER_01",
          "speaker_slot": "right",
          "translated_text": "Gracias por invitarme, qué ganas de hablar de IA."
        }
      ]
    }
    ```"""
    directed, casting = parse_director_json(raw_response, segments, multi_speaker=True)
    assert len(directed) == 2
    assert directed[0].speaker_slot == "left"
    assert directed[1].speaker_slot == "right"
    assert directed[0].translated_text == "¡Hola a todos, bienvenidos de nuevo!"
    assert "baritone" in casting["SPEAKER_00"]
    assert "female" in casting["SPEAKER_01"]

    vd_instruct = build_voice_design_instruction(
        "Spain (Castilian Madrid)",
        accent_style_prompt=guidance,
        casting_instruction=casting["SPEAKER_00"],
    )
    assert "baritone" in vd_instruct
    assert "Spain (Castilian Madrid)" in vd_instruct
    assert guidance in vd_instruct


def test_multispeaker_segment_grouping_and_solo_reference_selection() -> None:
    segments = [
        SpeechSegment(index=0, start=0.0, end=3.0, text="First speaker starts.", speaker_id="SPEAKER_00", speaker_slot="left"),
        SpeechSegment(index=1, start=2.2, end=4.0, text="Second speaker interrupts.", speaker_id="SPEAKER_01", speaker_slot="right"),
        SpeechSegment(index=2, start=5.0, end=10.5, text="Now speaker one talks solo cleanly.", speaker_id="SPEAKER_01", speaker_slot="right"),
        SpeechSegment(index=3, start=11.0, end=14.5, text="Speaker zero replies.", speaker_id="SPEAKER_00", speaker_slot="left"),
    ]

    grouped = group_segments_by_speaker(segments)
    assert set(grouped.keys()) == {"SPEAKER_00", "SPEAKER_01"}
    assert [s.index for s in grouped["SPEAKER_00"]] == [0, 3]
    assert [s.index for s in grouped["SPEAKER_01"]] == [1, 2]

    assert detect_overlapping_intervals(segments) == [(2.2, 3.0)]
    assert select_solo_reference_window("SPEAKER_00", segments, target_duration_s=6.0) == (11.0, 14.5)
    assert select_solo_reference_window("SPEAKER_01", segments, target_duration_s=6.0) == (5.0, 10.5)

    profiles = build_speaker_profiles(segments, multi_speaker=True)
    assert isinstance(profiles["SPEAKER_00"], SpeakerProfile)
    assert profiles["SPEAKER_00"].speaker_slot == "left"
    assert profiles["SPEAKER_01"].speaker_slot == "right"
    assert profiles["SPEAKER_00"].total_speech_s == pytest.approx(6.5)


def test_assign_speakers_and_mediapipe_face_track_association() -> None:
    segments = [
        SpeechSegment(index=0, start=0.5, end=2.5, text="Hello there.", speaker_slot="left"),
        SpeechSegment(index=1, start=3.0, end=5.5, text="Nice to meet you.", speaker_slot="right"),
    ]
    turns = [
        DiarizationTurn(start_s=0.0, end_s=2.8, speaker_id="SPEAKER_00"),
        DiarizationTurn(start_s=2.9, end_s=6.0, speaker_id="SPEAKER_01"),
    ]
    diarized = assign_speakers_from_diarization(segments, turns)
    assert [s.speaker_id for s in diarized] == ["SPEAKER_00", "SPEAKER_01"]

    face_tracks = [
        FaceTrack(track_id="face_left", slot="left", start_s=0.0, end_s=6.0, bbox_xyxy=(50.0, 60.0, 250.0, 260.0)),
        FaceTrack(track_id="face_right", slot="right", start_s=0.0, end_s=6.0, bbox_xyxy=(400.0, 60.0, 600.0, 260.0)),
    ]
    associations = associate_speakers_to_face_tracks(face_tracks, diarized)
    assert len(associations) == 2
    assert isinstance(associations[0], FaceTrackAssociation)
    by_track = {a.track_id: a for a in associations}
    assert by_track["face_left"].speaker_id == "SPEAKER_00"
    assert by_track["face_right"].speaker_id == "SPEAKER_01"


def test_per_speaker_solo_audio_mask_generation() -> None:
    segments = [
        SpeechSegment(index=0, start=0.5, end=1.8, placed_start=0.5, placed_end=1.85, text="Line A1", speaker_id="SPEAKER_00"),
        SpeechSegment(index=1, start=1.9, end=3.0, placed_start=1.9, placed_end=3.05, text="Line A2", speaker_id="SPEAKER_00"),
        SpeechSegment(index=2, start=3.5, end=5.0, placed_start=3.5, placed_end=4.95, text="Line B1", speaker_id="SPEAKER_01"),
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


def test_lipsync_single_and_two_pass_multispeaker_chaining(tmp_path: Path) -> None:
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

    worker_calls: list[dict] = []
    remux_calls: list[dict] = []

    def fake_run_in_venv(_py, _script, payload, **_kwargs):
        worker_calls.append(dict(payload))
        Path(payload["raw_out"]).parent.mkdir(parents=True, exist_ok=True)
        Path(payload["raw_out"]).write_bytes(f"synced-{payload['face_slot']}".encode())
        return {"raw_video": payload["raw_out"]}

    def fake_remux(video_path, audio_path, output_mp4, **_kwargs):
        remux_calls.append({"video_path": video_path, "audio_path": audio_path})
        output_mp4.write_bytes(b"final-mp4")
        return output_mp4

    with (
        patch("app.pipeline.lipsync.run_in_venv", side_effect=fake_run_in_venv),
        patch("app.pipeline.lipsync.remux_high_quality_audio", side_effect=fake_remux),
    ):
        # 1. Single-speaker mode: 1 pass with DUBSYNC_FACE_SLOT=auto + dry vocals
        res1 = run_lipsync(
            source_video,
            mixed_wav,
            tmp_path / "single",
            inference_steps=20,
            guidance_scale=1.5,
            settings=settings,
            lipsync_audio_wav=dry_wav,
            multi_speaker=False,
        )
        assert res1.passes_run == 1
        assert res1.mediapipe_detector_installed is True
        assert len(worker_calls) == 1
        assert worker_calls[0]["face_slot"] == "auto"
        assert Path(worker_calls[0]["audio_in"]) == dry_wav
        assert remux_calls[0]["audio_path"] == mixed_wav

        # 2. Multi-speaker mode: chains Pass 1 (left) -> Pass 2 (right on Pass 1 output)
        worker_calls.clear()
        remux_calls.clear()
        res2 = run_lipsync(
            source_video,
            mixed_wav,
            tmp_path / "multi",
            inference_steps=20,
            guidance_scale=1.5,
            settings=settings,
            lipsync_audio_wav=dry_wav,
            multi_speaker=True,
            speaker_dry_tracks={"left": left_wav, "right": right_wav},
        )
        assert res2.passes_run == 2
        assert len(worker_calls) == 2
        # Pass 1: source_video + left dry vocals + DUBSYNC_FACE_SLOT=left
        assert worker_calls[0]["face_slot"] == "left"
        assert Path(worker_calls[0]["video_in"]) == source_video
        assert Path(worker_calls[0]["audio_in"]) == left_wav
        # Pass 2: Pass 1 output + right dry vocals + DUBSYNC_FACE_SLOT=right
        assert worker_calls[1]["face_slot"] == "right"
        assert Path(worker_calls[1]["video_in"]) == Path(worker_calls[0]["raw_out"])
        assert Path(worker_calls[1]["audio_in"]) == right_wav
        # Final remux takes Pass 2 output + full stereo master mix
        assert remux_calls[0]["video_path"] == Path(worker_calls[1]["raw_out"])
        assert remux_calls[0]["audio_path"] == mixed_wav


def test_per_speaker_voice_synthesis_casting_caching_and_dialect_anchor(tmp_path: Path) -> None:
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
            speaker_id="SPEAKER_00",
            speaker_slot="auto",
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
        # First run: VoiceDesign (guided by Gemma 4 casting) -> ChatterboxVC (MIT) -> Qwen3 ICL
        res1 = run_voice_synthesis(
            segments,
            vocals,
            bg,
            tmp_path / "job1",
            target_lang="es",
            accent="Spain (Castilian Madrid)",
            accent_style_prompt="Warm Madrid broadcaster",
            speaker_casting={"SPEAKER_00": "Deep baritone adult male host"},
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
        assert "Deep baritone adult male host" in stage_calls[0][1]["items"][0]["instruct"]
        assert "Warm Madrid broadcaster" in stage_calls[0][1]["items"][0]["instruct"]
        assert stage_calls[2][1]["x_vector_only_mode"] is False

        # Second run: Cache HIT skips VoiceDesign & ChatterboxVC
        stage_calls.clear()
        res2 = run_voice_synthesis(
            segments,
            vocals,
            bg,
            tmp_path / "job2",
            target_lang="es",
            accent="Spain (Castilian Madrid)",
            accent_style_prompt="Warm Madrid broadcaster",
            speaker_casting={"SPEAKER_00": "Deep baritone adult male host"},
            mix_room_tone=True,
            target_lufs=-16.0,
            speaker_gender_hint="male",
            total_duration_s=2.0,
            settings=settings,
        )
        assert res2.prompt_cache_hit is True
        assert [lbl for lbl, _ in stage_calls] == ["qtts_icl"]

        # Third run with user-supplied 5s dialect_anchor_path: skips VoiceDesign, runs cbvc + ICL
        stage_calls.clear()
        custom_anchor = tmp_path / "native_human_anchor.wav"
        custom_anchor.write_bytes(b"real-human-madrid-5s")
        res3 = run_voice_synthesis(
            segments,
            vocals,
            bg,
            tmp_path / "job3",
            target_lang="es",
            accent="Spain (Castilian Madrid)",
            dialect_anchor_path=str(custom_anchor),
            mix_room_tone=True,
            target_lufs=-16.0,
            speaker_gender_hint="auto",
            total_duration_s=2.0,
            settings=settings,
        )
        assert res3.prompt_cache_hit is False
        assert [lbl for lbl, _ in stage_calls] == ["cbvc_bootstrap", "qtts_icl"]
        assert stage_calls[1][1]["x_vector_only_mode"] is True


def test_commercial_safe_hygiene_zero_gpl_seedvc_insightface_musetalk() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    checked_files = [
        repo_root / "backend" / "app" / "config.py",
        repo_root / "backend" / "app" / "schemas.py",
        repo_root / "backend" / "app" / "main.py",
        repo_root / "backend" / "app" / "pipeline" / "stems.py",
        repo_root / "backend" / "app" / "pipeline" / "asr.py",
        repo_root / "backend" / "app" / "pipeline" / "translate.py",
        repo_root / "backend" / "app" / "pipeline" / "voice.py",
        repo_root / "backend" / "scripts" / "setup_venvs.sh",
        repo_root / "LICENSES.md",
        repo_root / "assets" / "architecture-dark.svg",
        repo_root / "assets" / "architecture-light.svg",
    ]
    forbidden = ("seed-vc", "seedvc", "musetalk", "hy_mt_1_8b", "hy-mt", "mel_roformer", "parakeet", "insightface")
    for path in checked_files:
        text = path.read_text(encoding="utf-8").lower()
        for token in forbidden:
            assert token not in text, f"Forbidden legacy token '{token}' found in {path}"
