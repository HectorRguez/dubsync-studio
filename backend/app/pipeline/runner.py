"""Unified Single-Pipeline Orchestrator for DubSync Studio (100% Open-Weight, Zero GCP).

One universal 5-step DAG for every clip length, speaker count, single-GPU workstation/Colab,
or scale-to-zero Modal H100 run:
  1. Prepare (`DubSyncWorker` / single-GPU worker): 3-pass RoFormer + Resemble-Enhance stems,
     10 Hz vocal loudness envelope, 25 fps RetinaFace-R34 + OC-SORT + Light-ASD, clean-vocal
     Whisper-large-v3-turbo word ASR + audio-visual SpeechBrain ECAPA + F0 Cannot-Link diarization.
  2. Direct (`Qwen/Qwen4-35B-A3B-FP8` Apache 2.0 + MIT `syllables.py`): 1 fps visual context +
     grounded Whisper/ECAPA/prosody + deterministic MIT syllable-budget verify-and-repair,
     `speaker_casting`, `speaker_visuals`, `delivery_style` & vocal/scoped tags.
  3. Route (`shot_router.py` + `Light-ASD` + `Qwen4` Vision Tiebreak): runs right after Stage 2
     in `single_gpu_mode=True` while Qwen4 is hot in VRAM (zero model reload!) or overlapped
     with Stage 3 when `single_gpu_mode=False`.
  4. Voice (`Fish Audio Drama 3` + `OpenVoice v2` MIT): zero-ref target-language base anchors
     (YIN F0 verified) -> OpenVoice v2 timbre adaptation (with YIN F0 pitch guard) -> Fish Audio
     Drama 3 44.1 kHz target->target synthesis + optional Qwen4 closed-loop duration feedback +
     10 Hz original-vocal envelope matching + -16 LUFS mastering + per-speaker dry vocal tracks.
  5. Render (`TBDub V1.1` Teacher FP8+SageAttention + Wan2.2_VAE + V3_CRISP): frame-exact lip-sync
     with 5-frame cut pre-roll + lossless 192k AAC and mov_text subtitle remux.
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import pickle
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

from app.config import Settings
from app.pipeline.audio_utils import (
    AlignedClip,
    assemble_timeline_and_mix,
    extract_audio_wav,
    probe_media_duration,
    remux_high_quality_audio,
    run_ffmpeg,
)
from app.pipeline.qwen4_director import (
    DirectorResult,
    apply_segments_override,
    assign_shots_with_qwen4,
    make_openai_vllm_chat_fn,
    rewrite_out_of_band_batches_with_qwen4,
    run_qwen4_director,
)
from app.pipeline.gpu_client import GPUWorkerClient, create_gpu_client
from app.pipeline.multispeaker import (
    build_speaker_profiles,
    build_speaker_reference_windows,
    build_speaker_render_turns,
    isolate_speaker_audio_track,
)
from app.pipeline.shot_router import (
    build_contact_sheet_ffmpeg,
    build_shot_routing_candidates,
    classify_shots_by_asd,
    resolve_render_jobs_from_vision,
    select_anchor_shots,
)
from app.pipeline.subtitles import SubtitleArtifacts, generate_subtitle_files
from app.pipeline.voice import (
    generate_speaker_voice_previews,
    run_voice_synthesis,
)
from app.schemas import (
    JobTelemetry,
    PipelineOptions,
    SpeechSegment,
    StageName,
    StageStatus,
    VoicePreviewRecord,
)

StageCallback = Callable[[StageName, StageStatus, float, str], None]
LogCallback = Callable[[str], None]
SegmentsCallback = Callable[[list[SpeechSegment]], None]
CastingCallback = Callable[[dict[str, str]], None]
TelemetryCallback = Callable[[JobTelemetry], None]
CancelCheckCallback = Callable[[], bool]
ArtifactReadyCallback = Callable[[str, Path], None]
VoicePreviewsCallback = Callable[[list[VoicePreviewRecord]], None]

STAGE_SEQUENCE: list[StageName] = [
    StageName.STEMS,
    StageName.DIRECTOR,
    StageName.VOICE,
    StageName.LIPSYNC,
]


class PipelineCancelledError(RuntimeError):
    """Raised when a job is cancelled between stages."""


@dataclass(frozen=True)
class PipelineArtifacts:
    source_mp4: Path
    vocals_stem_wav: Path | None = None
    bg_stem_wav: Path | None = None
    dubbed_audio_wav: Path | None = None
    final_dubbed_mp4: Path | None = None
    segments: list[SpeechSegment] = field(default_factory=list)
    speaker_casting: dict[str, str] = field(default_factory=dict)
    speaker_visuals: dict[str, str] = field(default_factory=dict)
    voice_previews: list[VoicePreviewRecord] = field(default_factory=list)
    dubbed_vocals_dry_wav: Path | None = None
    speaker_dry_tracks: dict[str, Path] = field(default_factory=dict)
    subtitles_target_srt: Path | None = None
    subtitles_target_vtt: Path | None = None
    subtitles_source_srt: Path | None = None
    subtitles_source_vtt: Path | None = None
    paused_for_review: bool = False
    telemetry: JobTelemetry = field(default_factory=JobTelemetry)
    metrics: dict[str, Any] = field(default_factory=dict)


def _stage_index(stage: StageName) -> int:
    return STAGE_SEQUENCE.index(stage)


def _should_run(stage: StageName, start_from: StageName, stop_after: StageName | None) -> bool:
    idx = _stage_index(stage)
    if idx < _stage_index(start_from):
        return False
    if stop_after is not None and idx > _stage_index(stop_after):
        return False
    return True


def _attach_placed_timestamps(
    segments: list[SpeechSegment],
    aligned_clips: list[AlignedClip],
    *,
    segment_placements: dict[int, tuple[float, float]] | None = None,
    updated_segment_texts: dict[int, str] | None = None,
) -> list[SpeechSegment]:
    by_idx = {clip.index: clip for clip in aligned_clips}
    placements = segment_placements or {}
    text_updates = updated_segment_texts or {}
    updated: list[SpeechSegment] = []
    for seg in segments:
        patch: dict[str, object] = {}
        if seg.index in text_updates and text_updates[seg.index].strip():
            patch["translated_text"] = text_updates[seg.index].strip()
        placed = placements.get(seg.index)
        if placed is not None:
            patch["placed_start"] = round(placed[0], 3)
            patch["placed_end"] = round(placed[1], 3)
            updated.append(seg.model_copy(update=patch))
            continue
        clip = by_idx.get(seg.index)
        if clip is not None:
            patch["placed_start"] = round(clip.start_s, 3)
            patch["placed_end"] = round(clip.end_s, 3)
            updated.append(seg.model_copy(update=patch))
        else:
            patch["placed_start"] = round(seg.start, 3)
            patch["placed_end"] = round(seg.end, 3)
            updated.append(seg.model_copy(update=patch))
    return updated


def _ffmpeg_available(ffmpeg_bin: str) -> bool:
    return shutil.which(ffmpeg_bin) is not None


def _write_minimal_wav(path: Path, duration_s: float = 1.0, sample_rate: int = 16000) -> None:
    import struct
    import wave

    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = int(duration_s * sample_rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack("<h", 0) * n_frames)


def _decode_bg_flac_to_wav(bg_flac_bytes: bytes, bg_wav: Path, *, ffmpeg_bin: str = "ffmpeg") -> Path:
    bg_flac = bg_wav.with_suffix(".flac")
    bg_flac.write_bytes(bg_flac_bytes)
    try:
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(bg_flac),
                "-ac",
                "2",
                "-ar",
                "44100",
                "-c:a",
                "pcm_s16le",
                str(bg_wav),
            ],
            check=True,
        )
    finally:
        bg_flac.unlink(missing_ok=True)
    return bg_wav


def _decode_mono_flac_to_wav(flac_bytes: bytes, out_wav: Path, *, ffmpeg_bin: str = "ffmpeg") -> Path:
    tmp_flac = out_wav.with_suffix(".tmp_ov2.flac")
    tmp_flac.write_bytes(flac_bytes)
    try:
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(tmp_flac),
                "-ac",
                "1",
                "-ar",
                "44100",
                "-c:a",
                "pcm_s16le",
                str(out_wav),
            ],
            check=True,
        )
    finally:
        tmp_flac.unlink(missing_ok=True)
    return out_wav


def _encode_wav_to_flac_bytes(
    wav_path: Path,
    *,
    sample_rate: int = 16000,
    ffmpeg_bin: str = "ffmpeg",
) -> bytes:
    flac_path = wav_path.with_suffix(".tmp_upload.flac")
    try:
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(wav_path),
                "-ac",
                "1",
                "-ar",
                str(int(sample_rate)),
                "-c:a",
                "flac",
                "-compression_level",
                "3",
                str(flac_path),
            ],
            check=True,
        )
        return flac_path.read_bytes()
    finally:
        flac_path.unlink(missing_ok=True)


def _discover_speaker_dry_tracks(job_dir: Path) -> dict[str, Path]:
    """Locate existing `speaker_<id>_dry.wav` files on disk (for step-pause resume)."""
    out: dict[str, Path] = {}
    if not job_dir.exists():
        return out
    for path in sorted(job_dir.glob("speaker_*_dry.wav")):
        stem = path.name[len("speaker_") : -len("_dry.wav")].upper()
        if stem:
            out[stem] = path
    return out


def _attach_audio_keys(
    turns: list[dict[str, Any]],
    speaker_dry_tracks: dict[str, Path],
) -> list[dict[str, Any]]:
    """Attach `audio_key` to every speaker turn payload for `shot_router`."""
    enriched: list[dict[str, Any]] = []
    for item in turns:
        spk_id = str(item["speaker_id"])
        track_path = speaker_dry_tracks.get(spk_id) or speaker_dry_tracks.get(spk_id.lower())
        audio_key = track_path.name if track_path is not None else "dubbed_vocals_dry.wav"
        enriched.append({**item, "audio_key": audio_key})
    return enriched


def _run_mock_pipeline(
    source_video: Path,
    job_dir: Path,
    options: PipelineOptions,
    settings: Settings,
    stage_cb: StageCallback,
    log_cb: LogCallback,
    segments_cb: SegmentsCallback,
    casting_cb: CastingCallback,
    telemetry_cb: TelemetryCallback,
    cancel_check: CancelCheckCallback,
    artifact_cb: ArtifactReadyCallback,
    voice_previews_cb: VoicePreviewsCallback,
    initial_segments: list[SpeechSegment] | None = None,
    initial_casting: dict[str, str] | None = None,
) -> PipelineArtifacts:
    """Deterministic CPU-only mock pipeline exercising all 4 stages & review checkpoints."""
    has_ffmpeg = _ffmpeg_available(settings.ffmpeg_bin)
    vocals_wav = job_dir / "vocals_stem.wav"
    bg_wav = job_dir / "bg_stem.wav"
    dubbed_wav = job_dir / "dubbed_audio.wav"
    dubbed_vocals_dry_wav = job_dir / "dubbed_vocals_dry.wav"
    final_mp4 = job_dir / "final_dubbed.mp4"

    start_from = options.start_from_stage
    stop_after = options.stop_after_stage
    telemetry = JobTelemetry(engine_mode="mock_cpu")

    duration_s = 4.0
    if has_ffmpeg:
        try:
            duration_s = max(1.0, probe_media_duration(source_video, ffprobe_bin=settings.ffprobe_bin))
        except Exception:
            has_ffmpeg = False

    # Stage 1: Prepare (Stems + Face Tracking)
    if _should_run(StageName.STEMS, start_from, stop_after):
        if cancel_check():
            raise PipelineCancelledError("Job cancelled before Stage 1")
        stage_cb(StageName.STEMS, StageStatus.RUNNING, 15.0, "[MOCK] 2-pass separation + YuNet/SFace tracking")
        log_cb("[MOCK] Stage 1: Simulating H100 prepare (BS-RoFormer + Crowd-RoFormer + YuNet/SFace)...")
        time.sleep(0.05)
        if has_ffmpeg:
            try:
                extract_audio_wav(source_video, vocals_wav, ffmpeg_bin=settings.ffmpeg_bin)
                run_ffmpeg(
                    [
                        "-f",
                        "lavfi",
                        "-i",
                        f"anoisesrc=d={duration_s:.3f}:c=pink:r=44100:a=0.008",
                        "-ac",
                        "2",
                        "-c:a",
                        "pcm_s16le",
                        str(bg_wav),
                    ],
                    ffmpeg_bin=settings.ffmpeg_bin,
                )
            except Exception:
                _write_minimal_wav(vocals_wav, duration_s=2.0)
                _write_minimal_wav(bg_wav, duration_s=2.0)
        else:
            _write_minimal_wav(vocals_wav, duration_s=2.0)
            _write_minimal_wav(bg_wav, duration_s=2.0)
        artifact_cb("vocals_stem.wav", vocals_wav)
        artifact_cb("bg_stem.wav", bg_wav)
        telemetry.ambience_leveler_applied = False
        telemetry.music_rms_db = -38.5
        telemetry.crowd_rms_db = -56.0
        telemetry_cb(telemetry)
        stage_cb(StageName.STEMS, StageStatus.COMPLETED, 100.0, "[MOCK] Stems + face tracks ready")
        if stop_after == StageName.STEMS:
            return PipelineArtifacts(
                source_mp4=source_video,
                vocals_stem_wav=vocals_wav,
                bg_stem_wav=bg_wav,
                paused_for_review=True,
                telemetry=telemetry,
            )

    # Stage 2: Director
    segments: list[SpeechSegment] = list(initial_segments or [])
    speaker_casting: dict[str, str] = dict(initial_casting or {})
    speaker_visuals: dict[str, str] = {}
    if _should_run(StageName.DIRECTOR, start_from, stop_after):
        if cancel_check():
            raise PipelineCancelledError("Job cancelled before Stage 2")
        stage_cb(
            StageName.DIRECTOR,
            StageStatus.RUNNING,
            30.0,
            f"[MOCK] Qwen4-35B-A3B Director ({options.source_lang} -> {options.target_lang})",
        )
        log_cb(f"[MOCK] Stage 2: Directing video+audio via {settings.qwen4_model}...")
        time.sleep(0.05)
        if options.segments_override:
            segments = apply_segments_override(options.segments_override)
        else:
            mid = round(duration_s * 0.45, 2)
            pause_end = round(min(duration_s * 0.55, mid + 0.35), 2)
            base_segments = [
                SpeechSegment(
                    index=0,
                    start=0.1,
                    end=max(0.5, mid),
                    text="Welcome to DubSync Studio.",
                    speaker_id="SPEAKER_00",
                    speaker_slot="left" if options.multi_speaker else "auto",
                ),
                SpeechSegment(
                    index=1,
                    start=max(0.6, pause_end),
                    end=max(1.2, round(duration_s - 0.1, 2)),
                    text="Zero accent bleed with constant ambience and Alibaba TBDub visual dubbing.",
                    speaker_id="SPEAKER_01" if options.multi_speaker else "SPEAKER_00",
                    speaker_slot="right" if options.multi_speaker else "auto",
                ),
            ]
            mock_translations = {
                "es": [
                    "Bienvenido a DubSync Studio.",
                    "Cero acento extranjero, ambiente constante y doblaje visual TBDub.",
                ],
                "fr": [
                    "Bienvenue dans DubSync Studio.",
                    "Zéro accent étranger, ambiance constante et doublage visuel TBDub.",
                ],
                "de": [
                    "Willkommen bei DubSync Studio.",
                    "Kein fremder Akzent, konstante Atmosphäre und TBDub-Lippensynchronisation.",
                ],
                "ja": [
                    "DubSync Studioへようこそ。",
                    "自然な発音と安定した環境音、TBDubリップシンクを実現します。",
                ],
            }
            texts = mock_translations.get(
                options.target_lang.lower(),
                [
                    f"[{options.target_lang.upper()}] Welcome to DubSync Studio.",
                    f"[{options.target_lang.upper()}] Zero accent bleed with constant ambience and TBDub.",
                ],
            )
            segments = [
                seg.model_copy(update={"translated_text": texts[i % len(texts)]})
                for i, seg in enumerate(base_segments)
            ]
            speaker_casting = {
                "SPEAKER_00": f"Adult male, 30s, warm baritone, crisp conversational delivery, authentic native {options.accent}.",
            }
            speaker_visuals = {"SPEAKER_00": "man in dark jacket on left"}
            if options.multi_speaker:
                speaker_casting["SPEAKER_01"] = (
                    f"Adult female, late 20s, bright expressive alto, natural conversational pace, authentic native {options.accent}."
                )
                speaker_visuals["SPEAKER_01"] = "woman in light blazer on right"
        segments_cb(segments)
        casting_cb(speaker_casting)
        telemetry.vertex_director_cost_usd = 0.008
        telemetry_cb(telemetry)
        voice_previews: list[VoicePreviewRecord] = []
        if stop_after == StageName.DIRECTOR:
            stage_cb(StageName.DIRECTOR, StageStatus.RUNNING, 85.0, "[MOCK] Generating playable voice audition previews...")
            voice_previews, preview_files, _ = generate_speaker_voice_previews(
                segments,
                job_dir,
                target_lang=options.target_lang,
                accent=options.accent,
                accent_style_prompt=options.accent_style_prompt,
                speaker_casting=speaker_casting,
                multi_speaker=options.multi_speaker,
                settings=settings,
                log_cb=log_cb,
            )
            for pname, ppath in preview_files:
                artifact_cb(pname, ppath)
            voice_previews_cb(voice_previews)
        stage_cb(StageName.DIRECTOR, StageStatus.COMPLETED, 100.0, f"[MOCK] Directed {len(segments)} clauses")
        if stop_after == StageName.DIRECTOR:
            return PipelineArtifacts(
                source_mp4=source_video,
                vocals_stem_wav=vocals_wav if vocals_wav.exists() else None,
                bg_stem_wav=bg_wav if bg_wav.exists() else None,
                segments=segments,
                speaker_casting=speaker_casting,
                speaker_visuals=speaker_visuals,
                voice_previews=voice_previews,
                paused_for_review=True,
                telemetry=telemetry,
            )

    # Stage 3: Voice
    mock_clips: list[AlignedClip] = []
    speaker_dry_tracks: dict[str, Path] = {}
    sub_artifacts: SubtitleArtifacts | None = None
    if _should_run(StageName.VOICE, start_from, stop_after):
        if cancel_check():
            raise PipelineCancelledError("Job cancelled before Stage 3")
        stage_cb(
            StageName.VOICE,
            StageStatus.RUNNING,
            35.0,
            f"[MOCK] Fish Audio Drama 3 + OpenVoice v2 ({options.target_lufs:.0f} LUFS)",
        )
        log_cb("[MOCK] Stage 3: Simulating Fish Audio Drama 3 + OpenVoice v2 + C-speed PCM16 mix...")
        time.sleep(0.05)
        if not vocals_wav.exists():
            _write_minimal_wav(vocals_wav, duration_s=2.0)
        if not bg_wav.exists():
            _write_minimal_wav(bg_wav, duration_s=2.0)
        if has_ffmpeg and segments:
            try:
                clip_dir = job_dir / "voice" / "mock_clips"
                clip_dir.mkdir(parents=True, exist_ok=True)
                for seg in segments:
                    clip_wav = clip_dir / f"seg_{seg.index:04d}.wav"
                    freq = 330 + seg.index * 110
                    clip_dur = max(0.25, seg.duration)
                    run_ffmpeg(
                        [
                            "-f",
                            "lavfi",
                            "-i",
                            f"sine=frequency={freq}:duration={clip_dur:.3f}:sample_rate=44100",
                            "-af",
                            "volume=-14dB,afade=t=in:d=0.02,afade=t=out:st=0.2:d=0.05",
                            "-ac",
                            "2",
                            "-c:a",
                            "pcm_s16le",
                            str(clip_wav),
                        ],
                        ffmpeg_bin=settings.ffmpeg_bin,
                    )
                    placed_end = round(min(duration_s, seg.start + clip_dur), 3)
                    mock_clips.append(
                        AlignedClip(
                            index=seg.index,
                            start_s=seg.start,
                            end_s=max(round(seg.start + 0.05, 3), placed_end),
                            audio_path=clip_wav,
                        )
                    )
                assemble_timeline_and_mix(
                    mock_clips,
                    total_duration_s=duration_s,
                    output_wav=dubbed_wav,
                    dry_vocals_out=dubbed_vocals_dry_wav,
                    bg_stem_wav=bg_wav,
                    mix_room_tone=options.mix_room_tone,
                    target_lufs=options.target_lufs,
                    bg_gain_db=settings.audio_bg_gain_db,
                    ffmpeg_bin=settings.ffmpeg_bin,
                )
                profiles = build_speaker_profiles(segments, multi_speaker=options.multi_speaker)
                if len(profiles) > 1 or options.multi_speaker:
                    for spk_id in profiles:
                        spk_dry = job_dir / f"speaker_{spk_id.lower()}_dry.wav"
                        isolate_speaker_audio_track(
                            spk_id,
                            mock_clips,
                            segments,
                            total_duration_s=duration_s,
                            output_wav=spk_dry,
                            target_lufs=options.target_lufs,
                            ffmpeg_bin=settings.ffmpeg_bin,
                        )
                        speaker_dry_tracks[spk_id] = spk_dry
                        artifact_cb(spk_dry.name, spk_dry)
            except Exception:
                shutil.copy2(vocals_wav, dubbed_vocals_dry_wav)
                shutil.copy2(vocals_wav, dubbed_wav)
        else:
            shutil.copy2(vocals_wav, dubbed_vocals_dry_wav)
            shutil.copy2(vocals_wav, dubbed_wav)

        artifact_cb("dubbed_audio.wav", dubbed_wav)
        artifact_cb("dubbed_vocals_dry.wav", dubbed_vocals_dry_wav)
        segments = _attach_placed_timestamps(segments, mock_clips)
        segments_cb(segments)
        if options.enable_subtitles and segments:
            sub_artifacts = generate_subtitle_files(
                segments,
                job_dir,
                aligned_clips=mock_clips or None,
                include_speaker_labels=options.multi_speaker,
            )
            for p in (
                sub_artifacts.target_srt,
                sub_artifacts.target_vtt,
                sub_artifacts.source_srt,
                sub_artifacts.source_vtt,
            ):
                if p and p.exists():
                    artifact_cb(p.name, p)
        telemetry.vertex_tts_cost_usd = 0.012
        telemetry_cb(telemetry)
        stage_cb(StageName.VOICE, StageStatus.COMPLETED, 100.0, "[MOCK] Mastered 44.1 kHz dubbed audio")
        if stop_after == StageName.VOICE:
            return PipelineArtifacts(
                source_mp4=source_video,
                vocals_stem_wav=vocals_wav if vocals_wav.exists() else None,
                bg_stem_wav=bg_wav if bg_wav.exists() else None,
                dubbed_audio_wav=dubbed_wav,
                dubbed_vocals_dry_wav=dubbed_vocals_dry_wav,
                speaker_dry_tracks=speaker_dry_tracks,
                segments=segments,
                speaker_casting=speaker_casting,
                speaker_visuals=speaker_visuals,
                subtitles_target_srt=sub_artifacts.target_srt if sub_artifacts else None,
                subtitles_target_vtt=sub_artifacts.target_vtt if sub_artifacts else None,
                subtitles_source_srt=sub_artifacts.source_srt if sub_artifacts else None,
                subtitles_source_vtt=sub_artifacts.source_vtt if sub_artifacts else None,
                paused_for_review=True,
                telemetry=telemetry,
            )

    # Stage 4: Route & Render
    if _should_run(StageName.LIPSYNC, start_from, stop_after):
        if cancel_check():
            raise PipelineCancelledError("Job cancelled before Stage 4")
        stage_cb(StageName.LIPSYNC, StageStatus.RUNNING, 40.0, "[MOCK] Direct Vision Routing + H100 TBDub V1.1")
        log_cb("[MOCK] Stage 4: Simulating Direct Vision Routing + H100 TBDub V1.1 + AAC remux...")
        time.sleep(0.05)
        srt_path = job_dir / "subtitles_target.srt"
        if has_ffmpeg and dubbed_wav.exists():
            try:
                remux_high_quality_audio(
                    source_video,
                    dubbed_wav,
                    final_mp4,
                    subtitle_srt=srt_path if (options.enable_subtitles and srt_path.exists()) else None,
                    burn_subtitles=options.burn_subtitles,
                    subtitle_lang=options.target_lang,
                    ffmpeg_bin=settings.ffmpeg_bin,
                )
            except Exception:
                shutil.copy2(source_video, final_mp4)
        else:
            shutil.copy2(source_video, final_mp4)
        artifact_cb("final_dubbed.mp4", final_mp4)
        telemetry.spans_rendered = 1
        telemetry_cb(telemetry)
        stage_cb(StageName.LIPSYNC, StageStatus.COMPLETED, 100.0, "[MOCK] Final TBDub MP4 ready")

    return PipelineArtifacts(
        source_mp4=source_video,
        vocals_stem_wav=vocals_wav if vocals_wav.exists() else None,
        bg_stem_wav=bg_wav if bg_wav.exists() else None,
        dubbed_audio_wav=dubbed_wav if dubbed_wav.exists() else None,
        dubbed_vocals_dry_wav=dubbed_vocals_dry_wav if dubbed_vocals_dry_wav.exists() else None,
        speaker_dry_tracks=speaker_dry_tracks,
        final_dubbed_mp4=final_mp4 if final_mp4.exists() else None,
        segments=segments,
        speaker_casting=speaker_casting,
        speaker_visuals=speaker_visuals,
        subtitles_target_srt=(job_dir / "subtitles_target.srt") if (job_dir / "subtitles_target.srt").exists() else None,
        subtitles_target_vtt=(job_dir / "subtitles_target.vtt") if (job_dir / "subtitles_target.vtt").exists() else None,
        subtitles_source_srt=(job_dir / "subtitles_source.srt") if (job_dir / "subtitles_source.srt").exists() else None,
        subtitles_source_vtt=(job_dir / "subtitles_source.vtt") if (job_dir / "subtitles_source.vtt").exists() else None,
        paused_for_review=False,
        telemetry=telemetry,
    )


def run_dubbing_pipeline(
    source_video: Path,
    job_dir: Path,
    options: PipelineOptions,
    settings: Settings,
    *,
    stage_cb: StageCallback | None = None,
    log_cb: LogCallback | None = None,
    segments_cb: SegmentsCallback | None = None,
    casting_cb: CastingCallback | None = None,
    telemetry_cb: TelemetryCallback | None = None,
    cancel_check: CancelCheckCallback | None = None,
    artifact_cb: ArtifactReadyCallback | None = None,
    voice_previews_cb: VoicePreviewsCallback | None = None,
    initial_segments: list[SpeechSegment] | None = None,
    initial_casting: dict[str, str] | None = None,
    initial_locked_voice_ids: dict[str, str] | None = None,
    initial_telemetry: JobTelemetry | None = None,
    gpu_client: GPUWorkerClient | None = None,
    stage_job_id: str | None = None,
    det_max_width: int = 640,
    frame_stride: int = 3,
    score_thresh: float = 0.45,
    chunk_target_s: float = 45.0,
    enable_duration_feedback: bool = True,
) -> PipelineArtifacts:
    """Execute the single universal DubSync 5-step pipeline end-to-end (or with step checkpoints)."""
    _stage = stage_cb or (lambda *_args: None)
    _log = log_cb or (lambda _msg: None)
    _segments = segments_cb or (lambda _segs: None)
    _casting = casting_cb or (lambda _cast: None)
    _telemetry = telemetry_cb or (lambda _tel: None)
    _cancelled = cancel_check or (lambda: False)
    _artifact = artifact_cb or (lambda _name, _path: None)
    _previews = voice_previews_cb or (lambda _vp: None)

    job_dir.mkdir(parents=True, exist_ok=True)
    if settings.mock_pipeline:
        return _run_mock_pipeline(
            source_video,
            job_dir,
            options,
            settings,
            _stage,
            _log,
            _segments,
            _casting,
            _telemetry,
            _cancelled,
            _artifact,
            _previews,
            initial_segments=initial_segments,
            initial_casting=initial_casting,
        )

    t_pipe0 = time.monotonic()
    gpu = gpu_client or create_gpu_client(settings)
    if hasattr(gpu, "reset_timeline"):
        try:
            gpu.reset_timeline()
        except Exception:
            pass
    start_from = options.start_from_stage
    stop_after = options.stop_after_stage
    run_id = stage_job_id or f"ds_{uuid.uuid4().hex[:10]}"

    telemetry = (
        initial_telemetry.model_copy(deep=True)
        if initial_telemetry is not None
        else JobTelemetry()
    )
    telemetry.engine_mode = gpu.backend_name
    _telemetry(telemetry)

    bg_wav = job_dir / "bg_stem.wav"
    dubbed_wav = job_dir / "dubbed_audio.wav"
    dubbed_vocals_dry_wav = job_dir / "dubbed_vocals_dry.wav"
    final_mp4 = job_dir / "final_dubbed.mp4"
    raw_tracks_pkl = job_dir / "raw_tracks.pkl"
    visuals_json = job_dir / "speaker_visuals.json"
    voice_refs_json = job_dir / "speaker_voice_refs.json"
    contact_sheet_path = job_dir / "contact_sheet.jpg"

    duration_s = probe_media_duration(source_video, ffprobe_bin=settings.ffprobe_bin)
    video_bytes = source_video.read_bytes()

    will_run_stems = _should_run(StageName.STEMS, start_from, stop_after)
    will_run_director = _should_run(StageName.DIRECTOR, start_from, stop_after)
    will_run_voice = _should_run(StageName.VOICE, start_from, stop_after)
    will_run_lipsync = _should_run(StageName.LIPSYNC, start_from, stop_after)

    segments: list[SpeechSegment] = list(initial_segments or [])
    speaker_casting: dict[str, str] = dict(initial_casting or {})
    speaker_visuals: dict[str, str] = {}
    if visuals_json.exists():
        try:
            speaker_visuals = json.loads(visuals_json.read_text(encoding="utf-8"))
        except Exception:
            speaker_visuals = {}
    speaker_voice_refs: dict[str, list[float]] = {}
    if voice_refs_json.exists():
        try:
            speaker_voice_refs = json.loads(voice_refs_json.read_text(encoding="utf-8"))
        except Exception:
            speaker_voice_refs = {}

    raw_tracks: dict[str, Any] | None = None
    if raw_tracks_pkl.exists() and not will_run_stems:
        try:
            raw_tracks = pickle.loads(raw_tracks_pkl.read_bytes())
        except Exception:
            raw_tracks = None

    metrics: dict[str, Any] = {
        "backend": gpu.backend_name,
        "stage_job_id": run_id,
        "duration_s": round(duration_s, 2),
        "timings": {},
        "costs_usd": {},
    }

    prepare_staged_remote = False
    single_gpu = bool(getattr(settings, "single_gpu_mode", True)) or gpu.backend_name in (
        "colab_http",
        "single_gpu_http",
    )

    if settings.qwen4_base_url.strip():
        qwen4_chat_fn = make_openai_vllm_chat_fn(
            settings.qwen4_base_url.strip(),
            model=settings.qwen4_model,
            api_key=settings.qwen4_api_key,
        )
    elif hasattr(gpu, "qwen4_chat"):
        qwen4_chat_fn = gpu.qwen4_chat
    else:
        qwen4_chat_fn = None

    def _run_prepare_task() -> tuple[dict[str, Any], dict[str, Any]]:
        nonlocal prepare_staged_remote
        tp0 = time.monotonic()
        prep_kwargs: dict[str, Any] = {
            "stage_job_id": run_id,
            "det_max_width": det_max_width,
            "frame_stride": frame_stride,
            "score_thresh": score_thresh,
            "run_asr": True,
            "source_lang": options.source_lang,
        }
        try:
            bg_flac, stems_stats, tracks = gpu.prepare(video_bytes, **prep_kwargs)
        except TypeError:
            prep_kwargs.pop("run_asr", None)
            prep_kwargs.pop("source_lang", None)
            bg_flac, stems_stats, tracks = gpu.prepare(video_bytes, **prep_kwargs)
        prepare_staged_remote = True
        _decode_bg_flac_to_wav(bg_flac, bg_wav, ffmpeg_bin=settings.ffmpeg_bin)
        raw_tracks_pkl.write_bytes(pickle.dumps(tracks))
        stems_stats["client_wall_s"] = round(time.monotonic() - tp0, 2)
        return stems_stats, tracks

    try:
        # =====================================================================
        # PHASE 1: Prepare (Stems + RetinaFace/OC-SORT/Light-ASD + Whisper/ECAPA)
        # =====================================================================
        need_prepare = will_run_stems or (will_run_lipsync and raw_tracks is None)
        prep_pool: concurrent.futures.ThreadPoolExecutor | None = None
        prep_fut: concurrent.futures.Future[tuple[dict[str, Any], dict[str, Any]]] | None = None
        prepare_consumed = False
        source_vocal_rms_10hz_db: list[float] | None = None
        asr_diarization: dict[str, Any] | None = None

        if need_prepare:
            if _cancelled():
                raise PipelineCancelledError("Job cancelled before Stage 1 Prepare")
            if will_run_stems:
                _stage(
                    StageName.STEMS,
                    StageStatus.RUNNING,
                    10.0,
                    f"Prepare on {gpu.backend_name}: 3-pass stems/denoise + 25fps Vision/ASD + Whisper/ECAPA...",
                )
            _log(f"Launching GPU Prepare ({gpu.backend_name}, single_gpu={single_gpu}, job={run_id})...")
            prep_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            prep_fut = prep_pool.submit(_run_prepare_task)

        # In multi-GPU throughput mode only (`single_gpu_mode=False`), pre-warm Qwen4 in parallel
        # with Stage 1 Prepare. Never pre-warm Fish Drama 3 at t=0 (avoids idle GPU burn during Stage 2).
        if (
            not single_gpu
            and not settings.qwen4_base_url.strip()
            and hasattr(gpu, "spawn_qwen4_warmup")
            and (will_run_director or will_run_voice or will_run_lipsync)
        ):
            _log("Pre-warming Qwen4-35B-A3B Director worker in parallel with Stage 1 Prepare...")
            gpu.spawn_qwen4_warmup()

        def _consume_prepare() -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
            nonlocal raw_tracks, prepare_consumed, source_vocal_rms_10hz_db, asr_diarization
            if prep_fut is None or prepare_consumed:
                return None, raw_tracks
            try:
                stems_stats, tracks = prep_fut.result()
            finally:
                prepare_consumed = True
                if prep_pool is not None:
                    prep_pool.shutdown(wait=False)
            raw_tracks = tracks
            raw_env = stems_stats.get("vocals_rms_10hz_db")
            if isinstance(raw_env, list) and raw_env:
                source_vocal_rms_10hz_db = [float(v) for v in raw_env]
            if isinstance(stems_stats.get("asr_diarization"), dict):
                asr_diarization = dict(stems_stats["asr_diarization"])
            _artifact("bg_stem.wav", bg_wav)
            telemetry.ambience_leveler_applied = bool(stems_stats.get("ambience_leveler_applied", False))
            if "music_rms_db" in stems_stats:
                telemetry.music_rms_db = float(stems_stats["music_rms_db"])
            if "crowd_rms_db" in stems_stats:
                telemetry.crowd_rms_db = float(stems_stats["crowd_rms_db"])
            prep_s = float(stems_stats.get("combined_prepare_s") or stems_stats.get("client_wall_s") or 0.0)
            telemetry.l4_gpu_s = round(telemetry.l4_gpu_s + prep_s, 2)
            _telemetry(telemetry)
            metrics["timings"]["prepare_s"] = round(prep_s, 2)
            metrics["costs_usd"]["prepare_gpu"] = float(stems_stats.get("usd") or 0.0)
            metrics["prepare_stats"] = {
                "stems": stems_stats,
                "shots": len(tracks.get("shots") or []),
                "total_frames": int(tracks.get("total_frames") or 0),
                "cuts": len(tracks.get("cut_indices") or tracks.get("cuts") or []),
            }
            if will_run_stems:
                _stage(
                    StageName.STEMS,
                    StageStatus.COMPLETED,
                    100.0,
                    f"Prepared BG stem + {len(tracks.get('shots') or [])} tracked shots in {prep_s:.1f}s",
                )
            return stems_stats, tracks

        # If stopping strictly after STEMS, await Prepare now and pause.
        if will_run_stems and stop_after == StageName.STEMS:
            _consume_prepare()
            return PipelineArtifacts(
                source_mp4=source_video,
                bg_stem_wav=bg_wav if bg_wav.exists() else None,
                paused_for_review=True,
                telemetry=telemetry,
                metrics=metrics,
            )

        # Stage 2: Open-Weight Qwen4-35B-A3B Director
        if will_run_director:
            if _cancelled():
                raise PipelineCancelledError("Job cancelled before Stage 2 Director")
            if need_prepare and not prepare_consumed and not options.segments_override:
                _consume_prepare()
            td0 = time.monotonic()
            parallel_chunks = 1 if duration_s <= 60.0 else min(5, max(2, int(math.ceil(duration_s / chunk_target_s))))
            if options.segments_override:
                dir_res = DirectorResult(
                    segments=apply_segments_override(options.segments_override),
                    speaker_casting=dict(speaker_casting),
                    speaker_visuals=dict(speaker_visuals),
                    speaker_voice_refs=dict(speaker_voice_refs),
                    model_id="segments_override",
                )
            else:
                if qwen4_chat_fn is None:
                    raise RuntimeError(
                        "Stage 2 Open-Weight Qwen4 Director requires either QWEN4_BASE_URL or a GPU worker "
                        "supporting `qwen4_chat`."
                    )
                if not asr_diarization:
                    raise RuntimeError(
                        "Stage 1 Prepare did not return `asr_diarization` (Whisper-large-v3-turbo + ECAPA). "
                        "Re-run Stage 1 Prepare with `run_asr=True`."
                    )
                _stage(
                    StageName.DIRECTOR,
                    StageStatus.RUNNING,
                    20.0,
                    f"Qwen4-35B-A3B directing ({options.source_lang} -> {options.target_lang}, {options.accent})...",
                )
                dir_res = run_qwen4_director(
                    source_video,
                    job_dir,
                    asr_diarization=asr_diarization,
                    chat_fn=qwen4_chat_fn,
                    source_lang=options.source_lang,
                    target_lang=options.target_lang,
                    accent=options.accent,
                    accent_style_prompt=options.accent_style_prompt,
                    multi_speaker=options.multi_speaker,
                    settings=settings,
                    log_cb=_log,
                )
            dir_wall_s = round(time.monotonic() - td0, 2)
            segments = list(dir_res.segments)
            if dir_res.speaker_casting:
                speaker_casting = dict(dir_res.speaker_casting)
            if dir_res.speaker_visuals:
                speaker_visuals = dict(dir_res.speaker_visuals)
                visuals_json.write_text(json.dumps(speaker_visuals, ensure_ascii=False, indent=2), encoding="utf-8")
            if dir_res.speaker_voice_refs:
                speaker_voice_refs = {k: list(v) for k, v in dir_res.speaker_voice_refs.items()}
                voice_refs_json.write_text(
                    json.dumps(speaker_voice_refs, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

            _segments(segments)
            _casting(speaker_casting)
            telemetry.vertex_director_cost_usd = round(
                telemetry.vertex_director_cost_usd + dir_res.estimated_cost_usd, 5
            )
            _telemetry(telemetry)
            metrics["timings"]["director_s"] = dir_wall_s
            metrics["costs_usd"]["director"] = dir_res.estimated_cost_usd
            metrics["director_chunks"] = parallel_chunks

            voice_previews: list[VoicePreviewRecord] = []
            if stop_after == StageName.DIRECTOR:
                _consume_prepare()
                _stage(StageName.DIRECTOR, StageStatus.RUNNING, 85.0, "Generating playable voice audition previews...")

                def _preview_stock_synth(anchor_specs: list[dict[str, Any]]) -> tuple[dict[str, Path], dict[str, Any]]:
                    audio_map, st_stats = gpu.synthesize_drama3_stock_anchors(anchor_specs, max_workers=4)
                    anc_dir = job_dir / "voice" / "previews"
                    anc_dir.mkdir(parents=True, exist_ok=True)
                    out_p: dict[str, Path] = {}
                    for spk, raw_b in audio_map.items():
                        dst = anc_dir / f"preview_{spk}.wav"
                        if len(raw_b) >= 12 and raw_b[:4] == b"RIFF" and raw_b[8:12] == b"WAVE":
                            dst.write_bytes(raw_b)
                        else:
                            _decode_mono_flac_to_wav(raw_b, dst, ffmpeg_bin=settings.ffmpeg_bin)
                        out_p[spk] = dst
                    return out_p, st_stats

                voice_previews, preview_files, prev_usd = generate_speaker_voice_previews(
                    segments,
                    job_dir,
                    target_lang=options.target_lang,
                    accent=options.accent,
                    accent_style_prompt=options.accent_style_prompt,
                    speaker_casting=speaker_casting,
                    multi_speaker=options.multi_speaker,
                    stock_anchor_synthesizer=_preview_stock_synth if hasattr(gpu, "synthesize_drama3_stock_anchors") else None,
                    settings=settings,
                    log_cb=_log,
                )
                for pname, ppath in preview_files:
                    _artifact(pname, ppath)
                _previews(voice_previews)
                telemetry.vertex_tts_cost_usd = round(telemetry.vertex_tts_cost_usd + prev_usd, 5)
                _telemetry(telemetry)
                _stage(
                    StageName.DIRECTOR,
                    StageStatus.COMPLETED,
                    100.0,
                    f"Directed {len(segments)} clauses + {len(voice_previews)} voice preview(s)",
                )
                return PipelineArtifacts(
                    source_mp4=source_video,
                    bg_stem_wav=bg_wav if bg_wav.exists() else None,
                    segments=segments,
                    speaker_casting=speaker_casting,
                    speaker_visuals=speaker_visuals,
                    voice_previews=voice_previews,
                    paused_for_review=True,
                    telemetry=telemetry,
                    metrics=metrics,
                )

            _stage(
                StageName.DIRECTOR,
                StageStatus.COMPLETED,
                100.0,
                f"Directed {len(segments)} clauses ({len(speaker_casting)} speaker(s)) in {dir_wall_s:.1f}s",
            )
        elif options.segments_override:
            segments = apply_segments_override(options.segments_override)
            _segments(segments)

        # Consume Prepare if Stage 2 was skipped or overridden
        if need_prepare and not prepare_consumed:
            _consume_prepare()

        # =====================================================================
        # PHASE 2: Route (ASD-First + Qwen4 Vision Tiebreak) & Voice (Drama 3 + OpenVoice v2)
        # In single_gpu_mode=True, run Stage 4 Vision Tiebreak RIGHT NOW while Qwen4 is already
        # hot in VRAM so a single GPU never thrashes back and forth between Qwen4 and Drama 3!
        # =====================================================================
        vision_assignments: dict[tuple[int, str], int | None] | None = None
        asd_route_stats: dict[str, Any] = {}
        precomputed_route_result: tuple[dict[tuple[int, str], int | None], float, float, int, dict[str, Any]] | None = None
        route_pool: concurrent.futures.ThreadPoolExecutor | None = None
        route_fut: concurrent.futures.Future[
            tuple[dict[tuple[int, str], int | None], float, float, int, dict[str, Any]]
        ] | None = None

        def _run_asd_and_vision_routing(
            segs_for_routing: list[SpeechSegment],
        ) -> tuple[dict[tuple[int, str], int | None], float, float, int, dict[str, Any]]:
            assert raw_tracks is not None
            tr0 = time.monotonic()
            n_frames = int(raw_tracks.get("total_frames") or 0)
            turns = build_speaker_render_turns(segs_for_routing, total_frames=n_frames, fps=25.0)
            turns = [{**t, "audio_key": f"speaker_{str(t['speaker_id']).lower()}_dry.wav"} for t in turns]
            cands, _ = build_shot_routing_candidates(raw_tracks, turns, fps=25.0)
            asd_assign, ambiguous_cands, asd_st = classify_shots_by_asd(cands)

            if not ambiguous_cands:
                return asd_assign, 0.0, round(time.monotonic() - tr0, 2), 0, asd_st

            anchors = select_anchor_shots(ambiguous_cands, max_panels=24)
            if not anchors:
                return asd_assign, 0.0, round(time.monotonic() - tr0, 2), 0, asd_st

            sheet_jpg = build_contact_sheet_ffmpeg(anchors, ffmpeg_bin=settings.ffmpeg_bin)
            contact_sheet_path.write_bytes(sheet_jpg)
            _artifact("contact_sheet.jpg", contact_sheet_path)
            if qwen4_chat_fn is None:
                raise RuntimeError("Qwen4 Vision Tiebreak requires a configured `qwen4_chat_fn`.")
            vis_map, v_usd, _usage = assign_shots_with_qwen4(
                sheet_jpg,
                anchors,
                chat_fn=qwen4_chat_fn,
                speaker_visuals=speaker_visuals,
                speaker_casting=speaker_casting,
                reasoning_effort="low",
                log_cb=_log,
            )
            merged_assign = {**asd_assign, **vis_map}
            return merged_assign, v_usd, round(time.monotonic() - tr0, 2), len(anchors), asd_st

        if will_run_lipsync and raw_tracks is not None and segments:
            if single_gpu:
                _log("Running ASD-First Shot Routing + Qwen4 Vision Tiebreak while Qwen4 is hot (single-GPU mode)...")
                precomputed_route_result = _run_asd_and_vision_routing(segments)
            elif will_run_voice:
                _log("Launching ASD-First Shot Routing (Vision tiebreak only if ambiguous) in parallel with Stage 3 Voice...")
                route_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
                route_fut = route_pool.submit(_run_asd_and_vision_routing, segments)

        # Stage 3: Voice Synthesis (100% Open-Weight Fish Audio Drama 3 + OpenVoice v2)
        speaker_dry_tracks: dict[str, Path] = _discover_speaker_dry_tracks(job_dir)
        sub_artifacts: SubtitleArtifacts | None = None
        if will_run_voice:
            if _cancelled():
                raise PipelineCancelledError("Job cancelled before Stage 3 Voice")
            _stage(
                StageName.VOICE,
                StageStatus.RUNNING,
                15.0,
                f"Synthesizing {len(segments)} clauses (Fish Audio Drama 3 + OpenVoice v2)...",
            )
            tv0 = time.monotonic()

            def _resolve_speaker_ref_windows(
                all_speakers: set[str],
                ordered_segs: list[SpeechSegment],
            ) -> dict[str, list[list[float]]]:
                fallback_refs = build_speaker_reference_windows(ordered_segs, max_total_s=14.0)
                ref_windows: dict[str, list[list[float]]] = {}
                for spk in sorted(all_speakers):
                    h_ref = speaker_voice_refs.get(spk)
                    if isinstance(h_ref, (list, tuple)) and len(h_ref) >= 2 and float(h_ref[1]) - float(h_ref[0]) >= 0.6:
                        ref_windows[spk] = [[float(h_ref[0]), float(h_ref[1])]]
                    elif spk in fallback_refs and fallback_refs[spk]:
                        best_w = max(fallback_refs[spk], key=lambda w: float(w[1]) - float(w[0]))
                        ref_windows[spk] = [[float(best_w[0]), float(best_w[1])]]
                return ref_windows

            def _build_setup_b_anchors_openvoice(
                native_anchors: dict[str, tuple[Path, str]],
                ordered_segs: list[SpeechSegment],
            ) -> tuple[dict[str, tuple[bytes, str]], dict[str, Any]]:
                all_speakers = {((s or "SPEAKER_00").strip() or "SPEAKER_00") for s in native_anchors.keys()}
                ref_windows = _resolve_speaker_ref_windows(all_speakers, ordered_segs)
                if not ref_windows:
                    return {}, {"enabled": True, "clips_converted": 0, "skipped_reason": "no_clean_ref_windows"}

                clips_by_speaker: dict[str, list[tuple[str, bytes]]] = {}
                for spk, (anc_wav, _anc_txt) in native_anchors.items():
                    if not anc_wav.exists() or spk not in ref_windows:
                        continue
                    flac_b = _encode_wav_to_flac_bytes(
                        anc_wav,
                        sample_rate=24000,
                        ffmpeg_bin=settings.ffmpeg_bin,
                    )
                    clips_by_speaker[spk] = [(f"anchor_{spk}", flac_b)]

                if not clips_by_speaker:
                    return {}, {"enabled": True, "clips_converted": 0}

                _log(
                    f"Setup B Step 1/2: Adapting {len(clips_by_speaker)} target-language speaker anchor(s) "
                    f"via OpenVoice v2 (tau={options.voice_cloning_tau:.2f})..."
                )
                converted_map, vc_stats = gpu.convert_voices(
                    ref_windows,
                    clips_by_speaker,
                    stage_job_id=run_id,
                    fallback_video_bytes=video_bytes,
                    tau=float(options.voice_cloning_tau),
                )
                def _wav_yin_f0_hz(wav_p: Path) -> float:
                    """Zero-dep pure-Python/wave coarse YIN F0 check to reject shout-induced gender flips."""
                    try:
                        import array as _arr
                        import wave as _w

                        with _w.open(str(wav_p), "rb") as wf:
                            sr = wf.getframerate()
                            ch = wf.getnchannels()
                            raw = _arr.array("h")
                            raw.frombytes(wf.readframes(wf.getnframes()))
                        step = max(1, (sr // 8000) * ch)
                        x = [float(raw[i]) for i in range(0, len(raw), step)]
                        sr_d = sr / float(max(1, sr // 8000))
                        win = int(0.040 * sr_d)
                        hop = int(0.040 * sr_d)
                        min_l = max(2, int(sr_d / 350.0))
                        max_l = min(win // 2 - 2, int(sr_d / 65.0))
                        f0s: list[float] = []
                        for s_i in range(0, min(len(x) - win, int(sr_d * 5.0)), hop):
                            fr = x[s_i : s_i + win]
                            if sum(v * v for v in fr) / win < 2e4:
                                continue
                            mu = sum(fr) / win
                            fr = [v - mu for v in fr]
                            d_vals: list[float] = []
                            run_sum = 0.0
                            best_tau = 0
                            for tau in range(1, max_l + 1):
                                diff = sum((fr[k] - fr[k + tau]) ** 2 for k in range(win - max_l))
                                run_sum += diff
                                cmnd = diff * tau / max(run_sum, 1e-9)
                                d_vals.append(cmnd)
                            for idx_l in range(min_l - 1, len(d_vals)):
                                if d_vals[idx_l] < 0.18:
                                    k = idx_l
                                    while k + 1 < len(d_vals) and d_vals[k + 1] <= d_vals[k]:
                                        k += 1
                                    best_tau = k + 1
                                    break
                            if best_tau > 0:
                                f0s.append(sr_d / float(best_tau))
                        if len(f0s) >= 3:
                            f0s.sort()
                            return round(f0s[len(f0s) // 2], 1)
                    except Exception:
                        pass
                    return 0.0

                anchors_out: dict[str, tuple[bytes, str]] = {}
                anchors_dir = job_dir / "voice" / "anchors"
                anchors_dir.mkdir(parents=True, exist_ok=True)
                for spk, (anc_wav, anc_txt) in native_anchors.items():
                    conv_flac = converted_map.get(f"anchor_{spk}")
                    if conv_flac:
                        ov2_wav = anchors_dir / f"ov2_anchor_{spk}.wav"
                        _decode_mono_flac_to_wav(conv_flac, ov2_wav, ffmpeg_bin=settings.ffmpeg_bin)
                        # Guard against strained-shout timbre references shifting a male anchor into female pitch
                        f0_in = _wav_yin_f0_hz(anc_wav) if anc_wav.exists() else 0.0
                        f0_out = _wav_yin_f0_hz(ov2_wav)
                        if (
                            (f0_in > 60.0 and f0_in <= 165.0 and f0_out >= 200.0 and (f0_out - f0_in) >= 55.0)
                            or (f0_in >= 180.0 and f0_out > 60.0 and f0_out <= 145.0 and (f0_in - f0_out) >= 55.0)
                        ):
                            _log(
                                f"  [ov2-guard] {spk}: OpenVoice shifted anchor pitch {f0_in:.0f}Hz -> {f0_out:.0f}Hz "
                                "(strained ref); keeping clean gender-matched base anchor."
                            )
                            anchors_out[spk] = (anc_wav.read_bytes(), anc_txt)
                        else:
                            anchors_out[spk] = (ov2_wav.read_bytes(), anc_txt)
                vc_stats["enabled"] = True
                _log(
                    f"OpenVoice v2 built {len(anchors_out)}/{len(native_anchors)} target-language anchor(s) "
                    f"in {vc_stats.get('wall_s', vc_stats.get('convert_s', 0.0))}s "
                    f"(skipped={vc_stats.get('speakers_skipped', {})}, ${float(vc_stats.get('usd') or 0.0):.4f})."
                )
                return anchors_out, vc_stats

            def _synthesize_setup_b_fish_drama3(
                anchors: dict[str, tuple[bytes, str]],
                batches: list[Any],
                suffix: str,
            ) -> tuple[dict[int, Path], dict[str, Any]]:
                refs_payload = {
                    spk: {"wav_bytes": wav_b, "ref_text": ref_txt}
                    for spk, (wav_b, ref_txt) in anchors.items()
                }
                jobs_payload = [
                    {
                        "key": f"batch_{b.index:04d}{suffix}",
                        "speaker_id": b.speaker_id,
                        "text": b.text,
                        "delivery_style": (b.delivery_style or "").strip(),
                        "target_dur_s": max(0.25, float(b.duration)),
                    }
                    for b in batches
                ]
                _log(
                    f"Setup B Step 2/2: Synthesizing {len(jobs_payload)} clause batch(es) via "
                    f"Fish Audio Drama 3 (44.1 kHz, target->target cloning, suffix='{suffix or 'pass1'}')..."
                )
                audio_map, d3_stats = gpu.synthesize_drama3(
                    refs_payload,
                    jobs_payload,
                    max_workers=16,
                )
                raw_dir = job_dir / "voice" / "raw_segments"
                raw_dir.mkdir(parents=True, exist_ok=True)
                out_wavs: dict[int, Path] = {}
                for b in batches:
                    key = f"batch_{b.index:04d}{suffix}"
                    raw_b = audio_map.get(key)
                    if not raw_b:
                        raise RuntimeError(f"Fish Audio Drama 3 returned no audio for {key}")
                    dst_wav = raw_dir / f"seg_{b.index:04d}{suffix}.wav"
                    if len(raw_b) >= 12 and raw_b[:4] == b"RIFF" and raw_b[8:12] == b"WAVE":
                        dst_wav.write_bytes(raw_b)
                    else:
                        _decode_mono_flac_to_wav(raw_b, dst_wav, ffmpeg_bin=settings.ffmpeg_bin)
                    out_wavs[b.index] = dst_wav
                _log(
                    f"Fish Audio Drama 3 synthesized {len(out_wavs)} batch(es) "
                    f"({d3_stats.get('total_audio_s', 0.0)}s audio) in {d3_stats.get('wall_s', 0.0)}s "
                    f"(RTF={d3_stats.get('rtf', 0.0)}, ${float(d3_stats.get('usd') or 0.0):.4f})."
                )
                return out_wavs, d3_stats

            def _convert_aligned_clips_openvoice(
                clips: list[AlignedClip],
                ordered_segs: list[SpeechSegment],
            ) -> tuple[list[AlignedClip], dict[str, Any]]:
                all_speakers = {
                    ((c.speaker_id or "SPEAKER_00").strip() or "SPEAKER_00") for c in clips
                }
                ref_windows = _resolve_speaker_ref_windows(all_speakers, ordered_segs)
                if not ref_windows:
                    return clips, {"enabled": True, "clips_converted": 0, "skipped_reason": "no_clean_ref_windows"}

                clips_by_speaker: dict[str, list[tuple[str, bytes]]] = {}
                for clip in clips:
                    if not clip.audio_path.exists():
                        continue
                    spk = (clip.speaker_id or "SPEAKER_00").strip() or "SPEAKER_00"
                    key = f"clip_{clip.index:04d}"
                    flac_b = _encode_wav_to_flac_bytes(
                        clip.audio_path,
                        sample_rate=24000,
                        ffmpeg_bin=settings.ffmpeg_bin,
                    )
                    clips_by_speaker.setdefault(spk, []).append((key, flac_b))

                if not clips_by_speaker:
                    return clips, {"enabled": True, "clips_converted": 0}

                _log(
                    f"Adapting vocal timbre via OpenVoice v2 (MIT, tau={options.voice_cloning_tau:.2f}) "
                    f"across {len(clips_by_speaker)} speaker(s)..."
                )
                converted_map, vc_stats = gpu.convert_voices(
                    ref_windows,
                    clips_by_speaker,
                    stage_job_id=run_id,
                    fallback_video_bytes=video_bytes,
                    tau=float(options.voice_cloning_tau),
                )
                updated_clips: list[AlignedClip] = []
                for clip in clips:
                    key = f"clip_{clip.index:04d}"
                    conv_flac = converted_map.get(key)
                    if conv_flac:
                        cloned_wav = clip.audio_path.with_name(f"cloned_{clip.index:04d}.wav")
                        _decode_mono_flac_to_wav(conv_flac, cloned_wav, ffmpeg_bin=settings.ffmpeg_bin)
                        updated_clips.append(replace(clip, audio_path=cloned_wav))
                    else:
                        updated_clips.append(clip)
                vc_stats["enabled"] = True
                _log(
                    f"OpenVoice v2 adapted {vc_stats.get('clips_converted', 0)}/{len(clips)} clip(s) "
                    f"in {vc_stats.get('wall_s', vc_stats.get('convert_s', 0.0))}s "
                    f"(cloned={vc_stats.get('speakers_cloned', [])}, skipped={vc_stats.get('speakers_skipped', {})}, "
                    f"${float(vc_stats.get('usd') or 0.0):.4f})."
                )
                return updated_clips, vc_stats

            def _synthesize_stock_fish_anchors(
                anchor_specs: list[dict[str, Any]],
            ) -> tuple[dict[str, Path], dict[str, Any]]:
                _log(
                    f"Setup B Step 0/2: Synthesizing {len(anchor_specs)} stock native target-language base anchor(s) "
                    "via Fish Audio Drama 3 (zero-ref, zero GCP TTS)..."
                )
                audio_map, st_stats = gpu.synthesize_drama3_stock_anchors(
                    anchor_specs,
                    max_workers=8,
                )
                anc_dir = job_dir / "voice" / "anchors"
                anc_dir.mkdir(parents=True, exist_ok=True)
                out_paths: dict[str, Path] = {}
                for spk, raw_b in audio_map.items():
                    dst = anc_dir / f"stock_anchor_{spk}.wav"
                    if len(raw_b) >= 12 and raw_b[:4] == b"RIFF" and raw_b[8:12] == b"WAVE":
                        dst.write_bytes(raw_b)
                    else:
                        _decode_mono_flac_to_wav(raw_b, dst, ffmpeg_bin=settings.ffmpeg_bin)
                    out_paths[spk] = dst
                _log(
                    f"Fish Audio Drama 3 generated {len(out_paths)} stock target-language base anchor(s) "
                    f"in {st_stats.get('wall_s', 0.0)}s (${float(st_stats.get('usd') or 0.0):.4f})."
                )
                return out_paths, st_stats

            def _rewrite_feedback_qwen4(
                flagged_batches: list[dict[str, Any]],
            ) -> tuple[dict[int, str], float]:
                assert qwen4_chat_fn is not None
                return rewrite_out_of_band_batches_with_qwen4(
                    flagged_batches,
                    chat_fn=qwen4_chat_fn,
                    target_lang=options.target_lang,
                    accent=options.accent,
                    accent_style_prompt=options.accent_style_prompt,
                    log_cb=_log,
                )

            can_setup_b = (
                options.enable_voice_cloning
                and options.voice_cloning_engine == "fish_drama3_hybrid"
                and hasattr(gpu, "convert_voices")
                and hasattr(gpu, "synthesize_drama3")
            )
            use_voice_converter = (
                _convert_aligned_clips_openvoice
                if (options.enable_voice_cloning and not can_setup_b and hasattr(gpu, "convert_voices"))
                else None
            )

            voice_res = run_voice_synthesis(
                segments,
                bg_wav if bg_wav.exists() else None,
                job_dir,
                target_lang=options.target_lang,
                accent=options.accent,
                accent_style_prompt=options.accent_style_prompt,
                speaker_casting=speaker_casting,
                enable_duration_feedback=enable_duration_feedback,
                multi_speaker=options.multi_speaker,
                mix_room_tone=options.mix_room_tone,
                target_lufs=options.target_lufs,
                total_duration_s=duration_s,
                voice_converter=use_voice_converter,
                hybrid_anchor_builder=_build_setup_b_anchors_openvoice if can_setup_b else None,
                hybrid_batch_synthesizer=_synthesize_setup_b_fish_drama3,
                stock_anchor_synthesizer=_synthesize_stock_fish_anchors,
                feedback_rewriter=_rewrite_feedback_qwen4 if qwen4_chat_fn is not None else None,
                speaker_f0_hz=dict((asr_diarization or {}).get("speaker_f0_hz") or {}) or None,
                source_vocal_rms_10hz_db=source_vocal_rms_10hz_db,
                settings=settings,
                log_cb=_log,
            )
            voice_wall_s = round(time.monotonic() - tv0, 2)
            speaker_dry_tracks = dict(voice_res.speaker_dry_tracks_by_id or voice_res.speaker_dry_tracks)
            for spk_wav in speaker_dry_tracks.values():
                if spk_wav.exists():
                    _artifact(spk_wav.name, spk_wav)
            _artifact("dubbed_audio.wav", voice_res.dubbed_audio_wav)
            _artifact("dubbed_vocals_dry.wav", voice_res.dubbed_vocals_dry_wav)

            segments = _attach_placed_timestamps(
                segments,
                voice_res.aligned_clips,
                segment_placements=voice_res.segment_placements,
                updated_segment_texts=voice_res.updated_segment_texts,
            )
            _segments(segments)

            if options.enable_subtitles and segments:
                sub_artifacts = generate_subtitle_files(
                    segments,
                    job_dir,
                    aligned_clips=voice_res.aligned_clips or None,
                    include_speaker_labels=options.multi_speaker or len(speaker_dry_tracks) > 1,
                )
                for p in (
                    sub_artifacts.target_srt,
                    sub_artifacts.target_vtt,
                    sub_artifacts.source_srt,
                    sub_artifacts.source_vtt,
                ):
                    if p and p.exists():
                        _artifact(p.name, p)

            vc_gpu_s = float(voice_res.voice_cloning_stats.get("wall_s") or voice_res.voice_cloning_stats.get("convert_s") or 0.0)
            vc_gpu_usd = float(voice_res.voice_cloning_stats.get("usd") or 0.0)
            telemetry.vertex_tts_cost_usd = round(
                telemetry.vertex_tts_cost_usd + voice_res.estimated_cost_usd, 5
            )
            if vc_gpu_s > 0.0:
                telemetry.l4_gpu_s = round(telemetry.l4_gpu_s + vc_gpu_s, 2)
            _telemetry(telemetry)
            metrics["timings"]["voice_s"] = voice_wall_s
            metrics["timings"]["voice_clone_s"] = round(vc_gpu_s, 2)
            metrics["costs_usd"]["voice"] = round(voice_res.estimated_cost_usd, 5)
            metrics["costs_usd"]["voice_clone_gpu"] = round(vc_gpu_usd, 5)
            metrics["voice_feedback"] = voice_res.feedback_stats
            metrics["voice_cloning"] = voice_res.voice_cloning_stats

            _stage(
                StageName.VOICE,
                StageStatus.COMPLETED,
                100.0,
                f"Synthesized & mastered {len(segments)} clauses in {voice_wall_s:.1f}s",
            )
            if stop_after == StageName.VOICE:
                return PipelineArtifacts(
                    source_mp4=source_video,
                    bg_stem_wav=bg_wav if bg_wav.exists() else None,
                    dubbed_audio_wav=dubbed_wav if dubbed_wav.exists() else None,
                    dubbed_vocals_dry_wav=dubbed_vocals_dry_wav if dubbed_vocals_dry_wav.exists() else None,
                    speaker_dry_tracks=speaker_dry_tracks,
                    segments=segments,
                    speaker_casting=speaker_casting,
                    speaker_visuals=speaker_visuals,
                    subtitles_target_srt=sub_artifacts.target_srt if sub_artifacts else None,
                    subtitles_target_vtt=sub_artifacts.target_vtt if sub_artifacts else None,
                    subtitles_source_srt=sub_artifacts.source_srt if sub_artifacts else None,
                    subtitles_source_vtt=sub_artifacts.source_vtt if sub_artifacts else None,
                    paused_for_review=True,
                    telemetry=telemetry,
                    metrics=metrics,
                )

        # =====================================================================
        # PHASE 3: Resolve Final Vision Render Jobs + 1x H100 Render + Remux
        # =====================================================================
        if will_run_lipsync:
            if _cancelled():
                raise PipelineCancelledError("Job cancelled before Stage 4 Lip-Sync")
            _stage(
                StageName.LIPSYNC,
                StageStatus.RUNNING,
                15.0,
                f"Direct Vision Routing + TBDub V1.1 on {gpu.backend_name}...",
            )

            # Collect precomputed (single-GPU) or overlapped ASD+Vision routing
            if precomputed_route_result is not None:
                vision_assignments, v_usd, v_wall_s, n_anchors, asd_route_stats = precomputed_route_result
            elif route_fut is not None:
                try:
                    vision_assignments, v_usd, v_wall_s, n_anchors, asd_route_stats = route_fut.result()
                finally:
                    if route_pool is not None:
                        route_pool.shutdown(wait=False)
            elif raw_tracks is not None and segments:
                vision_assignments, v_usd, v_wall_s, n_anchors, asd_route_stats = _run_asd_and_vision_routing(segments)
            else:
                vision_assignments, v_usd, v_wall_s, n_anchors, asd_route_stats = {}, 0.0, 0.0, 0, {}

            telemetry.vertex_director_cost_usd = round(telemetry.vertex_director_cost_usd + v_usd, 5)
            metrics["timings"]["vision_route_s"] = v_wall_s
            metrics["costs_usd"]["vision_route"] = v_usd
            metrics["vision_anchor_shots"] = n_anchors
            metrics["asd_routing"] = {
                k: v for k, v in asd_route_stats.items() if k != "per_shot"
            }

            assert raw_tracks is not None
            n_frames = int(raw_tracks.get("total_frames") or 0)
            final_turns = _attach_audio_keys(
                build_speaker_render_turns(segments, total_frames=n_frames, fps=25.0),
                speaker_dry_tracks,
            )
            final_cands, _ = build_shot_routing_candidates(raw_tracks, final_turns, fps=25.0)
            render_jobs, route_stats = resolve_render_jobs_from_vision(
                final_cands,
                vision_assignments or {},
                total_frames=n_frames,
                cut_indices=raw_tracks.get("cut_indices") or raw_tracks.get("cuts") or [],
            )
            metrics["routing"] = {**route_stats, **metrics["asd_routing"]}
            _log(
                f"ASD-First Shot Routing resolved {len(render_jobs)} span(s) "
                f"(asd_shots={asd_route_stats.get('asd_resolved_shots', 0)}, "
                f"asd_render={asd_route_stats.get('asd_rendered_pairs', 0)}, "
                f"asd_skip={asd_route_stats.get('asd_skipped_pairs', 0)}, "
                f"vision_tiebreak={n_anchors}, ${v_usd:.4f})."
            )

            # Encode only the needed dry tracks to compact lossless FLAC for H100 upload
            needed_keys = {str(rj["audio_key"]) for rj in render_jobs}
            audio_flac_map: dict[str, bytes] = {}
            for akey in sorted(needed_keys):
                wav_path = job_dir / akey
                if not wav_path.exists():
                    wav_path = dubbed_vocals_dry_wav if dubbed_vocals_dry_wav.exists() else dubbed_wav
                audio_flac_map[akey] = _encode_wav_to_flac_bytes(wav_path, ffmpeg_bin=settings.ffmpeg_bin)

            tr_gpu0 = time.monotonic()
            silent_mp4 = job_dir / "lipsync_silent.mp4"
            if render_jobs:
                silent_mp4_bytes, render_stats = gpu.render(
                    render_jobs,
                    audio_flac_map,
                    stage_job_id=run_id,
                    video_bytes=video_bytes,
                )
                silent_mp4.write_bytes(silent_mp4_bytes)
                video_for_remux = silent_mp4
            else:
                render_stats = {
                    "spans_rendered": 0,
                    "num_clips": 0,
                    "wall_total_s": 0.0,
                    "actual_run_usd": 0.0,
                    "frames": n_frames,
                }
                video_for_remux = source_video
            render_wall_s = round(time.monotonic() - tr_gpu0, 2)

            # Final lossless AAC + soft/burned subtitle remux
            t_remux0 = time.monotonic()
            srt_path = job_dir / "subtitles_target.srt"
            remux_high_quality_audio(
                video_for_remux,
                dubbed_wav,
                final_mp4,
                subtitle_srt=srt_path if (options.enable_subtitles and srt_path.exists()) else None,
                burn_subtitles=options.burn_subtitles,
                subtitle_lang=options.target_lang,
                ffmpeg_bin=settings.ffmpeg_bin,
            )
            silent_mp4.unlink(missing_ok=True)
            remux_s = round(time.monotonic() - t_remux0, 2)

            telemetry.spans_rendered = int(render_stats.get("spans_rendered", len(render_jobs)))
            telemetry.l4_gpu_s = round(
                telemetry.l4_gpu_s + float(render_stats.get("wall_total_s") or render_wall_s), 2
            )
            _telemetry(telemetry)
            _artifact("final_dubbed.mp4", final_mp4)

            metrics["timings"]["render_s"] = render_wall_s
            metrics["timings"]["remux_s"] = remux_s
            metrics["costs_usd"]["render_gpu"] = float(render_stats.get("actual_run_usd") or 0.0)
            metrics["render_stats"] = render_stats

            _stage(
                StageName.LIPSYNC,
                StageStatus.COMPLETED,
                100.0,
                f"Rendered {telemetry.spans_rendered} span(s) in {render_wall_s:.1f}s + AAC remux",
            )

    finally:
        if prepare_staged_remote:
            gpu.cleanup(run_id)

    total_wall_s = round(time.monotonic() - t_pipe0, 2)
    total_usd = round(sum(float(v) for v in metrics["costs_usd"].values()), 5)
    metrics["timings"]["total_wall_s"] = total_wall_s
    metrics["costs_usd"]["total"] = total_usd
    metrics["rt_multiple"] = round(duration_s / max(0.01, total_wall_s), 2)
    metrics["usd_per_min"] = round(total_usd / max(0.01, duration_s / 60.0), 4)
    if hasattr(gpu, "get_timeline"):
        try:
            metrics["gantt_events"] = gpu.get_timeline()
        except Exception:
            pass

    return PipelineArtifacts(
        source_mp4=source_video,
        bg_stem_wav=bg_wav if bg_wav.exists() else None,
        dubbed_audio_wav=dubbed_wav if dubbed_wav.exists() else None,
        dubbed_vocals_dry_wav=dubbed_vocals_dry_wav if dubbed_vocals_dry_wav.exists() else None,
        speaker_dry_tracks=speaker_dry_tracks,
        final_dubbed_mp4=final_mp4 if final_mp4.exists() else None,
        segments=segments,
        speaker_casting=speaker_casting,
        speaker_visuals=speaker_visuals,
        subtitles_target_srt=(job_dir / "subtitles_target.srt") if (job_dir / "subtitles_target.srt").exists() else None,
        subtitles_target_vtt=(job_dir / "subtitles_target.vtt") if (job_dir / "subtitles_target.vtt").exists() else None,
        subtitles_source_srt=(job_dir / "subtitles_source.srt") if (job_dir / "subtitles_source.srt").exists() else None,
        subtitles_source_vtt=(job_dir / "subtitles_source.vtt") if (job_dir / "subtitles_source.vtt").exists() else None,
        paused_for_review=False,
        telemetry=telemetry,
        metrics=metrics,
    )
