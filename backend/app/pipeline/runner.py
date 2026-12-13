"""End-to-end 4-stage pipeline orchestrator for DubSync Studio v3 (Granular Step Control + C++20/CUDA)."""

from __future__ import annotations

import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from app.config import Settings
from app.pipeline.audio_utils import (
    AlignedClip,
    assemble_timeline_and_mix,
    extract_audio_wav,
    probe_media_duration,
    remux_high_quality_audio,
    run_ffmpeg,
)
from app.pipeline.director import apply_segments_override, run_hydrogen_director
from app.pipeline.lipsync import run_lipsync
from app.pipeline.multispeaker import build_speaker_profiles, isolate_speaker_audio_track
from app.pipeline.stems import (
    BS_ROFORMER_CHECKPOINT,
    CROWD_ROFORMER_CHECKPOINT,
    run_stem_separation,
)
from app.pipeline.subtitles import SubtitleArtifacts, generate_subtitle_files
from app.pipeline.voice import generate_speaker_voice_previews, run_voice_synthesis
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
    voice_previews: list[VoicePreviewRecord] = field(default_factory=list)
    dubbed_vocals_dry_wav: Path | None = None
    speaker_dry_tracks: dict[str, Path] = field(default_factory=dict)
    subtitles_target_srt: Path | None = None
    subtitles_target_vtt: Path | None = None
    subtitles_source_srt: Path | None = None
    subtitles_source_vtt: Path | None = None
    paused_for_review: bool = False
    telemetry: JobTelemetry = field(default_factory=JobTelemetry)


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

    # Stage 1: Stems
    if _should_run(StageName.STEMS, start_from, stop_after):
        if cancel_check():
            raise PipelineCancelledError("Job cancelled before Stage 1")
        stage_cb(StageName.STEMS, StageStatus.RUNNING, 15.0, "[MOCK] 2-pass separation (BS-RoFormer + Crowd)")
        log_cb(f"[MOCK] Stage 1: Simulating C++20 2-pass separation ({BS_ROFORMER_CHECKPOINT} -> {CROWD_ROFORMER_CHECKPOINT})...")
        time.sleep(0.05)
        if has_ffmpeg:
            try:
                extract_audio_wav(source_video, vocals_wav, ffmpeg_bin=settings.ffmpeg_bin)
                run_ffmpeg(
                    [
                        "-f", "lavfi",
                        "-i", f"anoisesrc=d={duration_s:.3f}:c=pink:r=44100:a=0.008",
                        "-ac", "2", "-c:a", "pcm_s16le", str(bg_wav),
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
        stage_cb(StageName.STEMS, StageStatus.COMPLETED, 100.0, "[MOCK] Foreground speech + BG stems ready")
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
    if _should_run(StageName.DIRECTOR, start_from, stop_after):
        if cancel_check():
            raise PipelineCancelledError("Job cancelled before Stage 2")
        stage_cb(StageName.DIRECTOR, StageStatus.RUNNING, 30.0, f"[MOCK] Gemini 4 Hydrogen ({options.source_lang} -> {options.target_lang})")
        log_cb(f"[MOCK] Stage 2: Directing video+audio via {settings.vertex_hydrogen_model}...")
        time.sleep(0.05)
        if options.segments_override:
            segments = apply_segments_override(options.segments_override)
        else:
            mid = round(duration_s * 0.45, 2)
            pause_end = round(min(duration_s * 0.55, mid + 0.35), 2)
            base_segments = [
                SpeechSegment(
                    index=0, start=0.1, end=max(0.5, mid),
                    text="Welcome to DubSync Studio.",
                    speaker_id="SPEAKER_00",
                    speaker_slot="left" if options.multi_speaker else "auto",
                ),
                SpeechSegment(
                    index=1, start=max(0.6, pause_end), end=max(1.2, round(duration_s - 0.1, 2)),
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
            if options.multi_speaker:
                speaker_casting["SPEAKER_01"] = f"Adult female, late 20s, bright expressive alto, natural conversational pace, authentic native {options.accent}."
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
        stage_cb(StageName.VOICE, StageStatus.RUNNING, 35.0, f"[MOCK] Gemini 3.8 Flash-Lite TTS ({options.target_lufs:.0f} LUFS)")
        log_cb(f"[MOCK] Stage 3: Simulating Vertex {settings.vertex_tts_model} + surgical BG mix...")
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
                            "-f", "lavfi",
                            "-i", f"sine=frequency={freq}:duration={clip_dur:.3f}:sample_rate=44100",
                            "-af", "volume=-14dB,afade=t=in:d=0.02,afade=t=out:st=0.2:d=0.05",
                            "-ac", "2", "-c:a", "pcm_s16le", str(clip_wav),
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
                if options.multi_speaker:
                    profiles = build_speaker_profiles(segments, multi_speaker=True)
                    for spk_id, profile in profiles.items():
                        slot_key = profile.speaker_slot if profile.speaker_slot in ("left", "right") else spk_id.lower()
                        spk_dry = job_dir / f"speaker_{slot_key}_dry.wav"
                        isolate_speaker_audio_track(
                            spk_id, mock_clips, segments,
                            total_duration_s=duration_s, output_wav=spk_dry,
                            target_lufs=options.target_lufs, ffmpeg_bin=settings.ffmpeg_bin,
                        )
                        speaker_dry_tracks[slot_key] = spk_dry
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
                segments, job_dir, aligned_clips=mock_clips or None,
                include_speaker_labels=options.multi_speaker,
            )
            for p in (sub_artifacts.target_srt, sub_artifacts.target_vtt, sub_artifacts.source_srt, sub_artifacts.source_vtt):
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
                subtitles_target_srt=sub_artifacts.target_srt if sub_artifacts else None,
                subtitles_target_vtt=sub_artifacts.target_vtt if sub_artifacts else None,
                subtitles_source_srt=sub_artifacts.source_srt if sub_artifacts else None,
                subtitles_source_vtt=sub_artifacts.source_vtt if sub_artifacts else None,
                paused_for_review=True,
                telemetry=telemetry,
            )

    # Stage 4: Lip-sync
    if _should_run(StageName.LIPSYNC, start_from, stop_after):
        if cancel_check():
            raise PipelineCancelledError("Job cancelled before Stage 4")
        stage_cb(StageName.LIPSYNC, StageStatus.RUNNING, 40.0, "[MOCK] Alibaba TBDub V1.1 C++20/CUDA")
        log_cb("[MOCK] Stage 4: Simulating C++20/CUDA TBDub V1.1 + AAC remux...")
        time.sleep(0.05)
        srt_path = job_dir / "subtitles_target.srt"
        if has_ffmpeg and dubbed_wav.exists():
            try:
                remux_high_quality_audio(
                    source_video, dubbed_wav, final_mp4,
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
) -> PipelineArtifacts:
    """Execute the single commercial-safe 4-stage DubSync Studio v3 pipeline with full step control."""
    _stage = stage_cb or (lambda *_args: None)
    _log = log_cb or (lambda *_args: None)
    _segs = segments_cb or (lambda *_args: None)
    _cast = casting_cb or (lambda *_args: None)
    _tel = telemetry_cb or (lambda *_args: None)
    _cancelled = cancel_check or (lambda: False)
    _artifact = artifact_cb or (lambda *_args: None)
    _previews = voice_previews_cb or (lambda *_args: None)

    if settings.mock_pipeline:
        return _run_mock_pipeline(
            source_video, job_dir, options, settings,
            _stage, _log, _segs, _cast, _tel, _cancelled, _artifact, _previews,
            initial_segments=initial_segments, initial_casting=initial_casting,
        )

    total_duration_s = probe_media_duration(source_video, ffprobe_bin=settings.ffprobe_bin)
    start_from = options.start_from_stage
    stop_after = options.stop_after_stage
    telemetry = initial_telemetry.model_copy(deep=True) if initial_telemetry else JobTelemetry()
    telemetry.engine_mode = (
        "cpp20_cuda_l4" if (settings.stems_cpp_bin.exists() and settings.tbdub_cpp_bin.exists())
        else "python_fallback"
    )

    vocals_wav = job_dir / "vocals_stem.wav"
    bg_wav = job_dir / "bg_stem.wav"
    dubbed_wav = job_dir / "dubbed_audio.wav"
    dubbed_vocals_dry_wav = job_dir / "dubbed_vocals_dry.wav"
    final_mp4 = job_dir / "final_dubbed.mp4"

    # Stage 1: 2-Pass Surgical Audio Separation (Zero-PyTorch C++20/CUDA `dubsync_stems`)
    if _should_run(StageName.STEMS, start_from, stop_after):
        if _cancelled():
            raise PipelineCancelledError("Job cancelled before Stage 1")
        _stage(StageName.STEMS, StageStatus.RUNNING, 10.0, "2-pass RoFormer separation (C++20/CUDA)")
        t_s1 = time.monotonic()
        try:
            stems = run_stem_separation(source_video, job_dir, settings=settings, log_cb=_log)
            gpu_dt = time.monotonic() - t_s1
            telemetry.l4_gpu_s = round(telemetry.l4_gpu_s + gpu_dt, 2)
            telemetry.l4_estimated_cost_usd = round(telemetry.l4_gpu_s * (0.85 / 3600.0), 4)
            telemetry.ambience_leveler_applied = stems.ambience_leveler_applied
            telemetry.music_rms_db = stems.music_rms_db
            telemetry.crowd_rms_db = stems.crowd_rms_db
            _artifact("vocals_stem.wav", stems.vocals_wav)
            _artifact("bg_stem.wav", stems.bg_wav)
            _tel(telemetry)
            level_note = " + ambience leveled" if stems.ambience_leveler_applied else ""
            _stage(StageName.STEMS, StageStatus.COMPLETED, 100.0, f"Foreground speech + Music/SFX/Crowd BG{level_note}")
        except Exception as exc:
            _stage(StageName.STEMS, StageStatus.FAILED, 0.0, str(exc))
            raise
        if stop_after == StageName.STEMS:
            return PipelineArtifacts(
                source_mp4=source_video, vocals_stem_wav=vocals_wav, bg_stem_wav=bg_wav,
                paused_for_review=True, telemetry=telemetry,
            )

    # Stage 2: Unified Native Video+Audio Director (Vertex AI Gemini 4 Hydrogen, 0 MB GPU VRAM)
    directed_segments: list[SpeechSegment] = list(initial_segments or [])
    speaker_casting: dict[str, str] = dict(initial_casting or {})
    locked_voice_ids: dict[str, str] = {
        k: v for k, v in (initial_locked_voice_ids or {}).items() if k and v
    }
    if _should_run(StageName.DIRECTOR, start_from, stop_after):
        if _cancelled():
            raise PipelineCancelledError("Job cancelled before Stage 2")
        _stage(StageName.DIRECTOR, StageStatus.RUNNING, 15.0, f"Directing {options.source_lang} -> {options.target_lang} ({settings.vertex_hydrogen_model})")
        try:
            director_res = run_hydrogen_director(
                source_video,
                job_dir,
                source_lang=options.source_lang,
                target_lang=options.target_lang,
                accent=options.accent,
                accent_style_prompt=options.accent_style_prompt,
                multi_speaker=options.multi_speaker,
                segments_override=options.segments_override,
                settings=settings,
                log_cb=_log,
            )
            directed_segments = director_res.segments
            if director_res.speaker_casting:
                speaker_casting = director_res.speaker_casting
            _segs(directed_segments)
            _cast(speaker_casting)
            telemetry.vertex_director_cost_usd = round(director_res.estimated_cost_usd, 5)
            _tel(telemetry)
            voice_previews: list[VoicePreviewRecord] = []
            if stop_after == StageName.DIRECTOR and directed_segments:
                _stage(
                    StageName.DIRECTOR,
                    StageStatus.RUNNING,
                    85.0,
                    "Generating playable per-speaker voice auditions...",
                )
                try:
                    voice_previews, preview_files, prev_usd = generate_speaker_voice_previews(
                        directed_segments,
                        job_dir,
                        target_lang=options.target_lang,
                        accent=options.accent,
                        accent_style_prompt=options.accent_style_prompt,
                        speaker_casting=speaker_casting,
                        multi_speaker=options.multi_speaker,
                        settings=settings,
                        log_cb=_log,
                    )
                    for pname, ppath in preview_files:
                        _artifact(pname, ppath)
                    for vp in voice_previews:
                        if vp.voice_id:
                            locked_voice_ids[vp.speaker_id] = vp.voice_id
                    _previews(voice_previews)
                    telemetry.vertex_tts_cost_usd = round(telemetry.vertex_tts_cost_usd + prev_usd, 5)
                    _tel(telemetry)
                except Exception as prev_exc:
                    _log(f"Warning: auto voice audition preview skipped ({prev_exc}); regenerate from UI.")
            _stage(
                StageName.DIRECTOR,
                StageStatus.COMPLETED,
                100.0,
                f"Directed {len(directed_segments)} clauses ({len(speaker_casting)} casting profile(s))",
            )
        except Exception as exc:
            _stage(StageName.DIRECTOR, StageStatus.FAILED, 0.0, str(exc))
            raise
        if stop_after == StageName.DIRECTOR:
            return PipelineArtifacts(
                source_mp4=source_video,
                vocals_stem_wav=vocals_wav if vocals_wav.exists() else None,
                bg_stem_wav=bg_wav if bg_wav.exists() else None,
                segments=directed_segments,
                speaker_casting=speaker_casting,
                voice_previews=voice_previews,
                paused_for_review=True,
                telemetry=telemetry,
            )

    # Stage 3: Native Voice Design & Studio Mastering (Vertex AI Gemini 3.8 Flash-Lite TTS)
    speaker_dry_tracks: dict[str, Path] = {}
    for slot_key in ("left", "right"):
        p = job_dir / f"speaker_{slot_key}_dry.wav"
        if p.exists():
            speaker_dry_tracks[slot_key] = p

    sub_artifacts: SubtitleArtifacts | None = None
    if _should_run(StageName.VOICE, start_from, stop_after):
        if _cancelled():
            raise PipelineCancelledError("Job cancelled before Stage 3")
        if not directed_segments:
            raise RuntimeError("Stage 3 requires directed segments from Stage 2 (or edited plan).")
        _stage(StageName.VOICE, StageStatus.RUNNING, 10.0, f"Synthesizing native voices ({settings.vertex_tts_model}) + surgical BG mix")
        try:
            voice_res = run_voice_synthesis(
                directed_segments,
                bg_wav if bg_wav.exists() else None,
                job_dir,
                target_lang=options.target_lang,
                accent=options.accent,
                accent_style_prompt=options.accent_style_prompt,
                speaker_casting=speaker_casting,
                locked_voice_ids=locked_voice_ids or None,
                cleanup_locked_voices=(stop_after != StageName.VOICE),
                multi_speaker=options.multi_speaker,
                mix_room_tone=options.mix_room_tone,
                target_lufs=options.target_lufs,
                total_duration_s=total_duration_s,
                settings=settings,
                log_cb=_log,
            )
            speaker_dry_tracks = dict(voice_res.speaker_dry_tracks)
            directed_segments = _attach_placed_timestamps(
                directed_segments,
                voice_res.aligned_clips,
                segment_placements=voice_res.segment_placements,
                updated_segment_texts=voice_res.updated_segment_texts,
            )
            _segs(directed_segments)
            _artifact("dubbed_audio.wav", voice_res.dubbed_audio_wav)
            _artifact("dubbed_vocals_dry.wav", voice_res.dubbed_vocals_dry_wav)
            for p in speaker_dry_tracks.values():
                if p.exists():
                    _artifact(p.name, p)

            if options.enable_subtitles:
                sub_artifacts = generate_subtitle_files(
                    directed_segments,
                    job_dir,
                    aligned_clips=voice_res.aligned_clips,
                    segment_placements=voice_res.segment_placements,
                    include_speaker_labels=options.multi_speaker,
                )
                for p in (sub_artifacts.target_srt, sub_artifacts.target_vtt, sub_artifacts.source_srt, sub_artifacts.source_vtt):
                    if p and p.exists():
                        _artifact(p.name, p)
                _log("Generated 4 zero-cost subtitle files (.srt/.vtt) from Stage 2 & Stage 3 timestamps.")

            telemetry.vertex_tts_cost_usd = round(voice_res.estimated_cost_usd, 5)
            _tel(telemetry)
            _stage(StageName.VOICE, StageStatus.COMPLETED, 100.0, f"Mastered {len(voice_res.aligned_clips)} clauses ({options.target_lufs:.0f} LUFS)")
        except Exception as exc:
            _stage(StageName.VOICE, StageStatus.FAILED, 0.0, str(exc))
            raise
        if stop_after == StageName.VOICE:
            return PipelineArtifacts(
                source_mp4=source_video,
                vocals_stem_wav=vocals_wav if vocals_wav.exists() else None,
                bg_stem_wav=bg_wav if bg_wav.exists() else None,
                dubbed_audio_wav=dubbed_wav,
                dubbed_vocals_dry_wav=dubbed_vocals_dry_wav,
                speaker_dry_tracks=speaker_dry_tracks,
                segments=directed_segments,
                speaker_casting=speaker_casting,
                subtitles_target_srt=sub_artifacts.target_srt if sub_artifacts else None,
                subtitles_target_vtt=sub_artifacts.target_vtt if sub_artifacts else None,
                subtitles_source_srt=sub_artifacts.source_srt if sub_artifacts else None,
                subtitles_source_vtt=sub_artifacts.source_vtt if sub_artifacts else None,
                paused_for_review=True,
                telemetry=telemetry,
            )

    # Stage 4: Visual Dubbing & Remux (Zero-PyTorch C++20/CUDA `dubsync_tbdub`)
    if _should_run(StageName.LIPSYNC, start_from, stop_after):
        if _cancelled():
            raise PipelineCancelledError("Job cancelled before Stage 4")
        if not dubbed_wav.exists():
            raise RuntimeError("Stage 4 requires dubbed_audio.wav from Stage 3.")
        pass_label = "active-span [LEFT]+[RIGHT]" if options.multi_speaker else "active-span [AUTO]"
        _stage(StageName.LIPSYNC, StageStatus.RUNNING, 10.0, f"Alibaba TBDub V1.1 C++20/CUDA ({pass_label})")
        t_s4 = time.monotonic()
        srt_path = job_dir / "subtitles_target.srt"
        try:
            lipsync_res = run_lipsync(
                source_video,
                dubbed_wav,
                job_dir,
                segments=directed_segments,
                settings=settings,
                lipsync_audio_wav=dubbed_vocals_dry_wav if dubbed_vocals_dry_wav.exists() else dubbed_wav,
                multi_speaker=options.multi_speaker,
                speaker_dry_tracks=speaker_dry_tracks,
                subtitle_srt=srt_path if (options.enable_subtitles and srt_path.exists()) else None,
                burn_subtitles=options.burn_subtitles,
                subtitle_lang=options.target_lang,
                log_cb=_log,
                progress_cb=lambda pct, msg: _stage(StageName.LIPSYNC, StageStatus.RUNNING, pct, msg),
            )
            gpu_dt = time.monotonic() - t_s4
            telemetry.l4_gpu_s = round(telemetry.l4_gpu_s + gpu_dt, 2)
            telemetry.l4_estimated_cost_usd = round(telemetry.l4_gpu_s * (0.85 / 3600.0), 4)
            telemetry.spans_rendered = lipsync_res.spans_rendered
            _artifact("final_dubbed.mp4", lipsync_res.final_video_mp4)
            _tel(telemetry)
            _stage(
                StageName.LIPSYNC,
                StageStatus.COMPLETED,
                100.0,
                f"TBDub V1.1 complete ({lipsync_res.spans_rendered} span(s), {lipsync_res.peak_vram_gib:.1f} GiB) + AAC remux",
            )
        except Exception as exc:
            _stage(StageName.LIPSYNC, StageStatus.FAILED, 0.0, str(exc))
            raise

    return PipelineArtifacts(
        source_mp4=source_video,
        vocals_stem_wav=vocals_wav if vocals_wav.exists() else None,
        bg_stem_wav=bg_wav if bg_wav.exists() else None,
        dubbed_audio_wav=dubbed_wav if dubbed_wav.exists() else None,
        dubbed_vocals_dry_wav=dubbed_vocals_dry_wav if dubbed_vocals_dry_wav.exists() else None,
        speaker_dry_tracks=speaker_dry_tracks,
        final_dubbed_mp4=final_mp4 if final_mp4.exists() else None,
        segments=directed_segments,
        speaker_casting=speaker_casting,
        subtitles_target_srt=(job_dir / "subtitles_target.srt") if (job_dir / "subtitles_target.srt").exists() else None,
        subtitles_target_vtt=(job_dir / "subtitles_target.vtt") if (job_dir / "subtitles_target.vtt").exists() else None,
        subtitles_source_srt=(job_dir / "subtitles_source.srt") if (job_dir / "subtitles_source.srt").exists() else None,
        subtitles_source_vtt=(job_dir / "subtitles_source.vtt") if (job_dir / "subtitles_source.vtt").exists() else None,
        paused_for_review=False,
        telemetry=telemetry,
    )
