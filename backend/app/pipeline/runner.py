"""End-to-end 5-stage pipeline orchestrator with real GPU and CPU mock-mode support."""

from __future__ import annotations

import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from app.config import Settings
from app.pipeline.asr import run_asr_alignment
from app.pipeline.audio_utils import (
    AlignedClip,
    assemble_timeline_and_mix,
    extract_audio_wav,
    probe_media_duration,
    remux_high_quality_audio,
    run_ffmpeg,
)
from app.pipeline.lipsync import run_lipsync
from app.pipeline.multispeaker import build_speaker_profiles, run_speaker_diarization_hook
from app.pipeline.stems import run_stem_separation
from app.pipeline.subtitles import SubtitleArtifacts, generate_subtitle_files
from app.pipeline.translate import apply_segments_override, run_translation
from app.pipeline.voice import run_voice_synthesis
from app.schemas import PipelineOptions, SpeechSegment, StageName, StageStatus

StageCallback = Callable[[StageName, StageStatus, float, str], None]
LogCallback = Callable[[str], None]
SegmentsCallback = Callable[[list[SpeechSegment]], None]


@dataclass(frozen=True)
class PipelineArtifacts:
    source_mp4: Path
    vocals_stem_wav: Path
    bg_stem_wav: Path
    dubbed_audio_wav: Path
    final_dubbed_mp4: Path
    segments: list[SpeechSegment]
    dubbed_vocals_dry_wav: Path | None = None
    subtitles_target_srt: Path | None = None
    subtitles_target_vtt: Path | None = None
    subtitles_source_srt: Path | None = None
    subtitles_source_vtt: Path | None = None


def _attach_placed_timestamps(
    segments: list[SpeechSegment],
    aligned_clips: list[AlignedClip],
) -> list[SpeechSegment]:
    by_idx = {clip.index: clip for clip in aligned_clips}
    updated: list[SpeechSegment] = []
    for seg in segments:
        clip = by_idx.get(seg.index)
        if clip is not None:
            updated.append(
                seg.model_copy(
                    update={
                        "placed_start": round(clip.start_s, 3),
                        "placed_end": round(clip.end_s, 3),
                    }
                )
            )
        else:
            updated.append(
                seg.model_copy(
                    update={
                        "placed_start": round(seg.start, 3),
                        "placed_end": round(seg.end, 3),
                    }
                )
            )
    return updated


def _ffmpeg_available(ffmpeg_bin: str) -> bool:
    return shutil.which(ffmpeg_bin) is not None


def _run_mock_pipeline(
    source_video: Path,
    job_dir: Path,
    options: PipelineOptions,
    settings: Settings,
    stage_cb: StageCallback,
    log_cb: LogCallback,
    segments_cb: SegmentsCallback,
) -> PipelineArtifacts:
    """Deterministic CPU-only mock pipeline so UI, API, SSE, and media players work without a GPU."""
    has_ffmpeg = _ffmpeg_available(settings.ffmpeg_bin)
    vocals_wav = job_dir / "vocals_stem.wav"
    bg_wav = job_dir / "bg_stem.wav"
    dubbed_wav = job_dir / "dubbed_audio.wav"
    dubbed_vocals_dry_wav = job_dir / "dubbed_vocals_dry.wav"
    final_mp4 = job_dir / "final_dubbed.mp4"

    # Stage 1: Stems
    stage_cb(StageName.STEMS, StageStatus.RUNNING, 15.0, f"[MOCK] Separating stems ({options.stem_model})")
    log_cb(f"[MOCK] Stage 1: Running simulated {options.stem_model} stem separation...")
    time.sleep(0.15)

    duration_s = 4.0
    if has_ffmpeg:
        try:
            duration_s = max(1.0, probe_media_duration(source_video, ffprobe_bin=settings.ffprobe_bin))
            extract_audio_wav(source_video, vocals_wav, ffmpeg_bin=settings.ffmpeg_bin)
            # Generate subtle low-level pink-noise room tone for bg_stem.wav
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
        except Exception as exc:
            log_cb(f"[MOCK] Source media probe fallback ({exc}); synthesizing valid WAV fixtures.")
            has_ffmpeg = False

    if not has_ffmpeg:
        _write_minimal_wav(vocals_wav, duration_s=2.0)
        _write_minimal_wav(bg_wav, duration_s=2.0)

    stage_cb(StageName.STEMS, StageStatus.COMPLETED, 100.0, "[MOCK] Vocals + room-tone stems extracted")

    # Stage 2: ASR
    stage_cb(
        StageName.ASR,
        StageStatus.RUNNING,
        25.0,
        f"[MOCK] Aligning words ({options.asr_engine}, pause >= {options.pause_threshold_s:.2f}s)",
    )
    log_cb("[MOCK] Stage 2: Generating pause-aligned word timestamps...")
    time.sleep(0.15)
    mid = round(duration_s * 0.45, 2)
    pause_end = round(min(duration_s * 0.55, mid + max(0.35, options.pause_threshold_s)), 2)
    segments = [
        SpeechSegment(
            index=0,
            start=0.1,
            end=max(0.5, mid),
            text="Welcome to DubSync Studio.",
        ),
        SpeechSegment(
            index=1,
            start=max(0.6, pause_end),
            end=max(1.2, round(duration_s - 0.1, 2)),
            text="Zero accent bleed with natural room tone and 512x512 lip-sync.",
        ),
    ]
    segments_cb(segments)
    stage_cb(StageName.ASR, StageStatus.COMPLETED, 100.0, f"[MOCK] Extracted {len(segments)} pause-aligned clauses")

    # Stage 3: Translation
    stage_cb(
        StageName.TRANSLATE,
        StageStatus.RUNNING,
        30.0,
        f"[MOCK] Translating {options.source_lang} -> {options.target_lang} ({options.translator})",
    )
    log_cb(f"[MOCK] Stage 3: Adapting clause lengths for {options.accent} via {options.translator}...")
    time.sleep(0.15)
    if options.segments_override:
        segments = apply_segments_override(options.segments_override)
    else:
        mock_translations = {
            "es": [
                "Bienvenido a DubSync Studio.",
                "Cero acento extranjero, ambiente natural y sincronización labial 512x512.",
            ],
            "fr": [
                "Bienvenue dans DubSync Studio.",
                "Zéro accent étranger, ambiance naturelle et synchronisation labiale 512x512.",
            ],
            "de": [
                "Willkommen bei DubSync Studio.",
                "Kein fremder Akzent, natürlicher Raumklang und 512x512 Lippensynchronisation.",
            ],
            "ja": [
                "DubSync Studioへようこそ。",
                "自然な発音とルームトーン、512x512リップシンクを実現します。",
            ],
        }
        texts = mock_translations.get(
            options.target_lang.lower(),
            [
                f"[{options.target_lang.upper()}] Welcome to DubSync Studio.",
                f"[{options.target_lang.upper()}] Zero accent bleed with natural room tone.",
            ],
        )
        segments = [
            seg.model_copy(update={"translated_text": texts[i % len(texts)]})
            for i, seg in enumerate(segments)
        ]
    segments_cb(segments)
    stage_cb(StageName.TRANSLATE, StageStatus.COMPLETED, 100.0, f"[MOCK] Translated {len(segments)} clauses")

    # Stage 4: Voice
    stage_cb(
        StageName.VOICE,
        StageStatus.RUNNING,
        35.0,
        f"[MOCK] Synthesizing via {options.voice_strategy} + {options.target_lufs:.0f} LUFS mastering",
    )
    log_cb(
        f"[MOCK] Stage 4: Simulating {options.voice_strategy} "
        f"(room-tone mix={options.mix_room_tone})..."
    )
    time.sleep(0.15)
    mock_clips: list[AlignedClip] = []
    if has_ffmpeg:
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
        except Exception:
            shutil.copy2(vocals_wav, dubbed_vocals_dry_wav)
            shutil.copy2(vocals_wav, dubbed_wav)
    else:
        shutil.copy2(vocals_wav, dubbed_vocals_dry_wav)
        shutil.copy2(vocals_wav, dubbed_wav)

    segments = _attach_placed_timestamps(segments, mock_clips)
    segments_cb(segments)

    sub_artifacts: SubtitleArtifacts | None = None
    if options.enable_subtitles:
        sub_artifacts = generate_subtitle_files(
            segments,
            job_dir,
            aligned_clips=mock_clips or None,
        )
        log_cb(
            "[MOCK] Generated 4 zero-cost subtitle tracks "
            "(subtitles_target.srt/.vtt, subtitles_source.srt/.vtt) with zero extra GPU compute."
        )

    stage_cb(StageName.VOICE, StageStatus.COMPLETED, 100.0, "[MOCK] Mastered 44.1 kHz dubbed audio")

    # Stage 5: Lip-Sync & Remux
    sub_mode = (
        " + burned-in captions"
        if (sub_artifacts and options.burn_subtitles)
        else (" + mov_text soft-mux" if sub_artifacts else "")
    )
    stage_cb(
        StageName.LIPSYNC,
        StageStatus.RUNNING,
        40.0,
        f"[MOCK] {options.lipsync_engine} ({options.inference_steps} steps) + 44.1kHz stereo AAC{sub_mode}",
    )
    log_cb(
        f"[MOCK] Stage 5: Remuxing video with 44.1 kHz stereo 192k AAC dubbed audio{sub_mode}..."
    )
    time.sleep(0.15)
    if has_ffmpeg:
        try:
            remux_high_quality_audio(
                source_video,
                dubbed_wav,
                final_mp4,
                subtitle_srt=sub_artifacts.target_srt if sub_artifacts else None,
                burn_subtitles=options.burn_subtitles,
                subtitle_lang=options.target_lang,
                ffmpeg_bin=settings.ffmpeg_bin,
            )
        except Exception:
            shutil.copy2(source_video, final_mp4)
    else:
        shutil.copy2(source_video, final_mp4)

    stage_cb(StageName.LIPSYNC, StageStatus.COMPLETED, 100.0, "[MOCK] Final dubbed MP4 ready")

    return PipelineArtifacts(
        source_mp4=source_video,
        vocals_stem_wav=vocals_wav,
        bg_stem_wav=bg_wav,
        dubbed_audio_wav=dubbed_wav,
        dubbed_vocals_dry_wav=dubbed_vocals_dry_wav,
        final_dubbed_mp4=final_mp4,
        segments=segments,
        subtitles_target_srt=sub_artifacts.target_srt if sub_artifacts else None,
        subtitles_target_vtt=sub_artifacts.target_vtt if sub_artifacts else None,
        subtitles_source_srt=sub_artifacts.source_srt if sub_artifacts else None,
        subtitles_source_vtt=sub_artifacts.source_vtt if sub_artifacts else None,
    )


def _write_minimal_wav(path: Path, duration_s: float = 1.0, sample_rate: int = 16000) -> None:
    """Write a valid silent PCM16 WAV file without requiring FFmpeg."""
    import struct
    import wave

    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = int(duration_s * sample_rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack("<h", 0) * n_frames)


def run_dubbing_pipeline(
    source_video: Path,
    job_dir: Path,
    options: PipelineOptions,
    settings: Settings,
    *,
    stage_cb: StageCallback | None = None,
    log_cb: LogCallback | None = None,
    segments_cb: SegmentsCallback | None = None,
) -> PipelineArtifacts:
    """Execute the full 5-stage DubSync Studio pipeline (or mock pipeline if enabled)."""
    _stage = stage_cb or (lambda *_args: None)
    _log = log_cb or (lambda *_args: None)
    _segs = segments_cb or (lambda *_args: None)

    if settings.mock_pipeline:
        return _run_mock_pipeline(source_video, job_dir, options, settings, _stage, _log, _segs)

    total_duration_s = probe_media_duration(source_video, ffprobe_bin=settings.ffprobe_bin)

    # Stage 1: Stem Separation
    _stage(StageName.STEMS, StageStatus.RUNNING, 10.0, f"Separating stems with {options.stem_model}")
    try:
        stems = run_stem_separation(
            source_video,
            job_dir,
            stem_model=options.stem_model,
            settings=settings,
            log_cb=_log,
        )
        _stage(StageName.STEMS, StageStatus.COMPLETED, 100.0, f"Extracted vocals + BG ({stems.model_filename})")
    except Exception as exc:
        _stage(StageName.STEMS, StageStatus.FAILED, 0.0, str(exc))
        raise

    # Stage 2: Pause-Aligned ASR
    _stage(StageName.ASR, StageStatus.RUNNING, 10.0, f"Transcribing & aligning ({options.asr_engine})")
    try:
        if options.segments_override and options.translator == "segments_override":
            segments = apply_segments_override(options.segments_override)
            _segs(segments)
            _stage(
                StageName.ASR,
                StageStatus.SKIPPED,
                100.0,
                f"Using {len(segments)} pre-timed override segments",
            )
        else:
            asr_res = run_asr_alignment(
                stems.vocals_wav,
                job_dir,
                source_lang=options.source_lang,
                asr_engine=options.asr_engine,
                pause_threshold_s=options.pause_threshold_s,
                settings=settings,
                log_cb=_log,
            )
            segments = asr_res.segments
            if options.multi_speaker:
                segments = run_speaker_diarization_hook(
                    stems.vocals_wav,
                    segments,
                    settings=settings,
                    log_cb=_log,
                )
                profiles = build_speaker_profiles(segments)
                _log(
                    f"Multi-speaker mode active: detected {len(profiles)} speaker profile(s) "
                    f"({', '.join(sorted(profiles.keys()))})."
                )
            _segs(segments)
            _stage(
                StageName.ASR,
                StageStatus.COMPLETED,
                100.0,
                f"Extracted {len(asr_res.words)} words -> {len(segments)} pause-aligned clauses",
            )
    except Exception as exc:
        _stage(StageName.ASR, StageStatus.FAILED, 0.0, str(exc))
        raise

    # Stage 3: Duration-Aware Translation
    _stage(
        StageName.TRANSLATE,
        StageStatus.RUNNING,
        15.0,
        f"Translating {options.source_lang} -> {options.target_lang} ({options.translator})",
    )
    try:
        translated_segments = run_translation(
            segments,
            job_dir,
            source_lang=options.source_lang,
            target_lang=options.target_lang,
            accent=options.accent,
            accent_style_prompt=options.accent_style_prompt,
            provider=options.translator,
            segments_override=options.segments_override,
            settings=settings,
            log_cb=_log,
        )
        _segs(translated_segments)
        _stage(
            StageName.TRANSLATE,
            StageStatus.COMPLETED,
            100.0,
            f"Prepared {len(translated_segments)} duration-aligned clauses",
        )
    except Exception as exc:
        _stage(StageName.TRANSLATE, StageStatus.FAILED, 0.0, str(exc))
        raise

    # Stage 4: Zero-Accent-Bleed Voice Synthesis & Room-Tone Mix
    _stage(
        StageName.VOICE,
        StageStatus.RUNNING,
        10.0,
        f"Synthesizing voice ({options.voice_strategy})",
    )
    sub_artifacts: SubtitleArtifacts | None = None
    try:
        voice_res = run_voice_synthesis(
            translated_segments,
            stems.vocals_wav,
            stems.bg_wav,
            job_dir,
            target_lang=options.target_lang,
            accent=options.accent,
            accent_style_prompt=options.accent_style_prompt,
            dialect_anchor_path=options.dialect_anchor_path,
            voice_strategy=options.voice_strategy,
            mix_room_tone=options.mix_room_tone,
            target_lufs=options.target_lufs,
            speaker_gender_hint=options.speaker_gender_hint,
            total_duration_s=total_duration_s,
            settings=settings,
            log_cb=_log,
        )
        translated_segments = _attach_placed_timestamps(translated_segments, voice_res.aligned_clips)
        _segs(translated_segments)

        if options.enable_subtitles:
            sub_artifacts = generate_subtitle_files(
                translated_segments,
                job_dir,
                aligned_clips=voice_res.aligned_clips,
            )
            _log(
                "Generated 4 zero-cost subtitle files (subtitles_target.srt/.vtt, "
                "subtitles_source.srt/.vtt) from Stage 2 & Stage 4 timestamps."
            )

        cache_note = " (prompt cache HIT)" if voice_res.prompt_cache_hit else ""
        _stage(
            StageName.VOICE,
            StageStatus.COMPLETED,
            100.0,
            f"Mastered {len(voice_res.aligned_clips)} clauses{cache_note}",
        )
    except Exception as exc:
        _stage(StageName.VOICE, StageStatus.FAILED, 0.0, str(exc))
        raise

    # Stage 5: 512x512 Lip-Sync (driven by DRY dubbed vocals) & High-Quality Full-Mix Remux
    _stage(
        StageName.LIPSYNC,
        StageStatus.RUNNING,
        10.0,
        f"Running {options.lipsync_engine} ({options.inference_steps} steps, dry vocals drive)",
    )
    try:
        lipsync_res = run_lipsync(
            source_video,
            voice_res.dubbed_audio_wav,
            job_dir,
            lipsync_engine=options.lipsync_engine,
            inference_steps=options.inference_steps,
            guidance_scale=options.guidance_scale,
            face_sr=options.face_sr,
            settings=settings,
            lipsync_audio_wav=voice_res.dubbed_vocals_dry_wav,
            subtitle_srt=sub_artifacts.target_srt if sub_artifacts else None,
            burn_subtitles=options.burn_subtitles,
            subtitle_lang=options.target_lang,
            log_cb=_log,
        )
        _stage(
            StageName.LIPSYNC,
            StageStatus.COMPLETED,
            100.0,
            f"Lip-sync complete ({lipsync_res.engine}) + 44.1kHz stereo AAC remux",
        )
    except Exception as exc:
        _stage(StageName.LIPSYNC, StageStatus.FAILED, 0.0, str(exc))
        raise

    return PipelineArtifacts(
        source_mp4=source_video,
        vocals_stem_wav=stems.vocals_wav,
        bg_stem_wav=stems.bg_wav,
        dubbed_audio_wav=voice_res.dubbed_audio_wav,
        dubbed_vocals_dry_wav=voice_res.dubbed_vocals_dry_wav,
        final_dubbed_mp4=lipsync_res.final_video_mp4,
        segments=translated_segments,
        subtitles_target_srt=sub_artifacts.target_srt if sub_artifacts else None,
        subtitles_target_vtt=sub_artifacts.target_vtt if sub_artifacts else None,
        subtitles_source_srt=sub_artifacts.source_srt if sub_artifacts else None,
        subtitles_source_vtt=sub_artifacts.source_vtt if sub_artifacts else None,
    )
