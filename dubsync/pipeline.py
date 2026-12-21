"""End-to-end 5-stage DubSync pipeline. `run_dubbing_pipeline` reads top to bottom, one function per stage:

  Stage 1 (Prepare):  split voices from background, denoise, and track every face (GPU)
  Stage 2 (Direct):   transcribe, cast, and translate in one Gemini 4 Hydrogen call (or load an edited script)
  Stage 3 (Voice):    clone each speaker, speak every line with Drama 3, and mix (Vertex + GPU)
  Stage 4 (Route):    decide which face says which line; runs in the background behind Stage 3
  Stage 5 (Lip-Sync): re-render the mouths with TBDub V1.1, then remux audio and subtitles
"""

from __future__ import annotations

import concurrent.futures
import json
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterator

from dubsync.common.ffmpeg import encode_wav_to_flac_bytes, probe_media_duration, run_ffmpeg
from dubsync.common.nle_bundle import AlphaOverlaySpan, export_nle_bundle, probe_video_stream_info
from dubsync.common.script_vtt import parse_dub_script_vtt, write_dub_script_vtt
from dubsync.common.subtitles import generate_subtitle_files
from dubsync.config import Settings
from dubsync.gpu.client import GPUClient, create_gpu_client
from dubsync.stage1_prepare.windows import build_speaker_reference_windows, extract_vocal_windows_from_envelope
from dubsync.stage2_direct.director import run_hydrogen_director
from dubsync.stage3_voice.engine import VoiceEngine
from dubsync.stage3_voice.synthesize import VoiceResult, run_voice_synthesis
from dubsync.stage4_route.candidates import (
    build_contact_sheet_ffmpeg,
    build_shot_routing_candidates,
    build_speaker_render_turns,
)
from dubsync.stage4_route.route import classify_shots_by_asd, resolve_render_jobs_from_vision, select_anchor_shots
from dubsync.stage4_route.vision_tiebreak import assign_shots_with_hydrogen
from dubsync.stage5_lipsync.remux import remux_high_quality_audio
from dubsync.types import DubOptions, PipelineArtifacts, SpeechSegment

FPS = 25.0
DRY_MASTER_KEY = "dubbed_vocals_dry.wav"

ShotAssignments = dict[tuple[int, str], int | None]


@dataclass
class _Run:
    """What every stage needs: inputs, the GPU, and the metrics being collected."""

    source_video: Path
    video_bytes: bytes
    duration_s: float
    work_dir: Path
    settings: Settings
    gpu: GPUClient
    log: Callable[[str], None]
    job_id: str = field(default_factory=lambda: f"dubsync_{uuid.uuid4().hex[:10]}")
    started: float = field(default_factory=time.monotonic)
    metrics: dict[str, Any] = field(default_factory=dict)

    @contextmanager
    def timed(self, name: str) -> Iterator[None]:
        t0 = time.monotonic()
        yield
        self.metrics["timings"][name] = round(time.monotonic() - t0, 2)

    def add_cost(self, name: str, usd: Any) -> None:
        self.metrics["costs_usd"][name] = round(float(usd or 0.0), 5)

    def preload(self, engine: str) -> None:
        """Hide a model load behind work that does not need the GPU."""
        preload = getattr(self.gpu, "preload", None)
        if callable(preload):
            preload(engine)

    def finish_metrics(self) -> dict[str, Any]:
        m = self.metrics
        m["timings"]["total_wall_s"] = round(time.monotonic() - self.started, 2)
        total_usd = round(sum(m["costs_usd"].values()), 5)
        m["costs_usd"]["total"] = total_usd
        m["usd_per_min"] = round(total_usd / max(0.01, self.duration_s / 60.0), 4)
        m["gantt_events"] = self.gpu.get_timeline()
        (self.work_dir / "metrics.json").write_text(json.dumps(m, indent=2, default=str), encoding="utf-8")
        return m


@dataclass
class _Prepared:
    bg_wav: Path
    raw_tracks: dict[str, Any]
    vocal_rms_10hz_db: list[float] | None
    vocal_env_25hz_db: list[float]


@dataclass
class _Script:
    """The dub script: every line, who says it, and the source audio each voice is cloned from."""

    segments: list[SpeechSegment]
    speaker_casting: dict[str, str]
    speaker_visuals: dict[str, str]
    ref_windows: dict[str, list[list[float]]]


def _stage1_prepare(run: _Run) -> _Prepared:
    run.log(f"Stage 1 (Prepare): separating stems and tracking faces on {run.gpu.backend_name}...")
    bg_wav = run.work_dir / "bg_stem.wav"
    with run.timed("prepare_s"):
        bg_flac, stats, raw_tracks = run.gpu.prepare(run.video_bytes, stage_job_id=run.job_id)
        bg_flac_path = run.work_dir / "bg_stem.flac"
        bg_flac_path.write_bytes(bg_flac)
        run_ffmpeg(
            ["-i", str(bg_flac_path), "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2", str(bg_wav)],
            ffmpeg_bin=run.settings.ffmpeg_bin,
        )
        bg_flac_path.unlink(missing_ok=True)
    run.add_cost("prepare_gpu", stats.get("usd"))
    run.log(
        f"Stage 1 done in {run.metrics['timings']['prepare_s']:.1f}s "
        f"({raw_tracks.get('total_frames', 0)} frames, {len(raw_tracks.get('shots', []))} shots)."
    )
    return _Prepared(
        bg_wav=bg_wav,
        raw_tracks=raw_tracks,
        vocal_rms_10hz_db=stats.get("vocals_rms_10hz_db"),
        vocal_env_25hz_db=list(stats.get("vocal_env_25hz_db") or []),
    )


def _stage2_direct(run: _Run, options: DubOptions, prepared: _Prepared) -> _Script:
    speech_windows = extract_vocal_windows_from_envelope(prepared.vocal_env_25hz_db, fps=FPS)
    if not prepared.vocal_env_25hz_db:
        run.log("Warning: the GPU worker sent no vocal envelope (outdated image?); cue times will be less exact.")
    run.log(f"Stage 2 (Direct): running Gemini 4 Hydrogen Director over {len(speech_windows)} speech window(s)...")
    with run.timed("director_s"):
        res = run_hydrogen_director(
            run.source_video,
            run.work_dir / "director",
            source_lang=options.source_lang,
            target_lang=options.target_lang,
            accent=options.accent,
            accent_style_prompt=options.accent_style_prompt,
            multi_speaker=options.multi_speaker,
            acoustic_speech_windows=speech_windows,
            settings=run.settings,
            log_cb=run.log,
        )
    run.add_cost("director", res.estimated_cost_usd)
    run.log(
        f"Stage 2 done in {run.metrics['timings']['director_s']:.1f}s "
        f"({len(res.segments)} segments, {len(res.speaker_casting)} speakers)."
    )
    return _Script(
        segments=list(res.segments),
        speaker_casting=dict(res.speaker_casting),
        speaker_visuals=dict(res.speaker_visuals),
        # Calm baseline speech only, so shouting never pollutes the cloned voice.
        ref_windows=build_speaker_reference_windows(
            res.segments,
            preferred_voice_refs=res.speaker_voice_refs,
            source_vocal_rms_10hz_db=prepared.vocal_rms_10hz_db,
        ),
    )


def _load_script(run: _Run, options: DubOptions) -> tuple[_Script, DubOptions]:
    """Resume from an edited WebVTT script. Its header wins over the command-line language and accent."""
    script_vtt = options.script_vtt
    assert script_vtt is not None
    parsed = parse_dub_script_vtt(script_vtt)
    if not parsed.segments:
        raise ValueError(f"Script VTT contains no valid cues: {script_vtt}")
    options = replace(
        options,
        source_lang=parsed.source_lang or options.source_lang,
        target_lang=parsed.target_lang or options.target_lang,
        accent=parsed.accent or options.accent,
        accent_style_prompt=parsed.accent_style_prompt or options.accent_style_prompt,
    )
    run.log(
        f"Loaded script VTT ({len(parsed.segments)} cues, {len(parsed.speaker_casting)} speaker castings, "
        f"{len(parsed.speaker_ref_windows)} speaker clone refs) from {script_vtt.name}."
    )
    script = _Script(
        segments=list(parsed.segments),
        speaker_casting=dict(parsed.speaker_casting),
        speaker_visuals=dict(parsed.speaker_visuals),
        ref_windows={spk: wins for spk, wins in parsed.speaker_ref_windows.items() if wins},
    )
    return script, options


def _stage3_voice(run: _Run, options: DubOptions, prepared: _Prepared, script: _Script) -> VoiceResult:
    run.log("Stage 3 (Voice): native anchor -> OpenVoice v2 -> Drama 3...")
    engine = VoiceEngine(
        run.gpu,
        run.work_dir / "voice",
        job_id=run.job_id,
        video_bytes=run.video_bytes,
        ref_windows=script.ref_windows,
        speaker_casting=script.speaker_casting,
        options=options,
        settings=run.settings,
        log=run.log,
    )
    with run.timed("voice_s"):
        voice = run_voice_synthesis(
            script.segments,
            prepared.bg_wav,
            run.work_dir,
            engine=engine,
            options=options,
            speaker_casting=script.speaker_casting,
            total_duration_s=run.duration_s,
            source_vocal_rms_10hz_db=prepared.vocal_rms_10hz_db,
            settings=run.settings,
            log_cb=run.log,
        )
    run.add_cost("voice", voice.vertex_cost_usd)
    run.add_cost("voice_clone_gpu", voice.gpu_cost_usd)
    return voice


def _stage4_assign_faces(
    run: _Run, prepared: _Prepared, script: _Script
) -> tuple[ShotAssignments, dict[str, Any], float]:
    """Match speakers to on-screen faces: Light-ASD first, one Hydrogen Vision call for the unclear shots."""
    total_frames = int(prepared.raw_tracks.get("total_frames") or 0)
    turns = build_speaker_render_turns(script.segments, total_frames=total_frames, fps=FPS)
    candidates, _ = build_shot_routing_candidates(prepared.raw_tracks, turns, fps=FPS)
    assignments, ambiguous, stats = classify_shots_by_asd(candidates)
    usd = 0.0
    anchors = select_anchor_shots(ambiguous, max_panels=24)
    sheet = build_contact_sheet_ffmpeg(anchors, ffmpeg_bin=run.settings.ffmpeg_bin) if anchors else b""
    if sheet:
        (run.work_dir / "contact_sheet.jpg").write_bytes(sheet)
        from_vision, usd = assign_shots_with_hydrogen(
            sheet,
            anchors,
            speaker_visuals=script.speaker_visuals,
            speaker_casting=script.speaker_casting,
            settings=run.settings,
            log_cb=run.log,
        )
        assignments = {**assignments, **from_vision}
    return assignments, {k: v for k, v in stats.items() if k != "per_shot"}, usd


def _stage4_render_jobs(
    run: _Run, prepared: _Prepared, segments: list[SpeechSegment], assignments: ShotAssignments, tracks: dict[str, Path]
) -> list[dict[str, Any]]:
    """Apply the face assignments to the final (dubbed) line timings."""
    raw = prepared.raw_tracks
    total_frames = int(raw.get("total_frames") or 0)
    turns = [
        {**t, "audio_key": tracks[t["speaker_id"]].name if t["speaker_id"] in tracks else DRY_MASTER_KEY}
        for t in build_speaker_render_turns(segments, total_frames=total_frames, fps=FPS)
    ]
    candidates, _ = build_shot_routing_candidates(raw, turns, fps=FPS)
    jobs, stats = resolve_render_jobs_from_vision(
        candidates,
        assignments,
        total_frames=total_frames,
        cut_indices=raw.get("cut_indices") or raw.get("cuts") or [],
    )
    run.metrics["routing"].update(stats)
    return jobs


def _stage5_lipsync(
    run: _Run, options: DubOptions, render_jobs: list[dict[str, Any]], voice: VoiceResult
) -> tuple[Path, list[AlphaOverlaySpan]]:
    """Render the mouths. Returns the silent video to remux and any ProRes overlays for the NLE bundle."""
    run.log(f"Stage 5 (Lip-Sync): rendering {len(render_jobs)} span(s) on {run.gpu.backend_name}...")
    if not render_jobs:
        run.metrics["render_stats"] = {"spans_rendered": 0, "num_clips": 0}
        run.metrics["timings"]["render_s"] = 0.0
        run.add_cost("render_gpu", 0.0)
        return run.source_video, []

    wav_by_key = {p.name: p for p in (*voice.speaker_dry_tracks.values(), voice.dubbed_vocals_dry_wav)}
    kwargs: dict[str, Any] = {}
    if options.nle_bundle:
        kwargs["export_alpha_overlays"] = True
        try:
            info = probe_video_stream_info(run.source_video, ffprobe_bin=run.settings.ffprobe_bin)
            kwargs["source_fps_str"] = f"{info.fps_num}/{info.fps_den}"
        except Exception as exc:
            run.log(f"Warning: could not read the source frame rate ({exc}); overlays stay at 25 fps.")

    with run.timed("render_s"):
        audio = {
            key: encode_wav_to_flac_bytes(
                wav_by_key.get(key, voice.dubbed_vocals_dry_wav), ffmpeg_bin=run.settings.ffmpeg_bin
            )
            for key in sorted({str(job["audio_key"]) for job in render_jobs})
        }
        silent_bytes, stats = run.gpu.render(
            render_jobs, audio, stage_job_id=run.job_id, video_bytes=run.video_bytes, **kwargs
        )
        overlays = _save_overlays(run.work_dir / "nle_bundle" / "media" / "lipsync", stats.pop("alpha_overlays", None))
    run.add_cost("render_gpu", stats.get("actual_run_usd"))
    run.metrics["render_stats"] = stats
    if not silent_bytes:
        return run.source_video, overlays
    silent_mp4 = run.work_dir / "lipsync_silent.mp4"
    silent_mp4.write_bytes(silent_bytes)
    return silent_mp4, overlays


def _save_overlays(out_dir: Path, raw_overlays: list[dict[str, Any]] | None) -> list[AlphaOverlaySpan]:
    spans: list[AlphaOverlaySpan] = []
    for ov in raw_overlays or []:
        if not ov.get("mov_bytes"):
            continue
        idx = int(ov.get("span_index", 0))
        out_dir.mkdir(parents=True, exist_ok=True)
        mov_path = out_dir / str(ov.get("filename") or f"shot_{idx + 1:03d}_alpha.mov")
        mov_path.write_bytes(ov["mov_bytes"])
        spans.append(
            AlphaOverlaySpan(
                span_index=idx,
                speaker_id=str(ov.get("speaker_id") or "SPEAKER_00"),
                start_s=float(ov.get("start_s", 0.0)),
                end_s=float(ov.get("end_s", 0.0)),
                mov_path=mov_path,
            )
        )
    return spans


def _apply_voice_result(segments: list[SpeechSegment], voice: VoiceResult) -> list[SpeechSegment]:
    """Copy Pass-2 rewrites and final placements back onto the script lines."""
    out: list[SpeechSegment] = []
    for seg in segments:
        start, end = voice.segment_placements.get(seg.index, (seg.placed_start, seg.placed_end))
        text = voice.updated_segment_texts.get(seg.index, seg.translated_text)
        out.append(replace(seg, translated_text=text, placed_start=start, placed_end=end))
    return out


def run_dubbing_pipeline(
    source_video: Path,
    work_dir: Path,
    options: DubOptions,
    settings: Settings,
    *,
    gpu_client: GPUClient | None = None,
    log_cb: Callable[[str], None] | None = None,
) -> PipelineArtifacts:
    """Execute the complete 5-stage RTX 5090 + Vertex AI dubbing pipeline."""
    started = time.monotonic()
    work_dir.mkdir(parents=True, exist_ok=True)
    gpu = gpu_client or create_gpu_client(settings)
    duration_s = probe_media_duration(source_video, ffprobe_bin=settings.ffprobe_bin)
    run = _Run(
        source_video=source_video,
        video_bytes=source_video.read_bytes(),
        duration_s=duration_s,
        work_dir=work_dir,
        settings=settings,
        gpu=gpu,
        log=log_cb or (lambda msg: print(f"[dubsync] {msg}", flush=True)),
        started=started,
        metrics={
            "duration_s": round(duration_s, 2),
            "backend": gpu.backend_name,
            "timings": {"director_s": 0.0},
            "costs_usd": {"director": 0.0},
        },
    )
    script: _Script | None = None
    if options.script_vtt is not None:
        script, options = _load_script(run, options)
    gpu.reset_timeline()

    try:
        prepared = _stage1_prepare(run)
        if not options.plan_only:
            run.preload("drama3")  # ~10 s boot, hidden behind the Stage 2 API call

        if script is None:
            script = _stage2_direct(run, options, prepared)
        else:
            # Speakers whose clone reference is missing from the script header get one from their lines.
            derived = build_speaker_reference_windows(
                script.segments, source_vocal_rms_10hz_db=prepared.vocal_rms_10hz_db
            )
            script.ref_windows = {**derived, **script.ref_windows}

        script_vtt = work_dir / "dub_script.vtt"
        write_dub_script_vtt(
            script_vtt,
            script.segments,
            source_lang=options.source_lang,
            target_lang=options.target_lang,
            accent=options.accent,
            accent_style_prompt=options.accent_style_prompt,
            speaker_casting=script.speaker_casting,
            speaker_visuals=script.speaker_visuals,
            speaker_ref_windows=script.ref_windows,
        )
        artifacts = PipelineArtifacts(
            source_mp4=source_video,
            script_vtt=script_vtt,
            bg_stem_wav=prepared.bg_wav,
            segments=script.segments,
            speaker_casting=script.speaker_casting,
            speaker_visuals=script.speaker_visuals,
        )
        if options.plan_only:
            run.log(f"Plan-only mode complete -> {script_vtt}")
            return replace(artifacts, metrics=run.finish_metrics())

        # Stage 4 only needs the CPU and one API call, so it runs behind Stage 3.
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as background:
            routing = background.submit(_stage4_assign_faces, run, prepared, script)
            voice = _stage3_voice(run, options, prepared, script)
            run.preload("tbdub")
            assignments, run.metrics["routing"], vision_usd = routing.result()
        run.add_cost("vision_route", vision_usd)

        segments = _apply_voice_result(script.segments, voice)
        subs = None
        if options.enable_subtitles:
            subs = generate_subtitle_files(
                segments,
                work_dir,
                aligned_clips=voice.aligned_clips,
                segment_placements=voice.segment_placements,
            )
        render_jobs = _stage4_render_jobs(run, prepared, segments, assignments, voice.speaker_dry_tracks)

        rendered_video, overlays = _stage5_lipsync(run, options, render_jobs, voice)
        final_mp4 = work_dir / "final_dubbed.mp4"
        with run.timed("remux_s"):
            remux_high_quality_audio(
                rendered_video,
                voice.dubbed_audio_wav,
                final_mp4,
                subtitle_srt=subs.target_srt if subs else None,
                burn_subtitles=options.burn_subtitles,
                subtitle_lang=options.target_lang,
                ffmpeg_bin=settings.ffmpeg_bin,
            )
        (work_dir / "lipsync_silent.mp4").unlink(missing_ok=True)

        nle_bundle_dir: Path | None = None
        if options.nle_bundle:
            with run.timed("nle_bundle_s"):
                nle_bundle_dir = export_nle_bundle(
                    work_dir / "nle_bundle",
                    source_video=source_video,
                    target_lang=options.target_lang,
                    bg_stem_wav=prepared.bg_wav,
                    speaker_dry_tracks=voice.speaker_dry_tracks,
                    aligned_clips=voice.aligned_clips,
                    alpha_overlays=overlays,
                    segments=segments,
                    subtitles_srt=subs.target_srt if subs else None,
                    subtitles_vtt=subs.target_vtt if subs else None,
                    ffmpeg_bin=settings.ffmpeg_bin,
                    ffprobe_bin=settings.ffprobe_bin,
                )
            run.log(f"Exported NLE bundle ({len(overlays)} ProRes 4444 alpha overlays) -> {nle_bundle_dir}")
    finally:
        gpu.cleanup(run.job_id)

    return replace(
        artifacts,
        final_dubbed_mp4=final_mp4,
        nle_bundle_dir=nle_bundle_dir,
        dubbed_audio_wav=voice.dubbed_audio_wav,
        dubbed_vocals_dry_wav=voice.dubbed_vocals_dry_wav,
        speaker_dry_tracks=voice.speaker_dry_tracks,
        segments=segments,
        subtitles_target_srt=subs.target_srt if subs else None,
        subtitles_target_vtt=subs.target_vtt if subs else None,
        subtitles_source_srt=subs.source_srt if subs else None,
        subtitles_source_vtt=subs.source_vtt if subs else None,
        metrics=run.finish_metrics(),
    )
