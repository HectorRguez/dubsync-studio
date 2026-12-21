"""End-to-end 5-stage DubSync pipeline orchestrator.

Reads top to bottom in plain order:
  Stage 1 (Prepare):  Stems + Denoise + 50 ms +6 dB SNR gate || 25 fps NVENC + RetinaFace/OC-SORT -> Light-ASD
  Stage 2 (Direct):   Gemini 4 Hydrogen ASR, casting, visuals, and syllable-budgeted translation
  Stage 3 (Voice):    Setup B (Vertex native anchor -> OpenVoice v2 -> audio.cpp Drama 3 + Pass-2 feedback -> Mix)
  Stage 4 (Route):    Light-ASD first + Gemini 4 Hydrogen Vision contact-sheet tiebreak (overlaps Stage 3)
  Stage 5 (Lip-Sync): TBDub V1.1 Teacher (INT8 + Sage2++ + Wan2.2_VAE) + eye-protected V3_CRISP + AAC/subtitle remux
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

from dubsync.common.ffmpeg import encode_wav_to_flac_bytes, probe_media_duration, run_ffmpeg
from dubsync.common.nle_bundle import (
    AlphaOverlaySpan,
    export_nle_bundle,
    probe_video_stream_info,
)
from dubsync.common.script_vtt import (
    hash_voice_job,
    parse_dub_script_vtt,
    write_dub_script_vtt,
)
from dubsync.common.subtitles import generate_subtitle_files
from dubsync.config import Settings
from dubsync.gpu.client import GPUClient, create_gpu_client
from dubsync.stage1_prepare.windows import (
    build_speaker_reference_windows,
    extract_clean_vocal_windows,
)
from dubsync.stage2_direct.director import run_hydrogen_director
from dubsync.stage3_voice.anchors import delete_vertex_voices, precreate_vertex_voices
from dubsync.stage3_voice.batching import TTSBatch
from dubsync.stage3_voice.synthesize import run_voice_synthesis
from dubsync.stage4_route.candidates import (
    build_contact_sheet_ffmpeg,
    build_shot_routing_candidates,
    build_speaker_render_turns,
)
from dubsync.stage4_route.route import (
    classify_shots_by_asd,
    resolve_render_jobs_from_vision,
    select_anchor_shots,
)
from dubsync.stage4_route.vision_tiebreak import assign_shots_with_hydrogen
from dubsync.stage5_lipsync.remux import remux_high_quality_audio
from dubsync.types import DubOptions, PipelineArtifacts, SpeechSegment


def _attach_audio_keys(turns: list[dict], speaker_dry_tracks: dict[str, Path]) -> list[dict]:
    out = []
    for t in turns:
        spk = str(t["speaker_id"])
        wav = speaker_dry_tracks.get(spk)
        out.append({**t, "audio_key": wav.name if wav is not None else "dubbed_vocals_dry.wav"})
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
    t_pipe0 = time.monotonic()
    work_dir.mkdir(parents=True, exist_ok=True)
    log = log_cb or (lambda msg: print(f"[dubsync] {msg}", flush=True))

    duration_s = probe_media_duration(source_video, ffprobe_bin=settings.ffprobe_bin)
    video_bytes = source_video.read_bytes()
    gpu = gpu_client or create_gpu_client(settings)
    run_id = f"dubsync_{uuid.uuid4().hex[:10]}"
    gpu.reset_timeline()

    bg_wav = work_dir / "bg_stem.wav"
    final_mp4 = work_dir / "final_dubbed.mp4"
    script_vtt_out = work_dir / "dub_script.vtt"
    nle_bundle_dir: Path | None = None
    metrics: dict[str, Any] = {
        "duration_s": round(duration_s, 2),
        "backend": gpu.backend_name,
        "timings": {},
        "costs_usd": {},
    }

    # Resolve effective options if resuming from an edited WebVTT script
    parsed_script = None
    if options.script_vtt is not None:
        parsed_script = parse_dub_script_vtt(options.script_vtt)
        if not parsed_script.segments:
            raise ValueError(f"Script VTT contains no valid cues: {options.script_vtt}")
        options = replace(
            options,
            source_lang=parsed_script.source_lang or options.source_lang,
            target_lang=parsed_script.target_lang or options.target_lang,
            accent=parsed_script.accent or options.accent,
            accent_style_prompt=parsed_script.accent_style_prompt or options.accent_style_prompt,
        )
        log(
            f"Loaded script VTT ({len(parsed_script.segments)} cues, "
            f"{len(parsed_script.speaker_casting)} speaker castings, "
            f"{len(parsed_script.speaker_ref_windows)} speaker clone refs) from {options.script_vtt.name}."
        )

    precreate_pool: concurrent.futures.ThreadPoolExecutor | None = None
    precreate_fut: concurrent.futures.Future | None = None
    precreated_voice_ids: dict[str, str] = {}
    voices_handed_to_stage3 = False

    try:
        # ==================================================================
        # STAGE 1: PREPARE (Stems + Denoise + SNR gate || 25fps + RetinaFace/OC-SORT + Light-ASD)
        # ==================================================================
        log(f"Stage 1 (Prepare): separating stems and tracking faces on {gpu.backend_name}...")
        t1 = time.monotonic()
        bg_flac, stems_stats, raw_tracks = gpu.prepare(
            video_bytes,
            stage_job_id=run_id,
        )
        bg_flac_path = work_dir / "bg_stem.flac"
        bg_flac_path.write_bytes(bg_flac)
        run_ffmpeg(
            ["-i", str(bg_flac_path), "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2", str(bg_wav)],
            ffmpeg_bin=settings.ffmpeg_bin,
        )
        bg_flac_path.unlink(missing_ok=True)
        source_vocal_rms_10hz = stems_stats.get("vocals_rms_10hz_db")
        metrics["timings"]["prepare_s"] = round(time.monotonic() - t1, 2)
        metrics["costs_usd"]["prepare_gpu"] = float(stems_stats.get("usd") or 0.0)

        clean_vocal_windows = extract_clean_vocal_windows(
            source_video, bg_wav, ffmpeg_bin=settings.ffmpeg_bin
        )
        log(
            f"Stage 1 done in {metrics['timings']['prepare_s']:.1f}s "
            f"({raw_tracks.get('total_frames', 0)} frames, {len(raw_tracks.get('shots', []))} shots, "
            f"{len(clean_vocal_windows)} acoustic speech windows)."
        )

        # Hide Drama 3's ~9.6s cold server boot behind Stage 2 (Vertex AI Director, ~73s idle GPU)!
        if not options.plan_only:
            preload_fn = getattr(gpu, "preload", None)
            if callable(preload_fn):
                preload_fn("drama3")

        # ==================================================================
        # STAGE 2: DIRECT (Gemini 4 Hydrogen ASR, casting, visuals, translation) OR SCRIPT VTT RESUME
        # ==================================================================
        vtt_ref_windows: dict[str, list[list[float]]] = {}
        director_voice_refs: dict[str, list[float]] = {}
        if parsed_script is not None:
            segments = list(parsed_script.segments)
            speaker_casting = dict(parsed_script.speaker_casting)
            speaker_visuals = dict(parsed_script.speaker_visuals)
            vtt_ref_windows = dict(parsed_script.speaker_ref_windows)
            metrics["timings"]["director_s"] = 0.0
            metrics["costs_usd"]["director"] = 0.0
            if speaker_casting:
                precreate_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
                precreate_fut = precreate_pool.submit(
                    precreate_vertex_voices,
                    speaker_casting,
                    target_lang=options.target_lang,
                    accent=options.accent,
                    accent_style_prompt=options.accent_style_prompt,
                    settings=settings,
                    log_cb=log,
                )
        else:
            if not options.plan_only:
                precreate_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)

            def _on_speaker_casting_ready(casting: dict[str, str], _layout: dict[str, float] | None = None) -> None:
                nonlocal precreate_fut
                if (
                    not options.plan_only
                    and precreate_fut is None
                    and casting
                    and precreate_pool is not None
                ):
                    precreate_fut = precreate_pool.submit(
                        precreate_vertex_voices,
                        casting,
                        target_lang=options.target_lang,
                        accent=options.accent,
                        accent_style_prompt=options.accent_style_prompt,
                        settings=settings,
                        log_cb=log,
                    )

            log("Stage 2 (Direct): running Gemini 4 Hydrogen Director...")
            t2 = time.monotonic()
            dir_res = run_hydrogen_director(
                source_video,
                work_dir / "director",
                source_lang=options.source_lang,
                target_lang=options.target_lang,
                accent=options.accent,
                accent_style_prompt=options.accent_style_prompt,
                multi_speaker=options.multi_speaker,
                acoustic_speech_windows=clean_vocal_windows,
                on_registry_ready=_on_speaker_casting_ready,
                settings=settings,
                log_cb=log,
            )
            segments = list(dir_res.segments)
            speaker_casting = dict(dir_res.speaker_casting)
            speaker_visuals = dict(dir_res.speaker_visuals)
            director_voice_refs = dict(dir_res.speaker_voice_refs)
            metrics["timings"]["director_s"] = round(time.monotonic() - t2, 2)
            metrics["costs_usd"]["director"] = dir_res.estimated_cost_usd
            log(
                f"Stage 2 done in {metrics['timings']['director_s']:.1f}s "
                f"({len(segments)} segments, {len(speaker_casting)} speakers)."
            )

        # Always emit a standard editable WebVTT script with calm baseline original-audio speaker clone refs
        planned_ref_windows = vtt_ref_windows or build_speaker_reference_windows(
            segments,
            max_total_s=10.0,
            preferred_voice_refs=director_voice_refs,
            source_vocal_rms_10hz_db=source_vocal_rms_10hz,
        )
        write_dub_script_vtt(
            script_vtt_out,
            segments,
            source_lang=options.source_lang,
            target_lang=options.target_lang,
            accent=options.accent,
            accent_style_prompt=options.accent_style_prompt,
            speaker_casting=speaker_casting,
            speaker_visuals=speaker_visuals,
            speaker_ref_windows=planned_ref_windows,
        )

        if options.plan_only:
            log(f"Plan-only mode complete -> {script_vtt_out}")
            metrics["timings"]["total_wall_s"] = round(time.monotonic() - t_pipe0, 2)
            total_usd = round(sum(float(v) for v in metrics["costs_usd"].values()), 5)
            metrics["costs_usd"]["total"] = total_usd
            metrics["usd_per_min"] = round(total_usd / max(0.01, duration_s / 60.0), 4)
            metrics["gantt_events"] = gpu.get_timeline()
            (work_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
            return PipelineArtifacts(
                source_mp4=source_video,
                script_vtt=script_vtt_out,
                bg_stem_wav=bg_wav if bg_wav.exists() else None,
                segments=segments,
                speaker_casting=speaker_casting,
                speaker_visuals=speaker_visuals,
                metrics=metrics,
            )

        # ==================================================================
        # STAGE 3 (VOICE) || STAGE 4 (ROUTE)
        # ==================================================================
        n_frames = int(raw_tracks.get("total_frames") or 0)
        pre_turns = build_speaker_render_turns(segments, total_frames=n_frames, fps=25.0)
        pre_cands, _ = build_shot_routing_candidates(raw_tracks, pre_turns, fps=25.0)
        asd_assignments, ambiguous_cands, asd_stats = classify_shots_by_asd(pre_cands)

        vision_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        vision_fut: concurrent.futures.Future | None = None
        anchors = select_anchor_shots(ambiguous_cands, max_panels=24) if ambiguous_cands else []
        if anchors:
            cs_bytes = build_contact_sheet_ffmpeg(anchors, ffmpeg_bin=settings.ffmpeg_bin)
            if cs_bytes:
                (work_dir / "contact_sheet.jpg").write_bytes(cs_bytes)
                vision_fut = vision_pool.submit(
                    assign_shots_with_hydrogen,
                    cs_bytes,
                    anchors,
                    speaker_visuals=speaker_visuals,
                    speaker_casting=speaker_casting,
                    settings=settings,
                    log_cb=log,
                )

        precreate_cost_usd = 0.0
        if precreate_fut is not None:
            precreated_voice_ids, precreate_cost_usd = precreate_fut.result()

        def _hybrid_anchor_builder(
            native_anchors: dict[str, tuple[Path, str]],
            ordered_segs: list[SpeechSegment],
        ) -> tuple[dict[str, tuple[bytes, str]], dict[str, Any]]:
            # Prefer explicit VTT `NOTE speaker ... | ref: ...` windows, then Stage 2 calm baseline
            # `speaker_voice_refs` / calm-filtered segments so shouting never pollutes voice cloning.
            derived_windows = build_speaker_reference_windows(
                ordered_segs,
                max_total_s=10.0,
                preferred_voice_refs=director_voice_refs,
                source_vocal_rms_10hz_db=source_vocal_rms_10hz,
            )
            ref_windows = dict(derived_windows)
            for spk, wins in vtt_ref_windows.items():
                if wins:
                    ref_windows[spk] = wins
            clips_by_spk = {
                spk: [(f"anchor_{spk}", wav_p.read_bytes())]
                for spk, (wav_p, _txt) in native_anchors.items()
            }
            converted, stats = gpu.convert_voices(
                ref_windows,
                clips_by_spk,
                stage_job_id=run_id,
                fallback_video_bytes=video_bytes,
                tau=0.3,
            )
            out_anchors: dict[str, tuple[bytes, str]] = {}
            for spk, (wav_p, ref_txt) in native_anchors.items():
                out_anchors[spk] = (converted.get(f"anchor_{spk}") or wav_p.read_bytes(), ref_txt)
            return out_anchors, stats

        def _hybrid_batch_synthesizer(
            anchors_map: dict[str, tuple[bytes, str]],
            batches: list[TTSBatch],
            pass_tag: str,
        ) -> tuple[dict[int, Path], dict[str, Any]]:
            cache_dir = work_dir / "voice" / "drama3_cache"
            out_dir = work_dir / "voice" / f"drama3_{pass_tag}"
            cache_dir.mkdir(parents=True, exist_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)

            ref_hashes = {
                spk: hashlib.sha256(wav_b).hexdigest()[:16]
                for spk, (wav_b, _txt) in anchors_map.items()
            }
            paths_by_idx: dict[int, Path] = {}
            miss_batches: list[TTSBatch] = []
            cache_hits = 0

            for b in batches:
                ckey = hash_voice_job(
                    b.speaker_id, b.text, b.delivery_style, ref_hashes.get(b.speaker_id, "")
                )
                cp = cache_dir / f"{ckey}.wav"
                if cp.exists() and cp.stat().st_size > 44:
                    p = out_dir / f"batch_{b.index:04d}.wav"
                    p.write_bytes(cp.read_bytes())
                    paths_by_idx[b.index] = p
                    cache_hits += 1
                else:
                    miss_batches.append(b)

            stats: dict[str, Any] = {"cache_hits": cache_hits, "cache_misses": len(miss_batches), "usd": 0.0}
            if miss_batches:
                refs_payload = {
                    spk: {"wav_bytes": wav_b, "text": txt}
                    for spk, (wav_b, txt) in anchors_map.items()
                }
                jobs_payload = [
                    {
                        "key": f"{pass_tag}_{b.index}",
                        "speaker_id": b.speaker_id,
                        "text": b.text,
                        "delivery_style": b.delivery_style,
                    }
                    for b in miss_batches
                ]
                wavs_out, gpu_stats = gpu.synthesize_drama3(refs_payload, jobs_payload)
                stats = {**gpu_stats, "cache_hits": cache_hits, "cache_misses": len(miss_batches)}
                for b in miss_batches:
                    wav_b = wavs_out.get(f"{pass_tag}_{b.index}")
                    if wav_b:
                        p = out_dir / f"batch_{b.index:04d}.wav"
                        p.write_bytes(wav_b)
                        paths_by_idx[b.index] = p
                        ckey = hash_voice_job(
                            b.speaker_id, b.text, b.delivery_style, ref_hashes.get(b.speaker_id, "")
                        )
                        (cache_dir / f"{ckey}.wav").write_bytes(wav_b)
            elif cache_hits:
                log(f"Stage 3 ({pass_tag}): reused {cache_hits}/{len(batches)} cached voice batch(es).")
            return paths_by_idx, stats

        log("Stage 3 (Voice): synthesizing Setup B (OpenVoice v2 anchor -> audio.cpp Drama 3)...")
        t3 = time.monotonic()
        voices_handed_to_stage3 = True
        voice_res = run_voice_synthesis(
            segments,
            bg_wav,
            work_dir,
            source_lang=options.source_lang,
            target_lang=options.target_lang,
            accent=options.accent,
            accent_style_prompt=options.accent_style_prompt,
            speaker_casting=speaker_casting,
            locked_voice_ids=precreated_voice_ids,
            cleanup_locked_voices=True,
            multi_speaker=options.multi_speaker,
            mix_room_tone=options.mix_room_tone,
            target_lufs=settings.audio_target_lufs,
            total_duration_s=duration_s,
            hybrid_anchor_builder=_hybrid_anchor_builder,
            hybrid_batch_synthesizer=_hybrid_batch_synthesizer,
            source_vocal_rms_10hz_db=source_vocal_rms_10hz,
            settings=settings,
            log_cb=log,
        )
        metrics["timings"]["voice_s"] = round(time.monotonic() - t3, 2)
        metrics["costs_usd"]["voice"] = round(voice_res.estimated_cost_usd + precreate_cost_usd, 5)
        metrics["costs_usd"]["voice_clone_gpu"] = float(voice_res.voice_cloning_stats.get("usd") or 0.0)

        # Stage 3 voice synthesis is done — immediately swap Drama 3 out and preload TBDub + Wan2.2_VAE
        # in the background while Stage 4 Vision tiebreak, subtitles, and FLAC encoding finish!
        preload_fn = getattr(gpu, "preload", None)
        if callable(preload_fn):
            preload_fn("tbdub")

        # Apply updated Pass-2 text & placed timestamps onto segments
        updated_segs: list[SpeechSegment] = []
        for seg in segments:
            new_txt = voice_res.updated_segment_texts.get(seg.index, seg.translated_text)
            placed = voice_res.segment_placements.get(seg.index)
            updated_segs.append(
                replace(
                    seg,
                    translated_text=new_txt,
                    placed_start=placed[0] if placed else seg.placed_start,
                    placed_end=placed[1] if placed else seg.placed_end,
                )
            )
        segments = updated_segs

        # Collect Stage 4 Vision tiebreak results (overlapped with Stage 3)
        vision_assignments = dict(asd_assignments)
        v_usd = 0.0
        if vision_fut is not None:
            v_map, v_usd, _ = vision_fut.result()
            vision_assignments.update(v_map)
        vision_pool.shutdown(wait=False)
        metrics["costs_usd"]["vision_route"] = v_usd

        # Generate zero-cost SRT & VTT subtitles
        subs = None
        if options.enable_subtitles:
            subs = generate_subtitle_files(
                segments,
                work_dir,
                aligned_clips=voice_res.aligned_clips,
                segment_placements=voice_res.segment_placements,
            )

        # Resolve final lip-sync render spans
        final_turns = _attach_audio_keys(
            build_speaker_render_turns(segments, total_frames=n_frames, fps=25.0),
            voice_res.speaker_dry_tracks_by_id,
        )
        final_cands, _ = build_shot_routing_candidates(raw_tracks, final_turns, fps=25.0)
        render_jobs, route_stats = resolve_render_jobs_from_vision(
            final_cands,
            vision_assignments,
            total_frames=n_frames,
            cut_indices=raw_tracks.get("cut_indices") or raw_tracks.get("cuts") or [],
        )
        metrics["routing"] = {**route_stats, **{k: v for k, v in asd_stats.items() if k != "per_shot"}}

        # ==================================================================
        # STAGE 5: LIP-SYNC RENDER (TBDub V1.1 INT8 + Sage2++ + Wan2.2_VAE) & REMUX
        # ==================================================================
        needed_keys = {str(rj["audio_key"]) for rj in render_jobs}
        audio_flac_map: dict[str, bytes] = {}
        for akey in sorted(needed_keys):
            wav_p = work_dir / akey
            if not wav_p.exists():
                wav_p = voice_res.dubbed_vocals_dry_wav
            audio_flac_map[akey] = encode_wav_to_flac_bytes(wav_p, ffmpeg_bin=settings.ffmpeg_bin)

        log(f"Stage 5 (Lip-Sync): rendering {len(render_jobs)} span(s) on {gpu.backend_name}...")
        t5 = time.monotonic()
        silent_mp4 = work_dir / "lipsync_silent.mp4"
        source_fps_str = ""
        if options.nle_bundle:
            try:
                vinfo = probe_video_stream_info(source_video, ffprobe_bin=settings.ffprobe_bin)
                source_fps_str = f"{vinfo.fps_num}/{vinfo.fps_den}"
            except Exception:
                source_fps_str = ""

        alpha_spans: list[AlphaOverlaySpan] = []
        if render_jobs:
            render_kwargs: dict[str, Any] = {
                "stage_job_id": run_id,
                "video_bytes": video_bytes,
            }
            if options.nle_bundle:
                render_kwargs["export_alpha_overlays"] = True
                render_kwargs["source_fps_str"] = source_fps_str
            silent_bytes, render_stats = gpu.render(
                render_jobs,
                audio_flac_map,
                **render_kwargs,
            )
            raw_overlays = list(render_stats.pop("alpha_overlays", None) or [])
            if options.nle_bundle and raw_overlays:
                alpha_tmp_dir = work_dir / "nle_bundle" / "media" / "lipsync"
                alpha_tmp_dir.mkdir(parents=True, exist_ok=True)
                for ov in raw_overlays:
                    mov_b = ov.get("mov_bytes")
                    if not mov_b:
                        continue
                    fname = str(ov.get("filename") or f"shot_{int(ov.get('span_index', 0)) + 1:03d}_alpha.mov")
                    mp = alpha_tmp_dir / fname
                    mp.write_bytes(mov_b)
                    alpha_spans.append(
                        AlphaOverlaySpan(
                            span_index=int(ov.get("span_index", 0)),
                            speaker_id=str(ov.get("speaker_id") or "SPEAKER_00"),
                            start_s=float(ov.get("start_s", 0.0)),
                            end_s=float(ov.get("end_s", 0.0)),
                            mov_path=mp,
                        )
                    )
            if silent_bytes:
                silent_mp4.write_bytes(silent_bytes)
                video_for_remux = silent_mp4
            else:
                video_for_remux = source_video
        else:
            render_stats = {"spans_rendered": 0, "num_clips": 0, "wall_total_s": 0.0, "actual_run_usd": 0.0}
            video_for_remux = source_video

        metrics["timings"]["render_s"] = round(time.monotonic() - t5, 2)
        metrics["costs_usd"]["render_gpu"] = float(render_stats.get("actual_run_usd") or 0.0)
        metrics["render_stats"] = render_stats

        if video_for_remux.exists():
            t_rmx = time.monotonic()
            remux_high_quality_audio(
                video_for_remux,
                voice_res.dubbed_audio_wav,
                final_mp4,
                subtitle_srt=subs.target_srt if subs else None,
                burn_subtitles=options.burn_subtitles,
                subtitle_lang=options.target_lang,
                ffmpeg_bin=settings.ffmpeg_bin,
            )
            silent_mp4.unlink(missing_ok=True)
            metrics["timings"]["remux_s"] = round(time.monotonic() - t_rmx, 2)

        if options.nle_bundle:
            t_nle = time.monotonic()
            nle_bundle_dir = export_nle_bundle(
                work_dir / "nle_bundle",
                source_video=source_video,
                target_lang=options.target_lang,
                bg_stem_wav=bg_wav if bg_wav.exists() else None,
                speaker_dry_tracks=voice_res.speaker_dry_tracks_by_id,
                aligned_clips=voice_res.aligned_clips,
                alpha_overlays=alpha_spans,
                segments=segments,
                subtitles_srt=subs.target_srt if subs else None,
                subtitles_vtt=subs.target_vtt if subs else None,
                ffmpeg_bin=settings.ffmpeg_bin,
                ffprobe_bin=settings.ffprobe_bin,
            )
            metrics["timings"]["nle_bundle_s"] = round(time.monotonic() - t_nle, 2)
            log(f"Exported NLE bundle ({len(alpha_spans)} ProRes 4444 alpha overlays) -> {nle_bundle_dir}")
    finally:
        if precreate_fut is not None and not voices_handed_to_stage3:
            try:
                pre_ids, _ = precreate_fut.result(timeout=5.0)
                precreated_voice_ids.update(pre_ids)
            except Exception:
                pass
            if precreated_voice_ids:
                delete_vertex_voices(list(precreated_voice_ids.values()), settings=settings, log_cb=log)
        if precreate_pool is not None:
            precreate_pool.shutdown(wait=False)
        gpu.cleanup(run_id)

    metrics["timings"]["total_wall_s"] = round(time.monotonic() - t_pipe0, 2)
    total_usd = round(sum(float(v) for v in metrics["costs_usd"].values()), 5)
    metrics["costs_usd"]["total"] = total_usd
    metrics["usd_per_min"] = round(total_usd / max(0.01, duration_s / 60.0), 4)
    metrics["gantt_events"] = gpu.get_timeline()
    (work_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")

    return PipelineArtifacts(
        source_mp4=source_video,
        final_dubbed_mp4=final_mp4 if final_mp4.exists() else None,
        script_vtt=script_vtt_out if script_vtt_out.exists() else None,
        nle_bundle_dir=nle_bundle_dir,
        bg_stem_wav=bg_wav if bg_wav.exists() else None,
        dubbed_audio_wav=voice_res.dubbed_audio_wav,
        dubbed_vocals_dry_wav=voice_res.dubbed_vocals_dry_wav,
        speaker_dry_tracks=voice_res.speaker_dry_tracks,
        segments=segments,
        speaker_casting=speaker_casting,
        speaker_visuals=speaker_visuals,
        subtitles_target_srt=subs.target_srt if subs else None,
        subtitles_target_vtt=subs.target_vtt if subs else None,
        subtitles_source_srt=subs.source_srt if subs else None,
        subtitles_source_vtt=subs.source_vtt if subs else None,
        metrics=metrics,
    )
