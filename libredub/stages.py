"""Composable stage entrypoints for agent-driven CLI workflows (`libredub prepare` / `voice` / `render`).

Allows any coding agent (Claude Code, Codex, Antigravity, Cursor) to orchestrate the GPU pipeline
directly with zero external LLM API keys:
  1. `run_prepare_stage`: Stage 1 GPU stems + face tracking + proxy MP4 + shot overview + optional Whisper.
  2. `run_voice_stage`:   Stage 3 zero-key Drama 3 + OpenVoice v2 synthesis + `timing_report.json` +
                          `ambiguous_shots.jpg` when Light-ASD needs visual tiebreak.
  3. `run_render_stage`:  Stage 4 TBDub lip-sync + remux + subtitles + optional DaVinci Resolve / Premiere bundle.
"""

from __future__ import annotations

import copy
import inspect
import json
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

from libredub.common.ffmpeg import encode_wav_to_flac_bytes, probe_media_duration, run_ffmpeg, transcode_director_proxy
from libredub.common.nle_bundle import AlphaOverlaySpan, export_nle_bundle, probe_video_stream_info
from libredub.common.script_vtt import parse_dub_script_vtt, write_dub_script_vtt
from libredub.common.subtitles import generate_subtitle_files
from libredub.config import FPS, Settings
from libredub.gpu.client import GPUClient, create_gpu_client
from libredub.gpu.wire import _from_json_safe, _to_json_safe
from libredub.stage1_prepare.windows import build_speaker_reference_windows, extract_vocal_windows_from_envelope
from libredub.stage3_voice.engine import VoiceEngine
from libredub.stage3_voice.synthesize import run_voice_synthesis
from libredub.stage4_lipsync.remux import remux_high_quality_audio
from libredub.stage4_lipsync.routing import (
    FaceAssignments,
    build_render_jobs,
    build_shot_routing_candidates,
    build_speaker_render_turns,
    classify_shots_by_asd,
)
from libredub.stage4_lipsync.vision_tiebreak import build_contact_sheet_ffmpeg, select_anchor_shots
from libredub.types import AlignedClip, DubOptions, SpeechSegment


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _build_overview_contact_sheet(raw_tracks: dict[str, Any], out_jpg: Path, *, ffmpeg_bin: str) -> Path | None:
    """Build a visual shot overview contact sheet for text+image agents from Stage 1 tracked shots."""
    shots = raw_tracks.get("shots") or []
    candidates: list[dict[str, Any]] = []
    for sh in shots:
        if not sh.get("keyframe_jpg"):
            continue
        s0, s1 = int(sh.get("s0", 0)), int(sh.get("s1", 0))
        tracks = sh.get("tracks") or []
        candidates.append(
            {
                "shot_id": int(sh.get("shot_id", 0)),
                "time_range": f"{s0 / FPS:.1f}s-{s1 / FPS:.1f}s",
                "num_faces": len(tracks),
                "total_speech_f": max(1, s1 - s0),
                "keyframe_jpg": bytes(sh["keyframe_jpg"]),
                "active_speakers": [{"speaker_id": f"{len(tracks)}f"}],
                "tracks": tracks,
            }
        )
    if not candidates:
        return None
    picked = select_anchor_shots(candidates, max_panels=24)
    sheet = build_contact_sheet_ffmpeg(picked, ffmpeg_bin=ffmpeg_bin)
    if not sheet:
        return None
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    out_jpg.write_bytes(sheet)
    return out_jpg


def parse_face_overrides(path: Path) -> dict[tuple[int, str], int | None]:
    """Load agent-supplied face overrides (`{"assignments": [{"shot_id", "speaker_id", "track_id"}]}`)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict[tuple[int, str], int | None] = {}
    entries = raw.get("assignments") if isinstance(raw, dict) else (raw if isinstance(raw, list) else None)
    if isinstance(entries, list):
        for item in entries:
            if not isinstance(item, dict) or "shot_id" not in item:
                continue
            sid = int(item["shot_id"])
            spk = str(item.get("speaker_id") or "").strip()
            if not spk:
                continue
            tid = item.get("track_id")
            out[(sid, spk)] = None if tid is None else int(tid)
        return out
    if isinstance(raw, dict):
        for key, val in raw.items():
            if ":" not in str(key):
                continue
            s_part, spk = str(key).split(":", 1)
            out[(int(s_part), spk.strip())] = None if val is None else int(val)
    return out


class _BgWavWorker:
    """Stand-in for an in-process worker that has Stage 1 write the background stem straight to `bg_wav`."""

    def __init__(self, worker: Any, bg_wav: Path) -> None:
        self._worker = worker
        self._bg_wav = bg_wav

    def prepare_media_and_stems(self, video_bytes: bytes, **kwargs: Any) -> tuple[bytes, dict[str, Any], dict[str, Any]]:
        return self._worker.prepare_media_and_stems(video_bytes, bg_wav_out_path=self._bg_wav, **kwargs)


def _client_writing_bg_wav(gpu: GPUClient, bg_wav: Path) -> GPUClient:
    """Client whose `prepare()` skips the FLAC round trip when its worker runs in this process and supports it."""
    worker = getattr(gpu, "_worker", None)
    prepare_fn = getattr(worker, "prepare_media_and_stems", None)
    if not isinstance(gpu, GPUClient) or not callable(prepare_fn):
        return gpu
    if "bg_wav_out_path" not in inspect.signature(prepare_fn).parameters:
        return gpu
    local = copy.copy(gpu)
    local._worker = _BgWavWorker(worker, bg_wav)
    return local


def _preload_next_engine(gpu: GPUClient, target: str, *, caller_owns_gpu: bool) -> None:
    """Warm the next stage's engine in the background while the agent thinks. Never raises.

    Skipped for an in-process worker this stage created itself: that process is about to exit, which would
    waste the load and orphan the detached `audiocpp_server`.
    """
    if os.environ.get("LIBREDUB_DISABLE_PRELOAD", "").strip() == "1":
        return
    if not caller_owns_gpu and getattr(gpu, "_worker", None) is not None:
        return
    try:
        preload = getattr(gpu, "preload", None) or getattr(gpu, "preload_engine", None)
        if callable(preload):
            preload(target)
    except Exception:
        pass


# ----------------------------------------------------------------------
# Step 1: Prepare
# ----------------------------------------------------------------------
def run_prepare_stage(
    source_video: Path,
    work_dir: Path,
    settings: Settings,
    *,
    source_lang: str = "",
    with_whisper: bool = False,
    gpu_client: GPUClient | None = None,
    log_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run Stage 1 on GPU and persist resumable state + proxy MP4 + shot sheet + optional Whisper transcript."""
    log = log_cb or (lambda msg: print(f"[libredub] {msg}", flush=True))
    t0 = time.monotonic()
    work_dir.mkdir(parents=True, exist_ok=True)
    prep_dir = work_dir / "prepare"
    prep_dir.mkdir(parents=True, exist_ok=True)

    gpu = gpu_client or create_gpu_client(settings)
    duration_s = probe_media_duration(source_video, ffprobe_bin=settings.ffprobe_bin)
    job_id = f"libredub_{uuid.uuid4().hex[:10]}"
    video_bytes = source_video.read_bytes()

    log(
        f"Stage 1 (Prepare): separating stems, tracking faces"
        f"{', and transcribing with Whisper v3 Turbo' if with_whisper else ''} on {gpu.backend_name}..."
    )
    bg_wav = work_dir / "bg_stem.wav"
    bg_wav_partial = work_dir / "bg_stem.partial.wav"
    bg_wav_partial.unlink(missing_ok=True)
    proxy_mp4 = prep_dir / "proxy.mp4"
    with ThreadPoolExecutor(max_workers=1) as pool:
        # Compact proxy for native audio/video agents (and lightweight preview), encoded while the GPU works
        f_proxy = pool.submit(transcode_director_proxy, source_video, proxy_mp4, ffmpeg_bin=settings.ffmpeg_bin)
        bg_flac, stats, raw_tracks = _client_writing_bg_wav(gpu, bg_wav_partial).prepare(
            video_bytes,
            stage_job_id=job_id,
            transcribe=with_whisper,
            source_lang=source_lang,
        )
        f_proxy.result()

    if bg_flac:
        bg_flac_path = work_dir / "bg_stem.flac"
        bg_flac_path.write_bytes(bg_flac)
        run_ffmpeg(
            ["-i", str(bg_flac_path), "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2", str(bg_wav)],
            ffmpeg_bin=settings.ffmpeg_bin,
        )
        bg_flac_path.unlink(missing_ok=True)
    elif bg_wav_partial.exists():
        bg_wav_partial.replace(bg_wav)
    else:
        raise RuntimeError("Stage 1 returned no background stem.")

    vocal_env = list(stats.get("vocal_env_25hz_db") or [])
    speech_windows = extract_vocal_windows_from_envelope(vocal_env, fps=FPS)

    # Shot overview contact sheet (for visual speaker context on text+image agents)
    overview_jpg = _build_overview_contact_sheet(
        raw_tracks, prep_dir / "contact_sheet.jpg", ffmpeg_bin=settings.ffmpeg_bin
    )

    transcript = stats.pop("transcript", None)
    transcript_json: Path | None = None
    if isinstance(transcript, dict):
        transcript_json = prep_dir / "transcript.json"
        _write_json(transcript_json, transcript)

    shot_boundaries = [
        [round(int(s.get("s0", 0)) / float(FPS), 2), round(int(s.get("s1", 0)) / float(FPS), 2)]
        for s in (raw_tracks.get("shots") or [])
    ]
    _write_json(prep_dir / "raw_tracks.json", _to_json_safe(raw_tracks))
    state = {
        "job_id": job_id,
        "source_video": str(source_video.resolve()),
        "duration_s": round(duration_s, 3),
        "bg_wav": str(bg_wav),
        "vocal_rms_10hz_db": stats.get("vocals_rms_10hz_db"),
        "vocal_env_25hz_db": vocal_env,
        "speech_windows": [[round(a, 2), round(b, 2)] for a, b in speech_windows],
        "shot_boundaries": shot_boundaries,
        "prepare_gpu_usd": round(float(stats.get("usd") or 0.0), 5),
        "prepare_s": round(time.monotonic() - t0, 2),
        "shots": len(shot_boundaries),
        "total_frames": int(raw_tracks.get("total_frames") or 0),
    }
    _write_json(prep_dir / "state.json", state)
    _preload_next_engine(gpu, "drama3", caller_owns_gpu=gpu_client is not None)

    summary = {
        "work_dir": str(work_dir),
        "duration_s": round(duration_s, 2),
        "prepare_s": state["prepare_s"],
        "prepare_gpu_usd": state["prepare_gpu_usd"],
        "shots": state["shots"],
        "shot_boundaries": state["shot_boundaries"],
        "speech_windows": state["speech_windows"],
        "proxy_mp4": str(proxy_mp4),
        "contact_sheet_jpg": str(overview_jpg) if overview_jpg else None,
        "transcript_json": str(transcript_json) if transcript_json else None,
        "untranscribed_vocal_tails": (transcript or {}).get("untranscribed_vocal_tails", []) if isinstance(transcript, dict) else [],
        "script_vtt_target": str(work_dir / "dub_script.vtt"),
    }
    log(f"Prepare done in {state['prepare_s']:.1f}s ({state['shots']} shots, {len(speech_windows)} vocal windows).")
    return summary


def _load_prepare_state(work_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    prep_dir = work_dir / "prepare"
    state_p = prep_dir / "state.json"
    tracks_p = prep_dir / "raw_tracks.json"
    if not state_p.exists() or not tracks_p.exists():
        raise FileNotFoundError(
            f"Prepared Stage 1 state not found in {prep_dir}. Run `libredub prepare <video> --out {work_dir}` first."
        )
    state = json.loads(state_p.read_text(encoding="utf-8"))
    raw_tracks = _from_json_safe(json.loads(tracks_p.read_text(encoding="utf-8")))
    return state, raw_tracks


# ----------------------------------------------------------------------
# Step 2: Voice (+ Timing Report + Ambiguous Shot Check)
# ----------------------------------------------------------------------
def run_voice_stage(
    source_video: Path,
    script_vtt: Path,
    work_dir: Path,
    settings: Settings,
    *,
    gpu_client: GPUClient | None = None,
    log_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run Stage 3 voice synthesis from an agent/user-authored WebVTT script and check for timing/face issues."""
    log = log_cb or (lambda msg: print(f"[libredub] {msg}", flush=True))
    t0 = time.monotonic()
    gpu = gpu_client or create_gpu_client(settings)

    if not (work_dir / "prepare" / "state.json").exists():
        run_prepare_stage(source_video, work_dir, settings, gpu_client=gpu, log_cb=log)
    prep_state, raw_tracks = _load_prepare_state(work_dir)

    parsed = parse_dub_script_vtt(script_vtt)
    if not parsed.segments:
        raise ValueError(f"Script VTT contains no valid cues: {script_vtt}")

    options = DubOptions(
        source_lang=parsed.source_lang or "en",
        target_lang=parsed.target_lang or "es",
        accent=parsed.accent or parsed.target_lang or "es",
        accent_style_prompt=parsed.accent_style_prompt or "",
        script_vtt=script_vtt,
    )
    vocal_rms_10hz = prep_state.get("vocal_rms_10hz_db")
    derived_refs = build_speaker_reference_windows(parsed.segments, source_vocal_rms_10hz_db=vocal_rms_10hz)
    ref_windows = {**derived_refs, **{k: v for k, v in parsed.speaker_ref_windows.items() if v}}

    video_bytes = source_video.read_bytes()
    job_id = str(prep_state.get("job_id") or f"libredub_{uuid.uuid4().hex[:10]}")
    bg_wav = Path(prep_state["bg_wav"])
    duration_s = float(prep_state.get("duration_s") or probe_media_duration(source_video, ffprobe_bin=settings.ffprobe_bin))

    engine = VoiceEngine(
        gpu,
        work_dir / "voice",
        job_id=job_id,
        video_bytes=video_bytes,
        ref_windows=ref_windows,
        speaker_casting=dict(parsed.speaker_casting),
        options=options,
        settings=settings,
        log=log,
    )
    voice = run_voice_synthesis(
        parsed.segments,
        bg_wav,
        work_dir,
        engine=engine,
        options=options,
        speaker_casting=dict(parsed.speaker_casting),
        speaker_visuals=dict(parsed.speaker_visuals),
        total_duration_s=duration_s,
        source_vocal_rms_10hz_db=vocal_rms_10hz,
        settings=settings,
        log_cb=log,
    )

    placed_segments = [
        replace(
            seg,
            placed_start=voice.segment_placements.get(seg.index, (seg.placed_start, seg.placed_end))[0],
            placed_end=voice.segment_placements.get(seg.index, (seg.placed_start, seg.placed_end))[1],
        )
        for seg in parsed.segments
    ]

    # Mirror the working script in work_dir/dub_script.vtt if caller passed a different path
    canon_vtt = work_dir / "dub_script.vtt"
    if script_vtt.resolve() != canon_vtt.resolve():
        write_dub_script_vtt(
            canon_vtt,
            placed_segments,
            source_lang=options.source_lang,
            target_lang=options.target_lang,
            accent=options.accent,
            accent_style_prompt=options.accent_style_prompt,
            speaker_casting=dict(parsed.speaker_casting),
            speaker_visuals=dict(parsed.speaker_visuals),
            speaker_ref_windows=ref_windows,
        )

    # Check Light-ASD face routing now so the calling agent can inspect ambiguous shots BEFORE rendering.
    # Subtract any shots already resolved in an existing face_overrides.json so re-runs report 0 once handled.
    turns = build_speaker_render_turns(
        placed_segments,
        total_frames=int(raw_tracks.get("total_frames") or 0),
        fps=FPS,
        cut_indices=raw_tracks.get("cut_indices") or [],
    )
    _clear, unclear, asd_stats = classify_shots_by_asd(build_shot_routing_candidates(raw_tracks, turns, fps=FPS))
    existing_overrides_path = work_dir / "face_overrides.json"
    if unclear and existing_overrides_path.exists():
        try:
            existing_ov = parse_face_overrides(existing_overrides_path)
            unclear = [
                c
                for c in unclear
                if any(
                    (int(c["shot_id"]), str(sp["speaker_id"])) not in existing_ov
                    for sp in (c.get("active_speakers") or [])
                )
            ]
        except Exception:
            pass
    ambig_jpg = work_dir / "ambiguous_shots.jpg"
    ambig_json = work_dir / "ambiguous_shots.json"
    ambig_jpg_out: str | None = None
    ambig_json_out: str | None = None
    if unclear:
        anchors = select_anchor_shots(unclear, max_panels=24)
        sheet = build_contact_sheet_ffmpeg(anchors, ffmpeg_bin=settings.ffmpeg_bin)
        if sheet:
            ambig_jpg.write_bytes(sheet)
            ambig_jpg_out = str(ambig_jpg)
        _write_json(
            ambig_json,
            {
                "instructions": (
                    "Inspect ambiguous_shots.jpg and write face_overrides.json as "
                    '{"assignments": [{"shot_id": <int>, "speaker_id": "<SPEAKER_ID>", "track_id": <int or null>}]}'
                ),
                "speaker_visuals": dict(parsed.speaker_visuals),
                "speaker_casting": dict(parsed.speaker_casting),
                "shots": [
                    {
                        "shot_id": int(c["shot_id"]),
                        "time_range": c.get("time_range", ""),
                        "num_faces": int(c.get("num_faces", 0)),
                        "speaking": [str(sp["speaker_id"]) for sp in (c.get("active_speakers") or [])],
                        "available_tracks": [int(tr["track_id"]) for tr in (c.get("tracks") or [])],
                    }
                    for c in anchors
                ],
            },
        )
        ambig_json_out = str(ambig_json)
    else:
        ambig_jpg.unlink(missing_ok=True)
        ambig_json.unlink(missing_ok=True)

    voice_state = {
        "script_vtt": str(script_vtt.resolve()),
        "source_lang": options.source_lang,
        "target_lang": options.target_lang,
        "accent": options.accent,
        "accent_style_prompt": options.accent_style_prompt,
        "speaker_casting": dict(parsed.speaker_casting),
        "speaker_visuals": dict(parsed.speaker_visuals),
        "dubbed_audio_wav": str(voice.dubbed_audio_wav),
        "dubbed_vocals_dry_wav": str(voice.dubbed_vocals_dry_wav),
        "speaker_dry_tracks": {k: str(v) for k, v in voice.speaker_dry_tracks.items()},
        "aligned_clips": [
            {
                "index": c.index,
                "start_s": c.start_s,
                "end_s": c.end_s,
                "audio_path": str(c.audio_path),
                "applied_atempo": c.applied_atempo,
                "speaker_id": c.speaker_id,
            }
            for c in voice.aligned_clips
        ],
        "segment_placements": {str(k): list(v) for k, v in voice.segment_placements.items()},
        "segments": [s.model_dump() for s in placed_segments],
        "anchor_model": settings.active_anchor_model,
        "voice_s": round(time.monotonic() - t0, 2),
        "gpu_cost_usd": voice.gpu_cost_usd,
        "asd_stats": asd_stats,
    }
    _write_json(work_dir / "voice" / "voice_state.json", voice_state)

    timing_report = work_dir / "voice" / "timing_report.json"
    summary = {
        "work_dir": str(work_dir),
        "voice_s": voice_state["voice_s"],
        "anchor_model": settings.active_anchor_model,
        "gpu_cost_usd": voice.gpu_cost_usd,
        "dubbed_audio_wav": str(voice.dubbed_audio_wav),
        "flagged_timing_count": int(voice.feedback_stats.get("flagged_count") or 0),
        "timing_report_json": str(timing_report) if timing_report.exists() else None,
        "ambiguous_shots_count": len(unclear),
        "ambiguous_shots_jpg": ambig_jpg_out,
        "ambiguous_shots_json": ambig_json_out,
        "face_overrides_target": str(work_dir / "face_overrides.json"),
    }
    if summary["flagged_timing_count"] == 0:
        # Clean timing means render comes next; otherwise the agent re-runs voice and Drama 3 must stay loaded.
        _preload_next_engine(gpu, "tbdub", caller_owns_gpu=gpu_client is not None)
    log(
        f"Voice done in {voice_state['voice_s']:.1f}s "
        f"(flagged_timing={summary['flagged_timing_count']}, ambiguous_shots={summary['ambiguous_shots_count']})."
    )
    return summary


# ----------------------------------------------------------------------
# Step 3: Render & Export
# ----------------------------------------------------------------------
def run_render_stage(
    source_video: Path,
    work_dir: Path,
    settings: Settings,
    *,
    face_overrides_path: Path | None = None,
    nle_bundle: bool = False,
    enable_subtitles: bool = True,
    burn_subtitles: bool = False,
    gpu_client: GPUClient | None = None,
    log_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run Stage 4 TBDub lip-sync, audio remux, subtitles, and optional NLE bundle from cached Stages 1 & 3."""
    log = log_cb or (lambda msg: print(f"[libredub] {msg}", flush=True))
    t0 = time.monotonic()

    prep_state, raw_tracks = _load_prepare_state(work_dir)
    voice_state_p = work_dir / "voice" / "voice_state.json"
    if not voice_state_p.exists():
        raise FileNotFoundError(
            f"Voice state not found at {voice_state_p}. Run `libredub voice <video> --script <vtt> --out {work_dir}` first."
        )
    vstate = json.loads(voice_state_p.read_text(encoding="utf-8"))

    segments = [SpeechSegment(**s) for s in vstate["segments"]]
    aligned_clips = [
        AlignedClip(
            index=int(c["index"]),
            start_s=float(c["start_s"]),
            end_s=float(c["end_s"]),
            audio_path=Path(c["audio_path"]),
            applied_atempo=float(c.get("applied_atempo", 1.0)),
            speaker_id=str(c.get("speaker_id", "SPEAKER_00")),
        )
        for c in vstate["aligned_clips"]
    ]
    placements = {int(k): (float(v[0]), float(v[1])) for k, v in vstate["segment_placements"].items()}
    dubbed_audio_wav = Path(vstate["dubbed_audio_wav"])
    dubbed_vocals_dry_wav = Path(vstate["dubbed_vocals_dry_wav"])
    speaker_dry_tracks = {k: Path(v) for k, v in vstate["speaker_dry_tracks"].items()}
    bg_wav = Path(prep_state["bg_wav"])
    job_id = str(prep_state["job_id"])
    duration_s = float(prep_state["duration_s"])
    target_lang = str(vstate.get("target_lang") or "es")

    # Resolve faces: Light-ASD clear + agent face_overrides.json
    turns = build_speaker_render_turns(
        segments,
        total_frames=int(raw_tracks.get("total_frames") or 0),
        fps=FPS,
        cut_indices=raw_tracks.get("cut_indices") or [],
    )
    clear, _unclear, asd_stats = classify_shots_by_asd(build_shot_routing_candidates(raw_tracks, turns, fps=FPS))
    overrides: dict[tuple[int, str], int | None] = {}
    ov_path = face_overrides_path or (work_dir / "face_overrides.json")
    if ov_path.exists():
        overrides = parse_face_overrides(ov_path)
        log(f"Loaded {len(overrides)} face override(s) from {ov_path.name}.")

    merged_tracks = {**clear, **overrides}
    faces = FaceAssignments(tracks=merged_tracks, stats=asd_stats, cost_usd=0.0)
    render_jobs, job_stats = build_render_jobs(raw_tracks, segments, faces, speaker_dry_tracks)

    gpu = gpu_client or create_gpu_client(settings)
    video_bytes = source_video.read_bytes()
    overlays: list[AlphaOverlaySpan] = []
    render_stats: dict[str, Any] = {"spans_rendered": 0, "num_clips": 0}
    rendered_video = source_video
    render_usd = 0.0

    try:
        if render_jobs:
            log(f"Stage 4 (Lip-Sync): rendering {len(render_jobs)} span(s) on {gpu.backend_name}...")
            wav_by_key = {p.name: p for p in (*speaker_dry_tracks.values(), dubbed_vocals_dry_wav)}
            audio = {
                key: encode_wav_to_flac_bytes(wav_by_key.get(key, dubbed_vocals_dry_wav), ffmpeg_bin=settings.ffmpeg_bin)
                for key in sorted({str(job["audio_key"]) for job in render_jobs})
            }
            kwargs: dict[str, Any] = {}
            if nle_bundle:
                kwargs["export_alpha_overlays"] = True
                try:
                    info = probe_video_stream_info(source_video, ffprobe_bin=settings.ffprobe_bin)
                    kwargs["source_fps_str"] = f"{info.fps_num}/{info.fps_den}"
                except Exception as exc:
                    log(f"Warning: could not read source frame rate ({exc}); overlays stay at 25 fps.")
            silent_bytes, render_stats = gpu.render(
                render_jobs, audio, stage_job_id=job_id, video_bytes=video_bytes, **kwargs
            )
            render_usd = float(render_stats.get("actual_run_usd") or 0.0)
            raw_overlays = render_stats.pop("alpha_overlays", None)
            ov_dir = work_dir / "nle_bundle" / "media" / "lipsync"
            for ov in raw_overlays or []:
                if not ov.get("mov_bytes"):
                    continue
                idx = int(ov.get("span_index", 0))
                ov_dir.mkdir(parents=True, exist_ok=True)
                mov_p = ov_dir / str(ov.get("filename") or f"shot_{idx + 1:03d}_alpha.mov")
                mov_p.write_bytes(ov["mov_bytes"])
                overlays.append(
                    AlphaOverlaySpan(
                        span_index=idx,
                        speaker_id=str(ov.get("speaker_id") or "SPEAKER_00"),
                        start_s=float(ov.get("start_s", 0.0)),
                        end_s=float(ov.get("end_s", 0.0)),
                        mov_path=mov_p,
                    )
                )
            if silent_bytes:
                silent_mp4 = work_dir / "lipsync_silent.mp4"
                silent_mp4.write_bytes(silent_bytes)
                rendered_video = silent_mp4

        subs = (
            generate_subtitle_files(
                segments, work_dir, aligned_clips=aligned_clips, segment_placements=placements
            )
            if enable_subtitles
            else None
        )

        final_mp4 = work_dir / "final_dubbed.mp4"
        remux_high_quality_audio(
            rendered_video,
            dubbed_audio_wav,
            final_mp4,
            subtitle_srt=subs.target_srt if subs else None,
            burn_subtitles=burn_subtitles,
            subtitle_lang=target_lang,
            ffmpeg_bin=settings.ffmpeg_bin,
        )
        if rendered_video != source_video:
            rendered_video.unlink(missing_ok=True)

        nle_dir: Path | None = None
        if nle_bundle:
            nle_dir = export_nle_bundle(
                work_dir / "nle_bundle",
                source_video=source_video,
                target_lang=target_lang,
                bg_stem_wav=bg_wav,
                speaker_dry_tracks=speaker_dry_tracks,
                aligned_clips=aligned_clips,
                alpha_overlays=overlays,
                segments=segments,
                subtitles_srt=subs.target_srt if subs else None,
                subtitles_vtt=subs.target_vtt if subs else None,
                ffmpeg_bin=settings.ffmpeg_bin,
                ffprobe_bin=settings.ffprobe_bin,
            )
            log(f"Exported NLE bundle ({len(overlays)} ProRes 4444 alpha overlays) -> {nle_dir}")
    finally:
        gpu.cleanup(job_id)

    render_s = round(time.monotonic() - t0, 2)
    costs = {
        "prepare_gpu": round(float(prep_state.get("prepare_gpu_usd") or 0.0), 5),
        "voice_gpu": round(float(vstate.get("gpu_cost_usd") or 0.0), 5),
        "render_gpu": round(render_usd, 5),
    }
    costs["total"] = round(sum(costs.values()), 5)
    metrics = {
        "duration_s": round(duration_s, 2),
        "backend": gpu.backend_name,
        "timings": {
            "prepare_s": prep_state.get("prepare_s", 0.0),
            "voice_s": vstate.get("voice_s", 0.0),
            "render_s": render_s,
        },
        "costs_usd": costs,
        "usd_per_min": round(costs["total"] / max(0.01, duration_s / 60.0), 4),
        "routing": {**asd_stats, **job_stats},
        "render_stats": render_stats,
    }
    _write_json(work_dir / "metrics.json", metrics)

    summary = {
        "final_dubbed_mp4": str(final_mp4),
        "nle_bundle_dir": str(nle_dir) if nle_dir else None,
        "render_s": render_s,
        "costs_usd": costs,
        "usd_per_min": metrics["usd_per_min"],
    }
    log(f"Render done in {render_s:.1f}s -> {final_mp4} (est. ${costs['total']:.4f}, ${metrics['usd_per_min']:.3f}/min).")
    return summary
