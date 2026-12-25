"""Composable stage entrypoints for agent-driven CLI workflows (`libredub prepare` / `voice` / `render`).

Allows any coding agent (Claude Code, Codex, Antigravity, Cursor) to orchestrate the GPU pipeline
directly with zero external LLM API keys:
  1. `run_prepare_stage`: Stage 1 GPU stems + face tracking + proxy MP4 + shot overview + optional Whisper.
  2. `run_voice_stage`:   Stage 3 zero-key Drama 3 + OpenVoice v2 synthesis + `timing_report.json` +
                          `ambiguous_shots.jpg` when Light-ASD needs visual tiebreak.
  3. `run_render_stage`:  Stage 4 TBDub lip-sync + remux + subtitles + optional DaVinci Resolve / Premiere bundle.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from libredub.common.ffmpeg import encode_wav_to_flac_bytes, probe_media_duration, run_ffmpeg, transcode_director_proxy
from libredub.common.nle_bundle import AlphaOverlaySpan, export_nle_bundle, probe_video_stream_info
from libredub.common.pcm import active_rms_db
from libredub.common.script_vtt import parse_dub_script_vtt
from libredub.common.subtitles import generate_subtitle_files
from libredub.config import BUNDLED_ANCHOR_MODEL, FPS, MIN_CLONE_REF_DB, MIN_CLONE_REF_S, Settings
from libredub.gpu.client import GPUClient, create_gpu_client
from libredub.gpu.wire import _from_json_safe, _to_json_safe
from libredub.stage1_prepare.windows import build_speaker_reference_windows, extract_vocal_windows_from_envelope
from libredub.stage3_voice.anchors import resolve_anchor_locale
from libredub.stage3_voice.engine import VoiceEngine, _write_atomic
from libredub.stage3_voice.synthesize import plan_takes, run_voice_synthesis
from libredub.stage4_lipsync.remux import remux_high_quality_audio
from libredub.stage4_lipsync.routing import (
    build_render_jobs,
    build_shot_routing_candidates,
    build_speaker_render_turns,
    classify_shots_by_asd,
)
from libredub.stage4_lipsync.vision_tiebreak import (
    MAX_SHEET_PANELS,
    build_contact_sheet_ffmpeg,
    select_anchor_shots,
)
from libredub.types import AlignedClip, DubOptions, SpeechSegment


def log(msg: str) -> None:
    print(f"[libredub] {msg}", flush=True)


def _write_json(path: Path, data: Any) -> None:
    _write_atomic(path, json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"))


def _build_overview_contact_sheet(raw_tracks: dict[str, Any], out_jpg: Path, *, ffmpeg_bin: str) -> Path | None:
    """Build a visual shot overview contact sheet for text+image agents from Stage 1 tracked shots."""
    shots = raw_tracks["shots"]
    candidates: list[dict[str, Any]] = []
    for sh in shots:
        if not sh.get("keyframe_jpg"):
            continue
        s0, s1 = int(sh["s0"]), int(sh["s1"])
        tracks = sh["tracks"]
        candidates.append(
            {
                "shot_id": int(sh["shot_id"]),
                "time_range": f"{s0 / FPS:.1f}s-{s1 / FPS:.1f}s",
                "num_faces": len(tracks),
                "total_speech_f": max(1, s1 - s0),
                "keyframe_jpg": bytes(sh["keyframe_jpg"]),
                "active_speakers": [],  # nobody has said who speaks yet
            }
        )
    picked = select_anchor_shots(candidates)
    sheet = build_contact_sheet_ffmpeg(picked, ffmpeg_bin=ffmpeg_bin)
    if not sheet:
        return None
    out_jpg.write_bytes(sheet)
    return out_jpg


class FaceOverridesError(ValueError):
    """A face override that cannot apply to this video and script."""


def parse_face_overrides(path: Path) -> dict[tuple[int, str], int | None]:
    """Load agent-supplied face overrides (`{"assignments": [{"shot_id", "speaker_id", "track_id"}]}`)."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise FaceOverridesError(f"{path.name} is not valid JSON: {exc}") from exc
    entries = raw["assignments"] if isinstance(raw, dict) and "assignments" in raw else raw
    if entries and not isinstance(entries, list):
        raise FaceOverridesError('Face overrides must look like {"assignments": [...]}')
    out: dict[tuple[int, str], int | None] = {}
    for item in entries or []:
        try:
            sid, spk, tid = int(item["shot_id"]), str(item["speaker_id"]).strip(), item["track_id"]
            out[(sid, spk)] = None if tid is None else int(tid)
        except (KeyError, TypeError, ValueError) as exc:
            raise FaceOverridesError(
                f"Face override {item} needs an integer shot_id, a speaker_id and an integer or null track_id"
            ) from exc
    return out


def _load_face_overrides(
    path: Path, candidates: list[dict[str, Any]]
) -> tuple[dict[tuple[int, str], int | None], list[str]]:
    """Return the face overrides for lines spoken in these shots, and a message for each entry without such a line."""
    tracks = {
        (int(c["shot_id"]), str(sp["speaker_id"])): [int(tr["track_id"]) for tr in c["tracks"]]
        for c in candidates
        for sp in c["active_speakers"]
    }
    overrides: dict[tuple[int, str], int | None] = {}
    unmatched: list[str] = []
    for (sid, spk), tid in parse_face_overrides(path).items():
        if (sid, spk) not in tracks:
            unmatched.append(
                f"{path.name}: shot_id {sid} has no face to lip-sync for speaker_id {spk!r}. "
                f"Speakers in shot {sid}: {[s for i, s in tracks if i == sid]}. "
                f"Shots of {spk!r}: {[i for i, s in tracks if s == spk]}."
            )
        elif tid is not None and tid not in tracks[sid, spk]:
            raise FaceOverridesError(
                f"{path.name}: track_id {tid} for shot {sid}, {spk!r} is not one of {tracks[sid, spk]}"
            )
        else:
            overrides[(sid, spk)] = tid
    return overrides, unmatched


def _all_settled(ambiguous: list[dict[str, Any]], overrides: dict[tuple[int, str], int | None]) -> bool:
    return all((int(c["shot_id"]), str(sp["speaker_id"])) in overrides for c in ambiguous for sp in c["active_speakers"])


def _preload_next_engine(gpu: GPUClient, target: str, *, caller_owns_gpu: bool) -> None:
    """Warm the next stage's engine in the background while the agent thinks.

    Skipped for an in-process worker this stage created itself: that process is about to exit, which would
    waste the load.
    """
    if os.environ.get("LIBREDUB_DISABLE_PRELOAD", "").strip() == "1":
        return
    if caller_owns_gpu or gpu._worker is None:
        gpu.preload(target)


def run_prepare_stage(
    source_video: Path,
    work_dir: Path,
    settings: Settings,
    *,
    job_id: str = "",
    source_lang: str = "",
    with_whisper: bool = False,
    gpu_client: GPUClient | None = None,
) -> dict[str, Any]:
    """Run Stage 1 on GPU and persist resumable state + proxy MP4 + shot sheet + optional Whisper transcript."""
    t0 = time.monotonic()
    prep_dir = work_dir / "prepare"
    prep_dir.mkdir(parents=True, exist_ok=True)

    gpu = gpu_client or create_gpu_client(settings)
    duration_s = probe_media_duration(source_video, ffprobe_bin=settings.ffprobe_bin)
    job_id = job_id or f"libredub_{uuid.uuid4().hex[:10]}"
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
        f_proxy = pool.submit(
            transcode_director_proxy, source_video, proxy_mp4,
            ffmpeg_bin=settings.ffmpeg_bin, ffprobe_bin=settings.ffprobe_bin,
        )
        bg_flac, stats, raw_tracks = gpu.prepare(
            video_bytes,
            stage_job_id=job_id,
            transcribe=with_whisper,
            source_lang=source_lang,
            bg_wav_out_path=bg_wav_partial,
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

    vocal_env = stats["vocal_env_25hz_db"]
    speech_windows = extract_vocal_windows_from_envelope(vocal_env, fps=FPS)

    overview_jpg = _build_overview_contact_sheet(
        raw_tracks, prep_dir / "contact_sheet.jpg", ffmpeg_bin=settings.ffmpeg_bin
    )

    transcript = stats.pop("transcript", None)
    transcript_json: Path | None = None
    if transcript:
        transcript_json = prep_dir / "transcript.json"
        _write_json(transcript_json, transcript)

    shot_boundaries = [
        [round(int(s["s0"]) / FPS, 2), round(int(s["s1"]) / FPS, 2)]
        for s in raw_tracks["shots"]
    ]
    (work_dir / "face_overrides.json").unlink(missing_ok=True)  # its shot and track ids belong to the previous tracks
    _write_json(prep_dir / "raw_tracks.json", _to_json_safe(raw_tracks))
    state = {
        "job_id": job_id,
        "duration_s": round(duration_s, 3),
        "vocal_rms_10hz_db": stats.get("vocals_rms_10hz_db"),
        "speech_windows": [[round(a, 2), round(b, 2)] for a, b in speech_windows],
        "shot_boundaries": shot_boundaries,
        "prepare_gpu_usd": round(stats["usd"], 5),
        "prepare_s": round(time.monotonic() - t0, 2),
        "shots": len(shot_boundaries),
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
        "untranscribed_vocal_tails": transcript["untranscribed_vocal_tails"] if transcript else [],
        "script_vtt_target": str(work_dir / "dub_script.vtt"),
    }
    log(f"Prepare done in {state['prepare_s']:.1f}s ({state['shots']} shots, {len(speech_windows)} vocal windows).")
    return summary


def _load_prepare_state(work_dir: Path, *, needs_background: bool) -> tuple[dict[str, Any], dict[str, Any]]:
    prep_dir = work_dir / "prepare"
    state_p = prep_dir / "state.json"
    tracks_p = prep_dir / "raw_tracks.json"
    for p in (state_p, tracks_p, *([work_dir / "bg_stem.wav"] if needs_background else [])):
        if not p.exists():
            raise FileNotFoundError(
                f"Prepared Stage 1 file not found: {p}. Run `libredub prepare <video> --out {work_dir}` first."
            )
    state = json.loads(state_p.read_text(encoding="utf-8"))
    raw_tracks = _from_json_safe(json.loads(tracks_p.read_text(encoding="utf-8")))
    return state, raw_tracks


def _classify_faces(
    raw_tracks: dict[str, Any], segments: list[SpeechSegment]
) -> tuple[list[dict], dict[tuple[int, str], int | None], list[dict], dict]:
    """Light-ASD face routing. Voice flags ambiguous shots with it, and render must reach the same result."""
    turns = build_speaker_render_turns(
        segments,
        total_frames=int(raw_tracks.get("total_frames") or 0),
        cut_indices=raw_tracks.get("cut_indices") or [],
    )
    candidates = build_shot_routing_candidates(raw_tracks, turns)
    return candidates, *classify_shots_by_asd(candidates)


def run_voice_stage(
    source_video: Path,
    script_vtt: Path,
    work_dir: Path,
    settings: Settings,
    *,
    gpu_client: GPUClient | None = None,
) -> dict[str, Any]:
    """Run Stage 3 voice synthesis from an agent/user-authored WebVTT script and check for timing/face issues."""
    t0 = time.monotonic()
    parsed = parse_dub_script_vtt(script_vtt)
    if not parsed.segments:
        raise ValueError(f"Script VTT contains no valid cues: {script_vtt}")
    if not parsed.target_lang:
        raise ValueError(
            f"Script VTT does not name its target language: {script_vtt}. "
            "Add a header block such as `NOTE libredub: v1 | src=en | tgt=es`."
        )
    resolve_anchor_locale(parsed.target_lang, parsed.accent)  # raises for an unsupported language
    batches = plan_takes(parsed.segments)
    duration_s = probe_media_duration(source_video, ffprobe_bin=settings.ffprobe_bin)
    late = next((s for s in parsed.segments if s.start >= duration_s), None)
    if late:
        raise ValueError(f"Script cue at {late.start} s starts after the end of the {duration_s:.1f} s video.")
    speakers = {s.speaker_id for s in parsed.segments}
    script_refs = {spk: spans for spk, spans in parsed.speaker_ref_windows.items() if spk in speakers}
    for spk, spans in script_refs.items():
        ref_s = round(sum(max(0.0, min(b, duration_s) - a) for a, b in spans), 3)
        if ref_s < MIN_CLONE_REF_S:
            raise ValueError(
                f"Speaker {spk}: `ref:` covers {ref_s} s of the {duration_s:.1f} s video, but cloning a voice needs at "
                f"least {MIN_CLONE_REF_S} s. Write spans as MM:SS.mmm-MM:SS.mmm, or remove `ref:` to pick them automatically."
            )

    gpu = gpu_client or create_gpu_client(settings)
    if not (work_dir / "prepare" / "state.json").exists():
        run_prepare_stage(source_video, work_dir, settings, gpu_client=gpu)
    prep_state, raw_tracks = _load_prepare_state(work_dir, needs_background=True)

    options = DubOptions(
        source_lang=parsed.source_lang or "en",
        target_lang=parsed.target_lang,
        accent=parsed.accent or parsed.target_lang,
    )
    vocal_rms_10hz = prep_state.get("vocal_rms_10hz_db")
    for spk, spans in script_refs.items():
        if all(active_rms_db(vocal_rms_10hz, a, b, floor_db=MIN_CLONE_REF_DB) is None for a, b in spans):
            raise ValueError(
                f"Speaker {spk}: nobody speaks in the `ref:` spans. Move them, or remove `ref:` to pick them automatically."
            )
    derived_refs = build_speaker_reference_windows(parsed.segments, source_vocal_rms_10hz_db=vocal_rms_10hz)
    ref_windows = {**derived_refs, **script_refs}

    video_bytes = source_video.read_bytes()
    job_id = str(prep_state["job_id"])

    engine = VoiceEngine(
        gpu,
        work_dir / "voice",
        job_id=job_id,
        video_bytes=video_bytes,
        ref_windows=ref_windows,
        speaker_casting=dict(parsed.speaker_casting),
        options=options,
        log=log,
    )
    voice = run_voice_synthesis(
        batches,
        work_dir / "bg_stem.wav",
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
            placed_start=voice.segment_placements[seg.index][0],
            placed_end=voice.segment_placements[seg.index][1],
        )
        for seg in parsed.segments
    ]

    # Mirror the working script in work_dir/dub_script.vtt if caller passed a different path
    canon_vtt = work_dir / "dub_script.vtt"
    if script_vtt.resolve() != canon_vtt.resolve():
        shutil.copyfile(script_vtt, canon_vtt)

    # Check Light-ASD face routing now so the calling agent can inspect ambiguous shots BEFORE rendering.
    # Re-runs report 0 once face_overrides.json settles every shot. Until then list them all, settled ones too:
    # the agent's next face_overrides.json replaces this one.
    candidates, _clear, unclear, _asd_stats = _classify_faces(raw_tracks, placed_segments)
    existing_overrides_path = work_dir / "face_overrides.json"
    if unclear and existing_overrides_path.exists():
        try:
            existing_ov, _unmatched = _load_face_overrides(existing_overrides_path, candidates)
            if _all_settled(unclear, existing_ov):
                unclear = []
        except FaceOverridesError as exc:
            log(f"Warning: ignoring {existing_overrides_path.name} ({exc}).")
    ambig_jpg = work_dir / "ambiguous_shots.jpg"
    ambig_json = work_dir / "ambiguous_shots.json"
    for stale in (ambig_json, *work_dir.glob("ambiguous_shots*.jpg")):
        stale.unlink(missing_ok=True)
    if unclear:
        sheets: list[Path] = []
        for i in range(0, len(unclear), MAX_SHEET_PANELS):
            sheets.append(work_dir / f"ambiguous_shots_{len(sheets) + 1}.jpg" if sheets else ambig_jpg)
            panels = unclear[i : i + MAX_SHEET_PANELS]
            jpg = build_contact_sheet_ffmpeg(panels, ffmpeg_bin=settings.ffmpeg_bin)
            if jpg:
                sheets[-1].write_bytes(jpg)
        _write_json(
            ambig_json,
            {
                "instructions": (
                    "Inspect the image each shot names as its `sheet` (same folder or URL path as this file) and write face_overrides.json as "
                    '{"assignments": [{"shot_id": <int>, "speaker_id": "<SPEAKER_ID>", "track_id": <int or null>}]}'
                ),
                "speaker_visuals": dict(parsed.speaker_visuals),
                "speaker_casting": dict(parsed.speaker_casting),
                "shots": [
                    {
                        "shot_id": int(c["shot_id"]),
                        "time_range": c["time_range"],
                        "num_faces": int(c["num_faces"]),
                        "speaking": [str(sp["speaker_id"]) for sp in c["active_speakers"]],
                        "available_tracks": [int(tr["track_id"]) for tr in c["tracks"]],
                        "sheet": sheets[i // MAX_SHEET_PANELS].name,
                    }
                    for i, c in enumerate(unclear)
                ],
            },
        )

    voice_state_p = work_dir / "voice" / "voice_state.json"
    voice_usd_total = voice.gpu_cost_usd
    if voice_state_p.exists():
        previous = json.loads(voice_state_p.read_text(encoding="utf-8"))
        if previous.get("job_id") == job_id:  # a new prepare starts a new bill
            voice_usd_total += previous["gpu_cost_usd"]
    voice_state = {
        "job_id": job_id,
        "target_lang": options.target_lang,
        "dubbed_audio_wav": str(voice.dubbed_audio_wav),
        "dubbed_vocals_dry_wav": str(voice.dubbed_vocals_dry_wav),
        "speaker_dry_tracks": {k: str(v) for k, v in voice.speaker_dry_tracks.items()},
        "aligned_clips": [{**asdict(c), "audio_path": str(c.audio_path)} for c in voice.aligned_clips],
        "segment_placements": {str(k): list(v) for k, v in voice.segment_placements.items()},
        "segments": [asdict(s) for s in placed_segments],
        "voice_s": round(time.monotonic() - t0, 2),
        "gpu_cost_usd": voice_usd_total,
    }
    _write_json(voice_state_p, voice_state)

    timing_report = work_dir / "voice" / "timing_report.json"
    summary = {
        "work_dir": str(work_dir),
        "voice_s": voice_state["voice_s"],
        "anchor_model": BUNDLED_ANCHOR_MODEL,
        "gpu_cost_usd": voice.gpu_cost_usd,
        "dubbed_audio_wav": str(voice.dubbed_audio_wav),
        "flagged_timing_count": voice.flagged_count,
        "timing_report_json": str(timing_report) if timing_report.exists() else None,
        "ambiguous_shots_count": len(unclear),
        "ambiguous_shots_jpg": str(ambig_jpg) if ambig_jpg.exists() else None,
        "ambiguous_shots_json": str(ambig_json) if unclear else None,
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
) -> dict[str, Any]:
    """Run Stage 4 TBDub lip-sync, audio remux, subtitles, and optional NLE bundle from cached Stages 1 & 3."""
    t0 = time.monotonic()

    prep_state, raw_tracks = _load_prepare_state(work_dir, needs_background=nle_bundle)
    voice_state_p = work_dir / "voice" / "voice_state.json"
    if not voice_state_p.exists():
        raise FileNotFoundError(
            f"Voice state not found at {voice_state_p}. Run `libredub voice <video> --script <vtt> --out {work_dir}` first."
        )
    vstate = json.loads(voice_state_p.read_text(encoding="utf-8"))

    segments = [SpeechSegment(**s) for s in vstate["segments"]]
    aligned_clips = [
        AlignedClip(c["index"], c["start_s"], c["end_s"], Path(c["audio_path"]), c["speaker_id"])
        for c in vstate["aligned_clips"]
    ]
    placements = {int(k): (float(v[0]), float(v[1])) for k, v in vstate["segment_placements"].items()}
    dubbed_audio_wav = Path(vstate["dubbed_audio_wav"])
    dubbed_vocals_dry_wav = Path(vstate["dubbed_vocals_dry_wav"])
    speaker_dry_tracks = {k: Path(v) for k, v in vstate["speaker_dry_tracks"].items()}
    job_id = str(prep_state["job_id"])
    duration_s = float(prep_state["duration_s"])
    target_lang = str(vstate["target_lang"])

    # Resolve faces: Light-ASD clear + agent face_overrides.json
    candidates, clear, unclear, asd_stats = _classify_faces(raw_tracks, segments)
    overrides: dict[tuple[int, str], int | None] = {}
    ov_path = face_overrides_path or (work_dir / "face_overrides.json")
    if ov_path.exists():
        overrides, unmatched = _load_face_overrides(ov_path, candidates)
        # A saved file may hold entries for lines the script no longer has: harmless unless a shot is still open.
        if unmatched and (face_overrides_path or not _all_settled(unclear, overrides)):
            raise FaceOverridesError(unmatched[0])
        log(f"Loaded {len(overrides)} face override(s) from {ov_path.name}.")

    faces = {**clear, **overrides}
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
            audio: dict[str, bytes] = {}
            for key in sorted({str(job["audio_key"]) for job in render_jobs}):
                wav = wav_by_key[key]
                # FLAC only pays off as an upload; a worker in this process decodes the WAV itself.
                in_process = gpu._worker is not None
                audio[key] = wav.read_bytes() if in_process else encode_wav_to_flac_bytes(wav, ffmpeg_bin=settings.ffmpeg_bin)
            kwargs: dict[str, Any] = {}
            if nle_bundle:
                kwargs["export_alpha_overlays"] = True
                info = probe_video_stream_info(source_video, ffprobe_bin=settings.ffprobe_bin)
                kwargs["source_fps_str"] = f"{info.fps_num}/{info.fps_den}"
            silent_bytes, render_stats = gpu.render(
                render_jobs, audio, stage_job_id=job_id, video_bytes=video_bytes, **kwargs
            )
            render_usd = float(render_stats.get("actual_run_usd") or 0.0)
            ov_dir = work_dir / "nle_bundle" / "media" / "lipsync"
            for ov in render_stats.pop("alpha_overlays", []):
                ov_dir.mkdir(parents=True, exist_ok=True)
                mov_p = ov_dir / ov["filename"]
                mov_p.write_bytes(ov["mov_bytes"])
                overlays.append(
                    AlphaOverlaySpan(
                        start_s=ov["start_s"],
                        end_s=ov["end_s"],
                        mov_path=mov_p,
                    )
                )
            rendered_video = work_dir / "lipsync_silent.mp4"
            rendered_video.write_bytes(silent_bytes)

        subs = (
            generate_subtitle_files(segments, work_dir, segment_placements=placements)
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
            ffprobe_bin=settings.ffprobe_bin,
        )
        if rendered_video != source_video:
            rendered_video.unlink(missing_ok=True)

        nle_dir: Path | None = None
        if nle_bundle:
            nle_dir = export_nle_bundle(
                work_dir / "nle_bundle",
                source_video=source_video,
                target_lang=target_lang,
                bg_stem_wav=work_dir / "bg_stem.wav",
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
        "prepare_gpu": prep_state["prepare_gpu_usd"],
        "voice_gpu": round(vstate["gpu_cost_usd"], 5),
        "render_gpu": round(render_usd, 5),
    }
    costs["total"] = round(sum(costs.values()), 5)
    metrics = {
        "duration_s": round(duration_s, 2),
        "backend": gpu.backend_name,
        "timings": {
            "prepare_s": prep_state["prepare_s"],
            "voice_s": vstate["voice_s"],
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
