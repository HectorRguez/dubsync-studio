#!/usr/bin/env python3
"""DubSync v5.1 Unified Runner (Single H100 `DubSyncWorker` on Modal or Colab Pro A100).

Clean, simplified 3-phase DAG with zero multi-GPU pool sprawl:
  Phase 1 (t=0, 2 parallel streams):
    - Single H100 `DubSyncWorker.prepare_media_and_stems` (GPU BS-RoFormer+Crowd Stems ||
      8-core CPU 25fps BT.709 normalize + YuNet/SFace tracking -> cached on local NVMe!)
    - Local Stage 2 `gemini-4-hydrogen` (`<=55s`: 1 monolithic call; `>55s`: Option B Global +
      anchored parallel chunks) + overlapped Stage 3 `precreate_vertex_voices`
  Phase 2 (t=Stage 2 done, 2 parallel streams):
    - Stage 3 Vertex AI TTS + Closed-Loop Duration Feedback + Per-Speaker Balanced Mix
    - Local Pure-Python SFace Shot Routing (+ conditional Hydrogen Visual Gate ONLY if ambiguous)
  Phase 3 (Single H100 `DubSyncWorker.run_lipsync_slice`):
    - Lossless 16kHz mono FLAC span audio + 5-frame (200ms) camera-cut warm-up pre-roll
    - K=1 (default): single GPU render, zero concat, 0.2s remux with 192k AAC + soft subtitles!
    - K>1 (optional for long videos): shot-aligned `.starmap()` across K identical H100s.

Usage:
  python deploy/run_dubsync.py 01_tears_of_steel_en2es_28s --stop-after
  python deploy/run_dubsync.py --input /path/to/clip.mp4 --src en --tgt es --accent "Spain (Castilian)" --multi --stop-after
  python deploy/run_dubsync.py 04_diary_of_a_ceo_en2es --gpu-chunks 2 --stop-after
  python deploy/run_dubsync.py 01_tears_of_steel_en2es_28s --colab-url https://xxx.trycloudflare.com
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import httpx  # noqa: E402
import modal  # noqa: E402

from app.config import Settings  # noqa: E402
from app.pipeline.audio_utils import probe_media_duration, run_ffmpeg  # noqa: E402
from app.pipeline.director import (  # noqa: E402
    apply_shot_routing_overrides,
    run_hydrogen_director,
    run_hydrogen_director_chunked,
    validate_shot_routing_with_hydrogen,
)
from app.pipeline.multispeaker import build_speaker_render_turns  # noqa: E402
from app.pipeline.shot_router import (  # noqa: E402
    build_contact_sheet_ffmpeg,
    partition_render_jobs_into_chunks,
    route_nspeaker_from_raw_tracks,
    select_contact_sheet_proposals,
)
from app.pipeline.subtitles import generate_subtitle_files  # noqa: E402
from app.pipeline.voice import (  # noqa: E402
    delete_vertex_voices,
    precreate_vertex_voices,
    run_voice_synthesis,
)

LEGACY_CLIPS_DIR = Path(
    "/home/hector/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32"
    "/antigravity-acp/brain/342660df-b25e-460b-a4fa-7ee1cee0f78a/scratch/clips"
)
PD_CLIPS_DIR = Path(
    "/home/hector/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32"
    "/antigravity-acp/brain/91feaf75-de94-45ac-a7c7-404cd9fd500a/scratch/pd_samples/ready_30s"
)
DEFAULT_OUT_ROOT = Path(
    "/home/hector/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32"
    "/antigravity-acp/brain/91feaf75-de94-45ac-a7c7-404cd9fd500a/scratch/outputs_v51"
)
MODAL_APP_NAME = "dubsync-modal-engine"
MODAL_WORKER_CLS = "DubSyncWorker"

CLIP_SPECS: dict[str, dict] = {
    # Legally clean ~30s README demo clips (Public Domain / CC-BY 3.0)
    "01_tears_of_steel_en2es_28s": {
        "path": PD_CLIPS_DIR / "01_tears_of_steel_en2es_28s.mp4",
        "source_lang": "en",
        "target_lang": "es",
        "accent": "Spain (Castilian)",
        "multi_speaker": True,
    },
    "02_nasa_mars_report_en2es_34s": {
        "path": PD_CLIPS_DIR / "02_nasa_mars_report_en2es_34s.mp4",
        "source_lang": "en",
        "target_lang": "es",
        "accent": "Spain (Castilian)",
        "multi_speaker": True,
    },
    "03_nasa_europa_clipper_en2es_30s": {
        "path": PD_CLIPS_DIR / "03_nasa_europa_clipper_en2es_30s.mp4",
        "source_lang": "en",
        "target_lang": "es",
        "accent": "Spain (Castilian)",
        "multi_speaker": True,
    },
    "04_nasa_iss_chat_es2en_36s": {
        "path": PD_CLIPS_DIR / "04_nasa_iss_chat_es2en_36s.mp4",
        "source_lang": "es",
        "target_lang": "en",
        "accent": "American (Natural US)",
        "multi_speaker": True,
    },
    "05_nasa_ksc_interview_en2es_32s": {
        "path": PD_CLIPS_DIR / "05_nasa_ksc_interview_en2es_32s.mp4",
        "source_lang": "en",
        "target_lang": "es",
        "accent": "Spain (Castilian)",
        "multi_speaker": True,
    },
    # Legacy private benchmark clips (140s)
    "01_lemonade_stand_en2es": {
        "path": LEGACY_CLIPS_DIR / "01_lemonade_stand_en2es.mp4",
        "source_lang": "en",
        "target_lang": "es",
        "accent": "Spain (Castilian)",
        "multi_speaker": True,
    },
    "02_spicy4tuna_es2en": {
        "path": LEGACY_CLIPS_DIR / "02_spicy4tuna_es2en.mp4",
        "source_lang": "es",
        "target_lang": "en",
        "accent": "American (Natural US)",
        "multi_speaker": True,
    },
    "03_huberman_lab_en2es": {
        "path": LEGACY_CLIPS_DIR / "03_huberman_lab_en2es.mp4",
        "source_lang": "en",
        "target_lang": "es",
        "accent": "Spain (Castilian)",
        "multi_speaker": False,
    },
    "04_diary_of_a_ceo_en2es": {
        "path": LEGACY_CLIPS_DIR / "04_diary_of_a_ceo_en2es.mp4",
        "source_lang": "en",
        "target_lang": "es",
        "accent": "Spain (Castilian)",
        "multi_speaker": True,
    },
    "05_wild_project_es2en": {
        "path": LEGACY_CLIPS_DIR / "05_wild_project_es2en.mp4",
        "source_lang": "es",
        "target_lang": "en",
        "accent": "American (Natural US)",
        "multi_speaker": True,
    },
}


def _ffprobe_video_stats(video_path: Path) -> dict:
    proc = subprocess.run(
        [
            "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
            "-show_entries",
            "stream=nb_read_frames,width,height,r_frame_rate,color_space,color_primaries,color_transfer,duration",
            "-of", "json", str(video_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(proc.stdout)["streams"][0]
    return {
        "frames": int(info.get("nb_read_frames") or 0),
        "width": int(info.get("width") or 0),
        "height": int(info.get("height") or 0),
        "fps": info.get("r_frame_rate"),
        "color_space": info.get("color_space"),
        "color_primaries": info.get("color_primaries"),
        "color_transfer": info.get("color_transfer"),
        "duration_s": round(float(info.get("duration") or 0.0), 3),
    }


def _measure_lufs(media_path: Path) -> float | None:
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(media_path), "-vn", "-af", "ebur128=framelog=quiet", "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=False,
    )
    for line in reversed(proc.stderr.splitlines()):
        if "I:" in line and "LUFS" in line:
            try:
                return round(float(line.split("I:", 1)[1].strip().split()[0]), 2)
            except Exception:
                pass
    return None


def _stop_dubsync_modal_containers() -> int:
    """Stop ONLY containers belonging to `dubsync-modal-engine` (never touches other Modal apps!)."""
    modal_bin = str(Path(sys.executable).parent / "modal")
    if not Path(modal_bin).exists():
        modal_bin = "modal"
    try:
        raw = subprocess.check_output([modal_bin, "container", "list", "--json"], text=True, timeout=15)
        cids = [
            c["container_id"]
            for c in json.loads(raw)
            if c.get("container_id") and c.get("app_name") == MODAL_APP_NAME
        ]
    except Exception:
        return 0
    for cid in cids:
        subprocess.run([modal_bin, "container", "stop", "-y", cid], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    print(f"[CLEANUP] Stopped {len(cids)} idle {MODAL_APP_NAME} container(s) (0s idle burn).", flush=True)
    return len(cids)


def _needs_visual_gate(proposals: list[dict], skipped_sface_jobs: list[dict]) -> bool:
    """Return True when SFace saw an ambiguous shot/cutaway or a crowded 3+ face scene worth Vision-checking."""
    if skipped_sface_jobs:
        return True
    for sh in proposals:
        if int(sh.get("num_faces", 0) or 0) >= 3:
            return True
        for pr in sh.get("proposals") or []:
            margin = pr.get("sface_margin")
            if margin is not None and abs(float(margin)) < 0.18:
                return True
    return False


def run_clip_unified(
    clip_id: str,
    *,
    input_path: Path | None = None,
    source_lang: str | None = None,
    target_lang: str | None = None,
    accent: str | None = None,
    multi_speaker: bool | None = None,
    mode: str = "fast_fp8_sage_compile",
    gpu_chunks: int = 1,
    s2_chunks: int = 0,
    force_visual_gate: bool = False,
    colab_url: str | None = None,
    out_root: Path = DEFAULT_OUT_ROOT,
    keep_temp: bool = False,
) -> dict:
    """Run one video clip end-to-end on a single unified H100 `DubSyncWorker` (or Colab A100)."""
    if input_path is not None:
        src_mp4 = input_path.resolve()
        spec = {
            "source_lang": source_lang or "en",
            "target_lang": target_lang or "es",
            "accent": accent or ("Spain (Castilian)" if (target_lang or "es") == "es" else "American (Natural US)"),
            "multi_speaker": True if multi_speaker is None else bool(multi_speaker),
        }
    else:
        if clip_id not in CLIP_SPECS:
            raise ValueError(f"Unknown clip_id={clip_id!r}. Available: {sorted(CLIP_SPECS.keys())}")
        spec = dict(CLIP_SPECS[clip_id])
        src_mp4 = Path(spec["path"])
        if source_lang:
            spec["source_lang"] = source_lang
        if target_lang:
            spec["target_lang"] = target_lang
        if accent:
            spec["accent"] = accent
        if multi_speaker is not None:
            spec["multi_speaker"] = bool(multi_speaker)

    if not src_mp4.exists():
        raise FileNotFoundError(f"Source clip not found: {src_mp4}")

    out_dir = out_root / clip_id
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    settings = Settings(
        google_cloud_project=os.environ.get("GOOGLE_CLOUD_PROJECT", "hectorr-lab"),
        vertex_location=os.environ.get("VERTEX_LOCATION", "global"),
        mock_pipeline=False,
    )

    colab_base = (colab_url or "").strip().rstrip("/")
    use_colab = bool(colab_base)
    if use_colab:
        worker_obj = None
        gpu_chunks = 1
        s4_desc = f"COLAB({colab_base}, {mode})"
    else:
        worker_obj = modal.Cls.from_name(MODAL_APP_NAME, MODAL_WORKER_CLS)()
        gpu_chunks = max(1, int(gpu_chunks))
        s4_desc = f"{gpu_chunks}x H100 DubSyncWorker ({mode})"

    stage_job_id = f"v5_{clip_id[:10]}_{uuid.uuid4().hex[:6]}"
    t0 = time.monotonic()
    log_lock = threading.Lock()

    def _log(msg: str) -> None:
        with log_lock:
            print(f"[{clip_id} | {time.monotonic() - t0:5.1f}s] {msg}", flush=True)

    video_dur_s = probe_media_duration(src_mp4, ffprobe_bin=settings.ffprobe_bin)
    video_min = video_dur_s / 60.0
    if s2_chunks <= 0:
        eff_s2_chunks = 1 if video_dur_s <= 55.0 else max(2, min(6, int(round(video_dur_s / 28.0))))
    else:
        eff_s2_chunks = int(s2_chunks)

    _log(
        f"START v5.1 Unified | dur={video_dur_s:.2f}s ({video_min:.2f}m) | "
        f"{spec['source_lang']}->{spec['target_lang']} ({spec['accent']}, multi={spec['multi_speaker']}) | "
        f"S2={eff_s2_chunks}x Hydrogen | GPU={s4_desc}"
    )

    precreated_voices_lock = threading.Lock()
    precreated_voice_fut: list[concurrent.futures.Future] = []
    precreated_voices_map: dict[str, str] = {}
    precreate_cost_usd = 0.0
    precreate_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    voice_cleanup_done_in_stage3 = False
    stage3_used_speakers: set[str] = set()

    def _on_registry_ready(spk_casting: dict[str, str], _spk_layout: dict[str, float]) -> None:
        if not spk_casting:
            return
        with precreated_voices_lock:
            if precreated_voice_fut:
                return
            _log(f"Launching overlapped Stage 3 CreateVoice for {len(spk_casting)} speaker(s)...")

            def _do_precreate():
                vmap, vcost = precreate_vertex_voices(
                    spk_casting,
                    target_lang=spec["target_lang"],
                    accent=spec["accent"],
                    settings=settings,
                    log_cb=_log,
                )
                _log(f"Overlapped CreateVoice READY ({len(vmap)} voice(s))!")
                return vmap, vcost

            precreated_voice_fut.append(precreate_pool.submit(_do_precreate))

    try:
        # PHASE 1 (t=0): Unified Prepare (Stems + Tracking) || Stage 2 Hydrogen
        def _run_prepare_work() -> tuple[Path, dict, dict, float]:
            tp0 = time.monotonic()
            vid_bytes = src_mp4.read_bytes()
            if use_colab:
                src_m4a = work_dir / "source_audio.m4a"
                run_ffmpeg(["-i", str(src_mp4), "-vn", "-c:a", "aac", "-b:a", "128k", str(src_m4a)], ffmpeg_bin=settings.ffmpeg_bin)
                r_st = httpx.post(
                    f"{colab_base}/stems",
                    params={"return_flac_bg_only": "true"},
                    content=src_m4a.read_bytes(),
                    timeout=600.0,
                )
                r_st.raise_for_status()
                bg_flac = r_st.content
                st_stats = json.loads(r_st.headers.get("X-Stems-Stats", "{}"))
                r_tr = httpx.post(
                    f"{colab_base}/track",
                    params={
                        "det_max_width": 640,
                        "frame_stride": 3,
                        "score_thresh": 0.45,
                        "already_25fps": "false",
                        "stage_job_id": stage_job_id,
                    },
                    content=vid_bytes,
                    timeout=600.0,
                )
                r_tr.raise_for_status()
                raw = r_tr.json()
                for sh in raw.get("shots", []):
                    if "keyframe_jpg_b64" in sh:
                        sh["keyframe_jpg"] = base64.b64decode(sh.pop("keyframe_jpg_b64"))
            else:
                assert worker_obj is not None
                bg_flac, st_stats, raw = worker_obj.prepare_media_and_stems.remote(
                    vid_bytes,
                    det_max_width=640,
                    frame_stride=3,
                    score_thresh=0.45,
                    already_25fps=False,
                    stage_job_id=stage_job_id,
                    stage_to_volume=True,
                )
            bg_flac_p = work_dir / "bg_stem.flac"
            bg_wav_p = work_dir / "bg_stem.wav"
            bg_flac_p.write_bytes(bg_flac)
            run_ffmpeg(["-i", str(bg_flac_p), "-c:a", "pcm_s16le", str(bg_wav_p)], ffmpeg_bin=settings.ffmpeg_bin)
            wall = round(time.monotonic() - tp0, 2)
            tr_st = raw.get("stats", {})
            _log(
                f"Unified Prepare (Stems + Track) DONE in {wall:.1f}s "
                f"[stems={st_stats.get('total_s')}s, track={tr_st.get('wall_s')}s, cuts={tr_st.get('scene_cuts')}, "
                f"${st_stats.get('usd', 0):.4f}]"
            )
            return bg_wav_p, st_stats, raw, wall

        def _run_stage2_work():
            t20 = time.monotonic()
            if eff_s2_chunks == 1:
                res = run_hydrogen_director(
                    src_mp4,
                    work_dir,
                    source_lang=spec["source_lang"],
                    target_lang=spec["target_lang"],
                    accent=spec["accent"],
                    multi_speaker=spec["multi_speaker"],
                    parallel_chunks=1,
                    settings=settings,
                    log_cb=_log,
                )
            else:
                res = run_hydrogen_director_chunked(
                    src_mp4,
                    work_dir,
                    source_lang=spec["source_lang"],
                    target_lang=spec["target_lang"],
                    accent=spec["accent"],
                    multi_speaker=spec["multi_speaker"],
                    num_chunks=eff_s2_chunks,
                    max_concurrency=eff_s2_chunks,
                    chunk_thinking_level="LOW",
                    parallel_global=False,
                    use_speaker_anchors=True,
                    media_resolution="MEDIA_RESOLUTION_LOW",
                    hedge_after_s=12.0,
                    max_hedges=3,
                    on_registry_ready=_on_registry_ready,
                    settings=settings,
                    log_cb=_log,
                )
            return res, round(time.monotonic() - t20, 2)

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as p1_pool:
            f_prep = p1_pool.submit(_run_prepare_work)
            f_s2 = p1_pool.submit(_run_stage2_work)
            dir_res, s2_wall_s = f_s2.result()
            t_p1_s2_done = round(time.monotonic() - t0, 2)

            # PHASE 2: Stage 3 TTS+Feedback+Mix || Routing + Conditional Gate
            def _run_stage3_work():
                nonlocal precreated_voices_map, precreate_cost_usd, voice_cleanup_done_in_stage3, stage3_used_speakers
                t30 = time.monotonic()
                if precreated_voice_fut:
                    vmap, vcost = precreated_voice_fut[0].result()
                    precreated_voices_map = dict(vmap)
                    precreate_cost_usd = float(vcost)
                stage3_used_speakers = {s.speaker_id for s in dir_res.segments}

                prep_box: dict = {}

                def _resolve_bg_stem() -> Path:
                    bg_p, st_st, raw_t, pr_w = f_prep.result()
                    prep_box["bg"] = bg_p
                    prep_box["stems_stats"] = st_st
                    prep_box["raw_tracks"] = raw_t
                    prep_box["prep_wall_s"] = pr_w
                    return bg_p

                v_res = run_voice_synthesis(
                    dir_res.segments,
                    None,
                    work_dir,
                    target_lang=spec["target_lang"],
                    accent=spec["accent"],
                    speaker_casting=dir_res.speaker_casting,
                    locked_voice_ids=precreated_voices_map,
                    cleanup_locked_voices=True,
                    enable_duration_feedback=True,
                    multi_speaker=spec["multi_speaker"],
                    mix_room_tone=True,
                    target_lufs=-16.0,
                    total_duration_s=video_dur_s,
                    bg_stem_resolver=_resolve_bg_stem,
                    settings=settings,
                    log_cb=_log,
                )
                if "bg" not in prep_box:
                    _resolve_bg_stem()
                voice_cleanup_done_in_stage3 = True
                wall = round(time.monotonic() - t30, 2)
                _log(
                    f"Stage 3 Voice DONE in {wall:.1f}s (fb={v_res.feedback_stats.get('accepted_count')}/"
                    f"{v_res.feedback_stats.get('flagged_count')}, ${v_res.estimated_cost_usd:.4f})"
                )
                return v_res, prep_box["bg"], prep_box["stems_stats"], prep_box["prep_wall_s"], wall

            def _run_gate_work():
                tg0 = time.monotonic()
                _, _, raw_tracks, prep_wall_s = f_prep.result()
                total_frames = int(raw_tracks["total_frames"])
                prelim_turns = build_speaker_render_turns(
                    dir_res.segments,
                    dir_res.speaker_layout,
                    total_frames=total_frames,
                    fps=25.0,
                    multi_speaker=spec["multi_speaker"],
                )
                for pt in prelim_turns:
                    pt["audio_key"] = f"spk_{pt['speaker_id']}.wav"

                t_r0 = time.monotonic()
                _, skipped_prelim, proposals, _, _ = route_nspeaker_from_raw_tracks(
                    raw_tracks, prelim_turns, fps=25.0
                )
                route_ms = round((time.monotonic() - t_r0) * 1000.0, 2)

                overrides: list[dict] = []
                gate_usd = 0.0
                sheet_s = 0.0
                gate_api_s = 0.0
                gate_triggered = bool(
                    spec["multi_speaker"]
                    and proposals
                    and (force_visual_gate or _needs_visual_gate(proposals, skipped_prelim))
                )
                if gate_triggered:
                    t_sh0 = time.monotonic()
                    selected_props = select_contact_sheet_proposals(proposals, max_panels=24)
                    sheet_jpg = build_contact_sheet_ffmpeg(raw_tracks, selected_props, ffmpeg_bin=settings.ffmpeg_bin)
                    sheet_s = round(time.monotonic() - t_sh0, 2)
                    if sheet_jpg:
                        (out_dir / "contact_sheet.jpg").write_bytes(sheet_jpg)
                        t_ga0 = time.monotonic()
                        overrides, gate_usd, _ = validate_shot_routing_with_hydrogen(
                            sheet_jpg,
                            selected_props,
                            speaker_casting=dir_res.speaker_casting,
                            speaker_visuals=dir_res.speaker_visuals,
                            settings=settings,
                            log_cb=_log,
                        )
                        gate_api_s = round(time.monotonic() - t_ga0, 2)

                wall = round(time.monotonic() - tg0, 2)
                _log(
                    f"Routing DONE in {wall:.1f}s (route={route_ms:.1f}ms, gate_triggered={gate_triggered}, "
                    f"overrides={len(overrides)}, ${gate_usd:.4f})"
                )
                return {
                    "raw_tracks": raw_tracks,
                    "prep_wall_s": prep_wall_s,
                    "route_ms": route_ms,
                    "sheet_s": sheet_s,
                    "gate_api_s": gate_api_s,
                    "gate_wall_s": wall,
                    "gate_triggered": gate_triggered,
                    "gate_overrides": overrides,
                    "gate_usd": gate_usd,
                }

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as p2_pool:
                f_s3 = p2_pool.submit(_run_stage3_work)
                f_gate = p2_pool.submit(_run_gate_work)
                voice_res, bg_wav_p, stems_stats, prep_wall_s, s3_wall_s = f_s3.result()
                gate_info = f_gate.result()

        # PHASE 3: Sync Subtitles + Visual Safety Net + Single-H100 Stage 4
        t40 = time.monotonic()
        final_segments = []
        for idx, seg in enumerate(dir_res.segments):
            ps, pe = voice_res.segment_placements.get(idx, (seg.start, seg.end))
            upd_text = voice_res.updated_segment_texts.get(idx, seg.translated_text)
            final_segments.append(
                seg.model_copy(update={"translated_text": upd_text, "placed_start": ps, "placed_end": pe})
            )
        sub_artifacts = generate_subtitle_files(final_segments, out_dir)

        raw_tracks = gate_info["raw_tracks"]
        total_frames = int(raw_tracks["total_frames"])
        final_turns = build_speaker_render_turns(
            final_segments,
            dir_res.speaker_layout,
            total_frames=total_frames,
            fps=25.0,
            multi_speaker=spec["multi_speaker"],
        )
        audio_path_by_key: dict[str, Path] = {}
        for ft in final_turns:
            spk_id = ft["speaker_id"]
            akey = f"spk_{spk_id}.wav"
            ft["audio_key"] = akey
            audio_path_by_key[akey] = voice_res.speaker_dry_tracks_by_id.get(spk_id, voice_res.dubbed_vocals_dry_wav)

        pre_rjs, skipped_sface_jobs, final_proposals, shot_tracks_by_id, final_route_stats = (
            route_nspeaker_from_raw_tracks(raw_tracks, final_turns, fps=25.0)
        )
        final_render_jobs, gate_summary = apply_shot_routing_overrides(
            pre_rjs, skipped_sface_jobs, shot_tracks_by_id, gate_info["gate_overrides"]
        )

        quiet_frames: list[int] = []
        ord_segs = sorted(final_segments, key=lambda s: (s.start, s.end))
        for i in range(len(ord_segs) - 1):
            g0 = ord_segs[i].placed_end if ord_segs[i].placed_end is not None else ord_segs[i].end
            g1 = ord_segs[i + 1].placed_start if ord_segs[i + 1].placed_start is not None else ord_segs[i + 1].start
            if g1 - g0 >= 0.20:
                quiet_frames.append(int(round(0.5 * (g0 + g1) * 25.0)))

        slices = partition_render_jobs_into_chunks(
            final_render_jobs,
            total_frames,
            cut_indices=raw_tracks.get("cut_indices") or [],
            quiet_frames=quiet_frames,
            num_chunks=gpu_chunks,
        )

        # Lossless 16kHz mono FLAC slice audio (+ 5-frame leading pre-roll when c0 > 0) -> 0.0ms seek error!
        t_aud_slice0 = time.monotonic()

        def _prep_slice_audio(sl: dict) -> tuple[int, tuple[int, int], list[dict], dict[str, bytes], int]:
            ci, f0, f1 = sl["chunk_index"], sl["f0"], sl["f1"]
            aud_off = min(5, max(0, f0))
            amap: dict[str, bytes] = {}
            for ak in sorted({j["audio_key"] for j in sl["render_jobs"]}):
                sa = work_dir / f"s4_aud_{ci}_{ak}.flac"
                run_ffmpeg(
                    [
                        "-i", str(audio_path_by_key[ak]),
                        "-ss", f"{(f0 - aud_off) / 25.0:.4f}",
                        "-t", f"{(f1 - f0 + aud_off) / 25.0:.4f}",
                        "-ac", "1", "-ar", "16000", "-c:a", "flac",
                        str(sa),
                    ],
                    ffmpeg_bin=settings.ffmpeg_bin,
                )
                amap[ak] = sa.read_bytes()
            return ci, (f0, f1), sl["render_jobs"], amap, aud_off

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(slices))) as apool:
            prepped_slices = list(apool.map(_prep_slice_audio, slices))
        aud_slice_s = round(time.monotonic() - t_aud_slice0, 2)
        aud_upload_kb = round(sum(len(b) for _, _, _, am, _ in prepped_slices for b in am.values()) / 1024.0, 1)

        _log(
            f"Launching Stage 4: {s4_desc} | spans={len(final_render_jobs)} | "
            f"clips={[s['est_clips'] for s in slices]} | aud_flac={aud_upload_kb:.0f}KB"
        )

        dubbed_m4a = work_dir / "dubbed_audio_192k.m4a"

        def _encode_master_aac() -> Path:
            run_ffmpeg(
                ["-i", str(voice_res.dubbed_audio_wav), "-c:a", "aac", "-b:a", "192k", "-ar", "48000", str(dubbed_m4a)],
                ffmpeg_bin=settings.ffmpeg_bin,
            )
            return dubbed_m4a

        t_rpc0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as aac_pool:
            f_aac = aac_pool.submit(_encode_master_aac)
            if use_colab:
                slice_results = []
                for ci, fr, rj, am, aud_off in prepped_slices:
                    r = httpx.post(
                        f"{colab_base}/lipsync_slice",
                        json={
                            "local_render_jobs": rj,
                            "audio_slice_b64_map": {k: base64.b64encode(v).decode("ascii") for k, v in am.items()},
                            "mode": "fast_bf16_compile" if "fp8" in mode else mode,
                            "already_25fps": True,
                            "chunk_index": ci,
                            "stage_job_id": stage_job_id,
                            "frame_range": [fr[0], fr[1]],
                            "audio_offset_frames": aud_off,
                        },
                        timeout=1800.0,
                    )
                    r.raise_for_status()
                    slice_results.append((r.content, json.loads(r.headers.get("X-Slice-Stats", "{}"))))
            else:
                assert worker_obj is not None
                s4_calls = [
                    worker_obj.run_lipsync_slice.spawn(
                        b"", rj, am, mode, True, ci, stage_job_id, fr, aud_off
                    )
                    for ci, fr, rj, am, aud_off in prepped_slices
                ]
                slice_results = list(modal.FunctionCall.gather(*s4_calls))
            s4_rpc_s = round(time.monotonic() - t_rpc0, 2)
            f_aac.result()

        # Async cleanup of staged volume/local files (0s wait)
        try:
            if use_colab:
                httpx.post(f"{colab_base}/cleanup/{stage_job_id}", timeout=10.0)
            elif worker_obj is not None:
                worker_obj.cleanup_job.spawn(stage_job_id)
        except Exception:
            pass

        # Remux video + 192k AAC + soft subtitles (zero concat overhead when K=1!)
        t_mux0 = time.monotonic()
        slice_stats_list = [st for _, st in slice_results]
        final_mp4 = out_dir / "final_dubbed.mp4"
        has_subs = sub_artifacts.target_srt.exists() and sub_artifacts.target_srt.stat().st_size > 10

        if len(slice_results) == 1:
            single_mp4 = work_dir / "slice_00.mp4"
            single_mp4.write_bytes(slice_results[0][0])
            mux_cmd = ["-i", str(single_mp4), "-i", str(dubbed_m4a)]
        else:
            concat_txt = work_dir / "slices_concat.txt"
            concat_lines = []
            for idx, (mp4_bytes, _) in enumerate(slice_results):
                sp = work_dir / f"slice_{idx:02d}.mp4"
                sp.write_bytes(mp4_bytes)
                concat_lines.append(f"file '{sp}'")
            concat_txt.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")
            mux_cmd = ["-f", "concat", "-safe", "0", "-i", str(concat_txt), "-i", str(dubbed_m4a)]

        if has_subs:
            mux_cmd.extend(["-i", str(sub_artifacts.target_srt)])
        mux_cmd.extend(["-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "copy"])
        if has_subs:
            mux_cmd.extend(["-map", "2:0", "-c:s", "mov_text", "-metadata:s:s:0", f"language={spec['target_lang']}"])
        mux_cmd.extend(["-movflags", "+faststart", str(final_mp4)])
        run_ffmpeg(mux_cmd, ffmpeg_bin=settings.ffmpeg_bin)
        mux_s = round(time.monotonic() - t_mux0, 2)
        s4_wall_s = round(time.monotonic() - t40, 2)

        total_wall_s = round(time.monotonic() - t0, 2)
        s_per_min = round(total_wall_s / video_min, 2)
        x_rt = round(video_dur_s / max(0.1, total_wall_s), 2)

        prep_usd = float(stems_stats.get("usd", 0.0) or 0.0)
        s2_usd = float(dir_res.estimated_cost_usd or 0.0)
        gate_usd = float(gate_info["gate_usd"] or 0.0)
        s3_usd = float(voice_res.estimated_cost_usd or 0.0) + float(precreate_cost_usd or 0.0)
        s4_usd = round(sum(float(st.get("actual_run_usd", 0.0) or 0.0) for st in slice_stats_list), 5)
        total_usd = round(prep_usd + s2_usd + gate_usd + s3_usd + s4_usd, 4)
        usd_per_min = round(total_usd / video_min, 4)

        v_probe = _ffprobe_video_stats(final_mp4)
        out_lufs = _measure_lufs(final_mp4)
        srt_text = sub_artifacts.target_srt.read_text(encoding="utf-8") if has_subs else ""
        srt_tag_leaks = sum(
            1 for tag in ("<laugh>", "<chuckle>", "<sigh>", "<gasp>", "<breath>", "<short pause>") if tag in srt_text.lower()
        )
        s2_plan = json.loads(dir_res.plan_json_path.read_text(encoding="utf-8")) if dir_res.plan_json_path else {}

        metrics = {
            "clip_id": clip_id,
            "source_mp4": str(src_mp4),
            "video_duration_s": round(video_dur_s, 2),
            "video_duration_min": round(video_min, 3),
            "config": {
                "worker_class": "ColabDevWorker" if use_colab else MODAL_WORKER_CLS,
                "stage2_model": settings.vertex_hydrogen_model,
                "stage2_chunks": eff_s2_chunks,
                "stage4_mode": s4_desc,
                "stage4_chunks": len(prepped_slices),
                "visual_gate_triggered": gate_info["gate_triggered"],
            },
            "throughput": {"total_wall_s": total_wall_s, "s_per_min": s_per_min, "x_rt": x_rt},
            "timings_s": {
                "phase1_stage2_done_at": t_p1_s2_done,
                "prepare_rpc_s": prep_wall_s,
                "stage1_stems_gpu_s": stems_stats.get("total_s"),
                "track_wall_s": raw_tracks.get("stats", {}).get("wall_s"),
                "stage2_wall_s": s2_wall_s,
                "stage3_wall_s": s3_wall_s,
                "stage3_breakdown": voice_res.timings,
                "gate_wall_s": gate_info["gate_wall_s"],
                "gate_route_ms": gate_info["route_ms"],
                "gate_api_s": gate_info["gate_api_s"],
                "stage4_wall_s": s4_wall_s,
                "stage4_audio_slice_s": aud_slice_s,
                "stage4_rpc_s": s4_rpc_s,
                "stage4_per_gpu_s": [s.get("wall_total_s") for s in slice_stats_list],
                "stage4_per_gpu_clips": [s.get("num_clips") for s in slice_stats_list],
                "stage4_distinct_containers": len({s.get("task_id") for s in slice_stats_list if s.get("task_id")}),
                "stage4_mux_s": mux_s,
            },
            "cost_usd": {
                "prepare_stems_and_track": round(prep_usd, 5),
                "stage2_hydrogen": round(s2_usd, 5),
                "gate_hydrogen": round(gate_usd, 5),
                "stage3_tts_and_feedback": round(s3_usd, 5),
                "stage4_gpu": round(s4_usd, 5),
                "total_usd": total_usd,
                "usd_per_min": usd_per_min,
            },
            "quality": {
                "speakers": sorted({s.speaker_id for s in final_segments}),
                "speaker_layout": dir_res.speaker_layout,
                "num_segments": len(final_segments),
                "feedback_flagged": voice_res.feedback_stats.get("flagged_count", 0),
                "feedback_accepted": voice_res.feedback_stats.get("accepted_count", 0),
                "route_stats": final_route_stats,
                "gate_overrides": gate_info["gate_overrides"],
                "gate_summary": gate_summary,
                "final_render_spans": len(final_render_jobs),
                "ffprobe": v_probe,
                "expected_frames": total_frames,
                "frame_exact": v_probe["frames"] == total_frames,
                "integrated_lufs": out_lufs,
                "srt_vocal_tag_leaks": srt_tag_leaks,
                "output_mp4": str(final_mp4),
                "output_size_mb": round(final_mp4.stat().st_size / (1024 * 1024), 2),
                "stage2_reconcile": s2_plan.get("reconcile_method"),
            },
        }

        (out_dir / "metrics_v5.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        (out_dir / "final_segments.json").write_text(
            json.dumps([s.model_dump() for s in final_segments], indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (out_dir / "shot_proposals.json").write_text(
            json.dumps(final_proposals, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        _log(
            f"=== DONE {clip_id} === WALL={total_wall_s:.1f}s ({x_rt:.2f}x RT) | "
            f"COST=${total_usd:.4f} (${usd_per_min:.4f}/min) | S2={s2_wall_s:.1f}s S3={s3_wall_s:.1f}s S4={s4_wall_s:.1f}s | "
            f"frames={v_probe['frames']}/{total_frames} | lufs={out_lufs}"
        )
        return metrics
    finally:
        leftover_ids: list[str] = []
        if precreated_voice_fut and precreated_voice_fut[0].done():
            try:
                vmap, _ = precreated_voice_fut[0].result()
                for spk, vid in vmap.items():
                    if not voice_cleanup_done_in_stage3 or spk not in stage3_used_speakers:
                        leftover_ids.append(vid)
            except Exception:
                pass
        if leftover_ids:
            try:
                delete_vertex_voices(leftover_ids, settings=settings, log_cb=_log)
            except Exception:
                pass
        precreate_pool.shutdown(wait=False, cancel_futures=True)
        if not keep_temp:
            shutil.rmtree(work_dir, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="DubSync v5.1 Unified Single-H100 Runner")
    parser.add_argument("clip_ids", nargs="*", help="Named clip IDs (see CLIP_SPECS)")
    parser.add_argument("--input", type=Path, default=None, help="Arbitrary local MP4 path to dub")
    parser.add_argument("--src", default=None, help="Source language code (e.g. en, es)")
    parser.add_argument("--tgt", default=None, help="Target language code (e.g. es, en)")
    parser.add_argument("--accent", default=None, help="Target accent label")
    parser.add_argument("--multi", dest="multi", action="store_true", default=None)
    parser.add_argument("--solo", dest="multi", action="store_false")
    parser.add_argument("--mode", default="fast_fp8_sage_compile")
    parser.add_argument("--gpu-chunks", type=int, default=1, help="Number of H100 containers (default: 1)")
    parser.add_argument("--s2-chunks", type=int, default=0, help="0=auto (1 monolithic for <=55s, 2-6 chunked for >55s)")
    parser.add_argument("--force-visual-gate", action="store_true", help="Always run Hydrogen contact-sheet gate")
    parser.add_argument("--colab-url", default="", help="Route GPU work to Colab dev server ($0 Modal!)")
    parser.add_argument("--stop-after", action="store_true", help="Immediately stop DubSync Modal containers when done")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--keep-temp", action="store_true")
    args = parser.parse_args()

    if not args.input and not args.clip_ids:
        parser.error("Provide one or more clip_ids or pass --input /path/to/video.mp4.")

    results = []
    try:
        if args.input:
            cid = args.clip_ids[0] if args.clip_ids else args.input.stem
            results.append(
                run_clip_unified(
                    cid,
                    input_path=args.input,
                    source_lang=args.src,
                    target_lang=args.tgt,
                    accent=args.accent,
                    multi_speaker=args.multi,
                    mode=args.mode,
                    gpu_chunks=args.gpu_chunks,
                    s2_chunks=args.s2_chunks,
                    force_visual_gate=args.force_visual_gate,
                    colab_url=args.colab_url or None,
                    out_root=args.out_dir,
                    keep_temp=args.keep_temp,
                )
            )
        else:
            for cid in args.clip_ids:
                results.append(
                    run_clip_unified(
                        cid,
                        source_lang=args.src,
                        target_lang=args.tgt,
                        accent=args.accent,
                        multi_speaker=args.multi,
                        mode=args.mode,
                        gpu_chunks=args.gpu_chunks,
                        s2_chunks=args.s2_chunks,
                        force_visual_gate=args.force_visual_gate,
                        colab_url=args.colab_url or None,
                        out_root=args.out_dir,
                        keep_temp=args.keep_temp,
                    )
                )
    finally:
        if args.stop_after and not args.colab_url:
            _stop_dubsync_modal_containers()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sum_path = args.out_dir / "v51_summary.json"
    sum_path.write_text(json.dumps({"runs": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved summary -> {sum_path}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
