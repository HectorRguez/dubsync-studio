#!/usr/bin/env python3
"""DubSync Studio v3 — Serverless Cloud Run NVIDIA L4 GPU Job Worker (Zero-PyTorch C++20/CUDA).

Lifecycle:
  1. Syncs pre-converted C++ engine models from same-region GCS (`models/v3/`) in parallel into
     fast local tmpfs/NVMe (`/tmp/dubsync_models`) once on boot (skipping already-cached files).
  2. Atomically claims the next queued job from Firestore (`claim_next_gpu_job`), or runs
     `DUBSYNC_TARGET_JOB_ID` when explicitly triggered for a job.
  3. Downloads `source.mp4` + any existing prior-stage artifacts (for stage resume/re-run) from GCS.
  4. Executes `run_dubbing_pipeline()` (C++20 `dubsync_stems` -> Vertex Gemini 4 Hydrogen ->
     Vertex Gemini 3.8 TTS -> C++20/GGML `dubsync_tbdub`), streaming stage status, logs, segments,
     voice casting, artifacts, and cost telemetry live to Firestore + GCS!
  5. Warm-drains any additional queued jobs before exiting cleanly to scale back to 0 GPUs!
"""

from __future__ import annotations

import logging
import os
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from app.config import get_settings
from app.gcp.firestore_store import FirestoreJobStore
from app.gcp.gcs_storage import GCSArtifactStore
from app.jobs import artifact_media_type
from app.pipeline.runner import PipelineCancelledError, run_dubbing_pipeline
from app.schemas import (
    JobRecord,
    JobStatus,
    JobTelemetry,
    SpeechSegment,
    StageName,
    StageStatus,
    VoicePreviewRecord,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("dubsync.worker")


def _compute_progress(job: JobRecord) -> float:
    if not job.stages:
        return 0.0
    return round(min(100.0, sum(s.progress for s in job.stages) / len(job.stages)), 1)


def _process_one_job(
    job_id: str,
    store: FirestoreJobStore,
    gcs: GCSArtifactStore,
    *,
    cold_start_s: float | None,
) -> None:
    settings = get_settings()
    job = store.get_job(job_id)
    if job is None:
        log.warning("Job %s not found in Firestore; skipping.", job_id)
        return
    if job.status in (JobStatus.CANCELLED, JobStatus.COMPLETED):
        log.info("Job %s already in terminal state %s; skipping.", job_id, job.status.value)
        return

    log.info(
        "Starting job %s (%s) stages=[%s -> %s]",
        job.id,
        job.filename,
        job.options.start_from_stage.value,
        job.options.stop_after_stage.value if job.options.stop_after_stage else "lipsync",
    )

    work_dir = Path(tempfile.mkdtemp(prefix=f"dubsync_{job.id}_"))
    try:
        # Mark RUNNING and reset stages from start_from_stage onward
        start_idx = [StageName.STEMS, StageName.DIRECTOR, StageName.VOICE, StageName.LIPSYNC].index(
            job.options.start_from_stage
        )
        for idx, st in enumerate(job.stages):
            if idx >= start_idx:
                st.status = StageStatus.PENDING
                st.progress = 0.0
                st.message = ""
                st.started_at = None
                st.completed_at = None
                st.duration_s = None
        job.status = JobStatus.RUNNING
        job.queue_state = "running"
        job.queue_position = None
        job.error = None
        if cold_start_s is not None and job.telemetry.cold_start_s is None:
            job.telemetry.cold_start_s = round(cold_start_s, 2)
        job.updated_at = datetime.now(timezone.utc)
        store.save_job(job)

        # Download source.mp4 + any existing prior-stage artifacts from GCS
        source_mp4 = work_dir / "source.mp4"
        src_obj = job.source_gcs_object or f"jobs/{job.id}/source.mp4"
        log.info("Downloading source video gs://%s/%s...", gcs.bucket_name, src_obj)
        gcs.download_file(src_obj, source_mp4)

        for name in (
            "vocals_stem.wav",
            "bg_stem.wav",
            "dubbed_audio.wav",
            "dubbed_vocals_dry.wav",
            "speaker_left_dry.wav",
            "speaker_right_dry.wav",
            "subtitles_target.srt",
            "subtitles_target.vtt",
            "subtitles_source.srt",
            "subtitles_source.vtt",
        ):
            if name in job.artifacts:
                obj = f"jobs/{job.id}/{name}"
                if gcs.exists(obj):
                    gcs.download_file(obj, work_dir / name)

        last_log_flush = [0.0]

        def flush_job(force: bool = False) -> None:
            now = time.monotonic()
            if force or (now - last_log_flush[0]) >= 1.2:
                job.progress = _compute_progress(job)
                job.updated_at = datetime.now(timezone.utc)
                store.save_job(job)
                last_log_flush[0] = now

        def log_cb(msg: str) -> None:
            stamp = datetime.now(timezone.utc).strftime("%H:%M:%S")
            line = f"[{stamp}] {msg}"
            log.info("[%s] %s", job.id, msg)
            job.logs.append(line)
            if len(job.logs) > 400:
                job.logs = job.logs[-400:]
            flush_job(force=False)

        def stage_cb(stage_name: StageName, st_status: StageStatus, pct: float, message: str) -> None:
            now_dt = datetime.now(timezone.utc)
            job.current_stage = stage_name
            for st in job.stages:
                if st.name == stage_name:
                    st.status = st_status
                    st.progress = pct
                    st.message = message
                    if st_status == StageStatus.RUNNING and st.started_at is None:
                        st.started_at = now_dt
                    if st_status in (StageStatus.COMPLETED, StageStatus.SKIPPED, StageStatus.FAILED):
                        st.completed_at = now_dt
                        if st.started_at:
                            st.duration_s = round((now_dt - st.started_at).total_seconds(), 2)
                    break
            flush_job(force=True)

        def segments_cb(segs: list[SpeechSegment]) -> None:
            job.segments = list(segs)
            flush_job(force=True)

        def casting_cb(cast_map: dict[str, str]) -> None:
            job.speaker_casting = dict(cast_map)
            flush_job(force=True)

        def telemetry_cb(tel: JobTelemetry) -> None:
            job.telemetry = tel
            flush_job(force=True)

        def artifact_cb(name: str, local_path: Path) -> None:
            media_type = artifact_media_type(name)
            if not media_type or not local_path.exists():
                return
            obj = f"jobs/{job.id}/{name}"
            gcs.upload_file(local_path, obj, content_type=media_type)
            job.artifacts[name] = f"/api/jobs/{job.id}/artifacts/{name}"
            flush_job(force=True)

        def voice_previews_cb(previews: list[VoicePreviewRecord]) -> None:
            job.voice_previews = list(previews)
            for vp in previews:
                if vp.voice_id:
                    job.locked_voice_ids[vp.speaker_id] = vp.voice_id
            flush_job(force=True)

        def cancel_check() -> bool:
            return store.is_cancelled(job.id)

        init_locked_voices = {
            **{vp.speaker_id: vp.voice_id for vp in job.voice_previews if vp.voice_id},
            **{k: v for k, v in job.locked_voice_ids.items() if v},
        }
        result = run_dubbing_pipeline(
            source_mp4,
            work_dir,
            job.options,
            settings,
            stage_cb=stage_cb,
            log_cb=log_cb,
            segments_cb=segments_cb,
            casting_cb=casting_cb,
            telemetry_cb=telemetry_cb,
            cancel_check=cancel_check,
            artifact_cb=artifact_cb,
            voice_previews_cb=voice_previews_cb,
            initial_segments=job.segments or None,
            initial_casting=job.speaker_casting or None,
            initial_locked_voice_ids=init_locked_voices or None,
            initial_telemetry=job.telemetry,
        )

        job.segments = list(result.segments)
        if result.speaker_casting:
            job.speaker_casting = dict(result.speaker_casting)
        if result.voice_previews:
            job.voice_previews = list(result.voice_previews)
            for vp in result.voice_previews:
                if vp.voice_id:
                    job.locked_voice_ids[vp.speaker_id] = vp.voice_id
        job.telemetry = result.telemetry
        if result.paused_for_review:
            job.status = JobStatus.AWAITING_REVIEW
            job.logs.append(
                f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] "
                "Paused for review — audition voice previews, inspect/edit the full script, and approve to process audio & lip-sync."
            )
        else:
            job.status = JobStatus.COMPLETED
            job.progress = 100.0
            job.locked_voice_ids = {}
        job.current_stage = None
        job.queue_state = None
        job.queue_position = None
        flush_job(force=True)
        log.info("Job %s finished with status=%s", job.id, job.status.value)

    except PipelineCancelledError:
        from app.pipeline.voice import delete_vertex_voices

        stale_vids = list(
            dict.fromkeys(
                [v for v in job.locked_voice_ids.values() if v]
                + [vp.voice_id for vp in job.voice_previews if vp.voice_id]
            )
        )
        if stale_vids:
            delete_vertex_voices(stale_vids, settings=settings)
        job.locked_voice_ids = {}
        job.status = JobStatus.CANCELLED
        job.current_stage = None
        job.queue_state = None
        job.queue_position = None
        job.error = "Cancelled by user"
        job.updated_at = datetime.now(timezone.utc)
        store.save_job(job)
        log.info("Job %s cancelled cleanly.", job.id)
    except Exception as exc:
        log.exception("Job %s failed: %s", job.id, exc)
        # Only auto-refund if the job has not already delivered final_dubbed.mp4
        if (
            job.paid
            and job.balance_used_cents > 0
            and job.owner_uid
            and "final_dubbed.mp4" not in job.artifacts
        ):
            try:
                refunded, new_bal = store.refund_job_balance(job.owner_uid, job.id, job.balance_used_cents)
                if refunded:
                    log.info("Refunded %d cents to user %s (new balance %d)", job.balance_used_cents, job.owner_uid, new_bal)
            except Exception as ref_exc:
                log.warning("Auto-refund failed for job %s: %s", job.id, ref_exc)
        job.status = JobStatus.FAILED
        job.queue_state = None
        job.queue_position = None
        job.error = str(exc)
        job.logs.append(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] ERROR: {exc}")
        job.updated_at = datetime.now(timezone.utc)
        store.save_job(job)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def main() -> None:
    t_boot = time.monotonic()
    settings = get_settings()
    project_id = settings.google_cloud_project or os.environ.get("GOOGLE_CLOUD_PROJECT", "")
    if not project_id:
        raise RuntimeError("GOOGLE_CLOUD_PROJECT must be set for Cloud Run L4 worker.")

    store = FirestoreJobStore(
        project_id,
        collection_name=settings.firestore_collection,
        users_collection=settings.firestore_users_collection,
    )
    gcs = GCSArtifactStore(settings.gcs_bucket, project_id=project_id)

    # Use mounted Cloud Run GCS FUSE models directly (zero startup download!), or sync to local tmpfs
    if not settings.mock_pipeline:
        sentinel = settings.cpp_models_dir / "tbdub_student-q8_0.gguf"
        if sentinel.exists():
            log.info(
                "Using mounted C++20/CUDA engine models directly at %s (0s GCS copy cold start).",
                settings.cpp_models_dir,
            )
        else:
            log.info(
                "Syncing C++20/CUDA engine models from gs://%s/%s -> %s...",
                settings.gcs_bucket,
                settings.models_gcs_prefix,
                settings.cpp_models_dir,
            )
            gcs.sync_models_to_local(settings.models_gcs_prefix, settings.cpp_models_dir, max_workers=6)

    cold_start_s = time.monotonic() - t_boot
    log.info("L4 GPU worker ready in %.2fs (Zero-PyTorch C++20/CUDA engines).", cold_start_s)

    execution_name = os.environ.get("CLOUD_RUN_EXECUTION", "")
    explicit_job = os.environ.get("DUBSYNC_TARGET_JOB_ID", "").strip()

    # 1. Process explicit target job if dispatched directly (and still queued)
    ran_any = False
    if explicit_job:
        raw = store.get_raw(explicit_job)
        if raw and raw.get("status") == JobStatus.QUEUED.value:
            _process_one_job(explicit_job, store, gcs, cold_start_s=cold_start_s)
            cold_start_s = 0.0
            ran_any = True

    # 2. Warm worker drain loop: claim any queued jobs atomically before scaling L4 back to 0!
    while True:
        claimed = store.claim_next(execution_name=execution_name)
        if not claimed:
            break
        _process_one_job(str(claimed["id"]), store, gcs, cold_start_s=0.0 if ran_any else cold_start_s)
        ran_any = True

    log.info("No more queued jobs — scaling Cloud Run L4 worker back to zero.")


if __name__ == "__main__":
    main()
