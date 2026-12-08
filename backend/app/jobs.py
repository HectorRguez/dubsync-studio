"""Unified JobManager supporting both local dev/CI and serverless GCP (Firestore + GCS + Cloud Run L4)."""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncIterator

from app.config import Settings
from app.gcp.firestore_store import FirestoreJobStore, trigger_cloud_run_gpu_job
from app.gcp.gcs_storage import GCSArtifactStore
from app.pipeline.runner import PipelineCancelledError, run_dubbing_pipeline
from app.schemas import (
    JobRecord,
    JobStatus,
    JobTelemetry,
    PipelineOptions,
    SignUploadResponse,
    SpeechSegment,
    SSEEvent,
    StageName,
    StageStatus,
    initial_stages,
)

log = logging.getLogger("dubsync.jobs")

ALLOWED_ARTIFACTS: dict[str, str] = {
    "source.mp4": "video/mp4",
    "vocals_stem.wav": "audio/wav",
    "bg_stem.wav": "audio/wav",
    "dubbed_vocals_dry.wav": "audio/wav",
    "speaker_left_dry.wav": "audio/wav",
    "speaker_right_dry.wav": "audio/wav",
    "dubbed_audio.wav": "audio/wav",
    "final_dubbed.mp4": "video/mp4",
    "subtitles_target.srt": "application/x-subrip",
    "subtitles_target.vtt": "text/vtt",
    "subtitles_source.srt": "application/x-subrip",
    "subtitles_source.vtt": "text/vtt",
}

STAGE_ORDER = [
    StageName.STEMS,
    StageName.DIRECTOR,
    StageName.VOICE,
    StageName.LIPSYNC,
]


def _needs_gpu(start_from: StageName, stop_after: StageName | None) -> bool:
    s0 = STAGE_ORDER.index(start_from)
    s1 = STAGE_ORDER.index(stop_after) if stop_after is not None else len(STAGE_ORDER) - 1
    active = set(STAGE_ORDER[s0 : s1 + 1])
    return bool(active & {StageName.STEMS, StageName.LIPSYNC})


class JobManager:
    """Manages job persistence (local disk OR Firestore+GCS), step control, and L4 GPU dispatch."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.is_gcp = settings.storage_backend == "gcp"
        self._lock = threading.RLock()
        self._jobs: dict[str, JobRecord] = {}
        self._subscribers: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[SSEEvent]]]] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._cancelled_ids: set[str] = set()

        self.firestore: FirestoreJobStore | None = None
        self.gcs: GCSArtifactStore | None = None

        if self.is_gcp:
            project_id = settings.google_cloud_project
            self.firestore = FirestoreJobStore(project_id, collection_name=settings.firestore_collection)
            self.gcs = GCSArtifactStore(settings.gcs_bucket, project_id=project_id)
        else:
            self.settings.ensure_dirs()
            self._load_existing_jobs()

    # ---------------------- Local Disk Helpers ----------------------
    def _job_dir(self, job_id: str) -> Path:
        return self.settings.data_dir / job_id

    def _job_meta_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "job.json"

    def _load_existing_jobs(self) -> None:
        if not self.settings.data_dir.exists():
            return
        for meta_file in self.settings.data_dir.glob("*/job.json"):
            try:
                job = JobRecord.model_validate_json(meta_file.read_text(encoding="utf-8"))
                if job.status in (JobStatus.QUEUED, JobStatus.RUNNING):
                    job.status = JobStatus.FAILED
                    job.error = "Interrupted by server restart"
                self._jobs[job.id] = job
            except Exception:
                continue

    def _persist(self, job: JobRecord, extra: dict | None = None) -> None:
        if self.is_gcp and self.firestore is not None:
            self.firestore.save_job(job, extra=extra)
            return
        job_dir = self._job_dir(job.id)
        job_dir.mkdir(parents=True, exist_ok=True)
        meta_path = self._job_meta_path(job.id)
        tmp_path = meta_path.with_suffix(".json.tmp")
        tmp_path.write_text(job.model_dump_json(indent=2), encoding="utf-8")
        tmp_path.replace(meta_path)

    def _refresh_artifacts(self, job: JobRecord) -> None:
        if self.is_gcp:
            return
        job_dir = self._job_dir(job.id)
        artifacts: dict[str, str] = {}
        for name in ALLOWED_ARTIFACTS:
            if (job_dir / name).exists():
                artifacts[name] = f"/api/jobs/{job.id}/artifacts/{name}"
        job.artifacts = artifacts
        job.artifact_urls = dict(artifacts)

    def _attach_signed_urls(self, job: JobRecord) -> JobRecord:
        if not self.is_gcp or self.gcs is None:
            job.artifact_urls = dict(job.artifacts)
            return job
        signed: dict[str, str] = {}
        for name in job.artifacts:
            obj = job.source_gcs_object if (name == "source.mp4" and job.source_gcs_object) else f"jobs/{job.id}/{name}"
            try:
                signed[name] = self.gcs.sign_download_url(obj, expires_minutes=120)
            except Exception as exc:
                log.warning("Failed signing %s for job %s: %s", name, job.id, exc)
                signed[name] = job.artifacts[name]
        job.artifact_urls = signed
        return job

    def _publish(self, job_id: str, event: SSEEvent) -> None:
        with self._lock:
            subs = list(self._subscribers.get(job_id, []))
        for loop, queue in subs:
            if not loop.is_closed():
                loop.call_soon_threadsafe(queue.put_nowait, event)

    # ---------------------- Upload Signing (GCP) ----------------------
    def sign_upload(
        self,
        *,
        filename: str,
        content_type: str = "video/mp4",
        owner_uid: str = "anon",
    ) -> SignUploadResponse:
        if not self.is_gcp or self.gcs is None:
            raise RuntimeError("Signed GCS uploads require DUBSYNC_STORAGE_BACKEND=gcp.")
        upload_id = uuid.uuid4().hex[:14]
        safe_name = Path(filename).name.replace(" ", "_") or "source.mp4"
        gcs_object = f"uploads/{owner_uid or 'private'}/{upload_id}/{safe_name}"
        url = self.gcs.sign_upload_url(gcs_object, content_type=content_type, expires_minutes=30)
        return SignUploadResponse(
            upload_id=upload_id,
            gcs_object=gcs_object,
            upload_url=url,
            content_type=content_type,
            expires_in_s=1800,
        )

    # ---------------------- Create / Query / Edit / Run / Cancel ----------------------
    def create_job(
        self,
        *,
        filename: str,
        source_bytes: bytes | None = None,
        gcs_object: str = "",
        options: PipelineOptions,
        owner_uid: str = "",
        owner_email: str = "",
    ) -> JobRecord:
        job_id = uuid.uuid4().hex[:12]
        job = JobRecord(
            id=job_id,
            filename=filename or "source.mp4",
            status=JobStatus.QUEUED,
            progress=0.0,
            mock_mode=self.settings.mock_pipeline,
            owner_uid=owner_uid,
            owner_email=owner_email,
            options=options,
            stages=initial_stages(),
            telemetry=JobTelemetry(
                engine_mode="mock_cpu" if self.settings.mock_pipeline else "cpp20_cuda_l4"
            ),
        )

        if self.is_gcp and self.gcs is not None:
            dst_obj = f"jobs/{job_id}/source.mp4"
            if gcs_object:
                if not self.gcs.exists(gcs_object):
                    raise FileNotFoundError(f"Uploaded GCS object not found: {gcs_object}")
                job.source_gcs_object = gcs_object
            elif source_bytes is not None:
                self.gcs.upload_bytes(source_bytes, dst_obj, content_type="video/mp4")
                job.source_gcs_object = dst_obj
            else:
                raise ValueError("Either gcs_object or source_bytes must be provided.")
            job.artifacts["source.mp4"] = f"/api/jobs/{job_id}/artifacts/source.mp4"
            self._persist(job, extra={"queued_at": time.time(), "dispatched_at": None})
            return self._attach_signed_urls(job)

        if source_bytes is None:
            raise ValueError("source_bytes is required in local mode.")
        job_dir = self._job_dir(job_id)
        job_dir.mkdir(parents=True, exist_ok=True)
        (job_dir / "source.mp4").write_bytes(source_bytes)
        self._refresh_artifacts(job)
        with self._lock:
            self._jobs[job_id] = job
            self._persist(job)
        return job

    def start_job(self, job_id: str) -> None:
        """Schedule pipeline execution (Cloud Run L4 Job in GCP mode, asyncio task in local mode)."""
        if self.is_gcp and self.firestore is not None:
            job = self.firestore.get_job(job_id)
            if job is None:
                return
            needs_gpu = _needs_gpu(job.options.start_from_stage, job.options.stop_after_stage)
            if not needs_gpu:
                # Stage 2 (Gemini 4 Director) / Stage 3 (Gemini 3.8 TTS) need 0 MB GPU VRAM -> run fast on Web CPU!
                task = asyncio.create_task(self._execute_gcp_cpu_stages(job_id), name=f"dubsync-cpu-{job_id}")
                self._tasks[job_id] = task
                task.add_done_callback(lambda _t: self._tasks.pop(job_id, None))
                return

            # Atomically claim GPU slot & trigger Cloud Run L4 GPU Job
            claimed = self.firestore.claim_next()
            if claimed:
                target_id = str(claimed["id"])
                try:
                    exec_name = trigger_cloud_run_gpu_job(
                        project_id=self.settings.google_cloud_project,
                        region=self.settings.cloud_run_region,
                        job_name=self.settings.cloud_run_worker_job,
                        job_id=target_id,
                    )
                    self.firestore.update_fields(target_id, {"execution_name": exec_name})
                    log.info("Dispatched Cloud Run L4 job %s -> %s", target_id, exec_name)
                except Exception as exc:
                    log.exception("Failed dispatching Cloud Run L4 job %s: %s", target_id, exc)
                    self.firestore.update_fields(
                        target_id,
                        {"status": JobStatus.FAILED.value, "error": f"L4 GPU dispatch error: {exc}"},
                    )
            return

        task = asyncio.create_task(self._execute_local_job(job_id), name=f"dubsync-job-{job_id}")
        self._tasks[job_id] = task
        task.add_done_callback(lambda _t: self._tasks.pop(job_id, None))

    def list_jobs(self, *, owner_uid: str | None = None) -> list[JobRecord]:
        if self.is_gcp and self.firestore is not None:
            jobs = self.firestore.list_jobs(owner_uid=owner_uid)
            return [self._attach_signed_urls(j) for j in jobs]
        with self._lock:
            items = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
            if owner_uid:
                items = [j for j in items if not j.owner_uid or j.owner_uid == owner_uid]
            return [j.model_copy(deep=True) for j in items]

    def get_job(self, job_id: str) -> JobRecord | None:
        if self.is_gcp and self.firestore is not None:
            job = self.firestore.get_job(job_id)
            return self._attach_signed_urls(job) if job else None
        with self._lock:
            job = self._jobs.get(job_id)
            return job.model_copy(deep=True) if job else None

    def update_plan(
        self,
        job_id: str,
        *,
        segments: list[SpeechSegment] | None = None,
        speaker_casting: dict[str, str] | None = None,
        options: PipelineOptions | None = None,
    ) -> JobRecord | None:
        job = self.get_job(job_id)
        if job is None:
            return None
        if job.status == JobStatus.RUNNING:
            raise RuntimeError("Cannot edit plan while job is actively running.")
        if segments is not None:
            # Re-index sequentially and sanitize timestamps
            cleaned: list[SpeechSegment] = []
            for idx, seg in enumerate(segments):
                s = max(0.0, round(seg.start, 3))
                e = max(round(s + 0.15, 3), round(seg.end, 3))
                cleaned.append(seg.model_copy(update={"index": idx, "start": s, "end": e}))
            job.segments = cleaned
        if speaker_casting is not None:
            job.speaker_casting = {k.strip(): v.strip() for k, v in speaker_casting.items() if k.strip() and v.strip()}
        if options is not None:
            job.options = options
        job.updated_at = datetime.now(timezone.utc)
        with self._lock:
            if not self.is_gcp:
                self._jobs[job_id] = job
            self._persist(job)
        return self._attach_signed_urls(job)

    def run_stages(
        self,
        job_id: str,
        *,
        start_from_stage: StageName,
        stop_after_stage: StageName | None = None,
    ) -> JobRecord | None:
        job = self.get_job(job_id)
        if job is None:
            return None
        if job.status == JobStatus.RUNNING:
            raise RuntimeError("Job is already running.")
        self._cancelled_ids.discard(job_id)
        job.options = job.options.model_copy(
            update={
                "start_from_stage": start_from_stage,
                "stop_after_stage": stop_after_stage,
            }
        )
        start_idx = STAGE_ORDER.index(start_from_stage)
        for idx, st in enumerate(job.stages):
            if idx >= start_idx:
                st.status = StageStatus.PENDING
                st.progress = 0.0
                st.message = ""
                st.started_at = None
                st.completed_at = None
                st.duration_s = None
        job.status = JobStatus.QUEUED
        job.error = None
        job.progress = self._compute_overall_progress(job)
        job.updated_at = datetime.now(timezone.utc)
        with self._lock:
            if not self.is_gcp:
                self._jobs[job_id] = job
            self._persist(job, extra={"queued_at": time.time(), "dispatched_at": None})
        self.start_job(job_id)
        return self.get_job(job_id)

    def cancel_job(self, job_id: str) -> JobRecord | None:
        job = self.get_job(job_id)
        if job is None:
            return None
        self._cancelled_ids.add(job_id)
        if job.status in (JobStatus.QUEUED, JobStatus.RUNNING, JobStatus.AWAITING_REVIEW):
            job.status = JobStatus.CANCELLED
            job.error = "Cancelled by user"
            job.current_stage = None
            job.updated_at = datetime.now(timezone.utc)
            with self._lock:
                task = self._tasks.pop(job_id, None)
                if task and not task.done():
                    task.cancel()
                if not self.is_gcp:
                    self._jobs[job_id] = job
                self._persist(job)
        return self._attach_signed_urls(job)

    def get_artifact_path(self, job_id: str, artifact_name: str) -> tuple[Path, str] | None:
        if self.is_gcp or artifact_name not in ALLOWED_ARTIFACTS:
            return None
        path = self._job_dir(job_id) / artifact_name
        if not path.exists() or not path.is_file():
            return None
        return path, ALLOWED_ARTIFACTS[artifact_name]

    def get_artifact_signed_url(self, job_id: str, artifact_name: str) -> str | None:
        if not self.is_gcp or self.gcs is None or artifact_name not in ALLOWED_ARTIFACTS:
            return None
        job = self.firestore.get_job(job_id) if self.firestore else None
        if job is None:
            return None
        obj = job.source_gcs_object if (artifact_name == "source.mp4" and job.source_gcs_object) else f"jobs/{job_id}/{artifact_name}"
        if not self.gcs.exists(obj):
            return None
        return self.gcs.sign_download_url(obj, expires_minutes=120)

    def delete_job(self, job_id: str) -> bool:
        with self._lock:
            task = self._tasks.pop(job_id, None)
            if task and not task.done():
                task.cancel()
            self._subscribers.pop(job_id, None)

        if self.is_gcp and self.firestore is not None and self.gcs is not None:
            raw = self.firestore.get_raw(job_id)
            ok = self.firestore.delete_job(job_id)
            if ok:
                try:
                    self.gcs.delete_prefix(f"jobs/{job_id}/")
                    src_obj = (raw or {}).get("source_gcs_object") or ""
                    if src_obj.startswith("uploads/"):
                        self.gcs.delete_prefix(str(Path(src_obj).parent) + "/")
                except Exception as exc:
                    log.warning("GCS cleanup failed for %s: %s", job_id, exc)
            return ok

        with self._lock:
            if job_id not in self._jobs:
                return False
            del self._jobs[job_id]
        job_dir = self._job_dir(job_id)
        if job_dir.exists():
            shutil.rmtree(job_dir, ignore_errors=True)
        return True

    async def subscribe(self, job_id: str) -> AsyncIterator[SSEEvent]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[SSEEvent] = asyncio.Queue()

        job = self.get_job(job_id)
        if job is None:
            return

        with self._lock:
            self._subscribers.setdefault(job_id, []).append((loop, queue))

        try:
            yield SSEEvent(type="snapshot", job_id=job_id, payload=json.loads(job.model_dump_json()))
            if job.status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED, JobStatus.AWAITING_REVIEW):
                return

            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=10.0)
                    yield event
                    if event.type in ("completed", "failed"):
                        break
                except asyncio.TimeoutError:
                    current = self.get_job(job_id)
                    if current is None:
                        break
                    yield SSEEvent(type="snapshot", job_id=job_id, payload=json.loads(current.model_dump_json()))
                    if current.status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED, JobStatus.AWAITING_REVIEW):
                        break
        finally:
            with self._lock:
                subs = self._subscribers.get(job_id, [])
                self._subscribers[job_id] = [(l, q) for (l, q) in subs if q is not queue]

    def _compute_overall_progress(self, job: JobRecord) -> float:
        if not job.stages:
            return 0.0
        return round(min(100.0, sum(s.progress for s in job.stages) / len(job.stages)), 1)

    # ---------------------- Local Async Execution ----------------------
    def _update_local_stage(
        self, job_id: str, stage_name: StageName, status: StageStatus, progress: float, message: str
    ) -> None:
        now = datetime.now(timezone.utc)
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            job.current_stage = stage_name
            job.updated_at = now
            for stage in job.stages:
                if stage.name == stage_name:
                    stage.status = status
                    stage.progress = progress
                    stage.message = message
                    if status == StageStatus.RUNNING and stage.started_at is None:
                        stage.started_at = now
                    if status in (StageStatus.COMPLETED, StageStatus.SKIPPED, StageStatus.FAILED):
                        stage.completed_at = now
                        if stage.started_at:
                            stage.duration_s = round((now - stage.started_at).total_seconds(), 2)
                    break
            job.progress = self._compute_overall_progress(job)
            self._refresh_artifacts(job)
            self._persist(job)
            snapshot = json.loads(job.model_dump_json())

        self._publish(
            job_id,
            SSEEvent(
                type="stage",
                job_id=job_id,
                payload={"stage": stage_name.value, "status": status.value, "progress": progress, "message": message, "job": snapshot},
            ),
        )

    def _append_local_log(self, job_id: str, message: str) -> None:
        stamp = datetime.now(timezone.utc).strftime("%H:%M:%S")
        line = f"[{stamp}] {message}"
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            job.logs.append(line)
            if len(job.logs) > 400:
                job.logs = job.logs[-400:]
            job.updated_at = datetime.now(timezone.utc)
            self._persist(job)
        self._publish(job_id, SSEEvent(type="log", job_id=job_id, payload={"line": line}))

    async def _execute_local_job(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            job.status = JobStatus.RUNNING
            job.updated_at = datetime.now(timezone.utc)
            self._persist(job)
            options = job.options.model_copy(deep=True)
            init_segs = list(job.segments)
            init_cast = dict(job.speaker_casting)
            init_tel = job.telemetry.model_copy(deep=True)

        job_dir = self._job_dir(job_id)
        source_video = job_dir / "source.mp4"

        def on_segments(segs: list[SpeechSegment]) -> None:
            with self._lock:
                j = self._jobs.get(job_id)
                if j:
                    j.segments = list(segs)
                    self._persist(j)

        def on_casting(cast_map: dict[str, str]) -> None:
            with self._lock:
                j = self._jobs.get(job_id)
                if j:
                    j.speaker_casting = dict(cast_map)
                    self._persist(j)

        def on_telemetry(tel: JobTelemetry) -> None:
            with self._lock:
                j = self._jobs.get(job_id)
                if j:
                    j.telemetry = tel
                    self._persist(j)

        try:
            result = await asyncio.to_thread(
                run_dubbing_pipeline,
                source_video,
                job_dir,
                options,
                self.settings,
                stage_cb=lambda s, st, p, m: self._update_local_stage(job_id, s, st, p, m),
                log_cb=lambda m: self._append_local_log(job_id, m),
                segments_cb=on_segments,
                casting_cb=on_casting,
                telemetry_cb=on_telemetry,
                cancel_check=lambda: job_id in self._cancelled_ids,
                initial_segments=init_segs or None,
                initial_casting=init_cast or None,
                initial_telemetry=init_tel,
            )
            with self._lock:
                j = self._jobs.get(job_id)
                if not j:
                    return
                j.segments = list(result.segments)
                if result.speaker_casting:
                    j.speaker_casting = dict(result.speaker_casting)
                j.telemetry = result.telemetry
                j.status = JobStatus.AWAITING_REVIEW if result.paused_for_review else JobStatus.COMPLETED
                if not result.paused_for_review:
                    j.progress = 100.0
                j.current_stage = None
                j.updated_at = datetime.now(timezone.utc)
                self._refresh_artifacts(j)
                self._persist(j)
                snapshot = json.loads(j.model_dump_json())
            self._publish(job_id, SSEEvent(type="completed", job_id=job_id, payload={"job": snapshot}))
        except PipelineCancelledError:
            with self._lock:
                j = self._jobs.get(job_id)
                if j:
                    j.status = JobStatus.CANCELLED
                    j.error = "Cancelled by user"
                    j.current_stage = None
                    self._persist(j)
        except Exception as exc:
            with self._lock:
                j = self._jobs.get(job_id)
                if not j:
                    return
                j.status = JobStatus.FAILED
                j.error = str(exc)
                j.updated_at = datetime.now(timezone.utc)
                self._persist(j)
                snapshot = json.loads(j.model_dump_json())
            self._append_local_log(job_id, f"ERROR: {exc}")
            self._publish(job_id, SSEEvent(type="failed", job_id=job_id, payload={"error": str(exc), "job": snapshot}))

    # ---------------------- Fast CPU-Only GCP Stages (Stage 2 Director / Stage 3 Voice) ----------------------
    async def _execute_gcp_cpu_stages(self, job_id: str) -> None:
        """Runs 0-GPU Vertex AI stages (Director / Voice) directly on dubsync-web with instant turnaround."""
        assert self.firestore is not None and self.gcs is not None
        from app.worker import _process_one_job

        await asyncio.to_thread(_process_one_job, job_id, self.firestore, self.gcs, cold_start_s=0.0)
