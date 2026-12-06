"""Async job store, persistence, background execution, and SSE event pub/sub."""

from __future__ import annotations

import asyncio
import json
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncIterator

from app.config import Settings
from app.pipeline.runner import run_dubbing_pipeline
from app.schemas import (
    JobRecord,
    JobStatus,
    PipelineOptions,
    SpeechSegment,
    SSEEvent,
    StageName,
    StageStatus,
    initial_stages,
)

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
    StageName.ASR,
    StageName.TRANSLATE,
    StageName.VOICE,
    StageName.LIPSYNC,
]


class JobManager:
    """Manages job persistence on disk, background pipeline tasks, and SSE subscribers."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.settings.ensure_dirs()
        self._lock = threading.RLock()
        self._jobs: dict[str, JobRecord] = {}
        self._subscribers: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[SSEEvent]]]] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._load_existing_jobs()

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
                # Any previously running job interrupted by restart is marked failed cleanly
                if job.status in (JobStatus.QUEUED, JobStatus.RUNNING):
                    job.status = JobStatus.FAILED
                    job.error = "Interrupted by server restart"
                self._jobs[job.id] = job
            except Exception:
                continue

    def _persist(self, job: JobRecord) -> None:
        job_dir = self._job_dir(job.id)
        job_dir.mkdir(parents=True, exist_ok=True)
        meta_path = self._job_meta_path(job.id)
        tmp_path = meta_path.with_suffix(".json.tmp")
        tmp_path.write_text(job.model_dump_json(indent=2), encoding="utf-8")
        tmp_path.replace(meta_path)

    def _refresh_artifacts(self, job: JobRecord) -> None:
        job_dir = self._job_dir(job.id)
        artifacts: dict[str, str] = {}
        for name in ALLOWED_ARTIFACTS:
            if (job_dir / name).exists():
                artifacts[name] = f"/api/jobs/{job.id}/artifacts/{name}"
        job.artifacts = artifacts

    def _publish(self, job_id: str, event: SSEEvent) -> None:
        with self._lock:
            subs = list(self._subscribers.get(job_id, []))
        for loop, queue in subs:
            if not loop.is_closed():
                loop.call_soon_threadsafe(queue.put_nowait, event)

    def create_job(
        self,
        *,
        filename: str,
        source_bytes: bytes,
        options: PipelineOptions,
        dialect_anchor_bytes: bytes | None = None,
        dialect_anchor_filename: str | None = None,
    ) -> JobRecord:
        job_id = uuid.uuid4().hex[:12]
        job_dir = self._job_dir(job_id)
        job_dir.mkdir(parents=True, exist_ok=True)

        source_path = job_dir / "source.mp4"
        source_path.write_bytes(source_bytes)

        effective_options = options
        if dialect_anchor_bytes:
            suffix = Path(dialect_anchor_filename or "dialect_anchor.wav").suffix or ".wav"
            anchor_path = job_dir / f"dialect_anchor{suffix}"
            anchor_path.write_bytes(dialect_anchor_bytes)
            effective_options = options.model_copy(
                update={"dialect_anchor_path": str(anchor_path)}
            )

        job = JobRecord(
            id=job_id,
            filename=filename or "source.mp4",
            status=JobStatus.QUEUED,
            progress=0.0,
            mock_mode=self.settings.mock_pipeline,
            options=effective_options,
            stages=initial_stages(),
        )
        self._refresh_artifacts(job)

        with self._lock:
            self._jobs[job_id] = job
            self._persist(job)

        return job

    def start_job(self, job_id: str) -> None:
        """Schedule asynchronous pipeline execution on the active event loop."""
        task = asyncio.create_task(self._execute_job(job_id), name=f"dubsync-job-{job_id}")
        self._tasks[job_id] = task
        task.add_done_callback(lambda _t: self._tasks.pop(job_id, None))

    def list_jobs(self) -> list[JobRecord]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)

    def get_job(self, job_id: str) -> JobRecord | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.model_copy(deep=True) if job else None

    def get_artifact_path(self, job_id: str, artifact_name: str) -> tuple[Path, str] | None:
        if artifact_name not in ALLOWED_ARTIFACTS:
            return None
        path = self._job_dir(job_id) / artifact_name
        if not path.exists() or not path.is_file():
            return None
        return path, ALLOWED_ARTIFACTS[artifact_name]

    def delete_job(self, job_id: str) -> bool:
        with self._lock:
            if job_id not in self._jobs:
                return False
            task = self._tasks.pop(job_id, None)
            if task and not task.done():
                task.cancel()
            del self._jobs[job_id]
            self._subscribers.pop(job_id, None)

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
            # Always emit an initial snapshot immediately
            yield SSEEvent(
                type="snapshot",
                job_id=job_id,
                payload=json.loads(job.model_dump_json()),
            )
            if job.status in (JobStatus.COMPLETED, JobStatus.FAILED):
                return

            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield event
                    if event.type in ("completed", "failed"):
                        break
                except asyncio.TimeoutError:
                    current = self.get_job(job_id)
                    if current is None or current.status in (JobStatus.COMPLETED, JobStatus.FAILED):
                        break
                    yield SSEEvent(type="heartbeat", job_id=job_id, payload={})
        finally:
            with self._lock:
                subs = self._subscribers.get(job_id, [])
                self._subscribers[job_id] = [(l, q) for (l, q) in subs if q is not queue]

    def _compute_overall_progress(self, job: JobRecord) -> float:
        if not job.stages:
            return 0.0
        total = sum(s.progress for s in job.stages)
        return round(min(100.0, total / len(job.stages)), 1)

    def _update_stage(
        self,
        job_id: str,
        stage_name: StageName,
        status: StageStatus,
        progress: float,
        message: str,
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
                payload={
                    "stage": stage_name.value,
                    "status": status.value,
                    "progress": progress,
                    "message": message,
                    "job": snapshot,
                },
            ),
        )

    def _append_log(self, job_id: str, line: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
        entry = f"[{ts}] {line}"
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            job.logs.append(entry)
            if len(job.logs) > 250:
                job.logs = job.logs[-250:]
            job.updated_at = datetime.now(timezone.utc)

        self._publish(
            job_id,
            SSEEvent(type="log", job_id=job_id, payload={"line": entry}),
        )

    def _update_segments(self, job_id: str, segments: list[SpeechSegment]) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            job.segments = segments
            job.updated_at = datetime.now(timezone.utc)
            self._persist(job)

    async def _execute_job(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            job.status = JobStatus.RUNNING
            job.updated_at = datetime.now(timezone.utc)
            self._persist(job)
            options = job.options.model_copy(deep=True)
            job_dir = self._job_dir(job_id)
            source_video = job_dir / "source.mp4"

        try:
            await asyncio.to_thread(
                run_dubbing_pipeline,
                source_video,
                job_dir,
                options,
                self.settings,
                stage_cb=lambda s, st, p, m: self._update_stage(job_id, s, st, p, m),
                log_cb=lambda line: self._append_log(job_id, line),
                segments_cb=lambda segs: self._update_segments(job_id, segs),
            )

            with self._lock:
                job = self._jobs.get(job_id)
                if not job:
                    return
                job.status = JobStatus.COMPLETED
                job.progress = 100.0
                job.updated_at = datetime.now(timezone.utc)
                self._refresh_artifacts(job)
                self._persist(job)
                snapshot = json.loads(job.model_dump_json())

            self._publish(
                job_id,
                SSEEvent(type="completed", job_id=job_id, payload={"job": snapshot}),
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            err_msg = str(exc)
            self._append_log(job_id, f"ERROR: {err_msg}")
            with self._lock:
                job = self._jobs.get(job_id)
                if not job:
                    return
                job.status = JobStatus.FAILED
                job.error = err_msg
                job.updated_at = datetime.now(timezone.utc)
                self._refresh_artifacts(job)
                self._persist(job)
                snapshot = json.loads(job.model_dump_json())

            self._publish(
                job_id,
                SSEEvent(
                    type="failed",
                    job_id=job_id,
                    payload={"error": err_msg, "job": snapshot},
                ),
            )
