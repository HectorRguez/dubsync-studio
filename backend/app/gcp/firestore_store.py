"""Cloud Run Jobs v2 dispatcher & Firestore persistent job store for DubSync Studio."""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any

from app.gcp.gpu_queue import ACTIVE_STATUSES, claim_next_gpu_job, plan_gpu_queue
from app.pipeline.vertex_auth import resolve_gcp_access_token
from app.schemas import JobRecord, JobStatus

log = logging.getLogger("dubsync.firestore")


def trigger_cloud_run_gpu_job(
    *,
    project_id: str,
    region: str,
    job_name: str,
    job_id: str | None = None,
) -> str:
    """Trigger one Cloud Run L4 GPU Job execution via Cloud Run v2 REST API."""
    token = resolve_gcp_access_token()
    url = (
        f"https://run.googleapis.com/v2/projects/{project_id}"
        f"/locations/{region}/jobs/{job_name}:run"
    )
    body: dict[str, Any] = {}
    if job_id:
        body["overrides"] = {
            "containerOverrides": [
                {
                    "env": [{"name": "DUBSYNC_TARGET_JOB_ID", "value": job_id}],
                }
            ]
        }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            # Long-running operation metadata carries the execution name
            meta = payload.get("metadata") or {}
            return str(meta.get("name") or payload.get("name") or "")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:600]
        raise RuntimeError(f"Cloud Run Jobs trigger failed ({exc.code}): {detail}") from exc


class FirestoreJobStore:
    """Stores DubSync Studio JobRecords in Firestore with atomic L4 GPU queue claiming."""

    def __init__(self, project_id: str, collection_name: str = "dubsync_jobs") -> None:
        from google.cloud import firestore

        self.project_id = project_id
        self.collection_name = collection_name
        self.db = firestore.Client(project=project_id or None)
        self.col = self.db.collection(collection_name)

    def _serialize(self, job: JobRecord, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        doc = json.loads(job.model_dump_json())
        doc["created_ts"] = job.created_at.timestamp()
        doc["updated_ts"] = job.updated_at.timestamp()
        if extra:
            doc.update(extra)
        return doc

    def _deserialize(self, doc: dict[str, Any]) -> JobRecord:
        return JobRecord.model_validate(doc)

    def save_job(self, job: JobRecord, extra: dict[str, Any] | None = None) -> None:
        self.col.document(job.id).set(self._serialize(job, extra=extra), merge=True)

    def update_fields(self, job_id: str, patch: dict[str, Any]) -> None:
        patch["updated_at"] = datetime.now(timezone.utc).isoformat()
        patch["updated_ts"] = time.time()
        self.col.document(job_id).set(patch, merge=True)

    def get_raw(self, job_id: str) -> dict[str, Any] | None:
        snap = self.col.document(job_id).get()
        return snap.to_dict() if snap.exists else None

    def get_job(self, job_id: str) -> JobRecord | None:
        raw = self.get_raw(job_id)
        if not raw:
            return None
        return self._deserialize(raw)

    def list_jobs(self, *, owner_uid: str | None = None, limit: int = 50) -> list[JobRecord]:
        from google.cloud import firestore

        query = self.col.order_by("created_ts", direction=firestore.Query.DESCENDING).limit(limit)
        docs = [snap.to_dict() for snap in query.stream()]
        active_docs = [d for d in docs if d.get("status") in ACTIVE_STATUSES]
        qplan = plan_gpu_queue(active_docs)
        qstates = qplan["states"]

        results: list[JobRecord] = []
        for d in docs:
            if owner_uid and d.get("owner_uid") and d.get("owner_uid") != owner_uid:
                continue
            qs = qstates.get(str(d.get("id") or ""))
            if qs:
                d["queue_state"] = qs["queue"]
                d["queue_position"] = qs["position"]
            results.append(self._deserialize(d))
        return results

    def delete_job(self, job_id: str) -> bool:
        doc_ref = self.col.document(job_id)
        if not doc_ref.get().exists:
            return False
        doc_ref.delete()
        return True

    def claim_next(self, *, execution_name: str = "") -> dict[str, Any] | None:
        return claim_next_gpu_job(
            self.db,
            collection_name=self.collection_name,
            execution_name=execution_name,
        )

    def is_cancelled(self, job_id: str) -> bool:
        raw = self.get_raw(job_id)
        if not raw:
            return True
        return raw.get("status") in (JobStatus.CANCELLED.value, "cancelling")
