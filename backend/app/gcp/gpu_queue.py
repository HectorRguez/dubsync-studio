"""Atomic Firestore L4 GPU job queue (zero double-claim, warm worker draining)."""

from __future__ import annotations

import os
import time
from typing import Any

ACTIVE_STATUSES = ("queued", "running", "cancelling")
WORKING_STATUSES = ("running", "cancelling")


def max_gpus() -> int:
    return max(1, int(os.environ.get("DUBSYNC_MAX_GPUS", "2")))


def max_gpus_per_user() -> int:
    return max(1, int(os.environ.get("DUBSYNC_MAX_GPUS_PER_USER", "1")))


def holds_gpu(job: dict[str, Any]) -> bool:
    status = job.get("status")
    if status in WORKING_STATUSES:
        return True
    if status != "queued":
        return False
    return bool(job.get("dispatched_at"))


def _turn_key(job: dict[str, Any]) -> tuple[float, str]:
    return float(job.get("queued_at") or job.get("created_ts") or 0.0), str(job.get("id") or "")


def plan_gpu_queue(
    jobs: list[dict[str, Any]],
    *,
    limit: int | None = None,
    per_user: int | None = None,
) -> dict[str, Any]:
    """Compute which queued job gets the next L4 GPU slot and each queued job's queue status."""
    lim = max_gpus() if limit is None else limit
    pu = max_gpus_per_user() if per_user is None else per_user

    working = [j for j in jobs if holds_gpu(j)]
    held: dict[str, int] = {}
    for j in working:
        uid = str(j.get("owner_uid") or "")
        held[uid] = held.get(uid, 0) + 1

    states: dict[str, dict[str, Any]] = {
        str(j["id"]): {"queue": "starting", "position": None}
        for j in working
        if j.get("status") == "queued"
    }
    waiting = sorted(
        (j for j in jobs if j.get("status") == "queued" and not holds_gpu(j)),
        key=_turn_key,
    )
    line: list[dict[str, Any]] = []
    for j in waiting:
        uid = str(j.get("owner_uid") or "")
        if held.get(uid, 0) >= pu:
            states[str(j["id"])] = {"queue": "own", "position": None}
            continue
        held[uid] = held.get(uid, 0) + 1
        line.append(j)
        states[str(j["id"])] = {"queue": "line", "position": len(line)}

    free = lim - len(working)
    return {"next": line[0] if line and free > 0 else None, "states": states}


def claim_next_gpu_job(
    db,
    *,
    collection_name: str = "dubsync_jobs",
    limit: int | None = None,
    per_user: int | None = None,
    execution_name: str = "",
) -> dict[str, Any] | None:
    """Atomically claim the next waiting job in a Firestore transaction."""
    from google.cloud import firestore
    from google.cloud.firestore_v1.base_query import FieldFilter

    col = db.collection(collection_name)
    query = col.where(filter=FieldFilter("status", "in", list(ACTIVE_STATUSES)))

    @firestore.transactional
    def _txn(transaction):
        jobs = [snap.to_dict() for snap in query.stream(transaction=transaction)]
        chosen = plan_gpu_queue(jobs, limit=limit, per_user=per_user)["next"]
        if not chosen:
            return None
        now = time.time()
        patch: dict[str, Any] = {
            "dispatched_at": now,
            "updated_ts": now,
            "warm_claimed": bool(execution_name),
        }
        if execution_name:
            patch["execution_name"] = execution_name
        transaction.update(col.document(chosen["id"]), patch)
        return {**chosen, **patch}

    return _txn(db.transaction())
