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
    """Stores DubSync Studio JobRecords & user EUR balances in Firestore with atomic transactions."""

    def __init__(
        self,
        project_id: str,
        collection_name: str = "dubsync_jobs",
        users_collection: str = "dubsync_users",
    ) -> None:
        from google.cloud import firestore

        self.project_id = project_id
        self.collection_name = collection_name
        self.users_collection = users_collection
        self.db = firestore.Client(project=project_id or None)
        self.col = self.db.collection(collection_name)
        self.users_col = self.db.collection(users_collection)
        self.grants_col = self.db.collection("dubsync_balance_grants")
        self.webhooks_col = self.db.collection("dubsync_stripe_events")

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

    # ---------------------- Users & Prepaid EUR Balance (audioepub-style) ----------------------
    def resolve_user(
        self,
        uid: str,
        *,
        email: str,
        name: str = "",
        welcome_bonus_cents: int = 500,
    ) -> tuple[dict[str, Any], bool]:
        """Return (user_doc, welcome_bonus_just_granted) with atomic one-time welcome credit."""
        from google.cloud import firestore

        user_ref = self.users_col.document(uid)
        snap = user_ref.get()
        now = time.time()
        if not snap.exists:
            doc = {
                "uid": uid,
                "email": email.strip().lower(),
                "name": name or (email.split("@")[0] if email else uid[:12]),
                "balance_cents": 0,
                "welcome_bonus_checked": False,
                "created_ts": now,
                "updated_ts": now,
            }
            user_ref.set(doc, merge=True)
        else:
            doc = snap.to_dict() or {}
            updates: dict[str, Any] = {}
            if email and doc.get("email") != email.strip().lower():
                updates["email"] = email.strip().lower()
            if name and not doc.get("name"):
                updates["name"] = name
            if "balance_cents" not in doc:
                updates["balance_cents"] = 0
            if "welcome_bonus_checked" not in doc:
                updates["welcome_bonus_checked"] = False
            if updates:
                updates["updated_ts"] = now
                user_ref.set(updates, merge=True)
                doc.update(updates)

        granted = False
        if doc.get("welcome_bonus_checked") is False and welcome_bonus_cents > 0:
            email_key = (email or uid).strip().lower().replace("/", "_")
            grant_ref = self.grants_col.document(f"welcome_email:{email_key}")

            @firestore.transactional
            def _grant_txn(transaction):
                u_snap = user_ref.get(transaction=transaction)
                g_snap = grant_ref.get(transaction=transaction)
                u_data = u_snap.to_dict() or {}
                cur = int(u_data.get("balance_cents") or 0)
                if u_data.get("welcome_bonus_checked") is not False or g_snap.exists:
                    transaction.set(user_ref, {"welcome_bonus_checked": True, "updated_ts": now}, merge=True)
                    return False, cur
                new_bal = cur + int(welcome_bonus_cents)
                transaction.set(
                    grant_ref,
                    {
                        "id": f"welcome_email:{email_key}",
                        "uid": uid,
                        "amount_cents": int(welcome_bonus_cents),
                        "reason": "welcome_bonus",
                        "created_ts": now,
                    },
                )
                transaction.set(
                    user_ref,
                    {
                        "balance_cents": new_bal,
                        "welcome_bonus_cents": int(welcome_bonus_cents),
                        "welcome_bonus_checked": True,
                        "updated_ts": now,
                    },
                    merge=True,
                )
                return True, new_bal

            granted, new_bal = _grant_txn(self.db.transaction())
            doc["balance_cents"] = new_bal
            doc["welcome_bonus_checked"] = True
        else:
            doc["balance_cents"] = int(doc.get("balance_cents") or 0)
        return doc, granted

    def get_user(self, uid: str) -> dict[str, Any] | None:
        snap = self.users_col.document(uid).get()
        return snap.to_dict() if snap.exists else None

    def add_user_balance(
        self,
        uid: str,
        amount_cents: int,
        *,
        dedupe_id: str,
        reason: str = "stripe_topup",
    ) -> tuple[bool, int]:
        from google.cloud import firestore

        add = max(0, int(amount_cents))
        user_ref = self.users_col.document(uid)
        grant_ref = self.grants_col.document(dedupe_id.replace("/", "_"))

        @firestore.transactional
        def _txn(transaction):
            g_snap = grant_ref.get(transaction=transaction)
            u_snap = user_ref.get(transaction=transaction)
            cur = int((u_snap.to_dict() or {}).get("balance_cents") or 0) if u_snap.exists else 0
            if g_snap.exists or add <= 0:
                return False, cur
            new_bal = cur + add
            now = time.time()
            transaction.set(
                grant_ref,
                {
                    "id": dedupe_id,
                    "uid": uid,
                    "amount_cents": add,
                    "reason": reason,
                    "created_ts": now,
                },
            )
            transaction.set(
                user_ref,
                {"uid": uid, "balance_cents": new_bal, "updated_ts": now},
                merge=True,
            )
            return True, new_bal

        return _txn(self.db.transaction())

    def consume_balance_and_queue_job(
        self,
        uid: str,
        job_id: str,
        amount_cents: int,
    ) -> tuple[bool, int]:
        """Atomically debit user balance and transition job from awaiting_payment -> queued."""
        from google.cloud import firestore

        cost = max(0, int(amount_cents))
        user_ref = self.users_col.document(uid)
        job_ref = self.col.document(job_id)

        @firestore.transactional
        def _txn(transaction):
            u_snap = user_ref.get(transaction=transaction)
            j_snap = job_ref.get(transaction=transaction)
            if not j_snap.exists:
                return False, 0
            j_data = j_snap.to_dict() or {}
            cur = int((u_snap.to_dict() or {}).get("balance_cents") or 0) if u_snap.exists else 0
            if j_data.get("paid"):
                return True, cur
            if j_data.get("status") != JobStatus.AWAITING_PAYMENT.value:
                return False, cur
            if cur < cost:
                return False, cur
            new_bal = cur - cost
            now = time.time()
            now_iso = datetime.now(timezone.utc).isoformat()
            transaction.set(user_ref, {"balance_cents": new_bal, "updated_ts": now}, merge=True)
            transaction.set(
                job_ref,
                {
                    "paid": True,
                    "balance_used_cents": cost,
                    "status": JobStatus.QUEUED.value,
                    "queued_at": now,
                    "dispatched_at": None,
                    "error": None,
                    "updated_at": now_iso,
                    "updated_ts": now,
                },
                merge=True,
            )
            return True, new_bal

        return _txn(self.db.transaction())

    def mark_job_paid_and_queued(
        self,
        job_id: str,
        *,
        session_id: str = "",
        balance_to_deduct_cents: int = 0,
        uid: str = "",
    ) -> tuple[bool, dict[str, Any] | None]:
        from google.cloud import firestore

        job_ref = self.col.document(job_id)
        user_ref = self.users_col.document(uid) if uid else None

        @firestore.transactional
        def _txn(transaction):
            j_snap = job_ref.get(transaction=transaction)
            if not j_snap.exists:
                return False, None
            j_data = j_snap.to_dict() or {}
            if j_data.get("paid"):
                return False, j_data
            deduct = max(0, int(balance_to_deduct_cents))
            actual_deducted = 0
            if user_ref is not None and deduct > 0:
                u_snap = user_ref.get(transaction=transaction)
                cur = int((u_snap.to_dict() or {}).get("balance_cents") or 0) if u_snap.exists else 0
                actual_deducted = min(cur, deduct)
                transaction.set(
                    user_ref,
                    {"balance_cents": cur - actual_deducted, "updated_ts": time.time()},
                    merge=True,
                )
            now = time.time()
            now_iso = datetime.now(timezone.utc).isoformat()
            patch = {
                "paid": True,
                "stripe_session_id": session_id or j_data.get("stripe_session_id", ""),
                "balance_used_cents": actual_deducted,
                "status": JobStatus.QUEUED.value,
                "queued_at": now,
                "dispatched_at": None,
                "error": None,
                "updated_at": now_iso,
                "updated_ts": now,
            }
            transaction.set(job_ref, patch, merge=True)
            j_data.update(patch)
            return True, j_data

        return _txn(self.db.transaction())

    def refund_job_balance(self, uid: str, job_id: str, amount_cents: int) -> tuple[bool, int]:
        if not uid or amount_cents <= 0:
            return False, 0
        return self.add_user_balance(
            uid,
            amount_cents,
            dedupe_id=f"refund_job:{job_id}",
            reason="job_failure_refund",
        )

    def record_webhook_event(self, event_id: str, event_type: str) -> bool:
        from google.cloud import firestore

        ref = self.webhooks_col.document(event_id.replace("/", "_"))

        @firestore.transactional
        def _txn(transaction):
            if ref.get(transaction=transaction).exists:
                return False
            transaction.set(ref, {"id": event_id, "type": event_type, "created_ts": time.time()})
            return True

        return _txn(self.db.transaction())
