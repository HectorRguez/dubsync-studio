"""Tests for DubSync Studio v3 serverless controls: Firebase Auth allowlist, GPU queue, and step control."""

from __future__ import annotations

import time

from fastapi.testclient import TestClient

from app.config import Settings
from app.gcp.firebase_auth import AuthUser
from app.gcp.gpu_queue import plan_gpu_queue
from app.main import create_app


class _FakeAuthVerifier:
    def __init__(self, users: dict[str, AuthUser]) -> None:
        self._users = users

    def verify_id_token(self, id_token: str) -> AuthUser:
        if id_token not in self._users:
            raise ValueError("invalid token")
        return self._users[id_token]


def test_firebase_auth_private_allowlist(tmp_path) -> None:
    cfg = Settings(
        DUBSYNC_DATA_DIR=tmp_path / "jobs",
        DUBSYNC_CACHE_DIR=tmp_path / "cache",
        DUBSYNC_MOCK_PIPELINE=True,
        DUBSYNC_AUTH_REQUIRED=True,
        DUBSYNC_ALLOWED_EMAILS="hectorrodriguezrodriguez52@gmail.com",
    )
    verifier = _FakeAuthVerifier(
        {
            "good-token": AuthUser(uid="u-hector", email="hectorrodriguezrodriguez52@gmail.com", name="Hector"),
            "intruder-token": AuthUser(uid="u-other", email="someoneelse@example.com", name="Other"),
        }
    )
    app = create_app(cfg, auth_verifier=verifier)
    with TestClient(app) as client:
        # Public endpoints remain reachable without token
        assert client.get("/api/health").status_code == 200
        auth_cfg = client.get("/api/auth/config").json()
        assert auth_cfg["auth_required"] is True

        # Missing token -> 401
        assert client.get("/api/jobs").status_code == 401
        # Unauthorized email -> 403
        assert client.get("/api/jobs", headers={"Authorization": "Bearer intruder-token"}).status_code == 403
        # Allowed email -> 200
        me = client.get("/api/auth/me", headers={"Authorization": "Bearer good-token"})
        assert me.status_code == 200
        assert me.json()["email"] == "hectorrodriguezrodriguez52@gmail.com"
        assert client.get("/api/jobs", headers={"Authorization": "Bearer good-token"}).status_code == 200


def test_gpu_queue_planning_fairness_and_caps() -> None:
    jobs = [
        {"id": "j1", "owner_uid": "u1", "status": "running"},
        {"id": "j2", "owner_uid": "u1", "status": "queued", "queued_at": 100.0},
        {"id": "j3", "owner_uid": "u2", "status": "queued", "queued_at": 110.0},
        {"id": "j4", "owner_uid": "u3", "status": "queued", "queued_at": 120.0},
    ]
    res = plan_gpu_queue(jobs, limit=2, per_user=1)
    # u1 already holds 1 GPU -> j2 marked 'own', u2's j3 gets next GPU slot!
    assert res["next"]["id"] == "j3"
    assert res["states"]["j2"]["queue"] == "own"
    assert res["states"]["j3"] == {"queue": "line", "position": 1}
    assert res["states"]["j4"] == {"queue": "line", "position": 2}


def test_step_by_step_pause_edit_plan_and_resume(tmp_path) -> None:
    cfg = Settings(
        DUBSYNC_DATA_DIR=tmp_path / "jobs",
        DUBSYNC_CACHE_DIR=tmp_path / "cache",
        DUBSYNC_MOCK_PIPELINE=True,
    )
    app = create_app(cfg)
    with TestClient(app) as client:
        # 1. Start job pausing after Stage 2 Director for script/casting review
        resp = client.post(
            "/api/jobs",
            files={"file": ("clip.mp4", b"\x00\x00\x00\x18ftypmp42", "video/mp4")},
            data={"options": '{"source_lang":"en","target_lang":"es","stop_after_stage":"director"}'},
        )
        assert resp.status_code == 201
        job_id = resp.json()["id"]

        # Wait until paused in awaiting_review
        deadline = time.time() + 5.0
        state = None
        while time.time() < deadline:
            state = client.get(f"/api/jobs/{job_id}").json()
            if state["status"] == "awaiting_review":
                break
            time.sleep(0.05)
        assert state is not None and state["status"] == "awaiting_review"
        assert len(state["segments"]) >= 2
        assert "SPEAKER_00" in state["speaker_casting"]

        # 2. Edit translated text & voice casting via PATCH /plan
        edited_segs = state["segments"]
        edited_segs[0]["translated_text"] = "Hola mundo editado por el usuario."
        edited_casting = {"SPEAKER_00": "Deep studio Castilian male voice, warm and energetic."}
        patch_resp = client.patch(
            f"/api/jobs/{job_id}/plan",
            json={"segments": edited_segs, "speaker_casting": edited_casting},
        )
        assert patch_resp.status_code == 200
        assert patch_resp.json()["segments"][0]["translated_text"] == "Hola mundo editado por el usuario."
        assert patch_resp.json()["speaker_casting"]["SPEAKER_00"].startswith("Deep studio")

        # 3. Resume from Stage 3 Voice -> Stage 4 Lip-Sync
        run_resp = client.post(
            f"/api/jobs/{job_id}/run",
            json={"start_from_stage": "voice", "stop_after_stage": None},
        )
        assert run_resp.status_code == 200

        deadline = time.time() + 5.0
        final_state = None
        while time.time() < deadline:
            final_state = client.get(f"/api/jobs/{job_id}").json()
            if final_state["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)
        assert final_state is not None and final_state["status"] == "completed"
        assert final_state["segments"][0]["translated_text"] == "Hola mundo editado por el usuario."
        assert "final_dubbed.mp4" in final_state["artifacts"]


def test_per_minute_billing_voice_preview_and_approval_flow(tmp_path) -> None:
    import hashlib
    import hmac
    import json

    from app.gcp.billing import StripeClient, build_custom_topup, quote_video, verify_webhook_signature

    # 1. Verify audioepub-style per-minute ceiling quotes
    assert quote_video(16.6)["billed_minutes"] == 1
    assert quote_video(16.6)["price_cents"] == 100
    assert quote_video(61.0)["billed_minutes"] == 2
    assert quote_video(61.0)["price_cents"] == 200
    assert build_custom_topup(1500)["amount_cents"] == 1500

    # 2. Verify Stripe HMAC-SHA256 webhook signature helper
    secret = "whsec_test_12345"
    body = json.dumps({"id": "evt_1", "type": "checkout.session.completed", "data": {"object": {}}}).encode()
    ts = int(time.time())
    sig = hmac.new(secret.encode(), f"{ts}.".encode() + body, hashlib.sha256).hexdigest()
    parsed = verify_webhook_signature(body, f"t={ts},v1={sig}", secret, now=ts)
    assert parsed["id"] == "evt_1"

    # 3. Full guided billing flow: Upload -> Awaiting Payment -> Pay from Welcome Balance ->
    #    Step 1 Voice Audition & Regenerate -> Step 2 Approve Script -> Step 3 Full Dubbing!
    cfg = Settings(
        DUBSYNC_DATA_DIR=tmp_path / "jobs",
        DUBSYNC_CACHE_DIR=tmp_path / "cache",
        DUBSYNC_MOCK_PIPELINE=True,
        DUBSYNC_BILLING_ENABLED=True,
    )
    app = create_app(cfg, stripe_client=StripeClient(secret_key="", webhook_secret=secret))
    with TestClient(app) as client:
        me = client.get("/api/auth/me").json()
        assert me["balance_cents"] == 500  # €5.00 welcome bonus
        assert me["billing_enabled"] is True

        q = client.post("/api/quote", json={"duration_s": 95.0}).json()
        assert q["billed_minutes"] == 2
        assert q["price_cents"] == 200
        assert q["has_enough_balance"] is True

        # Upload a 95s video -> created in awaiting_payment (€2.00)
        resp = client.post(
            "/api/jobs",
            files={"file": ("interview.mp4", b"\x00\x00\x00\x18ftypmp42", "video/mp4")},
            data={
                "duration_s": "95.0",
                "options": '{"source_lang":"en","target_lang":"es","accent":"Spain (Castilian Madrid)","accent_style_prompt":"Warm Madrid podcast voice","stop_after_stage":"director"}',
            },
        )
        assert resp.status_code == 201
        job = resp.json()
        job_id = job["id"]
        assert job["status"] == "awaiting_payment"
        assert job["paid"] is False
        assert job["billed_minutes"] == 2
        assert job["price_cents"] == 200

        # Trying to run stages before paying is rejected with 402
        blocked = client.post(f"/api/jobs/{job_id}/run", json={"start_from_stage": "voice"})
        assert blocked.status_code == 402

        # Pay €2.00 from €5.00 welcome balance -> remaining €3.00 & starts Stages 1-2 + Voice Preview!
        paid_resp = client.post(f"/api/jobs/{job_id}/checkout")
        assert paid_resp.status_code == 200
        assert paid_resp.json()["paid"] is True
        assert paid_resp.json()["balance_cents"] == 300

        # Wait until paused in awaiting_review with playable voice previews!
        deadline = time.time() + 5.0
        state = None
        while time.time() < deadline:
            state = client.get(f"/api/jobs/{job_id}").json()
            if state["status"] == "awaiting_review":
                break
            time.sleep(0.05)
        assert state is not None and state["status"] == "awaiting_review"
        assert len(state["voice_previews"]) >= 1
        preview_art = state["voice_previews"][0]["artifact_name"]
        assert preview_art in state["artifacts"]
        assert client.get(f"/api/jobs/{job_id}/artifacts/{preview_art}").status_code == 200

        # Step 1: Regenerate voice preview with updated casting prompt & approve voice
        regen = client.post(
            f"/api/jobs/{job_id}/voice-preview",
            json={
                "speaker_id": "SPEAKER_00",
                "casting_prompt": "Warm baritone Madrid host, relaxed cadence.",
                "sample_text": "Hola, bienvenidos al estudio.",
            },
        )
        assert regen.status_code == 200
        assert regen.json()["voice_previews"][0]["sample_text"] == "Hola, bienvenidos al estudio."

        # Step 2: Approve voice + script via PATCH /plan
        approve = client.patch(
            f"/api/jobs/{job_id}/plan",
            json={"voice_approved": True, "script_approved": True},
        )
        assert approve.status_code == 200
        assert approve.json()["voice_approved"] is True
        assert approve.json()["script_approved"] is True

        # Step 3: Run Stage 3 Audio + Stage 4 Lip-Sync to completion
        run_resp = client.post(f"/api/jobs/{job_id}/run", json={"start_from_stage": "voice", "stop_after_stage": None})
        assert run_resp.status_code == 200
        deadline = time.time() + 5.0
        final = None
        while time.time() < deadline:
            final = client.get(f"/api/jobs/{job_id}").json()
            if final["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)
        assert final is not None and final["status"] == "completed"
        assert "final_dubbed.mp4" in final["artifacts"]
