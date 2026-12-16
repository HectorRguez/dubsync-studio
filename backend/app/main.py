"""FastAPI application for DubSync Studio v3 Serverless (GCP Cloud Run + Firebase Auth + Step Control)."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse, StreamingResponse

from app.config import Settings, get_settings
from app.gcp.billing import (
    StripeClient,
    build_custom_topup,
    get_topup_pack,
    pricing_model,
    quote_video,
    quote_with_balance,
    topup_packs,
    verify_webhook_signature,
)
from app.gcp.firebase_auth import AuthUser, FirebaseAuthVerifier, public_firebase_web_config
from app.jobs import JobManager
from app.schemas import (
    AuthConfigResponse,
    AuthUserResponse,
    BalanceTopUpRequest,
    BalanceVerifyRequest,
    CheckoutResponse,
    ConfigDefaultsResponse,
    CreateCloudJobRequest,
    HealthResponse,
    JobRecord,
    JobStatus,
    LanguageOption,
    PipelineOptions,
    PricingModelInfo,
    QuoteRequest,
    QuoteResponse,
    RunStagesRequest,
    SignUploadRequest,
    SignUploadResponse,
    StackComponentInfo,
    StageName,
    SubtitleDefaults,
    TopUpPackInfo,
    UpdatePlanRequest,
    VoicePreviewRequest,
)

RANGE_HEADER_RE = re.compile(r"bytes=(\d*)-(\d*)")
STREAM_CHUNK_BYTES = 1024 * 256

SUPPORTED_LANGUAGES: list[LanguageOption] = [
    LanguageOption(
        code="es",
        label="Spanish",
        accents=[
            "Spain (Castilian Madrid)",
            "Mexico (CDMX)",
            "Colombia (Bogotá)",
            "Argentina (Rioplatense)",
            "Latin America (Neutral)",
        ],
    ),
    LanguageOption(
        code="en",
        label="English",
        accents=[
            "General American English",
            "British English (RP)",
            "Australian English",
            "Irish English",
        ],
    ),
    LanguageOption(
        code="fr",
        label="French",
        accents=["Metropolitan French (France)", "Quebec French (Canada)"],
    ),
    LanguageOption(
        code="de",
        label="German",
        accents=["Standard German (Germany)", "Austrian German"],
    ),
    LanguageOption(
        code="it",
        label="Italian",
        accents=["Standard Italian"],
    ),
    LanguageOption(
        code="pt",
        label="Portuguese",
        accents=["Brazilian Portuguese", "European Portuguese"],
    ),
    LanguageOption(
        code="ja",
        label="Japanese",
        accents=["Standard Tokyo Japanese"],
    ),
    LanguageOption(
        code="ko",
        label="Korean",
        accents=["Standard Seoul Korean"],
    ),
    LanguageOption(
        code="zh",
        label="Chinese (Mandarin)",
        accents=["Standard Mandarin"],
    ),
]

COMMERCIAL_SAFE_STACK: list[StackComponentInfo] = [
    StackComponentInfo(
        stage=StageName.STEMS,
        name="Prepare: 3-Pass Stems, Speech Denoise, 25fps Vision/ASD & Clean-Vocal ASR/Diarization",
        model="BS-RoFormer ep_317 + Crowd-RoFormer + Resemble-Enhance (MIT) + RetinaFace-R34 (MIT) + OC-SORT (MIT) + Light-ASD (MIT) + Whisper-large-v3-turbo (MIT) + SpeechBrain ECAPA (Apache 2.0)",
        license="MIT / Apache 2.0",
        description="Single GPU RPC: 3-pass audio separation + 10 Hz vocal loudness envelope + 25 fps RetinaFace-R34/OC-SORT/Light-ASD + clean-vocal Whisper ASR + audio-visual ECAPA/F0 diarization.",
    ),
    StackComponentInfo(
        stage=StageName.DIRECTOR,
        name="Direct: 100% Open-Weight Multimodal Translation & Casting",
        model="Qwen/Qwen4-35B-A3B-FP8 (Apache 2.0) + MIT syllables.py",
        license="Apache 2.0 / MIT",
        description="Zero Google Cloud / Vertex AI: 1 fps visual context + Whisper/ECAPA/prosody + deterministic MIT syllable-budget verify-and-repair, speaker visuals, delivery_style & vocal tags.",
    ),
    StackComponentInfo(
        stage=StageName.VOICE,
        name="Voice: Stock Fish Drama 3 Anchors + OpenVoice v2 + Fish Audio Drama 3 (44.1 kHz)",
        model="Fish Audio Drama 3 (Community v1.0) + OpenVoice v2 (MIT) + 10 Hz Vocal-Envelope Matching",
        license="Fish Audio Community v1.0 / MIT",
        description="Zero-ref target-language base anchors -> OpenVoice v2 timbre adaptation (with YIN F0 pitch guard) -> Fish Audio Drama 3 44.1 kHz target->target synthesis, Qwen4 feedback & -16 LUFS mastering.",
    ),
    StackComponentInfo(
        stage=StageName.LIPSYNC,
        name="Route & Render: ASD-First Routing + Qwen4 Vision Tiebreak + TBDub V1.1",
        model="Light-ASD (MIT) + Qwen4-35B-A3B Vision tiebreak (Apache 2.0) + Alibaba TBDub V1.1 FP8+SageAttention + Wan2.2_VAE + V3_CRISP",
        license="Apache 2.0 / MIT",
        description="ASD-first shot routing (hi-res 640x360 Qwen4 Vision tiebreak only on ambiguous shots) + TBDub V1.1 Teacher lip-sync with 5-frame cut pre-roll.",
    ),
]


def _detect_gpu(settings: Settings) -> tuple[bool, str | None]:
    del settings
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            res = subprocess.run(
                [nvidia_smi, "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                return True, res.stdout.strip().splitlines()[0].strip()
        except Exception:
            pass
    return False, None


def _iter_file_range(path: Path, start: int, end: int) -> Any:
    with path.open("rb") as fh:
        fh.seek(start)
        remaining = end - start + 1
        while remaining > 0:
            chunk = fh.read(min(STREAM_CHUNK_BYTES, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk


def create_app(
    settings: Settings | None = None,
    *,
    auth_verifier: FirebaseAuthVerifier | None = None,
    stripe_client: StripeClient | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    manager = JobManager(cfg)
    verifier = auth_verifier or FirebaseAuthVerifier(project_id=cfg.google_cloud_project or None)
    stripe = stripe_client or StripeClient()

    app = FastAPI(
        title="DubSync Studio Serverless API",
        version="3.2.0",
        description=(
            "Single Commercial-Safe 4-Stage Zero-PyTorch C++20/CUDA Serverless Dubbing Studio "
            "(BS-RoFormer + Whisper/ECAPA -> Qwen4-35B-A3B -> OpenVoice v2 + Fish Drama 3 -> Alibaba TBDub V1.1)"
        ),
    )
    app.state.settings = cfg
    app.state.job_manager = manager
    app.state.auth_verifier = verifier
    app.state.stripe = stripe

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list or ["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Content-Range", "Accept-Ranges", "Content-Length"],
    )

    async def require_user(request: Request) -> AuthUser:
        if not cfg.auth_required:
            return AuthUser(uid="local-dev", email="local@dubsync.dev", name="Local Developer")

        header = request.headers.get("authorization", "").strip()
        token = ""
        if header.lower().startswith("bearer "):
            token = header[7:].strip()
        elif request.query_params.get("token"):
            token = request.query_params["token"].strip()

        if not token:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required. Sign in with an authorized Firebase account.",
            )
        try:
            user = verifier.verify_id_token(token)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=f"Invalid or expired Firebase ID token: {exc}",
            ) from exc

        allowed = cfg.allowed_email_set
        if allowed and user.email.lower() not in allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Access restricted: '{user.email}' is not on the private allowlist.",
            )
        return user

    @app.get("/api/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        cuda_ok, gpu_name = _detect_gpu(cfg)
        return HealthResponse(
            status="ok",
            storage_backend=cfg.storage_backend,
            auth_required=cfg.auth_required,
            mock_pipeline=cfg.mock_pipeline,
            cuda_available=cuda_ok,
            gpu_name=gpu_name,
            ffmpeg_available=shutil.which(cfg.ffmpeg_bin) is not None,
            cpp_engines=cfg.cpp_engine_readiness(),
            venvs=cfg.venv_readiness(),
        )

    @app.get("/api/auth/config", response_model=AuthConfigResponse)
    async def auth_config() -> AuthConfigResponse:
        return AuthConfigResponse(
            auth_required=cfg.auth_required,
            storage_backend=cfg.storage_backend,
            billing_enabled=cfg.is_billing_enabled,
            firebase=public_firebase_web_config(),
        )

    @app.get("/api/auth/me", response_model=AuthUserResponse)
    async def auth_me(user: AuthUser = Depends(require_user)) -> AuthUserResponse:
        bal_cents, bonus_granted = manager.resolve_user_balance(
            user.uid, email=user.email, name=user.name
        )
        pm = PricingModelInfo.model_validate(pricing_model())
        packs = [TopUpPackInfo.model_validate(p) for p in topup_packs()]
        return AuthUserResponse(
            uid=user.uid,
            email=user.email,
            name=user.name,
            picture=user.picture,
            allowed=True,
            balance_cents=bal_cents,
            currency=pm.currency,
            welcome_bonus_granted=bonus_granted,
            billing_enabled=cfg.is_billing_enabled,
            stripe_enabled=stripe.configured(),
            pricing=pm,
            topup_packs=packs,
        )

    @app.get("/api/config/defaults", response_model=ConfigDefaultsResponse)
    async def config_defaults(_user: AuthUser = Depends(require_user)) -> ConfigDefaultsResponse:
        default_opts = PipelineOptions(
            target_lufs=cfg.audio_target_lufs,
            enable_subtitles=cfg.enable_subtitles_default,
            burn_subtitles=cfg.burn_subtitles_default,
        )
        pm = PricingModelInfo.model_validate(pricing_model())
        packs = [TopUpPackInfo.model_validate(p) for p in topup_packs()]
        return ConfigDefaultsResponse(
            languages=SUPPORTED_LANGUAGES,
            stack=COMMERCIAL_SAFE_STACK,
            subtitles=SubtitleDefaults(
                enable_subtitles=cfg.enable_subtitles_default,
                burn_subtitles=cfg.burn_subtitles_default,
            ),
            default_options=default_opts,
            mock_pipeline=cfg.mock_pipeline,
            storage_backend=cfg.storage_backend,
            billing_enabled=cfg.is_billing_enabled,
            stripe_enabled=stripe.configured(),
            pricing=pm,
            topup_packs=packs,
        )

    def _request_origin(request: Request) -> str:
        origin = request.headers.get("origin", "").strip().rstrip("/")
        if origin.startswith(("http://", "https://")):
            return origin
        proto = request.headers.get("x-forwarded-proto") or request.url.scheme or "https"
        host = request.headers.get("x-forwarded-host") or request.headers.get("host") or "dubsync-studio-hector.web.app"
        return f"{proto}://{host}"

    @app.post("/api/quote", response_model=QuoteResponse)
    async def quote_video_fee(
        body: QuoteRequest,
        user: AuthUser = Depends(require_user),
    ) -> QuoteResponse:
        q = quote_video(body.duration_s)
        bal_cents, _ = manager.resolve_user_balance(user.uid, email=user.email, name=user.name)
        bal = quote_with_balance(q["balance_price_cents"], bal_cents)
        return QuoteResponse(
            **q,
            balance_cents=bal_cents,
            balance_to_apply_cents=bal["balance_applied_cents"],
            missing_cents=bal["missing_cents"],
            has_enough_balance=bal["has_enough_balance"],
        )

    @app.post("/api/balance/checkout")
    async def create_balance_checkout(
        body: BalanceTopUpRequest,
        request: Request,
        user: AuthUser = Depends(require_user),
    ) -> dict[str, Any]:
        if body.pack_id:
            pack = get_topup_pack(body.pack_id.strip())
            if not pack:
                raise HTTPException(status_code=400, detail="Invalid top-up pack.")
        elif body.amount_cents is not None:
            try:
                pack = build_custom_topup(int(body.amount_cents))
            except (TypeError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        else:
            raise HTTPException(status_code=400, detail="Choose a pack or custom amount (€5–€100).")
        if not stripe.configured():
            raise HTTPException(
                status_code=503,
                detail="Stripe Checkout is not configured yet on this private deployment. Run deploy/configure-stripe.py with your Stripe key.",
            )
        origin = _request_origin(request)
        session = await asyncio.to_thread(
            stripe.create_topup_checkout_session,
            user_id=user.uid,
            user_email=user.email,
            pack=pack,
            success_url=f"{origin}/?balance_added=1&session_id={{CHECKOUT_SESSION_ID}}",
            cancel_url=f"{origin}/?balance_cancelled=1",
        )
        return {"checkout_url": session["url"]}

    @app.post("/api/balance/verify")
    async def verify_balance_checkout(
        body: BalanceVerifyRequest,
        user: AuthUser = Depends(require_user),
    ) -> dict[str, Any]:
        bal_cents, _ = manager.resolve_user_balance(user.uid, email=user.email, name=user.name)
        if not stripe.configured():
            return {"credited": False, "balance_cents": bal_cents}
        sess = await asyncio.to_thread(stripe.retrieve_checkout_session, body.session_id.strip())
        meta = sess.get("metadata") or {}
        if (
            sess.get("payment_status") == "paid"
            and meta.get("kind") == "topup"
            and meta.get("user_id") == user.uid
        ):
            pack = get_topup_pack(str(meta.get("pack_id") or ""))
            amount_cents = int(pack["amount_cents"]) if pack else int(meta.get("amount_cents") or sess.get("amount_total") or 0)
            if amount_cents > 0:
                added, new_bal = manager.add_user_balance(
                    user.uid, amount_cents, dedupe_id=f"stripe_session:{body.session_id.strip()}"
                )
                return {"credited": True, "newly_added": added, "balance_cents": new_bal}
        return {"credited": False, "balance_cents": bal_cents}

    @app.post("/api/stripe/webhook")
    async def stripe_webhook(request: Request) -> dict[str, Any]:
        payload = await request.body()
        sig = request.headers.get("stripe-signature", "")
        try:
            event = verify_webhook_signature(payload, sig, stripe.webhook_secret)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not manager.record_webhook_event(event["id"], event["type"]):
            return {"ok": True, "duplicate": True}
        if event["type"] == "checkout.session.completed":
            sess = (event.get("data") or {}).get("object") or {}
            if sess.get("payment_status") == "paid":
                meta = sess.get("metadata") or {}
                sess_id = str(sess.get("id") or "")
                if meta.get("kind") == "topup":
                    uid = str(meta.get("user_id") or sess.get("client_reference_id") or "").strip()
                    pack = get_topup_pack(str(meta.get("pack_id") or ""))
                    amount_cents = int(pack["amount_cents"]) if pack else int(meta.get("amount_cents") or sess.get("amount_total") or 0)
                    if uid and amount_cents > 0 and sess_id:
                        manager.add_user_balance(uid, amount_cents, dedupe_id=f"stripe_session:{sess_id}")
                elif meta.get("kind") == "dubbing_job":
                    jid = str(meta.get("job_id") or sess.get("client_reference_id") or "").strip()
                    uid = str(meta.get("user_id") or "").strip()
                    bal_applied = int(meta.get("balance_applied_cents") or 0)
                    if jid:
                        manager.mark_job_paid_from_stripe(
                            jid, session_id=sess_id, balance_to_deduct_cents=bal_applied, uid=uid
                        )
        return {"ok": True}

    @app.post("/api/uploads/sign", response_model=SignUploadResponse)
    async def sign_upload(
        body: SignUploadRequest,
        user: AuthUser = Depends(require_user),
    ) -> SignUploadResponse:
        try:
            return manager.sign_upload(
                filename=body.filename,
                content_type=body.content_type,
                owner_uid=user.uid,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    @app.post("/api/jobs/cloud", response_model=JobRecord, status_code=status.HTTP_201_CREATED)
    async def create_cloud_job(
        body: CreateCloudJobRequest,
        user: AuthUser = Depends(require_user),
    ) -> JobRecord:
        try:
            job = manager.create_job(
                filename=body.filename,
                gcs_object=body.gcs_object,
                duration_s=body.duration_s,
                options=body.options,
                owner_uid=user.uid,
                owner_email=user.email,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        if job.status == JobStatus.QUEUED:
            manager.start_job(job.id)
        return manager.get_job(job.id) or job

    @app.post("/api/jobs", response_model=JobRecord, status_code=status.HTTP_201_CREATED)
    async def create_job(
        file: UploadFile = File(...),
        options: str = Form(default="{}"),
        duration_s: float | None = Form(default=None),
        user: AuthUser = Depends(require_user),
    ) -> JobRecord:
        try:
            raw_opts = json.loads(options) if options else {}
            parsed_options = PipelineOptions.model_validate(raw_opts)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid options JSON: {exc}") from exc

        payload_bytes = await file.read()
        if not payload_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded video file is empty.",
            )

        job = manager.create_job(
            filename=file.filename or "source.mp4",
            source_bytes=payload_bytes,
            duration_s=duration_s,
            options=parsed_options,
            owner_uid=user.uid,
            owner_email=user.email,
        )
        if job.status == JobStatus.QUEUED:
            manager.start_job(job.id)
        return manager.get_job(job.id) or job

    @app.post("/api/jobs/{job_id}/checkout", response_model=CheckoutResponse)
    async def checkout_job(
        job_id: str,
        user: AuthUser = Depends(require_user),
    ) -> CheckoutResponse:
        job = manager.get_job(job_id)
        if not job:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
        bal_cents, _ = manager.resolve_user_balance(user.uid, email=user.email, name=user.name)
        if job.paid:
            return CheckoutResponse(
                paid=True,
                paid_with_balance=True,
                already_paid=True,
                balance_cents=bal_cents,
                job=job,
            )
        if job.status != JobStatus.AWAITING_PAYMENT:
            raise HTTPException(status_code=409, detail="This job is not awaiting payment.")

        cost = max(1, int(job.price_cents or quote_video(job.duration_s or 60.0)["price_cents"]))
        bal = quote_with_balance(cost, bal_cents)
        if not bal["has_enough_balance"]:
            raise HTTPException(
                status_code=status.HTTP_402_PAYMENT_REQUIRED,
                detail=f"Insufficient balance (€{bal_cents / 100:.2f} available, €{cost / 100:.2f} required). Add balance (€5 min) to continue.",
            )

        ok, new_bal, updated = manager.pay_job_with_balance(user.uid, job_id)
        if not ok:
            raise HTTPException(
                status_code=status.HTTP_402_PAYMENT_REQUIRED,
                detail="Insufficient balance. Add balance (€5 min) to continue.",
            )
        return CheckoutResponse(
            paid=True,
            paid_with_balance=True,
            already_paid=False,
            balance_cents=new_bal,
            job=updated,
        )

    @app.post("/api/jobs/{job_id}/voice-preview", response_model=JobRecord)
    async def regenerate_voice_preview(
        job_id: str,
        body: VoicePreviewRequest,
        _user: AuthUser = Depends(require_user),
    ) -> JobRecord:
        try:
            updated = await asyncio.to_thread(
                manager.generate_voice_preview,
                job_id,
                speaker_id=body.speaker_id,
                casting_prompt=body.casting_prompt,
                sample_text=body.sample_text,
                accent=body.accent,
                accent_style_prompt=body.accent_style_prompt,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=status.HTTP_402_PAYMENT_REQUIRED, detail=str(exc)) from exc
        except RuntimeError as exc:
            msg = str(exc)
            code = (
                status.HTTP_503_SERVICE_UNAVAILABLE
                if msg.startswith("Vertex AI")
                else status.HTTP_409_CONFLICT
            )
            raise HTTPException(status_code=code, detail=msg) from exc
        if updated is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
        return updated

    @app.get("/api/jobs", response_model=list[JobRecord])
    async def list_jobs(user: AuthUser = Depends(require_user)) -> list[JobRecord]:
        return manager.list_jobs(owner_uid=user.uid if cfg.auth_required else None)

    @app.get("/api/jobs/{job_id}", response_model=JobRecord)
    async def get_job(job_id: str, _user: AuthUser = Depends(require_user)) -> JobRecord:
        job = manager.get_job(job_id)
        if not job:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
        return job

    @app.patch("/api/jobs/{job_id}/plan", response_model=JobRecord)
    async def update_job_plan(
        job_id: str,
        body: UpdatePlanRequest,
        _user: AuthUser = Depends(require_user),
    ) -> JobRecord:
        try:
            updated = manager.update_plan(
                job_id,
                segments=body.segments,
                speaker_casting=body.speaker_casting,
                options=body.options,
                voice_approved=body.voice_approved,
                script_approved=body.script_approved,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        if updated is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
        return updated

    @app.post("/api/jobs/{job_id}/run", response_model=JobRecord)
    async def run_job_stages(
        job_id: str,
        body: RunStagesRequest,
        _user: AuthUser = Depends(require_user),
    ) -> JobRecord:
        try:
            updated = manager.run_stages(
                job_id,
                start_from_stage=body.start_from_stage,
                stop_after_stage=body.stop_after_stage,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=status.HTTP_402_PAYMENT_REQUIRED, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        if updated is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
        return updated

    @app.post("/api/jobs/{job_id}/cancel", response_model=JobRecord)
    async def cancel_job(job_id: str, _user: AuthUser = Depends(require_user)) -> JobRecord:
        updated = manager.cancel_job(job_id)
        if updated is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
        return updated

    @app.get("/api/jobs/{job_id}/events")
    async def stream_job_events(
        job_id: str,
        _user: AuthUser = Depends(require_user),
    ) -> StreamingResponse:
        if manager.get_job(job_id) is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")

        async def event_generator() -> AsyncIterator[str]:
            async for event in manager.subscribe(job_id):
                yield f"event: {event.type}\ndata: {event.model_dump_json()}\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/jobs/{job_id}/artifacts/{artifact_name}")
    async def get_artifact(
        job_id: str,
        artifact_name: str,
        request: Request,
        _user: AuthUser = Depends(require_user),
    ):
        if cfg.storage_backend == "gcp":
            signed = manager.get_artifact_signed_url(job_id, artifact_name)
            if not signed:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Artifact not found")
            return RedirectResponse(url=signed, status_code=status.HTTP_307_TEMPORARY_REDIRECT)

        found = manager.get_artifact_path(job_id, artifact_name)
        if not found:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Artifact not found")
        file_path, media_type = found
        file_size = file_path.stat().st_size

        range_header = request.headers.get("range")
        if not range_header:
            return FileResponse(
                path=file_path,
                media_type=media_type,
                filename=artifact_name,
                headers={"Accept-Ranges": "bytes"},
            )

        match = RANGE_HEADER_RE.match(range_header.strip())
        if not match:
            raise HTTPException(status_code=status.HTTP_416_REQUESTED_RANGE_NOT_SATISFIABLE)

        start_s, end_s = match.groups()
        if start_s == "" and end_s == "":
            raise HTTPException(status_code=status.HTTP_416_REQUESTED_RANGE_NOT_SATISFIABLE)

        if start_s == "":
            suffix = int(end_s)
            start = max(0, file_size - suffix)
            end = file_size - 1
        else:
            start = int(start_s)
            end = int(end_s) if end_s else file_size - 1

        if start >= file_size or end < start:
            raise HTTPException(
                status_code=status.HTTP_416_REQUESTED_RANGE_NOT_SATISFIABLE,
                headers={"Content-Range": f"bytes */{file_size}"},
            )
        end = min(end, file_size - 1)
        content_length = end - start + 1

        return StreamingResponse(
            _iter_file_range(file_path, start, end),
            status_code=status.HTTP_206_PARTIAL_CONTENT,
            media_type=media_type,
            headers={
                "Content-Range": f"bytes {start}-{end}/{file_size}",
                "Accept-Ranges": "bytes",
                "Content-Length": str(content_length),
            },
        )

    @app.delete("/api/jobs/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
    async def delete_job(job_id: str, _user: AuthUser = Depends(require_user)) -> None:
        if not manager.delete_job(job_id):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")

    return app


app = create_app()
