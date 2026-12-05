"""FastAPI application for DubSync Studio."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse

from app.config import Settings, get_settings
from app.jobs import ALLOWED_ARTIFACTS, JobManager
from app.schemas import (
    ConfigDefaultsResponse,
    HealthResponse,
    JobRecord,
    LanguageOption,
    ModelOption,
    PipelineOptions,
    SubtitleDefaults,
    TranslatorOption,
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

STEM_MODELS: list[ModelOption] = [
    ModelOption(
        id="bs_roformer",
        label="BS-RoFormer (ep_317)",
        license="MIT",
        description=(
            "Default. +5.1 dB better Music+SFX preservation (18.2 dB BG / 29.3 dB Vocals SI-SNR) "
            "and 2x faster than Mel-Band RoFormer."
        ),
    ),
    ModelOption(
        id="mel_roformer",
        label="Mel-Band RoFormer (ep_3005)",
        license="MIT",
        description="Alternative vocal separator via audio-separator with ultra-clean room-tone stem.",
    ),
]

ASR_ENGINES: list[ModelOption] = [
    ModelOption(
        id="parakeet_qwen3_aligned",
        label="Parakeet-TDT-0.6B-v3 + Qwen3-ForcedAligner",
        license="CC-BY-4.0 / Apache 2.0",
        description="Fast ONNX transcription paired with exact word-level timestamps & >=0.35s pause clause splitting.",
    ),
    ModelOption(
        id="qwen3_asr_aligned",
        label="Qwen3-ASR-1.7B + Qwen3-ForcedAligner-0.6B",
        license="Apache 2.0",
        description="End-to-end multilingual Qwen3 ASR and forced alignment.",
    ),
    ModelOption(
        id="parakeet_onnx",
        label="NVIDIA Parakeet-TDT-0.6B-v3 (ONNX)",
        license="CC-BY-4.0",
        description="Lightweight CPU/GPU ONNX transcription with built-in token timestamps.",
    ),
]

TRANSLATOR_PRESETS: list[TranslatorOption] = [
    TranslatorOption(
        id="local_qwen3_4b",
        label="Qwen3-4B-Instruct (Apache 2.0, ~8.1GB)",
        model_id="Qwen/Qwen3-4B-Instruct-2507",
        params="4B",
        vram_gb="~8.1 GB FP16",
        license="Apache 2.0",
        description=(
            "Default. Best commercial-safe small local translator with strong regional dialect, "
            "idiom, and duration-budget control on any 12-16 GB GPU."
        ),
    ),
    TranslatorOption(
        id="local_qwen3_1_7b",
        label="Qwen3-1.7B (Apache 2.0, ~3.5GB)",
        model_id="Qwen/Qwen3-1.7B",
        params="1.7B",
        vram_gb="~3.5 GB FP16",
        license="Apache 2.0",
        description=(
            "Ultra-lightweight local translator running in non-thinking mode "
            "(enable_thinking=False) for tight VRAM budgets."
        ),
    ),
    TranslatorOption(
        id="local_hy_mt_1_8b",
        label="HY-MT1.5-1.8B (MT Specialist)",
        model_id="tencent/HY-MT1.5-1.8B",
        params="1.8B",
        vram_gb="~3.8 GB FP16",
        license="Tencent HY Community License",
        description=(
            "Dedicated 1.8B machine translation specialist. Licensed under Tencent HY Community "
            "License (non-Apache/MIT)."
        ),
    ),
    TranslatorOption(
        id="openai_compatible",
        label="OpenAI-Compatible API",
        model_id=None,
        params="Remote / Custom",
        vram_gb="0 GB local",
        license="External API",
        description="Use any OpenAI-compatible HTTP endpoint configured via LLM_BASE_URL / LLM_API_KEY in backend/.env.",
    ),
    TranslatorOption(
        id="segments_override",
        label="Manual JSON Override",
        model_id=None,
        params="Deterministic",
        vram_gb="0 GB local",
        license="MIT",
        description="Bypass LLM translation and use exact pre-timed clauses supplied in segments_override JSON.",
    ),
]

VOICE_STRATEGIES: list[ModelOption] = [
    ModelOption(
        id="bootstrap_cbvc_qwen3_icl",
        label="Zero-Accent-Bleed (VoiceDesign -> ChatterboxVC -> Qwen3 ICL)",
        license="Apache 2.0 / MIT",
        description=(
            "Default. 5s native anchor (VoiceDesign or custom dialect clip) -> MIT ChatterboxVC "
            "timbre conversion -> cached Apache 2.0 Qwen3-TTS-1.7B-Base ICL. Zero GPL-3.0."
        ),
    ),
    ModelOption(
        id="bootstrap_seedvc_qwen3_icl",
        label="Optional Seed-VC Bootstrap (VoiceDesign -> Seed-VC -> Qwen3 ICL)",
        license="GPL-3.0 (Isolated Subprocess)",
        description=(
            "Optional isolated GPL-3.0 Seed-VC subprocess for 5s timbre bootstrap -> cached "
            "Qwen3-TTS-1.7B-Base ICL."
        ),
    ),
    ModelOption(
        id="native_chatterboxvc",
        label="Native TTS + ChatterboxVC (Per-Clause)",
        license="MIT",
        description="Native VoiceDesign speech converted clause-by-clause via ChatterboxVC (with Perth guard).",
    ),
    ModelOption(
        id="qwen3_direct_icl",
        label="Qwen3-TTS Direct ICL",
        license="Apache 2.0",
        description="Direct cross-lingual ICL cloning from source vocals (fastest, mild accent carryover possible).",
    ),
]

LIPSYNC_ENGINES: list[ModelOption] = [
    ModelOption(
        id="latentsync_v16",
        label="LatentSync v1.6 (512x512)",
        license="Apache 2.0 / Open RAIL++-M",
        description=(
            "Default. 512x512 diffusion lip-sync driven by DRY dubbed vocals (no drum/SFX jitter), "
            "with cc>=7 FP16 T4 fix, VAE slicing, and 44.1kHz stereo full-mix remux."
        ),
    ),
    ModelOption(
        id="musetalk_v15",
        label="MuseTalk v1.5",
        license="MIT",
        description="Real-time lip-sync fallback driven by dry vocals + 44.1kHz stereo AAC full-mix remux.",
    ),
    ModelOption(
        id="none",
        label="Audio-Only Remux (Skip Lip-Sync)",
        license="MIT",
        description="Fast `-c:v copy` remux with mastered 44.1kHz stereo dubbed audio.",
    ),
]

FACE_SR_OPTIONS: list[ModelOption] = [
    ModelOption(id="none", label="None (Native 512x512)", license="Apache 2.0", description="Fastest, preserves LatentSync v1.6 output."),
    ModelOption(id="codeformer", label="CodeFormer Hook", license="S-Lab / Optional", description="Optional face-patch restoration hook."),
    ModelOption(id="gpen", label="GPEN Hook", license="Optional", description="Optional GPEN face enhancement hook."),
]


def _detect_gpu(settings: Settings) -> tuple[bool, str | None]:
    """Detect CUDA GPU via local torch if installed, else nvidia-smi, else isolated venv."""
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            return True, torch.cuda.get_device_name(0)
    except Exception:
        pass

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


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    manager = JobManager(cfg)

    app = FastAPI(
        title="DubSync Studio API",
        version="1.0.0",
        description="100% Apache 2.0 / MIT AI Video Dubbing & 512x512 Lip-Sync Studio",
    )
    app.state.settings = cfg
    app.state.job_manager = manager

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list or ["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Content-Range", "Accept-Ranges", "Content-Length"],
    )

    @app.get("/api/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        cuda_ok, gpu_name = _detect_gpu(cfg)
        return HealthResponse(
            status="ok",
            mock_pipeline=cfg.mock_pipeline,
            cuda_available=cuda_ok,
            gpu_name=gpu_name,
            ffmpeg_available=shutil.which(cfg.ffmpeg_bin) is not None,
            venvs=cfg.venv_readiness(),
        )

    @app.get("/api/config/defaults", response_model=ConfigDefaultsResponse)
    async def config_defaults() -> ConfigDefaultsResponse:
        default_opts = PipelineOptions.model_validate(
            {
                "stem_model": cfg.stem_default_model,
                "asr_engine": cfg.asr_default_engine,
                "pause_threshold_s": cfg.asr_pause_threshold_s,
                "translator": cfg.llm_provider,
                "voice_strategy": cfg.voice_default_strategy,
                "lipsync_engine": cfg.lipsync_default_engine,
                "inference_steps": cfg.lipsync_inference_steps,
                "guidance_scale": cfg.lipsync_guidance_scale,
                "face_sr": cfg.lipsync_face_sr,
                "target_lufs": cfg.audio_target_lufs,
                "enable_subtitles": cfg.enable_subtitles_default,
                "burn_subtitles": cfg.burn_subtitles_default,
            }
        )
        return ConfigDefaultsResponse(
            languages=SUPPORTED_LANGUAGES,
            stem_models=STEM_MODELS,
            asr_engines=ASR_ENGINES,
            translators=TRANSLATOR_PRESETS,
            voice_strategies=VOICE_STRATEGIES,
            lipsync_engines=LIPSYNC_ENGINES,
            face_sr_options=FACE_SR_OPTIONS,
            subtitles=SubtitleDefaults(
                enable_subtitles=cfg.enable_subtitles_default,
                burn_subtitles=cfg.burn_subtitles_default,
            ),
            default_options=default_opts,
            mock_pipeline=cfg.mock_pipeline,
        )

    @app.post("/api/jobs", response_model=JobRecord, status_code=status.HTTP_201_CREATED)
    async def create_job(
        file: UploadFile = File(...),
        options: str = Form(default="{}"),
        dialect_anchor: UploadFile | None = File(default=None),
    ) -> JobRecord:
        try:
            raw_opts = json.loads(options) if options else {}
            parsed_options = PipelineOptions.model_validate(raw_opts)
        except Exception as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid options JSON: {exc}",
            ) from exc

        payload_bytes = await file.read()
        if not payload_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded video file is empty.",
            )

        anchor_bytes = await dialect_anchor.read() if dialect_anchor is not None else None
        job = manager.create_job(
            filename=file.filename or "source.mp4",
            source_bytes=payload_bytes,
            options=parsed_options,
            dialect_anchor_bytes=anchor_bytes or None,
            dialect_anchor_filename=dialect_anchor.filename if dialect_anchor is not None else None,
        )
        manager.start_job(job.id)
        return job

    @app.get("/api/jobs", response_model=list[JobRecord])
    async def list_jobs() -> list[JobRecord]:
        return manager.list_jobs()

    @app.get("/api/jobs/{job_id}", response_model=JobRecord)
    async def get_job(job_id: str) -> JobRecord:
        job = manager.get_job(job_id)
        if not job:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
        return job

    @app.get("/api/jobs/{job_id}/events")
    async def stream_job_events(job_id: str) -> StreamingResponse:
        if manager.get_job(job_id) is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")

        async def event_generator() -> AsyncIterator[str]:
            async for event in manager.subscribe(job_id):
                yield f"event: {event.type}\ndata: {event.model_dump_json()}\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/jobs/{job_id}/artifacts/{name}")
    async def get_artifact(job_id: str, name: str, request: Request) -> Any:
        resolved = manager.get_artifact_path(job_id, name)
        if not resolved:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Artifact not found")

        path, media_type = resolved
        file_size = path.stat().st_size
        range_header = request.headers.get("range")

        if not range_header:
            return FileResponse(
                path=path,
                media_type=media_type,
                filename=name,
                headers={"Accept-Ranges": "bytes"},
            )

        match = RANGE_HEADER_RE.fullmatch(range_header.strip())
        if not match:
            raise HTTPException(
                status_code=status.HTTP_416_REQUESTED_RANGE_NOT_SATISFIABLE,
                detail="Malformed Range header",
            )

        start_str, end_str = match.groups()
        if start_str == "" and end_str == "":
            raise HTTPException(
                status_code=status.HTTP_416_REQUESTED_RANGE_NOT_SATISFIABLE,
                detail="Empty byte range",
            )

        if start_str == "":
            suffix_len = int(end_str)
            start = max(0, file_size - suffix_len)
            end = file_size - 1
        else:
            start = int(start_str)
            end = int(end_str) if end_str else file_size - 1

        if start >= file_size or end < start:
            raise HTTPException(
                status_code=status.HTTP_416_REQUESTED_RANGE_NOT_SATISFIABLE,
                headers={"Content-Range": f"bytes */{file_size}"},
                detail="Requested range not satisfiable",
            )

        end = min(end, file_size - 1)
        content_length = end - start + 1

        return StreamingResponse(
            _iter_file_range(path, start, end),
            status_code=status.HTTP_206_PARTIAL_CONTENT,
            media_type=media_type,
            headers={
                "Content-Range": f"bytes {start}-{end}/{file_size}",
                "Accept-Ranges": "bytes",
                "Content-Length": str(content_length),
                "Content-Disposition": f'inline; filename="{name}"',
            },
        )

    @app.delete("/api/jobs/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
    async def delete_job(job_id: str) -> None:
        if not manager.delete_job(job_id):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")

    return app


app = create_app()
