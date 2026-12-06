"""FastAPI application for DubSync Studio (Single Commercial-Safe 5-Stage Stack)."""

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
from app.jobs import JobManager
from app.schemas import (
    ConfigDefaultsResponse,
    HealthResponse,
    JobRecord,
    LanguageOption,
    PipelineOptions,
    StackComponentInfo,
    StageName,
    SubtitleDefaults,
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
        name="Stem Separation",
        model="BS-RoFormer (ep_317)",
        license="MIT",
        description="+5.1 dB Music+SFX preservation (18.2 dB BG / 29.3 dB Vocals SI-SNR) & 2x faster.",
    ),
    StackComponentInfo(
        stage=StageName.ASR,
        name="ASR, Alignment & Faces",
        model="Qwen3-ASR-1.7B + ForcedAligner-0.6B + WavLM-SV + MediaPipe FaceMesh",
        license="Apache 2.0 / MIT",
        description="Word-level timestamps, >=0.35s pause splits, zero-token WavLM clustering & half-frame ROI face tracking.",
    ),
    StackComponentInfo(
        stage=StageName.TRANSLATE,
        name="Unified Multimodal Director",
        model="google/gemma-4-E4B-it (Video + Audio + Text)",
        license="Apache 2.0",
        description="Ungated BF16 (~16.5 GB): verifies [LEFT]/[RIGHT] speakers, casts VoiceDesign styles & translates duration-matched turns.",
    ),
    StackComponentInfo(
        stage=StageName.VOICE,
        name="Zero-Accent Voice Cloning",
        model="Qwen3-TTS-1.7B VoiceDesign -> ChatterboxVC (5s) -> Qwen3-TTS-1.7B Base ICL",
        license="Apache 2.0 / MIT",
        description="Per-speaker 5s timbre bridge (zero GPL), librosa VAD trim, bounded atempo, isolated dry tracks & -16 LUFS master mix.",
    ),
    StackComponentInfo(
        stage=StageName.LIPSYNC,
        name="512x512 Lip-Sync & Remux",
        model="LatentSync v1.6 + Apache-2.0 MediaPipe FaceMesh drop-in",
        license="Apache 2.0 / OpenRAIL++-M",
        description="215 FPS / 45.47 dB PSNR MediaPipe drop-in (0 MB VRAM), DeepCache, 2-pass [LEFT]->[RIGHT] podcast sync & 44.1kHz stereo AAC.",
    ),
]


def _detect_gpu(settings: Settings) -> tuple[bool, str | None]:
    """Detect CUDA GPU via local torch if installed, else nvidia-smi."""
    del settings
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
        version="2.0.0",
        description="100% Commercial-Safe Open-Source AI Video Dubbing & 512x512 Lip-Sync Studio",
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
        default_opts = PipelineOptions(
            pause_threshold_s=cfg.asr_pause_threshold_s,
            inference_steps=cfg.lipsync_inference_steps,
            guidance_scale=cfg.lipsync_guidance_scale,
            target_lufs=cfg.audio_target_lufs,
            enable_subtitles=cfg.enable_subtitles_default,
            burn_subtitles=cfg.burn_subtitles_default,
        )
        return ConfigDefaultsResponse(
            languages=SUPPORTED_LANGUAGES,
            stack=COMMERCIAL_SAFE_STACK,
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
