#!/usr/bin/env python3
"""DubSync Studio — Google Colab Pro Dev GPU/CPU Worker (Zero Modal Spend!).

Reuses 100% of the production v5 engine algorithms directly from `deploy/modal_worker.py`
(BS-RoFormer + Crowd-RoFormer Stems, YuNet MIT + SFace Apache-2.0 Tracker, TBDub V1.1 FastDiT +
Chunked Causal Streaming Wan2.2_VAE + V3_CRISP GPU compositing) behind a lightweight FastAPI server.

Designed for Google Colab Pro A100-40GB / A100-80GB:
  - Caches ~15 GB model weights on Google Drive (`/content/drive/MyDrive/dubsync_models`) so restarts
    take ~30s instead of re-downloading weights.
  - Strictly keeps ONLY ONE heavy GPU model in VRAM at a time (unloads Stems before loading TBDub)
    so TBDub `fast_bf16_compile` (~35.7 GiB peak VRAM) fits cleanly inside a 40 GB A100.
  - Exposes `/health`, `/stems`, `/track`, `/lipsync_slice`, `/cleanup/{job_id}` over HTTP/HTTPS
    (pair with `cloudflared tunnel --url http://127.0.0.1:8000` and pass `--colab-url` to `run_v5_fast.py`).

Run on Colab:
  python deploy/colab_dev_worker.py --models-dir /content/drive/MyDrive/dubsync_models --port 8000
"""

from __future__ import annotations

import argparse
import base64
import gc
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import threading
import types
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Query, Request, Response
from fastapi.responses import JSONResponse


def _install_modal_shim() -> None:
    """Install a minimal no-op `modal` shim so `deploy/modal_worker.py` imports cleanly outside Modal."""
    if "modal" in sys.modules:
        return

    shim = types.ModuleType("modal")

    class _NoOpImage:
        @classmethod
        def debian_slim(cls, *args: Any, **kwargs: Any) -> "_NoOpImage":
            return cls()

        @classmethod
        def from_registry(cls, *args: Any, **kwargs: Any) -> "_NoOpImage":
            return cls()

        def apt_install(self, *args: Any, **kwargs: Any) -> "_NoOpImage":
            return self

        def pip_install(self, *args: Any, **kwargs: Any) -> "_NoOpImage":
            return self

        def env(self, *args: Any, **kwargs: Any) -> "_NoOpImage":
            return self

        def run_commands(self, *args: Any, **kwargs: Any) -> "_NoOpImage":
            return self

        def entrypoint(self, *args: Any, **kwargs: Any) -> "_NoOpImage":
            return self

    class _NoOpVolume:
        @classmethod
        def from_name(cls, *args: Any, **kwargs: Any) -> "_NoOpVolume":
            return cls()

        def reload(self) -> None:
            return None

        def commit(self) -> None:
            return None

    class _NoOpApp:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def function(self, *args: Any, **kwargs: Any):
            return lambda fn: fn

        def cls(self, *args: Any, **kwargs: Any):
            return lambda cls_obj: cls_obj

    shim.Image = _NoOpImage  # type: ignore[attr-defined]
    shim.Volume = _NoOpVolume  # type: ignore[attr-defined]
    shim.App = _NoOpApp  # type: ignore[attr-defined]
    shim.enter = lambda *a, **kw: (lambda fn: fn)  # type: ignore[attr-defined]
    shim.exit = lambda *a, **kw: (lambda fn: fn)  # type: ignore[attr-defined]
    shim.method = lambda *a, **kw: (lambda fn: fn)  # type: ignore[attr-defined]
    sys.modules["modal"] = shim


def load_modal_worker_module(models_dir: Path, jobs_dir: Path) -> types.ModuleType:
    """Import `deploy/modal_worker.py` with local Colab/Drive paths bound to MODELS_MOUNT and JOBS_MOUNT."""
    _install_modal_shim()
    mw_path = Path(__file__).resolve().parent / "modal_worker.py"
    spec = importlib.util.spec_from_file_location("dubsync_colab_mw", str(mw_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load modal_worker.py from {mw_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    models_dir.mkdir(parents=True, exist_ok=True)
    jobs_dir.mkdir(parents=True, exist_ok=True)
    mod.MODELS_MOUNT = str(models_dir)
    mod.JOBS_MOUNT = str(jobs_dir)
    mod.models_vol.reload = lambda: None
    mod.models_vol.commit = lambda: None
    mod.jobs_vol.reload = lambda: None
    mod.jobs_vol.commit = lambda: None
    return mod


def _detect_gpu_key() -> tuple[str, float, str]:
    try:
        import torch

        if not torch.cuda.is_available():
            return "CPU", 0.0, "CPU"
        name = torch.cuda.get_device_name(0)
        vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
        upper = name.upper()
        if "B200" in upper:
            key = "B200"
        elif "H100" in upper:
            key = "H100"
        elif "PRO 6000" in upper or "6000" in upper:
            key = "RTX-PRO-6000"
        elif "L40" in upper:
            key = "L40S"
        elif "A100" in upper:
            key = "A100-80GB" if vram_gb >= 70.0 else "A100-40GB"
        elif "L4" in upper:
            key = "L4"
        else:
            key = "A100-40GB"
        return key, vram_gb, name
    except Exception:
        return "CPU", 0.0, "CPU"


def create_app(models_dir: Path, jobs_dir: Path, *, eager_load_mw: bool = True) -> FastAPI:
    """Create the FastAPI dev worker app with strict single-engine VRAM management."""
    app = FastAPI(title="DubSync Colab Dev Worker", version="5.0")
    gpu_lock = threading.Lock()
    state: dict[str, Any] = {
        "mw": load_modal_worker_module(models_dir, jobs_dir) if eager_load_mw else None,
        "models_dir": models_dir,
        "jobs_dir": jobs_dir,
        "active_engine": "idle",
        "stems_seps": None,
        "stems_tmp": None,
        "tbdub_pipeline": None,
        "tbdub_prompt_emb": None,
        "tbdub_fast_fn": None,
        "tbdub_mode": None,
    }

    def _get_mw() -> types.ModuleType:
        if state["mw"] is None:
            state["mw"] = load_modal_worker_module(models_dir, jobs_dir)
        return state["mw"]

    def _unload_gpu_models() -> None:
        state["stems_seps"] = None
        state["tbdub_pipeline"] = None
        state["tbdub_prompt_emb"] = None
        state["tbdub_fast_fn"] = None
        state["tbdub_mode"] = None
        state["active_engine"] = "idle"
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    @app.get("/health")
    def health() -> dict[str, Any]:
        gpu_key, vram_gb, gpu_name = _detect_gpu_key()
        recommended_mode = (
            "fast_fp8_sage_compile"
            if gpu_key in ("H100", "L40S", "RTX-PRO-6000")
            else "fast_bf16_compile"
        )
        return {
            "status": "ok",
            "gpu_key": gpu_key,
            "gpu_name": gpu_name,
            "vram_gb": vram_gb,
            "recommended_mode": recommended_mode,
            "active_engine": state["active_engine"],
            "models_dir": str(models_dir),
            "weights_present": (models_dir / "tbdub_student" / "tbdub_teacher.safetensors").exists(),
        }

    @app.post("/ensure_weights")
    def ensure_weights_ep() -> dict[str, Any]:
        mw = _get_mw()
        return mw.ensure_weights()

    @app.post("/stems")
    async def stems_ep(
        request: Request,
        return_flac_bg_only: bool = Query(True),
        stage_job_id: str | None = Query(None),
    ) -> Response:
        audio_bytes = await request.body()
        mw = _get_mw()
        gpu_key, _, _ = _detect_gpu_key()
        clean_vox_44k = (jobs_dir / stage_job_id / "clean_vocals_44k.wav") if stage_job_id else None
        with gpu_lock:
            if state["active_engine"] != "stems":
                _unload_gpu_models()
                base_tmp = Path(tempfile.mkdtemp(prefix="colab_stems_"))
                state["stems_tmp"] = base_tmp
                state["stems_seps"] = mw._build_stems_separators(
                    gpu_key, str(base_tmp / "p1"), str(base_tmp / "p2")
                )
                state["active_engine"] = "stems"
            _, bg_bytes, stats = mw._run_stems_impl(
                audio_bytes,
                gpu_key,
                preloaded_seps=state["stems_seps"],
                return_flac_bg_only=return_flac_bg_only,
                save_clean_vocals_44k_path=clean_vox_44k,
            )
            # Zero Modal USD cost on Colab!
            stats["usd"] = 0.0
            stats["backend"] = "colab"
        return Response(
            content=bg_bytes,
            media_type="application/octet-stream",
            headers={"X-Stems-Stats": json.dumps(stats)},
        )

    @app.post("/convert_voices")
    async def convert_voices_ep(request: Request) -> JSONResponse:
        payload = await request.json()
        mw = _get_mw()
        stage_id = payload.get("stage_job_id")
        tau = float(payload.get("tau", 0.3))
        speaker_ref_windows = payload.get("speaker_ref_windows") or {}
        clips_by_speaker = {
            spk: [(str(k), base64.b64decode(v)) for k, v in items]
            for spk, items in (payload.get("clips_by_speaker_b64") or {}).items()
        }
        ref_path = (jobs_dir / stage_id / "clean_vocals_44k.wav") if stage_id else None
        if ref_path is None or not ref_path.exists():
            return JSONResponse(status_code=404, content={"error": "clean_vocals_44k.wav missing"})
        with gpu_lock:
            ov_repo, ov_cfg, ov_ckpt = mw._ensure_openvoice_v2_weights(models_dir)
            conv = mw._OpenVoiceV2Converter(ov_repo, ov_cfg, ov_ckpt, device="cuda:0")
            converted, stats = conv.convert_speaker_clips(
                ref_path,
                speaker_ref_windows,
                clips_by_speaker,
                tau=tau,
            )
            del conv
            stats["usd"] = 0.0
            stats["backend"] = "colab"
        return JSONResponse(
            content={
                "converted_b64": {k: base64.b64encode(v).decode("ascii") for k, v in converted.items()},
                "stats": stats,
            }
        )

    @app.post("/track")
    async def track_ep(
        request: Request,
        det_max_width: int = Query(640),
        frame_stride: int = Query(3),
        score_thresh: float = Query(0.45),
        already_25fps: bool = Query(False),
        stage_job_id: str | None = Query(None),
    ) -> JSONResponse:
        video_bytes = await request.body()
        mw = _get_mw()
        raw = mw.extract_raw_tracks_cpu(
            video_bytes,
            det_max_width=det_max_width,
            frame_stride=frame_stride,
            score_thresh=score_thresh,
            already_25fps=already_25fps,
            stage_job_id=stage_job_id,
            local_stage_dir=jobs_dir,
            stage_to_volume=False,
        )
        # Base64-encode per-shot keyframe JPEGs cleanly for JSON transport
        shots_out = []
        for s in raw.get("shots", []):
            s_copy = dict(s)
            kf = s_copy.get("keyframe_jpg")
            if isinstance(kf, (bytes, bytearray)):
                s_copy["keyframe_jpg_b64"] = base64.b64encode(bytes(kf)).decode("ascii")
                del s_copy["keyframe_jpg"]
            shots_out.append(s_copy)
        raw_out = dict(raw)
        raw_out["shots"] = shots_out
        if isinstance(raw_out.get("stats"), dict):
            raw_out["stats"] = dict(raw_out["stats"], cpu_usd=0.0, backend="colab")
        return JSONResponse(content=raw_out)

    @app.post("/lipsync_slice")
    async def lipsync_slice_ep(request: Request) -> Response:
        payload = await request.json()
        mw = _get_mw()
        gpu_key, _, _ = _detect_gpu_key()
        req_mode = str(payload.get("mode") or "fast_bf16_compile")
        # A100 is sm_80 (no native FP8 tensor cores) -> auto-downgrade fp8 requests to BF16 compile!
        if gpu_key.startswith("A100") and "fp8" in req_mode:
            req_mode = "fast_bf16_compile"

        audio_map = {
            k: base64.b64decode(v) for k, v in (payload.get("audio_slice_b64_map") or {}).items()
        }
        vid_b64 = payload.get("video_slice_b64") or ""
        vid_bytes = base64.b64decode(vid_b64) if vid_b64 else b""
        fr_raw = payload.get("frame_range")
        frame_range = (int(fr_raw[0]), int(fr_raw[1])) if fr_raw else None

        with gpu_lock:
            if state["active_engine"] != "tbdub":
                _unload_gpu_models()
                pipe, p_emb, _ = mw._load_tbdub_pipeline()
                state["tbdub_pipeline"] = pipe
                state["tbdub_prompt_emb"] = p_emb
                state["active_engine"] = "tbdub"
            if state["tbdub_mode"] != req_mode:
                use_sage, use_fp8, use_compile = mw._parse_mode_flags(req_mode)
                state["tbdub_fast_fn"] = mw._build_fast_dit_engine(
                    state["tbdub_pipeline"],
                    state["tbdub_prompt_emb"],
                    use_sage=use_sage,
                    use_fp8=use_fp8,
                    use_compile=use_compile,
                )
                state["tbdub_mode"] = req_mode

            stage_id = payload.get("stage_job_id")
            local_v25 = str(jobs_dir / stage_id / "source_25fps.mp4") if stage_id else None
            mp4_bytes, stats = mw._run_tbdub_slice_impl(
                vid_bytes,
                payload.get("local_render_jobs") or [],
                audio_map,
                mode=req_mode,
                gpu_key=gpu_key,
                already_25fps=bool(payload.get("already_25fps", True)),
                chunk_index=int(payload.get("chunk_index", 0)),
                stage_job_id=stage_id,
                frame_range=frame_range,
                preloaded=(state["tbdub_pipeline"], state["tbdub_prompt_emb"], state["tbdub_fast_fn"]),
                local_v25_path=local_v25,
                audio_offset_frames=int(payload.get("audio_offset_frames", 0)),
            )
            stats["actual_run_usd"] = 0.0
            stats["backend"] = "colab"
            stats["task_id"] = "colab-gpu-0"
        return Response(
            content=mp4_bytes,
            media_type="video/mp4",
            headers={"X-Slice-Stats": json.dumps(stats)},
        )

    @app.post("/cleanup/{stage_job_id}")
    def cleanup_ep(stage_job_id: str) -> dict[str, Any]:
        target = jobs_dir / stage_job_id
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
            return {"cleaned": True, "stage_job_id": stage_job_id}
        return {"cleaned": False, "stage_job_id": stage_job_id}

    return app


def main() -> int:
    parser = argparse.ArgumentParser(description="DubSync Studio Google Colab Dev GPU Worker")
    parser.add_argument("--models-dir", type=Path, default=Path("/content/drive/MyDrive/dubsync_models"))
    parser.add_argument("--jobs-dir", type=Path, default=Path("/tmp/dubsync_jobs"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--ensure-weights", action="store_true", help="Download/verify weights before starting server")
    parser.add_argument("--ensure-weights-only", action="store_true", help="Download/verify weights and exit without starting server")
    args = parser.parse_args()

    if args.ensure_weights or args.ensure_weights_only:
        mw = load_modal_worker_module(args.models_dir, args.jobs_dir)
        print("[Colab Worker] Verifying/downloading model weights into", args.models_dir, flush=True)
        print(mw.ensure_weights(), flush=True)
        if args.ensure_weights_only:
            return 0

    import uvicorn

    app = create_app(args.models_dir, args.jobs_dir)

    gpu_key, vram_gb, gpu_name = _detect_gpu_key()
    print(f"[Colab Worker] Ready on {gpu_name} ({gpu_key}, {vram_gb} GiB VRAM) -> http://{args.host}:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
