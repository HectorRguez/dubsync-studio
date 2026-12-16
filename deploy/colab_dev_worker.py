#!/usr/bin/env python3
"""DubSync Studio — 100% Open-Weight Single-GPU Worker (Local GPU, Single VM, or Google Colab Pro).

Runs the ENTIRE 5-stage DubSync pipeline on ONE NVIDIA GPU with ZERO Modal spend and ZERO Google Cloud:
  - Stage 1 (`/prepare`): 3-pass RoFormer + Resemble-Enhance stems + 10 Hz vocal envelope +
    25 fps RetinaFace-R34 / OC-SORT / Light-ASD + Whisper-large-v3-turbo + SpeechBrain ECAPA + F0 Cannot-Link.
  - Stage 2 & 4 (`/qwen4/chat`): `Qwen/Qwen4-35B-A3B-FP8` (Apache 2.0 via managed single-GPU vLLM subprocess
    or external `--qwen4-url`) — runs Stage 2 Direct and Stage 4 Vision Tiebreak back-to-back while hot!
  - Stage 3a & 3c (`/drama3/stock_anchors`, `/drama3/synthesize`): Fish Audio Drama 3 (`fishaudio/drama-3`,
    44.1 kHz via managed `vllm-omni` subprocess or external `--drama3-url`) with YIN F0 gender verification.
  - Stage 3b (`/convert_voices`): OpenVoice v2 (MIT, <1 GB VRAM) timbre adaptation.
  - Stage 5 (`/lipsync_slice`): Alibaba TBDub V1.1 Teacher (`fast_fp8_sage_compile` on H100/L40S/B200/RTX-Pro-6000,
    `fast_bf16_compile` on A100) + Wan2.2_VAE + V3_CRISP.

Strict single-GPU VRAM policy:
  - Holds ONLY ONE heavy GPU model/subprocess resident at a time (`_unload_gpu_models()` cleanly
    terminates managed vLLM / vLLM-Omni servers and clears CUDA cache before loading the next stage).
  - Supports isolated Python virtualenvs (`--qwen4-vllm-bin`, `--drama3-vllm-bin`) so vLLM (`Qwen4`)
    and vLLM-Omni (`Fish Audio Drama 3`) never collide on `transformers` versions on the same GPU.

Example (Local 1x GPU or Google Colab Pro H100 / G4 / A100):
  python deploy/colab_dev_worker.py \
    --models-dir /opt/dubsync/models \
    --qwen4-vllm-bin /opt/dubsync/venvs/qwen4/bin/vllm \
    --drama3-vllm-bin /opt/dubsync/venvs/drama3/bin/vllm \
    --port 8000
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import gc
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import urllib.request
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
    """Import `deploy/modal_worker.py` with local disk paths bound to MODELS_MOUNT and JOBS_MOUNT."""
    _install_modal_shim()
    mw_path = Path(__file__).resolve().parent / "modal_worker.py"
    spec = importlib.util.spec_from_file_location("dubsync_single_gpu_mw", str(mw_path))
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


def _stop_proc(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
    except Exception:
        pass


def _wait_http_ready(url: str, *, proc: subprocess.Popen[Any] | None = None, timeout_s: float = 420.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Managed GPU server exited early with rc={proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=3.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(1.5)
    raise TimeoutError(f"Timed out waiting for managed GPU server at {url} ({timeout_s:.0f}s)")


def _http_post_json(url: str, payload: dict[str, Any], *, timeout_s: float = 300.0) -> bytes:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return resp.read()


def create_app(
    models_dir: Path,
    jobs_dir: Path,
    *,
    eager_load_mw: bool = True,
    qwen4_url: str = "",
    qwen4_model: str = "Qwen/Qwen4-35B-A3B-FP8",
    qwen4_vllm_bin: str = "vllm",
    qwen4_port: int = 8011,
    drama3_url: str = "",
    drama3_model: str = "fishaudio/drama-3",
    drama3_vllm_bin: str = "vllm",
    drama3_port: int = 8012,
) -> FastAPI:
    """Create the Single-GPU FastAPI worker app with strict one-engine-at-a-time VRAM management."""
    app = FastAPI(title="DubSync Single-GPU Open-Weight Worker", version="6.0")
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
        "qwen4_proc": None,
        "qwen4_base_url": qwen4_url.rstrip("/"),
        "drama3_proc": None,
        "drama3_base_url": drama3_url.rstrip("/"),
    }

    def _get_mw() -> types.ModuleType:
        if state["mw"] is None:
            state["mw"] = load_modal_worker_module(models_dir, jobs_dir)
        return state["mw"]

    def _unload_gpu_models() -> None:
        _stop_proc(state.get("qwen4_proc"))
        state["qwen4_proc"] = None
        _stop_proc(state.get("drama3_proc"))
        state["drama3_proc"] = None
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

    def _ensure_qwen4_server() -> str:
        if qwen4_url.strip():
            return qwen4_url.rstrip("/")
        if state["active_engine"] == "qwen4" and state["qwen4_proc"] is not None and state["qwen4_proc"].poll() is None:
            return f"http://127.0.0.1:{qwen4_port}/v1"
        _unload_gpu_models()
        model_path = models_dir / "qwen4-35b-a3b-fp8"
        model_ref = str(model_path) if (model_path / "config.json").exists() else qwen4_model
        cmd = [
            qwen4_vllm_bin,
            "serve",
            model_ref,
            "--host",
            "127.0.0.1",
            "--port",
            str(qwen4_port),
            "--max-model-len",
            "32768",
            "--gpu-memory-utilization",
            "0.88",
            "--reasoning-parser",
            "qwen3",
            "--limit-mm-per-prompt",
            '{"image": 160}',
            "--trust-remote-code",
        ]
        proc = subprocess.Popen(cmd)
        state["qwen4_proc"] = proc
        state["active_engine"] = "qwen4"
        _wait_http_ready(f"http://127.0.0.1:{qwen4_port}/health", proc=proc, timeout_s=480.0)
        return f"http://127.0.0.1:{qwen4_port}/v1"

    def _ensure_drama3_server() -> str:
        if drama3_url.strip():
            return drama3_url.rstrip("/")
        if state["active_engine"] == "drama3" and state["drama3_proc"] is not None and state["drama3_proc"].poll() is None:
            return f"http://127.0.0.1:{drama3_port}"
        _unload_gpu_models()
        model_path = models_dir / "drama-3"
        model_ref = str(model_path) if (model_path / "config.json").exists() else drama3_model
        cmd = [
            drama3_vllm_bin,
            "serve",
            model_ref,
            "--omni",
            "--host",
            "127.0.0.1",
            "--port",
            str(drama3_port),
            "--trust-remote-code",
        ]
        proc = subprocess.Popen(cmd)
        state["drama3_proc"] = proc
        state["active_engine"] = "drama3"
        _wait_http_ready(f"http://127.0.0.1:{drama3_port}/health", proc=proc, timeout_s=360.0)
        return f"http://127.0.0.1:{drama3_port}"

    @app.get("/health")
    def health() -> dict[str, Any]:
        gpu_key, vram_gb, gpu_name = _detect_gpu_key()
        recommended_mode = (
            "fast_fp8_sage_compile"
            if gpu_key in ("B200", "H100", "L40S", "RTX-PRO-6000")
            else "fast_bf16_compile"
        )
        return {
            "status": "ok",
            "single_gpu": True,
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

    @app.post("/prepare")
    async def prepare_ep(
        request: Request,
        det_max_width: int = Query(640),
        frame_stride: int = Query(3),
        score_thresh: float = Query(0.45),
        already_25fps: bool = Query(False),
        stage_job_id: str = Query(...),
        run_asr: bool = Query(True),
        source_lang: str | None = Query(None),
    ) -> JSONResponse:
        """Full Stage 1 Prepare on a single GPU: Stems + 10Hz envelope + RetinaFace/OC-SORT/ASD + Whisper/ECAPA."""
        video_bytes = await request.body()
        mw = _get_mw()
        gpu_key, _, _ = _detect_gpu_key()
        clean_vox_44k = jobs_dir / stage_job_id / "clean_vocals_44k.wav"
        clean_vox_44k.parent.mkdir(parents=True, exist_ok=True)
        with gpu_lock:
            if state["active_engine"] != "stems":
                _unload_gpu_models()
                base_tmp = Path(tempfile.mkdtemp(prefix="sgpu_stems_"))
                state["stems_tmp"] = base_tmp
                state["stems_seps"] = mw._build_stems_separators(
                    gpu_key, str(base_tmp / "p1"), str(base_tmp / "p2")
                )
                state["active_engine"] = "stems"
            _, bg_flac, stems_stats = mw._run_stems_impl(
                video_bytes,
                gpu_key,
                preloaded_seps=state["stems_seps"],
                return_flac_bg_only=True,
                save_clean_vocals_44k_path=clean_vox_44k,
            )
            raw_tracks = mw.extract_raw_tracks_cpu(
                video_bytes,
                det_max_width=det_max_width,
                frame_stride=frame_stride,
                score_thresh=score_thresh,
                already_25fps=already_25fps,
                stage_job_id=stage_job_id,
                local_stage_dir=jobs_dir,
                stage_to_volume=False,
                clean_vocals_wav_path=clean_vox_44k if clean_vox_44k.exists() else None,
            )
            if run_asr and clean_vox_44k.exists() and hasattr(mw, "_run_clean_vocal_asr_diarization_prosody"):
                stems_stats["asr_diarization"] = mw._run_clean_vocal_asr_diarization_prosody(
                    clean_vox_44k,
                    source_lang=source_lang,
                    raw_tracks=raw_tracks,
                )
            stems_stats["usd"] = 0.0
            stems_stats["backend"] = "single_gpu"
            shots_out = []
            for s in raw_tracks.get("shots", []):
                s_copy = dict(s)
                kf = s_copy.get("keyframe_jpg")
                if isinstance(kf, (bytes, bytearray)):
                    s_copy["keyframe_jpg_b64"] = base64.b64encode(bytes(kf)).decode("ascii")
                    del s_copy["keyframe_jpg"]
                shots_out.append(s_copy)
            raw_out = dict(raw_tracks)
            raw_out["shots"] = shots_out
            if isinstance(raw_out.get("stats"), dict):
                raw_out["stats"] = dict(raw_out["stats"], cpu_usd=0.0, backend="single_gpu")
        return JSONResponse(
            content={
                "bg_flac_b64": base64.b64encode(bg_flac).decode("ascii"),
                "stems_stats": stems_stats,
                "raw_tracks": raw_out,
            }
        )

    @app.post("/qwen4/chat")
    async def qwen4_chat_ep(request: Request) -> JSONResponse:
        """Stage 2 Direct + Stage 3 Feedback + Stage 4 Vision Tiebreak on the single GPU."""
        payload = await request.json()
        reasoning_effort = str(payload.get("reasoning_effort") or "low")
        max_tokens = int(payload.get("max_tokens") or 16384)
        is_thinking = reasoning_effort != "off"
        temp = payload.get("temperature")
        top_p = payload.get("top_p")
        eff_temp = (0.6 if is_thinking else 0.25) if temp is None else float(temp)
        eff_top_p = (0.95 if is_thinking else 0.80) if top_p is None else float(top_p)

        with gpu_lock:
            base = _ensure_qwen4_server()
            t0 = time.monotonic()
            vllm_payload = {
                "model": qwen4_model,
                "messages": payload.get("messages") or [],
                "max_tokens": max_tokens,
                "temperature": eff_temp,
                "top_p": eff_top_p,
                "chat_template_kwargs": {
                    "enable_thinking": is_thinking,
                    **({"reasoning_effort": reasoning_effort} if is_thinking else {}),
                },
            }
            raw = _http_post_json(f"{base}/chat/completions", vllm_payload, timeout_s=360.0)
            data = json.loads(raw.decode("utf-8"))
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            usage = data.get("usage") or {}
            wall_s = round(time.monotonic() - t0, 2)
        return JSONResponse(
            content={
                "content": str(msg.get("content") or ""),
                "reasoning": str(msg.get("reasoning") or msg.get("reasoning_content") or ""),
                "finish_reason": str(choice.get("finish_reason") or ""),
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "wall_s": wall_s,
                "usd": 0.0,
            }
        )

    @app.post("/drama3/stock_anchors")
    async def drama3_stock_anchors_ep(request: Request) -> JSONResponse:
        """Stage 3a zero-ref target-language base anchor synthesis with YIN F0 gender verification."""
        payload = await request.json()
        mw = _get_mw()
        anchors = payload.get("anchors") or []
        max_workers = max(1, min(4, int(payload.get("max_workers") or 4)))
        with gpu_lock:
            base = _ensure_drama3_server()
            t0 = time.monotonic()
            out_b64: dict[str, str] = {}
            f0_report: dict[str, float] = {}

            def _gen_one(spec: dict[str, Any]) -> tuple[str, bytes, float]:
                spk = str(spec["speaker_id"])
                text = mw._clean_text_for_drama3(str(spec["text"]), str(spec.get("delivery_style") or ""))
                tgt_gender = str(spec.get("target_gender") or "").lower()
                best_wav = b""
                best_f0 = 0.0
                for attempt in range(3):
                    wav_b = _http_post_json(
                        f"{base}/v1/audio/speech",
                        {
                            "model": drama3_model,
                            "input": text,
                            "response_format": "wav",
                            "temperature": 0.7 + 0.1 * attempt,
                        },
                        timeout_s=180.0,
                    )
                    f0_hz = mw._median_f0_hz(wav_b) if hasattr(mw, "_median_f0_hz") else 0.0
                    best_wav, best_f0 = wav_b, f0_hz
                    if tgt_gender == "male" and 65.0 <= f0_hz <= 165.0:
                        break
                    if tgt_gender == "female" and 175.0 <= f0_hz <= 330.0:
                        break
                    if not tgt_gender:
                        break
                return spk, best_wav, best_f0

            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
                for spk, wb, f0 in pool.map(_gen_one, anchors):
                    out_b64[spk] = base64.b64encode(wb).decode("ascii")
                    f0_report[spk] = round(float(f0), 1)
            wall_s = round(time.monotonic() - t0, 2)
        return JSONResponse(
            content={
                "audio_b64": out_b64,
                "stats": {"wall_s": wall_s, "usd": 0.0, "backend": "single_gpu", "anchor_f0_hz": f0_report},
            }
        )

    @app.post("/drama3/synthesize")
    async def drama3_synth_ep(request: Request) -> JSONResponse:
        """Stage 3c Fish Audio Drama 3 44.1 kHz target->target synthesis on the single GPU."""
        payload = await request.json()
        mw = _get_mw()
        refs = payload.get("refs") or {}
        jobs = payload.get("jobs") or []
        max_workers = max(1, min(4, int(payload.get("max_workers") or 4)))
        with gpu_lock:
            base = _ensure_drama3_server()
            t0 = time.monotonic()
            out_b64: dict[str, str] = {}

            def _synth_one(job: dict[str, Any]) -> tuple[str, bytes]:
                key = str(job["key"])
                spk = str(job["speaker_id"])
                ref = refs.get(spk) or {}
                formatted = mw._clean_text_for_drama3(str(job["text"]), str(job.get("delivery_style") or ""))
                body: dict[str, Any] = {
                    "model": drama3_model,
                    "input": formatted,
                    "response_format": "wav",
                    "temperature": 0.7,
                    "top_p": 0.85,
                }
                if ref.get("wav_b64"):
                    body["ref_audio"] = f"data:audio/wav;base64,{ref['wav_b64']}"
                    body["ref_text"] = mw._clean_text_for_drama3(str(ref.get("ref_text") or ""), is_ref_text=True)
                wav_b = _http_post_json(f"{base}/v1/audio/speech", body, timeout_s=180.0)
                return key, wav_b

            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
                for k, wb in pool.map(_synth_one, jobs):
                    out_b64[k] = base64.b64encode(wb).decode("ascii")
            wall_s = round(time.monotonic() - t0, 2)
        return JSONResponse(
            content={
                "audio_b64": out_b64,
                "stats": {
                    "clips_synthesized": len(out_b64),
                    "wall_s": wall_s,
                    "usd": 0.0,
                    "backend": "single_gpu",
                },
            }
        )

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
            stats["usd"] = 0.0
            stats["backend"] = "single_gpu"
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
            # OpenVoice v2 is only ~130 MB VRAM; runs on CPU or GPU cleanly without disturbing Drama 3
            ov_repo, ov_cfg, ov_ckpt = mw._ensure_openvoice_v2_weights(models_dir)
            ov_device = "cpu" if state["active_engine"] in ("qwen4", "drama3") else "cuda:0"
            conv = mw._OpenVoiceV2Converter(ov_repo, ov_cfg, ov_ckpt, device=ov_device)
            converted, stats = conv.convert_speaker_clips(
                ref_path,
                speaker_ref_windows,
                clips_by_speaker,
                tau=tau,
            )
            del conv
            stats["usd"] = 0.0
            stats["backend"] = "single_gpu"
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
            raw_out["stats"] = dict(raw_out["stats"], cpu_usd=0.0, backend="single_gpu")
        return JSONResponse(content=raw_out)

    @app.post("/lipsync_slice")
    async def lipsync_slice_ep(request: Request) -> Response:
        payload = await request.json()
        mw = _get_mw()
        gpu_key, _, _ = _detect_gpu_key()
        req_mode = str(payload.get("mode") or "fast_bf16_compile")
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
            stats["backend"] = "single_gpu"
            stats["task_id"] = "single-gpu-0"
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

    @app.on_event("shutdown")
    def _shutdown_cleanup() -> None:
        _unload_gpu_models()

    return app


def main() -> int:
    parser = argparse.ArgumentParser(description="DubSync Studio Single-GPU Open-Weight Worker")
    parser.add_argument("--models-dir", type=Path, default=Path("/content/drive/MyDrive/dubsync_models"))
    parser.add_argument("--jobs-dir", type=Path, default=Path("/tmp/dubsync_jobs"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--qwen4-url", default="", help="Optional already-running OpenAI-compatible Qwen4 vLLM base URL")
    parser.add_argument("--qwen4-model", default="Qwen/Qwen4-35B-A3B-FP8")
    parser.add_argument("--qwen4-vllm-bin", default="vllm", help="Path to vllm executable for managed Qwen4 server")
    parser.add_argument("--qwen4-port", type=int, default=8011)
    parser.add_argument("--drama3-url", default="", help="Optional already-running Fish Audio Drama 3 vLLM-Omni base URL")
    parser.add_argument("--drama3-model", default="fishaudio/drama-3")
    parser.add_argument("--drama3-vllm-bin", default="vllm", help="Path to vllm executable for managed Fish Drama 3 server")
    parser.add_argument("--drama3-port", type=int, default=8012)
    parser.add_argument("--ensure-weights", action="store_true", help="Download/verify weights before starting server")
    parser.add_argument("--ensure-weights-only", action="store_true", help="Download/verify weights and exit without starting server")
    args = parser.parse_args()

    if args.ensure_weights or args.ensure_weights_only:
        mw = load_modal_worker_module(args.models_dir, args.jobs_dir)
        print("[Single-GPU Worker] Verifying/downloading model weights into", args.models_dir, flush=True)
        print(mw.ensure_weights(), flush=True)
        if args.ensure_weights_only:
            return 0

    import uvicorn

    app = create_app(
        args.models_dir,
        args.jobs_dir,
        qwen4_url=args.qwen4_url,
        qwen4_model=args.qwen4_model,
        qwen4_vllm_bin=args.qwen4_vllm_bin,
        qwen4_port=args.qwen4_port,
        drama3_url=args.drama3_url,
        drama3_model=args.drama3_model,
        drama3_vllm_bin=args.drama3_vllm_bin,
        drama3_port=args.drama3_port,
    )

    gpu_key, vram_gb, gpu_name = _detect_gpu_key()
    print(f"[Single-GPU Worker] Ready on {gpu_name} ({gpu_key}, {vram_gb} GiB VRAM) -> http://{args.host}:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
