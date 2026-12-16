#!/usr/bin/env python3
"""DubSync Studio — Lean 100% Open-Weight Single-GPU Worker (RTX PRO 6000 96 GB / H100 / A100 / Colab G4).

Runs ONE strong, independently-iterable engine per stage behind clean local HTTP boundaries,
with aggressive low-cold-start & high-batch optimizations for 80-96 GB single-GPU machines:

  - Stage 1 (`/prepare`): Parallel 25 fps BT.709 normalize || 3-pass RoFormer + Resemble-Enhance stems
    -> 25 fps GPU RetinaFace-R34 + OC-SORT + Light-ASD + Whisper-large-v3-turbo + SpeechBrain ECAPA
    -> explicit CUDA release before Stage 2.
  - Stage 2 & 4 (`/qwen4/chat`): Isolated vLLM process (`Qwen/Qwen4-35B-A3B-FP8`) with trimmed CUDA graphs
    `[1,2,4,8]`, optional `fastsafetensors`, persistent NVMe cache, and `--enable-sleep-mode` Level 1
    (hibernates VRAM -> CPU RAM in ~2-3s when handing off to Stage 3, wakes in ~2s if needed for Pass-2!).
  - Stage 3 (`/drama3/stock_anchors`, `/convert_voices`, `/drama3/synthesize`): Isolated `vllm-omni` process
    (`fishaudio/drama-3`) with auto-patched fastboot YAML (`max_num_seqs: 32`, `cudagraph_capture_sizes: [1..32]`,
    `fish_speech_dac_cuda_graphs: false`), high-batch `max_workers=16` continuous batching, and OpenVoice v2 (MIT).
  - Stage 5 (`/lipsync_slice`): `TBDub V1.1` Teacher 12-step (`fast_fp8_sage_compile` on Blackwell/Hopper/Ada,
    `fast_bf16_compile` on Ampere) with persistent `TORCHINDUCTOR_CACHE_DIR` on NVMe + Wan2.2_VAE + V3_CRISP.
  - Telemetry (`GET /timeline`, `POST /timeline/reset`): Exact millisecond Gantt spans for every load/compute/sleep/unload phase.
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
import sys
import tempfile
import threading
import time
import types
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Query, Request, Response
from fastapi.responses import JSONResponse

_DEPLOY_DIR = Path(__file__).resolve().parent
if str(_DEPLOY_DIR) not in sys.path:
    sys.path.insert(0, str(_DEPLOY_DIR))

from single_gpu_engines import (  # noqa: E402
    GanttRecorder,
    VLLMDirectorEngine,
    VLLMOmniDrama3Engine,
    _http_post,
    find_and_patch_fish_omni_fastboot_yaml,
)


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
    mw_path = _DEPLOY_DIR / "modal_worker.py"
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


def _median_f0_hz_yin(wav_b: bytes) -> float:
    """Fast <5ms pure-NumPy YIN (CMND) F0 estimator — prevents male/female anchor drift in single-GPU mode."""
    import io as _io
    import wave as _wave

    try:
        import numpy as _np

        with _wave.open(_io.BytesIO(wav_b), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            pcm = _np.frombuffer(wf.readframes(wf.getnframes()), dtype=_np.int16).astype(_np.float32)
        if ch > 1:
            pcm = pcm.reshape(-1, ch).mean(axis=1)
        dec = max(1, sr // 11025)
        x = pcm[::dec]
        sr_d = sr / float(dec)
        win = int(0.045 * sr_d)
        hop = int(0.020 * sr_d)
        min_lag = max(2, int(sr_d / 360.0))
        max_lag = min(win // 2 - 2, int(sr_d / 65.0))
        if max_lag <= min_lag or len(x) <= win:
            return 0.0
        f0s: list[float] = []
        taus = _np.arange(1, max_lag + 1)
        n_fft = 1 << ((win - 1).bit_length() + 1)
        for start in range(0, len(x) - win, hop):
            fr = x[start : start + win]
            if float(_np.mean(fr * fr)) < 2e4:
                continue
            fr = fr - float(_np.mean(fr))
            F = _np.fft.rfft(fr, n=n_fft)
            ac = _np.fft.irfft(F * _np.conj(F), n=n_fft)[: max_lag + 1]
            sq = _np.cumsum(fr * fr)
            d = _np.maximum(0.0, sq[win - 1 - taus] + (sq[win - 1] - sq[taus - 1]) - 2.0 * ac[1 : max_lag + 1])
            cmnd = d * taus / _np.maximum(_np.cumsum(d), 1e-9)
            sub = cmnd[min_lag - 1 :]
            below = _np.where(sub < 0.15)[0]
            if len(below):
                k = int(below[0])
                while k + 1 < len(sub) and sub[k + 1] <= sub[k]:
                    k += 1
                f0s.append(sr_d / float(min_lag + k))
        return round(float(_np.median(f0s)), 1) if len(f0s) >= 3 else 0.0
    except Exception:
        return 0.0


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


def create_app(
    models_dir: Path,
    jobs_dir: Path,
    *,
    eager_load_mw: bool = True,
    qwen4_url: str = "",
    qwen4_model: str = "Qwen/Qwen4-35B-A3B-FP8",
    qwen4_vllm_bin: str = "vllm",
    qwen4_port: int = 8011,
    qwen4_load_format: str = "auto",
    qwen4_sleep_mode: bool = True,
    qwen4_enforce_eager: bool = False,
    drama3_url: str = "",
    drama3_model: str = "fishaudio/drama-3",
    drama3_vllm_bin: str = "vllm",
    drama3_port: int = 8012,
) -> FastAPI:
    """Create the Single-GPU FastAPI worker app with strict one-stage-at-a-time VRAM management."""
    gpu_lock = threading.Lock()
    recorder = GanttRecorder()

    cache_dir = models_dir / ".engine_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    inductor_dir = (models_dir / "inductor_cache") if (models_dir / "inductor_cache").exists() else (cache_dir / "inductor")
    qwen4_cache_dir = (models_dir / "vllm_qwen4_cache") if (models_dir / "vllm_qwen4_cache").exists() else cache_dir
    drama3_cache_dir = (models_dir / "vllm_cache") if (models_dir / "vllm_cache").exists() else cache_dir
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(inductor_dir))
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")

    mw_initial = load_modal_worker_module(models_dir, jobs_dir) if eager_load_mw else None
    qwen4_local = models_dir / "qwen4-35b-a3b-fp8"
    qwen4_engine = VLLMDirectorEngine(
        model_ref=str(qwen4_local) if (qwen4_local / "config.json").exists() else qwen4_model,
        served_model_name=qwen4_model,
        vllm_bin=qwen4_vllm_bin,
        port=qwen4_port,
        external_url=qwen4_url,
        load_format=qwen4_load_format,
        enable_sleep_mode=qwen4_sleep_mode,
        enforce_eager=qwen4_enforce_eager,
        cache_dir=qwen4_cache_dir,
    )

    drama3_local = models_dir / "drama-3"
    patch_fn = getattr(mw_initial, "_patch_fish_omni_fastboot_yaml", None) if mw_initial is not None else None
    fastboot_yaml = (
        find_and_patch_fish_omni_fastboot_yaml(
            drama3_vllm_bin,
            cache_dir / "fish_omni_fastboot.yaml",
            patch_fn,
        )
        if (patch_fn is not None and not drama3_url.strip())
        else None
    )
    drama3_engine = VLLMOmniDrama3Engine(
        model_ref=str(drama3_local) if (drama3_local / "config.json").exists() else drama3_model,
        vllm_bin=drama3_vllm_bin,
        port=drama3_port,
        external_url=drama3_url,
        stage_configs_path=fastboot_yaml,
        cache_dir=drama3_cache_dir,
    )

    state: dict[str, Any] = {
        "mw": mw_initial,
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
            if drama3_engine.stage_configs_path is None and not drama3_url.strip():
                p_fn = getattr(state["mw"], "_patch_fish_omni_fastboot_yaml", None)
                if p_fn is not None:
                    drama3_engine.stage_configs_path = find_and_patch_fish_omni_fastboot_yaml(
                        drama3_vllm_bin,
                        cache_dir / "fish_omni_fastboot.yaml",
                        p_fn,
                    )
        return state["mw"]

    def _free_local_torch() -> None:
        state["stems_seps"] = None
        state["tbdub_pipeline"] = None
        state["tbdub_prompt_emb"] = None
        state["tbdub_fast_fn"] = None
        state["tbdub_mode"] = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _prepare_for_engine(target: str, *, allow_qwen4_sleep: bool = True) -> None:
        if state["active_engine"] == target:
            return
        if target != "qwen4":
            if allow_qwen4_sleep:
                qwen4_engine.sleep_or_unload(recorder, prefer_sleep=True)
            else:
                qwen4_engine.unload(recorder)
        if target != "drama3":
            drama3_engine.unload(recorder)
        if target not in ("stems", "tbdub"):
            _free_local_torch()
        elif state["active_engine"] in ("stems", "tbdub") and state["active_engine"] != target:
            _free_local_torch()
        state["active_engine"] = target

    def _unload_all() -> None:
        qwen4_engine.unload(recorder)
        drama3_engine.unload(recorder)
        _free_local_torch()
        state["active_engine"] = "idle"

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        try:
            yield
        finally:
            _unload_all()

    app = FastAPI(title="DubSync Single-GPU Open-Weight Worker", version="6.1", lifespan=_lifespan)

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
            "qwen4_state": qwen4_engine.state,
            "drama3_state": drama3_engine.state,
            "models_dir": str(models_dir),
            "weights_present": (models_dir / "tbdub_student" / "tbdub_teacher.safetensors").exists(),
        }

    @app.get("/timeline")
    def get_timeline_ep() -> dict[str, Any]:
        return {"events": recorder.snapshot(), "now_s": recorder.now_s()}

    @app.post("/timeline/reset")
    def reset_timeline_ep() -> dict[str, Any]:
        recorder.reset()
        return {"ok": True}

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
        """Full Stage 1 Prepare: parallel 25fps normalize || 3-pass stems -> Vision/ASD -> Whisper/ECAPA -> free VRAM."""
        video_bytes = await request.body()
        mw = _get_mw()
        gpu_key, _, _ = _detect_gpu_key()
        job_stage_dir = jobs_dir / stage_job_id
        job_stage_dir.mkdir(parents=True, exist_ok=True)
        clean_vox_16k = job_stage_dir / "clean_vocals_16k.wav"
        clean_vox_44k = job_stage_dir / "clean_vocals_44k.wav"
        with gpu_lock:
            _prepare_for_engine("stems", allow_qwen4_sleep=False)
            if state["stems_seps"] is None:
                with recorder.span(stage="Stage 1 Prepare", sub_stage="Load RoFormer + Resemble", engine="prepare", phase="load"):
                    base_tmp = Path(tempfile.mkdtemp(prefix="sgpu_stems_"))
                    state["stems_tmp"] = base_tmp
                    state["stems_seps"] = mw._build_stems_separators(
                        gpu_key,
                        str(base_tmp / "p1"),
                        str(base_tmp / "p2"),
                        str(base_tmp / "p3"),
                    )

            # Run 25 fps BT.709 normalize on CPU in parallel with 3-pass Stems+Denoise on GPU!
            with recorder.span(stage="Stage 1 Prepare", sub_stage="3-pass Stems+Denoise || 25fps BT.709", engine="prepare", phase="compute"):
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                    norm_fut = pool.submit(
                        mw._normalize_video_to_25fps_bt709,
                        video_bytes,
                        already_25fps=already_25fps,
                        stage_job_id=stage_job_id,
                        local_stage_dir=jobs_dir,
                        stage_to_volume=False,
                        fallback_work_dir=job_stage_dir,
                    )
                    _, bg_flac, stems_stats = mw._run_stems_impl(
                        video_bytes,
                        gpu_key,
                        preloaded_seps=state["stems_seps"],
                        return_flac_bg_only=True,
                        save_clean_vocals_16k_path=clean_vox_16k,
                        save_clean_vocals_44k_path=clean_vox_44k,
                    )
                    _, video_25fps, norm_s, _ = norm_fut.result()

            with recorder.span(stage="Stage 1 Prepare", sub_stage="25fps GPU RetinaFace + OC-SORT + Light-ASD", engine="prepare", phase="compute"):
                if hasattr(mw, "_extract_tracks_and_asd_gpu") and hasattr(mw, "_RetinaFaceGPU"):
                    retina_p, asd_p, _ = mw._ensure_vision_asd_weights(models_dir / "tbdub_student")
                    retinaface = mw._RetinaFaceGPU(retina_p, max_width=det_max_width)
                    light_asd = mw._LightASDScorer(asd_p, device="cuda:0")
                    try:
                        raw_tracks = mw._extract_tracks_and_asd_gpu(
                            str(video_25fps),
                            retinaface,
                            light_asd,
                            clean_vox_16k if clean_vox_16k.exists() else None,
                            fps=25.0,
                        )
                    finally:
                        del retinaface, light_asd
                else:
                    raw_tracks = mw.extract_raw_tracks_cpu(
                        video_25fps.read_bytes(),
                        det_max_width=det_max_width,
                        frame_stride=frame_stride,
                        score_thresh=score_thresh,
                        already_25fps=True,
                        stage_job_id=stage_job_id,
                        local_stage_dir=jobs_dir,
                        stage_to_volume=False,
                        clean_vocals_16k_path=clean_vox_16k if clean_vox_16k.exists() else None,
                    )
                if isinstance(raw_tracks.get("stats"), dict):
                    raw_tracks["stats"]["norm_s"] = round(norm_s, 2)

            if run_asr and clean_vox_16k.exists() and hasattr(mw, "_run_clean_vocal_asr_diarization_prosody"):
                with recorder.span(stage="Stage 1 Prepare", sub_stage="Whisper-turbo + ECAPA + F0 Cannot-Link", engine="prepare", phase="compute"):
                    from faster_whisper import WhisperModel
                    from speechbrain.inference.speaker import EncoderClassifier

                    w_dir = models_dir / "whisper_turbo"
                    e_dir = models_dir / "sb_ecapa"
                    w_dir.mkdir(parents=True, exist_ok=True)
                    e_dir.mkdir(parents=True, exist_ok=True)
                    whisper_m = WhisperModel(
                        "dropbox-dash/faster-whisper-large-v3-turbo",
                        device="cuda",
                        compute_type="float16",
                        download_root=str(w_dir),
                    )
                    ecapa_m = EncoderClassifier.from_hparams(
                        source="speechbrain/spkrec-ecapa-voxceleb",
                        savedir=str(e_dir),
                        run_opts={"device": "cuda:0"},
                    )
                    try:
                        stems_stats["asr_diarization"] = mw._run_clean_vocal_asr_diarization_prosody(
                            clean_vox_16k,
                            raw_tracks,
                            whisper_model=whisper_m,
                            ecapa_model=ecapa_m,
                            source_lang=source_lang,
                        )
                    finally:
                        del whisper_m, ecapa_m

            # Release Stage 1 models immediately so 100% of VRAM is free for Qwen4!
            with recorder.span(stage="Swap", sub_stage="Release Stage 1 models", engine="prepare", phase="unload"):
                _free_local_torch()
                state["active_engine"] = "idle"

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
        """Stage 2 Direct + Stage 4 Vision Tiebreak (+ optional Pass-2 feedback) via isolated vLLM Qwen4."""
        import asyncio

        payload = await request.json()
        messages = payload.get("messages") or []
        has_img = any(
            isinstance(m.get("content"), list) and any(p.get("type") == "image_url" for p in m["content"])
            for m in messages
        )
        sub_label = "Qwen4 multimodal call" if has_img else "Qwen4 text repair/feedback"

        def _ensure_qwen4() -> None:
            with gpu_lock:
                _prepare_for_engine("qwen4", allow_qwen4_sleep=True)
                qwen4_engine.ensure_awake(recorder, stage="Stage 2+4 Qwen4")

        def _run_chat() -> dict[str, Any]:
            with recorder.span(stage="Stage 2+4 Qwen4", sub_stage=sub_label, engine=qwen4_engine.name, phase="compute"):
                return qwen4_engine.chat(
                    messages,
                    reasoning_effort=str(payload.get("reasoning_effort") or "low"),
                    max_tokens=int(payload.get("max_tokens") or 16384),
                    temperature=payload.get("temperature"),
                    top_p=payload.get("top_p"),
                )

        await asyncio.to_thread(_ensure_qwen4)
        # Run chat in worker thread so FastAPI dispatches all parallel chunks & repair batches into vLLM continuous batching!
        result = await asyncio.to_thread(_run_chat)
        return JSONResponse(content=result)

    def _ensure_drama3_awake() -> None:
        try:
            drama3_engine.ensure_awake(recorder, stage="Stage 3 Voice")
        except Exception as exc:
            if qwen4_engine.state == "sleeping":
                print(
                    f"[Single-GPU Worker] Drama 3 boot failed while Qwen4 sleeping ({exc}); unloading Qwen4 and retrying...",
                    flush=True,
                )
                qwen4_engine.unload(recorder)
                drama3_engine.ensure_awake(recorder, stage="Stage 3 Voice")
            else:
                raise

    @app.post("/drama3/stock_anchors")
    async def drama3_stock_anchors_ep(request: Request) -> JSONResponse:
        """Stage 3a zero-ref target-language base anchors with YIN F0 verification (high-batch)."""
        payload = await request.json()
        mw = _get_mw()
        anchors = payload.get("anchors") or []
        max_workers = max(1, min(16, int(payload.get("max_workers") or 8)))
        with gpu_lock:
            _prepare_for_engine("drama3", allow_qwen4_sleep=True)
            _ensure_drama3_awake()
            t0 = time.monotonic()
            out_b64: dict[str, str] = {}
            f0_report: dict[str, float] = {}
            base = drama3_engine.base_url

            def _gen_one(spec: dict[str, Any]) -> tuple[str, bytes, float]:
                spk = str(spec["speaker_id"])
                raw_txt = mw._clean_text_for_drama3(str(spec["text"]), is_ref_text=True)
                style = str(spec.get("delivery_style") or "").strip()
                try:
                    tgt_f0 = float(spec.get("target_f0_hz") or 0.0)
                except Exception:
                    tgt_f0 = 0.0
                tgt_gender = str(spec.get("target_gender") or "").strip().lower()
                if tgt_f0 <= 50.0:
                    tgt_f0 = 120.0 if tgt_gender == "male" else (215.0 if tgt_gender == "female" else 0.0)

                # Continuous vocal-register cues so distinct speakers (e.g. deep baritone vs higher tenor,
                # or warm alto vs bright soprano) each get a naturally pitch-matched base anchor before OpenVoice v2!
                if 50.0 < tgt_f0 < 128.0:
                    register_cues = [
                        style or "Deep, resonant adult baritone voice, calm neutral narration",
                        "Low, steady mature male baritone voice, clear studio reading",
                        "Deep authoritative adult male voice, warm low register",
                        "Calm, deep bass-baritone narrator, measured studio tone",
                    ]
                elif 128.0 <= tgt_f0 < 168.0:
                    register_cues = [
                        style or "Mid-range adult tenor voice, clear neutral narration",
                        "Natural conversational adult male tenor voice, studio reading",
                        "Clear, brisk adult male reporter voice, mid pitch",
                        "Steady mid-register male speaker, neutral tone",
                    ]
                elif 168.0 <= tgt_f0 < 208.0:
                    register_cues = [
                        style or "Warm, clear adult alto voice, calm neutral narration",
                        "Poised mid-low adult female alto voice, studio reading",
                        "Natural grounded adult female voice, clear warm tone",
                        "Steady adult female narrator, warm alto register",
                    ]
                elif tgt_f0 >= 208.0:
                    register_cues = [
                        style or "Bright, crisp adult mezzo-soprano voice, calm neutral narration",
                        "Clear, articulate adult female voice, studio reading",
                        "Poised higher-register adult female speaker, crisp broadcast tone",
                        "Natural bright adult female voice, neutral tone",
                    ]
                else:
                    register_cues = [style, "Calm, clear neutral voice", ""]

                max_tries = 4 if tgt_f0 > 50.0 else 2
                best_wav = b""
                best_f0 = 0.0
                best_dist = 1e9
                for attempt in range(max_tries):
                    cue = register_cues[attempt % len(register_cues)]
                    p_in = f"[{cue}] {raw_txt}" if cue else raw_txt
                    if p_in and p_in[-1] not in ".!?":
                        p_in = f"{p_in}."
                    wav_b = _http_post(
                        f"{base}/v1/audio/speech",
                        {
                            "model": drama3_engine.model_ref,
                            "input": p_in,
                            "voice": "default",
                            "response_format": "wav",
                            "temperature": 0.7 + 0.05 * attempt,
                        },
                        timeout_s=180.0,
                    )
                    f0_hz = _median_f0_hz_yin(wav_b)
                    if tgt_f0 <= 50.0:
                        return spk, wav_b, f0_hz
                    dist = abs(f0_hz - tgt_f0) if f0_hz > 50.0 else 500.0
                    if dist < best_dist or not best_wav:
                        best_wav, best_f0, best_dist = wav_b, f0_hz, dist
                    # Accept immediately once base anchor is within ±28 Hz of the speaker's actual natural pitch
                    if f0_hz > 50.0 and dist <= 28.0:
                        break
                return spk, best_wav, best_f0

            with recorder.span(stage="Stage 3 Voice", sub_stage=f"Fish Drama 3 stock anchors ({len(anchors)} spk)", engine=drama3_engine.name, phase="compute"):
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
        """Stage 3c Fish Audio Drama 3 44.1 kHz target->target synthesis with high-batch concurrency (up to 16 parallel)."""
        payload = await request.json()
        mw = _get_mw()
        refs = payload.get("refs") or {}
        jobs = payload.get("jobs") or []
        max_workers = max(1, min(32, int(payload.get("max_workers") or 16)))
        with gpu_lock:
            _prepare_for_engine("drama3", allow_qwen4_sleep=True)
            _ensure_drama3_awake()
            t0 = time.monotonic()
            out_b64: dict[str, str] = {}
            base = drama3_engine.base_url

            # Serve per-speaker reference WAVs on a tiny ephemeral localhost HTTP server (exact vllm-omni protocol)
            from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

            ref_tmp = Path(tempfile.mkdtemp(prefix="sgpu_d3_refs_"))
            ref_urls: dict[str, str] = {}
            for spk, entry in refs.items():
                if entry.get("wav_b64"):
                    fn = f"ref_{spk}.wav"
                    (ref_tmp / fn).write_bytes(base64.b64decode(entry["wav_b64"]))
                    ref_urls[spk] = fn

            class _QuietRefHandler(SimpleHTTPRequestHandler):
                def __init__(self_h, *a, **kw):
                    super().__init__(*a, directory=str(ref_tmp), **kw)

                def log_message(self_h, fmt, *a):
                    return

            httpd = ThreadingHTTPServer(("127.0.0.1", 0), _QuietRefHandler)
            ref_port = httpd.server_address[1]
            threading.Thread(target=httpd.serve_forever, daemon=True).start()

            def _synth_one(job: dict[str, Any]) -> tuple[str, bytes]:
                key = str(job["key"])
                spk = str(job["speaker_id"])
                ref = refs.get(spk) or {}
                formatted = mw._clean_text_for_drama3(str(job["text"]), str(job.get("delivery_style") or ""))
                body: dict[str, Any] = {
                    "model": drama3_engine.model_ref,
                    "input": formatted,
                    "voice": "default",
                    "response_format": "wav",
                    "temperature": 0.7,
                    "top_p": 0.85,
                }
                if spk in ref_urls:
                    body["ref_audio"] = f"http://127.0.0.1:{ref_port}/{ref_urls[spk]}"
                    body["ref_text"] = mw._clean_text_for_drama3(str(ref.get("ref_text") or ""), is_ref_text=True)
                wav_b = _http_post(f"{base}/v1/audio/speech", body, timeout_s=180.0)
                return key, wav_b

            try:
                with recorder.span(stage="Stage 3 Voice", sub_stage=f"Fish Drama 3 batch ({len(jobs)} clauses, w={max_workers})", engine=drama3_engine.name, phase="compute"):
                    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
                        for k, wb in pool.map(_synth_one, jobs):
                            out_b64[k] = base64.b64encode(wb).decode("ascii")
            finally:
                httpd.shutdown()
                shutil.rmtree(ref_tmp, ignore_errors=True)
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
            _prepare_for_engine("stems", allow_qwen4_sleep=False)
            if state["stems_seps"] is None:
                base_tmp = Path(tempfile.mkdtemp(prefix="colab_stems_"))
                state["stems_tmp"] = base_tmp
                state["stems_seps"] = mw._build_stems_separators(
                    gpu_key, str(base_tmp / "p1"), str(base_tmp / "p2")
                )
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
            ov_repo, ov_cfg, ov_ckpt = mw._ensure_openvoice_v2_weights(models_dir)
            ov_device = "cpu" if state["active_engine"] in ("qwen4", "drama3") else "cuda:0"
            with recorder.span(stage="Stage 3 Voice", sub_stage=f"OpenVoice v2 timbre adapt ({ov_device})", engine="openvoice_v2", phase="compute"):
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
        req_mode = str(payload.get("mode") or "fast_fp8_sage_compile")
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
            # Stage 5 Render: full unload of Qwen4/Drama3 so TBDub has clean headroom & zero cuMem contention
            _prepare_for_engine("tbdub", allow_qwen4_sleep=False)
            if state["tbdub_pipeline"] is None:
                with recorder.span(stage="Stage 5 Render", sub_stage="Load TBDub V1.1 Teacher + Wan2.2 VAE + HuBERT", engine="tbdub_teacher", phase="load"):
                    pipe, p_emb, _ = mw._load_tbdub_pipeline()
                    state["tbdub_pipeline"] = pipe
                    state["tbdub_prompt_emb"] = p_emb
            if state["tbdub_mode"] != req_mode:
                with recorder.span(stage="Stage 5 Render", sub_stage=f"Build FastDiT ({req_mode})", engine="tbdub_teacher", phase="load"):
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
            with recorder.span(stage="Stage 5 Render", sub_stage=f"TBDub V1.1 12-step render ({len(payload.get('local_render_jobs') or [])} spans)", engine="tbdub_teacher", phase="compute"):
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

    return app


def main() -> int:
    parser = argparse.ArgumentParser(description="DubSync Studio Single-GPU Open-Weight Worker")
    parser.add_argument("--models-dir", type=Path, default=Path("/content/drive/MyDrive/dubsync_models"))
    parser.add_argument("--jobs-dir", type=Path, default=Path("/tmp/dubsync_jobs"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--qwen4-url", default="", help="Optional external OpenAI-compatible VLM base URL")
    parser.add_argument("--qwen4-model", default="Qwen/Qwen4-35B-A3B-FP8")
    parser.add_argument("--qwen4-vllm-bin", default="vllm", help="Path to isolated vllm binary for Qwen4")
    parser.add_argument("--qwen4-port", type=int, default=8011)
    parser.add_argument("--qwen4-load-format", default="auto", help="vLLM --load-format (e.g. fastsafetensors or auto)")
    parser.add_argument("--no-qwen4-sleep", action="store_true", help="Disable vLLM --enable-sleep-mode")
    parser.add_argument("--qwen4-enforce-eager", action="store_true", help="Pass --enforce-eager to vLLM")
    parser.add_argument("--drama3-url", default="", help="Optional external /v1/audio/speech base URL")
    parser.add_argument("--drama3-model", default="fishaudio/drama-3")
    parser.add_argument("--drama3-vllm-bin", default="vllm", help="Path to isolated vllm-omni binary for Drama 3")
    parser.add_argument("--drama3-port", type=int, default=8012)
    parser.add_argument("--ensure-weights", action="store_true", help="Download/verify weights before starting server")
    parser.add_argument("--ensure-weights-only", action="store_true", help="Download/verify weights and exit")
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
        qwen4_load_format=args.qwen4_load_format,
        qwen4_sleep_mode=not args.no_qwen4_sleep,
        qwen4_enforce_eager=args.qwen4_enforce_eager,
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
