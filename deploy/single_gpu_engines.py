"""Lean, Modular Single-GPU Engine Adapters for DubSync Studio (Hydrogen Director + 1x GPU).

Gemini 4 Hydrogen handles Stage 2 (native audio+video Director), Pass-2 feedback, and Stage 4
(Vision Tiebreak) via Vertex AI, keeping the local/cloud GPU 100% focused on heavy media stages:

  1. Prepare (core venv): 3-pass RoFormer + Resemble-Enhance || 25 fps BT.709 normalize
     -> 25 fps GPU RetinaFace-R34 + OC-SORT + Light-ASD.
  2. Voice (`VLLMOmniDrama3Engine` on :8012, OpenAI `/v1/audio/speech` + OpenVoice v2 MIT 131 MB):
     `fishaudio/drama-3` via `vllm-omni` with in-place patched `fish_omni.yaml`
     (`fish_speech_dac_cuda_graphs: false`, `max_num_seqs: 32`, `cudagraph_capture_sizes: [1..32]`).
     Because Hydrogen Pass-2 feedback runs in the cloud (~6s), Fish Drama 3 stays HOT in VRAM
     across Pass-1 and Pass-2 (zero second reboot!).
  3. Render (core venv): `TBDub V1.1` Teacher 12-step FP8+Sage with persistent `TORCHINDUCTOR_CACHE_DIR`
     on NVMe/volume (`torch.compile` cached across restarts) + chunked causal `Wan2.2_VAE` + `V3_CRISP`.

Also provides `GanttRecorder` for exact millisecond `(stage, sub_stage, engine, phase, start_s, end_s, vram_gb)`
timeline telemetry exposed via `GET /timeline`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _nvidia_smi_used_gb() -> float:
    """Query total GPU 0 VRAM used across all processes (including vLLM-Omni subprocesses)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2.0,
        ).strip()
        if out:
            return round(float(out.splitlines()[0].strip()) / 1024.0, 2)
    except Exception:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.memory_reserved(0) / (1024**3), 2)
    except Exception:
        pass
    return 0.0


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


def _wait_http_ready(
    url: str,
    *,
    proc: subprocess.Popen[Any] | None = None,
    timeout_s: float = 420.0,
    log_path: Path | None = None,
) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            tail = ""
            if log_path and log_path.exists():
                tail = "\n".join(log_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-25:])
            raise RuntimeError(f"Managed engine exited early (rc={proc.returncode}).\n{tail}")
        try:
            with urllib.request.urlopen(url, timeout=3.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.75)
    raise TimeoutError(f"Timed out waiting for engine at {url} ({timeout_s:.0f}s)")


def _http_post(url: str, payload: dict[str, Any] | None = None, *, timeout_s: float = 300.0) -> bytes:
    data = json.dumps(payload).encode("utf-8") if payload is not None else b""
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return resp.read()


class GanttRecorder:
    """Thread-safe millisecond-accurate timeline recorder for single-GPU Gantt profiling."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._t0 = time.monotonic()
        self._events: list[dict[str, Any]] = []

    def reset(self) -> None:
        with self._lock:
            self._t0 = time.monotonic()
            self._events.clear()

    def now_s(self) -> float:
        return round(time.monotonic() - self._t0, 3)

    def record(
        self,
        *,
        stage: str,
        sub_stage: str,
        engine: str,
        phase: str,
        start_s: float,
        end_s: float,
        vram_gb: float | None = None,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ev = {
            "stage": stage,
            "sub_stage": sub_stage,
            "engine": engine,
            "phase": phase,  # "load" | "compute" | "unload" | "remux"
            "start_s": round(start_s, 3),
            "end_s": round(end_s, 3),
            "duration_s": round(max(0.0, end_s - start_s), 3),
            "vram_gb": round(float(vram_gb), 2) if vram_gb is not None else _nvidia_smi_used_gb(),
            "meta": dict(meta or {}),
        }
        with self._lock:
            self._events.append(ev)
        return ev

    def span(self, *, stage: str, sub_stage: str, engine: str, phase: str, meta: dict[str, Any] | None = None):
        recorder = self

        class _SpanCtx:
            def __enter__(self_ctx):
                self_ctx._s0 = recorder.now_s()
                return self_ctx

            def __exit__(self_ctx, _exc_type, _exc, _tb):
                recorder.record(
                    stage=stage,
                    sub_stage=sub_stage,
                    engine=engine,
                    phase=phase,
                    start_s=self_ctx._s0,
                    end_s=recorder.now_s(),
                    meta=meta,
                )

        return _SpanCtx()

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._events)


def find_and_patch_fish_omni_fastboot_yaml(vllm_bin: str, out_path: Path, patch_fn: Any) -> Path | None:
    """Locate `fish_omni.yaml` inside the `vllm-omni` venv, patch it in-place and save a copy."""
    try:
        py_bin = Path(vllm_bin).parent / "python"
        if not py_bin.exists():
            py_bin = Path(sys.executable)
        probe = subprocess.check_output(
            [
                str(py_bin),
                "-c",
                "import vllm_omni, pathlib; p = list(pathlib.Path(vllm_omni.__file__).parent.rglob('fish_omni.yaml')); print(p[0] if p else '')",
            ],
            text=True,
            timeout=15.0,
        ).strip()
        if probe and Path(probe).exists():
            orig_p = Path(probe)
            orig = orig_p.read_text(encoding="utf-8")
            patched = patch_fn(orig)
            if patched != orig:
                try:
                    orig_p.write_text(patched, encoding="utf-8")
                except Exception:
                    pass
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(patched, encoding="utf-8")
            return out_path
    except Exception:
        pass
    return None


@dataclass
class VLLMOmniDrama3Engine:
    """Isolated vLLM-Omni process for Fish Audio Drama 3 with in-place patched `fish_omni.yaml`."""

    model_ref: str = "fishaudio/drama-3"
    vllm_bin: str = "vllm"
    port: int = 8012
    external_url: str = ""
    stage_configs_path: Path | None = None
    cache_dir: Path | None = None
    name: str = "vllm_omni_drama3"
    state: str = "unloaded"
    _proc: subprocess.Popen[Any] | None = field(default=None, init=False, repr=False)
    _log_path: Path | None = field(default=None, init=False, repr=False)

    @property
    def base_url(self) -> str:
        if self.external_url.strip():
            return self.external_url.rstrip("/")
        return f"http://127.0.0.1:{self.port}"

    def build_command(self) -> list[str]:
        # `find_and_patch_fish_omni_fastboot_yaml()` already patches `vllm_omni/deploy/fish_omni.yaml`
        # in-place (auto-loaded by `vllm serve ... --omni`); never pass it to `--stage-configs-path`.
        return [
            self.vllm_bin,
            "serve",
            self.model_ref,
            "--omni",
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
        ]

    def ensure_awake(self, recorder: GanttRecorder, *, stage: str = "Stage 3 Voice") -> None:
        if self.external_url.strip():
            self.state = "awake"
            return
        if self.state == "awake" and self._proc is not None and self._proc.poll() is None:
            return
        self.unload(recorder)
        env = dict(os.environ)
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            env["VLLM_CACHE_ROOT"] = str(self.cache_dir)
            env["TORCHINDUCTOR_CACHE_DIR"] = str(self.cache_dir / "inductor")
            env["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "1"
        self._log_path = Path(tempfile.gettempdir()) / f"dubsync_{self.name}_{self.port}.log"
        log_f = open(self._log_path, "wb")
        label = "Fish Drama 3 fastboot (patched YAML)" if self.stage_configs_path else "Fish Drama 3 vllm-omni boot"
        with recorder.span(stage=stage, sub_stage=label, engine=self.name, phase="load"):
            self._proc = subprocess.Popen(self.build_command(), env=env, stdout=log_f, stderr=subprocess.STDOUT)
            _wait_http_ready(
                f"http://127.0.0.1:{self.port}/health",
                proc=self._proc,
                timeout_s=360.0,
                log_path=self._log_path,
            )
            self.state = "awake"

    def unload(self, recorder: GanttRecorder) -> None:
        if self.external_url.strip():
            return
        if self._proc is not None:
            with recorder.span(stage="Swap", sub_stage="Fish Drama 3 unload", engine=self.name, phase="unload"):
                _stop_proc(self._proc)
                self._proc = None
                self.state = "unloaded"
