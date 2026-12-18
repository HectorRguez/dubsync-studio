"""Single-GPU Engine Adapter for DubSync Studio (`0xShug0/audio.cpp` + `GanttRecorder`).

Gemini 4 Hydrogen handles Stage 2 (native audio+video Director), Pass-2 feedback, and Stage 4
(Vision Tiebreak) via Vertex AI, keeping the single 24-32 GB+ GPU focused on heavy media stages:

  1. Prepare: 3-pass RoFormer + Resemble-Enhance (with 50 ms +6 dB SNR reference gate & 10 Hz
     vocal RMS envelope) || 25 fps BT.709 normalize -> 25 fps GPU RetinaFace-R34 + OC-SORT + Light-ASD.
  2. Voice (`AudioCppDrama3Engine` on :8012, OpenAI `/v1/audio/speech` + OpenVoice v2 MIT 131 MB):
     Native C++/CUDA `0xShug0/audio.cpp` (`audiocpp_server`, `cuda_perf`) running `Jmica/Drama-3-GGUF`
     V2 (`Q4_K` experts + `FP32` routers + `BF16` embed/head, `24.98 GiB` peak VRAM on 32 GB GPUs;
     `moe_cpu_expert_layers=5, context_length=2048` on 24 GB GPUs). Stays HOT in VRAM across
     Hydrogen Pass-2 feedback (~6s) for zero second reboot.
  3. Render: `TBDub V1.1` Teacher `"fast"` setup (`8` steps, `sigma_shift=5.0`, Scheduled 3->2->1 CFG
     = `17 NFEs`, chunked full `Wan2.2_VAE` decode, `INT8 W8A8` + `SageAttention 2++` +
     `torch.compile(max-autotune-no-cudagraphs)`, `<= 18.9 GiB` peak VRAM) + `V3_CRISP` (eye-protected).

Also provides `GanttRecorder` for exact millisecond `(stage, sub_stage, engine, phase, start_s, end_s, vram_gb)`
timeline telemetry.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import tempfile
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _nvidia_smi_used_gb() -> float:
    """Query total GPU 0 VRAM used across all processes (including native CUDA subprocesses)."""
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


def _stop_proc(proc: subprocess.Popen[Any] | None, *, reap_gpu_children: bool = False) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is None:
            try:
                pgid = os.getpgid(proc.pid)
                os.killpg(pgid, signal.SIGTERM)
            except Exception:
                proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                try:
                    pgid = os.getpgid(proc.pid)
                    os.killpg(pgid, signal.SIGKILL)
                except Exception:
                    proc.kill()
                proc.wait(timeout=5)
    except Exception:
        pass
    if reap_gpu_children:
        my_pid = os.getpid()
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                    text=True,
                    timeout=3.0,
                )
                pids = [int(p.strip()) for p in out.splitlines() if p.strip().isdigit() and int(p.strip()) != my_pid]
                if not pids:
                    break
                for pid in pids:
                    try:
                        os.kill(pid, sig)
                    except Exception:
                        pass
                time.sleep(1.5)
            except Exception:
                break


def _wait_http_ready(
    url: str,
    *,
    proc: subprocess.Popen[Any] | None = None,
    timeout_s: float = 120.0,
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
            time.sleep(0.5)
    raise TimeoutError(f"Timed out waiting for engine at {url} ({timeout_s:.0f}s)")


def _http_post(url: str, payload: dict[str, Any] | None = None, *, timeout_s: float = 240.0) -> bytes:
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
                return False

        return _SpanCtx()

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._events)


@dataclass
class AudioCppDrama3Engine:
    """Native C++/CUDA GGML `audiocpp_server` engine for Fish Audio Drama 3 (24-32 GB+ GPUs).

    Runs `Jmica/Drama-3-GGUF` V2 (`78e5ab7`) `Q4_K` experts + `FP32` routers + `BF16` embed/head +
    `Q8_0` backbone + `FP16` audio tower/DAC (`24.98 GiB` peak VRAM 100% GPU-resident on 32 GB GPUs,
    or `moe_cpu_expert_layers=5, context_length=2048` on 24 GB GPUs; `15.7s` cold / `1.4s` warm load,
    `4.53x-4.76x RT` single-stream) with FP8-parity prosody and intonation.
    """

    model_path: str
    server_bin: str = "/opt/audio.cpp/build/bin/audiocpp_server"
    port: int = 8012
    served_model_name: str = "fishaudio/drama-3"
    voice_dir: Path | None = None
    perf_mode: str = "cuda_perf"
    moe_cpu_expert_layers: int = 0
    context_length: int = 4096
    threads: int = field(default_factory=lambda: min(16, max(8, os.cpu_count() or 8)))
    temperature: float = 0.75
    top_p: float = 0.85
    top_k: int = 4097
    name: str = "audiocpp_drama3"
    state: str = "unloaded"
    _proc: subprocess.Popen[Any] | None = field(default=None, init=False, repr=False)
    _cfg_path: Path | None = field(default=None, init=False, repr=False)
    _log_path: Path | None = field(default=None, init=False, repr=False)

    @classmethod
    def for_vram_gb(
        cls,
        vram_gb: float,
        *,
        model_path: str,
        server_bin: str = "/opt/audio.cpp/build/bin/audiocpp_server",
        port: int = 8012,
        voice_dir: Path | None = None,
    ) -> "AudioCppDrama3Engine":
        """Build an `AudioCppDrama3Engine` sized automatically for 24 GB vs 32 GB+ GPUs."""
        is_24gb = vram_gb < 28.0
        return cls(
            model_path=model_path,
            server_bin=server_bin,
            port=port,
            voice_dir=voice_dir,
            moe_cpu_expert_layers=5 if is_24gb else 0,
            context_length=2048 if is_24gb else 4096,
        )

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def api_model_name(self) -> str:
        return self.served_model_name.strip() or "fishaudio/drama-3"

    def build_server_config(self) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "host": "127.0.0.1",
            "port": self.port,
            "backend": "cuda",
            "threads": self.threads,
            "models": [
                {
                    "id": self.api_model_name,
                    "family": "fish_drama3",
                    "path": str(Path(self.model_path)),
                    "task": "clon",
                    "mode": "offline",
                    "session_options": {
                        "moe_cpu_expert_layers": self.moe_cpu_expert_layers,
                        "fish_drama3.context_length": self.context_length,
                        "fish_drama3.perf_mode": self.perf_mode,
                    },
                    "default_request_options": {
                        "max_tokens": 1024,
                        "temperature": self.temperature,
                        "top_p": self.top_p,
                        "top_k": self.top_k,
                    },
                }
            ],
        }
        if self.voice_dir is not None:
            cfg["voice_dir"] = str(self.voice_dir)
        return cfg

    def build_command(self, config_path: Path, log_path: Path) -> list[str]:
        return [
            self.server_bin,
            "--config",
            str(config_path),
            "--log",
            "--log-file",
            str(log_path),
        ]

    def ensure_awake(self, recorder: GanttRecorder, *, stage: str = "Stage 3 Voice") -> None:
        if self.state == "awake" and self._proc is not None and self._proc.poll() is None:
            return
        self.unload(recorder)
        tmp = Path(tempfile.gettempdir())
        self._cfg_path = tmp / f"dubsync_{self.name}_{self.port}.json"
        self._log_path = tmp / f"dubsync_{self.name}_{self.port}.log"
        self._cfg_path.write_text(json.dumps(self.build_server_config(), indent=2), encoding="utf-8")
        with recorder.span(stage=stage, sub_stage="Fish Drama 3 audio.cpp CUDA boot", engine=self.name, phase="load"):
            self._proc = subprocess.Popen(
                self.build_command(self._cfg_path, self._log_path),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            _wait_http_ready(
                f"http://127.0.0.1:{self.port}/health",
                proc=self._proc,
                timeout_s=120.0,
                log_path=self._log_path,
            )
            self.state = "awake"

    def unload(self, recorder: GanttRecorder) -> None:
        if self._proc is not None:
            with recorder.span(stage="Swap", sub_stage="Fish Drama 3 audio.cpp unload", engine=self.name, phase="unload"):
                _stop_proc(self._proc, reap_gpu_children=True)
                self._proc = None
                self.state = "unloaded"
