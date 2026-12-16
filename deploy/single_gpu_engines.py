"""Lean, Modular Single-GPU Engine Adapters for DubSync Studio (1 Strong Engine per Stage).

Each heavy GPU stage runs as its own isolated process/venv behind a standard local HTTP boundary
so you can iterate on or replace any single stage without rebuilding a monolithic image:

  1. Prepare (in-process core venv): 3-pass RoFormer + Resemble-Enhance || 25 fps BT.709 normalize
     -> 25 fps GPU RetinaFace-R34 + OC-SORT + Light-ASD + Whisper-large-v3-turbo + SpeechBrain ECAPA.
  2. Director & Vision Tiebreak (`VLLMDirectorEngine` on :8011, OpenAI `/v1/chat/completions`):
     `Qwen/Qwen4-35B-A3B-FP8` via vLLM with `--load-format fastsafetensors`, trimmed CUDA graphs
     `[1, 2, 4]`, persistent NVMe cache, and `--enable-sleep-mode` (`POST /sleep?level=1` hibernates
     VRAM -> host RAM in ~2-3s; `POST /wake_up` resumes in ~1-3s). Pass `--qwen4-url` to swap in
     any external OpenAI-compatible VLM without touching this worker.
  3. Voice (`VLLMOmniDrama3Engine` on :8012, OpenAI `/v1/audio/speech` + OpenVoice v2 MIT 131 MB):
     `fishaudio/drama-3` via `vllm-omni` with auto-patched `fish_omni_fastboot.yaml`
     (`fish_speech_dac_cuda_graphs: false`, `max_num_seqs: 16`, `cudagraph_capture_sizes: [1,2,4,8,16]`).
     Pass `--drama3-url` to swap in any external `/v1/audio/speech` server.
  4. Render (core venv): `TBDub V1.1` Teacher 12-step FP8+Sage with persistent `TORCHINDUCTOR_CACHE_DIR`
     on NVMe (`torch.compile` cached across restarts) + chunked causal `Wan2.2_VAE` (`chunk_t=12`) + `V3_CRISP`.

Also provides `GanttRecorder` for exact millisecond-level `(stage, sub_stage, engine, phase, start_s, end_s, vram_gb)`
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
    """Query total GPU 0 VRAM used across all processes (including vLLM / vLLM-Omni subprocesses)."""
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
            "phase": phase,  # "load" | "compute" | "sleep" | "wake" | "unload" | "remux"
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


@dataclass
class VLLMDirectorEngine:
    """Isolated vLLM process for Qwen4-35B-A3B-FP8 (trimmed CUDA graphs + fastsafetensors + Sleep Mode Level 1)."""

    model_ref: str = "Qwen/Qwen4-35B-A3B-FP8"
    served_model_name: str = "Qwen/Qwen4-35B-A3B-FP8"
    vllm_bin: str = "vllm"
    port: int = 8011
    external_url: str = ""
    max_model_len: int = 65536
    gpu_memory_utilization: float = 0.85
    cudagraph_capture_sizes: tuple[int, ...] = (1, 2, 4, 8)
    load_format: str = "auto"  # set to "fastsafetensors" when installed
    enable_sleep_mode: bool = True
    enforce_eager: bool = False
    enable_mtp: bool = True
    cache_dir: Path | None = None
    name: str = "vllm_qwen4"
    state: str = "unloaded"
    _proc: subprocess.Popen[Any] | None = field(default=None, init=False, repr=False)
    _log_path: Path | None = field(default=None, init=False, repr=False)

    @property
    def base_url(self) -> str:
        if self.external_url.strip():
            return self.external_url.rstrip("/")
        return f"http://127.0.0.1:{self.port}/v1"

    def _build_command_for(
        self,
        *,
        load_format: str,
        enable_mtp: bool,
        fp8_kv_mtp_share: bool,
        enable_sleep_mode: bool,
        enforce_eager: bool,
    ) -> list[str]:
        comp_cfg = json.dumps({"cudagraph_capture_sizes": list(self.cudagraph_capture_sizes)})
        cmd = [
            self.vllm_bin,
            "serve",
            self.model_ref,
            "--served-model-name",
            self.served_model_name,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--max-model-len",
            str(self.max_model_len),
            "--gpu-memory-utilization",
            str(self.gpu_memory_utilization),
            "--enable-prefix-caching",
            "--disable-flashinfer-autotune",
            "--reasoning-parser",
            "qwen4",
            "--limit-mm-per-prompt",
            '{"image": 160}',
            "--trust-remote-code",
        ]
        if fp8_kv_mtp_share:
            cmd.extend(
                [
                    "--kv-cache-dtype",
                    "fp8",
                    "--attention-config.indexer_kv_dtype",
                    "fp8",
                    "--speculative-config",
                    '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}',
                ]
            )
        elif enable_mtp:
            cmd.extend(["--speculative-config", '{"method":"mtp","num_speculative_tokens":3}'])
        if load_format and load_format != "auto":
            cmd.extend(["--load-format", load_format])
        if enforce_eager:
            cmd.append("--enforce-eager")
        else:
            cmd.extend(["--compilation-config", comp_cfg])
        if enable_sleep_mode:
            cmd.append("--enable-sleep-mode")
        return cmd

    def build_command(self) -> list[str]:
        return self._build_command_for(
            load_format=self.load_format,
            enable_mtp=self.enable_mtp,
            fp8_kv_mtp_share=self.enable_mtp,
            enable_sleep_mode=self.enable_sleep_mode,
            enforce_eager=self.enforce_eager,
        )

    def ensure_awake(self, recorder: GanttRecorder, *, stage: str = "Stage 2 Direct") -> None:
        if self.external_url.strip():
            self.state = "awake"
            return
        if self.state == "awake" and self._proc is not None and self._proc.poll() is None:
            return
        if self.state == "sleeping" and self._proc is not None and self._proc.poll() is None:
            with recorder.span(stage=stage, sub_stage="Qwen4 wake_up (RAM->VRAM)", engine=self.name, phase="wake"):
                _http_post(f"http://127.0.0.1:{self.port}/wake_up", timeout_s=120.0)
                self.state = "awake"
            return

        self.unload(recorder)
        env = dict(os.environ)
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            env.setdefault("VLLM_CACHE_ROOT", str(self.cache_dir / "vllm"))
            env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(self.cache_dir / "inductor"))
            env.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
        self._log_path = Path(tempfile.gettempdir()) / f"dubsync_{self.name}_{self.port}.log"

        profiles = [
            (
                f"Qwen4 vLLM boot (fp8_kv_mtp, sleep={self.enable_sleep_mode})",
                self.load_format,
                self.enable_mtp,
                self.enable_mtp,
                self.enable_sleep_mode,
                self.enforce_eager,
            ),
            (
                f"Qwen4 vLLM boot (standard_mtp, sleep={self.enable_sleep_mode})",
                "auto",
                True,
                False,
                self.enable_sleep_mode,
                self.enforce_eager,
            ),
            (
                "Qwen4 vLLM boot (safe_minimal)",
                "auto",
                False,
                False,
                False,
                False,
            ),
        ]
        seen_cfg: set[tuple[str, bool, bool, bool, bool]] = set()
        unique_profiles = []
        for label, lf, mtp, fp8_kv, slp, eager in profiles:
            key = (lf, mtp, fp8_kv, slp, eager)
            if key not in seen_cfg:
                seen_cfg.add(key)
                unique_profiles.append((label, lf, mtp, fp8_kv, slp, eager))

        last_err: Exception | None = None
        for label, lf, mtp, fp8_kv, slp, eager in unique_profiles:
            run_env = dict(env)
            if slp:
                run_env["VLLM_SERVER_DEV_MODE"] = "1"
            cmd = self._build_command_for(
                load_format=lf,
                enable_mtp=mtp,
                fp8_kv_mtp_share=fp8_kv,
                enable_sleep_mode=slp,
                enforce_eager=eager,
            )
            log_f = open(self._log_path, "wb")
            try:
                with recorder.span(stage=stage, sub_stage=label, engine=self.name, phase="load"):
                    self._proc = subprocess.Popen(cmd, env=run_env, stdout=log_f, stderr=subprocess.STDOUT)
                    _wait_http_ready(
                        f"http://127.0.0.1:{self.port}/health",
                        proc=self._proc,
                        timeout_s=480.0,
                        log_path=self._log_path,
                    )
                    self.enable_sleep_mode = slp
                    self.state = "awake"
                    return
            except Exception as exc:
                last_err = exc
                print(f"[VLLMDirectorEngine] Profile '{label}' failed: {exc}", flush=True)
                _stop_proc(self._proc)
                self._proc = None
                self.state = "unloaded"
            finally:
                log_f.close()
        assert last_err is not None
        raise last_err

    def sleep_or_unload(self, recorder: GanttRecorder, *, prefer_sleep: bool = True) -> None:
        if self.external_url.strip():
            return
        if self.state != "awake" or self._proc is None or self._proc.poll() is not None:
            return
        if prefer_sleep and self.enable_sleep_mode:
            try:
                with recorder.span(
                    stage="Swap",
                    sub_stage="Qwen4 sleep level=1 (VRAM->RAM)",
                    engine=self.name,
                    phase="sleep",
                ):
                    _http_post(f"http://127.0.0.1:{self.port}/sleep?level=1", timeout_s=60.0)
                    self.state = "sleeping"
                return
            except Exception:
                pass
        self.unload(recorder)

    def unload(self, recorder: GanttRecorder) -> None:
        if self.external_url.strip():
            return
        if self._proc is not None:
            with recorder.span(stage="Swap", sub_stage="Qwen4 unload", engine=self.name, phase="unload"):
                _stop_proc(self._proc)
                self._proc = None
                self.state = "unloaded"

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        reasoning_effort: str = "low",
        max_tokens: int = 16384,
        temperature: float | None = None,
        top_p: float | None = None,
    ) -> dict[str, Any]:
        is_thinking = reasoning_effort != "off"
        eff_temp = (0.6 if is_thinking else 0.25) if temperature is None else float(temperature)
        eff_top_p = (0.95 if is_thinking else 0.80) if top_p is None else float(top_p)
        t0 = time.monotonic()
        raw = _http_post(
            f"{self.base_url}/chat/completions",
            {
                "model": self.served_model_name,
                "messages": messages,
                "max_tokens": int(max_tokens),
                "temperature": eff_temp,
                "top_p": eff_top_p,
                "chat_template_kwargs": {
                    "enable_thinking": is_thinking,
                    **({"reasoning_effort": reasoning_effort} if is_thinking else {}),
                },
            },
            timeout_s=360.0,
        )
        data = json.loads(raw.decode("utf-8"))
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        usage = data.get("usage") or {}
        return {
            "content": str(msg.get("content") or ""),
            "reasoning": str(msg.get("reasoning") or msg.get("reasoning_content") or ""),
            "finish_reason": str(choice.get("finish_reason") or ""),
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "wall_s": round(time.monotonic() - t0, 2),
            "usd": 0.0,
        }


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
    """Isolated vLLM-Omni process for Fish Audio Drama 3 with fastboot-patched `fish_omni_fastboot.yaml`."""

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
        # Note: `find_and_patch_fish_omni_fastboot_yaml()` already patches `vllm_omni/deploy/fish_omni.yaml`
        # in-place (the exact file auto-loaded by `vllm serve ... --omni`); passing it to `--stage-configs-path`
        # breaks vllm-omni's stage_list YAML schema.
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
            env.setdefault("VLLM_CACHE_ROOT", str(self.cache_dir / "vllm_omni"))
            env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(self.cache_dir / "inductor"))
            env.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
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

    def sleep_or_unload(self, recorder: GanttRecorder, *, prefer_sleep: bool = True) -> None:
        del prefer_sleep
        self.unload(recorder)

    def unload(self, recorder: GanttRecorder) -> None:
        if self.external_url.strip():
            return
        if self._proc is not None:
            with recorder.span(stage="Swap", sub_stage="Fish Drama 3 unload", engine=self.name, phase="unload"):
                _stop_proc(self._proc)
                self._proc = None
                self.state = "unloaded"
