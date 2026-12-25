"""Stage 3c (GPU) — Native C++/CUDA `0xShug0/audio.cpp` engine for Fish Audio Drama 3.

Runs `Jmica/Drama-3-GGUF` V2 (`Q4_K` experts + `FP32` routers + `BF16` embed/head).
Memory settings (`moe_cpu_expert_layers`, `context_length`, `codec_window_frames`) come from `GPUProfile`.
Isolates the server in its own process group (`start_new_session=True`) so shutdown kills ONLY
`audiocpp_server` and never touches unrelated GPU processes on the host.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from libredub.gpu.timeline import GanttRecorder

if TYPE_CHECKING:
    from libredub.gpu.profile import GPUProfile


def _stop_proc_group(proc: subprocess.Popen[Any], *, grace_s: float = 5.0) -> None:
    """Terminate ONLY the child server's own process group (never touches unrelated host GPU jobs)."""
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            try:
                proc.wait(timeout=5.0)
            except Exception:
                pass


def _wait_http_ready(
    url: str,
    *,
    timeout_s: float = 300.0,
    proc: subprocess.Popen[Any],
    log_path: Path,
) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = ""
            if log_path.exists():
                tail = "\n" + log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
            raise RuntimeError(f"audiocpp_server exited prematurely with rc={proc.returncode}{tail}")
        try:
            with urllib.request.urlopen(url, timeout=3.0) as resp:
                if 200 <= resp.status < 300:
                    return
        except Exception:
            time.sleep(0.4)
    raise TimeoutError(f"Timed out waiting for audiocpp_server at {url} ({timeout_s:.0f}s)")


def clean_text_for_drama3(text: str, *, delivery_style: str = "") -> str:
    """Map Stage 2 angle-bracket vocal tags to Drama 3 native tags and optional prosody hint."""
    t = str(text or "").strip()
    if not t:
        return ""
    tag_map = {
        "laugh": "[laughing]",
        "chuckle": "[chuckle]",
        "sigh": "[sigh]",
        "gasp": "[gasp]",
        "breath": "[breath]",
        "short pause": "[pause]",
        "pause": "[pause]",
        "whisper": "[whisper]",
        "emphasis": "[emphasis]",
    }

    def _repl(m: re.Match[str]) -> str:
        key = re.sub(r"\s+", " ", m.group(1).strip().lower())
        return tag_map.get(key, "")

    t = re.sub(r"<\s*/\s*[^>]+>", "", t)
    t = re.sub(r"<\s*([^<>]{1,32})\s*>", _repl, t)
    t = re.sub(r"\s+", " ", t).strip()
    style = re.sub(r"[\[\]]", "", delivery_style).strip()
    if style and not t.lower().startswith(f"[{style.lower()}]"):
        t = f"[{style}] {t}"
    return t


@dataclass
class AudioCppDrama3Engine:
    """Native C++/CUDA GGML `audiocpp_server` engine for Fish Audio Drama 3."""

    model_path: str
    server_bin: str = "/usr/local/bin/audiocpp_server"
    port: int = 8012
    served_model_name: str = "fishaudio/drama-3"
    voice_dir: Path | None = None
    moe_cpu_expert_layers: int = 0
    context_length: int = 4096
    codec_window_frames: int = 0
    perf_mode: str = "cuda_perf"
    threads: int = field(default_factory=lambda: min(16, max(8, os.cpu_count() or 8)))
    temperature: float = 0.75
    top_p: float = 0.85
    top_k: int = 4097
    state: str = "unloaded"
    _proc: subprocess.Popen[Any] | None = field(default=None, init=False, repr=False)

    @classmethod
    def from_gpu_profile(
        cls,
        profile: "GPUProfile",
        *,
        model_path: str,
        server_bin: str = "/usr/local/bin/audiocpp_server",
        voice_dir: Path | None = None,
    ) -> "AudioCppDrama3Engine":
        return cls(
            model_path=model_path,
            server_bin=server_bin,
            voice_dir=voice_dir,
            moe_cpu_expert_layers=profile.drama3_moe_cpu_expert_layers,
            context_length=profile.drama3_context_length,
            codec_window_frames=profile.drama3_codec_window_frames,
        )

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def build_server_config(self) -> dict[str, Any]:
        session_options: dict[str, Any] = {
            "moe_cpu_expert_layers": int(self.moe_cpu_expert_layers),
            "fish_drama3.context_length": int(self.context_length),
            "fish_drama3.perf_mode": str(self.perf_mode),
        }
        if int(self.moe_cpu_expert_layers) > 0:
            # Read CPU-offloaded expert banks directly from the GGUF mmap (saves 5-12 GB host RAM & speeds boot)
            session_options["moe_cpu_expert_mmap"] = True
        if int(self.codec_window_frames) > 0:
            session_options["fish_drama3.codec_window_frames"] = int(self.codec_window_frames)
            session_options["fish_drama3.codec_overlap"] = True
        return {
            "host": "127.0.0.1",
            "port": int(self.port),
            "backend": "cuda",
            "threads": int(self.threads),
            "voice_dir": str(self.voice_dir or Path("/tmp/libredub_audiocpp_voices")),
            "models": [
                {
                    "id": self.served_model_name,
                    "family": "fish_drama3",
                    "path": str(self.model_path),
                    # `tts` also clones from `voice_ref` + `reference_text`; `clon` returned HTTP 400
                    # for requests without a reference.
                    "task": "tts",
                    "mode": "offline",
                    "session_options": session_options,
                    "default_request_options": {
                        "max_tokens": 1024,
                        "temperature": self.temperature,
                        "top_p": self.top_p,
                        "top_k": self.top_k,
                    },
                }
            ],
        }

    def build_command(self, cfg_path: Path, log_path: Path) -> list[str]:
        return [
            self.server_bin,
            "--config",
            str(cfg_path),
            "--log",
            "--log-file",
            str(log_path),
        ]

    def ensure_awake(self, recorder: GanttRecorder, *, timeout_s: float = 180.0) -> None:
        if self._proc is not None and self._proc.poll() is None and self.state == "awake":
            return
        if not Path(self.server_bin).exists():
            raise FileNotFoundError(f"audiocpp_server binary not found: {self.server_bin}")
        if not Path(self.model_path).exists():
            raise FileNotFoundError(f"Drama 3 GGUF model not found: {self.model_path}")

        self.unload(recorder)
        voice_dir = self.voice_dir or Path("/tmp/libredub_audiocpp_voices")
        voice_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = Path(f"/tmp/libredub_audiocpp_drama3_{self.port}.json")
        log_path = Path(f"/tmp/libredub_audiocpp_drama3_{self.port}.log")
        cfg_path.write_text(json.dumps(self.build_server_config(), indent=2), encoding="utf-8")

        env = dict(os.environ)
        env["AUDIOCPP_PERF_MODE"] = str(self.perf_mode)
        cmd = self.build_command(cfg_path, log_path)
        with recorder.span(
            stage="Stage 3 Voice",
            sub_stage="Cold start audio.cpp Drama 3",
            engine="audiocpp_drama3",
            phase="load",
        ):
            self._proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            _wait_http_ready(
                f"{self.base_url}/health",
                timeout_s=timeout_s,
                proc=self._proc,
                log_path=log_path,
            )
        self.state = "awake"

    def unload(self, recorder: GanttRecorder) -> None:
        if self._proc is None:
            return
        with recorder.span(
            stage="Swap",
            sub_stage="Unload audio.cpp Drama 3",
            engine="audiocpp_drama3",
            phase="unload",
        ):
            _stop_proc_group(self._proc)
            self._proc = None
            self.state = "unloaded"
            time.sleep(0.5)
