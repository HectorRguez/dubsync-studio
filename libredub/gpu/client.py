"""Client for the GPU worker: in-process on a local CUDA GPU, or JSON over HTTP (no `pickle`)."""

from __future__ import annotations

import atexit
import http.client
import json
import os
import signal
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from libredub.config import Settings
from libredub.gpu.wire import _b64d, _b64e, _from_json_safe


class _KeepAlive:
    """TCP keepalive: the worker sends nothing until a stage ends, so only probes reveal a dead connection."""

    def connect(self) -> None:
        super().connect()
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        # Probe after a minute: the default of two hours is too late, also for routers that drop idle connections.
        idle_option = socket.TCP_KEEPIDLE if hasattr(socket, "TCP_KEEPIDLE") else socket.TCP_KEEPALIVE  # macOS
        self.sock.setsockopt(socket.IPPROTO_TCP, idle_option, 60)


class _HTTPConnection(_KeepAlive, http.client.HTTPConnection):
    pass


class _HTTPSConnection(_KeepAlive, http.client.HTTPSConnection):
    pass


class _KeepAliveHandler(urllib.request.HTTPHandler, urllib.request.HTTPSHandler):
    def http_open(self, req: urllib.request.Request) -> http.client.HTTPResponse:
        return self.do_open(_HTTPConnection, req)

    def https_open(self, req: urllib.request.Request) -> http.client.HTTPResponse:
        return self.do_open(_HTTPSConnection, req)


@dataclass
class GPUClient:
    """`_worker` (in-process or a test stub) wins over `worker_url` (`POST {worker_url}/rpc`)."""

    worker_url: str = ""
    worker_token: str = ""
    backend_name: str = "local_gpu"
    _worker: Any = None

    def _rpc(self, action: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.worker_url}/rpc"
        headers = {"Content-Type": "application/json"}
        if self.worker_token:
            headers["Authorization"] = f"Bearer {self.worker_token}"
        body = json.dumps({"action": action, "payload": payload}).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        done_evt = threading.Event()
        t_rpc = time.monotonic()

        def _heartbeat() -> None:
            while not done_evt.wait(30.0):
                elapsed = int(round(time.monotonic() - t_rpc))
                print(
                    f"[libredub] GPU worker '{action}' still running ({elapsed}s elapsed; first run downloads model weights)...",
                    file=sys.stderr,
                    flush=True,
                )

        hb = threading.Thread(target=_heartbeat, daemon=True)
        hb.start()
        try:
            # No timeout: seven minutes of video already take about 30 minutes to render on an RTX 5090.
            with urllib.request.build_opener(_KeepAliveHandler).open(req) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:4000]
            raise RuntimeError(f"GPU worker HTTP {exc.code} on '{action}': {detail}") from exc
        except (OSError, http.client.HTTPException) as exc:
            # The worker refuses a wrong token without reading the body, which cuts a large upload off before
            # the 401 can be read. A tiny request that starts nothing gets that answer.
            if isinstance(getattr(exc, "reason", exc), (BrokenPipeError, ConnectionResetError)) and action != "preload":
                try:
                    self._rpc("preload", {"target": ""})
                except RuntimeError as probe:
                    if "HTTP 401" in str(probe):
                        raise
            raise RuntimeError(f"Connection to the GPU worker at {self.worker_url} failed during '{action}': {exc}") from exc
        finally:
            done_evt.set()
        return json.loads(raw)

    def _rpc_with_staged_video(
        self, action: str, payload: dict[str, Any], video_field: str, video_bytes: bytes
    ) -> dict[str, Any]:
        """Use the media Stage 1 staged on the worker; upload the video only if the worker lost it (restart)."""
        try:
            return self._rpc(action, payload)
        except RuntimeError as exc:
            if not video_bytes or "missing for job" not in str(exc).lower():
                raise
        return self._rpc(action, {**payload, video_field: _b64e(video_bytes)})

    def prepare(
        self,
        video_bytes: bytes,
        *,
        stage_job_id: str,
        transcribe: bool = False,
        source_lang: str = "",
        bg_wav_out_path: Path | None = None,
    ) -> tuple[bytes, dict[str, Any], dict[str, Any]]:
        """Run Stage 1. Only an in-process worker writes `bg_wav_out_path`; it then returns no FLAC bytes."""
        if self._worker is not None:
            return self._worker.prepare_media_and_stems(
                video_bytes,
                stage_job_id=stage_job_id,
                transcribe=transcribe,
                source_lang=source_lang,
                bg_wav_out_path=bg_wav_out_path,
            )
        payload = {
            "stage_job_id": stage_job_id,
            "video_b64": _b64e(video_bytes),
            "transcribe": transcribe,
            "source_lang": source_lang,
        }
        out = self._rpc("prepare", payload)
        return (
            _b64d(out["bg_flac_b64"]),
            dict(out["stems_stats"]),
            _from_json_safe(out["raw_tracks"]),
        )

    def convert_voices(
        self,
        speaker_ref_windows: dict[str, list[list[float]]],
        clips_by_speaker: dict[str, list[tuple[str, bytes]]],
        *,
        stage_job_id: str,
        fallback_video_bytes: bytes = b"",
    ) -> tuple[dict[str, bytes], dict[str, Any]]:
        if self._worker is not None:
            return self._worker.convert_voices_batch(
                speaker_ref_windows,
                clips_by_speaker,
                stage_job_id=stage_job_id,
                fallback_video_bytes=fallback_video_bytes,
            )
        payload: dict[str, Any] = {
            "speaker_ref_windows": speaker_ref_windows,
            "clips_by_speaker": {
                spk: [(k, _b64e(b)) for k, b in pairs]
                for spk, pairs in clips_by_speaker.items()
            },
            "stage_job_id": stage_job_id,
        }
        out = self._rpc_with_staged_video("convert_voices", payload, "fallback_video_b64", fallback_video_bytes)
        converted = {k: _b64d(v) for k, v in out["converted_b64"].items()}
        return converted, dict(out["stats"])

    def synthesize_drama3(
        self,
        refs: dict[str, dict[str, Any]],
        jobs: list[dict[str, Any]],
    ) -> tuple[dict[str, bytes], dict[str, Any]]:
        if self._worker is not None:
            return self._worker.synthesize_drama3_batch(refs, jobs)
        refs_payload = {
            spk: {"wav_b64": _b64e(info.get("wav_bytes") or b""), "text": str(info.get("text") or "")}
            for spk, info in refs.items()
        }
        out = self._rpc("synthesize_drama3", {"refs": refs_payload, "jobs": jobs})
        wavs = {k: _b64d(v) for k, v in out["wavs_b64"].items()}
        return wavs, dict(out["stats"])

    def render(
        self,
        render_jobs: list[dict[str, Any]],
        audio_bytes_map: dict[str, bytes],
        *,
        stage_job_id: str,
        video_bytes: bytes = b"",
        export_alpha_overlays: bool = False,
        source_fps_str: str = "",
    ) -> tuple[bytes, dict[str, Any]]:
        if self._worker is not None:
            return self._worker.run_lipsync_slice(
                video_bytes,
                render_jobs,
                audio_bytes_map,
                stage_job_id=stage_job_id,
                export_alpha_overlays=export_alpha_overlays,
                source_fps_str=source_fps_str,
            )

        payload = {
            "render_jobs": render_jobs,
            "audio_bytes_map_b64": {k: _b64e(v) for k, v in audio_bytes_map.items()},
            "stage_job_id": stage_job_id,
            "export_alpha_overlays": bool(export_alpha_overlays),
            "source_fps_str": str(source_fps_str or ""),
        }
        out = self._rpc_with_staged_video("render", payload, "video_b64", video_bytes)
        return _b64d(out["mp4_b64"]), dict(_from_json_safe(out["stats"]))

    def preload(self, target: str) -> bool:
        """Hint the worker to asynchronously warm an engine (`drama3` or `tbdub`) while CPU/API stages run."""
        if self._worker is not None:
            return self._worker.preload_engine(target)
        try:
            return bool(self._rpc("preload", {"target": str(target)}).get("scheduled", False))
        except Exception:
            return False

    def cleanup(self, stage_job_id: str) -> bool:
        if self._worker is not None:
            return bool(self._worker.cleanup_job(stage_job_id))
        try:
            return bool(self._rpc("cleanup", {"stage_job_id": stage_job_id}).get("removed", False))
        except Exception:
            return False


def _has_local_cuda() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def shut_down_on_signals(worker: Any) -> None:
    def _on_signal(signum: int, _frame: object) -> None:
        worker.shutdown()
        os._exit(128 + signum)  # sys.exit() would first wait for running model and download threads

    for signum in (signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(signum) != signal.SIG_IGN:  # nohup ignores SIGHUP
            signal.signal(signum, _on_signal)


def create_gpu_client(settings: Settings) -> GPUClient:
    """Create the single-GPU client (HTTP worker if configured, else local in-process GPU)."""
    if settings.worker_url:
        return GPUClient(
            worker_url=settings.worker_url,
            worker_token=settings.worker_token,
            backend_name="http_gpu",
        )
    if _has_local_cuda():
        from libredub.gpu.worker import LibreDubWorker

        worker = LibreDubWorker()
        # `audiocpp_server` runs detached and would keep its VRAM after this process exits.
        atexit.register(worker.shutdown)
        shut_down_on_signals(worker)
        worker.startup()
        return GPUClient(_worker=worker, backend_name="local_gpu")
    raise RuntimeError(
        "No local CUDA GPU detected and LIBREDUB_WORKER_URL is not set. "
        "Run on a local 16 GB+ CUDA GPU (or inside the CUDA Docker image), "
        "or point LIBREDUB_WORKER_URL to a running `python -m libredub.gpu.server` instance."
    )
