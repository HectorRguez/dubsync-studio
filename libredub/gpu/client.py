"""Single-GPU RTX 5090 client (in-process local GPU or local HTTP worker).

Uses JSON-only transport (zero `pickle`) when talking to a local HTTP worker,
or invokes `LibreDubWorker` directly in-process when running on a local CUDA GPU.
"""

from __future__ import annotations

import json
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from libredub.config import Settings
from libredub.gpu.wire import _b64d, _b64e, _from_json_safe


@dataclass
class GPUClient:
    """Client for the single-GPU RTX 5090 LibreDub worker.

    Transport priority:
      1. `_worker` (in-process `LibreDubWorker` on local CUDA GPU, or test stub)
      2. `worker_url` (local HTTP `POST {worker_url}/rpc` — e.g. persistent Docker worker)
    """

    worker_url: str = ""
    worker_token: str = ""
    backend_name: str = "local_gpu"
    request_timeout_s: float = 1800.0
    _worker: Any = None

    def _rpc(self, action: str, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.worker_url:
            raise RuntimeError(
                "No local CUDA GPU or LIBREDUB_WORKER_URL configured. "
                "Run inside the CUDA container on a 24 GB+ GPU, or set LIBREDUB_WORKER_URL=http://127.0.0.1:8080."
            )
        base = self.worker_url.rstrip("/")
        url = base if base.endswith("/rpc") else f"{base}/rpc"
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
            with urllib.request.urlopen(req, timeout=self.request_timeout_s) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:4000]
            raise RuntimeError(f"GPU worker HTTP {exc.code} on '{action}': {detail}") from exc
        finally:
            done_evt.set()
        out = json.loads(raw) if raw.strip() else {}
        if not out.get("ok", True):
            raise RuntimeError(f"GPU worker '{action}' failed: {out.get('error')}")
        return out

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
    ) -> tuple[bytes, dict[str, Any], dict[str, Any]]:
        if self._worker is not None:
            kwargs: dict[str, Any] = {"stage_job_id": stage_job_id}
            if transcribe:
                kwargs["transcribe"] = True
                kwargs["source_lang"] = source_lang
            return self._worker.prepare_media_and_stems(video_bytes, **kwargs)
        payload: dict[str, Any] = {"stage_job_id": stage_job_id, "video_b64": _b64e(video_bytes)}
        if transcribe:
            payload["transcribe"] = True
            payload["source_lang"] = source_lang
        out = self._rpc("prepare", payload)
        return (
            _b64d(out.get("bg_flac_b64")),
            dict(out.get("stems_stats") or {}),
            _from_json_safe(out.get("raw_tracks") or {}),
        )

    def synthesize_anchor(
        self,
        text: str,
        *,
        target_lang: str,
        accent: str,
        casting: str = "",
        speaker_id: str = "SPEAKER_00",
    ) -> bytes:
        """Synthesize a native target-language anchor WAV via Drama 3's default voice on the GPU worker."""
        if self._worker is not None:
            fn = getattr(self._worker, "synthesize_anchor_local", None)
            if not callable(fn):
                raise RuntimeError("Local GPU worker does not implement `synthesize_anchor_local`.")
            return fn(
                text,
                target_lang=target_lang,
                accent=accent,
                casting=casting,
                speaker_id=speaker_id,
            )
        out = self._rpc(
            "synthesize_anchor",
            {
                "text": text,
                "target_lang": target_lang,
                "accent": accent,
                "casting": casting,
                "speaker_id": speaker_id,
            },
        )
        return _b64d(out.get("wav_b64"))

    def convert_voices(
        self,
        speaker_ref_windows: dict[str, list[list[float]]],
        clips_by_speaker: dict[str, list[tuple[str, bytes]]],
        *,
        stage_job_id: str,
        fallback_video_bytes: bytes = b"",
        tau: float = 0.3,
    ) -> tuple[dict[str, bytes], dict[str, Any]]:
        if self._worker is not None:
            return self._worker.convert_voices_batch(
                speaker_ref_windows,
                clips_by_speaker,
                stage_job_id=stage_job_id,
                fallback_video_bytes=fallback_video_bytes,
                tau=tau,
            )
        payload: dict[str, Any] = {
            "speaker_ref_windows": speaker_ref_windows,
            "clips_by_speaker": {
                spk: [(k, _b64e(b)) for k, b in pairs]
                for spk, pairs in clips_by_speaker.items()
            },
            "stage_job_id": stage_job_id,
            "tau": tau,
        }
        out = self._rpc_with_staged_video("convert_voices", payload, "fallback_video_b64", fallback_video_bytes)
        converted = {k: _b64d(v) for k, v in (out.get("converted_b64") or {}).items()}
        return converted, dict(out.get("stats") or {})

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
        wavs = {k: _b64d(v) for k, v in (out.get("wavs_b64") or {}).items()}
        return wavs, dict(out.get("stats") or {})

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
            kwargs: dict[str, Any] = {"stage_job_id": stage_job_id}
            if export_alpha_overlays:
                kwargs["export_alpha_overlays"] = True
                kwargs["source_fps_str"] = source_fps_str
            return self._worker.run_lipsync_slice(
                video_bytes,
                render_jobs,
                audio_bytes_map,
                **kwargs,
            )

        payload = {
            "render_jobs": render_jobs,
            "audio_bytes_map_b64": {k: _b64e(v) for k, v in audio_bytes_map.items()},
            "stage_job_id": stage_job_id,
            "export_alpha_overlays": bool(export_alpha_overlays),
            "source_fps_str": str(source_fps_str or ""),
        }
        out = self._rpc_with_staged_video("render", payload, "video_b64", video_bytes)
        return _b64d(out.get("mp4_b64")), dict(_from_json_safe(out.get("stats") or {}))

    def reset_timeline(self) -> None:
        if self._worker is not None:
            self._worker.reset_timeline()
            return
        try:
            self._rpc("reset_timeline", {})
        except Exception:
            pass

    def get_timeline(self) -> list[dict[str, Any]]:
        if self._worker is not None:
            return self._worker.get_timeline()
        try:
            return list(self._rpc("get_timeline", {}).get("events") or [])
        except Exception:
            return []

    def preload(self, target: str) -> bool:
        """Hint the worker to asynchronously warm an engine (`drama3` or `tbdub`) while CPU/API stages run."""
        if not target:
            return False
        if self._worker is not None:
            fn = getattr(self._worker, "preload_engine", None)
            return bool(fn(target)) if callable(fn) else False
        try:
            return bool(self._rpc("preload", {"target": str(target)}).get("scheduled", False))
        except Exception:
            return False

    def cleanup(self, stage_job_id: str) -> bool:
        if not stage_job_id:
            return False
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
    except Exception:
        return False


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
        worker.startup()
        return GPUClient(_worker=worker, backend_name="local_gpu")
    raise RuntimeError(
        "No local CUDA GPU detected and LIBREDUB_WORKER_URL is not set. "
        "Run on a local 24 GB+ CUDA GPU (or inside the CUDA Docker image), "
        "or point LIBREDUB_WORKER_URL to a running `python -m libredub.gpu.server` instance."
    )
