"""Single-GPU RTX 5090 client (in-process local GPU or local HTTP worker).

Uses JSON-only transport (zero `pickle`) when talking to a local HTTP worker,
or invokes `DubSyncWorker` directly in-process when running on a local CUDA GPU.
"""

from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from dubsync.config import Settings


def _b64e(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii") if data else ""


def _b64d(s: str | None) -> bytes:
    return base64.b64decode(s) if s else b""


def _from_json_safe(obj: Any) -> Any:
    """Restore base64-wrapped bytes (`{"__b64__": ...}`) inside JSON responses."""
    if isinstance(obj, dict):
        if len(obj) == 1 and "__b64__" in obj and isinstance(obj["__b64__"], str):
            return _b64d(obj["__b64__"])
        return {k: _from_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_from_json_safe(v) for v in obj]
    return obj


@dataclass
class GPUClient:
    """Client for the single-GPU RTX 5090 DubSync worker.

    Transport priority:
      1. `_worker` (in-process `DubSyncWorker` on local CUDA GPU, or test stub)
      2. `worker_url` (local HTTP `POST {worker_url}/rpc` — e.g. persistent Docker worker)
    """

    worker_url: str = ""
    worker_token: str = ""
    backend_name: str = "local_rtx5090"
    request_timeout_s: float = 1800.0
    _worker: Any = None

    def _http_json(
        self,
        url: str,
        *,
        method: str = "POST",
        payload: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout_s: float = 120.0,
    ) -> dict[str, Any]:
        hdrs = dict(headers or {})
        data: bytes | None = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"GPU worker HTTP {exc.code} on {method} {url}: {body}") from exc

    def _rpc(self, action: str, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.worker_url:
            raise RuntimeError(
                "No local CUDA GPU or DUBSYNC_WORKER_URL configured. "
                "Run inside the CUDA container on an RTX 5090, or set DUBSYNC_WORKER_URL=http://127.0.0.1:8080."
            )
        base = self.worker_url.rstrip("/")
        url = base if base.endswith("/rpc") else f"{base}/rpc"
        hdrs = {"Authorization": f"Bearer {self.worker_token}"} if self.worker_token else {}
        out = self._http_json(
            url,
            method="POST",
            payload={"action": action, "payload": payload},
            headers=hdrs,
            timeout_s=self.request_timeout_s,
        )
        if not out.get("ok", True):
            raise RuntimeError(f"GPU worker '{action}' failed: {out.get('error')}")
        return out

    def prepare(
        self,
        video_bytes: bytes,
        *,
        stage_job_id: str,
        det_max_width: int = 640,
        already_25fps: bool = False,
    ) -> tuple[bytes, dict[str, Any], dict[str, Any]]:
        if self._worker is not None:
            return self._worker.prepare_media_and_stems(
                video_bytes,
                det_max_width=det_max_width,
                already_25fps=already_25fps,
                stage_job_id=stage_job_id,
            )
        out = self._rpc(
            "prepare",
            {
                "det_max_width": det_max_width,
                "already_25fps": already_25fps,
                "stage_job_id": stage_job_id,
                "video_b64": _b64e(video_bytes),
            },
        )
        return (
            _b64d(out.get("bg_flac_b64")),
            dict(out.get("stems_stats") or {}),
            _from_json_safe(out.get("raw_tracks") or {}),
        )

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
        if fallback_video_bytes:
            payload["fallback_video_b64"] = _b64e(fallback_video_bytes)
        out = self._rpc("convert_voices", payload)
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

        def _call(use_video_fallback: bool) -> dict[str, Any]:
            payload: dict[str, Any] = {
                "render_jobs": render_jobs,
                "audio_bytes_map_b64": {k: _b64e(v) for k, v in audio_bytes_map.items()},
                "stage_job_id": stage_job_id,
                "export_alpha_overlays": bool(export_alpha_overlays),
                "source_fps_str": str(source_fps_str or ""),
            }
            if use_video_fallback and video_bytes:
                payload["video_b64"] = _b64e(video_bytes)
            return self._rpc("render", payload)

        try:
            out = _call(use_video_fallback=False)
        except Exception as exc:
            if video_bytes and ("staged 25fps" in str(exc).lower() or "missing for job" in str(exc).lower()):
                out = _call(use_video_fallback=True)
            else:
                raise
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
    """Create the single-GPU RTX 5090 client (HTTP worker if configured, else local in-process GPU)."""
    if settings.worker_url:
        return GPUClient(
            worker_url=settings.worker_url,
            worker_token=settings.worker_token,
            backend_name="http_rtx5090",
        )
    if _has_local_cuda():
        from dubsync.gpu.worker import DubSyncWorker

        worker = DubSyncWorker()
        worker.startup()
        return GPUClient(_worker=worker, backend_name="local_rtx5090")
    raise RuntimeError(
        "No local CUDA GPU detected and DUBSYNC_WORKER_URL is not set. "
        "Run on a local RTX 5090 (or inside the CUDA Docker image), "
        "or point DUBSYNC_WORKER_URL to a running `python -m dubsync.gpu.server` instance."
    )
