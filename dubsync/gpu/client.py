"""Single-GPU RTX 5090 RPC client (RunPod Serverless, Vast.ai / local HTTP, or in-process).

Uses JSON-only transport (zero `pickle`) and supports optional presigned `video_url` /
`output_put_url` handoff to bypass RunPod Serverless's 10 MB JSON payload cap.
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dubsync.config import Settings

RUNPOD_API_BASE = "https://api.runpod.ai/v2"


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


def _resolve_runpod_api_key(explicit_key: str = "") -> str:
    for cand in (explicit_key, os.environ.get("RUNPOD_API_KEY", "")):
        if cand and cand.strip():
            return cand.strip()
    cfg_path = Path.home() / ".runpod" / "config.toml"
    if cfg_path.exists():
        txt = cfg_path.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r'^\s*apikey\s*=\s*"([^"]+)"', txt, flags=re.MULTILINE)
        if m:
            return m.group(1).strip()
    return ""


@dataclass
class GPUClient:
    """Client for the single-GPU RTX 5090 DubSync worker.

    Transport priority:
      1. `_worker` (in-process `DubSyncWorker` or test stub)
      2. `worker_url` (direct HTTP `POST {worker_url}/rpc` — Vast.ai or local Docker)
      3. `endpoint_id` + `api_key` (RunPod Serverless `POST /v2/{endpoint_id}/run` + polling)
    """

    worker_url: str = ""
    worker_token: str = ""
    endpoint_id: str = ""
    api_key: str = ""
    backend_name: str = "runpod_rtx5090"
    poll_interval_s: float = 2.0
    request_timeout_s: float = 1800.0
    _worker: Any = None

    def _http_json(self, url: str, *, method: str = "POST", payload: dict[str, Any] | None = None, headers: dict[str, str] | None = None, timeout_s: float = 120.0) -> dict[str, Any]:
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
        if self.worker_url:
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

        if not self.endpoint_id or not self.api_key:
            raise RuntimeError(
                "No RTX 5090 worker configured. Set DUBSYNC_WORKER_URL (Vast.ai / local Docker) "
                "or RUNPOD_ENDPOINT_ID + RUNPOD_API_KEY (RunPod Serverless)."
            )

        hdrs = {"Authorization": f"Bearer {self.api_key}"}
        submit = self._http_json(
            f"{RUNPOD_API_BASE}/{self.endpoint_id}/run",
            method="POST",
            payload={"input": {"action": action, "payload": payload}},
            headers=hdrs,
            timeout_s=60.0,
        )
        job_id = str(submit.get("id") or "").strip()
        if not job_id:
            raise RuntimeError(f"RunPod /run returned no job id: {submit}")

        deadline = time.monotonic() + self.request_timeout_s
        while time.monotonic() < deadline:
            st = self._http_json(
                f"{RUNPOD_API_BASE}/{self.endpoint_id}/status/{job_id}",
                method="GET",
                headers=hdrs,
                timeout_s=60.0,
            )
            status = str(st.get("status") or "").upper()
            if status == "COMPLETED":
                out = st.get("output") or {}
                if isinstance(out, dict) and not out.get("ok", True):
                    raise RuntimeError(f"RunPod '{action}' returned error: {out.get('error')}")
                return out if isinstance(out, dict) else {"result": out}
            if status in ("FAILED", "CANCELLED", "TIMED_OUT"):
                raise RuntimeError(f"RunPod '{action}' {status}: {st.get('error') or st}")
            time.sleep(self.poll_interval_s)
        raise TimeoutError(f"RunPod '{action}' timed out after {self.request_timeout_s:.0f}s (job_id={job_id})")

    def prepare(
        self,
        video_bytes: bytes,
        *,
        stage_job_id: str,
        det_max_width: int = 640,
        already_25fps: bool = False,
        video_url: str = "",
    ) -> tuple[bytes, dict[str, Any], dict[str, Any]]:
        if self._worker is not None:
            return self._worker.prepare_media_and_stems(
                video_bytes,
                det_max_width=det_max_width,
                already_25fps=already_25fps,
                stage_job_id=stage_job_id,
            )
        payload: dict[str, Any] = {
            "det_max_width": det_max_width,
            "already_25fps": already_25fps,
            "stage_job_id": stage_job_id,
        }
        if video_url:
            payload["video_url"] = video_url
        else:
            payload["video_b64"] = _b64e(video_bytes)
        out = self._rpc("prepare", payload)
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
        fallback_video_url: str = "",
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
        if fallback_video_url:
            payload["fallback_video_url"] = fallback_video_url
        elif fallback_video_bytes:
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
        video_url: str = "",
        output_put_url: str = "",
    ) -> tuple[bytes, dict[str, Any]]:
        if self._worker is not None:
            return self._worker.run_lipsync_slice(
                video_bytes,
                render_jobs,
                audio_bytes_map,
                stage_job_id=stage_job_id,
            )

        def _call(use_video_fallback: bool) -> dict[str, Any]:
            payload: dict[str, Any] = {
                "render_jobs": render_jobs,
                "audio_bytes_map_b64": {k: _b64e(v) for k, v in audio_bytes_map.items()},
                "stage_job_id": stage_job_id,
            }
            if output_put_url:
                payload["output_put_url"] = output_put_url
            if use_video_fallback:
                if video_url:
                    payload["video_url"] = video_url
                elif video_bytes:
                    payload["video_b64"] = _b64e(video_bytes)
            return self._rpc("render", payload)

        try:
            out = _call(use_video_fallback=False)
        except Exception as exc:
            if (video_url or video_bytes) and ("staged 25fps" in str(exc).lower() or "missing for job" in str(exc).lower()):
                out = _call(use_video_fallback=True)
            else:
                raise
        return _b64d(out.get("mp4_b64")), dict(out.get("stats") or {})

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

    def cleanup(self, stage_job_id: str) -> bool:
        if not stage_job_id:
            return False
        if self._worker is not None:
            return bool(self._worker.cleanup_job(stage_job_id))
        try:
            return bool(self._rpc("cleanup", {"stage_job_id": stage_job_id}).get("removed", False))
        except Exception:
            return False


def create_gpu_client(settings: Settings) -> GPUClient:
    """Create the single-GPU RTX 5090 client (direct HTTP Pod/Vast.ai or RunPod Serverless)."""
    if settings.worker_url:
        return GPUClient(
            worker_url=settings.worker_url,
            worker_token=settings.worker_token,
            backend_name="http_rtx5090",
        )
    api_key = _resolve_runpod_api_key(settings.runpod_api_key)
    if settings.runpod_endpoint_id and api_key:
        return GPUClient(
            endpoint_id=settings.runpod_endpoint_id,
            api_key=api_key,
            backend_name="runpod_serverless_rtx5090",
        )
    raise RuntimeError(
        "No RTX 5090 worker configured. Set DUBSYNC_WORKER_URL (Vast.ai / local Docker) "
        "or RUNPOD_ENDPOINT_ID + RUNPOD_API_KEY (RunPod Serverless)."
    )
