"""Single-GPU RunPod RTX 5090 Client for DubSync Studio (`deploy/runpod_worker.py::DubSyncWorker`).

Tailored exclusively for ONE RunPod RTX 5090 (32 GB Blackwell sm_120) worker — either a RunPod
Serverless scale-to-zero endpoint (`RUNPOD_ENDPOINT_ID` + `RUNPOD_API_KEY`) or a dedicated RunPod
RTX 5090 HTTP Pod (`RUNPOD_WORKER_URL`) — paired with Gemini 4 Hydrogen (Vertex AI):
  - Stage 1 Prepare: parallel 3-pass Stems+Denoise (50 ms +6 dB SNR gate, 10 Hz vocal envelope)
    || 25 fps BT.709 -> 25 fps GPU RetinaFace-R34 + OC-SORT + Light-ASD -> VRAM released.
  - Stage 3a Anchor: OpenVoice v2 (MIT) timbre adaptation on local NVMe.
  - Stage 3c Voice: Native C++/CUDA `0xShug0/audio.cpp` (`Jmica/Drama-3-GGUF` V2 `Q4_K+F32R+BF16H`,
    `24.98 GiB` peak, `15.7s` cold / `1.4s` warm, stays HOT in VRAM across Hydrogen Pass-2!).
  - Stage 5 Lip-Sync: Unloads Drama 3 -> TBDub V1.1 `"fast"` setup (`T8_sh5_sched321`: 8-step Teacher,
    Scheduled 3->2->1 CFG = 17 NFEs, chunked full `Wan2.2_VAE` decode `chunk_t=4`, `INT8 W8A8` +
    `SageAttention 2++` + `torch.compile(max-autotune-no-cudagraphs)`) + eye-protected `V3_CRISP`.
"""

from __future__ import annotations

import base64
import json
import os
import pickle
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from app.config import Settings

RUNPOD_API_BASE = "https://api.runpod.ai/v2"


def _b64e(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii") if data else ""


def _b64d(s: str | None) -> bytes:
    return base64.b64decode(s) if s else b""


def _resolve_runpod_api_key(explicit_key: str = "") -> str:
    """Resolve RunPod API key from explicit arg, `RUNPOD_API_KEY` env, or `~/.runpod/config.toml`."""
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


class GPUWorkerClient(Protocol):
    """Minimal contract for the single-GPU RunPod RTX 5090 DubSync worker."""

    backend_name: str
    default_mode: str

    def prepare(
        self,
        video_bytes: bytes,
        *,
        stage_job_id: str,
        det_max_width: int = 640,
        frame_stride: int = 3,
        score_thresh: float = 0.45,
        already_25fps: bool = False,
    ) -> tuple[bytes, dict[str, Any], dict[str, Any]]: ...

    def convert_voices(
        self,
        speaker_ref_windows: dict[str, list[list[float]]],
        clips_by_speaker: dict[str, list[tuple[str, bytes]]],
        *,
        stage_job_id: str,
        fallback_video_bytes: bytes = b"",
        tau: float = 0.3,
    ) -> tuple[dict[str, bytes], dict[str, Any]]: ...

    def synthesize_drama3(
        self,
        refs: dict[str, dict[str, Any]],
        jobs: list[dict[str, Any]],
        *,
        max_workers: int = 16,
    ) -> tuple[dict[str, bytes], dict[str, Any]]: ...

    def render(
        self,
        render_jobs: list[dict[str, Any]],
        audio_bytes_map: dict[str, bytes],
        *,
        stage_job_id: str,
        video_bytes: bytes = b"",
        mode: str | None = None,
    ) -> tuple[bytes, dict[str, Any]]: ...

    def reset_timeline(self) -> None: ...

    def get_timeline(self) -> list[dict[str, Any]]: ...

    def cleanup(self, stage_job_id: str) -> bool: ...


@dataclass
class GPUClient:
    """Production single-GPU client targeting RunPod RTX 5090 (Serverless Endpoint or HTTP Pod).

    Transport priority:
      1. `_worker` (in-process DubSyncWorker or test stub when injected)
      2. `worker_url` (direct HTTP `POST {worker_url}/rpc` to a RunPod RTX 5090 Pod / local Docker)
      3. `endpoint_id` + `api_key` (RunPod Serverless `POST /v2/{endpoint_id}/run` + `/status/{id}`)
    """

    worker_url: str = ""
    worker_token: str = ""
    endpoint_id: str = ""
    api_key: str = ""
    default_mode: str = "fast_int8_sage2pp_autotune_compile"
    backend_name: str = "runpod_serverless_rtx_5090"
    request_timeout_s: float = 1800.0
    poll_interval_s: float = 1.5
    _worker: Any = None

    def _call_direct_http(self, action: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = self.worker_url.rstrip("/") + "/rpc"
        body = json.dumps({"action": action, "payload": payload}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        tok = self.worker_token.strip()
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.request_timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            if exc.code == 404:
                raise FileNotFoundError(detail or f"RunPod worker 404 on {action}") from exc
            raise RuntimeError(f"RunPod HTTP worker error ({exc.code}) on {action}: {detail[:500]}") from exc

    def _call_runpod_serverless(self, action: str, payload: dict[str, Any]) -> dict[str, Any]:
        ep = self.endpoint_id.strip()
        key = _resolve_runpod_api_key(self.api_key)
        if not ep:
            raise RuntimeError(
                "RunPod GPU target is not configured. Set RUNPOD_WORKER_URL (RTX 5090 Pod) or "
                "RUNPOD_ENDPOINT_ID + RUNPOD_API_KEY (RunPod Serverless RTX 5090) in backend/.env."
            )
        if not key:
            raise RuntimeError(
                "RUNPOD_API_KEY is missing (not found in env or ~/.runpod/config.toml)."
            )

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        }
        run_url = f"{RUNPOD_API_BASE}/{ep}/run"
        body = json.dumps({"input": {"action": action, "payload": payload}}).encode("utf-8")
        req = urllib.request.Request(run_url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=60.0) as resp:
            submitted = json.loads(resp.read().decode("utf-8"))

        job_id = str(submitted.get("id") or "").strip()
        if not job_id:
            raise RuntimeError(f"RunPod Serverless /run returned no job id: {submitted}")

        status_url = f"{RUNPOD_API_BASE}/{ep}/status/{job_id}"
        deadline = time.monotonic() + self.request_timeout_s
        while time.monotonic() < deadline:
            s_req = urllib.request.Request(status_url, headers=headers, method="GET")
            with urllib.request.urlopen(s_req, timeout=30.0) as resp:
                st = json.loads(resp.read().decode("utf-8"))
            state = str(st.get("status") or "").upper()
            if state == "COMPLETED":
                out = st.get("output")
                return out if isinstance(out, dict) else {"output": out}
            if state in ("FAILED", "CANCELLED", "TIMED_OUT"):
                err = str(st.get("error") or st)
                if "FileNotFoundError" in err:
                    raise FileNotFoundError(err)
                raise RuntimeError(f"RunPod Serverless job {job_id} ({action}) {state}: {err[:600]}")
            time.sleep(self.poll_interval_s)

        # Best-effort cancel on local timeout
        try:
            c_req = urllib.request.Request(f"{RUNPOD_API_BASE}/{ep}/cancel/{job_id}", headers=headers, method="POST")
            urllib.request.urlopen(c_req, timeout=10.0).close()
        except Exception:
            pass
        raise TimeoutError(f"RunPod Serverless job {job_id} ({action}) timed out after {self.request_timeout_s:.0f}s")

    def _rpc(self, action: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        pl = payload or {}
        if self.worker_url.strip():
            return self._call_direct_http(action, pl)
        return self._call_runpod_serverless(action, pl)

    def reset_timeline(self) -> None:
        try:
            if self._worker is not None:
                fn = self._worker.reset_timeline
                fn.remote() if hasattr(fn, "remote") else fn()
            else:
                self._rpc("reset_timeline")
        except Exception:
            pass

    def get_timeline(self) -> list[dict[str, Any]]:
        try:
            if self._worker is not None:
                fn = self._worker.get_timeline
                ev = fn.remote() if hasattr(fn, "remote") else fn()
                return list(ev) if isinstance(ev, list) else []
            res = self._rpc("get_timeline")
            ev = res.get("events", [])
            return list(ev) if isinstance(ev, list) else []
        except Exception:
            return []

    def prepare(
        self,
        video_bytes: bytes,
        *,
        stage_job_id: str,
        det_max_width: int = 640,
        frame_stride: int = 3,
        score_thresh: float = 0.45,
        already_25fps: bool = False,
    ) -> tuple[bytes, dict[str, Any], dict[str, Any]]:
        t0 = time.monotonic()
        if self._worker is not None:
            fn = self._worker.prepare_media_and_stems
            call = fn.remote if hasattr(fn, "remote") else fn
            bg_flac, stems_stats, raw_tracks = call(
                video_bytes,
                det_max_width=det_max_width,
                frame_stride=frame_stride,
                score_thresh=score_thresh,
                already_25fps=already_25fps,
                stage_job_id=stage_job_id,
                stage_to_volume=False,
            )
            stems_stats = dict(stems_stats)
            stems_stats.setdefault("client_wall_s", round(time.monotonic() - t0, 2))
            return bytes(bg_flac), stems_stats, dict(raw_tracks)

        res = self._rpc(
            "prepare",
            {
                "video_b64": _b64e(video_bytes),
                "det_max_width": det_max_width,
                "frame_stride": frame_stride,
                "score_thresh": score_thresh,
                "already_25fps": already_25fps,
                "stage_job_id": stage_job_id,
            },
        )
        bg_flac = _b64d(res.get("bg_flac_b64"))
        stems_stats = dict(res.get("stems_stats") or {})
        stems_stats.setdefault("client_wall_s", round(time.monotonic() - t0, 2))
        raw_tracks = pickle.loads(_b64d(res.get("raw_tracks_pkl_b64"))) if res.get("raw_tracks_pkl_b64") else {}
        return bg_flac, stems_stats, dict(raw_tracks)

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
            fn = self._worker.convert_speaker_voices
            call = fn.remote if hasattr(fn, "remote") else fn
            converted, stats = call(
                speaker_ref_windows,
                clips_by_speaker,
                stage_job_id=stage_job_id,
                fallback_video_bytes=fallback_video_bytes,
                tau=tau,
            )
            return {str(k): bytes(v) for k, v in converted.items()}, dict(stats)

        res = self._rpc(
            "convert_voices",
            {
                "speaker_ref_windows": speaker_ref_windows,
                "clips_by_speaker_b64": {
                    str(spk): [(str(cid), _b64e(b)) for cid, b in items]
                    for spk, items in clips_by_speaker.items()
                },
                "stage_job_id": stage_job_id,
                "fallback_video_b64": _b64e(fallback_video_bytes),
                "tau": tau,
            },
        )
        converted = {str(k): _b64d(v) for k, v in (res.get("converted_b64") or {}).items()}
        return converted, dict(res.get("stats") or {})

    def synthesize_drama3(
        self,
        refs: dict[str, dict[str, Any]],
        jobs: list[dict[str, Any]],
        *,
        max_workers: int = 16,
    ) -> tuple[dict[str, bytes], dict[str, Any]]:
        if self._worker is not None:
            fn = self._worker.synthesize_drama3_batch
            call = fn.remote if hasattr(fn, "remote") else fn
            out_map, stats = call(refs, jobs, max_workers=max_workers)
            return {str(k): bytes(v) for k, v in out_map.items()}, dict(stats)

        enc_refs: dict[str, dict[str, Any]] = {}
        for spk, info in refs.items():
            d_info = dict(info)
            if "wav_bytes" in d_info:
                d_info["wav_b64"] = _b64e(d_info.pop("wav_bytes"))
            enc_refs[str(spk)] = d_info

        res = self._rpc(
            "synthesize_drama3",
            {
                "refs": enc_refs,
                "jobs": jobs,
                "max_workers": max_workers,
            },
        )
        out_map = {str(k): _b64d(v) for k, v in (res.get("out_map_b64") or {}).items()}
        return out_map, dict(res.get("stats") or {})

    def render(
        self,
        render_jobs: list[dict[str, Any]],
        audio_bytes_map: dict[str, bytes],
        *,
        stage_job_id: str,
        video_bytes: bytes = b"",
        mode: str | None = None,
    ) -> tuple[bytes, dict[str, Any]]:
        use_mode = mode or self.default_mode
        if self._worker is not None:
            fn = self._worker.run_lipsync_slice
            call = fn.remote if hasattr(fn, "remote") else fn
            try:
                mp4_bytes, stats = call(
                    b"",
                    render_jobs,
                    audio_bytes_map,
                    mode=use_mode,
                    already_25fps=True,
                    chunk_index=0,
                    stage_job_id=stage_job_id,
                    frame_range=None,
                    audio_offset_frames=0,
                )
                return bytes(mp4_bytes), dict(stats)
            except FileNotFoundError:
                if not video_bytes:
                    raise
                mp4_bytes, stats = call(
                    video_bytes,
                    render_jobs,
                    audio_bytes_map,
                    mode=use_mode,
                    already_25fps=False,
                    chunk_index=0,
                    stage_job_id=None,
                    frame_range=None,
                    audio_offset_frames=0,
                )
                return bytes(mp4_bytes), dict(stats)

        audio_b64 = {str(k): _b64e(v) for k, v in audio_bytes_map.items()}
        try:
            res = self._rpc(
                "render",
                {
                    "video_b64": "",
                    "render_jobs": render_jobs,
                    "audio_bytes_map_b64": audio_b64,
                    "mode": use_mode,
                    "already_25fps": True,
                    "chunk_index": 0,
                    "stage_job_id": stage_job_id,
                    "frame_range": None,
                    "audio_offset_frames": 0,
                },
            )
            return _b64d(res.get("mp4_b64")), dict(res.get("stats") or {})
        except FileNotFoundError:
            if not video_bytes:
                raise
            res = self._rpc(
                "render",
                {
                    "video_b64": _b64e(video_bytes),
                    "render_jobs": render_jobs,
                    "audio_bytes_map_b64": audio_b64,
                    "mode": use_mode,
                    "already_25fps": False,
                    "chunk_index": 0,
                    "stage_job_id": None,
                    "frame_range": None,
                    "audio_offset_frames": 0,
                },
            )
            return _b64d(res.get("mp4_b64")), dict(res.get("stats") or {})

    def cleanup(self, stage_job_id: str) -> bool:
        try:
            if self._worker is not None:
                fn = self._worker.cleanup_job
                return bool(fn.remote(stage_job_id) if hasattr(fn, "remote") else fn(stage_job_id))
            res = self._rpc("cleanup", {"stage_job_id": stage_job_id})
            return bool(res.get("ok", False))
        except Exception:
            return False


def create_gpu_client(settings: Settings) -> GPUWorkerClient:
    """Instantiate the RTX 5090 GPU client (RunPod Serverless in prod; Vast.ai HTTP URL in dev)."""
    w_url = (getattr(settings, "worker_url", "") or "").strip()
    ep_id = (getattr(settings, "runpod_endpoint_id", "") or "").strip()
    backend_name = "vast_dev_rtx_5090" if w_url else "runpod_serverless_rtx_5090"
    return GPUClient(
        worker_url=w_url,
        worker_token=(getattr(settings, "worker_token", "") or "").strip(),
        endpoint_id=ep_id,
        api_key=_resolve_runpod_api_key(getattr(settings, "runpod_api_key", "") or ""),
        backend_name=backend_name,
    )
