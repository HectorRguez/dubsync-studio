"""Unified RTX 5090 RPC server for RunPod Serverless (prod) and direct HTTP (Vast.ai / local Docker).

Security & Serverless transport design:
  - JSON-only transport (zero `pickle`): thumbnail bytes inside `raw_tracks` are base64-encoded in JSON.
  - Presigned URL handoff (`video_url` / `output_put_url`) bypasses RunPod Serverless's 10 MB payload limit.
  - Refuses to bind non-loopback interfaces (`0.0.0.0`) without `DUBSYNC_WORKER_TOKEN` unless explicitly overridden.
  - No arbitrary local filesystem `video_path` inputs accepted over RPC.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from dubsync.gpu.weights import ensure_all_weights
from dubsync.gpu.worker import DubSyncWorker

_SINGLETON_LOCK = threading.Lock()
_SINGLETON_WORKER: DubSyncWorker | None = None


def get_worker() -> DubSyncWorker:
    global _SINGLETON_WORKER
    if _SINGLETON_WORKER is not None:
        return _SINGLETON_WORKER
    with _SINGLETON_LOCK:
        if _SINGLETON_WORKER is None:
            w = DubSyncWorker()
            w.startup()
            _SINGLETON_WORKER = w
        return _SINGLETON_WORKER


def _b64e(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii") if data else ""


def _b64d(s: str | None) -> bytes:
    return base64.b64decode(s) if s else b""


def _download_url_bytes(url: str, *, timeout_s: float = 300.0) -> bytes:
    if not (url.startswith("https://") or url.startswith("http://")):
        raise ValueError("video_url must be an http(s) URL")
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return resp.read()


def _upload_url_bytes(url: str, data: bytes, *, content_type: str = "video/mp4", timeout_s: float = 300.0) -> None:
    if not (url.startswith("https://") or url.startswith("http://")):
        raise ValueError("output_put_url must be an http(s) URL")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": content_type, "Content-Length": str(len(data))},
        method="PUT",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        if not (200 <= resp.status < 300):
            raise RuntimeError(f"Presigned PUT failed with HTTP {resp.status}")


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert numpy types and raw bytes (e.g. contact-sheet JPEG thumbs) to JSON-safe dicts."""
    if isinstance(obj, bytes):
        return {"__b64__": _b64e(obj)}
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "item"):
        return obj.item()
    return obj


def handle_rpc(action: str, payload: dict[str, Any], worker: DubSyncWorker | None = None) -> dict[str, Any]:
    """Dispatch a single RPC action across RunPod Serverless and direct HTTP."""
    act = str(action or "").strip().lower()
    if act == "health":
        return {"ok": True, "status": "ready"}
    if act == "ensure_weights":
        return {"ok": True, "result": ensure_all_weights()}

    w = worker or get_worker()

    if act == "prepare":
        video_url = str(payload.get("video_url") or "").strip()
        video_bytes = _download_url_bytes(video_url) if video_url else _b64d(payload.get("video_b64"))
        if not video_bytes:
            raise ValueError("prepare requires `video_url` or `video_b64`")
        bg_flac, stems_stats, raw_tracks = w.prepare_media_and_stems(
            video_bytes,
            det_max_width=int(payload.get("det_max_width", 640)),
            already_25fps=bool(payload.get("already_25fps", False)),
            stage_job_id=payload.get("stage_job_id"),
        )
        return {
            "ok": True,
            "bg_flac_b64": _b64e(bg_flac),
            "stems_stats": _to_json_safe(stems_stats),
            "raw_tracks": _to_json_safe(raw_tracks),
        }

    if act == "convert_voices":
        raw_clips = payload.get("clips_by_speaker") or {}
        clips_by_spk: dict[str, list[tuple[str, bytes]]] = {
            str(spk): [(str(k), _b64d(b64)) for k, b64 in pairs]
            for spk, pairs in raw_clips.items()
        }
        fb_url = str(payload.get("fallback_video_url") or "").strip()
        fb_bytes = _download_url_bytes(fb_url) if fb_url else _b64d(payload.get("fallback_video_b64"))
        converted, stats = w.convert_voices_batch(
            payload.get("speaker_ref_windows") or {},
            clips_by_spk,
            stage_job_id=payload.get("stage_job_id"),
            fallback_video_bytes=fb_bytes,
            tau=float(payload.get("tau", 0.3)),
        )
        return {
            "ok": True,
            "converted_b64": {k: _b64e(v) for k, v in converted.items()},
            "stats": _to_json_safe(stats),
        }

    if act == "synthesize_drama3":
        refs_in: dict[str, dict[str, Any]] = {}
        for spk, info in (payload.get("refs") or {}).items():
            refs_in[str(spk)] = {
                "wav_bytes": _b64d(info.get("wav_b64")),
                "text": str(info.get("text") or ""),
            }
        wavs_out, stats = w.synthesize_drama3_batch(refs_in, payload.get("jobs") or [])
        return {
            "ok": True,
            "wavs_b64": {k: _b64e(v) for k, v in wavs_out.items()},
            "stats": _to_json_safe(stats),
        }

    if act == "render":
        video_url = str(payload.get("video_url") or "").strip()
        video_bytes = _download_url_bytes(video_url) if video_url else _b64d(payload.get("video_b64"))
        audio_map = {str(k): _b64d(v) for k, v in (payload.get("audio_bytes_map_b64") or {}).items()}
        mp4_bytes, stats = w.run_lipsync_slice(
            video_bytes,
            payload.get("render_jobs") or [],
            audio_map,
            stage_job_id=payload.get("stage_job_id"),
            already_25fps=bool(payload.get("already_25fps", False)),
            seed=int(payload.get("seed", 42)),
        )
        put_url = str(payload.get("output_put_url") or "").strip()
        if put_url:
            _upload_url_bytes(put_url, mp4_bytes, content_type="video/mp4")
            return {
                "ok": True,
                "output_uploaded": True,
                "output_bytes": len(mp4_bytes),
                "stats": _to_json_safe(stats),
            }
        return {
            "ok": True,
            "mp4_b64": _b64e(mp4_bytes),
            "stats": _to_json_safe(stats),
        }

    if act == "reset_timeline":
        w.reset_timeline()
        return {"ok": True}

    if act == "get_timeline":
        return {"ok": True, "events": _to_json_safe(w.get_timeline())}

    if act == "cleanup":
        return {"ok": True, "removed": w.cleanup_job(str(payload.get("stage_job_id") or ""))}

    raise ValueError(f"Unknown RPC action: {action!r}")


def runpod_serverless_handler(event: dict[str, Any]) -> dict[str, Any]:
    """RunPod Serverless handler (`{"input": {"action": "...", "payload": {...}}}`)."""
    inp = event.get("input") or {}
    return handle_rpc(str(inp.get("action") or ""), dict(inp.get("payload") or {}))


def serve_http(host: str | None = None, port: int = 8080, *, allow_insecure_no_auth: bool = False) -> None:
    """Serve the RTX 5090 worker over HTTP (`POST /rpc`, `GET /health`)."""
    token = os.environ.get("DUBSYNC_WORKER_TOKEN", "").strip()
    bind_host = host or ("0.0.0.0" if token else "127.0.0.1")
    if bind_host not in ("127.0.0.1", "localhost", "::1") and not token and not allow_insecure_no_auth:
        raise RuntimeError(
            "Refusing to bind non-loopback address without DUBSYNC_WORKER_TOKEN. "
            "Set DUBSYNC_WORKER_TOKEN or bind 127.0.0.1 (SSH tunnel)."
        )
    worker = get_worker()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/health":
                self._send_json(200, {"ok": True, "status": "ready"})
            else:
                self._send_json(404, {"ok": False, "error": "not found"})

        def do_POST(self) -> None:
            if token and self.headers.get("Authorization", "") != f"Bearer {token}":
                self._send_json(401, {"ok": False, "error": "unauthorized"})
                return
            try:
                length = int(self.headers.get("Content-Length") or "0")
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                out = handle_rpc(str(body.get("action") or ""), dict(body.get("payload") or {}), worker=worker)
                self._send_json(200, out)
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})

    httpd = ThreadingHTTPServer((bind_host, port), _Handler)
    print(f"[DubSyncWorker] HTTP RPC listening on http://{bind_host}:{port}/rpc (auth={'token' if token else 'loopback'})", flush=True)
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()
        worker.shutdown()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="DubSync Studio RTX 5090 GPU worker server")
    parser.add_argument("--mode", choices=["http", "runpod"], default=os.environ.get("DUBSYNC_WORKER_MODE", "runpod"))
    parser.add_argument("--host", default=os.environ.get("DUBSYNC_WORKER_HOST", ""))
    parser.add_argument("--port", type=int, default=int(os.environ.get("DUBSYNC_WORKER_PORT", "8080")))
    parser.add_argument("--allow-insecure-no-auth", action="store_true")
    parser.add_argument("--ensure-weights", action="store_true", help="Download all ungated weights and exit.")
    args = parser.parse_args(argv)

    if args.ensure_weights:
        print(json.dumps(ensure_all_weights(), indent=2), flush=True)
        return

    if args.mode == "http":
        serve_http(host=args.host or None, port=args.port, allow_insecure_no_auth=args.allow_insecure_no_auth)
        return

    import runpod

    get_worker()
    runpod.serverless.start({"handler": runpod_serverless_handler})


if __name__ == "__main__":
    main()
