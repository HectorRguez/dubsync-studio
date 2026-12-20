"""GPU Client & Server RPC tests — JSON-only transport (no pickle), HTTP auth, RunPod polling, presigned URLs."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from dubsync.config import Settings
from dubsync.gpu.client import GPUClient, _from_json_safe, create_gpu_client
from dubsync.gpu.server import _to_json_safe, handle_rpc, serve_http


class _StubWorker:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.fail_first_render = True

    def prepare_media_and_stems(self, video_bytes: bytes, **kwargs: Any):
        self.calls.append(f"prepare:{len(video_bytes)}:{kwargs.get('stage_job_id')}")
        return b"fLaC_bg", {"usd": 0.01, "vocals_rms_10hz_db": [-20.0, -18.0]}, {
            "total_frames": 25,
            "shots": [{"shot_id": 0, "thumb_jpg": b"\xff\xd8\xff\xe0thumb"}],
        }

    def convert_voices_batch(self, refs, clips, **kwargs):
        self.calls.append("convert_voices")
        return {"anchor_SPEAKER_00": b"RIFF_anchor"}, {"usd": 0.005}

    def synthesize_drama3_batch(self, refs, jobs):
        self.calls.append(f"drama3:{len(jobs)}")
        return {j["key"]: b"RIFF_d3" for j in jobs}, {"usd": 0.01, "clips_synthesized": len(jobs)}

    def run_lipsync_slice(self, video_bytes: bytes, render_jobs, audio_map, **kwargs):
        self.calls.append(f"render:{len(video_bytes)}:{len(render_jobs)}")
        if self.fail_first_render and not video_bytes:
            self.fail_first_render = False
            raise FileNotFoundError("Staged 25fps video missing for job")
        return b"MP4_BYTES_OUT", {"spans_rendered": len(render_jobs), "actual_run_usd": 0.05}

    def reset_timeline(self) -> None:
        self.calls.append("reset")

    def get_timeline(self) -> list[dict[str, Any]]:
        return [{"stage": "Stage 1"}]

    def cleanup_job(self, job_id: str) -> bool:
        self.calls.append(f"cleanup:{job_id}")
        return True


def test_json_safe_bytes_roundtrip_replaces_pickle() -> None:
    payload = {"shots": [{"shot_id": 0, "thumb_jpg": b"\xff\xd8\xffJPEG", "scores": [1.0, 2.0]}]}
    encoded = json.loads(json.dumps(_to_json_safe(payload)))
    decoded = _from_json_safe(encoded)
    assert decoded == payload
    assert isinstance(decoded["shots"][0]["thumb_jpg"], bytes)


def test_http_rpc_roundtrip_auth_and_cold_restart_retry() -> None:
    stub = _StubWorker()
    token = "test-secret-token"

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            if self.headers.get("Authorization") != f"Bearer {token}":
                self.send_response(401)
                self.end_headers()
                return
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
            try:
                out = handle_rpc(body["action"], body["payload"], worker=stub)
                raw = json.dumps(out).encode("utf-8")
                self.send_response(200)
            except Exception as exc:
                raw = json.dumps({"ok": False, "error": str(exc)}).encode("utf-8")
                self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        bad_client = GPUClient(worker_url=f"http://127.0.0.1:{port}", worker_token="wrong")
        with pytest.raises(RuntimeError, match="HTTP 401"):
            bad_client.prepare(b"VID", stage_job_id="j1")

        client = GPUClient(worker_url=f"http://127.0.0.1:{port}", worker_token=token)
        bg, stats, tracks = client.prepare(b"VIDEO123", stage_job_id="j1")
        assert bg == b"fLaC_bg"
        assert tracks["shots"][0]["thumb_jpg"] == b"\xff\xd8\xff\xe0thumb"

        # First render omits video_bytes -> server raises missing staged -> client automatically retries with video_bytes!
        mp4, rstats = client.render([{"f0": 0, "f1": 10}], {"a.wav": b"fLaC"}, stage_job_id="j1", video_bytes=b"VIDEO123")
        assert mp4 == b"MP4_BYTES_OUT"
        assert rstats["spans_rendered"] == 1
        assert "render:0:1" in stub.calls and "render:8:1" in stub.calls
    finally:
        srv.shutdown()
        srv.server_close()


def test_presigned_url_video_handoff_bypasses_payload_cap() -> None:
    stub = _StubWorker()
    uploaded: list[bytes] = []

    class _MediaHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            data = b"PRESIGNED_VIDEO_PAYLOAD"
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_PUT(self) -> None:
            uploaded.append(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MediaHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        out_p = handle_rpc("prepare", {"video_url": f"http://127.0.0.1:{port}/in.mp4", "stage_job_id": "j2"}, worker=stub)
        assert out_p["ok"] is True
        assert f"prepare:{len(b'PRESIGNED_VIDEO_PAYLOAD')}:j2" in stub.calls

        stub.fail_first_render = False
        out_r = handle_rpc(
            "render",
            {
                "video_url": f"http://127.0.0.1:{port}/in.mp4",
                "output_put_url": f"http://127.0.0.1:{port}/out.mp4",
                "render_jobs": [{"f0": 0, "f1": 10}],
                "audio_bytes_map_b64": {},
                "stage_job_id": "j2",
            },
            worker=stub,
        )
        assert out_r["output_uploaded"] is True
        assert "mp4_b64" not in out_r
        assert uploaded == [b"MP4_BYTES_OUT"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_server_refuses_public_bind_without_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DUBSYNC_WORKER_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="DUBSYNC_WORKER_TOKEN"):
        serve_http(host="0.0.0.0", port=8080)


def test_create_gpu_client_error_names_real_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="DUBSYNC_WORKER_URL"):
        create_gpu_client(Settings())
