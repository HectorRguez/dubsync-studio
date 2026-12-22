"""GPU Client & Server RPC tests — JSON-only transport (no pickle), HTTP auth, and local GPU fallback."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from libredub.config import Settings
from libredub.gpu.client import GPUClient, _from_json_safe, create_gpu_client
from libredub.gpu.server import _to_json_safe, handle_rpc, serve_http


class _StubWorker:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.fail_first_render = True
        self.vocals_staged = True

    def prepare_media_and_stems(self, video_bytes: bytes, **kwargs: Any):
        self.calls.append(f"prepare:{len(video_bytes)}:{kwargs.get('stage_job_id')}")
        return b"fLaC_bg", {"usd": 0.01, "vocals_rms_10hz_db": [-20.0, -18.0]}, {
            "total_frames": 25,
            "shots": [{"shot_id": 0, "thumb_jpg": b"\xff\xd8\xff\xe0thumb"}],
        }

    def convert_voices_batch(self, refs, clips, **kwargs):
        video = kwargs["fallback_video_bytes"]
        self.calls.append(f"convert_voices:{len(video)}")
        if not self.vocals_staged and not video:
            raise FileNotFoundError("Staged clean_vocals_44k.wav missing for job 'j1'.")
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

    def preload_engine(self, target: str) -> bool:
        self.calls.append(f"preload:{target}")
        return target in ("drama3", "tbdub")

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
        assert client.preload("drama3") is True
        assert "preload:drama3" in stub.calls

        # First render omits video_bytes -> server raises missing staged -> client automatically retries with video_bytes!
        mp4, rstats = client.render([{"f0": 0, "f1": 10}], {"a.wav": b"fLaC"}, stage_job_id="j1", video_bytes=b"VIDEO123")
        assert mp4 == b"MP4_BYTES_OUT"
        assert rstats["spans_rendered"] == 1
        assert "render:0:1" in stub.calls and "render:8:1" in stub.calls

        # Voice conversion uploads the video only when the worker lost its staged vocals
        clips = {"SPEAKER_00": [("anchor_SPEAKER_00", b"RIFF")]}
        for staged, expected in ((True, ["convert_voices:0"]), (False, ["convert_voices:0", "convert_voices:8"])):
            stub.calls.clear()
            stub.vocals_staged = staged
            out, _ = client.convert_voices({}, clips, stage_job_id="j1", fallback_video_bytes=b"VIDEO123")
            assert out == {"anchor_SPEAKER_00": b"RIFF_anchor"}
            assert stub.calls == expected
    finally:
        srv.shutdown()
        srv.server_close()


def test_server_refuses_public_bind_without_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LIBREDUB_WORKER_TOKEN", raising=False)
    monkeypatch.delenv("DUBSYNC_WORKER_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="LIBREDUB_WORKER_TOKEN"):
        serve_http(host="0.0.0.0", port=8080)


def test_create_gpu_client_error_when_no_cuda_or_worker_url(monkeypatch: pytest.MonkeyPatch) -> None:
    import libredub.gpu.client as client_mod

    monkeypatch.setattr(client_mod, "_has_local_cuda", lambda: False)
    with pytest.raises(RuntimeError, match="LIBREDUB_WORKER_URL"):
        create_gpu_client(Settings())
