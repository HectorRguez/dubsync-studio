"""GPU Client & Server RPC tests — JSON-only transport (no pickle), HTTP auth, and local GPU fallback."""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

import libredub.gpu.server as server_mod
import libredub.gpu.worker as worker_mod
from libredub.config import Settings, gpu_cost_usd
from libredub.gpu.client import GPUClient, create_gpu_client
from libredub.gpu.jobs import JobStore
from libredub.gpu.profile import build_gpu_profile
from libredub.gpu.server import create_http_server, serve_http


class _StubWorker:
    def __init__(self) -> None:
        self.calls: list[str] = []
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

    def run_lipsync_slice(self, video_bytes: bytes, render_jobs, audio_map, **kwargs):
        self.calls.append(f"render:{len(video_bytes)}:{len(render_jobs)}")
        if not video_bytes:
            raise FileNotFoundError("Staged 25fps video missing for job")
        return b"MP4_BYTES_OUT", {"spans_rendered": len(render_jobs), "actual_run_usd": 0.05}

    def preload_engine(self, target: str) -> bool:
        self.calls.append(f"preload:{target}")
        return target in ("drama3", "tbdub")


def test_http_rpc_roundtrip_auth_and_cold_restart_retry(tmp_path: Path) -> None:
    stub = _StubWorker()
    token = "test-secret-token"

    srv = create_http_server("127.0.0.1", 0, worker=stub, token=token, job_store=JobStore(tmp_path))
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        bad_client = GPUClient(worker_url=f"http://127.0.0.1:{port}", worker_token="wrong")
        for video in (b"VID", bytes(30_000_000)):
            with pytest.raises(RuntimeError, match="HTTP 401"):
                bad_client.prepare(video, stage_job_id="j1")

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


def test_rpc_waits_as_long_as_the_worker_needs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sockets: list[socket.socket] = []
    connect = socket.create_connection
    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: sockets.append(connect(*a, **k)) or sockets[-1])
    waiting: list[tuple[float | None, int, int]] = []

    class _Worker(_StubWorker):
        def run_lipsync_slice(self, *args: Any, **kwargs: Any):
            sock = sockets[-1]
            keepalive = sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE)
            waiting.append((sock.gettimeout(), keepalive, sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE)))
            return b"MP4", {}

    srv = create_http_server("127.0.0.1", 0, worker=_Worker(), job_store=JobStore(tmp_path))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    client = GPUClient(worker_url=f"http://127.0.0.1:{srv.server_address[1]}")
    try:
        assert client.render([], {}, stage_job_id="j1")[0] == b"MP4"
        # No time limit, but the system notices when the connection is gone.
        assert waiting == [(None, 1, 60)]
    finally:
        srv.shutdown()
        srv.server_close()


def test_lost_connection_names_the_worker_and_the_stage() -> None:
    class _DiesWhileSending(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Length", "1000")
            self.end_headers()
            self.wfile.write(b"start")

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _DiesWhileSending)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    client = GPUClient(worker_url=f"http://127.0.0.1:{srv.server_address[1]}")
    failure = f"Connection to the GPU worker at {client.worker_url} failed during 'render'"
    try:
        with pytest.raises(RuntimeError, match=f"{failure}: IncompleteRead"):
            client.render([], {}, stage_job_id="j1")
    finally:
        srv.shutdown()
        srv.server_close()
    with pytest.raises(RuntimeError, match=f"{failure}: .*refused"):
        client.render([], {}, stage_job_id="j1")


def test_worker_that_dies_during_a_stage_is_not_reported_as_a_failed_preload() -> None:
    with socket.create_server(("127.0.0.1", 0)) as listener:

        def _die() -> None:
            conn, _ = listener.accept()
            listener.close()
            conn.recv(65536)
            conn.close()

        threading.Thread(target=_die, daemon=True).start()
        client = GPUClient(worker_url=f"http://127.0.0.1:{listener.getsockname()[1]}")
        with pytest.raises(RuntimeError, match="failed during 'render'"):
            client.render([], {}, stage_job_id="j1")


def test_server_refuses_public_bind_without_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LIBREDUB_WORKER_TOKEN", raising=False)
    monkeypatch.delenv("DUBSYNC_WORKER_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="LIBREDUB_WORKER_TOKEN"):
        serve_http(host="0.0.0.0", port=8080)


@pytest.mark.parametrize(
    ("dotenv", "argv", "address", "auth"),
    [
        ("", [], "127.0.0.1:8080", "loopback-only"),
        ("", ["--host", "0.0.0.0", "--allow-insecure-no-auth"], "0.0.0.0:8080", "NONE"),
        ("LIBREDUB_WORKER_TOKEN=s\nLIBREDUB_WORKER_PORT=9000\n", [], "0.0.0.0:9000", "token"),
    ],
)
def test_server_startup_line_names_address_and_access(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    dotenv: str,
    argv: list[str],
    address: str,
    auth: str,
) -> None:
    (tmp_path / ".env").write_text(dotenv, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("os.environ", {})
    monkeypatch.setattr(server_mod, "LibreDubWorker", MagicMock())
    monkeypatch.setattr(server_mod, "create_http_server", MagicMock())
    server_mod.main(argv)
    out = capsys.readouterr().out
    assert f"http://{address} " in out and f"auth={auth}" in out


def test_create_gpu_client_error_when_no_cuda_or_worker_url(monkeypatch: pytest.MonkeyPatch) -> None:
    import libredub.gpu.client as client_mod

    monkeypatch.setattr(client_mod, "_has_local_cuda", lambda: False)
    with pytest.raises(RuntimeError, match="LIBREDUB_WORKER_URL"):
        create_gpu_client(Settings())


@pytest.mark.parametrize(
    ("start", "ending", "exit_code"),
    [
        ("cli.main(['voice', '.', '--script', '.', '--out', '.'])", "raise RuntimeError('voice failed')", 1),
        # SIGTERM does not wait for work in other threads
        (
            "cli.main(['voice', '.', '--script', '.', '--out', '.'])",
            "ThreadPoolExecutor().submit(time.sleep, 20); signal.raise_signal(signal.SIGTERM)",
            143,
        ),
        ("server_mod.main([])", "signal.raise_signal(signal.SIGINT)", -signal.SIGINT),
        ("server_mod.main([])", "signal.raise_signal(signal.SIGTERM)", 143),
        # A closed terminal sends SIGHUP, which nohup ignores
        ("signal.signal(signal.SIGHUP, signal.SIG_DFL); server_mod.main([])", "signal.raise_signal(signal.SIGHUP)", 129),
        (
            "signal.signal(signal.SIGHUP, signal.SIG_IGN); server_mod.main([])",
            "signal.raise_signal(signal.SIGHUP); signal.raise_signal(signal.SIGTERM)",
            143,
        ),
    ],
)
def test_worker_process_stops_its_voice_server_when_it_ends(
    tmp_path: Path, start: str, ending: str, exit_code: int
) -> None:
    voice_server = tmp_path / "audiocpp_server"
    voice_server.write_text('#!/bin/sh\necho $$ >> "$0.pids"\nexec sleep 20\n', encoding="utf-8")
    voice_server.chmod(0o755)
    code = f"""
import signal, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import libredub.cli as cli
import libredub.gpu.client as client_mod
import libredub.gpu.server as server_mod
import libredub.gpu.worker as worker_mod
import libredub.stage3_voice.gpu_drama3 as drama3_mod
from libredub.gpu.profile import build_gpu_profile

sys.modules["torch"] = None
client_mod._has_local_cuda = lambda: True
worker_mod.detect_gpu_profile = lambda: build_gpu_profile(name="GPU", total_vram_gib=32.0, cc_major=12, cc_minor=0)
drama3_mod._wait_http_ready = lambda *_a, **_k: None

def voice(worker):
    engine = worker._drama3_engine
    engine.server_bin = engine.model_path = {str(voice_server)!r}
    engine.port = 0

    def request():
        while True:  # a voice request restarts a server that stopped
            engine.ensure_awake()
            time.sleep(0.01)

    threading.Thread(target=request, daemon=True).start()
    while not (engine.is_awake and Path(engine.server_bin + ".pids").exists()):
        time.sleep(0.01)
    print(worker._base_tmp, file=sys.__stdout__, flush=True)
    {ending}

cli.run_voice_stage = lambda _video, _script, _out, settings: voice(client_mod.create_gpu_client(settings)._worker)
server_mod.create_http_server = lambda *_a, worker, **_k: SimpleNamespace(
    serve_forever=lambda: voice(worker), server_close=lambda: None
)
{start}
"""
    env = {**os.environ, "LIBREDUB_MODELS_DIR": str(tmp_path), "LIBREDUB_WORKER_URL": ""}
    run = subprocess.run([sys.executable, "-c", code], env=env, stdout=subprocess.PIPE, text=True, timeout=10)
    assert run.returncode == exit_code
    for pid in Path(f"{voice_server}.pids").read_text(encoding="utf-8").split():
        with pytest.raises(ProcessLookupError):
            os.kill(int(pid), 0)
    assert not Path(run.stdout.splitlines()[-1]).exists()


def test_server_uses_the_hourly_gpu_price_from_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    env = {"LIBREDUB_MODELS_DIR": str(tmp_path), "LIBREDUB_JOBS_DIR": str(tmp_path / "jobs")}
    monkeypatch.setattr(os, "environ", env)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setitem(sys.modules, "torch", None)
    profile = build_gpu_profile(name="GPU", total_vram_gib=32.0, cc_major=12, cc_minor=0)
    monkeypatch.setattr(worker_mod, "detect_gpu_profile", lambda: profile)
    monkeypatch.setattr(ThreadingHTTPServer, "serve_forever", lambda _self: None)
    monkeypatch.chdir(tmp_path)
    assert gpu_cost_usd(3600.0) == 0.4

    (tmp_path / ".env").write_text("LIBREDUB_GPU_HOURLY_USD=36\n", encoding="utf-8")
    server_mod.main(["--port", "0"])
    assert gpu_cost_usd(100.0) == 1.0
    assert "usd_per_hour=36.0" in capsys.readouterr().out

    env["LIBREDUB_GPU_HOURLY_USD"] = "$0.40"
    with pytest.raises(ValueError, match="LIBREDUB_GPU_HOURLY_USD must be a number"):
        server_mod.main(["--port", "0"])
