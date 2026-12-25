"""GPU worker orchestration tests (models stubbed, no CUDA): staging, restart recovery, and decode overlap."""

from __future__ import annotations

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import httpx
import pytest

import libredub.gpu.worker as worker_mod
from libredub.gpu.jobs import JobStore
from libredub.gpu.server import create_http_server
from libredub.gpu.profile import build_gpu_profile
from libredub.gpu.worker import LibreDubWorker
from libredub.stage3_voice.gpu_drama3 import AudioCppDrama3Engine


@pytest.fixture
def worker(monkeypatch: pytest.MonkeyPatch) -> Iterator[LibreDubWorker]:
    def _normalize(source: Path, out_mp4: Path) -> float:
        out_mp4.write_bytes(b"25fps:" + source.read_bytes())
        return 0.1

    def _render(frames: list, jobs: list, audio: dict, **kwargs: Any) -> tuple[bytes, dict[str, Any]]:
        return b"|".join(frames), {"spans_rendered": len(jobs)}

    monkeypatch.setattr(worker_mod, "normalize_video_to_25fps_bt709", _normalize)
    monkeypatch.setattr(worker_mod, "_decode_video_frames_rgb", lambda path: [path.read_bytes()])
    monkeypatch.setattr(worker_mod, "_load_tbdub_pipeline", lambda **_k: ("pipeline", "prompt"))
    monkeypatch.setattr(worker_mod, "build_fast_dit_engine", lambda pipeline, prompt, **_k: "fast_fn")
    monkeypatch.setattr(worker_mod, "_run_tbdub_slice_impl", _render)
    w = LibreDubWorker(gpu_profile=build_gpu_profile(name="RTX 5090", total_vram_gib=32.0, cc_major=12, cc_minor=0))
    yield w
    w.shutdown()


def test_render_needs_staged_video_and_recovers_from_an_upload(worker: LibreDubWorker) -> None:
    with pytest.raises(FileNotFoundError, match="missing for job 'j1'"):
        worker.run_lipsync_slice(b"", [], {}, stage_job_id="j1")
    out, stats = worker.run_lipsync_slice(b"VIDEO", [{}], {}, stage_job_id="j1")
    assert out == b"25fps:VIDEO" and stats["spans_rendered"] == 1
    # The upload is staged, so the next call needs no video.
    assert worker.run_lipsync_slice(b"", [], {}, stage_job_id="j1")[0] == b"25fps:VIDEO"


def test_render_decodes_while_a_background_load_still_holds_the_gpu(
    worker: LibreDubWorker, monkeypatch: pytest.MonkeyPatch
) -> None:
    decoded = threading.Event()
    monkeypatch.setattr(worker_mod, "_decode_video_frames_rgb", lambda path: (decoded.set(), [b"f"])[1])
    worker._gpu_lock.acquire()
    try:
        t = threading.Thread(target=worker.run_lipsync_slice, args=(b"V", [], {}), kwargs={"stage_job_id": "j"})
        t.start()
        assert decoded.wait(5.0)
        t.join(0.5)
        assert t.is_alive()  # rendering itself still waits for the GPU
    finally:
        worker._gpu_lock.release()
    t.join(5.0)
    assert not t.is_alive()


@pytest.fixture
def stems_calls(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Stub the models of prepare and voice conversion; records what they read."""
    calls = SimpleNamespace(separations=[], used_vocals=[])

    def _stems(
        source: Path, separators: Any, *, clean_vocals_44k_path: Path, clean_vocals_16k_path: Path | None = None, **_: Any
    ):
        calls.separations.append(source.read_bytes())
        clean_vocals_44k_path.write_bytes(b"clean:" + source.read_bytes())
        if clean_vocals_16k_path is not None:
            clean_vocals_16k_path.write_bytes(b"16k")
        return b"bg", {"total_s": 1.0}

    def _tracks(video: str, *_models: Any, wait_clean_vocals_fn: Any) -> dict[str, Any]:
        assert Path(video).exists() and wait_clean_vocals_fn().exists()
        return {"total_frames": 25, "shots": [], "stats": {}}

    class _Converter:
        def __init__(self, *_a: Any, **_k: Any) -> None: ...

        def convert_speaker_clips(self, vocals: Path, refs: Any, clips: Any):
            calls.used_vocals.append(vocals.read_bytes())
            return {"anchor": b"cloned"}, {}

    monkeypatch.setattr(worker_mod, "ensure_stems_weights", lambda **_: None)
    monkeypatch.setattr(worker_mod, "ensure_vision_asd_weights", lambda: (None, None, None))
    monkeypatch.setattr(worker_mod, "ensure_openvoice_v2_weights", lambda: ())
    monkeypatch.setattr(worker_mod, "_build_stems_separators", lambda: ())
    monkeypatch.setattr(worker_mod, "_run_stems_impl", _stems)
    monkeypatch.setattr(worker_mod, "_extract_tracks_and_asd_gpu", _tracks)
    monkeypatch.setattr(worker_mod, "_RetinaFaceGPU", lambda *a, **k: None)
    monkeypatch.setattr(worker_mod, "_LightASDScorer", lambda *a, **k: None)
    monkeypatch.setattr(worker_mod, "_OpenVoiceV2Converter", _Converter)
    return calls


def test_prepare_stages_files_that_voice_conversion_reuses(
    worker: LibreDubWorker, stems_calls: SimpleNamespace
) -> None:
    bg, _, tracks = worker.prepare_media_and_stems(b"VIDEO", stage_job_id="j1")
    assert bg == b"bg" and tracks["total_frames"] == 25
    converted, _ = worker.convert_voices_batch({}, {}, stage_job_id="j1")
    assert converted == {"anchor": b"cloned"} and stems_calls.used_vocals == [b"clean:VIDEO"]
    assert len(stems_calls.separations) == 1

    # Worker restarted: without the video it says so, with the video it separates the vocals again.
    with pytest.raises(FileNotFoundError, match="missing for job 'j2'"):
        worker.convert_voices_batch({}, {}, stage_job_id="j2")
    worker.convert_voices_batch({}, {}, stage_job_id="j2", fallback_video_bytes=b"AGAIN")
    assert stems_calls.separations == [b"VIDEO", b"AGAIN"] and stems_calls.used_vocals[-1] == b"clean:AGAIN"

    assert worker.cleanup_job("j1") is True
    assert not (worker._local_jobs_dir / "j1").exists()

    # Renders that stage their video again leave the copies of other jobs, which may be running, alone.
    for job_id in ("r1", "r2", "r3"):
        worker.run_lipsync_slice(b"VIDEO", [], {}, stage_job_id=job_id)
    assert (worker._local_jobs_dir / "j2").exists()

    # New jobs push out old copies, also those staged again.
    for job_id in ("j3", "j4", "j5"):
        worker.prepare_media_and_stems(b"VIDEO", stage_job_id=job_id)
    assert {p.name for p in worker._local_jobs_dir.iterdir()} == {"j3", "j4", "j5"}


def test_overlapping_jobs_keep_their_staged_files_and_old_ones_are_pruned(
    worker: LibreDubWorker, stems_calls: SimpleNamespace
) -> None:
    jobs = [f"j{i}" for i in range(5)]
    with ThreadPoolExecutor(max_workers=5) as pool:
        with worker._gpu_lock:
            uploads = [pool.submit(worker.prepare_media_and_stems, b"V", stage_job_id=job) for job in jobs]
            time.sleep(0.2)  # every upload is waiting for the GPU
        assert [f.result()[0] for f in uploads] == [b"bg"] * 5
    assert len(list(worker._local_jobs_dir.iterdir())) == 3
    for job in jobs:
        worker.convert_voices_batch({}, {}, stage_job_id=job, fallback_video_bytes=b"V")
    assert len(list(worker._local_jobs_dir.iterdir())) == 3


def test_new_jobs_leave_the_files_of_a_starting_render_alone(
    worker: LibreDubWorker, stems_calls: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    normalize = worker_mod.normalize_video_to_25fps_bt709

    def _normalize(source: Path, out_mp4: Path) -> float:
        if source.parent.name == "r":
            for job in ("j1", "j2", "j3", "j4"):
                worker.prepare_media_and_stems(b"NEW", stage_job_id=job)
        return normalize(source, out_mp4)

    monkeypatch.setattr(worker_mod, "normalize_video_to_25fps_bt709", _normalize)
    assert worker.run_lipsync_slice(b"VIDEO", [], {}, stage_job_id="r")[0] == b"25fps:VIDEO"
    worker.prepare_media_and_stems(b"NEW", stage_job_id="j5")
    assert {p.name for p in worker._local_jobs_dir.iterdir()} == {"j3", "j4", "j5"}


@pytest.mark.parametrize("error", [httpx.RemoteProtocolError, httpx.ReadTimeout], ids=["crash", "hang"])
@pytest.mark.parametrize(
    ("losses", "voiced", "requests"),
    [(1, ["a", "b", "c", "d"], 5), (2, ["a"], 3)],
    ids=["recovers", "gives-up"],
)
def test_voice_restarts_a_lost_drama3_server_once(
    worker: LibreDubWorker,
    monkeypatch: pytest.MonkeyPatch,
    error: type[httpx.TransportError],
    losses: int,
    voiced: list[str],
    requests: int,
) -> None:
    events: list[str] = []

    class _Engine(AudioCppDrama3Engine):
        is_awake = False

        def ensure_awake(self) -> None:
            if not self.is_awake:
                events.append("start")
            self.is_awake = True

        def unload(self) -> None:
            self.is_awake = False

    def _speech(request: httpx.Request) -> httpx.Response:
        text = json.loads(request.content)["input"]
        events.append(text)
        if text == "b" and events.count("b") <= losses:
            engine.is_awake = error is httpx.ReadTimeout  # a hung server still runs
            raise error("server lost")
        return httpx.Response(200, content=b"RIFF" * 100)

    engine = worker._drama3_engine = _Engine(model_path="")
    real_client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: real_client(**kw, transport=httpx.MockTransport(_speech)))
    monkeypatch.setattr(worker_mod, "ensure_drama3_weights", lambda: None)
    soundfile = SimpleNamespace(read=lambda *_a, **_k: (None, 24000), write=lambda *_a, **_k: None)
    monkeypatch.setitem(sys.modules, "soundfile", soundfile)

    jobs = [{"key": k, "speaker_id": "S", "text": k, "delivery_style": ""} for k in "abcd"]
    wavs, stats = worker.synthesize_drama3_batch({"S": {"wav_bytes": b"", "text": "ref"}}, jobs)
    assert list(wavs) == voiced and [*voiced, *stats["clips_failed"]] == list("abcd")
    assert events.count("start") == 2 and len(events) - 2 == requests


@pytest.fixture
def http(worker: LibreDubWorker, tmp_path: Path) -> Iterator[httpx.Client]:
    """The documented local setup: a worker reachable over HTTP without a token."""
    httpd = create_http_server("127.0.0.1", 0, worker=worker, job_store=JobStore(tmp_path / "jobs"))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    with httpx.Client(base_url=f"http://127.0.0.1:{httpd.server_address[1]}", timeout=30.0) as client:
        yield client
    httpd.shutdown()
    httpd.server_close()


def test_rpc_job_ids_cannot_reach_outside_the_job_folder(
    worker: LibreDubWorker, http: httpx.Client, tmp_path: Path
) -> None:
    models = tmp_path / "models"
    models.mkdir()
    inside = worker._local_jobs_dir / "libredub_0123456789"
    inside.mkdir()

    def _post(action: str, job_id: str) -> httpx.Response:
        payload = {"stage_job_id": job_id, "video_b64": "QUJD", "fallback_video_b64": "QUJD"}
        return http.post("/rpc", json={"action": action, "payload": payload})

    for action in ("cleanup", "render", "convert_voices", "prepare"):
        for job_id in (str(models), "../staged_jobs", "..", ".", ""):
            r = _post(action, job_id)
            assert r.status_code == 400 and "Invalid job_id" in r.json()["error"], (action, job_id, r.text)
    assert models.is_dir() and not list(models.iterdir())
    assert list(worker._local_jobs_dir.iterdir()) == [inside] and not list(inside.iterdir())

    assert _post("render", inside.name).status_code == 200
    assert _post("cleanup", inside.name).json() == {"ok": True, "removed": True}
    assert not inside.exists()


def test_web_pages_cannot_post_to_a_worker_without_a_token(worker: LibreDubWorker, http: httpx.Client) -> None:
    staged = worker._local_jobs_dir / "j1"
    body = '{"action": "cleanup", "payload": {"stage_job_id": "j1"}}'
    lan = {"Host": "192.168.1.5:8080"}  # browsers send no Sec-Fetch-Site to such an address
    for headers, status in (
        ({"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"}, 403),
        ({"Origin": "http://localhost:3000", "Sec-Fetch-Site": "same-site"}, 403),
        ({**lan, "Origin": "https://evil.example"}, 403),
        ({**lan, "Origin": "null"}, 403),
        ({**lan, "Origin": "http://192.168.1.5:8080"}, 200),
        # A page on the worker's own address, behind a reverse proxy that rewrites Host
        ({"Origin": "https://dub.example", "Sec-Fetch-Site": "same-origin"}, 200),
        ({}, 200),  # curl
    ):
        staged.mkdir(exist_ok=True)
        assert http.post("/rpc", content=body, headers=headers).status_code == status, headers
        assert staged.is_dir() is (status == 403)
