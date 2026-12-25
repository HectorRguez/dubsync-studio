"""End-to-end tests for the stateful Docker HTTP job endpoints (`/v1/jobs/*`)."""

from __future__ import annotations

import http.client
import json
import math
import random
import socket
import struct
import subprocess
import threading
import tracemalloc
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import pytest

import libredub.gpu.server as server_mod
import libredub.stages as stages_mod
from libredub.cli import main as cli_main
from libredub.common.ffmpeg import encode_wav_to_flac_bytes
from libredub.gpu.jobs import JobStore, parse_multipart_form
from libredub.gpu.server import create_http_server
from libredub.stage4_lipsync.vision_tiebreak import build_contact_sheet_ffmpeg


def _make_wav_bytes(duration_s: float = 1.5, sr: int = 24000, freq: float = 320.0) -> bytes:
    import io

    n = int(sr * duration_s)
    samples = [int(0.25 * 32767.0 * math.sin(2.0 * math.pi * freq * i / sr)) for i in range(n)]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{n}h", *samples))
    return buf.getvalue()


def _make_mp4(path: Path, duration_s: float = 3.0) -> Path:
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"color=c=0x223344:s=320x180:r=25:d={duration_s}",
            "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=44100:duration={duration_s}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path),
        ],
        check=True,
    )
    return path


def _make_jpg_bytes(tmp_path: Path) -> bytes:
    p = tmp_path / "kf.jpg"
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=0x334455:s=320x180:d=0.1",
            "-frames:v", "1", str(p),
        ],
        check=True,
    )
    return p.read_bytes()


def _two_face_tracks(kf_jpg: bytes, *, n_shots: int = 1, shot_frames: int = 75) -> dict[str, Any]:
    """Stage 1 result where every shot shows two faces that Light-ASD cannot tell apart."""
    n = shot_frames
    return {
        "total_frames": n_shots * n,
        "cut_indices": [i * n for i in range(n_shots)],
        "shots": [
            {
                "shot_id": i,
                "s0": i * n,
                "s1": (i + 1) * n,
                "keyframe_jpg": kf_jpg,
                "tracks": [
                    {"track_id": 0, "obs_range": [0, n - 1], "bboxes": [[20, 20, 120, 120]] * n, "asd_scores": [0.05] * n},
                    {"track_id": 1, "obs_range": [0, n - 1], "bboxes": [[180, 20, 280, 120]] * n, "asd_scores": [0.02] * n},
                ],
            }
            for i in range(n_shots)
        ],
        "stats": {},
    }


class _StubWorker:
    def __init__(self, tmp_path: Path) -> None:
        self.kf_jpg = _make_jpg_bytes(tmp_path)
        bg_wav = tmp_path / "bg_src.wav"
        bg_wav.write_bytes(_make_wav_bytes(3.0, sr=44100, freq=180.0))
        self.bg_flac = encode_wav_to_flac_bytes(bg_wav)
        self.short_take_wav = _make_wav_bytes(0.6, sr=24000, freq=340.0)
        self.raw_tracks = _two_face_tracks(self.kf_jpg)
        self.prepare_calls: list[dict[str, Any]] = []
        self.rendered_jobs: list[dict[str, Any]] = []
        self.rendered_nle = False
        self.cleaned: list[str] = []

    def prepare_media_and_stems(self, _video: bytes, *, stage_job_id: str, transcribe: bool = False, source_lang: str = "", **_kw):
        self.prepare_calls.append({"transcribe": transcribe, "source_lang": source_lang})
        stats: dict[str, Any] = {
            "usd": 0.002,
            "vocals_rms_10hz_db": [-20.0] * 30,
            "vocal_env_25hz_db": [-60.0] * 5 + [-18.0] * 60 + [-60.0] * 10,
        }
        if transcribe:
            stats["transcript"] = {
                "model": "openai/whisper-large-v3-turbo",
                "language": source_lang or "en",
                "wall_s": 1.1,
                "full_text": "You're a rock star.",
                "segments": [{"start": 0.2, "end": 1.6, "text": "You're a rock star."}],
                "words": [{"w": "star.", "start": 1.2, "end": 1.6}],
                "untranscribed_vocal_tails": [
                    {"start_s": 1.6, "end_s": 2.6, "duration_s": 1.0, "after_word": "star.", "window": [0.2, 2.6]}
                ],
            }
        return self.bg_flac, stats, self.raw_tracks

    def convert_voices_batch(self, _ref_windows, clips_by_speaker, **_kw):
        return {key: wav for pairs in clips_by_speaker.values() for key, wav in pairs}, {"usd": 0.0005}

    def synthesize_drama3_batch(self, _refs, jobs):
        return {j["key"]: self.short_take_wav for j in jobs}, {"usd": 0.001, "clips_synthesized": len(jobs)}

    def run_lipsync_slice(self, video_bytes, render_jobs, audio_map, **kw):
        if not video_bytes:
            raise FileNotFoundError("Staged 25fps video missing for job")
        self.rendered_jobs = list(render_jobs)
        self.audio_formats = [audio[:4] for audio in audio_map.values()]
        self.rendered_nle = bool(kw.get("export_alpha_overlays", False))
        return video_bytes, {"spans_rendered": len(render_jobs), "actual_run_usd": 0.005}

    def cleanup_job(self, stage_job_id: str) -> bool:
        self.cleaned.append(stage_job_id)
        return True

    def preload_engine(self, _target: str) -> bool:
        return True


SAMPLE_VTT = """WEBVTT

NOTE libredub: v1 | src=en | tgt=es | accent=Spain (Castilian Madrid)

NOTE speaker SPEAKER_00 | ref: 00:00.200-00:01.500 | voice: Warm male baritone | visual: Man on the left

NOTE source: You're a rock star.
style: Warm banter | energy: +0.0dB

1
00:00:00.200 --> 00:00:02.600
<v SPEAKER_00>¡Eres una estrella! <chuckle></v>
"""


@pytest.fixture()
def http_job_env(tmp_path: Path):
    worker = _StubWorker(tmp_path)
    store = JobStore(tmp_path / "jobs")
    token = "test-secret-token"
    httpd = create_http_server("127.0.0.1", 0, worker=worker, token=token, job_store=store)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{port}", token, worker, store, tmp_path
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_http_jobs_auth_and_full_lifecycle(http_job_env, monkeypatch: pytest.MonkeyPatch) -> None:
    base_url, token, worker, store, tmp_path = http_job_env
    src_mp4 = _make_mp4(tmp_path / "clip.mp4", duration_s=3.0)
    mp4_bytes = src_mp4.read_bytes()
    auth = {"Authorization": f"Bearer {token}"}

    with httpx.Client(base_url=base_url, timeout=60.0) as client:
        # 1. /health is unauthenticated; /v1/jobs/* enforces Bearer token
        r_health = client.get("/health")
        assert r_health.status_code == 200 and r_health.json()["ok"] is True

        assert client.post("/v1/jobs/prepare", content=mp4_bytes).status_code == 401
        assert client.post("/v1/jobs/prepare", content=mp4_bytes, headers={"Authorization": "Bearer wrong"}).status_code == 401

        # 2. Multipart prepare with Whisper enabled
        r_prep = client.post(
            "/v1/jobs/prepare",
            headers=auth,
            data={"src": "en", "with_whisper": "true"},
            files={"file": ("clip.mp4", mp4_bytes, "video/mp4")},
        )
        assert r_prep.status_code == 200, r_prep.text
        prep = r_prep.json()
        job_id = prep["job_id"]
        assert prep["ok"] is True
        assert prep["shot_boundaries"] == [[0.0, 3.0]]
        assert worker.prepare_calls[-1] == {"transcribe": True, "source_lang": "en"}
        assert len(prep["untranscribed_vocal_tails"]) == 1
        assert "proxy_mp4" in prep["files"]
        assert "transcript_json" in prep["files"]
        # The overview sheet leaves the line for speaker names blank: no script exists yet
        r_sheet = client.get(prep["files"]["contact_sheet_jpg"], headers=auth)
        crop = ["ffmpeg", "-v", "error", "-i", "-", "-vf", "crop=500:16:6:26", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
        assert max(subprocess.run(crop, input=r_sheet.content, capture_output=True, check=True).stdout) < 60

        r_tr = client.get(prep["files"]["transcript_json"], headers=auth)
        assert r_tr.status_code == 200
        assert r_tr.json()["full_text"] == "You're a rock star."
        r_proxy = client.get(prep["files"]["proxy_mp4"], headers=auth)
        assert r_proxy.status_code == 200
        assert r_proxy.content == (store.root_dir / job_id / "work" / "prepare" / "proxy.mp4").read_bytes()
        assert client.get(prep["files"]["proxy_mp4"]).status_code == 401
        assert client.delete(f"/v1/jobs/{job_id}").status_code == 401

        # 3. Upload dub_script.vtt as raw body (curl --data-binary style)
        r_voice = client.post(f"/v1/jobs/{job_id}/voice", headers=auth, content=SAMPLE_VTT.encode("utf-8"))
        assert r_voice.status_code == 200, r_voice.text
        voice = r_voice.json()
        assert voice["flagged_timing_count"] == 1
        assert voice["ambiguous_shots_count"] == 1
        assert "timing_report_json" in voice["files"]
        assert "ambiguous_shots_jpg" in voice["files"]
        assert "ambiguous_shots_json" in voice["files"]

        r_timing = client.get(voice["files"]["timing_report_json"], headers=auth)
        assert r_timing.status_code == 200 and "flagged" in r_timing.json()
        r_ambig = client.get(voice["files"]["ambiguous_shots_jpg"], headers=auth)
        assert r_ambig.status_code == 200 and r_ambig.content[:2] == b"\xff\xd8"

        # 4. Overrides that match nothing in this job are refused before any GPU work
        override = {"shot_id": 0, "speaker_id": "SPEAKER_00", "track_id": 1}
        for bad, reason in (
            ({**override, "shot_id": 9}, "Shots of 'SPEAKER_00': [0]"),
            ({**override, "speaker_id": "SPEAKER_0"}, "Speakers in shot 0: ['SPEAKER_00']"),
            ({**override, "track_id": 7}, "[0, 1]"),
            ({**override, "track_id": "left"}, "integer or null track_id"),
            ({"shot_id": 0, "speaker_id": "SPEAKER_00", "track": 1}, "integer or null track_id"),
        ):
            r_bad = client.post(f"/v1/jobs/{job_id}/render", headers=auth, json={"assignments": [bad]})
            assert r_bad.status_code == 400 and reason in r_bad.json()["error"]
        assert client.post(f"/v1/jobs/{job_id}/render", headers=auth, json={"overrides": [override]}).status_code == 400
        assert worker.rendered_jobs == []

        # 5. Render with face_overrides.json + nle_bundle=true
        overrides = {"assignments": [override]}
        r_render = client.post(
            f"/v1/jobs/{job_id}/render?nle_bundle=true",
            headers={**auth, "Content-Type": "application/json"},
            content=json.dumps(overrides).encode("utf-8"),
        )
        assert r_render.status_code == 200, r_render.text
        ren = r_render.json()
        assert ren["ok"] is True
        assert worker.rendered_nle is True
        assert len(worker.rendered_jobs) == 1 and worker.rendered_jobs[0]["track_id"] == 1
        assert "final_dubbed_mp4" in ren["files"]
        assert "timeline_otioz" in ren["files"]
        assert set(ren["costs_usd"]) == {"prepare_gpu", "voice_gpu", "render_gpu", "total"}
        assert len(worker.cleaned) == 1

        # Malformed overrides are refused without replacing the stored ones
        for bad, error in (
            ({"assignments": [{"shot_id": "one", "speaker_id": "S"}]}, "Face override"),
            ({"assignments": [{"shot_id": None, "speaker_id": "S"}]}, "Face override"),
            ({"nle_bundle": True, "enable_subtitles": False}, "enable_subtitles"),
        ):
            r_bad = client.post(f"/v1/jobs/{job_id}/render", headers=auth, json=bad)
            assert r_bad.status_code == 400 and error in r_bad.json()["error"]

        # The stored face_overrides.json settles the ambiguous shot for later voice and render calls
        worker.rendered_jobs.clear()
        r_voice2 = client.post(f"/v1/jobs/{job_id}/voice", headers=auth, content=SAMPLE_VTT.encode("utf-8"))
        assert r_voice2.json()["ambiguous_shots_count"] == 0
        r_render2 = client.post(f"/v1/jobs/{job_id}/render", headers=auth)
        assert r_render2.status_code == 200
        assert worker.rendered_jobs[0]["track_id"] == 1
        # The second voice run was cached and free; the bill still includes the first one
        assert voice["gpu_cost_usd"] > r_voice2.json()["gpu_cost_usd"] == 0.0
        assert r_render2.json()["costs_usd"] == ren["costs_usd"]
        # The timeline of the first render does not belong to this one
        assert set(r_render2.json()["files"]) == {"final_dubbed_mp4", "metrics_json"}
        assert worker.audio_formats == [b"RIFF"]

        # The CLI renders the same work folder on a remote worker, which gets the audio as FLAC
        monkeypatch.setenv("LIBREDUB_WORKER_URL", "")
        monkeypatch.setenv("LIBREDUB_WORKER_TOKEN", "")
        work_dir = store.root_dir / job_id / "work"
        (work_dir / "final_dubbed.mp4").unlink()
        cli_args = ["render", str(src_mp4), "--out", str(work_dir), "--worker-url", base_url, "--worker-token", token]
        assert cli_main(cli_args) == 0
        assert worker.audio_formats == [b"fLaC"]
        assert (work_dir / "final_dubbed.mp4").is_file()
        assert json.loads((work_dir / "metrics.json").read_text(encoding="utf-8"))["backend"] == "http_gpu"
        assert len(worker.cleaned) == 3 and len(set(worker.cleaned)) == 1

        r_mp4 = client.get(ren["files"]["final_dubbed_mp4"], headers=auth)
        assert r_mp4.status_code == 200
        assert r_mp4.content == (store.root_dir / job_id / "work" / "final_dubbed.mp4").read_bytes()
        r_otioz = client.get(ren["files"]["timeline_otioz"], headers=auth)
        assert r_otioz.status_code == 200 and r_otioz.content[:2] == b"PK"

        # 6. Raw binary upload for prepare (curl --data-binary style)
        r_prep2 = client.post(
            "/v1/jobs/prepare?src=en&filename=raw_clip.mp4",
            headers=auth,
            content=mp4_bytes,
        )
        assert r_prep2.status_code == 200
        assert worker.prepare_calls[-1]["transcribe"] is False
        job_id_2 = r_prep2.json()["job_id"]

        # 7. Delete jobs & verify 404 afterwards
        assert client.delete(f"/v1/jobs/{job_id}", headers=auth).status_code == 200
        assert client.get(ren["files"]["final_dubbed_mp4"], headers=auth).status_code == 404
        assert client.delete(f"/v1/jobs/{job_id_2}", headers=auth).status_code == 200
        assert worker.cleaned[-1] == job_id_2


def test_http_jobs_blocks_path_traversal_and_bad_requests(http_job_env) -> None:
    base_url, token, _worker, store, tmp_path = http_job_env
    src_mp4 = _make_mp4(tmp_path / "clip.mp4", duration_s=2.0)
    auth = {"Authorization": f"Bearer {token}"}

    with httpx.Client(base_url=base_url, timeout=60.0) as client:
        r_prep = client.post("/v1/jobs/prepare?src=en", headers=auth, content=src_mp4.read_bytes())
        assert r_prep.status_code == 200
        job_id = r_prep.json()["job_id"]

        # URL-encoded traversal and a malformed job_id
        assert client.get(f"/v1/jobs/{job_id}/files/%2e%2e%2fjob.json", headers=auth).status_code == 400
        assert client.get(f"/v1/jobs/{job_id}/files/prepare/%2e%2e%2f%2e%2e%2fjob.json", headers=auth).status_code == 400
        assert client.get("/v1/jobs/bad..id/files/prepare/proxy.mp4", headers=auth).status_code == 400

        # Symlink inside work/ pointing outside work/ must return 403
        outside = tmp_path / "secret.txt"
        outside.write_text("secret", encoding="utf-8")
        sym = store.root_dir / job_id / "work" / "escape.txt"
        sym.symlink_to(outside)
        assert client.get(f"/v1/jobs/{job_id}/files/escape.txt", headers=auth).status_code == 403

        # A script that does not name its target language is refused, not dubbed into Spanish
        for header in ("", "NOTE libredub: v1 | from=en | to=fr\n\n"):
            script = f"WEBVTT\n\n{header}00:00.200 --> 00:01.600\nTu es une star.\n"
            r_voice = client.post(f"/v1/jobs/{job_id}/voice", headers=auth, content=script.encode("utf-8"))
            assert r_voice.status_code == 400 and "tgt=" in r_voice.json()["error"]

        # Empty upload and malformed JSON return 400
        assert client.post("/v1/jobs/prepare?src=en", headers=auth, content=b"").status_code == 400
        for body in (b"{bad json", b"\xff"):
            for url in (f"/v1/jobs/{job_id}/render", "/rpc"):
                r_bad = client.post(url, headers=auth, content=body)
                assert r_bad.status_code == 400 and "Invalid JSON" in r_bad.json()["error"]

        # An encoded file part would be stored as text that is no video
        encoded = _multipart_body(b"\r\nREFUQQ==").replace(b"\r\n\r\n\r\n", b"\r\nContent-Transfer-Encoding: Base64\r\n\r\n")
        multipart = {**auth, "Content-Type": "multipart/form-data; boundary=XyZ"}
        r_encoded = client.post("/v1/jobs/prepare", headers=multipart, content=encoded)
        assert r_encoded.status_code == 400 and "Content-Transfer-Encoding" in r_encoded.json()["error"]


def _multipart_body(content: bytes) -> bytes:
    return (
        b'--XyZ\r\nContent-Disposition: form-data; name="src"\r\n\r\nen\r\n'
        b'--XyZ\r\nContent-Disposition: form-data; name="file"; filename="a.mp4"\r\n\r\n' + content + b"\r\n--XyZ--\r\n"
    )


@pytest.mark.parametrize("chunk_size", [1, 7, 1 << 20])
def test_multipart_upload_is_written_to_disk_unchanged(tmp_path: Path, chunk_size: int) -> None:
    content = b"\r\n--Xy\r\r\n--\r\n\r\n\x00--XyZ" * 5 + b"\r\n"
    if chunk_size == 1 << 20:
        content += random.Random(0).randbytes(16 << 20)
    body = _multipart_body(content)
    chunks = (body[i : i + chunk_size] for i in range(0, len(body), chunk_size))
    tracemalloc.start()
    try:
        fields, files = parse_multipart_form("multipart/form-data; boundary=XyZ", chunks, tmp_path)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    name, path = files["file"]
    assert fields == {"src": "en"} and name == "a.mp4" and path.read_bytes() == content
    assert peak < 8 << 20


@pytest.mark.parametrize(
    ("content_type", "body"),
    [("video/mp4", b"v" * 5000), ("multipart/form-data; boundary=XyZ", _multipart_body(b"v" * 5000))],
)
def test_prepare_rejects_an_upload_cut_off_midway(http_job_env, content_type: str, body: bytes) -> None:
    base_url, token, worker, store, _ = http_job_env
    conn = http.client.HTTPConnection(base_url.removeprefix("http://"), timeout=10.0)
    conn.putrequest("POST", "/v1/jobs/prepare")
    for key, value in (
        ("Authorization", f"Bearer {token}"),
        ("Content-Type", content_type),
        ("Content-Length", str(len(body))),
    ):
        conn.putheader(key, value)
    conn.endheaders(body[:3000])
    conn.sock.shutdown(socket.SHUT_WR)
    resp = conn.getresponse()
    assert resp.status == 400 and f"received 3000 of {len(body)} bytes" in json.loads(resp.read())["error"]
    conn.close()
    assert not worker.prepare_calls and not list(store.root_dir.iterdir())


def test_failed_prepare_leaves_no_job_behind(
    http_job_env, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    base_url, token, worker, store, tmp_path = http_job_env
    video = _make_mp4(tmp_path / "clip.mp4", duration_s=0.2).read_bytes()

    staged: list[str] = []

    def _out_of_memory(*_a: Any, stage_job_id: str, **_k: Any) -> None:
        staged.append(stage_job_id)
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(worker, "prepare_media_and_stems", _out_of_memory)
    with httpx.Client(base_url=base_url, headers={"Authorization": f"Bearer {token}"}, timeout=60.0) as client:
        for content, status, error in ((b"", 400, "Empty video"), (b"junk", 500, "ffprobe"), (video, 500, "CUDA")):
            r = client.post("/v1/jobs/prepare", files={"file": ("a.mp4", content)})
            assert r.status_code == status and error in r.json()["error"]
            assert not list(store.root_dir.iterdir())
    assert worker.cleaned[-1:] == staged  # the worker's own copy of the video
    # The server log says where it failed, and the reply names the exception type.
    assert r.json()["error"] == "RuntimeError: CUDA out of memory" and "in _out_of_memory" in capfd.readouterr().err


def test_a_job_runs_one_request_at_a_time(http_job_env, monkeypatch: pytest.MonkeyPatch) -> None:
    base_url, token, _worker, store, _ = http_job_env
    job_id, job_dir, _, _ = store.allocate_job()
    running, finish = threading.Event(), threading.Event()

    def _voice(*_a: Any, **_k: Any) -> None:
        running.set()
        assert finish.wait(10.0)
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(store, "run_voice", _voice)
    url = f"/v1/jobs/{job_id}"
    with (
        httpx.Client(base_url=base_url, headers={"Authorization": f"Bearer {token}"}, timeout=30.0) as client,
        ThreadPoolExecutor() as pool,
    ):
        voice = pool.submit(client.post, f"{url}/voice", content=b"WEBVTT")
        try:
            assert running.wait(10.0)
            for method, path in (("POST", f"{url}/voice"), ("POST", f"{url}/render"), ("DELETE", url)):
                r = client.request(method, path)
                assert r.status_code == 409 and "still running" in r.json()["error"]
            assert job_dir.is_dir()
        finally:
            finish.set()
        assert voice.result().status_code == 500
        assert client.delete(url).status_code == 200 and not job_dir.exists()


def test_download_survives_the_job_being_deleted(http_job_env, monkeypatch: pytest.MonkeyPatch) -> None:
    base_url, token, _worker, store, _ = http_job_env
    job_id, _, _, work_dir = store.allocate_job()
    (work_dir / "a.bin").write_bytes(b"x" * 100)

    def _delete_job(path: Path) -> str:
        path.unlink()
        return "application/octet-stream"

    monkeypatch.setattr(server_mod, "guess_content_type", _delete_job)
    r = httpx.get(f"{base_url}/v1/jobs/{job_id}/files/a.bin", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200 and r.content == b"x" * 100


_ASSIGNMENTS = {"assignments": [{"shot_id": 1, "speaker_id": "SPEAKER_00", "track_id": 0}]}


@pytest.mark.parametrize(
    ("body", "overrides"),
    [
        ({**_ASSIGNMENTS, "nle_bundle": True}, _ASSIGNMENTS),
        ({"face_overrides": _ASSIGNMENTS, "nle_bundle": True}, _ASSIGNMENTS),
        ({"nle_bundle": True}, None),
        ({}, {}),  # clears the stored overrides
    ],
)
def test_render_options_in_the_body_keep_the_face_overrides(
    http_job_env, monkeypatch: pytest.MonkeyPatch, body: dict[str, Any], overrides: dict[str, Any] | None
) -> None:
    base_url, token, _worker, store, _ = http_job_env
    monkeypatch.setattr(store, "run_render", lambda _worker, **kwargs: kwargs)
    for encoding in ("utf-8", "utf-8-sig", "utf-16"):  # Windows PowerShell saves the last two
        r = httpx.post(
            f"{base_url}/v1/jobs/j/render",
            content=json.dumps(body).encode(encoding),
            headers={"Authorization": f"Bearer {token}"},
        )
        assert r.json()["nle_bundle"] is ("nle_bundle" in body) and r.json()["face_overrides_obj"] == overrides


def test_ambiguous_shots_beyond_one_sheet_get_another(http_job_env, monkeypatch: pytest.MonkeyPatch) -> None:
    base_url, token, worker, _store, tmp_path = http_job_env
    monkeypatch.setattr(stages_mod, "MAX_SHEET_PANELS", 2)
    worker.raw_tracks = _two_face_tracks(worker.kf_jpg, n_shots=3, shot_frames=25)
    mp4_bytes = _make_mp4(tmp_path / "clip.mp4").read_bytes()

    with httpx.Client(base_url=base_url, headers={"Authorization": f"Bearer {token}"}, timeout=60.0) as client:
        job_id = client.post("/v1/jobs/prepare", content=mp4_bytes).json()["job_id"]
        voice = client.post(f"/v1/jobs/{job_id}/voice", content=SAMPLE_VTT.encode("utf-8")).json()
        assert voice["ambiguous_shots_count"] == 3
        json_url = voice["files"]["ambiguous_shots_json"]
        shots = client.get(json_url).json()["shots"]
        sheets = ["ambiguous_shots.jpg", "ambiguous_shots.jpg", "ambiguous_shots_2.jpg"]
        assert [(s["shot_id"], s["sheet"]) for s in shots] == list(enumerate(sheets))
        for sheet in set(sheets):
            assert client.get(json_url.replace("ambiguous_shots.json", sheet)).content[:2] == b"\xff\xd8"

        # The next overrides replace the saved ones, so settled shots stay listed until none is left
        for settled, listed in (([0], 3), ([0, 1, 2], 0)):
            overrides = [{"shot_id": i, "speaker_id": "SPEAKER_00", "track_id": 0} for i in settled]
            assert client.post(f"/v1/jobs/{job_id}/render", json=overrides).status_code == 200
            voice = client.post(f"/v1/jobs/{job_id}/voice", content=SAMPLE_VTT.encode("utf-8")).json()
            assert voice["ambiguous_shots_count"] == listed


def test_face_overrides_must_match_the_script_and_survive_its_edits(http_job_env) -> None:
    base_url, token, worker, _store, tmp_path = http_job_env
    worker.raw_tracks = _two_face_tracks(worker.kf_jpg, n_shots=3, shot_frames=25)
    mp4_bytes = _make_mp4(tmp_path / "clip.mp4").read_bytes()
    line_a = "WEBVTT\n\nNOTE libredub: v1 | src=en | tgt=es\n\n00:00.200 --> 00:00.900\n<v A>Hola.</v>\n"
    line_b = "\n00:02.200 --> 00:02.900\n<v B>Hola.</v>\n"

    def _entry(shot_id: int, speaker_id: str, track_id: int = 0) -> dict[str, Any]:
        return {"shot_id": shot_id, "speaker_id": speaker_id, "track_id": track_id}

    with httpx.Client(base_url=base_url, headers={"Authorization": f"Bearer {token}"}, timeout=60.0) as client:
        job_id = client.post("/v1/jobs/prepare", content=mp4_bytes).json()["job_id"]
        voice_url, render_url = f"/v1/jobs/{job_id}/voice", f"/v1/jobs/{job_id}/render"
        assert client.post(voice_url, content=(line_a + line_b).encode()).json()["ambiguous_shots_count"] == 2

        # Shot 1 exists and so does A, but A does not speak in it
        r_bad = client.post(render_url, json=[_entry(1, "A"), _entry(2, "B")])
        assert r_bad.status_code == 400 and "Shots of 'A': [0]" in r_bad.json()["error"]
        assert client.post(render_url, json=[_entry(0, "A"), _entry(2, "B")]).status_code == 200

        # Refused overrides do not replace the saved ones
        assert client.post(render_url, json=[_entry(0, "A", 7)]).status_code == 400
        # A saved entry for a line that left the script blocks nothing
        assert client.post(voice_url, content=line_a.encode()).json()["ambiguous_shots_count"] == 0
        assert client.post(render_url).status_code == 200
        assert [j["shot_id"] for j in worker.rendered_jobs] == [0]

        # It is an error while a shot is still open: here B was renamed
        renamed = (line_a + line_b).replace("<v B>", "<v C>")
        assert client.post(voice_url, content=renamed.encode()).json()["ambiguous_shots_count"] == 2
        r_open = client.post(render_url)
        assert r_open.status_code == 400 and "Speakers in shot 2: ['C']" in r_open.json()["error"]


def test_contact_sheet_accepts_any_speaker_name(tmp_path: Path) -> None:
    shot = {"shot_id": 0, "time_range": "0.0s-1.0s", "num_faces": 1, "keyframe_jpg": _make_jpg_bytes(tmp_path)}
    names = ("O'Brien", "A%B:[x];", "a\\b")
    sheet = build_contact_sheet_ffmpeg([{**shot, "active_speakers": [{"speaker_id": name}]} for name in names])
    assert sheet[:2] == b"\xff\xd8"
