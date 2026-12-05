"""FastAPI integration tests covering health, defaults, job lifecycle, SSE, Range requests, and delete."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.pipeline.audio_utils import run_ffmpeg


def _make_sample_mp4(path: Path) -> bytes:
    if shutil.which("ffmpeg"):
        run_ffmpeg(
            [
                "-f",
                "lavfi",
                "-i",
                "color=c=0x1e293b:s=320x240:d=1.2",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=1.2:sample_rate=44100",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-shortest",
                str(path),
            ]
        )
        return path.read_bytes()
    # Fallback synthetic bytes if ffmpeg is missing
    data = b"\x00\x00\x00\x18ftypmp42" + (b"\x00" * 2048)
    path.write_bytes(data)
    return data


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    settings = Settings(
        DUBSYNC_DATA_DIR=tmp_path / "jobs",
        DUBSYNC_CACHE_DIR=tmp_path / "cache",
        DUBSYNC_VENV_ROOT=tmp_path / "venvs",
        DUBSYNC_MOCK_PIPELINE=True,
    )
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client


def test_health_and_defaults_endpoints(client: TestClient) -> None:
    health = client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["mock_pipeline"] is True
    assert set(body["venvs"].keys()) == {"stems", "asr", "qtts", "seedvc", "cbvc", "lipsync"}

    defaults = client.get("/api/config/defaults")
    assert defaults.status_code == 200
    d = defaults.json()
    assert d["default_options"]["stem_model"] == "bs_roformer"
    assert d["default_options"]["translator"] == "local_qwen3_4b"
    assert d["default_options"]["voice_strategy"] == "bootstrap_cbvc_qwen3_icl"
    assert d["default_options"]["lipsync_engine"] == "latentsync_v16"
    assert d["default_options"]["inference_steps"] == 20
    assert d["default_options"]["accent_style_prompt"] == ""
    assert d["default_options"]["multi_speaker"] is False
    es_lang = next(lang for lang in d["languages"] if lang["code"] == "es")
    assert "Spain (Castilian Madrid)" in es_lang["accents"]
    assert "Mexico (CDMX)" in es_lang["accents"]
    assert "Colombia (Bogotá)" in es_lang["accents"]
    assert "Argentina (Rioplatense)" in es_lang["accents"]
    assert "Latin America (Neutral)" in es_lang["accents"]


def test_full_mock_job_lifecycle_sse_range_and_delete(client: TestClient, tmp_path: Path) -> None:
    sample_bytes = _make_sample_mp4(tmp_path / "clip.mp4")

    options = {
        "source_lang": "en",
        "target_lang": "es",
        "accent": "Spain (Castilian Madrid)",
        "accent_style_prompt": "Warm Madrid broadcaster, natural Castilian idioms",
        "stem_model": "bs_roformer",
        "translator": "local_qwen3_4b",
        "voice_strategy": "bootstrap_cbvc_qwen3_icl",
        "lipsync_engine": "latentsync_v16",
        "inference_steps": 20,
        "mix_room_tone": True,
    }
    resp = client.post(
        "/api/jobs",
        files={"file": ("clip.mp4", sample_bytes, "video/mp4")},
        data={"options": json.dumps(options)},
    )
    assert resp.status_code == 201
    created = resp.json()
    job_id = created["id"]
    assert created["mock_mode"] is True

    # Poll until mock job finishes
    deadline = time.time() + 15.0
    job = created
    while time.time() < deadline:
        r = client.get(f"/api/jobs/{job_id}")
        assert r.status_code == 200
        job = r.json()
        if job["status"] in ("completed", "failed"):
            break
        time.sleep(0.1)

    assert job["status"] == "completed", f"Job failed: {job.get('error')}"
    assert job["progress"] == 100.0
    assert len(job["stages"]) == 5
    assert all(s["status"] == "completed" for s in job["stages"])
    for expected_artifact in (
        "source.mp4",
        "vocals_stem.wav",
        "bg_stem.wav",
        "dubbed_vocals_dry.wav",
        "dubbed_audio.wav",
        "final_dubbed.mp4",
    ):
        assert expected_artifact in job["artifacts"]

    # List jobs includes created job
    list_resp = client.get("/api/jobs")
    assert list_resp.status_code == 200
    assert any(j["id"] == job_id for j in list_resp.json())

    # SSE endpoint streams initial snapshot for completed job and closes cleanly
    with client.stream("GET", f"/api/jobs/{job_id}/events") as sse_resp:
        assert sse_resp.status_code == 200
        assert "text/event-stream" in sse_resp.headers["content-type"]
        sse_text = "".join(sse_resp.iter_text())
        assert "event: snapshot" in sse_text
        assert job_id in sse_text

    # HTTP Range request against final_dubbed.mp4
    range_resp = client.get(
        f"/api/jobs/{job_id}/artifacts/final_dubbed.mp4",
        headers={"Range": "bytes=0-127"},
    )
    assert range_resp.status_code == 206
    assert range_resp.headers["accept-ranges"] == "bytes"
    assert range_resp.headers["content-range"].startswith("bytes 0-127/")
    assert len(range_resp.content) == 128

    # Full artifact fetch for dubbed_audio.wav
    wav_resp = client.get(f"/api/jobs/{job_id}/artifacts/dubbed_audio.wav")
    assert wav_resp.status_code == 200
    assert len(wav_resp.content) > 44

    # Invalid artifact name blocked (prevents path traversal)
    bad_art = client.get(f"/api/jobs/{job_id}/artifacts/job.json")
    assert bad_art.status_code == 404

    # Delete job removes record and artifacts
    del_resp = client.delete(f"/api/jobs/{job_id}")
    assert del_resp.status_code == 204
    assert client.get(f"/api/jobs/{job_id}").status_code == 404


def test_create_job_rejects_invalid_options_json(client: TestClient) -> None:
    resp = client.post(
        "/api/jobs",
        files={"file": ("clip.mp4", b"dummy", "video/mp4")},
        data={"options": "{not-valid-json"},
    )
    assert resp.status_code == 422
