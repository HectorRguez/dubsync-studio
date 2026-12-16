"""Dedicated unit tests for the 100% open-weight Qwen4 + Single-GPU + Modal cost-cap stack."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from app.config import Settings
from app.pipeline.gpu_client import SingleGPUHTTPClient, create_gpu_client
from app.pipeline.qwen4_director import (
    apply_segments_override,
    run_qwen4_director,
)
from app.schemas import SegmentOverride


def test_qwen4_director_batched_syllable_repair_and_slot_normalization(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Qwen4 Director repairs out-of-band lines using MIT syllables.py and normalizes speaker_slot='center'."""
    import app.pipeline.qwen4_director as qmod

    monkeypatch.setattr(qmod, "_extract_1fps_frame_uris", lambda *_a, **_kw: [(0.5, "data:image/jpeg;base64,ZmFrZQ==")])
    call_count = 0

    def fake_chat(messages, *, reasoning_effort="low", max_tokens=16384, **_kw):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            # Initial pass: clause 0 way too long (~30 syllables for a 2.0s = 14 syl budget!) + speaker_slot='center'
            return {
                "content": json.dumps(
                    {
                        "speaker_casting": {"SPEAKER_00": "Adult male host, warm baritone"},
                        "speaker_visuals": {"SPEAKER_00": "Man in navy suit at podium"},
                        "segments": [
                            {
                                "index": 0,
                                "speaker_id": "SPEAKER_00",
                                "speaker_slot": "center",
                                "start": 0.0,
                                "end": 2.0,
                                "source_text": "All systems are ready to go right now.",
                                "translated_text": "Todos los sistemas principales de la estación ya están completamente preparados para arrancar ahora mismo.",
                                "delivery_style": "Excited, energetic shouting",
                                "energy_offset_db": 1.0,
                            }
                        ],
                    }
                ),
                "prompt_tokens": 800,
                "completion_tokens": 120,
                "usd": 0.005,
            }
        # Repair pass: tightens to ~13 syllables (within [0.82x, 1.18x] of 14!)
        assert max_tokens >= 12288
        return {
            "content": json.dumps(
                {
                    "rewrites": [
                        {
                            "index": 0,
                            "translated_text": "Todos los sistemas ya están listos.",
                        }
                    ]
                }
            ),
            "prompt_tokens": 300,
            "completion_tokens": 40,
            "usd": 0.001,
        }

    asr_diar = {
        "clauses": [
            {
                "index": 0,
                "start": 0.0,
                "end": 2.0,
                "speaker_id": "SPEAKER_00",
                "source_text": "All systems are ready to go right now.",
                "prosody": {"rms_rel_db": 4.2, "loudness_cue": "LOUD", "f0_hz": 128.0},
            }
        ],
        "speaker_voice_refs": {"SPEAKER_00": [0.0, 2.0]},
        "speaker_f0_hz": {"SPEAKER_00": 128.0},
    }
    res = run_qwen4_director(
        tmp_path / "dummy.mp4",
        tmp_path / "job",
        asr_diarization=asr_diar,
        chat_fn=fake_chat,
        source_lang="en",
        target_lang="es",
        accent="Spain (Castilian Madrid)",
        multi_speaker=True,
        settings=Settings(GOOGLE_CLOUD_PROJECT=""),
    )
    assert call_count >= 2
    assert len(res.segments) == 1
    assert res.segments[0].speaker_slot in ("auto", "left", "right")  # normalized from 'center'
    assert res.segments[0].translated_text == "Todos los sistemas ya están listos."
    assert res.speaker_visuals["SPEAKER_00"] == "Man in navy suit at podium"
    assert res.estimated_cost_usd >= 0.006


def test_apply_segments_override_sanitizes_tags_and_clamps_energy() -> None:
    segs = apply_segments_override(
        [
            SegmentOverride(
                start=0.5,
                end=2.0,
                text="<chuckle> Hola <whisper>secreto</whisper> <unknown>",
                speaker_id="SPEAKER_01",
                speaker_slot="right",
                energy_offset_db=2.8,
            )
        ]
    )
    assert len(segs) == 1
    assert segs[0].translated_text == "<chuckle> Hola <whisper>secreto</whisper>"
    assert segs[0].text == "Hola secreto"
    assert segs[0].energy_offset_db == pytest.approx(2.0)


def test_modal_worker_enforces_single_container_and_60s_scaledown_defaults(tmp_path: Path) -> None:
    """Guard against Modal billing leaks: max_containers=1 and scaledown_window=60 by default."""
    repo_root = Path(__file__).resolve().parents[2]
    src = (repo_root / "deploy" / "modal_worker.py").read_text(encoding="utf-8")
    assert 'MODAL_MAX_CONTAINERS = max(1, int(os.environ.get("DUBSYNC_MODAL_MAX_CONTAINERS", "1")))' in src
    assert 'MODAL_SCALEDOWN_S = max(30, int(os.environ.get("DUBSYNC_MODAL_SCALEDOWN_S", "60")))' in src
    assert src.count("max_containers=MODAL_MAX_CONTAINERS") == 3
    assert src.count("scaledown_window=MODAL_SCALEDOWN_S") == 3
    assert "scaledown_window=480" not in src
    assert "scaledown_window=360" not in src


def test_single_gpu_http_client_and_worker_routes(tmp_path: Path) -> None:
    """Verify SingleGPUHTTPClient selection and that deploy/colab_dev_worker.py exposes all 5 open-weight endpoints."""
    settings = Settings(DUBSYNC_GPU_WORKER_URL="http://127.0.0.1:8099", DUBSYNC_SINGLE_GPU_MODE=True)
    client = create_gpu_client(settings)
    assert isinstance(client, SingleGPUHTTPClient)
    assert client.backend_name == "single_gpu_http"
    assert settings.single_gpu_mode is True

    colab_path = Path(__file__).resolve().parents[2] / "deploy" / "colab_dev_worker.py"
    spec = importlib.util.spec_from_file_location("single_gpu_worker_routes_test", str(colab_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    app = mod.create_app(tmp_path / "models", tmp_path / "jobs", eager_load_mw=False)
    routes = {getattr(r, "path", "") for r in app.routes}
    for required in (
        "/health",
        "/timeline",
        "/timeline/reset",
        "/prepare",
        "/qwen4/chat",
        "/drama3/stock_anchors",
        "/drama3/synthesize",
        "/convert_voices",
        "/lipsync_slice",
        "/cleanup/{stage_job_id}",
    ):
        assert required in routes, f"Single-GPU worker missing route {required}"

    # Verify VLLMDirectorEngine low-cold-start flags (trimmed CUDA graphs + sleep mode + fastsafetensors)
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "deploy"))
    from single_gpu_engines import GanttRecorder, VLLMDirectorEngine, VLLMOmniDrama3Engine

    q_eng = VLLMDirectorEngine(
        model_ref="/models/qwen4",
        load_format="fastsafetensors",
        enable_sleep_mode=True,
    )
    cmd = q_eng.build_command()
    assert "--enable-sleep-mode" in cmd
    assert "--load-format" in cmd and "fastsafetensors" in cmd
    assert "--compilation-config" in cmd and "[1, 2, 4, 8]" in " ".join(cmd)

    # Verify Drama 3 engine uses standard `--omni` (in-place patched `fish_omni.yaml`, never `--stage-configs-path`)
    fb_yaml = tmp_path / "fish_omni_fastboot.yaml"
    fb_yaml.write_text("max_num_seqs: 32\n", encoding="utf-8")
    d3_eng = VLLMOmniDrama3Engine(model_ref="/models/drama3", stage_configs_path=fb_yaml)
    d3_cmd = d3_eng.build_command()
    assert "--omni" in d3_cmd and "--stage-configs-path" not in d3_cmd

    rec = GanttRecorder()
    with rec.span(stage="Stage 1", sub_stage="Test", engine="prepare", phase="compute"):
        pass
    assert len(rec.snapshot()) == 1
    assert rec.snapshot()[0]["stage"] == "Stage 1"

    # Verify single-GPU YIN F0 estimator exists and accurately distinguishes male vs female pitch when numpy is present
    assert callable(getattr(mod, "_median_f0_hz_yin", None))
    if importlib.util.find_spec("numpy") is not None:
        import io, wave, numpy as np

        def _tone_wav(hz: float, dur_s: float = 0.6, sr: int = 24000) -> bytes:
            t = np.arange(int(sr * dur_s), dtype=np.float32) / float(sr)
            sig = 0.6 * np.sin(2.0 * np.pi * hz * t) + 0.25 * np.sin(4.0 * np.pi * hz * t)
            pcm = np.clip(sig * 28000.0, -32767, 32767).astype(np.int16)
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm.tobytes())
            return buf.getvalue()

        male_f0 = mod._median_f0_hz_yin(_tone_wav(120.0))
        female_f0 = mod._median_f0_hz_yin(_tone_wav(225.0))
        assert 110.0 <= male_f0 <= 130.0, f"Unexpected male F0: {male_f0}"
        assert 215.0 <= female_f0 <= 235.0, f"Unexpected female F0: {female_f0}"


def test_qwen4_speaker_reconciliation_is_gender_agnostic_and_ecapa_grounded() -> None:
    """Verify Stage 1 ECAPA+Light-ASD speaker IDs stay authoritative across M/M, F/F, and M/F speakers."""
    from app.pipeline.qwen4_director import _reconcile_speaker_identities

    asr_clauses = [
        {"index": 0, "speaker_id": "SPEAKER_00", "start": 0.0, "end": 5.0},   # Female reporter
        {"index": 1, "speaker_id": "SPEAKER_01", "start": 6.0, "end": 13.0},  # Female official
        {"index": 2, "speaker_id": "SPEAKER_02", "start": 14.0, "end": 25.0}, # Male official A
        {"index": 3, "speaker_id": "SPEAKER_03", "start": 26.0, "end": 34.0}, # Male reporter B (same gender as A!)
        {"index": 4, "speaker_id": "SPEAKER_04", "start": 35.0, "end": 36.4}, # 1.4s shouted splinter of Male official A
    ]
    # Simulate a silent VLM drifting per-clause across BOTH M/F AND same-gender M/M & F/F speakers:
    raw_segments = [
        {"index": 0, "speaker_id": "SPEAKER_01", "start": 0.0, "end": 5.0},   # F->F drift!
        {"index": 1, "speaker_id": "SPEAKER_01", "start": 6.0, "end": 13.0},
        {"index": 2, "speaker_id": "SPEAKER_01", "start": 14.0, "end": 25.0}, # M->F drift!
        {"index": 3, "speaker_id": "SPEAKER_02", "start": 26.0, "end": 34.0}, # M->M drift!
        {"index": 4, "speaker_id": "SPEAKER_04", "start": 35.0, "end": 36.4},
    ]
    ecapa_sim = {
        "SPEAKER_00": {"SPEAKER_01": 0.19, "SPEAKER_02": 0.08, "SPEAKER_03": 0.11, "SPEAKER_04": 0.07},
        "SPEAKER_01": {"SPEAKER_00": 0.19, "SPEAKER_02": 0.09, "SPEAKER_03": 0.10, "SPEAKER_04": 0.08},
        "SPEAKER_02": {"SPEAKER_00": 0.08, "SPEAKER_01": 0.09, "SPEAKER_03": 0.21, "SPEAKER_04": 0.34},
        "SPEAKER_03": {"SPEAKER_00": 0.11, "SPEAKER_01": 0.10, "SPEAKER_02": 0.21, "SPEAKER_04": 0.14},
        "SPEAKER_04": {"SPEAKER_00": 0.07, "SPEAKER_01": 0.08, "SPEAKER_02": 0.34, "SPEAKER_03": 0.14},
    }
    recon = _reconcile_speaker_identities(
        raw_segments,
        asr_clauses,
        proposed_merges=[
            ("SPEAKER_03", "SPEAKER_02"),  # same-gender M/M merge with low ECAPA sim (0.21) -> MUST REJECT
            ("SPEAKER_01", "SPEAKER_02"),  # co-visible podium cannot-link -> MUST REJECT
            ("SPEAKER_04", "SPEAKER_02"),  # 1.4s shouted splinter with ECAPA sim 0.34 >= 0.28 -> MUST ACCEPT
        ],
        speaker_ecapa_sim=ecapa_sim,
        visual_cannot_link_pairs=[["SPEAKER_01", "SPEAKER_02"]],
    )
    assert recon["restored_count"] == 3
    assert recon["accepted_merges"] == {"SPEAKER_04": "SPEAKER_02"}
    assert len(recon["rejected_merges"]) == 2
    assert [s["speaker_id"] for s in raw_segments] == [
        "SPEAKER_00",
        "SPEAKER_01",
        "SPEAKER_02",
        "SPEAKER_03",
        "SPEAKER_02",
    ]
