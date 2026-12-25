"""Tests for the zero-API-key agent CLI workflow (`prepare` / `voice` / `render` / `guide`, vocal-tail diff, Drama 3 anchors)."""

from __future__ import annotations

import json
import math
import struct
import subprocess
import wave
from pathlib import Path
from typing import Any

import pytest

from libredub.cli import main as cli_main
from libredub.common.ffmpeg import encode_wav_to_flac_bytes
from libredub.common.script_vtt import write_dub_script_vtt
from libredub.config import Settings
from libredub.gpu.client import GPUClient
from libredub.guide import AGENT_GUIDE
from libredub.stage1_prepare.windows import find_untranscribed_vocal_tails
from libredub.stage3_voice.anchors import infer_speaker_gender, load_native_anchor, resolve_anchor_locale, supported_anchor_locales
from libredub.stages import parse_face_overrides, run_prepare_stage, run_render_stage, run_voice_stage
from libredub.types import SpeechSegment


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


def test_find_untranscribed_vocal_tails_catches_tears_of_steel_chuckle() -> None:
    # Real Tears of Steel Stage 1 vocal window #0 [0.72, 3.68] vs Whisper word timestamps ending at 2.56s!
    vocal_windows = [(0.72, 3.68), (5.12, 6.24)]
    words = [
        {"w": "Of", "start": 0.72, "end": 0.90},
        {"w": "course", "start": 0.90, "end": 1.10},
        {"w": "you're", "start": 1.10, "end": 1.30},
        {"w": "ready.", "start": 1.30, "end": 1.55},
        {"w": "You're", "start": 1.60, "end": 1.85},
        {"w": "a", "start": 1.85, "end": 1.92},
        {"w": "rock", "start": 1.92, "end": 2.10},
        {"w": "star.", "start": 2.10, "end": 2.56},
        {"w": "How's", "start": 5.15, "end": 5.40},
        {"w": "it", "start": 5.40, "end": 5.55},
        {"w": "looking,", "start": 5.55, "end": 5.85},
        {"w": "Barley?", "start": 5.85, "end": 6.20},
    ]
    tails = find_untranscribed_vocal_tails(vocal_windows, words, min_tail_s=0.45)
    assert len(tails) == 1
    assert tails[0]["start_s"] == pytest.approx(2.56)
    assert tails[0]["end_s"] == pytest.approx(3.68)
    assert tails[0]["duration_s"] == pytest.approx(1.12)
    assert tails[0]["after_word"] == "star."


def test_zero_api_key_defaults_to_bundled_native_anchors() -> None:
    s = Settings()
    assert s.active_anchor_model == "bundled-native"
    assert len(supported_anchor_locales()) >= 19
    assert resolve_anchor_locale("es", "Spain (Castilian Madrid)") == "es-ES"
    assert resolve_anchor_locale("es", "Mexico (Latin America)") == "es-419"
    assert resolve_anchor_locale("en", "British London") == "en-GB"
    assert resolve_anchor_locale("en", "") == "en-US"
    assert infer_speaker_gender("Warm male baritone") == "m"
    assert infer_speaker_gender("Crisp poised female alto") == "f"
    path, text, locale, gender = load_native_anchor("es", "Spain (Castilian Madrid)", casting="Warm male baritone")
    assert (locale, gender) == ("es-ES", "m")
    assert path.exists() and path.read_bytes()[:4] == b"fLaC"
    assert len(text) > 30
    with pytest.raises(ValueError, match="No bundled native anchor"):
        resolve_anchor_locale("xx")


@pytest.mark.parametrize(
    ("lang", "locale", "accents"),
    [
        (
            "en",
            "en-US",
            "en|English|American English|US English|en_US|General American|New England|Sharp American"
            "|Milwaukee Midwestern|American, not British|U.S., not British|Ukrainian|English (United States)",
        ),
        (
            "en",
            "en-GB",
            "British English|RP|Received Pronunciation English|London|UK|U.K. English|en_GB|England|Scottish|Irish|Welsh"
            "|Australian|New Zealand English|British, not American|English (United Kingdom)|English (Ireland)",
        ),
        ("es", "es-ES", "es|Spanish|Castellano|España|Madrid|Iberian|es_ES|Platinum blonde voice"),
        ("es", "es-419", "Latino|LATAM|Mexican|México|es-MX|es_419|CDMX|Colombian|Cuban|Afrocaribeño|Caribbean|Mexican with a Siberian edge"),
    ],
)
def test_accent_hints_match_words_not_substrings(lang: str, locale: str, accents: str) -> None:
    assert {a: resolve_anchor_locale(lang, a) for a in accents.split("|")} == dict.fromkeys(accents.split("|"), locale)


def test_composable_agent_stages_end_to_end_zero_api_keys(tmp_path: Path) -> None:
    """Full loop (`prepare --with-whisper` -> author VTT -> `voice` -> `face_overrides.json` -> `render`) with $0 API keys."""
    src_mp4 = _make_mp4(tmp_path / "clip.mp4", duration_s=3.0)
    kf_jpg = _make_jpg_bytes(tmp_path)
    bg_wav = tmp_path / "bg_src.wav"
    bg_wav.write_bytes(_make_wav_bytes(3.0, sr=44100, freq=180.0))
    bg_flac = encode_wav_to_flac_bytes(bg_wav)
    anchor_wav = _make_wav_bytes(1.6, sr=24000, freq=260.0)
    # Intentionally short take (0.6s for a 2.2s window) to trigger `timing_report.json`!
    short_take_wav = _make_wav_bytes(0.6, sr=24000, freq=340.0)

    class _AgentStubWorker:
        def __init__(self) -> None:
            self.prepared_transcribe = False
            self.convert_calls = 0
            self.rendered_jobs: list[dict[str, Any]] = []
            self.cleaned: list[str] = []

        def prepare_media_and_stems(self, _video: bytes, *, stage_job_id: str, transcribe: bool = False, source_lang: str = ""):
            self.prepared_transcribe = transcribe
            stats: dict[str, Any] = {
                "usd": 0.002,
                "vocals_rms_10hz_db": [-20.0] * 30,
                "vocal_env_25hz_db": [-60.0] * 5 + [-18.0] * 60 + [-60.0] * 10,
            }
            if transcribe:
                stats["transcript"] = {
                    "model": "openai/whisper-large-v3-turbo",
                    "language": source_lang or "en",
                    "wall_s": 1.2,
                    "full_text": "You're a rock star.",
                    "segments": [{"start": 0.2, "end": 1.6, "text": "You're a rock star."}],
                    "words": [{"w": "star.", "start": 1.2, "end": 1.6}],
                    "untranscribed_vocal_tails": [
                        {"start_s": 1.6, "end_s": 2.6, "duration_s": 1.0, "after_word": "star.", "window": [0.2, 2.6]}
                    ],
                }
            # Two faces in gray-zone ASD -> triggers `ambiguous_shots.jpg` + `ambiguous_shots.json`!
            raw_tracks = {
                "total_frames": 75,
                "cut_indices": [],
                "shots": [
                    {
                        "shot_id": 0,
                        "s0": 0,
                        "s1": 75,
                        "keyframe_idx": 20,
                        "keyframe_jpg": kf_jpg,
                        "tracks": [
                            {"track_id": 0, "bboxes": [[20, 20, 120, 120]] * 75, "asd_scores": [0.05] * 75},
                            {"track_id": 1, "bboxes": [[180, 20, 280, 120]] * 75, "asd_scores": [0.02] * 75},
                        ],
                    }
                ],
                "stats": {},
            }
            return bg_flac, stats, raw_tracks

        def convert_voices_batch(self, _ref_windows, clips_by_speaker, **_kw):
            self.convert_calls += 1
            out = {key: wav for pairs in clips_by_speaker.values() for key, wav in pairs}
            return out, {"usd": 0.0005}

        def synthesize_drama3_batch(self, _refs, jobs):
            return {j["key"]: short_take_wav for j in jobs}, {"usd": 0.001, "clips_synthesized": len(jobs)}

        def run_lipsync_slice(self, video_bytes, render_jobs, _audio_map, **_kw):
            self.rendered_jobs = list(render_jobs)
            return video_bytes, {"spans_rendered": len(render_jobs), "actual_run_usd": 0.005}

        def cleanup_job(self, stage_job_id: str) -> bool:
            self.cleaned.append(stage_job_id)
            return True

    worker = _AgentStubWorker()
    gpu = GPUClient(_worker=worker, backend_name="stub_gpu")
    # Zero API keys configured!
    settings = Settings()
    work_dir = tmp_path / "work"

    # 1. Prepare (--with-whisper)
    prep = run_prepare_stage(src_mp4, work_dir, settings, source_lang="en", with_whisper=True, gpu_client=gpu)
    assert worker.prepared_transcribe is True
    assert Path(prep["proxy_mp4"]).exists()
    assert prep["contact_sheet_jpg"] and Path(prep["contact_sheet_jpg"]).exists()
    assert prep["transcript_json"] and Path(prep["transcript_json"]).exists()
    assert len(prep["untranscribed_vocal_tails"]) == 1

    # 2. Agent authors dub_script.vtt
    script_vtt = work_dir / "dub_script.vtt"
    write_dub_script_vtt(
        script_vtt,
        [
            SpeechSegment(
                index=0,
                start=0.2,
                end=2.6,
                text="You're a rock star.",
                translated_text="¡Eres una estrella! <chuckle>",
                speaker_id="SPEAKER_00",
                delivery_style="warm",
            )
        ],
        source_lang="en",
        target_lang="es",
        accent="Spain (Castilian Madrid)",
        speaker_casting={"SPEAKER_00": "Warm male baritone"},
        speaker_visuals={"SPEAKER_00": "Man on the left"},
        speaker_ref_windows={"SPEAKER_00": [[0.2, 1.5]]},
    )

    # 3. Voice (bundled native anchor -> OpenVoice v2 + timing_report + ambiguous_shots)
    v_res = run_voice_stage(src_mp4, script_vtt, work_dir, settings, gpu_client=gpu)
    assert worker.convert_calls == 1
    assert v_res["anchor_model"] == "bundled-native"
    assert v_res["flagged_timing_count"] == 1
    assert v_res["timing_report_json"] and Path(v_res["timing_report_json"]).exists()
    assert v_res["ambiguous_shots_count"] == 1
    assert v_res["ambiguous_shots_jpg"] and Path(v_res["ambiguous_shots_jpg"]).exists()

    # 4. Agent inspects ambiguous_shots.jpg and writes face_overrides.json -> re-running voice drops count to 0
    ov_path = work_dir / "face_overrides.json"
    ov_path.write_text(
        json.dumps({"assignments": [{"shot_id": 0, "speaker_id": "SPEAKER_00", "track_id": 1}]}),
        encoding="utf-8",
    )
    assert parse_face_overrides(ov_path) == {(0, "SPEAKER_00"): 1}
    v_res2 = run_voice_stage(src_mp4, script_vtt, work_dir, settings, gpu_client=gpu)
    assert v_res2["ambiguous_shots_count"] == 0

    r_res = run_render_stage(src_mp4, work_dir, settings, gpu_client=gpu)
    assert Path(r_res["final_dubbed_mp4"]).exists()
    assert set(r_res["costs_usd"]) == {"prepare_gpu", "voice_gpu", "render_gpu", "total"}
    assert len(worker.rendered_jobs) == 1
    assert worker.rendered_jobs[0]["track_id"] == 1
    assert len(worker.cleaned) == 1


def test_agents_md_matches_cli_guide(capsys: pytest.CaptureFixture[str]) -> None:
    agents_md = Path("AGENTS.md").read_text(encoding="utf-8")
    assert agents_md == AGENT_GUIDE
    assert cli_main(["guide"]) == 0
    assert capsys.readouterr().out == AGENT_GUIDE
    for token in (
        "/v1/jobs/prepare",
        "/v1/jobs/$JOB_ID/voice",
        "/v1/jobs/$JOB_ID/render",
        "with_whisper",
        "Vast.ai",
        "--args",
        "very last token",
        "shot_boundaries",
        "every `(shot_id, speaker_id)` pair",
        "vastai destroy instance <CONTRACT_ID> --yes",
    ):
        assert token in agents_md
    assert "--direct " not in agents_md
    assert "skill" not in agents_md.lower()
