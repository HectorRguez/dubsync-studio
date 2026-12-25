"""Stage 3 end-to-end tests with fake GPU: voice caching, timing_report.json, recasting, and failed lines."""

from __future__ import annotations

import hashlib
import io
import json
import math
import struct
import wave
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from libredub.common.pcm import write_pcm16
from libredub.config import Settings
from libredub.stage3_voice.engine import VoiceEngine
from libredub.stage3_voice.mix import _pcm16_stereo_10hz_rms_db, _read_pcm16_stereo
from libredub.stage3_voice.synthesize import VoiceResult, plan_takes, run_voice_synthesis
from libredub.types import DubOptions, SpeechSegment

LONG_LINE = "Esta frase es muchísimo más larga de lo que cabe en una ventana tan corta."


def _tone(duration_s: float, *, freq: float = 220.0, sr: int = 24000) -> bytes:
    n = int(sr * duration_s)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{n}h", *(int(9000 * math.sin(2 * math.pi * freq * i / sr)) for i in range(n))))
    return buf.getvalue()


class _FakeGPU:
    def __init__(self) -> None:
        self.anchors_created = 0
        self.lines_spoken: list[str] = []
        self.fail_texts: set[str] = set()

    def convert_voices(self, refs: dict, clips: dict, **_kw: Any) -> tuple[dict[str, bytes], dict]:
        out = {}
        for pairs in clips.values():
            for k, _wav in pairs:
                self.anchors_created += 1
                out[k] = _tone(3.0, freq=200.0 + 7 * self.anchors_created)
        return out, {"usd": 0.001}

    def synthesize_drama3(self, refs: dict, jobs: list[dict]) -> tuple[dict[str, bytes], dict]:
        out = {}
        for j in jobs:
            self.lines_spoken.append(j["text"])
            if j["text"] not in self.fail_texts:
                out[j["key"]] = _tone(max(0.6, 0.065 * len(j["text"])))
        return out, {"usd": 0.002, "clips_failed": sorted(self.fail_texts)}


def _script(first: str = "SPEAKER_00", second: str = "SPEAKER_01") -> list[SpeechSegment]:
    def seg(i: int, start: float, end: float, spk: str, text: str) -> SpeechSegment:
        return SpeechSegment(index=i, start=start, end=end, text="source", speaker_id=spk, translated_text=text)

    return [
        seg(0, 0.2, 2.2, first, "Hola, ¿qué tal estás tú hoy?"),
        seg(1, 3.0, 5.0, second, "Muy bien, gracias por preguntar."),
        seg(2, 6.0, 7.4, first, LONG_LINE),
    ]


def _dub(
    gpu: _FakeGPU,
    out: Path,
    segments: list[SpeechSegment],
    *,
    casting: dict[str, str] | None = None,
    visuals: dict[str, str] | None = None,
    refs: dict[str, list[list[float]]] | None = None,
) -> VoiceResult:
    settings = Settings()
    options = DubOptions(source_lang="en", target_lang="es")
    casting = casting or {"SPEAKER_00": "Warm male", "SPEAKER_01": "Calm female"}
    engine = VoiceEngine(
        gpu,  # type: ignore[arg-type]
        out / "voice",
        job_id="job",
        video_bytes=b"VIDEO",
        ref_windows=refs or {"SPEAKER_00": [[0.2, 2.2]], "SPEAKER_01": [[3.0, 5.0]]},
        speaker_casting=casting,
        options=options,
        log=lambda _m: None,
    )
    background = out / "bg_stem.wav"
    write_pcm16(background, bytes(8 * 44100 * 4), channels=2, sample_rate=44100)
    return run_voice_synthesis(
        plan_takes(segments), background, out, engine=engine, options=options, speaker_casting=casting,
        speaker_visuals=visuals, total_duration_s=8.0, settings=settings,
    )


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize(("first", "second"), [("SPEAKER_00", "SPEAKER_01"), ("Анна", "Борис")])
def test_first_run_flags_out_of_band_line_in_timing_report(tmp_path: Path, first: str, second: str) -> None:
    gpu = _FakeGPU()
    res = _dub(gpu, tmp_path, _script(first, second))
    assert gpu.anchors_created == 2
    assert res.flagged_count == 1
    report = json.loads((tmp_path / "voice" / "timing_report.json").read_text(encoding="utf-8"))
    assert report["flagged"][0]["batch_index"] == 2
    assert report["flagged"][0]["direction"] == "tighten"
    for spk, audible, silent in ((first, slice(4, 18), slice(30, 55)), (second, slice(32, 45), slice(0, 28))):
        levels = _pcm16_stereo_10hz_rms_db(_read_pcm16_stereo(res.speaker_dry_tracks[spk]))
        assert min(levels[audible]) > -40.0 and max(levels[silent]) < -70.0
    assert res.gpu_cost_usd == pytest.approx(0.003)
    assert res.segment_placements[2][1] <= 8.0


def test_resume_speaks_only_the_edited_line_and_keeps_every_voice(tmp_path: Path) -> None:
    gpu = _FakeGPU()
    first = _dub(gpu, tmp_path, _script())
    master = _sha(first.dubbed_audio_wav)

    gpu.lines_spoken.clear()
    again = _dub(gpu, tmp_path, _script())
    assert (gpu.anchors_created, gpu.lines_spoken) == (2, [])
    assert again.gpu_cost_usd == 0.0
    assert _sha(again.dubbed_audio_wav) == master

    edited = _script()
    edited[1] = replace(edited[1], translated_text="Estupendamente, muchas gracias.")
    _dub(gpu, tmp_path, edited)
    assert gpu.anchors_created == 2
    assert gpu.lines_spoken == ["Estupendamente, muchas gracias."]


def test_recasting_or_new_clone_reference_rebuilds_only_that_voice(tmp_path: Path) -> None:
    gpu = _FakeGPU()
    _dub(gpu, tmp_path, _script())
    gpu.lines_spoken.clear()
    _dub(gpu, tmp_path, _script(), casting={"SPEAKER_00": "Warm male", "SPEAKER_01": "Gravelly older female"})
    assert (gpu.anchors_created, gpu.lines_spoken) == (3, ["Muy bien, gracias por preguntar."])
    _dub(gpu, tmp_path, _script(), refs={"SPEAKER_00": [[0.4, 2.0]], "SPEAKER_01": [[3.0, 5.0]]})
    assert gpu.anchors_created == 4


def test_correcting_the_gender_in_a_visual_note_rebuilds_the_voice(tmp_path: Path) -> None:
    gpu = _FakeGPU()
    casting = {"SPEAKER_00": "Warm, calm", "SPEAKER_01": "Calm female"}
    for visual, created in (("Woman in red", 2), ("Man in red", 3), ("Man in blue", 3)):
        _dub(gpu, tmp_path, _script(), casting=casting, visuals={"SPEAKER_00": visual})
        assert gpu.anchors_created == created


def test_failed_line_in_pass_1_is_reported_and_retried_alone(tmp_path: Path) -> None:
    gpu = _FakeGPU()
    bad = "Muy bien, gracias por preguntar."
    gpu.fail_texts = {bad}
    with pytest.raises(RuntimeError, match=r"Drama 3 failed on 1/3 line\(s\).*SPEAKER_01.*Details: \['Muy bien"):
        _dub(gpu, tmp_path, _script())

    gpu.fail_texts = set()
    gpu.lines_spoken.clear()
    _dub(gpu, tmp_path, _script())
    assert gpu.lines_spoken == [bad]
    assert gpu.anchors_created == 2
