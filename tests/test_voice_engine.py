"""Stage 3 end-to-end tests with fake Vertex and GPU: voice caching, Pass-2 rewrites, and failed lines."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import re
import struct
import wave
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

import libredub.common.hydrogen as hydrogen_mod
import libredub.stage3_voice.anchors as anchors_mod
from libredub.config import Settings
from libredub.stage3_voice.engine import VoiceEngine
from libredub.stage3_voice.synthesize import VoiceResult, run_voice_synthesis
from libredub.types import DubOptions, SpeechSegment

LONG_LINE = "Esta frase es muchísimo más larga de lo que cabe en una ventana tan corta."
SHORT_LINE = "Esta frase ya cabe."


def _tone(duration_s: float, *, freq: float = 220.0, sr: int = 24000) -> bytes:
    n = int(sr * duration_s)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{n}h", *(int(9000 * math.sin(2 * math.pi * freq * i / sr)) for i in range(n))))
    return buf.getvalue()


class _Fakes:
    """Counts every paid call. Each new Vertex anchor sounds different, as in real life."""

    def __init__(self) -> None:
        self.voices_created = 0
        self.voices_deleted = 0
        self.rewrite_calls = 0
        self.lines_spoken: list[str] = []
        self.fail_texts: set[str] = set()

    def vertex(self, url: str, *, method: str = "POST", payload: dict | None = None, **_kw: Any) -> dict:
        if method == "DELETE":
            self.voices_deleted += 1
            return {}
        if url.endswith("/voices"):
            self.voices_created += 1
            return {"id": f"voice{self.voices_created}"}
        assert payload is not None
        if "-tts:" in url:
            wav = _tone(3.0, freq=200.0 + 7 * self.voices_created)
            data = base64.b64encode(wav).decode()
            return {"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "audio/wav", "data": data}}]}}]}
        self.rewrite_calls += 1
        prompt = payload["contents"][0]["parts"][-1]["text"]
        items = json.loads(re.search(r"INPUT BATCHES:\n(.*?)\n\n", prompt, re.S).group(1))  # type: ignore[union-attr]
        reply = {"rewrites": [{"batch_index": i["batch_index"], "translated_text": SHORT_LINE} for i in items]}
        return {"candidates": [{"content": {"parts": [{"text": json.dumps(reply)}]}}]}

    # GPU client surface
    def convert_voices(self, refs: dict, clips: dict, **_kw: Any) -> tuple[dict[str, bytes], dict]:
        return {k: wav for pairs in clips.values() for k, wav in pairs}, {"usd": 0.001}

    def synthesize_drama3(self, refs: dict, jobs: list[dict]) -> tuple[dict[str, bytes], dict]:
        out = {}
        for j in jobs:
            self.lines_spoken.append(j["text"])
            if j["text"] not in self.fail_texts:
                out[j["key"]] = _tone(max(0.6, 0.065 * len(j["text"])))
        return out, {"usd": 0.002, "clips_failed": sorted(self.fail_texts)}


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> _Fakes:
    f = _Fakes()
    monkeypatch.setattr(anchors_mod, "vertex_http_json", f.vertex)
    monkeypatch.setattr(hydrogen_mod, "vertex_http_json", f.vertex)
    return f


def _script() -> list[SpeechSegment]:
    def seg(i: int, start: float, end: float, spk: str, text: str) -> SpeechSegment:
        return SpeechSegment(index=i, start=start, end=end, text="source", speaker_id=spk, translated_text=text)

    return [
        seg(0, 0.2, 2.2, "SPEAKER_00", "Hola, ¿qué tal estás tú hoy?"),
        seg(1, 3.0, 5.0, "SPEAKER_01", "Muy bien, gracias por preguntar."),
        seg(2, 6.0, 7.4, "SPEAKER_00", LONG_LINE),
    ]


def _dub(
    fakes: _Fakes,
    out: Path,
    segments: list[SpeechSegment],
    *,
    casting: dict[str, str] | None = None,
    refs: dict[str, list[list[float]]] | None = None,
) -> VoiceResult:
    settings = Settings(google_cloud_project="p", vertex_access_token="t")
    options = DubOptions(source_lang="en", target_lang="es")
    casting = casting or {"SPEAKER_00": "Warm male", "SPEAKER_01": "Calm female"}
    engine = VoiceEngine(
        fakes,  # type: ignore[arg-type]
        out / "voice",
        job_id="job",
        video_bytes=b"VIDEO",
        ref_windows=refs or {"SPEAKER_00": [[0.2, 2.2]], "SPEAKER_01": [[3.0, 5.0]]},
        speaker_casting=casting,
        options=options,
        settings=settings,
        log=lambda _m: None,
    )
    return run_voice_synthesis(
        segments, None, out, engine=engine, options=options, speaker_casting=casting,
        total_duration_s=8.0, settings=settings,
    )  # fmt: skip


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_first_run_rewrites_the_line_that_does_not_fit(fakes: _Fakes, tmp_path: Path) -> None:
    res = _dub(fakes, tmp_path, _script())
    assert fakes.voices_created == 2
    assert fakes.rewrite_calls == 1
    assert res.updated_segment_texts == {2: SHORT_LINE}
    assert res.feedback_stats["accepted_count"] == 1
    assert set(res.speaker_dry_tracks) == {"SPEAKER_00", "SPEAKER_01"}
    assert res.gpu_cost_usd == pytest.approx(0.005)  # clone + pass 1 + pass 2
    assert res.segment_placements[2][1] <= 8.0


def test_resume_speaks_only_the_edited_line_and_keeps_every_voice(fakes: _Fakes, tmp_path: Path) -> None:
    first = _dub(fakes, tmp_path, _script())
    master = _sha(first.dubbed_audio_wav)

    # Nothing edited: no paid call at all and an identical master.
    fakes.lines_spoken.clear()
    again = _dub(fakes, tmp_path, _script())
    assert (fakes.voices_created, fakes.rewrite_calls, fakes.lines_spoken) == (2, 1, [])
    assert again.vertex_cost_usd == again.gpu_cost_usd == 0.0
    assert _sha(again.dubbed_audio_wav) == master

    # One line edited: only that line is spoken again.
    edited = _script()
    edited[1] = replace(edited[1], translated_text="Estupendamente, muchas gracias.")
    _dub(fakes, tmp_path, edited)
    assert (fakes.voices_created, fakes.rewrite_calls) == (2, 1)
    assert fakes.lines_spoken == ["Estupendamente, muchas gracias."]


def test_recasting_or_new_clone_reference_rebuilds_only_that_voice(fakes: _Fakes, tmp_path: Path) -> None:
    _dub(fakes, tmp_path, _script())
    _dub(fakes, tmp_path, _script(), casting={"SPEAKER_00": "Warm male", "SPEAKER_01": "Gravelly older female"})
    assert fakes.voices_created == 3
    _dub(fakes, tmp_path, _script(), refs={"SPEAKER_00": [[0.4, 2.0]], "SPEAKER_01": [[3.0, 5.0]]})
    assert fakes.voices_created == 4


def test_failed_line_in_pass_1_is_reported_and_retried_alone(fakes: _Fakes, tmp_path: Path) -> None:
    bad = "Muy bien, gracias por preguntar."
    fakes.fail_texts = {bad}
    with pytest.raises(RuntimeError, match=r"Drama 3 failed on 1/3 line\(s\).*SPEAKER_01"):
        _dub(fakes, tmp_path, _script())

    fakes.fail_texts = set()
    fakes.lines_spoken.clear()
    _dub(fakes, tmp_path, _script())
    assert fakes.lines_spoken == [bad, SHORT_LINE]
    assert fakes.voices_created == 2


def test_failed_rewrite_take_keeps_the_pass_1_audio(fakes: _Fakes, tmp_path: Path) -> None:
    fakes.fail_texts = {SHORT_LINE}
    res = _dub(fakes, tmp_path, _script())
    assert res.updated_segment_texts == {}
    assert res.feedback_stats["accepted_count"] == 0
    assert res.dubbed_audio_wav.exists() and len(res.aligned_clips) == 3
