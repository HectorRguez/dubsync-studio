"""Unit tests for v3 upgrades: contrastive casting, emotion Levers A/B, audition voice lock, and clean subtitles."""

from __future__ import annotations

import base64
import json
import struct
import wave
from pathlib import Path

import pytest

from app.config import Settings
from app.pipeline.director import (
    ALLOWED_VOCAL_TAGS,
    assign_shots_with_hydrogen,
    build_hydrogen_director_prompt,
    build_timing_rules,
    estimate_speech_units,
    parse_hydrogen_director_json,
    parse_hydrogen_director_payload,
    rewrite_mismatched_batches_with_hydrogen,
    sanitize_vocal_tags,
    strip_vocal_tags,
)
from app.pipeline.shot_router import resolve_render_jobs_from_vision
from app.pipeline.multispeaker import build_speaker_render_turns
from app.pipeline.runner import _attach_placed_timestamps
from app.pipeline.subtitles import build_subtitle_cues
from app.pipeline.voice import (
    VOICE_PACE_PROMPT,
    coalesce_tts_batches,
    generate_speaker_voice_previews,
    run_voice_synthesis,
)
from app.schemas import SpeechSegment


def _make_wav_b64(duration_s: float = 0.5, sr: int = 24000) -> str:
    n = int(sr * duration_s)
    buf = Path("/tmp/_dubsync_test_tone.wav")
    with wave.open(str(buf), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack("<h", 2000) * n)
    data = buf.read_bytes()
    buf.unlink(missing_ok=True)
    return base64.b64encode(data).decode("ascii")


def test_contrastive_casting_and_emotion_prompt_rules() -> None:
    multi = build_hydrogen_director_prompt(
        source_lang="es", target_lang="en", accent="General American English", multi_speaker=True
    )
    assert "character-fitting" in multi
    assert "vocal personality and style" in multi
    assert "maximize vocal contrast" in multi
    assert "Do not describe how fast they speak" in multi
    assert "delivery_style" in multi
    for tag in ALLOWED_VOCAL_TAGS:
        assert f"<{tag}>" in multi

    single = build_hydrogen_director_prompt(
        source_lang="en", target_lang="es", accent="Mexico (CDMX)", multi_speaker=False
    )
    assert "maximize vocal contrast" not in single
    assert "character-fitting" in single

    timing = build_timing_rules("en", "English")
    assert "<laugh>" in timing
    assert "<short pause>" in timing
    assert "never rushed, never fast, even when excited" not in VOICE_PACE_PROMPT


def test_vocal_tag_sanitization_and_subtitle_stripping() -> None:
    raw = "<CHUCKLE> No way, <laugh> <invalid_tag> that is <Short   Pause> wild! <sigh>"
    sanitized = sanitize_vocal_tags(raw)
    assert sanitized == "<chuckle> No way, <laugh> that is <short pause> wild! <sigh>"
    assert strip_vocal_tags(sanitized) == "No way, that is wild!"

    raw_json = json.dumps(
        {
            "speaker_casting": {"SPEAKER_00": "Deep warm baritone"},
            "segments": [
                {
                    "index": 0,
                    "speaker_id": "SPEAKER_00",
                    "speaker_slot": "left",
                    "start": 0.5,
                    "end": 2.5,
                    "source_text": "No puede ser.",
                    "translated_text": "<chuckle> No way , <short pause> seriously!",
                    "delivery_style": "Playful, amused disbelief",
                    "energy_offset_db": 0.8,
                }
            ],
        }
    )
    segs, casting = parse_hydrogen_director_json(raw_json, multi_speaker=True)
    assert casting["SPEAKER_00"] == "Deep warm baritone"
    assert segs[0].delivery_style == "Playful, amused disbelief"
    assert "<chuckle>" in (segs[0].translated_text or "")

    cues = build_subtitle_cues(segs, use_translated=True)
    assert len(cues) == 1
    assert "<chuckle>" not in cues[0].text
    assert "<short pause>" not in cues[0].text
    assert cues[0].text == "No way, seriously!"


def test_audition_voice_lock_and_speech_metadata_style(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    wav_b64 = _make_wav_b64(0.6)
    calls: list[tuple[str, str, dict | None]] = []

    def fake_http(url: str, *, method: str = "POST", payload=None, access_token: str = "", timeout_s: float = 60.0):
        calls.append((method, url, payload))
        if method == "POST" and url.endswith("/voices"):
            return {"id": "voice_audition_001", "usage": {"promptTokenCount": 20, "candidatesTokenCount": 0}}
        if method == "POST" and ":generateContent" in url:
            return {
                "candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "audio/wav", "data": wav_b64}}]}}],
                "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 40},
            }
        if method == "DELETE":
            return {}
        raise AssertionError(f"Unexpected HTTP call: {method} {url}")

    monkeypatch.setattr("app.pipeline.voice.resolve_gcp_access_token", lambda _t: "fake-token")
    monkeypatch.setattr("app.pipeline.voice.vertex_http_json", fake_http)

    settings = Settings(GOOGLE_CLOUD_PROJECT="test-proj", MOCK_PIPELINE=False)
    segs = [
        SpeechSegment(
            index=0,
            start=0.2,
            end=1.2,
            text="Hola mundo",
            translated_text="<chuckle> Hello world!",
            delivery_style="Warm, amused energy",
            speaker_id="SPEAKER_00",
            speaker_slot="auto",
        )
    ]

    # 1. Audition preview persists voice_id when persist_voices=True (no DELETE!)
    previews, _, _ = generate_speaker_voice_previews(
        segs,
        tmp_path,
        target_lang="en",
        accent="General American English",
        speaker_casting={"SPEAKER_00": "Deep warm baritone"},
        persist_voices=True,
        settings=settings,
    )
    assert len(previews) == 1
    assert previews[0].voice_id == "voice_audition_001"
    assert not any(m == "DELETE" for m, _, _ in calls)

    # 2. Stage 3 reuses locked audition voice_id (zero CreateVoice calls!), passes speechMetadata.style,
    #    and deletes the locked voice on finish when cleanup_locked_voices=True.
    calls.clear()
    res = run_voice_synthesis(
        segs,
        None,
        tmp_path / "run",
        target_lang="en",
        accent="General American English",
        speaker_casting={"SPEAKER_00": "Deep warm baritone"},
        locked_voice_ids={"SPEAKER_00": "voice_audition_001"},
        cleanup_locked_voices=True,
        total_duration_s=2.0,
        settings=settings,
    )
    assert res.dubbed_audio_wav.exists()
    assert not any(m == "POST" and u.endswith("/voices") for m, u, _ in calls)
    synth_calls = [p for m, u, p in calls if m == "POST" and ":generateContent" in u]
    assert len(synth_calls) == 1
    part0 = synth_calls[0]["contents"][0]["parts"][0]
    assert part0["text"] == "<chuckle> Hello world!"
    assert part0["speechMetadata"] == {"style": "Warm, amused energy"}
    assert synth_calls[0]["generationConfig"]["speechConfig"]["voiceConfig"]["voice"] == "voice_audition_001"
    assert any(m == "DELETE" and u.endswith("/voices/voice_audition_001") for m, u, _ in calls)


def test_coalesce_tts_batches_merges_mid_sentence_and_splits_on_real_boundaries() -> None:
    segs = [
        # Mid-sentence micro-gap (0.05s) + follow-up sentence with 0.00s gap -> ONE vocal batch
        SpeechSegment(
            index=13,
            start=50.8,
            end=55.5,
            text="pero claramente",
            translated_text="I worked there for seven years, but clearly",
            delivery_style="Measured, thoughtful reflection",
            energy_offset_db=-0.2,
            speaker_id="SPEAKER_01",
            speaker_slot="right",
        ),
        SpeechSegment(
            index=14,
            start=55.55,
            end=59.9,
            text="estuve en dos sitios",
            translated_text="I worked at two different places before that.",
            delivery_style="Confident, experienced storytelling",
            energy_offset_db=0.0,
            speaker_id="SPEAKER_01",
            speaker_slot="right",
        ),
        SpeechSegment(
            index=15,
            start=59.9,
            end=63.2,
            text="y luego cambié.",
            translated_text="And eventually I moved on.",
            delivery_style="Relaxed conversational",
            energy_offset_db=0.1,
            speaker_id="SPEAKER_01",
            speaker_slot="right",
        ),
        # Real breath pause (>= 0.35s) after a complete sentence -> NEW batch
        SpeechSegment(
            index=16,
            start=63.75,
            end=66.5,
            text="Después monté mi empresa.",
            translated_text="Then I started my own company.",
            delivery_style="Warm, proud tone",
            energy_offset_db=0.2,
            speaker_id="SPEAKER_01",
            speaker_slot="right",
        ),
        # Same speaker, tiny gap, but huge energy jump (>= 1.5 dB) -> NEW batch
        SpeechSegment(
            index=17,
            start=66.6,
            end=68.5,
            text="¡Y explotó!",
            translated_text="And it exploded!",
            delivery_style="Excited, energetic emphasis",
            energy_offset_db=2.0,
            speaker_id="SPEAKER_01",
            speaker_slot="right",
        ),
        # Different speaker -> ALWAYS a new batch
        SpeechSegment(
            index=18,
            start=68.55,
            end=70.2,
            text="¡Qué locura!",
            translated_text="That is crazy!",
            delivery_style="Amused surprise",
            energy_offset_db=1.0,
            speaker_id="SPEAKER_00",
            speaker_slot="left",
        ),
    ]

    batches = coalesce_tts_batches(segs)
    assert len(batches) == 4

    # Batch 0 merges #13, #14, #15 cleanly into one continuous vocal take
    b0 = batches[0]
    assert b0.index == 13
    assert [s.index for s in b0.segments] == [13, 14, 15]
    assert b0.start == 50.8
    assert b0.end == 63.2
    assert "but clearly I worked at two different places before that. And eventually I moved on." in b0.text
    # Dominant style comes from longest segment (#13: 4.7s > #14: 4.35s > #15: 3.3s)
    assert b0.delivery_style == "Measured, thoughtful reflection"

    # Batch 1 (#16), Batch 2 (#17), Batch 3 (#18)
    assert [b.index for b in batches[1:]] == [16, 17, 18]
    assert batches[3].speaker_id == "SPEAKER_00"


def test_coalesced_batch_single_tts_call_and_proportional_subtitles(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    wav_b64 = _make_wav_b64(3.0)
    synth_calls: list[dict] = []

    def fake_http(url: str, *, method: str = "POST", payload=None, access_token: str = "", timeout_s: float = 60.0):
        if method == "POST" and url.endswith("/voices"):
            return {"id": "voice_batch_01", "usage": {"promptTokenCount": 15, "candidatesTokenCount": 0}}
        if method == "POST" and ":generateContent" in url:
            synth_calls.append(payload)
            return {
                "candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "audio/wav", "data": wav_b64}}]}}],
                "usageMetadata": {"promptTokenCount": 25, "candidatesTokenCount": 90},
            }
        if method == "DELETE":
            return {}
        raise AssertionError(f"Unexpected HTTP call: {method} {url}")

    monkeypatch.setattr("app.pipeline.voice.resolve_gcp_access_token", lambda _t: "fake-token")
    monkeypatch.setattr("app.pipeline.voice.vertex_http_json", fake_http)

    settings = Settings(GOOGLE_CLOUD_PROJECT="test-proj", MOCK_PIPELINE=False)
    segs = [
        SpeechSegment(
            index=0,
            start=1.0,
            end=2.5,
            text="primera parte",
            translated_text="First half of the sentence",
            delivery_style="Steady warm narration",
            speaker_id="SPEAKER_00",
            speaker_slot="auto",
        ),
        SpeechSegment(
            index=1,
            start=2.55,
            end=4.0,
            text="segunda parte.",
            translated_text="and the second half finishes cleanly.",
            delivery_style="Different cue that should be unified",
            speaker_id="SPEAKER_00",
            speaker_slot="auto",
        ),
    ]

    res = run_voice_synthesis(
        segs,
        None,
        tmp_path / "batch_run",
        target_lang="en",
        accent="General American English",
        total_duration_s=5.0,
        settings=settings,
    )

    # Both sub-segments synthesized in ONE single TTS request (no mid-sentence splice!)
    assert len(synth_calls) == 1
    assert len(res.aligned_clips) == 1
    assert set(res.segment_placements.keys()) == {0, 1}
    p0_s, p0_e = res.segment_placements[0]
    p1_s, p1_e = res.segment_placements[1]
    assert p0_s < p0_e <= p1_s + 0.05
    assert p1_s < p1_e

    attached = _attach_placed_timestamps(segs, res.aligned_clips, segment_placements=res.segment_placements)
    assert attached[0].placed_start == pytest.approx(p0_s)
    assert attached[0].placed_end == pytest.approx(p0_e)
    assert attached[1].placed_start == pytest.approx(p1_s)
    assert attached[1].placed_end == pytest.approx(p1_e)

    cues = build_subtitle_cues(
        attached,
        use_translated=True,
        aligned_clips=res.aligned_clips,
        segment_placements=res.segment_placements,
    )
    assert len(cues) == 2
    assert cues[0].start_s == pytest.approx(p0_s)
    assert cues[0].end_s <= cues[1].start_s + 1e-6
    assert cues[1].end_s == pytest.approx(p1_e)


def test_nspeaker_layout_offcamera_overlaps_and_3speaker_subtitles() -> None:
    prompt = build_hydrogen_director_prompt(
        source_lang="en", target_lang="es", accent="Spain (Castilian Madrid)", multi_speaker=True
    )
    assert "speaker_layout" in prompt
    assert "speaker_x" in prompt
    assert "TRUE overlapping" in prompt

    raw = json.dumps(
        {
            "speaker_casting": {
                "SPEAKER_00": "Crisp mid-tenor left host",
                "SPEAKER_01": "Warm baritone right host",
                "SPEAKER_02": "Playful center host",
            },
            "speaker_layout": {
                "SPEAKER_00": 0.16,
                "SPEAKER_02": 0.50,
                "SPEAKER_01": 0.85,
            },
            "segments": [
                {
                    "index": 0,
                    "speaker_id": "SPEAKER_01",
                    "speaker_slot": "right",
                    "speaker_x": 0.85,
                    "start": 10.00,
                    "end": 12.00,
                    "source_text": "First it lifted us in the air",
                    "translated_text": "Primero nos levantó en el aire",
                },
                {
                    "index": 1,
                    "speaker_id": "SPEAKER_00",
                    "speaker_slot": "left",
                    "speaker_x": None,  # off-camera interjection!
                    "start": 11.40,
                    "end": 12.10,
                    "source_text": "In the air!",
                    "translated_text": "¡En el aire!",
                },
                {
                    "index": 2,
                    "speaker_id": "SPEAKER_01",
                    "speaker_slot": "right",
                    "speaker_x": 0.85,
                    "start": 12.05,
                    "end": 13.60,
                    "source_text": "lifted us straight up.",
                    "translated_text": "nos levantó hacia arriba.",
                },
                {
                    "index": 3,
                    "speaker_id": "SPEAKER_02",
                    "speaker_slot": "left",
                    "speaker_x": 0.50,
                    "start": 13.20,
                    "end": 14.50,
                    "source_text": "Two great countries!",
                    "translated_text": "¡Dos grandes países!",
                },
            ],
        }
    )
    segs, casting, layout = parse_hydrogen_director_payload(raw, multi_speaker=True)
    assert len(casting) == 3
    assert layout == {"SPEAKER_00": 0.16, "SPEAKER_02": 0.50, "SPEAKER_01": 0.85}
    assert segs[1].speaker_x is None
    assert segs[3].speaker_x == 0.50

    # Overlapping backchannel from SPEAKER_00 must NOT split SPEAKER_01's continuous sentence!
    batches = coalesce_tts_batches(segs)
    assert len(batches) == 3
    b_spk1 = next(b for b in batches if b.speaker_id == "SPEAKER_01")
    assert [s.index for s in b_spk1.segments] == [0, 2]
    assert "aire nos levantó hacia arriba." in b_spk1.text

    # Simplified universal render turns emit clean [f0, f1] spans per speaker (no seat_x heuristics)
    turns = build_speaker_render_turns(segs, layout, total_frames=400, fps=25.0, multi_speaker=True)
    by_spk = {t["speaker_id"]: t for t in turns}
    assert set(by_spk.keys()) == {"SPEAKER_00", "SPEAKER_01", "SPEAKER_02"}
    assert len(by_spk["SPEAKER_00"]["turns"][0]) == 2
    assert "seat_x" not in by_spk["SPEAKER_01"]

    # 3+ speakers use unambiguous [SPEAKER_XX] subtitle labels instead of duplicate [LEFT]
    cues = build_subtitle_cues(segs, use_translated=True, include_speaker_labels=True)
    assert any("[SPEAKER_00]" in c.text for c in cues)
    assert any("[SPEAKER_01]" in c.text for c in cues)
    assert any("[SPEAKER_02]" in c.text for c in cues)


def test_union_raw_and_placed_spans_prevent_early_finish_mouth_leaks() -> None:
    # Original speech runs 10.0s-19.2s, dubbed audio finished early at 17.0s.
    # Render span MUST still cover through 19.2s (+ pad) so silent dry audio closes the mouth cleanly!
    seg = SpeechSegment(
        index=0,
        start=10.0,
        end=19.2,
        placed_start=10.0,
        placed_end=17.0,
        text="Long rambling clause",
        translated_text="Cláusula corta",
        speaker_id="SPEAKER_00",
        speaker_slot="left",
        speaker_x=0.2,
    )
    turns = build_speaker_render_turns([seg], {"SPEAKER_00": 0.2}, total_frames=600, fps=25.0, multi_speaker=True)
    assert len(turns) == 1
    f0, f1 = turns[0]["turns"][0]
    assert f0 <= int(10.0 * 25)
    assert f1 >= int(19.2 * 25)


def test_closed_loop_duration_feedback_pass2_monotonic_keep_best(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    short_wav_b64 = _make_wav_b64(2.0)  # Pass 1: 2.0s for a 4.0s slot (too short -> flagged!)
    better_wav_b64 = _make_wav_b64(3.85)  # Pass 2: 3.85s for a 4.0s slot (accepted!)
    tts_calls: list[dict] = []
    hydrogen_calls: list[dict] = []

    def fake_voice_http(url: str, *, method: str = "POST", payload=None, access_token: str = "", timeout_s: float = 60.0):
        if method == "POST" and url.endswith("/voices"):
            return {"id": "voice_fb_01", "usage": {"promptTokenCount": 10, "candidatesTokenCount": 0}}
        if method == "POST" and ":generateContent" in url:
            tts_calls.append(payload)
            txt = payload["contents"][0]["parts"][0]["text"]
            data = better_wav_b64 if "mucho más completo" in txt else short_wav_b64
            return {
                "candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "audio/wav", "data": data}}]}}],
                "usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 60},
            }
        if method == "DELETE":
            return {}
        raise AssertionError(f"Unexpected TTS HTTP call: {method} {url}")

    def fake_director_http(url: str, *, method: str = "POST", payload=None, access_token: str = "", timeout_s: float = 60.0):
        hydrogen_calls.append(payload)
        return {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": json.dumps(
                                    {
                                        "rewrites": [
                                            {
                                                "batch_index": 0,
                                                "translated_text": "En realidad <short pause> es mucho más completo de lo que parece.",
                                            }
                                        ]
                                    }
                                )
                            }
                        ]
                    }
                }
            ],
            "usageMetadata": {"promptTokenCount": 400, "candidatesTokenCount": 40, "thoughtsTokenCount": 60},
        }

    monkeypatch.setattr("app.pipeline.voice.resolve_gcp_access_token", lambda _t: "fake-token")
    monkeypatch.setattr("app.pipeline.voice.vertex_http_json", fake_voice_http)
    monkeypatch.setattr("app.pipeline.director.resolve_gcp_access_token", lambda _t: "fake-token")
    monkeypatch.setattr("app.pipeline.director.vertex_http_json", fake_director_http)

    settings = Settings(GOOGLE_CLOUD_PROJECT="test-proj", MOCK_PIPELINE=False)
    segs = [
        SpeechSegment(
            index=0,
            start=1.0,
            end=5.0,
            text="Honestly it is way more involved than it looks at first glance.",
            translated_text="En realidad no se nota.",
            delivery_style="Conversational explanation",
            speaker_id="SPEAKER_00",
            speaker_slot="auto",
        )
    ]

    res = run_voice_synthesis(
        segs,
        None,
        tmp_path / "fb_run",
        target_lang="es",
        accent="Spain (Castilian Madrid)",
        total_duration_s=6.0,
        enable_duration_feedback=True,
        settings=settings,
    )

    assert len(hydrogen_calls) == 1
    assert len(tts_calls) == 2  # Pass 1 + Pass 2 on exact same locked voice_id
    assert tts_calls[0]["generationConfig"]["speechConfig"]["voiceConfig"]["voice"] == "voice_fb_01"
    assert tts_calls[1]["generationConfig"]["speechConfig"]["voiceConfig"]["voice"] == "voice_fb_01"
    assert res.feedback_stats["flagged_count"] == 1
    assert res.feedback_stats["accepted_count"] == 1
    assert "mucho más completo" in res.updated_segment_texts[0]

    # Subtitles pick up the rewritten text cleanly (and strip <short pause>!)
    attached = _attach_placed_timestamps(
        segs,
        res.aligned_clips,
        segment_placements=res.segment_placements,
        updated_segment_texts=res.updated_segment_texts,
    )
    cues = build_subtitle_cues(attached, use_translated=True, segment_placements=res.segment_placements)
    assert "<short pause>" not in cues[0].text
    assert "mucho más completo" in cues[0].text.replace("\n", " ")


def test_direct_vision_assignment_and_render_job_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_director_http(url: str, *, method: str = "POST", payload=None, access_token: str = "", timeout_s: float = 60.0):
        return {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": json.dumps(
                                    {
                                        "assignments": [
                                            {
                                                "shot_id": 14,
                                                "speaker_id": "SPEAKER_01",
                                                "track_id": None,
                                                "reason": "Close-up shows female guest smiling silently",
                                            },
                                            {
                                                "shot_id": 20,
                                                "speaker_id": "SPEAKER_00",
                                                "track_id": 1,
                                                "reason": "Camera angle shows speaker on T1",
                                            },
                                        ]
                                    }
                                )
                            }
                        ]
                    }
                }
            ],
            "usageMetadata": {"promptTokenCount": 1400, "candidatesTokenCount": 80, "thoughtsTokenCount": 120},
        }

    monkeypatch.setattr("app.pipeline.director.resolve_gcp_access_token", lambda _t: "fake-token")
    monkeypatch.setattr("app.pipeline.director.vertex_http_json", fake_director_http)
    settings = Settings(GOOGLE_CLOUD_PROJECT="test-proj", MOCK_PIPELINE=False)

    candidates = [
        {
            "shot_id": 14,
            "s0": 100,
            "s1": 110,
            "time_range": "4.0s-4.4s",
            "num_faces": 1,
            "tracks": [{"track_id": 0, "bboxes": [[0, 0, 10, 10]] * 10, "embedding": [1.0, 0.0]}],
            "active_speakers": [{"speaker_id": "SPEAKER_01", "audio_key": "s1.wav", "spans": [(100, 110)], "total_f": 10}],
        },
        {
            "shot_id": 20,
            "s0": 200,
            "s1": 210,
            "time_range": "8.0s-8.4s",
            "num_faces": 2,
            "tracks": [
                {"track_id": 0, "bboxes": [[1, 1, 11, 11]] * 10, "embedding": [1.0, 0.0]},
                {"track_id": 1, "bboxes": [[99, 99, 199, 199]] * 10, "embedding": [0.0, 1.0]},
            ],
            "active_speakers": [{"speaker_id": "SPEAKER_00", "audio_key": "s0.wav", "spans": [(200, 210)], "total_f": 10}],
        },
    ]
    assignments, usd, _ = assign_shots_with_hydrogen(
        b"\xff\xd8\xff\xe0fakejpg",
        candidates,
        speaker_visuals={"SPEAKER_00": "Female professor", "SPEAKER_01": "Male host"},
        speaker_casting={"SPEAKER_00": "Warm alto", "SPEAKER_01": "Deep baritone"},
        settings=settings,
    )
    assert assignments == {(14, "SPEAKER_01"): None, (20, "SPEAKER_00"): 1}
    assert usd > 0.0

    final_jobs, stats = resolve_render_jobs_from_vision(candidates, assignments, total_frames=300, cut_indices=[0, 100, 200])
    assert stats["vision_skipped_shots"] == 1
    assert stats["vision_rendered_shots"] == 1
    assert len(final_jobs) == 1
    assert final_jobs[0]["shot_id"] == 20
    assert final_jobs[0]["track_id"] == 1
    assert final_jobs[0]["bboxes"][0] == [99, 99, 199, 199]


def test_estimate_speech_units_counts_syllables_and_tags() -> None:
    base = estimate_speech_units("Hola mundo", "es")
    with_tag = estimate_speech_units("Hola <short pause> mundo", "es")
    assert base >= 4.0
    assert with_tag > base + 1.0
