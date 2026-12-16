"""Unit tests for open-weight v3+ upgrades: vocal tag sanitization, batch coalescing,
closed-loop Qwen4 duration feedback, Qwen4 Vision shot routing, and clean subtitles."""

from __future__ import annotations

import json
import struct
import wave
from pathlib import Path

import pytest

from app.config import Settings
from app.pipeline.multispeaker import build_speaker_render_turns
from app.pipeline.qwen4_director import (
    ALLOWED_VOCAL_TAGS,
    assign_shots_with_qwen4,
    estimate_speech_units,
    rewrite_out_of_band_batches_with_qwen4,
    sanitize_vocal_tags,
    strip_vocal_tags,
)
from app.pipeline.runner import _attach_placed_timestamps
from app.pipeline.shot_router import resolve_render_jobs_from_vision
from app.pipeline.subtitles import build_subtitle_cues
from app.pipeline.voice import (
    VOICE_PACE_PROMPT,
    coalesce_tts_batches,
    generate_speaker_voice_previews,
    run_voice_synthesis,
)
from app.schemas import SpeechSegment


def _write_tone_wav(path: Path, duration_s: float = 0.5, sr: int = 24000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(sr * duration_s)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack("<h", 2000) * n)
    return path


def test_vocal_tag_sanitization_and_subtitle_stripping() -> None:
    assert "laugh" in ALLOWED_VOCAL_TAGS
    assert "short pause" in ALLOWED_VOCAL_TAGS
    assert "never rushed, never fast, even when excited" not in VOICE_PACE_PROMPT

    raw = "<CHUCKLE> No way, <laugh> <invalid_tag> that is <Short   Pause> wild! <sigh>"
    sanitized = sanitize_vocal_tags(raw)
    assert sanitized == "<chuckle> No way, <laugh> that is <short pause> wild! <sigh>"
    assert strip_vocal_tags(sanitized) == "No way, that is wild!"

    segs = [
        SpeechSegment(
            index=0,
            speaker_id="SPEAKER_00",
            speaker_slot="left",
            start=0.5,
            end=2.5,
            text="No puede ser.",
            translated_text=sanitize_vocal_tags("<chuckle> No way , <short pause> seriously!"),
            delivery_style="Playful, amused disbelief",
            energy_offset_db=0.8,
        )
    ]
    cues = build_subtitle_cues(segs, use_translated=True)
    assert len(cues) == 1
    assert "<chuckle>" not in cues[0].text
    assert "<short pause>" not in cues[0].text
    assert cues[0].text == "No way, seriously!"


def test_open_weight_voice_previews_zero_gcp(tmp_path: Path) -> None:
    settings = Settings(GOOGLE_CLOUD_PROJECT="", DUBSYNC_MOCK_PIPELINE=False)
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

    def fake_stock(specs):
        assert len(specs) == 1
        assert specs[0]["speaker_id"] == "SPEAKER_00"
        return {"SPEAKER_00": _write_tone_wav(tmp_path / "prev_src.wav", 0.6)}, {"usd": 0.001}

    previews, files, usd = generate_speaker_voice_previews(
        segs,
        tmp_path,
        target_lang="en",
        accent="General American English",
        speaker_casting={"SPEAKER_00": "Deep warm baritone"},
        stock_anchor_synthesizer=fake_stock,
        settings=settings,
    )
    assert len(previews) == 1
    assert len(files) == 1
    assert files[0][1].exists()
    assert usd == pytest.approx(0.001)


def test_coalesce_tts_batches_merges_mid_sentence_and_splits_on_real_boundaries() -> None:
    segs = [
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
    b0 = batches[0]
    assert b0.index == 13
    assert [s.index for s in b0.segments] == [13, 14, 15]
    assert b0.start == 50.8
    assert b0.end == 63.2
    assert "but clearly I worked at two different places before that. And eventually I moved on." in b0.text
    assert b0.delivery_style == "Measured, thoughtful reflection"
    assert [b.index for b in batches[1:]] == [16, 17, 18]
    assert batches[3].speaker_id == "SPEAKER_00"


def test_coalesced_batch_single_tts_call_and_proportional_subtitles(tmp_path: Path) -> None:
    synth_batch_counts: list[int] = []

    def fake_stock(specs):
        return {str(s["speaker_id"]): _write_tone_wav(tmp_path / f"anc_{s['speaker_id']}.wav", 3.0) for s in specs}, {"usd": 0.0}

    def fake_ov2(native_anchors, _segs):
        return {spk: (p.read_bytes(), txt) for spk, (p, txt) in native_anchors.items()}, {"usd": 0.0}

    def fake_drama3(_anchors, batches, suffix):
        synth_batch_counts.append(len(batches))
        return {b.index: _write_tone_wav(tmp_path / f"b_{b.index}{suffix}.wav", 3.0) for b in batches}, {"usd": 0.0, "clips_synthesized": len(batches)}

    settings = Settings(GOOGLE_CLOUD_PROJECT="", DUBSYNC_MOCK_PIPELINE=False)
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
        stock_anchor_synthesizer=fake_stock,
        hybrid_anchor_builder=fake_ov2,
        hybrid_batch_synthesizer=fake_drama3,
        enable_duration_feedback=False,
        settings=settings,
    )

    assert synth_batch_counts == [1]
    assert len(res.aligned_clips) == 1
    assert set(res.segment_placements.keys()) == {0, 1}
    p0_s, p0_e = res.segment_placements[0]
    p1_s, p1_e = res.segment_placements[1]
    assert p0_s < p0_e <= p1_s + 0.05
    assert p1_s < p1_e

    attached = _attach_placed_timestamps(segs, res.aligned_clips, segment_placements=res.segment_placements)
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


def test_nspeaker_overlaps_and_3speaker_subtitles() -> None:
    segs = [
        SpeechSegment(
            index=0, speaker_id="SPEAKER_01", speaker_slot="right", speaker_x=0.85,
            start=10.00, end=12.00, text="First it lifted us in the air", translated_text="Primero nos levantó en el aire",
        ),
        SpeechSegment(
            index=1, speaker_id="SPEAKER_00", speaker_slot="left", speaker_x=None,
            start=11.40, end=12.10, text="In the air!", translated_text="¡En el aire!",
        ),
        SpeechSegment(
            index=2, speaker_id="SPEAKER_01", speaker_slot="right", speaker_x=0.85,
            start=12.05, end=13.60, text="lifted us straight up.", translated_text="nos levantó hacia arriba.",
        ),
        SpeechSegment(
            index=3, speaker_id="SPEAKER_02", speaker_slot="left", speaker_x=0.50,
            start=13.20, end=14.50, text="Two great countries!", translated_text="¡Dos grandes países!",
        ),
    ]
    batches = coalesce_tts_batches(segs)
    assert len(batches) == 3
    b_spk1 = next(b for b in batches if b.speaker_id == "SPEAKER_01")
    assert [s.index for s in b_spk1.segments] == [0, 2]
    assert "aire nos levantó hacia arriba." in b_spk1.text

    turns = build_speaker_render_turns(segs, total_frames=400, fps=25.0)
    by_spk = {t["speaker_id"]: t for t in turns}
    assert set(by_spk.keys()) == {"SPEAKER_00", "SPEAKER_01", "SPEAKER_02"}
    assert "seat_x" not in by_spk["SPEAKER_01"]

    cues = build_subtitle_cues(segs, use_translated=True, include_speaker_labels=True)
    assert any("[SPEAKER_00]" in c.text for c in cues)
    assert any("[SPEAKER_01]" in c.text for c in cues)
    assert any("[SPEAKER_02]" in c.text for c in cues)


def test_union_raw_and_placed_spans_prevent_early_finish_mouth_leaks() -> None:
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
    turns = build_speaker_render_turns([seg], total_frames=600, fps=25.0)
    assert len(turns) == 1
    f0, f1 = turns[0]["turns"][0]
    assert f0 <= int(10.0 * 25)
    assert f1 >= int(19.2 * 25)


def test_closed_loop_duration_feedback_pass2_monotonic_keep_best(tmp_path: Path) -> None:
    drama3_calls: list[str] = []
    qwen_calls: list[list[dict]] = []

    def fake_stock(specs):
        return {str(s["speaker_id"]): _write_tone_wav(tmp_path / f"anc_{s['speaker_id']}.wav", 3.0) for s in specs}, {"usd": 0.0}

    def fake_ov2(native_anchors, _segs):
        return {spk: (p.read_bytes(), txt) for spk, (p, txt) in native_anchors.items()}, {"usd": 0.0}

    def fake_drama3(_anchors, batches, suffix):
        drama3_calls.append(suffix or "pass1")
        out = {}
        for b in batches:
            dur = 3.85 if "mucho más completo" in b.text else 2.0
            out[b.index] = _write_tone_wav(tmp_path / f"b_{b.index}{suffix}.wav", dur)
        return out, {"usd": 0.0, "clips_synthesized": len(batches)}

    def fake_qwen_chat(messages, **_kw):
        qwen_calls.append(messages)
        return {
            "content": json.dumps(
                {
                    "rewrites": [
                        {
                            "batch_index": 0,
                            "translated_text": "En realidad <short pause> es mucho más completo de lo que parece.",
                        }
                    ]
                }
            ),
            "usd": 0.002,
        }

    settings = Settings(GOOGLE_CLOUD_PROJECT="", DUBSYNC_MOCK_PIPELINE=False)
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
        stock_anchor_synthesizer=fake_stock,
        hybrid_anchor_builder=fake_ov2,
        hybrid_batch_synthesizer=fake_drama3,
        feedback_rewriter=lambda flagged: rewrite_out_of_band_batches_with_qwen4(
            flagged,
            chat_fn=fake_qwen_chat,
            target_lang="es",
            accent="Spain (Castilian Madrid)",
        ),
        settings=settings,
    )

    assert len(qwen_calls) == 1
    assert drama3_calls == ["pass1", "_v2"]
    assert res.feedback_stats["flagged_count"] == 1
    assert res.feedback_stats["accepted_count"] == 1
    assert "mucho más completo" in res.updated_segment_texts[0]

    attached = _attach_placed_timestamps(
        segs,
        res.aligned_clips,
        segment_placements=res.segment_placements,
        updated_segment_texts=res.updated_segment_texts,
    )
    cues = build_subtitle_cues(attached, use_translated=True, segment_placements=res.segment_placements)
    assert "<short pause>" not in cues[0].text
    assert "mucho más completo" in cues[0].text.replace("\n", " ")


def test_direct_vision_assignment_and_render_job_resolution() -> None:
    def fake_qwen_chat(messages, **_kw):
        return {
            "content": json.dumps(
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
            ),
            "prompt_tokens": 1400,
            "completion_tokens": 80,
            "usd": 0.002,
        }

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
    assignments, usd, _ = assign_shots_with_qwen4(
        b"\xff\xd8\xff\xe0fakejpg",
        candidates,
        chat_fn=fake_qwen_chat,
        speaker_visuals={"SPEAKER_00": "Female professor", "SPEAKER_01": "Male host"},
        speaker_casting={"SPEAKER_00": "Warm alto", "SPEAKER_01": "Deep baritone"},
    )
    assert assignments == {(14, "SPEAKER_01"): None, (20, "SPEAKER_00"): 1}
    assert usd == pytest.approx(0.002)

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
