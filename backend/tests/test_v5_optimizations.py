"""Unit tests for DubSync v5 high-throughput optimizations:
- Silence-aligned parallel chunked Stage 2 director + locked Global Speaker Registry
- Pure-Python N-speaker SFace + spatial shot router (`route_nspeaker_from_raw_tracks`)
- Shot-aligned + mega-shot-balanced Stage 4 GPU chunk partitioner (`partition_render_jobs_into_chunks`)
- Fast C-speed PCM timeline mixing + EBU R128 normalization
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from app.config import Settings
from app.pipeline.audio_utils import (
    AlignedClip,
    assemble_timeline_and_mix,
    probe_media_duration,
    run_ffmpeg,
)
from app.pipeline.director import (
    apply_shot_routing_overrides,
    build_chunked_director_prompt,
    merge_chunked_director_segments,
    plan_audio_chunk_boundaries,
    run_hydrogen_director_chunked,
)
from app.pipeline.shot_router import (
    partition_render_jobs_into_chunks,
    route_nspeaker_from_raw_tracks,
    select_contact_sheet_proposals,
)
from app.schemas import SpeechSegment


def test_plan_audio_chunk_boundaries_snaps_to_silence_valleys() -> None:
    valleys = [
        (26.5, 27.3, 0.8),   # near 28.0 target -> mid 26.9
        (56.8, 57.6, 0.8),   # near 56.0 target -> mid 57.2
        (83.2, 84.0, 0.8),   # near 84.0 target -> mid 83.6
        (111.0, 111.8, 0.8), # near 112.0 target -> mid 111.4
    ]
    bounds = plan_audio_chunk_boundaries(140.0, 5, silence_valleys=valleys)
    assert len(bounds) == 5
    assert bounds[0][0] == 0.0
    assert bounds[-1][1] == 140.0
    # Contiguous with zero gaps or overlaps
    for (a0, a1), (b0, b1) in zip(bounds, bounds[1:]):
        assert a1 == pytest.approx(b0)
        assert a1 - a0 >= 12.0
    # Snapped to silence midpoints
    assert bounds[0][1] == pytest.approx(26.9, abs=0.05)
    assert bounds[1][1] == pytest.approx(57.2, abs=0.05)
    assert bounds[2][1] == pytest.approx(83.6, abs=0.05)
    assert bounds[3][1] == pytest.approx(111.4, abs=0.05)

    # Short video stays monolithic
    assert plan_audio_chunk_boundaries(18.0, 4) == [(0.0, 18.0)]


def test_merge_chunked_director_segments_preserves_overlaps_and_consistent_slots() -> None:
    c0_segs = [
        SpeechSegment(
            index=0, start=0.2, end=3.5, text="First line", translated_text="Primera línea",
            speaker_id="SPEAKER_00", speaker_slot="right", speaker_x=0.85,
        ),
        SpeechSegment(
            index=1, start=2.8, end=3.6, text="Yeah!", translated_text="¡Sí!",
            speaker_id="SPEAKER_01", speaker_slot="left", speaker_x=0.16,
        ),
    ]
    c1_segs = [
        SpeechSegment(
            index=0, start=0.5, end=4.0, text="Second chunk", translated_text="Segundo bloque",
            speaker_id="SPEAKER_00", speaker_slot="left",  # inconsistent slot gets normalized!
            speaker_x=0.85,
        ),
        SpeechSegment(
            index=1, start=4.2, end=7.0, text="Third voice", translated_text="Tercera voz",
            speaker_id="SPEAKER_02", speaker_slot="left", speaker_x=0.50,
        ),
    ]
    merged = merge_chunked_director_segments(
        [(0.0, 30.0, c0_segs), (30.0, 60.0, c1_segs)],
        speaker_layout={"SPEAKER_00": 0.85, "SPEAKER_01": 0.16, "SPEAKER_02": 0.50},
        speaker_slots={"SPEAKER_00": "right", "SPEAKER_01": "left", "SPEAKER_02": "right"},
        multi_speaker=True,
    )
    assert len(merged) == 4
    assert [s.index for s in merged] == [0, 1, 2, 3]
    # True simultaneous overlap in chunk 0 preserved
    assert merged[1].start < merged[0].end
    # Chunk 1 timestamps shifted cleanly by +30.0s
    assert merged[2].start == pytest.approx(30.5)
    assert merged[2].end == pytest.approx(34.0)
    assert merged[3].start == pytest.approx(34.2)
    assert merged[3].end == pytest.approx(37.0)
    # Canonical speaker_slot enforced across all chunks
    assert merged[0].speaker_slot == "right"
    assert merged[2].speaker_slot == "right"
    assert merged[1].speaker_slot == "left"
    assert merged[3].speaker_slot == "right"


def test_run_hydrogen_director_chunked_locks_registry_and_aggregates_usage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    src = tmp_path / "podcast.mp4"
    src.write_bytes(b"fake-mp4")

    monkeypatch.setattr("app.pipeline.director.probe_media_duration", lambda _p, **_kw: 120.0)
    monkeypatch.setattr(
        "app.pipeline.director.detect_audio_silence_valleys",
        lambda _p, **_kw: [(29.5, 30.5, 1.0), (59.5, 60.5, 1.0), (89.5, 90.5, 1.0)],
    )
    monkeypatch.setattr("app.pipeline.director.resolve_gcp_access_token", lambda _t: "fake-token")

    def fake_global_proxy(_src: Path, dst: Path, **_kw) -> Path:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"global-proxy")
        return dst

    def fake_chunk_proxy(_src: Path, dst: Path, **_kw) -> Path:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"chunk-proxy")
        return dst

    monkeypatch.setattr("app.pipeline.director.transcode_global_speaker_proxy", fake_global_proxy)
    monkeypatch.setattr("app.pipeline.director.transcode_director_chunk_proxy", fake_chunk_proxy)

    seen_prompts: list[str] = []

    def fake_http(url: str, *, method: str = "POST", payload=None, **_kw):
        text_part = payload["contents"][0]["parts"][-1]["text"]
        seen_prompts.append(text_part)
        if "CANONICAL GLOBAL SPEAKER REGISTRY" in text_part:
            body = {
                "speaker_layout": {"SPEAKER_00": 0.16, "SPEAKER_01": 0.85, "SPEAKER_02": 0.50},
                "speaker_slots": {"SPEAKER_00": "left", "SPEAKER_01": "right", "SPEAKER_02": "right"},
                "speaker_visuals": {
                    "SPEAKER_00": "Bearded man on far left",
                    "SPEAKER_01": "Man with glasses on far right",
                    "SPEAKER_02": "Man in center",
                },
                "speaker_casting": {
                    "SPEAKER_00": "Deep warm baritone",
                    "SPEAKER_01": "Bright expressive mid-tenor",
                    "SPEAKER_02": "Crisp playful tenor",
                },
            }
            return {
                "candidates": [{"content": {"parts": [{"text": json.dumps(body)}]}}],
                "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 200, "thoughtsTokenCount": 150},
            }
        # Chunk call must contain the injected canonical registry
        assert "LOCKED CANONICAL SPEAKER REGISTRY" in text_part
        assert "Bearded man on far left" in text_part
        chunk_body = {
            "speaker_casting": {},
            "segments": [
                {
                    "index": 0,
                    "speaker_id": "SPEAKER_00",
                    "speaker_slot": "left",
                    "speaker_x": 0.16,
                    "start": 1.0,
                    "end": 4.0,
                    "source_text": "Hello",
                    "translated_text": "Hola",
                },
                {
                    "index": 1,
                    "speaker_id": "SPEAKER_02",
                    "speaker_slot": "right",
                    "speaker_x": 0.50,
                    "start": 5.0,
                    "end": 8.0,
                    "source_text": "Agreed",
                    "translated_text": "De acuerdo",
                },
            ],
        }
        return {
            "candidates": [{"content": {"parts": [{"text": json.dumps(chunk_body)}]}}],
            "usageMetadata": {"promptTokenCount": 2000, "candidatesTokenCount": 300, "thoughtsTokenCount": 250},
        }

    monkeypatch.setattr("app.pipeline.director.vertex_http_json", fake_http)

    registry_callbacks: list[tuple[dict, dict]] = []
    settings = Settings(GOOGLE_CLOUD_PROJECT="test-proj", DUBSYNC_MOCK_PIPELINE=False)
    res = run_hydrogen_director_chunked(
        src,
        tmp_path / "job",
        source_lang="en",
        target_lang="es",
        accent="Spain (Castilian Madrid)",
        multi_speaker=True,
        num_chunks=4,
        chunk_thinking_level="LOW",
        parallel_global=False,
        on_registry_ready=lambda c, l: registry_callbacks.append((c, l)),
        settings=settings,
    )
    assert len(registry_callbacks) == 1
    assert set(registry_callbacks[0][0].keys()) == {"SPEAKER_00", "SPEAKER_01", "SPEAKER_02"}
    assert len(seen_prompts) == 5  # 1 global registry + 4 parallel chunks
    assert len(res.segments) == 8
    assert res.speaker_layout == {"SPEAKER_00": 0.16, "SPEAKER_01": 0.85, "SPEAKER_02": 0.50}
    assert set(res.speaker_casting.keys()) == {"SPEAKER_00", "SPEAKER_01", "SPEAKER_02"}
    # Chunk timestamps properly shifted across 0, 30, 60, 90s
    starts = [s.start for s in res.segments]
    assert starts[0] == pytest.approx(1.0)
    assert starts[2] == pytest.approx(31.0)
    assert starts[4] == pytest.approx(61.0)
    assert starts[6] == pytest.approx(91.0)
    # Aggregated token usage = global + 4 * chunk
    assert res.usage["prompt_tokens"] == 1000 + 4 * 2000
    assert res.usage["output_tokens"] == 200 + 4 * 300
    assert res.usage["thinking_tokens"] == 150 + 4 * 250
    assert res.estimated_cost_usd > 0.0


def test_route_nspeaker_from_raw_tracks_skips_sface_cutaway_and_routes_3_hosts() -> None:
    # Orthogonal unit 128-D embeddings for 3 speakers
    emb_a = [1.0] + [0.0] * 127
    emb_b = [0.0, 1.0] + [0.0] * 126
    emb_c = [0.0, 0.0, 1.0] + [0.0] * 125

    raw_tracks = {
        "total_frames": 400,
        "width": 1280,
        "height": 720,
        "fps": 25.0,
        "cut_indices": [0, 100, 200, 300],
        "shots": [
            # Shot 0 [0, 100): 1-face close-up of SPEAKER_00 speaking (anchors proto SPEAKER_00)
            {
                "shot_id": 0, "s0": 0, "s1": 100, "keyframe_idx": 50,
                "tracks": [{"track_id": 0, "cx_norm": 0.5, "area": 40000.0, "embedding": emb_a, "bboxes": [[10, 10, 110, 110]] * 100, "keyframe_box": [10, 10, 110, 110]}],
            },
            # Shot 1 [100, 200): 1-face close-up of SPEAKER_01 speaking (anchors proto SPEAKER_01)
            {
                "shot_id": 1, "s0": 100, "s1": 200, "keyframe_idx": 150,
                "tracks": [{"track_id": 0, "cx_norm": 0.5, "area": 40000.0, "embedding": emb_b, "bboxes": [[20, 20, 120, 120]] * 100, "keyframe_box": [20, 20, 120, 120]}],
            },
            # Shot 2 [200, 300): SILENT REACTION CUTAWAY showing SPEAKER_00 while SPEAKER_01 talks!
            {
                "shot_id": 2, "s0": 200, "s1": 300, "keyframe_idx": 250,
                "tracks": [{"track_id": 0, "cx_norm": 0.5, "area": 40000.0, "embedding": emb_a, "bboxes": [[30, 30, 130, 130]] * 100, "keyframe_box": [30, 30, 130, 130]}],
            },
            # Shot 3 [300, 400): 3-host wide shot with simultaneous banter!
            {
                "shot_id": 3, "s0": 300, "s1": 400, "keyframe_idx": 350,
                "tracks": [
                    {"track_id": 0, "cx_norm": 0.16, "area": 20000.0, "embedding": emb_a, "bboxes": [[10, 10, 90, 90]] * 100, "keyframe_box": [10, 10, 90, 90]},
                    {"track_id": 1, "cx_norm": 0.50, "area": 20000.0, "embedding": emb_c, "bboxes": [[200, 10, 280, 90]] * 100, "keyframe_box": [200, 10, 280, 90]},
                    {"track_id": 2, "cx_norm": 0.85, "area": 20000.0, "embedding": emb_b, "bboxes": [[400, 10, 480, 90]] * 100, "keyframe_box": [400, 10, 480, 90]},
                ],
            },
        ],
        "stats": {"tracker": "test"},
    }
    speaker_jobs = [
        {"speaker_id": "SPEAKER_00", "seat_x": 0.16, "audio_key": "s0.wav", "turns": [[0, 95, 0.5], [305, 360, 0.16]]},
        {"speaker_id": "SPEAKER_01", "seat_x": 0.85, "audio_key": "s1.wav", "turns": [[105, 195, 0.5], [210, 290, 0.5], [320, 390, 0.85]]},
        {"speaker_id": "SPEAKER_02", "seat_x": 0.50, "audio_key": "s2.wav", "turns": [[340, 395, 0.50]]},
    ]

    rjs, skipped, props, tracks_by_id, stats = route_nspeaker_from_raw_tracks(raw_tracks, speaker_jobs, fps=25.0)
    # Shot 2 cutaway MUST be auto-skipped by SFace!
    assert len(skipped) == 1
    assert skipped[0]["shot_id"] == 2
    assert skipped[0]["speaker_id"] == "SPEAKER_01"
    assert stats["sface_cutaways_skipped"] == 1
    assert stats["simultaneous_multiface_shots"] == 1
    assert stats["max_faces_in_shot"] == 3

    # Verify 3-host shot routed each speaker to exact track_id (0, 2, 1)
    shot3_jobs = {j["speaker_id"]: j["track_id"] for j in rjs if j["shot_id"] == 3}
    assert shot3_jobs == {"SPEAKER_00": 0, "SPEAKER_01": 2, "SPEAKER_02": 1}

    # Verify Hydrogen Gate rescue compatibility with tracks_by_id
    rescued_jobs, ov_sum = apply_shot_routing_overrides(
        rjs, skipped, tracks_by_id,
        [{"shot_id": 2, "speaker_id": "SPEAKER_01", "action": "render", "track_id": 0, "reason": "rescue test"}],
    )
    assert ov_sum["rescued_by_gate"] == 1
    assert any(j["shot_id"] == 2 for j in rescued_jobs)
    assert len(select_contact_sheet_proposals(props, max_panels=24)) == 4


def test_partition_render_jobs_into_chunks_shot_aligned_and_mega_shot() -> None:
    # Case 1: Multi-shot podcast (5 shots, 2000 frames) -> clean shot-aligned split into 4 chunks
    cuts = [0, 400, 900, 1400, 1700]
    jobs = [
        {"shot_id": i, "speaker_id": "SPEAKER_00", "audio_key": "s0.wav", "f0": a + 10, "f1": b - 10,
         "bboxes": [[0, 0, 100, 100]] * (b - a - 20), "fade_start": False, "fade_end": False}
        for i, (a, b) in enumerate([(0, 400), (400, 900), (900, 1400), (1400, 1700), (1700, 2000)])
    ]
    slices = partition_render_jobs_into_chunks(jobs, 2000, cut_indices=cuts, num_chunks=4)
    assert len(slices) == 4
    assert slices[0]["f0"] == 0
    assert slices[-1]["f1"] == 2000
    for a, b in zip(slices, slices[1:]):
        assert a["f1"] == b["f0"]
        assert a["f1"] in cuts  # snapped cleanly to shot cuts!
    # Every chunk job has valid local coordinates and matching bboxes length
    tot_active = 0
    for sl in slices:
        slen = sl["f1"] - sl["f0"]
        for rj in sl["render_jobs"]:
            assert 0 <= rj["f0"] < rj["f1"] <= slen
            assert len(rj["bboxes"]) == rj["f1"] - rj["f0"]
            tot_active += rj["f1"] - rj["f0"]
    assert tot_active == sum(j["f1"] - j["f0"] for j in jobs)

    # Case 2: Continuous single-shot talking head (0 cuts, 3500 frames) -> splits cleanly on quiet_frames
    mega_job = [
        {"shot_id": 0, "speaker_id": "SPEAKER_00", "audio_key": "s0.wav", "f0": 0, "f1": 3500,
         "bboxes": [[i, 0, i + 100, 100] for i in range(3500)], "fade_start": False, "fade_end": False}
    ]
    quiet = [710, 1420, 2110, 2815]
    mega_slices = partition_render_jobs_into_chunks(
        mega_job, 3500, cut_indices=[0], quiet_frames=quiet, num_chunks=5
    )
    assert len(mega_slices) == 5
    assert [s["f1"] for s in mega_slices[:-1]] == quiet
    assert sum(s["active_frames"] for s in mega_slices) == 3500
    # Verify exact bbox slicing continuity across split boundary
    assert mega_slices[1]["render_jobs"][0]["bboxes"][0] == [710, 0, 810, 100]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_fast_pcm_mix_and_dry_isolation_without_loudnorm(tmp_path: Path) -> None:
    c1 = tmp_path / "c1.wav"
    c2 = tmp_path / "c2.wav"
    bg = tmp_path / "bg.wav"
    for p, freq in ((c1, 440), (c2, 660)):
        run_ffmpeg([
            "-f", "lavfi", "-i", f"sine=frequency={freq}:duration=0.8:sample_rate=44100",
            "-ac", "2", "-c:a", "pcm_s16le", str(p),
        ])
    run_ffmpeg([
        "-f", "lavfi", "-i", "anoisesrc=d=3.0:c=pink:r=44100:a=0.01",
        "-ac", "2", "-c:a", "pcm_s16le", str(bg),
    ])
    clips = [
        AlignedClip(index=0, start_s=0.2, end_s=1.0, audio_path=c1),
        AlignedClip(index=1, start_s=1.5, end_s=2.3, audio_path=c2),
    ]
    mix_wav = tmp_path / "mix.wav"
    dry_wav = tmp_path / "dry.wav"
    assemble_timeline_and_mix(
        clips, total_duration_s=3.0, output_wav=mix_wav, dry_vocals_out=dry_wav,
        bg_stem_wav=bg, mix_room_tone=True, target_lufs=-16.0, normalize_loudness=True,
    )
    assert probe_media_duration(mix_wav) == pytest.approx(3.0, abs=0.1)
    assert probe_media_duration(dry_wav) == pytest.approx(3.0, abs=0.1)

    # Non-normalized fast dry track
    iso_wav = tmp_path / "iso.wav"
    assemble_timeline_and_mix(
        clips, total_duration_s=3.0, output_wav=iso_wav,
        mix_room_tone=False, normalize_loudness=False,
    )
    assert probe_media_duration(iso_wav) == pytest.approx(3.0, abs=0.1)


def test_reconcile_chunk_speaker_ids_by_layout_exact_and_ambiguous() -> None:
    from app.pipeline.director import reconcile_chunk_speaker_ids_by_layout

    g_layout = {"SPEAKER_00": 0.85, "SPEAKER_01": 0.16, "SPEAKER_02": 0.48}
    chunk_layouts = {
        0: {"SPEAKER_00": 0.16, "SPEAKER_01": 0.50, "SPEAKER_02": 0.85},  # permuted wide shot -> unambiguous!
        1: {"SPEAKER_00": 0.84},  # single speaker at right -> unambiguous!
        2: {"SPEAKER_00": 0.50, "SPEAKER_01": 0.50},  # two close-ups at center -> ambiguous!
    }
    chunk_speakers = {
        0: ["SPEAKER_00", "SPEAKER_01", "SPEAKER_02"],
        1: ["SPEAKER_00"],
        2: ["SPEAKER_00", "SPEAKER_01"],
    }
    resolved, ambiguous = reconcile_chunk_speaker_ids_by_layout(g_layout, chunk_layouts, chunk_speakers)
    assert resolved[0] == {"SPEAKER_00": "SPEAKER_01", "SPEAKER_01": "SPEAKER_02", "SPEAKER_02": "SPEAKER_00"}
    assert resolved[1] == {"SPEAKER_00": "SPEAKER_00"}
    assert ambiguous == [2]


def test_run_hydrogen_director_chunked_parallel_global_reconciles_permuted_ids(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    src = tmp_path / "podcast.mp4"
    src.write_bytes(b"fake-mp4")

    monkeypatch.setattr("app.pipeline.director.probe_media_duration", lambda *a, **k: 120.0)
    monkeypatch.setattr("app.pipeline.director.detect_audio_silence_valleys", lambda *a, **k: [(30.0, 30.6, 0.6), (60.0, 60.5, 0.5), (90.0, 90.6, 0.6)])
    monkeypatch.setattr("app.pipeline.director.resolve_gcp_access_token", lambda *a, **k: "tok")

    def fake_global_proxy(source, out, **k):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"g")
        return out

    def fake_chunk_proxy(source, out, **k):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"c")
        return out

    monkeypatch.setattr("app.pipeline.director.transcode_global_speaker_proxy", fake_global_proxy)
    monkeypatch.setattr("app.pipeline.director.transcode_director_chunk_proxy", fake_chunk_proxy)

    def fake_http(url, *, method="POST", payload=None, access_token="", timeout_s=180.0):
        parts = payload["contents"][0]["parts"]
        text_part = next(p["text"] for p in parts if "text" in p)
        if "CANONICAL GLOBAL SPEAKER REGISTRY" in text_part and "CHUNKS TO MAP" not in text_part:
            body = {
                "speaker_layout": {"SPEAKER_00": 0.85, "SPEAKER_01": 0.16},
                "speaker_slots": {"SPEAKER_00": "right", "SPEAKER_01": "left"},
                "speaker_visuals": {"SPEAKER_00": "Man in blue shirt right", "SPEAKER_01": "Woman in blazer left"},
                "speaker_casting": {"SPEAKER_00": "Bright tenor", "SPEAKER_01": "Warm alto"},
            }
            return {"candidates": [{"content": {"parts": [{"text": json.dumps(body)}]}}], "usageMetadata": {"promptTokenCount": 500, "candidatesTokenCount": 100, "thoughtsTokenCount": 50}}
        # Permuted chunk IDs (local SPEAKER_00 is actually global SPEAKER_01 at x=0.16!)
        chunk_body = {
            "speaker_casting": {},
            "speaker_layout": {"SPEAKER_00": 0.16, "SPEAKER_01": 0.85},
            "segments": [
                {"index": 0, "speaker_id": "SPEAKER_00", "speaker_slot": "left", "speaker_x": 0.16, "start": 1.0, "end": 4.0, "source_text": "Hi", "translated_text": "Hola"},
                {"index": 1, "speaker_id": "SPEAKER_01", "speaker_slot": "right", "speaker_x": 0.85, "start": 5.0, "end": 8.0, "source_text": "Hey", "translated_text": "Buenas"},
            ],
        }
        return {"candidates": [{"content": {"parts": [{"text": json.dumps(chunk_body)}]}}], "usageMetadata": {"promptTokenCount": 800, "candidatesTokenCount": 150, "thoughtsTokenCount": 100}}

    monkeypatch.setattr("app.pipeline.director.vertex_http_json", fake_http)
    settings = Settings(GOOGLE_CLOUD_PROJECT="test-proj", DUBSYNC_MOCK_PIPELINE=False)
    res = run_hydrogen_director_chunked(
        src,
        tmp_path / "job_par",
        source_lang="en",
        target_lang="es",
        accent="Spain (Castilian)",
        multi_speaker=True,
        num_chunks=4,
        parallel_global=True,
        settings=settings,
    )
    assert len(res.segments) == 8
    # First segment in each chunk (at x=0.16) MUST have been reconciled to global SPEAKER_01!
    assert res.segments[0].speaker_id == "SPEAKER_01"
    assert res.segments[0].speaker_slot == "left"
    assert res.segments[1].speaker_id == "SPEAKER_00"
    assert res.segments[1].speaker_slot == "right"
    plan = json.loads(res.plan_json_path.read_text())
    assert plan["reconcile_method"] == "layout_fast"


def test_partition_render_jobs_with_heterogeneous_gpu_weights() -> None:
    jobs = [
        {
            "shot_id": 0,
            "speaker_id": "SPEAKER_00",
            "audio_key": "s0.wav",
            "f0": 0,
            "f1": 3500,
            "bboxes": [[0, 0, 100, 100]] * 3500,
            "fade_start": False,
            "fade_end": False,
        }
    ]
    # 3x B200 (1.43x speed) + 4x H100 (1.0x speed)
    slices = partition_render_jobs_into_chunks(
        jobs,
        total_frames=3500,
        quiet_frames=list(range(150, 3400, 100)),
        num_chunks=7,
        chunk_weights=[1.43, 1.43, 1.43, 1.0, 1.0, 1.0, 1.0],
    )
    assert len(slices) == 7
    assert slices[0]["f0"] == 0 and slices[-1]["f1"] == 3500
    b200_avg = sum(s["f1"] - s["f0"] for s in slices[:3]) / 3.0
    h100_avg = sum(s["f1"] - s["f0"] for s in slices[3:]) / 4.0
    assert b200_avg > h100_avg * 1.25


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_hydrogen_global_orchestrator_anchors_and_adaptive_fps(tmp_path: Path, monkeypatch) -> None:
    """Verify Global Orchestrator cuts solo audio-visual anchors & passes adaptive videoMetadata.fps=2.0."""
    src = tmp_path / "three_host.mp4"
    run_ffmpeg([
        "-f", "lavfi", "-i", "color=c=navy:s=320x180:r=25:d=60",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=60:sample_rate=44100",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "64k", str(src),
    ])

    monkeypatch.setattr("app.pipeline.director.resolve_gcp_access_token", lambda _t: "fake-token")
    chunk_requests: list[dict] = []

    def fake_http(url, method="POST", payload=None, access_token="", timeout_s=60.0):
        parts = payload["contents"][0]["parts"]
        prompt = parts[-1]["text"]
        if "CANONICAL GLOBAL SPEAKER REGISTRY" in prompt:
            body = {
                "speaker_layout": {"SPEAKER_00": 0.85, "SPEAKER_01": 0.16, "SPEAKER_02": 0.49},
                "speaker_slots": {"SPEAKER_00": "right", "SPEAKER_01": "left", "SPEAKER_02": "left"},
                "speaker_visuals": {
                    "SPEAKER_00": "Right host",
                    "SPEAKER_01": "Left host",
                    "SPEAKER_02": "Center host",
                },
                "speaker_casting": {
                    "SPEAKER_00": "Adult male deep",
                    "SPEAKER_01": "Adult male mid",
                    "SPEAKER_02": "Adult male bright",
                },
                "speaker_anchor_spans": {
                    "SPEAKER_00": [35.0, 37.5],
                    "SPEAKER_01": [12.5, 14.5],
                    "SPEAKER_02": [50.0, 52.5],
                },
                "needs_high_fps": True,
            }
            return {
                "candidates": [{"content": {"parts": [{"text": json.dumps(body)}]}}],
                "usageMetadata": {"promptTokenCount": 500, "candidatesTokenCount": 120, "thoughtsTokenCount": 50},
            }
        chunk_requests.append(payload)
        chunk_body = {
            "segments": [
                {
                    "index": 0,
                    "speaker_id": "SPEAKER_00",
                    "speaker_slot": "right",
                    "speaker_x": 0.85,
                    "start": 1.0,
                    "end": 4.0,
                    "source_text": "Hello",
                    "translated_text": "Hola",
                },
            ],
        }
        return {
            "candidates": [{"content": {"parts": [{"text": json.dumps(chunk_body)}]}}],
            "usageMetadata": {"promptTokenCount": 1200, "candidatesTokenCount": 100, "thoughtsTokenCount": 80},
        }

    monkeypatch.setattr("app.pipeline.director.vertex_http_json", fake_http)
    settings = Settings(GOOGLE_CLOUD_PROJECT="test-proj", DUBSYNC_MOCK_PIPELINE=False)
    res = run_hydrogen_director_chunked(
        src,
        tmp_path / "job_orch",
        source_lang="en",
        target_lang="es",
        accent="Spain (Castilian)",
        multi_speaker=True,
        num_chunks=2,
        parallel_global=False,
        use_speaker_anchors=True,
        settings=settings,
    )
    assert len(chunk_requests) == 2
    # Option B: 3+ speaker / wide-shot banter upgrades to 3 solo audio-visual anchors + 1fps MEDIA_RESOLUTION_HIGH + MEDIUM thinking!
    for req in chunk_requests:
        v_parts = [p for p in req["contents"][0]["parts"] if "inlineData" in p]
        assert len(v_parts) == 4
        assert [p["videoMetadata"]["fps"] for p in v_parts[:3]] == [1.0, 1.0, 1.0]
        assert "videoMetadata" not in v_parts[3]  # native 1.0fps default path
        assert req["generationConfig"]["mediaResolution"] == "MEDIA_RESOLUTION_HIGH"
        assert req["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "MEDIUM"
    plan = json.loads(res.plan_json_path.read_text())
    assert plan["reconcile_method"] == "locked_anchored"
    assert plan["effective_chunk_fps"] == 1.0
    assert plan["effective_chunk_width"] == 640
    assert plan["thinking_level"] == "MEDIUM"
    assert plan["media_resolution"] == "MEDIA_RESOLUTION_HIGH"
    assert sorted(plan["anchors_attached"].keys()) == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_02"]
    # Verify +0.50s L-cut leading-edge trim applied to >=2.1s anchors (35.0 -> 35.5, 50.0 -> 50.5)
    assert plan["anchors_attached"]["SPEAKER_00"] == [35.5, 37.5]
    assert plan["anchors_attached"]["SPEAKER_02"] == [50.5, 52.5]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_hydrogen_orchestrator_selective_high_detail_spans(tmp_path: Path, monkeypatch) -> None:
    """Verify `high_detail_spans` upgrades ONLY overlapping banter chunks to HIGH/MEDIUM while monologue chunks stay LOW."""
    src = tmp_path / "selective.mp4"
    run_ffmpeg([
        "-f", "lavfi", "-i", "color=c=navy:s=320x180:r=25:d=60",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=60:sample_rate=44100",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "64k", str(src),
    ])

    monkeypatch.setattr("app.pipeline.director.resolve_gcp_access_token", lambda _t: "fake-token")
    chunk_cfg_by_idx: dict[int, tuple[str, str]] = {}

    def fake_http(url, method="POST", payload=None, access_token="", timeout_s=60.0):
        parts = payload["contents"][0]["parts"]
        prompt = parts[-1]["text"]
        if "CANONICAL GLOBAL SPEAKER REGISTRY" in prompt:
            body = {
                "speaker_layout": {"SPEAKER_00": 0.85, "SPEAKER_01": 0.16, "SPEAKER_02": 0.49},
                "speaker_slots": {"SPEAKER_00": "right", "SPEAKER_01": "left", "SPEAKER_02": "left"},
                "speaker_visuals": {"SPEAKER_00": "R", "SPEAKER_01": "L", "SPEAKER_02": "C"},
                "speaker_casting": {"SPEAKER_00": "m0", "SPEAKER_01": "m1", "SPEAKER_02": "m2"},
                "speaker_anchor_spans": {"SPEAKER_00": [35.0, 37.5], "SPEAKER_01": [12.5, 14.5], "SPEAKER_02": [50.0, 52.5]},
                "needs_high_fps": True,
                # Only chunk 0 [0-30s] overlaps [0-20s]; chunk 1 [30-60s] is clean monologue -> stays LOW!
                "high_detail_spans": [[0.0, 20.0]],
            }
            return {
                "candidates": [{"content": {"parts": [{"text": json.dumps(body)}]}}],
                "usageMetadata": {"promptTokenCount": 400, "candidatesTokenCount": 100, "thoughtsTokenCount": 40},
            }
        idx = 0 if "Chunk 1 of 2" in prompt else 1
        chunk_cfg_by_idx[idx] = (
            payload["generationConfig"].get("mediaResolution", ""),
            payload["generationConfig"]["thinkingConfig"]["thinkingLevel"],
        )
        chunk_body = {
            "segments": [
                {"index": 0, "speaker_id": "SPEAKER_00", "speaker_slot": "right", "start": 1.0, "end": 4.0, "source_text": "Hi", "translated_text": "Hola"},
            ],
        }
        return {
            "candidates": [{"content": {"parts": [{"text": json.dumps(chunk_body)}]}}],
            "usageMetadata": {"promptTokenCount": 900, "candidatesTokenCount": 80, "thoughtsTokenCount": 50},
        }

    monkeypatch.setattr("app.pipeline.director.vertex_http_json", fake_http)
    settings = Settings(GOOGLE_CLOUD_PROJECT="test-proj", DUBSYNC_MOCK_PIPELINE=False)
    res = run_hydrogen_director_chunked(
        src,
        tmp_path / "job_sel",
        source_lang="en",
        target_lang="es",
        accent="Spain (Castilian)",
        multi_speaker=True,
        num_chunks=2,
        parallel_global=False,
        use_speaker_anchors=True,
        settings=settings,
    )
    assert chunk_cfg_by_idx[0] == ("MEDIA_RESOLUTION_HIGH", "MEDIUM")
    assert chunk_cfg_by_idx[1] == ("MEDIA_RESOLUTION_LOW", "LOW")
    plan = json.loads(res.plan_json_path.read_text())
    assert plan["high_detail_chunks"] == [0]
    assert plan["high_detail_spans"] == [[0.0, 20.0]]


def test_colab_dev_worker_imports_without_modal_and_health_ok(tmp_path: Path) -> None:
    """Verify deploy/colab_dev_worker.py imports deploy/modal_worker.py cleanly with zero Modal SDK & serves /health."""
    import importlib.util
    from fastapi.testclient import TestClient

    colab_path = Path(__file__).resolve().parents[2] / "deploy" / "colab_dev_worker.py"
    spec = importlib.util.spec_from_file_location("colab_dev_worker_test", str(colab_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    app = mod.create_app(tmp_path / "models", tmp_path / "jobs", eager_load_mw=True)
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["recommended_mode"] in ("fast_fp8_sage_compile", "fast_bf16_compile")
    assert data["models_dir"] == str(tmp_path / "models")


def _load_modal_worker_for_test(tmp_path: Path):
    import importlib.util

    colab_path = Path(__file__).resolve().parents[2] / "deploy" / "colab_dev_worker.py"
    spec = importlib.util.spec_from_file_location("colab_loader_test", str(colab_path))
    assert spec is not None and spec.loader is not None
    cmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cmod)
    return cmod.load_modal_worker_module(tmp_path / "models", tmp_path / "jobs")


def test_merge_scene_cuts_catches_dark_studio_zooms_without_false_positives(tmp_path: Path) -> None:
    """Dark-studio zoom cuts (scale jump + moderate L1) are caught while hand waves are ignored."""
    mw = _load_modal_worker_for_test(tmp_path)

    n_frames = 120
    all_faces: list[list[tuple]] = [[] for _ in range(n_frames)]
    # Frames 0..29: tight zoom camera (face width = 220px), sampled every 3 frames
    for f in range(0, 30, 3):
        all_faces[f] = [(640.0, 220.0, 530.0, 100.0, 750.0, 340.0, 0.95, [0.0] * 15)]
    # Frames 30..119: medium camera (face width = 150px) — subtle zoom cut at f=30 (diff=9.8 < 14.0)
    # Plus a hand wave at f=75 (diff=11.4, face width unchanged = 150px -> must NOT trigger cut!)
    for f in range(30, n_frames, 3):
        all_faces[f] = [(640.0, 210.0, 565.0, 110.0, 715.0, 310.0, 0.95, [0.0] * 15)]

    raw_cuts = [90]  # Hard pixel cut (> 14.0)
    cand_diffs = [(30, 9.8), (75, 11.4), (90, 17.9)]
    cuts = mw._merge_scene_cuts(raw_cuts, cand_diffs, all_faces, n_frames, 1280, frame_stride=3)
    assert cuts == [0, 30, 90]


def test_compute_span_preroll_camera_cut_alignment(tmp_path: Path) -> None:
    """Mid-speech camera cuts receive 5 frames (200ms) real pre-roll audio; video start receives 0."""
    mw = _load_modal_worker_for_test(tmp_path)

    pr0, s0, d0 = mw._compute_span_preroll(0, 63, max_preroll=5, audio_offset_frames=0, fps=25.0)
    assert pr0 == 0 and s0 == 0.0 and abs(d0 - 2.52) < 1e-6

    pr1, s1, d1 = mw._compute_span_preroll(880, 953, max_preroll=5, audio_offset_frames=0, fps=25.0)
    assert pr1 == 5 and abs(s1 - 35.0) < 1e-6 and abs(d1 - 3.12) < 1e-6

    # Sliced chunk starting at chunk boundary f0=0 with 5 frames of leading chunk audio offset
    pr2, s2, d2 = mw._compute_span_preroll(0, 70, max_preroll=5, audio_offset_frames=5, fps=25.0)
    assert pr2 == 5 and abs(s2 - 0.0) < 1e-6 and abs(d2 - 3.0) < 1e-6


def test_audio_mix_balances_speakers_and_prevents_bg_dimming(tmp_path: Path) -> None:
    """Multi-speaker mix balances natively quieter voices and prevents loud BG peaks from dimming speech."""
    import array
    import math
    import wave

    from app.pipeline.audio_utils import AlignedClip, assemble_timeline_and_mix

    sr = 44100

    def _write_tone(path: Path, amp: int, dur_s: float, freq: float = 440.0) -> None:
        n = int(sr * dur_s)
        arr = array.array("h", [int(amp * math.sin(2.0 * math.pi * freq * i / sr)) for i in range(n)])
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(arr.tobytes())

    spk_a = tmp_path / "spk_a.wav"
    spk_b = tmp_path / "spk_b.wav"
    bg_wav = tmp_path / "bg.wav"
    _write_tone(spk_a, 14000, 1.0, freq=300.0)
    _write_tone(spk_b, 7000, 1.0, freq=500.0)  # 6 dB quieter native TTS voice!
    _write_tone(bg_wav, 28000, 3.0, freq=120.0)  # Loud BG burst that used to slam master alimiter!

    out_wav = tmp_path / "mix.wav"
    dry_wav = tmp_path / "dry.wav"
    assemble_timeline_and_mix(
        [
            AlignedClip(index=0, start_s=0.2, end_s=1.2, audio_path=spk_a, speaker_id="SPEAKER_00"),
            AlignedClip(index=1, start_s=1.5, end_s=2.5, audio_path=spk_b, speaker_id="SPEAKER_01"),
        ],
        total_duration_s=3.0,
        output_wav=out_wav,
        dry_vocals_out=dry_wav,
        bg_stem_wav=bg_wav,
        mix_room_tone=True,
        target_lufs=-16.0,
        bg_gain_db=-2.0,
    )
    assert out_wav.exists() and dry_wav.exists()

    with wave.open(str(dry_wav), "rb") as wf:
        raw = array.array("h")
        raw.frombytes(wf.readframes(wf.getnframes()))
    # Stereo samples: measure RMS of SPEAKER_00 window [0.4..1.0s] vs SPEAKER_01 window [1.7..2.3s]
    seg_a = raw[int(0.4 * sr) * 2 : int(1.0 * sr) * 2]
    seg_b = raw[int(1.7 * sr) * 2 : int(2.3 * sr) * 2]
    rms_a = math.sqrt(sum(x * x for x in seg_a) / len(seg_a))
    rms_b = math.sqrt(sum(x * x for x in seg_b) / len(seg_b))
    diff_db = abs(20.0 * math.log10(max(rms_a, 1.0) / max(rms_b, 1.0)))
    # Before fix: 6.0 dB gap. After clamped per-speaker balancing (+/-3.5 dB): gap shrinks cleanly <= 3.0 dB!
    assert diff_db <= 3.0, f"Expected balanced speakers, got {diff_db:.2f} dB gap"


def test_unified_single_h100_dubsync_worker_architecture(tmp_path: Path) -> None:
    """Verify deploy/modal_worker.py exposes one unified H100 DubSyncWorker with no legacy pool sprawl."""
    mw = _load_modal_worker_for_test(tmp_path)
    assert hasattr(mw, "DubSyncWorker")
    assert hasattr(mw.DubSyncWorker, "prepare_media_and_stems")
    assert hasattr(mw.DubSyncWorker, "run_lipsync_slice")
    assert hasattr(mw, "ensure_weights")
    # Legacy multi-GPU / Stems pool classes and dynamic AGC leveler are cleanly removed
    for removed in ("WarmStemsH100", "WarmStemsL40S", "WarmTBDubB200", "WarmTBDubRTXPro6000", "WarmTBDubH100"):
        assert not hasattr(mw, removed), f"Legacy class {removed} should be removed"
    src_text = (Path(__file__).resolve().parents[2] / "deploy" / "modal_worker.py").read_text(encoding="utf-8")
    assert "_level_live_ambience" not in src_text


def test_speaker_visuals_parsing_and_visual_gate_injection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stage 2 speaker_visuals must parse cleanly and inject as GROUND TRUTH into the Hydrogen Visual Gate."""
    from app.config import Settings
    from app.pipeline import director as dmod

    raw_json = json.dumps(
        {
            "speaker_casting": {"SPEAKER_00": "Gruff middle-aged male commander"},
            "speaker_visuals": {
                "SPEAKER_00": "Stocky man in red jacket with mechanical red eye implant",
                "SPEAKER_01": "Young Black man behind stone columns aiming a rifle",
            },
            "speaker_layout": {"SPEAKER_00": 0.45, "SPEAKER_01": 0.50},
            "segments": [
                {
                    "index": 0,
                    "speaker_id": "SPEAKER_00",
                    "start": 1.0,
                    "end": 3.0,
                    "source_text": "All systems go!",
                    "translated_text": "¡Todos los sistemas en marcha!",
                }
            ],
        }
    )
    visuals = dmod.parse_hydrogen_speaker_visuals(raw_json)
    assert visuals["SPEAKER_00"] == "Stocky man in red jacket with mechanical red eye implant"
    assert visuals["SPEAKER_01"] == "Young Black man behind stone columns aiming a rifle"

    captured_payloads: list[dict] = []

    def _fake_http(url: str, *, method: str, payload: dict, access_token: str, timeout_s: float) -> dict:
        captured_payloads.append(payload)
        return {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": json.dumps(
                                    {
                                        "overrides": [
                                            {
                                                "shot_id": 3,
                                                "speaker_id": "SPEAKER_00",
                                                "action": "render",
                                                "track_id": 1,
                                                "reason": "T1 is the red-jacket man with red eye implant",
                                            }
                                        ]
                                    }
                                )
                            }
                        ]
                    }
                }
            ],
            "usageMetadata": {"promptTokenCount": 500, "candidatesTokenCount": 40, "thoughtsTokenCount": 30},
        }

    monkeypatch.setattr(dmod, "resolve_gcp_access_token", lambda _tok="": "fake-token")
    monkeypatch.setattr(dmod, "vertex_http_json", _fake_http)

    settings = Settings(google_cloud_project="test-proj", vertex_location="global", mock_pipeline=False)
    proposals = [
        {
            "shot_id": 3,
            "time_range": "9.2s-14.7s",
            "num_faces": 3,
            "tracks": [{"track_id": 0, "x": 0.38}, {"track_id": 1, "x": 0.45}],
            "proposals": [{"speaker_id": "SPEAKER_00", "track_id": 0, "action": "render", "sface_margin": 0.4}],
        }
    ]
    overrides, usd, _ = dmod.validate_shot_routing_with_hydrogen(
        b"\xff\xd8\xff\xd9",
        proposals,
        speaker_casting={"SPEAKER_00": "Gruff middle-aged male"},
        speaker_visuals=visuals,
        settings=settings,
    )
    assert len(overrides) == 1
    assert overrides[0]["shot_id"] == 3 and overrides[0]["track_id"] == 1
    assert usd > 0.0
    prompt_text = captured_payloads[0]["contents"][0]["parts"][1]["text"]
    assert "SPEAKER VISUAL IDENTITIES" in prompt_text
    assert "mechanical red eye implant" in prompt_text


def test_needs_visual_gate_triggers_on_crowded_3face_shots() -> None:
    """Crowded 3+ face scenes should trigger the visual gate even when SFace had no skips."""
    import importlib.util

    run_path = Path(__file__).resolve().parents[2] / "deploy" / "run_dubsync.py"
    spec = importlib.util.spec_from_file_location("run_dubsync_test_mod", run_path)
    assert spec and spec.loader
    # Check via AST/source or lightweight helper import without requiring modal installed in backend venv
    ns: dict = {}
    src = run_path.read_text(encoding="utf-8")
    start = src.index("def _needs_visual_gate")
    end = src.index("\ndef run_clip_unified")
    exec(src[start:end], ns)
    _needs_visual_gate = ns["_needs_visual_gate"]

    assert _needs_visual_gate([{"num_faces": 2, "proposals": [{"sface_margin": 0.45}]}], []) is False
    assert _needs_visual_gate([{"num_faces": 3, "proposals": [{"sface_margin": 0.45}]}], []) is True
    assert _needs_visual_gate([{"num_faces": 1, "proposals": [{"sface_margin": 0.12}]}], []) is True


def test_associate_shot_face_tracks_crossing_actor_no_hijack(tmp_path: Path) -> None:
    """Velocity-aware Hungarian tracker must keep identity when a foreground speaker walks across a stationary bystander."""
    mw = _load_modal_worker_for_test(tmp_path)
    full_w = 1280
    n_frames = 140
    all_faces: list[list[tuple]] = [[] for _ in range(n_frames)]

    def _mk_face(cx: float, cy: float, w: float, h: float) -> tuple:
        return (cx, cy, cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0, 0.92, [0.0] * 14)

    # Reproduces Tears of Steel S3 (9.2s-14.7s):
    # - Foreground speaker starts at x=310 (left) for 54 frames, then walks briskly right to x=800
    #   (growing slightly closer/larger: w=115 -> 135), briefly turning profile at f=48..54 and
    #   occluding the stationary background bystander at x=590 (w=90) during f=66..78!
    # - Woman stands peacefully on right at x=940 (w=78).
    for f in range(0, n_frames, 3):
        faces_f: list[tuple] = []
        # Foreground walker
        if f < 45:
            wx, ww = 310.0, 112.0
            faces_f.append(_mk_face(wx, 180.0, ww, ww * 1.25))
        elif f < 57:
            # Brief 90-degree head turn while starting to step right -> missed by detector for 4 samples
            pass
        else:
            frac = min(1.0, (f - 57) / 70.0)
            wx = 470.0 + frac * 340.0
            ww = 122.0 + frac * 14.0
            faces_f.append(_mk_face(wx, 175.0, ww, ww * 1.25))

        # Stationary bystander in center (occluded when walker crosses x=590 at f=63..78)
        if not (63 <= f <= 78):
            faces_f.append(_mk_face(590.0, 178.0, 88.0, 112.0))

        # Stationary woman on right
        faces_f.append(_mk_face(940.0, 210.0, 76.0, 96.0))
        all_faces[f] = faces_f

    tracks = mw._associate_shot_face_tracks(all_faces, 0, n_frames, full_w, frame_stride=3)
    assert len(tracks) == 3, f"Expected 3 clean tracks without splitting/hijack, got {len(tracks)}"

    # Identify the walker track (present at f=0 near x=310): must STILL be on the walker at f=120 (x ~ 775)!
    walker = min(tracks, key=lambda tr: abs(tr["obs"][0][0] - 310.0) if 0 in tr["obs"] else 9999.0)
    bystander = min(tracks, key=lambda tr: abs(tr["obs"][0][0] - 590.0) if 0 in tr["obs"] else 9999.0)
    assert walker is not bystander

    # Walker track starts at x=310 (f=0) AND ends near x=780+ (f>=120) — zero drop, zero swap!
    assert 0 in walker["obs"] and abs(walker["obs"][0][0] - 310.0) < 5.0
    late_walker_xs = [walker["obs"][k][0] for k in walker["obs"] if k >= 115]
    assert late_walker_xs and min(late_walker_xs) > 740.0, f"Walker lost track! late xs={late_walker_xs}"

    # Bystander track stays strictly anchored near x=590 across the entire shot — NEVER hijacks the walker!
    bystander_xs = [fc[0] for fc in bystander["obs"].values()]
    assert max(abs(x - 590.0) for x in bystander_xs) < 10.0, f"Bystander drifted/hijacked! xs={bystander_xs}"


def test_split_and_stitch_tracks_by_sface_heals_occlusion_hijack(tmp_path: Path) -> None:
    """When a walking actor turns 90deg profile and reappears directly over a bystander, SFace must split & stitch!"""
    mw = _load_modal_worker_for_test(tmp_path)

    def _mk_face(cx: float, w: float = 100.0) -> tuple:
        return (cx, 180.0, cx - w / 2, 120.0, cx + w / 2, 240.0, 0.9, [0.0] * 14)

    e_red = [1.0, 0.0, 0.0, 0.0]
    e_grey = [0.0, 1.0, 0.0, 0.0]
    e_woman = [0.0, 0.0, 1.0, 0.0]

    # Exact Tears of Steel S3 hijack pattern:
    # - T0 observed red-suit man only in frames 0..42 (left, x=300), then lost him during head turn!
    # - T1 observed grey-haired man in frames 0..60 (center, x=590, w=88), then HIJACKED red-suit man
    #   at frame 66..135 (x=590 -> 800, w=125) when red-suit man turned frontal over x=590!
    # - T2 observed woman continuously in frames 0..135 (right, x=940).
    t0_obs = {f: _mk_face(300.0, 110.0) for f in range(0, 45, 3)}
    t0_embs = [(f, e_red) for f in range(0, 45, 6)]

    t1_obs = {}
    t1_embs = []
    for f in range(0, 63, 3):
        t1_obs[f] = _mk_face(590.0, 88.0)
        if f % 6 == 0:
            t1_embs.append((f, e_grey))
    for f in range(66, 138, 3):
        t1_obs[f] = _mk_face(590.0 + (f - 66) * 3.0, 126.0)
        if f % 6 == 0:
            t1_embs.append((f, e_red))

    t2_obs = {f: _mk_face(940.0, 78.0) for f in range(0, 138, 3)}
    t2_embs = [(f, e_woman) for f in range(0, 138, 12)]

    stitched, n_splits, n_merges = mw._split_and_stitch_tracks_by_sface(
        [
            {"obs": t0_obs, "emb_samples": t0_embs, "cx": 300.0},
            {"obs": t1_obs, "emb_samples": t1_embs, "cx": 650.0},
            {"obs": t2_obs, "emb_samples": t2_embs, "cx": 940.0},
        ],
        min_obs=4,
    )
    assert n_splits == 1
    assert n_merges == 1
    assert len(stitched) == 3

    red_tr = max(stitched, key=lambda t: t["embedding"][0])
    grey_tr = max(stitched, key=lambda t: t["embedding"][1])
    # Red-suit track now spans unbroken from frame 0 (x=300) ALL THE WAY to frame 135 (x=797)!
    assert min(red_tr["obs"].keys()) == 0
    assert max(red_tr["obs"].keys()) == 135
    assert abs(red_tr["obs"][0][0] - 300.0) < 1.0
    assert red_tr["obs"][135][0] > 780.0
    # Grey-haired bystander track ONLY contains grey-haired frames (0..60) — zero hijack into red-suit!
    assert max(grey_tr["obs"].keys()) <= 63
    assert all(abs(fc[0] - 590.0) < 1.0 for fc in grey_tr["obs"].values())


def test_pick_best_separated_keyframe_avoids_overlapping_crossing_frame(tmp_path: Path) -> None:
    """Multi-face contact sheet keyframe must avoid frames where two faces overlap/stack during a walk-past."""
    mw = _load_modal_worker_for_test(tmp_path)
    # 3 frames: rel=0 well separated, rel=1 stacked right on top of each other (midpoint!), rel=2 well separated
    t0 = [[300, 100, 400, 220], [580, 100, 680, 220], [340, 100, 440, 220]]
    t1 = [[590, 100, 690, 220], [585, 100, 685, 220], [720, 100, 820, 220]]
    obs = [{0: None, 1: None, 2: None}, {0: None, 1: None, 2: None}]
    picked = mw._pick_best_separated_keyframe([t0, t1], obs, [0, 1, 2], default_rel=1)
    assert picked != 1, "Must NOT pick stacked midpoint frame where boxes overlap!"
    assert picked == 2, f"Expected max-separation frame 2 (dist=380 vs 290), got {picked}"







