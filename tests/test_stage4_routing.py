"""Stage 4 behavioral tests — ASD-first routing, union(raw, placed) mouth-leak guard & render jobs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from libredub.common.script_vtt import parse_dub_script_vtt
from libredub.stage4_lipsync.routing import (
    FaceAssignments,
    build_render_jobs,
    build_shot_routing_candidates,
    build_speaker_render_turns,
    classify_shots_by_asd,
    resolve_render_jobs,
)
from libredub.types import SpeechSegment


def test_build_speaker_render_turns_uses_union_of_raw_and_placed() -> None:
    # Early-finish dub: original spoke 1.0–4.0s, dubbed finished at 2.5s -> render must cover up to 4.0s+pad
    segs = [
        SpeechSegment(
            index=0,
            start=1.0,
            end=4.0,
            text="original",
            translated_text="short",
            speaker_id="SPEAKER_00",
            placed_start=1.0,
            placed_end=2.5,
        )
    ]
    turns = build_speaker_render_turns(segs, total_frames=200, fps=25.0, pad_s=0.2)
    assert len(turns) == 1
    f0, f1 = turns[0]["turns"][0]
    assert f0 <= 25
    assert f1 >= 100  # covers full original 4.0s tail so source lip motion cannot leak
    # Unpadded src_turns stays strictly [25, 100]
    assert turns[0]["src_turns"][0] == [25, 100]


def test_asd_first_routing_resolves_clear_speaker_and_flags_ambiguous_shot() -> None:
    raw_tracks = {
        "total_frames": 100,
        "cut_indices": [0, 50],
        "shots": [
            {
                "shot_id": 0,
                "s0": 0,
                "s1": 50,
                "tracks": [
                    {
                        "track_id": 0,
                        "obs_range": [0, 50],
                        "bboxes": [[100, 100, 300, 300]] * 50,
                        "asd_scores": [2.2] * 50,
                        "mean_x": 0.25,
                    },
                    {
                        "track_id": 1,
                        "obs_range": [0, 50],
                        "bboxes": [[700, 100, 900, 300]] * 50,
                        "asd_scores": [-1.8] * 50,
                        "mean_x": 0.75,
                    },
                ],
            },
            {
                "shot_id": 1,
                "s0": 50,
                "s1": 100,
                "tracks": [
                    {
                        "track_id": 0,
                        "obs_range": [0, 49],
                        "bboxes": [[100, 100, 300, 300]] * 50,
                        "asd_scores": [0.1] * 50,
                        "mean_x": 0.25,
                    },
                    {
                        "track_id": 1,
                        "obs_range": [0, 49],
                        "bboxes": [[700, 100, 900, 300]] * 50,
                        "asd_scores": [0.05] * 50,
                        "mean_x": 0.75,
                    },
                ],
            },
        ],
    }
    turns = [
        {"speaker_id": "SPEAKER_00", "audio_key": "spk0.wav", "turns": [[0, 48]], "src_turns": [[0, 48]]},
        {"speaker_id": "SPEAKER_01", "audio_key": "spk1.wav", "turns": [[52, 98]], "src_turns": [[52, 98]]},
    ]
    cands = build_shot_routing_candidates(raw_tracks, turns, fps=25.0)
    asd_map, ambiguous, _stats = classify_shots_by_asd(cands)
    assert asd_map[(0, "SPEAKER_00")] == 0
    assert any(c["shot_id"] == 1 for c in ambiguous)

    # Combine ASD + Vision tiebreak -> exact render jobs
    merged_map = {**asd_map, (1, "SPEAKER_01"): 1}
    jobs, rstats = resolve_render_jobs(cands, merged_map, total_frames=100, cut_indices=[0, 50])
    assert len(jobs) == 2
    assert rstats["routed_spans"] == 2
    assert jobs[0]["audio_key"] == "spk0.wav" and jobs[1]["audio_key"] == "spk1.wav"


def test_unassigned_pairs_render_only_when_the_shot_has_one_face() -> None:
    def _shot(sid: int, n_tracks: int) -> dict:
        s0 = sid * 50
        return {
            "shot_id": sid,
            "s0": s0,
            "s1": s0 + 50,
            "tracks": [{"track_id": t, "bboxes": [[0, 0, 50, 50]] * 50} for t in range(n_tracks)],
            "active_speakers": [
                {"speaker_id": "SPEAKER_00", "audio_key": "a.wav", "spans": [(s0 + 5, s0 + 45)], "total_f": 40}
            ],
        }

    shots = [_shot(0, 1), _shot(1, 2), _shot(2, 1)]
    jobs, stats = resolve_render_jobs(shots, {(2, "SPEAKER_00"): None}, total_frames=150)
    assert [(j["shot_id"], j["track_id"]) for j in jobs] == [(0, 0)]
    assert stats == {"rendered_pairs": 1, "skipped_pairs": 2, "unassigned_pairs": 2, "routed_spans": 1}


def _two_face_clip(left_score: float, right_score: float) -> dict:
    def _track(tid: int, score: float) -> dict:
        return {"track_id": tid, "obs_range": [0, 49], "bboxes": [[tid, 0, 50, 50]] * 50, "asd_scores": [score] * 50}

    shot = {"shot_id": 0, "s0": 0, "s1": 50, "tracks": [_track(0, left_score), _track(1, right_score)]}
    return {"total_frames": 50, "cut_indices": [0], "shots": [shot]}


def test_build_render_jobs_follow_the_dubbed_timing_and_speaker_track(tmp_path: Path) -> None:
    raw = _two_face_clip(2.0, -2.0)
    faces = FaceAssignments({(0, "SPEAKER_00"): 0})
    seg = SpeechSegment(index=0, start=0.4, end=0.8, text="hi", placed_start=0.4, placed_end=1.2, speaker_id="SPEAKER_00")
    jobs, stats = build_render_jobs(raw, [seg], faces, {"SPEAKER_00": tmp_path / "speaker_00_dry.wav"})
    assert [(j["f0"], j["f1"], j["track_id"], j["audio_key"]) for j in jobs] == [(3, 37, 0, "speaker_00_dry.wav")]
    assert stats["routed_spans"] == 1
    # Legacy tracks without landmarks remain backward-compatible (key omitted)
    assert "landmarks" not in jobs[0]
    assert build_render_jobs(raw, [seg], faces, {})[0][0]["audio_key"] == "dubbed_vocals_dry.wav"


def test_resolve_render_jobs_slices_track_landmarks_to_span() -> None:
    lm_shot = [
        [[100.0 + f, 100.0], [160.0 + f, 100.0], [130.0 + f, 140.0], [110.0 + f, 170.0], [150.0 + f, 170.0]]
        for f in range(50)
    ]
    raw = _two_face_clip(2.0, -2.0)
    raw["shots"][0]["tracks"][0]["landmarks"] = lm_shot
    faces = FaceAssignments({(0, "SPEAKER_00"): 0})
    seg = SpeechSegment(index=0, start=0.4, end=0.8, text="hi", placed_start=0.4, placed_end=1.2, speaker_id="SPEAKER_00")
    jobs, _ = build_render_jobs(raw, [seg], faces, {})
    assert len(jobs) == 1
    assert "landmarks" in jobs[0]
    f0, f1 = jobs[0]["f0"], jobs[0]["f1"]
    assert len(jobs[0]["landmarks"]) == f1 - f0
    assert jobs[0]["landmarks"][0] == lm_shot[f0]
    assert jobs[0]["landmarks"][-1] == lm_shot[f1 - 1]


# ----------------------------------------------------------------------
# Speech must not bleed across scene cuts
# ----------------------------------------------------------------------
def _seg(index: int, speaker_id: str, start: float, end: float, **placed: float) -> SpeechSegment:
    return SpeechSegment(index=index, start=start, end=end, text="line", speaker_id=speaker_id, **placed)


def _clip(bounds: list[tuple[int, int]], scores: list[list[float]]) -> dict:
    """Clip with one shot per `bounds` entry and one constant-score face track per `scores[shot]` entry."""
    return {
        "total_frames": bounds[-1][1],
        "cut_indices": [s0 for s0, _ in bounds],
        "shots": [
            {
                "shot_id": sid,
                "s0": s0,
                "s1": s1,
                "tracks": [
                    {
                        "track_id": tid,
                        "obs_range": [0, s1 - s0 - 1],
                        "bboxes": [[tid, 0, 50, 50]] * (s1 - s0),
                        "asd_scores": [score] * (s1 - s0),
                    }
                    for tid, score in enumerate(shot_scores)
                ],
            }
            for sid, ((s0, s1), shot_scores) in enumerate(zip(bounds, scores, strict=True))
        ],
    }


def _turns_by_speaker(segs: list[SpeechSegment], total_frames: int, cuts: list[int]) -> dict[str, list[list[int]]]:
    turns = build_speaker_render_turns(segs, total_frames=total_frames, cut_indices=cuts)
    return {t["speaker_id"]: t["turns"] for t in turns}


def _speakers_by_shot(cands: list[dict]) -> dict[int, set[str]]:
    return {c["shot_id"]: {sp["speaker_id"] for sp in c["active_speakers"]} for c in cands}


@pytest.mark.parametrize("pass_cuts", [True, False])
def test_padding_does_not_bleed_into_the_next_shot(pass_cuts: bool) -> None:
    # SPEAKER_00 stops 0.05s before the cut at frame 50; SPEAKER_01 answers in the reverse angle.
    raw = _clip([(0, 50), (50, 100)], [[2.0], [2.0]])
    segs = [_seg(0, "SPEAKER_00", 0.4, 1.95), _seg(1, "SPEAKER_01", 2.2, 3.6)]
    cuts = raw["cut_indices"] if pass_cuts else ()
    turns = build_speaker_render_turns(segs, total_frames=100, cut_indices=cuts)
    if pass_cuts:
        assert [t["turns"] for t in turns] == [[[3, 50]], [[50, 97]]]
    else:
        assert [t["turns"] for t in turns] == [[[3, 56]], [[48, 97]]]  # unchanged without cuts

    # Either way the candidates reject the bleed, so callers that do not pass cuts are covered too.
    cands = build_shot_routing_candidates(raw, turns)
    assert _speakers_by_shot(cands) == {0: {"SPEAKER_00"}, 1: {"SPEAKER_01"}}
    assigned, ambiguous, _ = classify_shots_by_asd(cands)
    assert assigned == {(0, "SPEAKER_00"): 0, (1, "SPEAKER_01"): 0}
    assert ambiguous == []


def test_padding_clamps_at_a_cut_the_line_touches_exactly() -> None:
    # Ends on the cut (2.0s == frame 50): the last spoken frame is 49. Starts on the cut: no padding before it.
    assert _turns_by_speaker([_seg(0, "A", 1.0, 2.0)], 100, [0, 50]) == {"A": [[18, 50]]}
    assert _turns_by_speaker([_seg(0, "A", 2.0, 3.0)], 100, [0, 50]) == {"A": [[50, 82]]}
    # A line that really plays through the cut stays whole and keeps its padding.
    assert _turns_by_speaker([_seg(0, "A", 1.0, 3.0)], 100, [50, 0]) == {"A": [[18, 82]]}


@pytest.mark.parametrize("pass_cuts", [True, False])
def test_merge_gap_does_not_bridge_a_reverse_angle_shot(pass_cuts: bool) -> None:
    # SPEAKER_00 talks in shots 0 and 2; the 0.8s reverse angle between them belongs to SPEAKER_01.
    raw = _clip([(0, 50), (50, 70), (70, 120)], [[2.0], [2.0], [2.0]])
    segs = [
        _seg(0, "SPEAKER_00", 0.5, 1.9),
        _seg(1, "SPEAKER_01", 2.1, 2.7),
        _seg(2, "SPEAKER_00", 2.9, 4.0),
    ]
    if pass_cuts:
        assert _turns_by_speaker(segs, 120, raw["cut_indices"])["SPEAKER_00"] == [[5, 50], [70, 107]]
    else:
        assert _turns_by_speaker(segs, 120, [])["SPEAKER_00"] == [[5, 107]]

    turns = build_speaker_render_turns(segs, total_frames=120, cut_indices=raw["cut_indices"] if pass_cuts else ())
    cands = build_shot_routing_candidates(raw, turns)
    assert _speakers_by_shot(cands) == {0: {"SPEAKER_00"}, 1: {"SPEAKER_01"}, 2: {"SPEAKER_00"}}
    assert classify_shots_by_asd(cands)[2]["vision_tiebreak_shots"] == 0

    jobs, _ = build_render_jobs(raw, segs, FaceAssignments(classify_shots_by_asd(cands)[0]), {})
    assert [(j["shot_id"], j["speaker_id"]) for j in jobs] == [(0, "SPEAKER_00"), (1, "SPEAKER_01"), (2, "SPEAKER_00")]


def test_merge_gap_still_joins_turns_inside_one_shot() -> None:
    segs = [_seg(0, "A", 0.5, 1.0), _seg(1, "A", 1.8, 2.4)]
    assert _turns_by_speaker(segs, 100, [0, 90]) == {"A": [[5, 67]]}


def test_dub_overrunning_a_cut_does_not_admit_a_speaker_who_was_silent_there() -> None:
    raw = _clip([(0, 50), (50, 100)], [[2.0], [2.0]])
    segs = [
        _seg(0, "SPEAKER_00", 0.4, 1.9, placed_start=0.4, placed_end=2.5),
        _seg(1, "SPEAKER_01", 2.6, 3.6),
    ]
    turns = build_speaker_render_turns(segs, total_frames=100, cut_indices=raw["cut_indices"])
    assert turns[0]["turns"][0][1] > 50  # the dub itself does run past the cut
    cands = build_shot_routing_candidates(raw, turns)
    assert _speakers_by_shot(cands) == {0: {"SPEAKER_00"}, 1: {"SPEAKER_01"}}


def test_source_spans_never_fall_back_to_padded_turns() -> None:
    raw = _clip([(0, 50)], [[2.0]])
    turn = {"speaker_id": "A", "turns": [[0, 40]]}

    def _src_spans(entry: dict) -> list:
        return [sp["src_spans"] for c in build_shot_routing_candidates(raw, [entry]) for sp in c["active_speakers"]]

    assert _src_spans({**turn, "src_turns": [[10, 13]]}) == [[(10, 13)]]  # 3 real frames, not the 40 padded ones
    assert _src_spans({**turn, "src_turns": [[10, 11]]}) == []
    assert _src_spans({**turn, "src_turns": []}) == []
    assert _src_spans(turn) == [[(0, 40)]]  # legacy entry without `src_turns`


def test_crowd_shot_resolves_when_the_previous_speaker_only_bleeds_in() -> None:
    crowd = [-1.0, 0.18, -0.57, 1.85, -0.5, -0.8, 0.09, -0.32]
    raw = _clip([(0, 50), (50, 150)], [[3.0], crowd])
    segs = [_seg(0, "SPEAKER_01", 0.4, 1.96), _seg(1, "SPEAKER_02", 2.1, 5.5)]
    turns = build_speaker_render_turns(segs, total_frames=150)
    assigned, ambiguous, _ = classify_shots_by_asd(build_shot_routing_candidates(raw, turns))
    assert ambiguous == []
    assert assigned == {(0, "SPEAKER_01"): 0, (1, "SPEAKER_02"): 3}


def test_two_real_speakers_on_one_face_still_escalate() -> None:
    raw = _clip([(0, 100)], [[2.0]])
    segs = [_seg(0, "SPEAKER_00", 0.2, 1.6), _seg(1, "SPEAKER_01", 1.8, 3.6)]
    turns = build_speaker_render_turns(segs, total_frames=100, cut_indices=[0])
    _, ambiguous, _ = classify_shots_by_asd(build_shot_routing_candidates(raw, turns))
    assert [c["shot_id"] for c in ambiguous] == [0]


@pytest.mark.parametrize(
    ("tail_frames", "score", "expected", "escalated"),
    [
        (6, 0.0, {(1, "SPEAKER_00"): None}, []),  # unclear flash shot: skipped, not escalated
        (8, 0.0, {(1, "SPEAKER_00"): None}, []),
        (9, 0.0, {}, [1]),  # long enough for a tiebreak
        (6, 2.0, {(1, "SPEAKER_00"): 0}, []),  # clear scores still resolve
    ],
)
def test_short_tail_shot_is_not_escalated(tail_frames: int, score: float, expected: dict, escalated: list) -> None:
    raw = _clip([(0, 50), (50, 50 + tail_frames)], [[2.0], [score]])
    turns = [{"speaker_id": "SPEAKER_00", "turns": [[50, 50 + tail_frames]], "src_turns": [[50, 50 + tail_frames]]}]
    assigned, ambiguous, stats = classify_shots_by_asd(build_shot_routing_candidates(raw, turns))
    assert assigned == expected
    assert [c["shot_id"] for c in ambiguous] == escalated
    assert stats["vision_tiebreak_shots"] == len(escalated)


_CHARADE_TRACKS = Path("/tmp/libredub_e2e_test/work/prepare/raw_tracks.json")
_CHARADE_SCRIPT = Path("/tmp/libredub_blind_e2e_v3/dub_script.vtt")


@pytest.mark.skipif(
    not (_CHARADE_TRACKS.exists() and _CHARADE_SCRIPT.exists()), reason="local Charade run artifacts not available"
)
@pytest.mark.parametrize("pass_cuts", [True, False])
def test_charade_blind_v3_has_no_false_ambiguities(pass_cuts: bool) -> None:
    raw = json.loads(_CHARADE_TRACKS.read_text(encoding="utf-8"))
    for shot in raw["shots"]:
        shot["keyframe_jpg"] = b""  # serialized as text on disk; routing does not read it
    turns = build_speaker_render_turns(
        parse_dub_script_vtt(_CHARADE_SCRIPT).segments,
        total_frames=raw["total_frames"],
        cut_indices=raw["cut_indices"] if pass_cuts else (),
    )
    assigned, ambiguous, stats = classify_shots_by_asd(build_shot_routing_candidates(raw, turns))
    assert stats["vision_tiebreak_shots"] <= 2  # was 10
    assert 6 not in {c["shot_id"] for c in ambiguous}
    assert {k: v for k, v in assigned.items() if k[0] == 6} == {(6, "SPEAKER_02"): 3}
