"""Stage 4 behavioral tests — ASD-first routing, union(raw, placed) mouth-leak guard & render jobs."""

from __future__ import annotations

from pathlib import Path

import pytest

from libredub.stage4_lipsync.routing import (
    build_render_jobs,
    build_shot_routing_candidates,
    build_speaker_render_turns,
    classify_shots_by_asd,
    resolve_render_jobs,
)
from libredub.types import SpeechSegment


def test_build_speaker_render_turns_uses_union_of_raw_and_placed() -> None:
    # Early-finish dub: original spoke 1.0–4.0s, dubbed finished at 2.5s -> render must cover up to 4.0s+pad
    segs = [_seg(0, "SPEAKER_00", 1.0, 4.0, placed_start=1.0, placed_end=2.5)]
    turns = build_speaker_render_turns(segs, total_frames=200, pad_s=0.2)
    assert len(turns) == 1
    f0, f1 = turns[0]["turns"][0]
    assert f0 <= 25
    assert f1 >= 100  # covers full original 4.0s tail so source lip motion cannot leak
    # Unpadded src_turns stays strictly [25, 100]
    assert turns[0]["src_turns"][0] == [25, 100]


def test_asd_first_routing_resolves_clear_speaker_and_flags_ambiguous_shot() -> None:
    raw_tracks = _clip([(0, 50), (50, 100)], [[2.2, -1.8], [0.1, 0.05]])
    turns = [
        {"speaker_id": "SPEAKER_00", "audio_key": "spk0.wav", "turns": [[0, 48]], "src_turns": [[0, 48]]},
        {"speaker_id": "SPEAKER_01", "audio_key": "spk1.wav", "turns": [[52, 98]], "src_turns": [[52, 98]]},
    ]
    cands = build_shot_routing_candidates(raw_tracks, turns)
    asd_map, ambiguous, _stats = classify_shots_by_asd(cands)
    assert asd_map[(0, "SPEAKER_00")] == 0
    assert any(c["shot_id"] == 1 for c in ambiguous)

    # Combine ASD + Vision tiebreak -> exact render jobs
    merged_map = {**asd_map, (1, "SPEAKER_01"): 1}
    jobs, _ = resolve_render_jobs(cands, merged_map, total_frames=100, cut_indices=[0, 50])
    routed = [(j["f0"], j["f1"], j["audio_key"], j["bboxes"][0][0]) for j in jobs]
    assert routed == [(0, 48, "spk0.wav", 0), (52, 98, "spk1.wav", 1)]


def test_unassigned_pairs_render_only_when_the_shot_has_one_face() -> None:
    def _shot(sid: int, n_tracks: int) -> dict:
        s0 = sid * 50
        return {
            "shot_id": sid,
            "s0": s0,
            "s1": s0 + 50,
            "tracks": [{"track_id": t, "obs_range": [0, 49], "bboxes": [[0, 0, 50, 50]] * 50} for t in range(n_tracks)],
            "active_speakers": [
                {"speaker_id": "SPEAKER_00", "audio_key": "a.wav", "spans": [(s0 + 5, s0 + 45)], "total_f": 40}
            ],
        }

    shots = [_shot(0, 1), _shot(1, 2), _shot(2, 1)]
    jobs, stats = resolve_render_jobs(shots, {(2, "SPEAKER_00"): None}, total_frames=150)
    assert [(j["shot_id"], j["track_id"]) for j in jobs] == [(0, 0)]
    assert stats == {"rendered_pairs": 1, "skipped_pairs": 2, "unassigned_pairs": 2, "routed_spans": 1}


def test_build_render_jobs_follow_the_dubbed_timing_and_speaker_track(tmp_path: Path) -> None:
    raw = _clip([(0, 50)], [[2.0, -2.0]])
    faces = {(0, "SPEAKER_00"): 0}
    seg = _seg(0, "SPEAKER_00", 0.4, 0.8, placed_start=0.4, placed_end=1.2)
    jobs, _ = build_render_jobs(raw, [seg], faces, {"SPEAKER_00": tmp_path / "speaker_00_dry.wav"})
    assert [(j["f0"], j["f1"], j["track_id"], j["audio_key"]) for j in jobs] == [(3, 37, 0, "speaker_00_dry.wav")]
    assert jobs[0]["bboxes"] == [[0, 0, 50, 50]] * 34
    assert jobs[0]["fade_start"] and jobs[0]["fade_end"]
    # Tracks without landmarks omit the key
    assert "landmarks" not in jobs[0]
    assert build_render_jobs(raw, [seg], faces, {})[0][0]["audio_key"] == "dubbed_vocals_dry.wav"


def test_resolve_render_jobs_slices_track_landmarks_to_span() -> None:
    lm_shot = [
        [[100.0 + f, 100.0], [160.0 + f, 100.0], [130.0 + f, 140.0], [110.0 + f, 170.0], [150.0 + f, 170.0]]
        for f in range(50)
    ]
    raw = _clip([(0, 50)], [[2.0, -2.0]])
    raw["shots"][0]["tracks"][0]["landmarks"] = lm_shot
    faces = {(0, "SPEAKER_00"): 0}
    seg = _seg(0, "SPEAKER_00", 0.4, 0.8, placed_start=0.4, placed_end=1.2)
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


def test_padding_does_not_bleed_into_the_next_shot() -> None:
    # SPEAKER_00 stops 0.05s before the cut at frame 50; SPEAKER_01 answers in the reverse angle.
    raw = _clip([(0, 50), (50, 100)], [[2.0], [2.0]])
    segs = [_seg(0, "SPEAKER_00", 0.4, 1.95), _seg(1, "SPEAKER_01", 2.2, 3.6)]
    turns = build_speaker_render_turns(segs, total_frames=100, cut_indices=raw["cut_indices"])
    assert [t["turns"] for t in turns] == [[[3, 50]], [[50, 97]]]

    cands = build_shot_routing_candidates(raw, turns)
    assert _speakers_by_shot(cands) == {0: {"SPEAKER_00"}, 1: {"SPEAKER_01"}}
    assigned, ambiguous, _ = classify_shots_by_asd(cands)
    assert assigned == {(0, "SPEAKER_00"): 0, (1, "SPEAKER_01"): 0}
    assert ambiguous == []


def test_padding_clamps_at_a_cut_the_line_touches_exactly() -> None:
    # Ends on the cut (2.2s == frame 55): the last spoken frame is 54. Starts on the cut (1.16s == frame 29): no
    # padding before it. In floats 2.2 * 25 > 55 and 1.16 * 25 < 29, so both need the epsilon.
    assert _turns_by_speaker([_seg(0, "A", 1.0, 2.2)], 100, [0, 55]) == {"A": [[18, 55]]}
    assert _turns_by_speaker([_seg(0, "A", 1.16, 3.0)], 100, [0, 29]) == {"A": [[29, 82]]}
    # A line that really plays through the cut stays whole and keeps its padding.
    assert _turns_by_speaker([_seg(0, "A", 1.0, 3.0)], 100, [0, 50]) == {"A": [[18, 82]]}


def test_merge_gap_does_not_bridge_a_reverse_angle_shot() -> None:
    # SPEAKER_00 talks in shots 0 and 2; the 0.8s reverse angle between them belongs to SPEAKER_01.
    raw = _clip([(0, 50), (50, 70), (70, 120)], [[2.0], [2.0], [2.0]])
    segs = [
        _seg(0, "SPEAKER_00", 0.5, 1.9),
        _seg(1, "SPEAKER_01", 2.1, 2.7),
        _seg(2, "SPEAKER_00", 2.9, 4.0),
    ]
    assert _turns_by_speaker(segs, 120, raw["cut_indices"])["SPEAKER_00"] == [[5, 50], [70, 107]]

    turns = build_speaker_render_turns(segs, total_frames=120, cut_indices=raw["cut_indices"])
    cands = build_shot_routing_candidates(raw, turns)
    assert _speakers_by_shot(cands) == {0: {"SPEAKER_00"}, 1: {"SPEAKER_01"}, 2: {"SPEAKER_00"}}
    assert classify_shots_by_asd(cands)[2]["vision_tiebreak_shots"] == 0

    jobs, _ = build_render_jobs(raw, segs, classify_shots_by_asd(cands)[0], {})
    assert [(j["shot_id"], j["speaker_id"]) for j in jobs] == [(0, "SPEAKER_00"), (1, "SPEAKER_01"), (2, "SPEAKER_00")]


def test_merge_gap_still_joins_turns_inside_one_shot() -> None:
    segs = [_seg(0, "A", 0.5, 1.0), _seg(1, "A", 1.8, 2.4)]
    assert _turns_by_speaker(segs, 100, [0, 90]) == {"A": [[5, 67]]}
    # The source spans stay apart: they only merge across gaps of up to 5 frames.
    turns = build_speaker_render_turns(segs, total_frames=100, cut_indices=[0, 90])
    assert turns[0]["src_turns"] == [[12, 25], [45, 60]]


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


@pytest.mark.parametrize(
    ("lines", "expected"),
    [
        ([("A", 0.4, 2.12)], {0: {"A"}}),  # ends 3 frames after the cut
        ([("A", 0.4, 2.12), ("B", 2.3, 3.6)], {0: {"A"}, 1: {"B"}}),
        ([("A", 0.4, 1.6), ("B", 1.88, 3.6)], {0: {"A"}, 1: {"B"}}),  # starts 3 frames before the cut
        ([("A", 0.4, 2.24)], {0: {"A"}, 1: {"A"}}),  # 6 frames are speech, not a timing error
        ([("A", 1.9, 2.12)], {0: {"A"}, 1: {"A"}}),  # most of this short line is in the second shot
    ],
)
def test_cue_slightly_overrunning_a_cut_stays_in_its_shot(lines: list, expected: dict) -> None:
    raw = _clip([(0, 50), (50, 100)], [[2.0], [2.0]])
    segs = [_seg(i, *line) for i, line in enumerate(lines)]
    cands = build_shot_routing_candidates(raw, build_speaker_render_turns(segs, total_frames=100, cut_indices=[0, 50]))
    assert _speakers_by_shot(cands) == expected
    assert classify_shots_by_asd(cands)[1] == []


def test_source_spans_never_fall_back_to_padded_turns() -> None:
    raw = _clip([(0, 50)], [[2.0]])
    turn = {"speaker_id": "A", "turns": [[0, 40]]}

    def _src_spans(entry: dict) -> list:
        return [sp["src_spans"] for c in build_shot_routing_candidates(raw, [entry]) for sp in c["active_speakers"]]

    assert _src_spans({**turn, "src_turns": [[10, 13]]}) == [[(10, 13)]]  # 3 real frames, not the 40 padded ones
    assert _src_spans({**turn, "src_turns": [[10, 11]]}) == []
    assert _src_spans({**turn, "src_turns": []}) == []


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
        (8, 0.0, {(1, "SPEAKER_00"): None}, []),  # unclear flash shot: skipped, not escalated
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
