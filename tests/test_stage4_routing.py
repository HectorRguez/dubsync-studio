"""Stage 4 behavioral tests — ASD-first routing, union(raw, placed) mouth-leak guard & render jobs."""

from __future__ import annotations

from pathlib import Path

import pytest

from libredub.config import Settings
from libredub.stage4_lipsync import vision_tiebreak
from libredub.stage4_lipsync.routing import (
    FaceAssignments,
    assign_faces,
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


def _assign(raw_tracks: dict, tmp_path: Path) -> FaceAssignments:
    return assign_faces(
        raw_tracks,
        [SpeechSegment(index=0, start=0.2, end=1.8, text="hi", translated_text="hola", speaker_id="SPEAKER_00")],
        speaker_visuals={"SPEAKER_00": "Red jacket"},
        speaker_casting={},
        contact_sheet_path=tmp_path / "contact_sheet.jpg",
        settings=Settings(google_cloud_project="p"),
        log=lambda _m: None,
    )


def test_assign_faces_calls_vision_only_for_unclear_shots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    vision_calls: list[list[int]] = []

    def _vision(_sheet: bytes, shots: list[dict], **_kw: object) -> tuple[dict, float]:
        vision_calls.append([s["shot_id"] for s in shots])
        return {(0, "SPEAKER_00"): 1}, 0.003

    monkeypatch.setattr(vision_tiebreak, "build_contact_sheet_ffmpeg", lambda *_a, **_k: b"JPEG")
    monkeypatch.setattr(vision_tiebreak, "assign_shots_with_hydrogen", _vision)

    clear = _assign(_two_face_clip(2.0, -2.0), tmp_path)
    assert clear.tracks == {(0, "SPEAKER_00"): 0} and clear.cost_usd == 0.0
    assert vision_calls == [] and not (tmp_path / "contact_sheet.jpg").exists()

    unclear = _assign(_two_face_clip(0.10, 0.05), tmp_path)
    assert unclear.tracks == {(0, "SPEAKER_00"): 1} and unclear.cost_usd == 0.003
    assert vision_calls == [[0]] and (tmp_path / "contact_sheet.jpg").read_bytes() == b"JPEG"


def test_build_render_jobs_follow_the_dubbed_timing_and_speaker_track(tmp_path: Path) -> None:
    raw = _two_face_clip(2.0, -2.0)
    faces = FaceAssignments({(0, "SPEAKER_00"): 0})
    seg = SpeechSegment(index=0, start=0.4, end=0.8, text="hi", placed_start=0.4, placed_end=1.2, speaker_id="SPEAKER_00")
    jobs, stats = build_render_jobs(raw, [seg], faces, {"SPEAKER_00": tmp_path / "speaker_00_dry.wav"})
    assert [(j["f0"], j["f1"], j["track_id"], j["audio_key"]) for j in jobs] == [(3, 37, 0, "speaker_00_dry.wav")]
    assert stats["routed_spans"] == 1
    assert build_render_jobs(raw, [seg], faces, {})[0][0]["audio_key"] == "dubbed_vocals_dry.wav"
