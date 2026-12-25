"""Stage 4 (CPU) — Decide which on-screen face says which line, before any pixel is rendered.

  `classify_shots_by_asd`: match speakers to face tracks from Stage 1 Light-ASD scores and flag unclear shots.
  `build_render_jobs`:     apply those assignments (plus any agent `face_overrides.json`) to dubbed line timings.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from itertools import combinations
from pathlib import Path
from typing import Sequence

from libredub.config import FPS
from libredub.stage1_prepare.windows import group_segments_by_speaker
from libredub.types import SpeechSegment

DRY_MASTER_KEY = "dubbed_vocals_dry.wav"

# Flash/tail shots below this length (<0.36s at 25 fps) are too short for Light-ASD or a human-readable tiebreak.
MIN_ESCALATION_FRAMES = 9

# A line touching fewer frames than this past a cut (an overrun of up to about 0.2s at 25 fps, as partly covered
# frames count) is a cue timing error, not speech in that shot.
MIN_CUT_CROSSING_FRAMES = 6


def build_render_jobs(
    raw_tracks: dict,
    segments: Sequence[SpeechSegment],
    faces: dict[tuple[int, str], int | None],
    speaker_dry_tracks: dict[str, Path],
) -> tuple[list[dict], dict]:
    """Return `(render_jobs, stats)` for the final line timings; each job names the dry vocal track it follows."""
    total_frames = int(raw_tracks.get("total_frames") or 0)
    cut_indices = raw_tracks["cut_indices"]
    turns = [
        {
            **t,
            "audio_key": speaker_dry_tracks[t["speaker_id"]].name
            if t["speaker_id"] in speaker_dry_tracks
            else DRY_MASTER_KEY,
        }
        for t in build_speaker_render_turns(segments, total_frames=total_frames, cut_indices=cut_indices)
    ]
    return resolve_render_jobs(
        build_shot_routing_candidates(raw_tracks, turns),
        faces,
        total_frames=total_frames,
        cut_indices=cut_indices,
    )


def _merge_turns(turns: Sequence[tuple[int, int]], *, gap_f: int, cuts: Sequence[int]) -> list[list[int]]:
    """Merge turns at most `gap_f` frames apart, never bridging a gap that contains a scene cut (`cuts` sorted)."""
    merged: list[list[int]] = []
    for f0, f1 in sorted(turns):
        if merged and f0 <= merged[-1][1] + gap_f:
            prev_end = merged[-1][1]
            next_cut = bisect_left(cuts, prev_end)
            crosses_cut = f0 >= prev_end and next_cut < len(cuts) and cuts[next_cut] <= f0
            if not crosses_cut:
                merged[-1][1] = max(prev_end, f1)
                continue
        merged.append([f0, f1])
    return merged


def build_speaker_render_turns(
    segments: Sequence[SpeechSegment],
    *,
    total_frames: int,
    pad_s: float = 0.28,
    merge_gap_s: float = 1.00,
    cut_indices: Sequence[int] = (),
) -> list[dict]:
    """Build per-speaker active frame turns (`union(raw, placed)`) + unpadded `src_turns` for ASD routing.

    Every speaker gets:
      - `turns`: padded `union(raw, placed)` frame spans for TBDub lip-sync rendering
      - `src_turns`: unpadded original `[seg.start, seg.end]` source speech spans so Light-ASD
        evaluates strictly over original spoken frames (never padded silent tails).

    With `cut_indices` (first frame of each shot), padding stops at the cuts around the speech itself and
    gaps containing a cut are never bridged, so a turn only enters a shot the line really plays over.
    """
    grouped = group_segments_by_speaker(segments)
    gap_frames = int(round(merge_gap_s * FPS))
    src_gap_frames = max(2, int(round(0.20 * FPS)))
    payloads: list[dict] = []

    for spk_id, spk_segs in grouped.items():
        raw_turns: list[tuple[int, int]] = []
        src_raw_turns: list[tuple[int, int]] = []
        for seg in spk_segs:
            raw_s, raw_e = float(seg.start), float(seg.end)
            sf0 = max(0, int(math.floor(raw_s * FPS)))
            sf1 = min(total_frames, int(math.ceil(raw_e * FPS)))
            if sf1 > sf0:
                src_raw_turns.append((sf0, sf1))
            if seg.placed_start is not None and seg.placed_end is not None:
                # Visual safety net: union(raw, placed) feeds silence on early-finish tails
                # so TBDub closes the speaker's mouth cleanly instead of exposing source speech.
                s_sec = min(raw_s, float(seg.placed_start))
                e_sec = max(raw_e, float(seg.placed_end))
            else:
                s_sec, e_sec = raw_s, raw_e
            f0 = max(0, int(math.floor((s_sec - pad_s) * FPS)))
            f1 = min(total_frames, int(math.ceil((e_sec + pad_s) * FPS)))
            # First/last frames of the unpadded line; the epsilon keeps a line ending exactly on a cut before it.
            first_f = int(math.floor(s_sec * FPS + 1e-6))
            last_f = max(first_f, int(math.ceil(e_sec * FPS - 1e-6)) - 1)
            prev_cut, next_cut = bisect_right(cut_indices, first_f) - 1, bisect_right(cut_indices, last_f)
            if prev_cut >= 0:
                f0 = max(f0, cut_indices[prev_cut])
            if next_cut < len(cut_indices):
                f1 = min(f1, cut_indices[next_cut])
            if f1 > f0:
                raw_turns.append((f0, f1))

        if not raw_turns:
            continue

        merged = _merge_turns(raw_turns, gap_f=gap_frames, cuts=cut_indices)
        merged_src = _merge_turns(src_raw_turns, gap_f=src_gap_frames, cuts=cut_indices)
        payloads.append({"speaker_id": spk_id, "turns": merged, "src_turns": merged_src or merged})
    return payloads


def _merge_frame_spans(
    ivs: Sequence[tuple[int, int]],
    *,
    gap_f: int,
) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for a, b in sorted(ivs):
        if out and a <= out[-1][1] + gap_f:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(x[0], x[1]) for x in out if x[1] - x[0] >= 4]


def build_shot_routing_candidates(
    raw_tracks: dict,
    speaker_turns: Sequence[dict],
) -> list[dict]:
    """Pair each tracked shot with the `build_speaker_render_turns` entries that overlap it.

    A speaker joins a shot only if they really spoke in it (`>= 2` source frames of `src_turns`).
    Padding, bridging, dub timing or the short end of a line (under `MIN_CUT_CROSSING_FRAMES`) that merely spills
    over a cut would score Light-ASD on someone else's lips.
    """
    shots = raw_tracks.get("shots") or []

    candidates: list[dict] = []

    for shot in shots:
        shot_id = int(shot["shot_id"])
        s0, s1 = int(shot["s0"]), int(shot["s1"])
        tracks = shot.get("tracks") or []
        if s1 <= s0:
            continue

        active_speakers: list[dict] = []
        for sj in speaker_turns:
            clipped = [(max(s0, f0), min(s1, f1)) for f0, f1 in sj["turns"]]
            spans = [(a, b) for a, b in clipped if b - a >= 4]
            if spans:
                src_ivs: list[tuple[int, int]] = []
                for st in sj["src_turns"]:
                    sa = max(s0, int(st[0]))
                    sb = min(s1, int(st[1]))
                    n = sb - sa
                    spills_over_cut = n < min(MIN_CUT_CROSSING_FRAMES, s1 - s0) and 2 * n < int(st[1]) - int(st[0])
                    if n >= 2 and not spills_over_cut:
                        src_ivs.append((sa, sb))
                if not src_ivs:
                    continue
                # `_merge_frame_spans` drops spans under 4 frames: keep the real ones rather than padded frames.
                merged_src = _merge_frame_spans(src_ivs, gap_f=6) or src_ivs
                active_speakers.append(
                    {
                        "speaker_id": str(sj["speaker_id"]),
                        "audio_key": sj.get("audio_key"),
                        "spans": spans,
                        "src_spans": merged_src,
                        "total_f": sum(b - a for a, b in spans),
                    }
                )

        if not active_speakers or not tracks:
            continue

        active_speakers.sort(key=lambda d: d["total_f"], reverse=True)
        candidates.append(
            {
                "shot_id": shot_id,
                "s0": s0,
                "s1": s1,
                "time_range": f"{s0 / FPS:.1f}s-{s1 / FPS:.1f}s",
                "keyframe_jpg": bytes(shot.get("keyframe_jpg") or b""),
                "num_faces": len(tracks),
                "total_speech_f": sum(d["total_f"] for d in active_speakers),
                "active_speakers": active_speakers,
                "tracks": tracks,
            }
        )
    return candidates


def _spans_overlap_frames(
    spans_a: Sequence[tuple[int, int]],
    spans_b: Sequence[tuple[int, int]],
) -> int:
    total = 0
    for a0, a1 in spans_a:
        for b0, b1 in spans_b:
            lo = max(int(a0), int(b0))
            hi = min(int(a1), int(b1))
            if hi > lo:
                total += hi - lo
    return total


def score_track_asd_for_speaker(
    track: dict,
    src_spans: Sequence[tuple[int, int]],
    s0: int,
    *,
    min_overlap_frames: int = 3,
) -> float:
    """Compute a track's audio-visual Light-ASD score strictly over a speaker's original `src_spans`.

    Returns `0.5 * mean + 0.5 * p75` across observed frames overlapping `src_spans`, or `-4.0` if the
    track was not present for at least `min_overlap_frames` of that speech.
    """
    asd_scores = track["asd_scores"]
    obs_lo, obs_hi = track["obs_range"]
    vals: list[float] = []
    for a_abs, b_abs in src_spans:
        ra = max(obs_lo, int(a_abs) - int(s0))
        rb = min(obs_hi + 1, int(b_abs) - int(s0))
        if rb > ra:
            for k in range(ra, rb):
                vals.append(float(asd_scores[k]))

    if len(vals) < min_overlap_frames:
        return -4.0

    vals.sort()
    mean_v = sum(vals) / float(len(vals))
    p75_idx = min(len(vals) - 1, int(round(0.75 * (len(vals) - 1))))
    p75_v = vals[p75_idx]
    return round(0.5 * mean_v + 0.5 * p75_v, 3)


def classify_shots_by_asd(
    candidates: Sequence[dict],
    *,
    asd_active_thresh: float = 0.15,
    asd_silent_thresh: float = -0.40,
    clear_margin: float = 0.60,
    crosstalk_min_frames: int = 6,
) -> tuple[dict[tuple[int, str], int | None], list[dict], dict]:
    """Resolve unambiguous `(shot_id, speaker_id) -> track_id | None` directly from Light-ASD scores.

    3-band principled decision rule per shot:
      - `score >= asd_active_thresh` and leads any runner-up by `>= clear_margin` -> direct track match.
      - `top_score <= asd_silent_thresh` -> nobody on screen is speaking (cutaway / B-roll / off-screen) -> skip (`None`).
      - Gray zone (`asd_silent_thresh < top_score < asd_active_thresh`), close multi-face tie, track
        collision between two speakers, missing `asd_scores` (older jobs), or genuine simultaneous crosstalk
        (`>=2` speakers overlapping by `>= crosstalk_min_frames` with `>=2` active faces) -> escalate
        ONLY that shot to `ambiguous_candidates` for the calling agent's `face_overrides.json`.
      - Shots under `MIN_ESCALATION_FRAMES` never escalate: what Light-ASD cannot settle is skipped (`None`).
    """
    asd_assignments: dict[tuple[int, str], int | None] = {}
    ambiguous_candidates: list[dict] = []
    asd_rendered = 0
    asd_skipped = 0

    def _escalate_or_skip(c: dict) -> None:
        nonlocal asd_skipped
        if int(c["s1"]) - int(c["s0"]) >= MIN_ESCALATION_FRAMES:
            ambiguous_candidates.append(c)
            return
        for sp in c["active_speakers"]:
            asd_assignments[(int(c["shot_id"]), str(sp["speaker_id"]))] = None
            asd_skipped += 1

    for c in candidates:
        sid = int(c["shot_id"])
        s0 = int(c["s0"])
        tracks = c["tracks"]
        active_spks = c["active_speakers"]

        # Only a raw_tracks.json saved by an older version can lack scores: leave the shot to the calling agent.
        if any(not tr.get("asd_scores") for tr in tracks):
            _escalate_or_skip(c)
            continue

        # Compute (speaker_id, track_id) -> ASD score over each speaker's original source speech spans
        spk_scores: dict[str, list[tuple[int, float]]] = {}
        for sp in active_spks:
            spk = str(sp["speaker_id"])
            src_spans = sp["src_spans"]
            ranked = [(tid, score_track_asd_for_speaker(tr, src_spans, s0)) for tid, tr in enumerate(tracks)]
            ranked.sort(key=lambda kv: kv[1], reverse=True)
            spk_scores[spk] = ranked

        # Simultaneous crosstalk is only ambiguous if >=2 tracks actually show lip activity during the shot
        active_tids = {tid for ranked in spk_scores.values() for tid, sc in ranked if sc >= asd_silent_thresh}
        if len(active_tids) >= 2 and any(
            _spans_overlap_frames(a["src_spans"], b["src_spans"]) >= crosstalk_min_frames
            for a, b in combinations(active_spks, 2)
        ):
            _escalate_or_skip(c)
            continue

        shot_tentative: dict[tuple[int, str], int | None] = {}
        claimed_tids: set[int] = set()
        shot_ambiguous = False

        for sp in active_spks:
            spk = str(sp["speaker_id"])
            ranked = spk_scores[spk]
            top_tid, top_sc = ranked[0]
            second_sc = ranked[1][1] if len(ranked) >= 2 else -4.0

            if top_sc <= asd_silent_thresh:
                shot_tentative[(sid, spk)] = None
            elif top_sc >= asd_active_thresh:
                # Clearly active! Accept if only 1 track is active or top beats runner-up by clear_margin
                if second_sc <= asd_silent_thresh or (top_sc - second_sc) >= clear_margin:
                    if top_tid in claimed_tids:
                        shot_ambiguous = True
                        break
                    claimed_tids.add(top_tid)
                    shot_tentative[(sid, spk)] = top_tid
                else:
                    shot_ambiguous = True
                    break
            else:
                # Narrow gray zone (asd_silent_thresh < top_sc < asd_active_thresh) -> left for `face_overrides.json`
                shot_ambiguous = True
                break

        if shot_ambiguous:
            _escalate_or_skip(c)
        else:
            for k, v in shot_tentative.items():
                asd_assignments[k] = v
                if v is None:
                    asd_skipped += 1
                else:
                    asd_rendered += 1

    stats = {
        "asd_resolved_shots": len(candidates) - len(ambiguous_candidates),
        "asd_rendered_pairs": asd_rendered,
        "asd_skipped_pairs": asd_skipped,
        "vision_tiebreak_shots": len(ambiguous_candidates),
    }
    return asd_assignments, ambiguous_candidates, stats


def resolve_render_jobs(
    candidates: Sequence[dict],
    assignments: dict[tuple[int, str], int | None],
    *,
    total_frames: int,
    cut_indices: Sequence[int] = (),
) -> tuple[list[dict], dict]:
    """Turn the `(shot_id, speaker_id) -> track | None` assignments (Light-ASD + `face_overrides.json`) into render jobs.

    Pairs nobody assigned (e.g. an ambiguous shot without an override) render only when the shot has a single face.
    """
    cut_set = {int(c) for c in cut_indices}
    n_frames = int(total_frames)
    render_jobs: list[dict] = []
    rendered = skipped = unassigned = 0

    for c in candidates:
        sid, s0 = int(c["shot_id"]), int(c["s0"])
        tracks = c["tracks"]
        for sp in c["active_speakers"]:
            key = (sid, sp["speaker_id"])
            if key in assignments:
                tid = assignments[key]
            else:
                unassigned += 1
                tid = 0 if len(tracks) == 1 else None
            if tid is None or not 0 <= int(tid) < len(tracks):
                skipped += 1
                continue
            rendered += 1

            track = tracks[int(tid)]
            boxes = track["bboxes"]
            landmarks = track.get("landmarks")
            obs_first, obs_last = track["obs_range"]
            obs_lo, obs_hi = max(0, obs_first - 6), min(len(boxes), obs_last + 7)
            for u_abs, v_abs in sp["spans"]:
                ru, rv = max(obs_lo, u_abs - s0), min(obs_hi, v_abs - s0)
                if rv - ru < 4:
                    continue
                f0, f1 = s0 + ru, s0 + rv
                job = {
                    "shot_id": sid,
                    "track_id": int(tid),
                    "speaker_id": sp["speaker_id"],
                    "audio_key": sp["audio_key"],
                    "f0": int(f0),
                    "f1": int(f1),
                    "bboxes": boxes[ru:rv],
                    "fade_start": f0 > 0 and f0 not in cut_set,
                    "fade_end": f1 < n_frames and f1 not in cut_set,
                }
                if isinstance(landmarks, list) and len(landmarks) >= rv:
                    job["landmarks"] = landmarks[ru:rv]
                render_jobs.append(job)

    render_jobs.sort(key=lambda r: (r["f0"], r["f1"], str(r["speaker_id"])))
    return render_jobs, {
        "rendered_pairs": rendered,
        "skipped_pairs": skipped,
        "unassigned_pairs": unassigned,
        "routed_spans": len(render_jobs),
    }
