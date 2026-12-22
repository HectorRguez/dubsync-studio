"""Stage 4 (CPU) — Decide which on-screen face says which line, before any pixel is rendered.

  `assign_faces`:      match speakers to face tracks from the Stage 1 Light-ASD scores. Only unclear shots cost
                       one Hydrogen Vision call. Needs the source timing only, so it runs behind Stage 3.
  `build_render_jobs`: apply those assignments to the final dubbed line timings.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from libredub.config import FPS, Settings
from libredub.stage1_prepare.windows import group_segments_by_speaker
from libredub.stage4_lipsync.vision_tiebreak import break_ties_with_vision
from libredub.types import SpeechSegment

DRY_MASTER_KEY = "dubbed_vocals_dry.wav"


@dataclass(frozen=True)
class FaceAssignments:
    """`(shot_id, speaker_id) -> face track`, or `None` when the speaker is not on screen."""

    tracks: dict[tuple[int, str], int | None] = field(default_factory=dict)
    stats: dict[str, int] = field(default_factory=dict)
    cost_usd: float = 0.0


def assign_faces(
    raw_tracks: dict,
    segments: Sequence[SpeechSegment],
    *,
    speaker_visuals: dict[str, str],
    speaker_casting: dict[str, str],
    contact_sheet_path: Path,
    settings: Settings,
    log: Callable[[str], None],
) -> FaceAssignments:
    """Match every speaker to a face per shot: Light-ASD first, Hydrogen Vision only for the unclear shots."""
    turns = build_speaker_render_turns(segments, total_frames=int(raw_tracks.get("total_frames") or 0), fps=FPS)
    clear, unclear, stats = classify_shots_by_asd(build_shot_routing_candidates(raw_tracks, turns, fps=FPS))
    if not unclear:
        return FaceAssignments(clear, stats)
    from_vision, usd = break_ties_with_vision(
        unclear,
        speaker_visuals=speaker_visuals,
        speaker_casting=speaker_casting,
        contact_sheet_path=contact_sheet_path,
        settings=settings,
        log=log,
    )
    return FaceAssignments({**clear, **from_vision}, stats, usd)


def build_render_jobs(
    raw_tracks: dict,
    segments: Sequence[SpeechSegment],
    faces: FaceAssignments,
    speaker_dry_tracks: dict[str, Path],
) -> tuple[list[dict], dict]:
    """Return `(render_jobs, stats)` for the final line timings; each job names the dry vocal track it follows."""
    total_frames = int(raw_tracks.get("total_frames") or 0)
    turns = [
        {
            **t,
            "audio_key": speaker_dry_tracks[t["speaker_id"]].name
            if t["speaker_id"] in speaker_dry_tracks
            else DRY_MASTER_KEY,
        }
        for t in build_speaker_render_turns(segments, total_frames=total_frames, fps=FPS)
    ]
    return resolve_render_jobs(
        build_shot_routing_candidates(raw_tracks, turns, fps=FPS),
        faces.tracks,
        total_frames=total_frames,
        cut_indices=raw_tracks.get("cut_indices") or raw_tracks.get("cuts") or [],
    )


# ----------------------------------------------------------------------
# Who speaks in which shot
# ----------------------------------------------------------------------
def build_speaker_render_turns(
    segments: Sequence[SpeechSegment],
    *,
    total_frames: int,
    fps: float = 25.0,
    pad_s: float = 0.28,
    merge_gap_s: float = 1.00,
) -> list[dict]:
    """Build per-speaker active frame turns (`union(raw, placed)`) + unpadded `src_turns` for ASD routing.

    Every speaker gets:
      - `turns`: padded `union(raw, placed)` frame spans for TBDub lip-sync rendering
      - `src_turns`: unpadded original `[seg.start, seg.end]` source speech spans so Light-ASD
        evaluates strictly over original spoken frames (never padded silent tails).
    """
    if total_frames <= 0 or not segments:
        return []

    grouped = group_segments_by_speaker(segments)
    gap_frames = int(round(merge_gap_s * fps))
    src_gap_frames = max(2, int(round(0.20 * fps)))
    payloads: list[dict] = []

    for spk_id, spk_segs in grouped.items():
        raw_turns: list[tuple[int, int]] = []
        src_raw_turns: list[tuple[int, int]] = []
        for seg in spk_segs:
            raw_s, raw_e = float(seg.start), float(seg.end)
            if raw_e > raw_s:
                sf0 = max(0, int(math.floor(raw_s * fps)))
                sf1 = min(total_frames, int(math.ceil(raw_e * fps)))
                if sf1 > sf0:
                    src_raw_turns.append((sf0, sf1))
            if seg.placed_start is not None and seg.placed_end is not None:
                # Visual safety net: union(raw, placed) feeds silence on early-finish tails
                # so TBDub closes the speaker's mouth cleanly instead of exposing source speech.
                s_sec = min(raw_s, float(seg.placed_start))
                e_sec = max(raw_e, float(seg.placed_end))
            else:
                s_sec, e_sec = raw_s, raw_e
            if e_sec <= s_sec:
                continue
            f0 = max(0, int(math.floor((s_sec - pad_s) * fps)))
            f1 = min(total_frames, int(math.ceil((e_sec + pad_s) * fps)))
            if f1 > f0:
                raw_turns.append((f0, f1))

        if not raw_turns:
            continue

        merged: list[list[int]] = []
        for f0, f1 in sorted(raw_turns):
            if merged and f0 <= merged[-1][1] + gap_frames:
                merged[-1][1] = max(merged[-1][1], f1)
            else:
                merged.append([f0, f1])

        merged_src: list[list[int]] = []
        for sf0, sf1 in sorted(src_raw_turns):
            if merged_src and sf0 <= merged_src[-1][1] + src_gap_frames:
                merged_src[-1][1] = max(merged_src[-1][1], sf1)
            else:
                merged_src.append([sf0, sf1])

        payloads.append({"speaker_id": spk_id, "turns": merged, "src_turns": merged_src or merged})
    return payloads


def _merge_frame_spans(
    ivs: Sequence[tuple[int, int]],
    *,
    n_frames: int,
    gap_f: int = 25,
) -> list[tuple[int, int]]:
    if not ivs:
        return []
    ordered = sorted((max(0, int(a)), min(n_frames, int(b))) for a, b in ivs if int(b) > int(a))
    out: list[list[int]] = []
    for a, b in ordered:
        if out and a <= out[-1][1] + gap_f:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(x[0], x[1]) for x in out if x[1] - x[0] >= 4]


def build_shot_routing_candidates(
    raw_tracks: dict,
    speaker_turns: Sequence[dict],
    *,
    fps: float = 25.0,
) -> list[dict]:
    """Pair tracked face shots with overlapping speaker turns (zero spatial/seat_x heuristics).

    Each `speaker_turns` entry has:
      `{"speaker_id": str, "audio_key": str, "turns": [[f0, f1, ...], ...]}`
    """
    n_frames = int(raw_tracks["total_frames"])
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
            ivs: list[tuple[int, int]] = []
            for t in sj.get("turns") or []:
                a = max(s0, int(t[0]))
                b = min(s1, int(t[1]))
                if b - a >= 2:
                    ivs.append((a, b))
            merged = _merge_frame_spans(ivs, n_frames=n_frames, gap_f=25)
            if merged:
                src_ivs: list[tuple[int, int]] = []
                for st in sj.get("src_turns") or sj.get("turns") or []:
                    sa = max(s0, int(st[0]))
                    sb = min(s1, int(st[1]))
                    if sb - sa >= 2:
                        src_ivs.append((sa, sb))
                merged_src = _merge_frame_spans(src_ivs, n_frames=n_frames, gap_f=6) or merged
                active_speakers.append(
                    {
                        "speaker_id": str(sj["speaker_id"]),
                        "audio_key": str(sj.get("audio_key") or f"spk_{sj['speaker_id']}.wav"),
                        "spans": merged,
                        "src_spans": merged_src,
                        "total_f": sum(b - a for a, b in merged),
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
                "time_range": f"{s0 / fps:.1f}s-{s1 / fps:.1f}s",
                "keyframe_idx": int(shot.get("keyframe_idx", (s0 + s1) // 2)),
                "keyframe_jpg": bytes(shot.get("keyframe_jpg") or b""),
                "num_faces": len(tracks),
                "total_speech_f": sum(d["total_f"] for d in active_speakers),
                "active_speakers": active_speakers,
                "tracks": tracks,
            }
        )
    return candidates


# ----------------------------------------------------------------------
# Light-ASD decisions
# ----------------------------------------------------------------------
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
) -> float | None:
    """Compute a track's audio-visual Light-ASD score strictly over a speaker's original `src_spans`.

    Returns `0.5 * mean + 0.5 * p75` across observed frames overlapping `src_spans`, `-4.0` if the
    track was not present for at least `min_overlap_frames` of that speech, or `None` if `asd_scores`
    are absent (legacy tracks without Light-ASD).
    """
    asd_scores = track.get("asd_scores")
    if not asd_scores:
        return None

    n_sc = len(asd_scores)
    obs_rng = track.get("obs_range")
    if isinstance(obs_rng, (list, tuple)) and len(obs_rng) >= 2:
        obs_lo = max(0, int(obs_rng[0]))
        obs_hi = min(n_sc - 1, int(obs_rng[1]))
    else:
        obs_lo, obs_hi = 0, n_sc - 1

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
        collision between two speakers, missing `asd_scores`, or genuine simultaneous crosstalk
        (`>=2` speakers overlapping by `>= crosstalk_min_frames` with `>=2` active faces) -> escalate
        ONLY that shot to `ambiguous_candidates` for Hydrogen Vision tiebreak.
    """
    asd_assignments: dict[tuple[int, str], int | None] = {}
    ambiguous_candidates: list[dict] = []
    asd_rendered = 0
    asd_skipped = 0

    for c in candidates:
        sid = int(c["shot_id"])
        s0 = int(c["s0"])
        tracks = c.get("tracks") or []
        active_spks = c.get("active_speakers") or []
        if not tracks or not active_spks:
            continue

        # If any track lacks Light-ASD scores (e.g. legacy tracks or mock unit tests), delegate to Vision.
        if any(not tr.get("asd_scores") for tr in tracks):
            ambiguous_candidates.append(c)
            continue

        # Compute (speaker_id, track_id) -> ASD score over each speaker's original source speech spans
        spk_scores: dict[str, list[tuple[int, float]]] = {}
        for sp in active_spks:
            spk = str(sp["speaker_id"])
            src_spans = sp.get("src_spans") or sp.get("spans") or []
            ranked: list[tuple[int, float]] = []
            for tid, tr in enumerate(tracks):
                sc = score_track_asd_for_speaker(tr, src_spans, s0)
                ranked.append((tid, float(sc) if sc is not None else -4.0))
            ranked.sort(key=lambda kv: kv[1], reverse=True)
            spk_scores[spk] = ranked

        # Check for true simultaneous crosstalk between >=2 distinct speakers inside this shot
        has_crosstalk = False
        if len(active_spks) >= 2 and len(tracks) >= 2:
            for i in range(len(active_spks)):
                sa = active_spks[i].get("src_spans") or active_spks[i].get("spans") or []
                for j in range(i + 1, len(active_spks)):
                    sb = active_spks[j].get("src_spans") or active_spks[j].get("spans") or []
                    if _spans_overlap_frames(sa, sb) >= crosstalk_min_frames:
                        # Only ambiguous if >=2 tracks actually show lip activity during the shot
                        active_tids = {
                            tid
                            for ranked in spk_scores.values()
                            for tid, sc in ranked
                            if sc >= asd_silent_thresh
                        }
                        if len(active_tids) >= 2:
                            has_crosstalk = True
                            break
                if has_crosstalk:
                    break

        if has_crosstalk:
            ambiguous_candidates.append(c)
            continue

        shot_tentative: dict[tuple[int, str], int | None] = {}
        claimed_tids: dict[int, str] = {}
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
                    claimed_tids[top_tid] = spk
                    shot_tentative[(sid, spk)] = top_tid
                else:
                    shot_ambiguous = True
                    break
            else:
                # Narrow gray zone (asd_silent_thresh < top_sc < asd_active_thresh) -> Vision tiebreak
                shot_ambiguous = True
                break

        if shot_ambiguous:
            ambiguous_candidates.append(c)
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


# ----------------------------------------------------------------------
# Render jobs
# ----------------------------------------------------------------------
def resolve_render_jobs(
    candidates: Sequence[dict],
    assignments: dict[tuple[int, str], int | None],
    *,
    total_frames: int,
    cut_indices: Sequence[int] = (),
) -> tuple[list[dict], dict]:
    """Turn the `(shot_id, speaker_id) -> track | None` assignments (Light-ASD + Vision) into render jobs.

    Pairs nobody assigned (e.g. ambiguous shots beyond the contact sheet) render only when the shot has a single face.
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
            obs_lo, obs_hi = 0, len(boxes)
            obs_rng = track.get("obs_range")
            if isinstance(obs_rng, (list, tuple)) and len(obs_rng) >= 2:
                obs_lo = max(0, int(obs_rng[0]) - 6)
                obs_hi = min(len(boxes), int(obs_rng[1]) + 7)
            for u_abs, v_abs in sp["spans"]:
                ru, rv = max(obs_lo, u_abs - s0), min(obs_hi, v_abs - s0)
                if rv - ru < 4:
                    continue
                f0, f1 = s0 + ru, s0 + rv
                render_jobs.append(
                    {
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
                )

    render_jobs.sort(key=lambda r: (r["f0"], r["f1"], str(r["speaker_id"])))
    return render_jobs, {
        "rendered_pairs": rendered,
        "skipped_pairs": skipped,
        "unassigned_pairs": unassigned,
        "routed_spans": len(render_jobs),
    }
