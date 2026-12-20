"""Stage 4 — ASD-first shot classification, anchor selection, and render-job resolution."""

from __future__ import annotations

import math
from typing import Sequence

def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return float(sum(x * y for x, y in zip(a, b)))


def _l2_normalize(vec: Sequence[float]) -> list[float] | None:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-8:
        return None
    return [float(v) / norm for v in vec]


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
    per_shot_debug: list[dict] = []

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
            per_shot_debug.append({"shot_id": sid, "decision": "vision_no_asd"})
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
            per_shot_debug.append({"shot_id": sid, "decision": "vision_crosstalk", "scores": spk_scores})
            continue

        shot_tentative: dict[tuple[int, str], int | None] = {}
        claimed_tids: dict[int, str] = {}
        shot_ambiguous = False
        ambig_reason = ""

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
                        ambig_reason = f"track_collision_T{top_tid}"
                        break
                    claimed_tids[top_tid] = spk
                    shot_tentative[(sid, spk)] = top_tid
                else:
                    shot_ambiguous = True
                    ambig_reason = f"close_margin_{top_sc:.2f}_vs_{second_sc:.2f}"
                    break
            else:
                # Narrow gray zone (asd_silent_thresh < top_sc < asd_active_thresh) -> Vision tiebreak
                shot_ambiguous = True
                ambig_reason = f"gray_zone_{top_sc:.2f}"
                break

        if shot_ambiguous:
            ambiguous_candidates.append(c)
            per_shot_debug.append(
                {"shot_id": sid, "decision": f"vision_{ambig_reason}", "scores": spk_scores}
            )
        else:
            for k, v in shot_tentative.items():
                asd_assignments[k] = v
                if v is None:
                    asd_skipped += 1
                else:
                    asd_rendered += 1
            per_shot_debug.append(
                {
                    "shot_id": sid,
                    "decision": "asd_resolved",
                    "assignments": {spk: tid for (_, spk), tid in shot_tentative.items()},
                    "scores": spk_scores,
                }
            )

    stats = {
        "asd_resolved_shots": len(candidates) - len(ambiguous_candidates),
        "asd_rendered_pairs": asd_rendered,
        "asd_skipped_pairs": asd_skipped,
        "vision_tiebreak_shots": len(ambiguous_candidates),
        "per_shot": per_shot_debug,
    }
    return asd_assignments, ambiguous_candidates, stats


def select_anchor_shots(candidates: Sequence[dict], *, max_panels: int = 24) -> list[dict]:
    """Select up to `max_panels` anchor shots for direct Vision assignment.

    For videos with <= `max_panels` active shots, ALL active shots are selected directly.
    For longer videos, guarantees >=3 high-speech anchors per speaker, prioritizes multi-face
    shots, and fills remaining slots uniformly across the timeline.
    """
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda c: int(c["shot_id"]))
    if len(ordered) <= max_panels:
        return ordered

    selected_ids: set[int] = set()
    # 1. Guarantee up to 3 longest-speech anchor shots per speaker (builds solid SFace prototypes)
    per_spk_counts: dict[str, int] = {}
    for c in sorted(ordered, key=lambda x: int(x.get("total_speech_f", 0)), reverse=True):
        for sp in c["active_speakers"]:
            sid = sp["speaker_id"]
            if per_spk_counts.get(sid, 0) < 3 and len(selected_ids) < max_panels:
                selected_ids.add(int(c["shot_id"]))
                per_spk_counts[sid] = per_spk_counts.get(sid, 0) + 1

    # 2. Prioritize multi-face shots (highest risk of bystander/swap ambiguity)
    for c in sorted(
        (x for x in ordered if int(x["num_faces"]) >= 2),
        key=lambda x: int(x.get("total_speech_f", 0)),
        reverse=True,
    ):
        if len(selected_ids) >= max_panels:
            break
        selected_ids.add(int(c["shot_id"]))

    # 3. Fill remaining slots uniformly across the timeline
    remaining = [c for c in ordered if int(c["shot_id"]) not in selected_ids]
    need = max_panels - len(selected_ids)
    if need > 0 and remaining:
        step = max(1.0, len(remaining) / float(need))
        for k in range(min(need, len(remaining))):
            selected_ids.add(int(remaining[int(k * step)]["shot_id"]))

    return [c for c in ordered if int(c["shot_id"]) in selected_ids]

def resolve_render_jobs_from_vision(
    candidates: Sequence[dict],
    vision_assignments: dict[tuple[int, str], int | None],
    *,
    total_frames: int,
    cut_indices: Sequence[int] = (),
    sface_min_sim: float = 0.30,
) -> tuple[list[dict], dict]:
    """Turn direct Vision assignments (+ Vision-verified SFace 1-NN for >24-shot videos) into render jobs."""
    cut_set = {int(c) for c in cut_indices}
    n_frames = int(total_frames)

    # 1. Build unpoisonable ground-truth SFace prototypes ONLY from Vision-confirmed tracks
    proto_obs: dict[str, list[tuple[float, list[float]]]] = {}
    for c in candidates:
        sid = int(c["shot_id"])
        tracks = c["tracks"]
        for sp in c["active_speakers"]:
            spk = sp["speaker_id"]
            key = (sid, spk)
            if key not in vision_assignments:
                continue
            tid = vision_assignments[key]
            if tid is None or not (0 <= int(tid) < len(tracks)):
                continue
            emb = tracks[int(tid)].get("embedding")
            if emb:
                proto_obs.setdefault(spk, []).append((float(max(1, sp["total_f"])), emb))

    verified_prototypes: dict[str, list[float]] = {}
    for spk, items in proto_obs.items():
        dim = len(items[0][1])
        acc = [0.0] * dim
        for w, emb in items:
            for k in range(dim):
                acc[k] += w * emb[k]
        normed = _l2_normalize(acc)
        if normed is not None:
            verified_prototypes[spk] = normed

    # 2. Emit render jobs across all candidate shots
    render_jobs: list[dict] = []
    vision_rendered = 0
    vision_skipped = 0
    sface_propagated = 0
    sface_skipped = 0

    for c in candidates:
        sid = int(c["shot_id"])
        s0, s1 = int(c["s0"]), int(c["s1"])
        tracks = c["tracks"]
        used_tracks_in_shot: set[int] = set()

        for sp in c["active_speakers"]:
            spk = sp["speaker_id"]
            key = (sid, spk)
            chosen_tid: int | None = None

            if key in vision_assignments:
                raw_tid = vision_assignments[key]
                if raw_tid is not None and 0 <= int(raw_tid) < len(tracks):
                    chosen_tid = int(raw_tid)
                    vision_rendered += 1
                else:
                    vision_skipped += 1
            else:
                # Non-anchor shot on long (>24 shot) videos: classify via Vision-verified SFace 1-NN
                proto = verified_prototypes.get(spk)
                if proto is not None:
                    best_tid: int | None = None
                    best_sim = -1.0
                    for j_t, tr in enumerate(tracks):
                        if j_t in used_tracks_in_shot:
                            continue
                        emb = tr.get("embedding")
                        if not emb:
                            continue
                        sim = _dot(emb, proto)
                        # Reject if another known speaker matches this face significantly better
                        other_best = max(
                            (_dot(emb, op) for osid, op in verified_prototypes.items() if osid != spk),
                            default=-1.0,
                        )
                        if sim >= sface_min_sim and sim >= other_best - 0.05 and sim > best_sim:
                            best_sim = sim
                            best_tid = j_t
                    chosen_tid = best_tid
                elif len(tracks) == 1 and len(verified_prototypes) <= 1:
                    chosen_tid = 0

                if chosen_tid is not None:
                    sface_propagated += 1
                else:
                    sface_skipped += 1

            if chosen_tid is None:
                continue
            used_tracks_in_shot.add(chosen_tid)
            tr_obj = tracks[chosen_tid]
            tr_boxes = tr_obj["bboxes"]
            obs_rng = tr_obj.get("obs_range")
            obs_lo = max(0, int(obs_rng[0]) - 6) if (isinstance(obs_rng, (list, tuple)) and len(obs_rng) >= 2) else 0
            obs_hi = (
                min(len(tr_boxes), int(obs_rng[1]) + 7)
                if (isinstance(obs_rng, (list, tuple)) and len(obs_rng) >= 2)
                else len(tr_boxes)
            )
            for u_abs, v_abs in sp["spans"]:
                ru = max(obs_lo, u_abs - s0)
                rv = min(obs_hi, v_abs - s0)
                if ru < 0 or rv > len(tr_boxes) or rv - ru < 4:
                    continue
                cu_abs, cv_abs = s0 + ru, s0 + rv
                render_jobs.append(
                    {
                        "shot_id": sid,
                        "track_id": chosen_tid,
                        "speaker_id": spk,
                        "audio_key": sp["audio_key"],
                        "f0": int(cu_abs),
                        "f1": int(cv_abs),
                        "bboxes": tr_boxes[ru:rv],
                        "fade_start": (cu_abs > 0) and (cu_abs not in cut_set),
                        "fade_end": (cv_abs < n_frames) and (cv_abs not in cut_set),
                    }
                )

    render_jobs.sort(key=lambda r: (int(r["f0"]), int(r["f1"]), str(r.get("speaker_id", ""))))
    stats = {
        "vision_prototypes": sorted(verified_prototypes.keys()),
        "vision_rendered_shots": vision_rendered,
        "vision_skipped_shots": vision_skipped,
        "sface_propagated_shots": sface_propagated,
        "sface_skipped_shots": sface_skipped,
        "routed_spans": len(render_jobs),
    }
    return render_jobs, stats
