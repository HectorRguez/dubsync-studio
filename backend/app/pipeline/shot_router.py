"""Unified ASD-First + Vision-Tiebreak Shot Router for DubSync Studio.

Single universal routing flow for EVERY video (1 speaker, 2 speakers, N speakers,
static studio podcasts, or moving multi-actor cinema):
  1. `build_shot_routing_candidates`: pairs 25 fps GPU RetinaFace-R34 + OC-SORT + Light-ASD
     per-shot face tracks with each speaker's active `[f0, f1)` turns (`turns` + `src_turns`).
  2. `classify_shots_by_asd`: directly routes every unambiguous `(shot_id, speaker_id)` using
     audio-visual Light-ASD lip-motion scores over original `src_turns` (zero LLM calls, zero
     cost — handles solo close-ups, silent listener cutaways, bystanders, and sequential
     multi-speaker handoffs automatically!).
  3. `select_anchor_shots` + `build_contact_sheet_ffmpeg` + `assign_shots_with_hydrogen`:
     invoked ONLY on genuinely ambiguous simultaneous-crosstalk shots (where >=2 faces move
     their lips concurrently during overlapping speech).
  4. `resolve_render_jobs_from_vision`: emits final shot-aligned, `obs_range`-clipped TBDub
     render jobs cleanly from the merged ASD + Vision assignments.
"""

from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path
from typing import Sequence


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return float(sum(x * y for x, y in zip(a, b)))


def _l2_normalize(vec: Sequence[float]) -> list[float] | None:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-8:
        return None
    return [float(v) / norm for v in vec]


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
) -> tuple[list[dict], dict]:
    """Pair tracked face shots with overlapping speaker turns (zero spatial/seat_x heuristics).

    Each `speaker_turns` entry has:
      `{"speaker_id": str, "audio_key": str, "turns": [[f0, f1, ...], ...]}`
    Returns `(candidates, prep_stats)`.
    """
    n_frames = int(raw_tracks["total_frames"])
    shots = raw_tracks.get("shots") or []

    candidates: list[dict] = []
    broll_shots_skipped = 0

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

        if not active_speakers:
            continue
        if not tracks:
            broll_shots_skipped += 1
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

    base_stats = dict(raw_tracks.get("stats") or {})
    stats = {
        **base_stats,
        "active_shots": len(candidates),
        "broll_shots_skipped": broll_shots_skipped,
        "max_faces_in_shot": max((c["num_faces"] for c in candidates), default=0),
    }
    return candidates, stats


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


def _escape_drawtext(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace("%", "\\%")
        .replace(",", "\\,")
        .replace("[", "\\[")
        .replace("]", "\\]")
    )


def build_contact_sheet_ffmpeg(
    anchor_candidates: Sequence[dict],
    *,
    ffmpeg_bin: str = "ffmpeg",
) -> bytes:
    """Assemble an unbiased 4-column shot contact sheet JPEG via FFmpeg (~0.15s, 0 PIL/cv2 deps)."""
    panels = [c for c in anchor_candidates if c.get("keyframe_jpg")]
    if not panels:
        return b""

    cols = 4 if len(panels) >= 4 else max(1, len(panels))
    cell_w, img_h, bar_h = 320, 180, 40
    cell_h = img_h + bar_h

    with tempfile.TemporaryDirectory(prefix="dubsync_sheet_") as tmp:
        work = Path(tmp)
        inputs: list[str] = []
        filter_parts: list[str] = []
        layout_parts: list[str] = []
        stack_inputs: list[str] = []

        for idx, c in enumerate(panels):
            sid = int(c["shot_id"])
            p_jpg = work / f"panel_{idx:02d}.jpg"
            p_jpg.write_bytes(c["keyframe_jpg"])
            inputs.extend(["-i", str(p_jpg)])

            hdr1 = _escape_drawtext(f"S{sid} {c['time_range']} ({c['num_faces']}f)")
            spk_short = ", ".join(
                sp["speaker_id"].replace("SPEAKER_", "S") for sp in c["active_speakers"][:3]
            )
            hdr2 = _escape_drawtext(f"Speaking: {spk_short}"[:46])

            lbl = f"[p{idx}]"
            filter_parts.append(
                f"[{idx}:v]scale={cell_w}:{img_h},"
                f"pad={cell_w}:{cell_h}:0:{bar_h}:color=0x181c24,"
                f"drawtext=text='{hdr1}':x=6:y=4:fontsize=12:fontcolor=white,"
                f"drawtext=text='{hdr2}':x=6:y=21:fontsize=12:fontcolor=0xa0f0ff,"
                f"drawbox=x=0:y=0:w={cell_w}:h={cell_h}:color=0x464c5a:t=1{lbl}"
            )
            stack_inputs.append(lbl)
            r, col = divmod(idx, cols)
            layout_parts.append(f"{col * cell_w}_{r * cell_h}")

        out_jpg = work / "contact_sheet.jpg"
        if len(panels) == 1:
            fc = filter_parts[0]
            out_map = "[p0]"
        else:
            fc = (
                ";".join(filter_parts)
                + f";{''.join(stack_inputs)}xstack=inputs={len(panels)}:layout={'|'.join(layout_parts)}:fill=0x101216[out]"
            )
            out_map = "[out]"

        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            *inputs,
            "-filter_complex",
            fc,
            "-map",
            out_map,
            "-frames:v",
            "1",
            "-q:v",
            "4",
            str(out_jpg),
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        return out_jpg.read_bytes()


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
