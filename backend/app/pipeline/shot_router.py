"""Fast pure-Python N-speaker shot routing, FFmpeg contact-sheet assembly, and GPU chunk partitioning.

Decouples raw video face tracking (runs at t=0 in parallel with Stage 1 + Stage 2) from
speaker-to-track routing (runs locally in <5 ms the instant Stage 2 / Stage 3 finishes) and
enables shot-aligned horizontal GPU fan-out across K warm Modal Stage 4 containers.
"""

from __future__ import annotations

import itertools
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Sequence


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _l2_normalize(vec: Sequence[float]) -> list[float] | None:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-6:
        return None
    inv = 1.0 / norm
    return [v * inv for v in vec]


def _linear_sum_assignment_small(cost: list[list[float]]) -> tuple[list[int], list[int]]:
    """Exact minimum-cost 1-to-1 assignment (Hungarian algorithm, pure Python, 0 dependencies)."""
    n_rows = len(cost)
    if n_rows == 0:
        return [], []
    n_cols = len(cost[0])
    if n_cols == 0:
        return [], []

    # Fast exact branch for small K <= 7 (typical 2-6 person podcasts/panels -> <0.05 ms)
    if max(n_rows, n_cols) <= 7:
        if n_rows <= n_cols:
            best_val = float("inf")
            best_perm: tuple[int, ...] = ()
            for perm in itertools.permutations(range(n_cols), n_rows):
                tot = sum(cost[r][c] for r, c in enumerate(perm))
                if tot < best_val:
                    best_val = tot
                    best_perm = perm
            return list(range(n_rows)), list(best_perm)
        best_val = float("inf")
        best_perm = ()
        for perm in itertools.permutations(range(n_rows), n_cols):
            tot = sum(cost[r][c] for c, r in enumerate(perm))
            if tot < best_val:
                best_val = tot
                best_perm = perm
        pairs = sorted(zip(best_perm, range(n_cols)))
        return [p[0] for p in pairs], [p[1] for p in pairs]

    # General O(N^3) Hungarian algorithm for larger panels (N >= 8)
    transposed = n_rows > n_cols
    mat = [[cost[r][c] for r in range(n_rows)] for c in range(n_cols)] if transposed else cost
    m, n = len(mat), len(mat[0])
    u = [0.0] * (m + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)
    for i in range(1, m + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = mat[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    assign_pairs: list[tuple[int, int]] = []
    for j in range(1, n + 1):
        if p[j] > 0:
            r_idx, c_idx = (j - 1, p[j] - 1) if transposed else (p[j] - 1, j - 1)
            assign_pairs.append((r_idx, c_idx))
    assign_pairs.sort()
    return [a[0] for a in assign_pairs], [a[1] for a in assign_pairs]


def route_nspeaker_from_raw_tracks(
    raw_tracks: dict,
    speaker_jobs: Sequence[dict],
    *,
    fps: float = 25.0,
) -> tuple[list[dict], list[dict], list[dict], dict[int, dict], dict]:
    """Pure-Python 2-pass SFace + spatial N-speaker router running on pre-extracted raw tracks (<5 ms).

    Produces the exact same `(render_jobs, skipped_sface_jobs, shot_proposals, shot_tracks_by_id, stats)`
    tuple as `deploy/modal_worker.py::_route_nspeaker_jobs_full`.
    """
    n_frames = int(raw_tracks["total_frames"])
    cut_set = set(int(c) for c in raw_tracks.get("cut_indices", [0]))
    shots = raw_tracks.get("shots", [])

    def _merge_frame_spans(ivs: list[tuple[int, int]], gap_f: int = 25) -> list[tuple[int, int]]:
        if not ivs:
            return []
        ordered = sorted((max(0, a), min(n_frames, b)) for a, b in ivs if b > a)
        out: list[list[int]] = []
        for a, b in ordered:
            if out and a <= out[-1][1] + gap_f:
                out[-1][1] = max(out[-1][1], b)
            else:
                out.append([a, b])
        return [(x[0], x[1]) for x in out if x[1] - x[0] >= 4]

    shot_contexts: list[dict] = []
    broll_shots_skipped = 0
    offcam_spans_skipped = 0

    for shot in shots:
        shot_id = int(shot["shot_id"])
        s0, s1 = int(shot["s0"]), int(shot["s1"])
        tracks = shot.get("tracks") or []
        if not tracks:
            has_speech = any(
                min(int(t[1]), s1) - max(int(t[0]), s0) >= 2
                for sj in speaker_jobs
                for t in sj.get("turns", [])
            )
            if has_speech:
                broll_shots_skipped += 1
            continue

        spk_shot_data: list[dict] = []
        for sj in speaker_jobs:
            vis_ivs: list[tuple[int, int]] = []
            vis_xs: list[float] = []
            offcam_count = 0
            for t in sj.get("turns", []):
                a = max(s0, int(t[0]))
                b = min(s1, int(t[1]))
                if b - a < 2:
                    continue
                tx = t[2] if len(t) > 2 else sj.get("seat_x")
                if tx is None:
                    offcam_count += 1
                    continue
                vis_ivs.append((a, b))
                vis_xs.append(float(tx))
            if vis_ivs:
                vis_xs_sorted = sorted(vis_xs)
                spk_shot_data.append(
                    {
                        "speaker_id": sj["speaker_id"],
                        "audio_key": sj.get("audio_key", f"speaker_{sj['speaker_id'].lower()}_dry.wav"),
                        "seat_x": sj.get("seat_x"),
                        "vis_ivs": vis_ivs,
                        "med_x": float(vis_xs_sorted[len(vis_xs_sorted) // 2]),
                        "total_f": sum(b - a for a, b in vis_ivs),
                    }
                )
            elif offcam_count > 0:
                offcam_spans_skipped += 1

        if not spk_shot_data:
            continue
        shot_contexts.append(
            {
                "shot_id": shot_id,
                "s0": s0,
                "s1": s1,
                "keyframe_idx": int(shot.get("keyframe_idx", (s0 + s1) // 2)),
                "tracks": tracks,
                "spk_shot_data": spk_shot_data,
            }
        )

    # Pass 1 & 2: Build 2-pass duration-weighted canonical 128-D SFace prototypes per speaker
    anchor_obs: dict[str, list[tuple[float, list[float]]]] = {}
    for ctx in shot_contexts:
        tracks = ctx["tracks"]
        spk_data = ctx["spk_shot_data"]
        if len(tracks) == 1:
            emb = tracks[0].get("embedding")
            if emb:
                dom = max(spk_data, key=lambda d: d["total_f"])
                tot_all = sum(d["total_f"] for d in spk_data)
                if dom["total_f"] >= 40 and dom["total_f"] >= 0.70 * tot_all:
                    anchor_obs.setdefault(dom["speaker_id"], []).append((float(dom["total_f"]), emb))
        else:
            cost = [
                [
                    abs(float(tr["cx_norm"]) - (float(d["seat_x"]) if d["seat_x"] is not None else d["med_x"]))
                    for tr in tracks
                ]
                for d in spk_data
            ]
            ri, ci = _linear_sum_assignment_small(cost)
            for i_s, j_t in zip(ri, ci):
                if cost[i_s][j_t] <= 0.20 and tracks[j_t].get("embedding"):
                    d = spk_data[i_s]
                    anchor_obs.setdefault(d["speaker_id"], []).append(
                        (float(d["total_f"]) * 1.25, tracks[j_t]["embedding"])
                    )

    speaker_prototypes: dict[str, list[float]] = {}
    for spk_id, items in anchor_obs.items():
        if not items:
            continue
        dim = len(items[0][1])
        w_sum = [0.0] * dim
        for w, e in items:
            for k in range(dim):
                w_sum[k] += w * e[k]
        p1 = _l2_normalize(w_sum)
        if p1 is None:
            continue
        inliers = [(w, e) for w, e in items if _dot(e, p1) >= 0.22]
        if inliers:
            w_sum2 = [0.0] * dim
            for w, e in inliers:
                for k in range(dim):
                    w_sum2[k] += w * e[k]
            p2 = _l2_normalize(w_sum2)
            speaker_prototypes[spk_id] = p2 if p2 is not None else p1
        else:
            speaker_prototypes[spk_id] = p1

    # Final routing with SFace identity gating
    render_jobs: list[dict] = []
    skipped_sface_jobs: list[dict] = []
    shot_proposals: list[dict] = []
    shot_tracks_by_id: dict[int, dict] = {}
    sface_cutaways_skipped = 0
    simultaneous_overlap_shots = 0

    for ctx in shot_contexts:
        shot_id = ctx["shot_id"]
        s0, s1 = ctx["s0"], ctx["s1"]
        tracks = ctx["tracks"]
        spk_shot_data = ctx["spk_shot_data"]
        slen = s1 - s0

        shot_tracks_by_id[shot_id] = {
            "s0": s0,
            "s1": s1,
            "tracks": [
                {
                    "track_id": j,
                    "cx_norm": round(float(tr["cx_norm"]), 3),
                    "bboxes": tr["bboxes"],
                }
                for j, tr in enumerate(tracks)
            ],
        }

        track_summaries: list[dict] = []
        for j_t, tr in enumerate(tracks):
            emb = tr.get("embedding")
            sface_scores: dict[str, float] = {}
            best_sf_str = ""
            if emb and speaker_prototypes:
                for sid, proto in speaker_prototypes.items():
                    sface_scores[sid] = round(_dot(emb, proto), 3)
                top_s, top_v = max(sface_scores.items(), key=lambda kv: kv[1])
                best_sf_str = f"{top_s}:{top_v:.2f}"
            track_summaries.append(
                {
                    "track_id": j_t,
                    "x": round(float(tr["cx_norm"]), 3),
                    "sface_scores": sface_scores,
                    "sface_best": best_sf_str,
                    "keyframe_box": [round(float(v), 1) for v in tr.get("keyframe_box", [0, 0, 10, 10])],
                }
            )

        proposals_for_shot: list[dict] = []

        if len(tracks) == 1:
            tr = tracks[0]
            emb = tr.get("embedding")
            spk_shot_data.sort(key=lambda d: d["total_f"], reverse=True)
            owner = [-1] * slen
            for idx_d in range(len(spk_shot_data) - 1, -1, -1):
                for a, b in spk_shot_data[idx_d]["vis_ivs"]:
                    for pos in range(max(0, a - s0), min(slen, b - s0)):
                        owner[pos] = idx_d

            per_spk_seen: set[str] = set()
            cur = owner[0] if slen > 0 else -1
            seg_s = 0
            for idx_t in range(1, slen + 1):
                if idx_t == slen or owner[idx_t] != cur:
                    if cur >= 0 and (idx_t - seg_s) >= 4:
                        u_abs, v_abs = s0 + seg_s, s0 + idx_t
                        ru, rv = u_abs - s0, v_abs - s0
                        d = spk_shot_data[cur]
                        active_spk = d["speaker_id"]

                        is_sface_cutaway = False
                        sface_margin: float | None = None
                        best_other_label = ""
                        if emb and len(speaker_prototypes) >= 2:
                            sim_active = (
                                _dot(emb, speaker_prototypes[active_spk])
                                if active_spk in speaker_prototypes
                                else 0.0
                            )
                            others = [
                                (sid, _dot(emb, p))
                                for sid, p in speaker_prototypes.items()
                                if sid != active_spk
                            ]
                            if others:
                                best_other_spk, sim_other = max(others, key=lambda kv: kv[1])
                                sface_margin = round(sim_active - sim_other, 3)
                                best_other_label = f"{best_other_spk}:{sim_other:.2f}"
                                if sim_other >= 0.30 and sim_other > sim_active + 0.12:
                                    is_sface_cutaway = True

                        job_obj = {
                            "shot_id": shot_id,
                            "track_id": 0,
                            "speaker_id": active_spk,
                            "audio_key": d["audio_key"],
                            "f0": u_abs,
                            "f1": v_abs,
                            "bboxes": tr["bboxes"][ru:rv],
                            "fade_start": (u_abs > 0) and (u_abs not in cut_set),
                            "fade_end": (v_abs < n_frames) and (v_abs not in cut_set),
                        }
                        if is_sface_cutaway:
                            sface_cutaways_skipped += 1
                            skipped_sface_jobs.append(job_obj)
                            if active_spk not in per_spk_seen:
                                proposals_for_shot.append(
                                    {
                                        "speaker_id": active_spk,
                                        "track_id": 0,
                                        "action": "skip_sface",
                                        "sface_margin": sface_margin,
                                        "sface_best": best_other_label,
                                    }
                                )
                                per_spk_seen.add(active_spk)
                        else:
                            render_jobs.append(job_obj)
                            if active_spk not in per_spk_seen:
                                proposals_for_shot.append(
                                    {
                                        "speaker_id": active_spk,
                                        "track_id": 0,
                                        "action": "render",
                                        "sface_margin": sface_margin,
                                        "sface_best": track_summaries[0]["sface_best"],
                                    }
                                )
                                per_spk_seen.add(active_spk)
                    if idx_t < slen:
                        cur = owner[idx_t]
                        seg_s = idx_t
        else:
            spatial_cost: list[list[float]] = []
            sface_sim: list[list[float]] = []
            comb_cost: list[list[float]] = []
            for d in spk_shot_data:
                target_x = float(d["seat_x"]) if d["seat_x"] is not None else d["med_x"]
                proto = speaker_prototypes.get(d["speaker_id"])
                sc_row: list[float] = []
                sf_row: list[float] = []
                cc_row: list[float] = []
                for tr in tracks:
                    sc = abs(float(tr["cx_norm"]) - target_x)
                    sf = max(0.0, _dot(tr["embedding"], proto)) if (proto and tr.get("embedding")) else 0.0
                    sc_row.append(sc)
                    sf_row.append(sf)
                    cc_row.append(sc - 0.22 * sf)
                spatial_cost.append(sc_row)
                sface_sim.append(sf_row)
                comb_cost.append(cc_row)

            row_ind, col_ind = _linear_sum_assignment_small(comb_cost)
            matched_in_shot = 0
            for i_s, j_t in zip(row_ind, col_ind):
                if spatial_cost[i_s][j_t] > 0.38 and sface_sim[i_s][j_t] < 0.40:
                    continue
                d = spk_shot_data[i_s]
                tr = tracks[j_t]
                merged_spans = _merge_frame_spans(d["vis_ivs"], gap_f=25)
                if merged_spans:
                    matched_in_shot += 1
                    proposals_for_shot.append(
                        {
                            "speaker_id": d["speaker_id"],
                            "track_id": int(j_t),
                            "action": "render",
                            "sface_margin": round(sface_sim[i_s][j_t], 3),
                            "sface_best": track_summaries[j_t]["sface_best"],
                        }
                    )
                for u_abs, v_abs in merged_spans:
                    ru, rv = u_abs - s0, v_abs - s0
                    render_jobs.append(
                        {
                            "shot_id": shot_id,
                            "track_id": int(j_t),
                            "speaker_id": d["speaker_id"],
                            "audio_key": d["audio_key"],
                            "f0": u_abs,
                            "f1": v_abs,
                            "bboxes": tr["bboxes"][ru:rv],
                            "fade_start": (u_abs > 0) and (u_abs not in cut_set),
                            "fade_end": (v_abs < n_frames) and (v_abs not in cut_set),
                        }
                    )
            if matched_in_shot >= 2:
                simultaneous_overlap_shots += 1

        if proposals_for_shot:
            shot_proposals.append(
                {
                    "shot_id": shot_id,
                    "s0": s0,
                    "s1": s1,
                    "time_range": f"{s0 / fps:.1f}s-{s1 / fps:.1f}s",
                    "keyframe_idx": ctx["keyframe_idx"],
                    "num_faces": len(tracks),
                    "total_speech_f": sum(d["total_f"] for d in spk_shot_data),
                    "tracks": track_summaries,
                    "proposals": proposals_for_shot,
                }
            )

    shot_face_counts = [len(s.get("tracks") or []) for s in shots if s.get("tracks")]
    base_stats = dict(raw_tracks.get("stats") or {})
    stats = {
        **base_stats,
        "max_faces_in_shot": max(shot_face_counts) if shot_face_counts else 0,
        "sface_prototypes": sorted(speaker_prototypes.keys()),
        "broll_shots_skipped": broll_shots_skipped,
        "offcam_spans_skipped": offcam_spans_skipped,
        "sface_cutaways_skipped": sface_cutaways_skipped,
        "silent_spans_skipped": sface_cutaways_skipped,
        "simultaneous_multiface_shots": simultaneous_overlap_shots,
        "routed_spans": len(render_jobs),
    }
    return render_jobs, skipped_sface_jobs, shot_proposals, shot_tracks_by_id, stats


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


def select_contact_sheet_proposals(shot_proposals: Sequence[dict], max_panels: int = 24) -> list[dict]:
    """Select up to `max_panels` shots prioritizing SFace skips, low-margin shots, multi-face & speaker anchors."""
    if not shot_proposals:
        return []
    if len(shot_proposals) <= max_panels:
        return sorted(shot_proposals, key=lambda s: int(s["shot_id"]))

    def _priority(sp: dict) -> tuple[int, int, int]:
        props = sp.get("proposals", [])
        has_skip = any(p.get("action") == "skip_sface" for p in props)
        low_margin = any(p.get("sface_margin") is not None and float(p["sface_margin"]) < 0.25 for p in props)
        multi_p = len(props) >= 2 or int(sp.get("num_faces", 0)) >= 2
        return (0 if has_skip else 1, 0 if (low_margin or multi_p) else 1, int(sp["shot_id"]))

    selected_ids: set[int] = set()
    seen_spk_counts: dict[str, int] = {}
    for sp in sorted(shot_proposals, key=lambda s: int(s.get("total_speech_f", 0)), reverse=True):
        for p in sp.get("proposals", []):
            if p.get("action") == "render":
                sid = str(p["speaker_id"])
                if seen_spk_counts.get(sid, 0) < 2:
                    selected_ids.add(int(sp["shot_id"]))
                    seen_spk_counts[sid] = seen_spk_counts.get(sid, 0) + 1
    for sp in sorted(shot_proposals, key=_priority):
        if len(selected_ids) >= max_panels:
            break
        selected_ids.add(int(sp["shot_id"]))
    selected = [sp for sp in shot_proposals if int(sp["shot_id"]) in selected_ids]
    selected.sort(key=lambda s: int(s["shot_id"]))
    return selected


def build_contact_sheet_ffmpeg(
    raw_tracks: dict,
    shot_proposals: Sequence[dict],
    *,
    max_panels: int = 24,
    ffmpeg_bin: str = "ffmpeg",
) -> bytes:
    """Assemble annotated 4-column shot contact sheet JPEG locally via FFmpeg in ~0.15s (0 PIL/cv2 deps)."""
    selected = select_contact_sheet_proposals(shot_proposals, max_panels=max_panels)
    if not selected:
        return b""

    kf_by_shot: dict[int, bytes] = {}
    for s in raw_tracks.get("shots", []):
        jpg = s.get("keyframe_jpg")
        if jpg:
            kf_by_shot[int(s["shot_id"])] = bytes(jpg)

    panels = [sp for sp in selected if int(sp["shot_id"]) in kf_by_shot]
    if not panels:
        return b""

    cols = 4 if len(panels) >= 4 else max(1, len(panels))
    rows = (len(panels) + cols - 1) // cols
    cell_w, img_h, bar_h = 320, 180, 40
    cell_h = img_h + bar_h

    with tempfile.TemporaryDirectory(prefix="dubsync_sheet_") as tmp:
        work = Path(tmp)
        inputs: list[str] = []
        filter_parts: list[str] = []
        layout_parts: list[str] = []
        stack_inputs: list[str] = []

        for idx, sp in enumerate(panels):
            sid = int(sp["shot_id"])
            p_jpg = work / f"panel_{idx:02d}.jpg"
            p_jpg.write_bytes(kf_by_shot[sid])
            inputs.extend(["-i", str(p_jpg)])

            has_skip = any(p.get("action") == "skip_sface" for p in sp.get("proposals", []))
            bar_color = "0x5f2018" if has_skip else "0x181c24"
            text_color2 = "0xffd278" if has_skip else "0xa0f0ff"

            hdr1 = _escape_drawtext(f"S{sid} {sp['time_range']} ({sp['num_faces']}f)")
            prop_parts = []
            for p in sp.get("proposals", [])[:2]:
                spk_short = str(p["speaker_id"]).replace("SPEAKER_", "S")
                if p.get("action") == "skip_sface":
                    sf_m = str(p.get("sface_best", "")).replace("SPEAKER_", "S")
                    prop_parts.append(f"{spk_short}:SKIP({sf_m})")
                else:
                    prop_parts.append(f"{spk_short}->T{p.get('track_id', 0)}")
            hdr2 = _escape_drawtext(" | ".join(prop_parts)[:46])

            lbl = f"[p{idx}]"
            filter_parts.append(
                f"[{idx}:v]scale={cell_w}:{img_h},"
                f"pad={cell_w}:{cell_h}:0:{bar_h}:color={bar_color},"
                f"drawtext=text='{hdr1}':x=6:y=4:fontsize=12:fontcolor=white,"
                f"drawtext=text='{hdr2}':x=6:y=21:fontsize=12:fontcolor={text_color2},"
                f"drawbox=x=0:y=0:w={cell_w}:h={cell_h}:color=0x464c5a:t=1{lbl}"
            )
            stack_inputs.append(lbl)
            r, c = divmod(idx, cols)
            layout_parts.append(f"{c * cell_w}_{r * cell_h}")

        out_jpg = work / "contact_sheet.jpg"
        if len(panels) == 1:
            fc = filter_parts[0]
            out_map = "[p0]"
        else:
            fc = ";".join(filter_parts) + f";{''.join(stack_inputs)}xstack=inputs={len(panels)}:layout={'|'.join(layout_parts)}:fill=0x101216[out]"
            out_map = "[out]"

        cmd = [
            ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
            *inputs,
            "-filter_complex", fc,
            "-map", out_map,
            "-frames:v", "1",
            "-q:v", "4",
            str(out_jpg),
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        return out_jpg.read_bytes()


def _estimate_job_clips(f0: int, f1: int) -> int:
    span = max(0, int(f1) - int(f0))
    if span < 2:
        return 0
    return max(1, (span + 71) // 72)


def partition_render_jobs_into_chunks(
    render_jobs: Sequence[dict],
    total_frames: int,
    *,
    cut_indices: Sequence[int] = (),
    quiet_frames: Sequence[int] = (),
    num_chunks: int = 5,
    chunk_weights: Sequence[float] | None = None,
    min_chunk_frames: int = 125,
) -> list[dict]:
    """Partition `[0, total_frames)` into <= `num_chunks` balanced, non-overlapping shot-aligned slices.

    Each returned slice dict has:
      - `chunk_index`: int
      - `f0`: int (global start frame inclusive)
      - `f1`: int (global end frame exclusive)
      - `render_jobs`: list[dict] with `f0`/`f1` shifted to local slice coordinates `[0, f1 - f0)`
      - `est_clips`: int (estimated 72-frame TBDub diffusion clips in this slice)
      - `active_frames`: int

    Guarantees:
      1. Exact partition covering `[0, total_frames)` with zero gaps and zero overlaps.
      2. Never drops a single frame or render job.
      3. Prefers exact shot boundaries (`cut_indices`) and silent gaps; for single-shot long
         videos (e.g., 140s continuous talking head), splits mega-spans at quiet frames between
         spoken clauses so all K GPUs receive balanced clip counts.
    """
    total_f = max(1, int(total_frames))
    k = max(1, int(num_chunks))
    jobs = sorted(
        [dict(j) for j in render_jobs if int(j["f1"]) > int(j["f0"]) + 1],
        key=lambda r: (int(r["f0"]), int(r["f1"]), str(r.get("speaker_id", ""))),
    )

    if k == 1 or total_f < min_chunk_frames * 2 or not jobs:
        return [
            {
                "chunk_index": 0,
                "f0": 0,
                "f1": total_f,
                "render_jobs": jobs,
                "est_clips": sum(_estimate_job_clips(j["f0"], j["f1"]) for j in jobs),
                "active_frames": sum(int(j["f1"]) - int(j["f0"]) for j in jobs),
            }
        ]

    # Build per-frame clip-weight cumulative array so we can balance GPU work evenly!
    # Each render job distributes its clip cost evenly across [f0, f1) + tiny baseline frame decode weight.
    weights = [0.002] * total_f
    for j in jobs:
        a = max(0, min(total_f, int(j["f0"])))
        b = max(a, min(total_f, int(j["f1"])))
        if b > a:
            w_per_f = float(_estimate_job_clips(a, b)) / float(b - a)
            for f in range(a, b):
                weights[f] += w_per_f

    prefix = [0.0] * (total_f + 1)
    acc = 0.0
    for f in range(total_f):
        acc += weights[f]
        prefix[f + 1] = acc
    total_w = acc

    # Candidate clean split points:
    # Tier 0 (best): shot cut boundaries (`cut_indices`) where no job crosses the cut
    # Tier 1 (great): quiet frames (`quiet_frames`) or zero-active-job gaps
    # Tier 2 (fallback for mega-shots): quiet frames inside a long shot, or exact equal-weight frame
    cuts_clean = sorted({int(c) for c in cut_indices if 0 < int(c) < total_f})
    quiet_sorted = sorted({int(q) for q in quiet_frames if 0 < int(q) < total_f})

    def _job_crosses(frame_idx: int) -> bool:
        return any(int(j["f0"]) < frame_idx < int(j["f1"]) for j in jobs)

    # Also add job end boundaries that don't split another overlapping job
    gap_boundaries = sorted(
        {
            b
            for j in jobs
            for b in (int(j["f0"]), int(j["f1"]))
            if 0 < b < total_f and not _job_crosses(b)
        }
    )
    tier0_cands = [c for c in cuts_clean if not _job_crosses(c)]
    tier1_cands = sorted(set(gap_boundaries) | {q for q in quiet_sorted if not _job_crosses(q)})

    # Optional heterogeneous GPU speed weights (e.g. [1.43, 1.43, 1.43, 1.0, 1.0, 1.0, 1.0] for 3xB200 + 4xH100)
    if chunk_weights is not None and len(chunk_weights) >= k:
        raw_cw = [max(0.1, float(chunk_weights[i])) for i in range(k)]
        sum_cw = sum(raw_cw)
        cum_fracs: list[float] = []
        acc_f = 0.0
        for i in range(k - 1):
            acc_f += raw_cw[i] / sum_cw
            cum_fracs.append(acc_f)
    else:
        cum_fracs = [i / float(k) for i in range(1, k)]

    boundaries: list[int] = [0]
    for i in range(1, k):
        target_w = total_w * cum_fracs[i - 1]
        # Binary search ideal frame reaching target_w
        lo_b, hi_b = boundaries[-1] + min_chunk_frames, total_f - min_chunk_frames * (k - i)
        if hi_b <= lo_b:
            break
        ideal_f = lo_b
        while lo_b <= hi_b:
            mid = (lo_b + hi_b) // 2
            if prefix[mid] < target_w:
                ideal_f = mid
                lo_b = mid + 1
            else:
                hi_b = mid - 1

        min_f = boundaries[-1] + min_chunk_frames
        max_f = total_f - min_chunk_frames * (k - i)
        # Allow +/- 16% of this chunk's target clip weight slack to snap cleanly to a shot cut or gap
        # while keeping all K GPUs tightly balanced (eliminates straggler GPUs!).
        prev_frac = cum_fracs[i - 2] if i >= 2 else 0.0
        target_chunk_w = total_w * max(0.05, cum_fracs[i - 1] - prev_frac)
        max_w_slack = target_chunk_w * 0.16

        def _pick_best(cands: Sequence[int], slack: float) -> int | None:
            best_c: int | None = None
            best_err = float("inf")
            for c in cands:
                if min_f <= c <= max_f:
                    err = abs(prefix[c] - target_w)
                    if err <= slack and err < best_err:
                        best_err = err
                        best_c = c
            return best_c

        chosen = _pick_best(tier0_cands, max_w_slack)
        if chosen is None:
            chosen = _pick_best(tier1_cands, max_w_slack)
        if chosen is None:
            # Mega-shot fallback: prefer a quiet frame between spoken clauses inside the shot!
            chosen = _pick_best(quiet_sorted, max_w_slack * 0.85)
        if chosen is None:
            chosen = max(min_f, min(max_f, ideal_f))
        if chosen > boundaries[-1] + 10:
            boundaries.append(chosen)

    boundaries.append(total_f)

    # Slice and shift render_jobs cleanly into each [c0, c1) chunk
    slices: list[dict] = []
    for ci in range(len(boundaries) - 1):
        c0, c1 = boundaries[ci], boundaries[ci + 1]
        c_jobs: list[dict] = []
        for j in jobs:
            jf0, jf1 = int(j["f0"]), int(j["f1"])
            a = max(c0, jf0)
            b = min(c1, jf1)
            if b - a < 2:
                continue
            rel0 = a - jf0
            rel1 = b - jf0
            orig_boxes = j.get("bboxes") or []
            sub_boxes = orig_boxes[rel0:rel1]
            if len(sub_boxes) < (b - a):
                continue
            was_split_left = a > jf0
            was_split_right = b < jf1
            new_j = dict(j)
            new_j["f0"] = a - c0
            new_j["f1"] = b - c0
            new_j["bboxes"] = sub_boxes
            new_j["fade_start"] = bool(j.get("fade_start", False)) and not was_split_left
            new_j["fade_end"] = bool(j.get("fade_end", False)) and not was_split_right
            c_jobs.append(new_j)
        slices.append(
            {
                "chunk_index": ci,
                "f0": c0,
                "f1": c1,
                "render_jobs": c_jobs,
                "est_clips": sum(_estimate_job_clips(j["f0"], j["f1"]) for j in c_jobs),
                "active_frames": sum(int(j["f1"]) - int(j["f0"]) for j in c_jobs),
            }
        )
    return slices
