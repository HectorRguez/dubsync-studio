"""Stage 1 — 25 fps OC-SORT face tracker and scene-cut detector."""

from __future__ import annotations

import math

from libredub.stage1_prepare.gpu_faces import _landmarks_plausible


def _merge_scene_cuts(
    raw_cuts: list[int],
    cand_diffs: list[tuple[int, float]],
    all_frame_faces: list[list[tuple]],
    n_frames: int,
    full_w: int,
    *,
    frame_stride: int = 1,
    min_cut_gap: int = 8,
) -> list[int]:
    """Merge pixel L1 scene cuts with face-scale/position jump cuts (catches dark-studio zoom cuts)."""
    merged = list(raw_cuts)
    diff_by_f: dict[int, float] = {int(f): float(d) for f, d in cand_diffs}

    prev_f: int | None = None
    prev_face: tuple | None = None
    for f_idx, faces in enumerate(all_frame_faces):
        hi_faces = [fc for fc in faces if float(fc[6]) >= 0.55] if faces else []
        if not hi_faces:
            continue
        if len(hi_faces) == 1:
            cur_face = hi_faces[0]
            if prev_f is not None and prev_face is not None and 1 <= (f_idx - prev_f) <= max(3, frame_stride + 2):
                w_prev = max(1.0, float(prev_face[4]) - float(prev_face[2]))
                w_cur = max(1.0, float(cur_face[4]) - float(cur_face[2]))
                scale_ratio = max(w_prev, w_cur) / min(w_prev, w_cur)
                cx_shift = abs(float(cur_face[0]) - float(prev_face[0])) / max(1.0, float(full_w))
                if scale_ratio >= 1.22 or cx_shift >= 0.14:
                    best_f = None
                    best_d = 0.0
                    for cf in range(prev_f + 1, f_idx + 1):
                        dv = diff_by_f.get(cf, 0.0)
                        if dv > best_d:
                            best_d = dv
                            best_f = cf
                    if best_f is not None and best_d >= 8.5:
                        merged.append(best_f)
                    elif scale_ratio >= 1.32:
                        merged.append(f_idx)
            prev_f = f_idx
            prev_face = cur_face
        else:
            prev_f = None
            prev_face = None

    cuts = [0]
    for c in sorted(merged):
        if 0 < c < n_frames and c - cuts[-1] >= min_cut_gap:
            cuts.append(c)
    return cuts


class _KalmanBoxTracker:
    """Standard 7-state constant-velocity Kalman tracker `[u, v, s, r, du, dv, ds]` for OC-SORT (MIT)."""

    def __init__(self, xyxy: tuple[float, float, float, float], rel_idx: int) -> None:
        import numpy as np

        self.x = np.zeros((7, 1), dtype=np.float64)
        self.x[:4, 0] = self._xyxy_to_z(xyxy)
        self.F = np.eye(7, dtype=np.float64)
        self.F[0, 4] = self.F[1, 5] = self.F[2, 6] = 1.0
        self.H = np.zeros((4, 7), dtype=np.float64)
        self.H[0, 0] = self.H[1, 1] = self.H[2, 2] = self.H[3, 3] = 1.0
        self.P = np.eye(7, dtype=np.float64) * 10.0
        self.P[4:, 4:] *= 100.0
        self.Q = np.eye(7, dtype=np.float64)
        self.Q[4:, 4:] *= 0.01
        self.Q[6, 6] *= 0.01
        self.R = np.eye(4, dtype=np.float64)
        self.R[2:, 2:] *= 10.0

        self.time_since_update = 0
        self.last_obs_xyxy = tuple(float(v) for v in xyxy)
        self.last_obs_rel = int(rel_idx)
        self.prev_obs_xyxy: tuple[float, float, float, float] | None = None
        self.velocity: tuple[float, float] | None = None  # unit direction vector (vy, vx)
        self.obs: dict[int, tuple] = {}
        self.cx_sum = 0.0

    @staticmethod
    def _xyxy_to_z(xyxy: tuple[float, float, float, float]):
        import numpy as np

        w = max(4.0, float(xyxy[2]) - float(xyxy[0]))
        h = max(4.0, float(xyxy[3]) - float(xyxy[1]))
        return np.array(
            [float(xyxy[0]) + 0.5 * w, float(xyxy[1]) + 0.5 * h, w * h, w / h],
            dtype=np.float64,
        )

    def current_xyxy(self) -> tuple[float, float, float, float]:
        u, v, s, r = float(self.x[0, 0]), float(self.x[1, 0]), max(16.0, float(self.x[2, 0])), max(0.2, float(self.x[3, 0]))
        w = math.sqrt(s * r)
        h = s / max(1.0, w)
        return (u - 0.5 * w, v - 0.5 * h, u + 0.5 * w, v + 0.5 * h)

    def predict(self) -> tuple[float, float, float, float]:
        if float(self.x[6, 0] + self.x[2, 0]) <= 0.0:
            self.x[6, 0] = 0.0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.time_since_update += 1
        return self.current_xyxy()

    def update(self, fc: tuple, rel_idx: int) -> None:
        import numpy as np

        xyxy = (float(fc[2]), float(fc[3]), float(fc[4]), float(fc[5]))
        # Observation-centric velocity direction (OC-SORT)
        pcx = 0.5 * (self.last_obs_xyxy[0] + self.last_obs_xyxy[2])
        pcy = 0.5 * (self.last_obs_xyxy[1] + self.last_obs_xyxy[3])
        ccx = 0.5 * (xyxy[0] + xyxy[2])
        ccy = 0.5 * (xyxy[1] + xyxy[3])
        norm = math.hypot(ccx - pcx, ccy - pcy) + 1e-6
        self.velocity = ((ccy - pcy) / norm, (ccx - pcx) / norm)
        self.prev_obs_xyxy = self.last_obs_xyxy
        self.last_obs_xyxy = xyxy
        self.last_obs_rel = int(rel_idx)

        z = self._xyxy_to_z(xyxy).reshape(4, 1)
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(7) - K @ self.H) @ self.P
        self.time_since_update = 0
        self.obs[int(rel_idx)] = fc
        self.cx_sum += float(fc[0])


def _iou_matrix_xyxy(boxes_a, boxes_b):
    import numpy as np

    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    a = np.asarray(boxes_a, dtype=np.float32)
    b = np.asarray(boxes_b, dtype=np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.maximum(0.0, rb - lt)
    inter = wh[:, :, 0] * wh[:, :, 1]
    area_a = np.maximum(1.0, (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))
    area_b = np.maximum(1.0, (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))
    return inter / np.maximum(1.0, area_a[:, None] + area_b[None, :] - inter)


def _can_spawn_track(fc: tuple) -> bool:
    """A detection may start a track unless its landmarks are impossible (legacy 7-tuples always may)."""
    if len(fc) < 8 or fc[7] is None:
        return True
    return _landmarks_plausible(fc[2:6], fc[7])


def _drop_spurious_tracks(tracks: list[dict], slen: int, full_w: int, full_h: int) -> list[dict]:
    """Drop tiny flicker tracks, and small frame-edge tracks beside a dominant foreground face.

    The largest track of a shot is always kept, so a shot with any tracked face never ends up empty.
    """
    if len(tracks) < 2:
        return tracks
    frame_area = float(full_w) * float(full_h)
    edge_px = 8.0

    def _stats(tr: dict) -> tuple[float, float, bool]:
        boxes = [tuple(float(v) for v in fc[2:6]) for fc in tr["obs"].values()]
        area = sum((x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in boxes) / float(len(boxes))
        touches_edge = any(
            x1 <= edge_px or y1 <= edge_px or x2 >= full_w - edge_px or y2 >= full_h - edge_px
            for x1, y1, x2, y2 in boxes
        )
        return area, len(boxes) / float(max(1, slen)), touches_edge

    stats = [_stats(tr) for tr in tracks]
    max_area = max(area for area, _, _ in stats)
    dominant = max_area >= 0.025 * frame_area or (min(full_w, full_h) >= 720 and max_area >= 25000.0)

    kept: list[dict] = []
    for tr, (area, coverage, touches_edge) in zip(tracks, stats):
        if area < max_area:
            if area < 0.003 * frame_area and coverage < 0.25:
                continue
            if dominant and touches_edge and area < 0.25 * max_area and coverage < 0.95:
                continue
        kept.append(tr)
    return kept


def _track_shot_ocsort(
    all_frame_faces: list[list[tuple]],
    s0: int,
    s1: int,
    full_w: int,
    full_h: int | None = None,
    *,
    high_thresh: float = 0.70,
    iou_thresh: float = 0.25,
    max_age: int = 25,
) -> list[dict]:
    """Standard 25 fps OC-SORT + BYTE two-stage face tracker within shot `[s0, s1)` (MIT).

    At 25 fps, faces move only ~2-6 px between frames:
      1. High-conf detections (`>= high_thresh`) match active Kalman tracks via IoU + OC-SORT direction.
      2. Unmatched active tracks match low-conf detections (`0.25..high_thresh`, e.g. 90-deg side profiles) via IoU (BYTE).
      3. Remaining unmatched high-conf detections recover recently occluded tracks via last-observed IoU (OC-SORT).

    Only high-conf detections with plausible landmarks spawn tracks. When `full_h` is given, spurious edge and
    flicker tracks are dropped at the end (see `_drop_spurious_tracks`).
    """
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    slen = max(0, int(s1) - int(s0))
    if slen == 0:
        return []

    trackers: list[_KalmanBoxTracker] = []
    finished: list[_KalmanBoxTracker] = []

    for rel_i, f_idx in enumerate(range(s0, s1)):
        faces = all_frame_faces[f_idx] if 0 <= f_idx < len(all_frame_faces) else []
        hi_dets = [fc for fc in faces if float(fc[6]) >= high_thresh]
        lo_dets = [fc for fc in faces if float(fc[6]) < high_thresh]

        pred_boxes = [tr.predict() for tr in trackers]
        matched_tr: set[int] = set()
        matched_hi: set[int] = set()

        # Stage 1: High-confidence detections <-> Kalman predicted boxes (+ OC-SORT direction bonus)
        if trackers and hi_dets:
            det_boxes = [(float(d[2]), float(d[3]), float(d[4]), float(d[5])) for d in hi_dets]
            iou_mat = _iou_matrix_xyxy(pred_boxes, det_boxes)
            dir_bonus = np.zeros_like(iou_mat)
            for ti, tr in enumerate(trackers):
                if tr.velocity is None:
                    continue
                vy, vx = tr.velocity
                lx = 0.5 * (tr.last_obs_xyxy[0] + tr.last_obs_xyxy[2])
                ly = 0.5 * (tr.last_obs_xyxy[1] + tr.last_obs_xyxy[3])
                for di, d in enumerate(hi_dets):
                    if iou_mat[ti, di] < 0.05:
                        continue
                    dx, dy = float(d[0]) - lx, float(d[1]) - ly
                    dn = math.hypot(dx, dy) + 1e-6
                    cos_sim = (dy / dn) * vy + (dx / dn) * vx
                    # Small inertia-consistent bonus breaks crossing ties without overriding IoU
                    dir_bonus[ti, di] = 0.12 * max(-1.0, min(1.0, cos_sim))
            cost = -(iou_mat + dir_bonus)
            row_ind, col_ind = linear_sum_assignment(cost)
            for ti, di in zip(row_ind.tolist(), col_ind.tolist()):
                if iou_mat[ti, di] >= iou_thresh:
                    trackers[ti].update(hi_dets[di], rel_i)
                    matched_tr.add(ti)
                    matched_hi.add(di)

        # Stage 2 (BYTE): Unmatched active tracks <-> low-conf detections (catches 90-deg profiles & blur!)
        unm_active = [ti for ti in range(len(trackers)) if ti not in matched_tr and trackers[ti].time_since_update <= 3]
        if unm_active and lo_dets:
            sub_preds = [pred_boxes[ti] for ti in unm_active]
            lo_boxes = [(float(d[2]), float(d[3]), float(d[4]), float(d[5])) for d in lo_dets]
            iou_lo = _iou_matrix_xyxy(sub_preds, lo_boxes)
            row_ind, col_ind = linear_sum_assignment(-iou_lo)
            for r_i, c_i in zip(row_ind.tolist(), col_ind.tolist()):
                if iou_lo[r_i, c_i] >= 0.20:
                    ti = unm_active[r_i]
                    trackers[ti].update(lo_dets[c_i], rel_i)
                    matched_tr.add(ti)

        # Stage 3 (OC-SORT Recovery): Still-unmatched high-conf dets <-> last-observed boxes of unmatched tracks
        unm_tr = [ti for ti in range(len(trackers)) if ti not in matched_tr]
        unm_hi = [di for di in range(len(hi_dets)) if di not in matched_hi]
        if unm_tr and unm_hi:
            last_boxes = [trackers[ti].last_obs_xyxy for ti in unm_tr]
            rem_boxes = [(float(hi_dets[di][2]), float(hi_dets[di][3]), float(hi_dets[di][4]), float(hi_dets[di][5])) for di in unm_hi]
            iou_rec = _iou_matrix_xyxy(last_boxes, rem_boxes)
            row_ind, col_ind = linear_sum_assignment(-iou_rec)
            for r_i, c_i in zip(row_ind.tolist(), col_ind.tolist()):
                if iou_rec[r_i, c_i] >= iou_thresh:
                    ti = unm_tr[r_i]
                    di = unm_hi[c_i]
                    trackers[ti].update(hi_dets[di], rel_i)
                    matched_tr.add(ti)
                    matched_hi.add(di)

        # Spawn new tracks only from unmatched high-confidence detections that look like a face
        for di, fc in enumerate(hi_dets):
            if di in matched_hi or not _can_spawn_track(fc):
                continue
            tr = _KalmanBoxTracker((float(fc[2]), float(fc[3]), float(fc[4]), float(fc[5])), rel_i)
            tr.obs[rel_i] = fc
            tr.cx_sum = float(fc[0])
            trackers.append(tr)

        # Retire stale tracks cleanly
        alive: list[_KalmanBoxTracker] = []
        for tr in trackers:
            if tr.time_since_update > max_age:
                finished.append(tr)
            else:
                alive.append(tr)
        trackers = alive

    all_trs = finished + trackers
    min_obs = max(5, min(15, int(0.12 * slen))) if slen >= 6 else 4
    valid: list[dict] = []
    for tr in all_trs:
        if len(tr.obs) >= min_obs:
            valid.append({"obs": tr.obs, "cx": tr.cx_sum / float(len(tr.obs))})
    if full_h is not None:
        valid = _drop_spurious_tracks(valid, slen, full_w, int(full_h))
    valid.sort(key=lambda d: d["cx"])
    return valid


def _interpolate_track_landmarks(
    obs: dict[int, tuple],
    n_frames: int,
) -> list[list[list[float]]] | None:
    """Interpolate and lightly smooth per-frame 5-point facial landmarks across `[0, n_frames)`.

    Accepts OC-SORT `obs` dicts whose values may be legacy 7-tuples `(cx, cy, x1, y1, x2, y2, sc)`
    or 8-tuples with 5-point landmarks `(..., landmarks)` where `landmarks` is shape `(5, 2)` or
    flat length 10. Returns `None` when no observed frame has valid landmarks (backward compatible).
    """
    import numpy as np
    from scipy.signal import savgol_filter

    n = int(n_frames)
    if n <= 0 or not obs:
        return None

    lm_indices: list[int] = []
    lm_rows: list[np.ndarray] = []
    for k in sorted(obs.keys()):
        if not (0 <= int(k) < n):
            continue
        fc = obs[k]
        if len(fc) < 8 or fc[7] is None:
            continue
        arr = np.asarray(fc[7], dtype=np.float32).reshape(-1)
        if arr.size != 10 or not np.all(np.isfinite(arr)):
            continue
        lm_indices.append(int(k))
        lm_rows.append(arr)

    if not lm_indices:
        return None

    obs_idx = np.asarray(lm_indices, dtype=np.int32)
    lm_obs = np.stack(lm_rows, axis=0)  # [M, 10]
    xs = np.arange(n, dtype=np.float32)
    interp = np.empty((n, 10), dtype=np.float32)
    for c in range(10):
        interp[:, c] = np.interp(xs, obs_idx, lm_obs[:, c])

    # Light zero-lag quadratic Savitzky-Golay filter suppresses single-frame jitter without lagging head turns
    if n >= 5:
        wl = min(7, n if n % 2 == 1 else n - 1)
        if wl >= 5:
            interp = savgol_filter(interp, window_length=wl, polyorder=2, axis=0, mode="mirror").astype(np.float32)
    elif n >= 3:
        pad = 1
        padded = np.pad(interp, ((pad, pad), (0, 0)), mode="edge")
        interp = ((padded[:-2] + padded[1:-1] + padded[2:]) / 3.0).astype(np.float32)

    pts = interp.reshape(n, 5, 2)
    return [
        [[round(float(pts[i, p, 0]), 1), round(float(pts[i, p, 1]), 1)] for p in range(5)]
        for i in range(n)
    ]

