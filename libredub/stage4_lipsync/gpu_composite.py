"""Stage 4 (GPU) — 1.26x mouth-centered framing, pose-aware landmark lower-face prior, and OKLab V3_CRISP compositing."""

from __future__ import annotations

import math


def _smooth_track_bboxes(
    raw_xyxy: "np.ndarray",
    slot_width: int,
    height: int,
    x_offset: int,
) -> list[list[int]]:
    """Virtual-padded adaptive shot-envelope framing (never clamps/squishes close-up faces).

    Computes a smooth, lag-guarded square crop `[x1, y1, x2, y2]` that is allowed to extend
    outside `[0, full_w] x [0, height]` (padded with `BORDER_REFLECT_101` during crop extraction).
    This keeps close-up faces, dropped jaws, hairlines, and beards identically framed to medium
    shots without colliding with `replace_border_latents` or edge tapers.
    """
    import numpy as np
    from scipy.signal import savgol_filter

    n = len(raw_xyxy)
    raw = raw_xyxy.astype(np.float32).copy()  # [N, 4] = [x1, y1, x2, y2]
    arr = raw.copy()

    # Responsive quadratic Savitzky-Golay + light 5-frame box filter (smooth, minimal lag on nods)
    if n >= 5:
        wl = min(15, n if n % 2 == 1 else n - 1)
        wl = max(5, wl)
        arr = savgol_filter(arr, window_length=wl, polyorder=2, axis=0, mode="mirror")
    if n >= 3:
        w = min(5, n)
        pad = w // 2
        padded = np.pad(arr, ((pad, pad), (0, 0)), mode="edge")
        csum = np.cumsum(np.vstack([np.zeros((1, 4), dtype=np.float32), padded]), axis=0)
        arr = (csum[w : w + n] - csum[:n]) / float(w)

    cx = 0.5 * (arr[:, 0] + arr[:, 2])
    bw = np.maximum(16.0, arr[:, 2] - arr[:, 0])
    bh = np.maximum(16.0, arr[:, 3] - arr[:, 1])
    # Calibrated mouth-centered +6.0% y-shift and 1.26x virtual-padded square (0.84x of prior 1.50x)
    # gives teeth ~1.4-1.6x more Wan2.2 32x32 VAE latent cells for crisp individual tooth separation.
    cy = 0.5 * (arr[:, 1] + arr[:, 3]) + 0.060 * bh

    base_side = np.maximum(bw, bh) * 1.26
    req_half = np.maximum.reduce(
        [
            (cx - raw[:, 0]) + 0.14 * bh,
            (raw[:, 2] - cx) + 0.14 * bh,
            (cy - raw[:, 1]) + 0.14 * bh,
            (raw[:, 3] - cy) + 0.21 * bh,
        ]
    )
    side_arr = np.maximum(base_side, 2.0 * req_half)

    # Stabilize square scale across the shot (lock when scale variation <= 15%, else smooth smoothly)
    p5 = float(np.percentile(side_arr, 5))
    p95 = float(np.percentile(side_arr, 95))
    if p95 / max(1.0, p5) <= 1.15:
        side_smooth = np.full(n, p95, dtype=np.float32)
    else:
        if n >= 5:
            wl_s = min(21, n if n % 2 == 1 else n - 1)
            side_smooth = savgol_filter(side_arr, window_length=max(5, wl_s), polyorder=2, mode="mirror")
        else:
            side_smooth = side_arr
        # Re-enforce containment envelope after scale smoothing
        side_smooth = np.maximum(side_smooth, 2.0 * req_half)

    out_boxes: list[list[int]] = []
    for k in range(n):
        side = max(32, int(round(float(side_smooth[k]))))
        if side % 2 == 1:
            side += 1
        ix1 = int(round(float(cx[k]) - side * 0.5)) + x_offset
        iy1 = int(round(float(cy[k]) - side * 0.5))
        out_boxes.append([ix1, iy1, ix1 + side, iy1 + side])
    return out_boxes


def _crop_virtual_padded(frame_rgb: "np.ndarray", bbox: list[int], out_size: int = 512) -> "np.ndarray":
    """Extract virtual square `[x1, y1, x2, y2]` extending outside frame via BORDER_REFLECT_101."""
    import cv2

    h, w = frame_rgb.shape[:2]
    x1, y1, x2, y2 = bbox
    side = max(2, x2 - x1)
    pl = max(0, -x1)
    pt = max(0, -y1)
    pr = max(0, x2 - w)
    pb = max(0, y2 - h)
    if pl or pt or pr or pb:
        sx1, sy1 = max(0, min(w - 1, x1)), max(0, min(h - 1, y1))
        sx2, sy2 = max(sx1 + 1, min(w, x2)), max(sy1 + 1, min(h, y2))
        sub = frame_rgb[sy1:sy2, sx1:sx2]
        # Recompute exact padding relative to clamped sub-slice in case bbox is wildly off-frame
        pl = sx1 - x1
        pt = sy1 - y1
        pr = x2 - sx2
        pb = y2 - sy2
        bmode = (
            cv2.BORDER_REFLECT_101
            if max(pl, pr) < sub.shape[1] and max(pt, pb) < sub.shape[0]
            else cv2.BORDER_REPLICATE
        )
        crop = cv2.copyMakeBorder(sub, pt, pb, pl, pr, bmode)
    else:
        crop = frame_rgb[y1:y2, x1:x2]
    interp = cv2.INTER_AREA if side > out_size else cv2.INTER_CUBIC
    return cv2.resize(crop, (out_size, out_size), interpolation=interp)


def _paste_virtual_padded(
    dst_frame: "np.ndarray",
    blended_crop: "np.ndarray",
    bbox: list[int],
    alpha: float = 1.0,
    mask_u8: "np.ndarray | None" = None,
) -> None:
    """Paste a blended virtual square back into `dst_frame` in-place, slicing strictly valid in-frame pixels.

    When `mask_u8` ([512, 512] uint8) is provided, blends strictly where `mask > 0` so untouched
    eyes/hair/mics/backgrounds remain 100% bit-exact original pixels AND simultaneous adjacent
    speakers can never overwrite each other's faces.
    """
    import numpy as np

    h, w = dst_frame.shape[:2]
    x1, y1, x2, y2 = bbox
    side = max(2, x2 - x1)
    vx1, vy1 = max(0, x1), max(0, y1)
    vx2, vy2 = min(w, x2), min(h, y2)
    if vx2 <= vx1 or vy2 <= vy1:
        return

    def _resize_u8(arr: np.ndarray, size: int, *, is_mask: bool) -> np.ndarray:
        if arr.shape[0] == size and arr.shape[1] == size:
            return arr
        try:
            import cv2

            interp = cv2.INTER_AREA if arr.shape[0] > size else (cv2.INTER_LINEAR if is_mask else cv2.INTER_CUBIC)
            return cv2.resize(arr, (size, size), interpolation=interp)
        except ImportError:
            from PIL import Image

            resamp = Image.Resampling.BILINEAR if is_mask else Image.Resampling.BICUBIC
            return np.asarray(Image.fromarray(arr).resize((size, size), resample=resamp), dtype=np.uint8)

    resized = _resize_u8(blended_crop, side, is_mask=False)
    ox1, oy1 = vx1 - x1, vy1 - y1
    vh, vw = vy2 - vy1, vx2 - vx1
    patch = resized[oy1 : oy1 + vh, ox1 : ox1 + vw]

    if mask_u8 is not None:
        m_resized = _resize_u8(mask_u8, side, is_mask=True)
        m_patch = (m_resized[oy1 : oy1 + vh, ox1 : ox1 + vw].astype(np.float32) / 255.0) * float(alpha)
        m_patch = m_patch[:, :, None]
        dst_slice = dst_frame[vy1:vy2, vx1:vx2].astype(np.float32)
        dst_frame[vy1:vy2, vx1:vx2] = np.clip(
            dst_slice * (1.0 - m_patch) + patch.astype(np.float32) * m_patch, 0.0, 255.0
        ).astype(np.uint8)
    elif alpha < 0.999:
        dst_slice = dst_frame[vy1:vy2, vx1:vx2].astype(np.float32)
        dst_frame[vy1:vy2, vx1:vx2] = np.clip(
            dst_slice * (1.0 - alpha) + patch.astype(np.float32) * alpha, 0.0, 255.0
        ).astype(np.uint8)
    else:
        dst_frame[vy1:vy2, vx1:vx2] = patch


def _build_straight_alpha_frame(
    source_frame_rgb: "np.ndarray",
    blended_crop: "np.ndarray",
    bbox: list[int],
    alpha: float = 1.0,
    mask_u8: "np.ndarray | None" = None,
) -> "np.ndarray":
    """Build a full-resolution RGBA uint8 frame for straight-alpha ProRes 4444 NLE overlays.

    Keeps un-multiplied RGB strictly where `alpha > 0` (plus a small 4 px DCT-safe margin around
    the feathered border so ProRes 4444 8x8 blocks never bleed black into semi-transparent edges)
    and zeroes RGB everywhere else. This gives zero dark halo under Resolve/Premiere Straight
    alpha, shows only the mouth cutout in NLE thumbnails/solo view, and shrinks `.mov` size ~4-5x.
    """
    import numpy as np

    h, w = source_frame_rgb.shape[:2]
    rgba = np.zeros((h, w, 4), dtype=np.uint8)

    x1, y1, x2, y2 = bbox
    side = max(2, x2 - x1)
    vx1, vy1 = max(0, x1), max(0, y1)
    vx2, vy2 = min(w, x2), min(h, y2)
    if vx2 <= vx1 or vy2 <= vy1:
        return rgba

    def _resize_u8(arr: np.ndarray, size: int, *, is_mask: bool) -> np.ndarray:
        if arr.shape[0] == size and arr.shape[1] == size:
            return arr
        try:
            import cv2

            interp = cv2.INTER_AREA if arr.shape[0] > size else (cv2.INTER_LINEAR if is_mask else cv2.INTER_CUBIC)
            return cv2.resize(arr, (size, size), interpolation=interp)
        except ImportError:
            from PIL import Image

            resamp = Image.Resampling.BILINEAR if is_mask else Image.Resampling.BICUBIC
            return np.asarray(Image.fromarray(arr).resize((size, size), resample=resamp), dtype=np.uint8)

    resized = _resize_u8(blended_crop, side, is_mask=False)
    ox1, oy1 = vx1 - x1, vy1 - y1
    vh, vw = vy2 - vy1, vx2 - vx1
    rgb_patch = resized[oy1 : oy1 + vh, ox1 : ox1 + vw]

    if mask_u8 is not None:
        m_resized = _resize_u8(mask_u8, side, is_mask=True)
        m_patch = np.clip(
            np.round(m_resized[oy1 : oy1 + vh, ox1 : ox1 + vw].astype(np.float32) * float(alpha)),
            0.0,
            255.0,
        ).astype(np.uint8)
        rgba[vy1:vy2, vx1:vx2, 3] = m_patch
        # Keep un-multiplied RGB within a 4 px dilation of active alpha so 8x8 ProRes DCT blocks
        # never pull black into feathered edges, while keeping the rest of the frame pure [0,0,0,0].
        active = m_patch > 0
        if np.any(active):
            keep = active.copy()
            pad_r = 4
            for dy in range(-pad_r, pad_r + 1):
                for dx in range(-pad_r, pad_r + 1):
                    if dx == 0 and dy == 0:
                        continue
                    sy0 = max(0, -dy)
                    sy1 = vh - max(0, dy)
                    sx0 = max(0, -dx)
                    sx1 = vw - max(0, dx)
                    ty0 = max(0, dy)
                    ty1 = vh - max(0, -dy)
                    tx0 = max(0, dx)
                    tx1 = vw - max(0, -dx)
                    keep[ty0:ty1, tx0:tx1] |= active[sy0:sy1, sx0:sx1]
            dst_rgb = np.zeros_like(rgb_patch)
            dst_rgb[keep] = rgb_patch[keep]
            rgba[vy1:vy2, vx1:vx2, :3] = dst_rgb
    else:
        a_val = int(round(max(0.0, min(1.0, float(alpha))) * 255.0))
        if a_val > 0:
            rgba[vy1:vy2, vx1:vx2, :3] = rgb_patch
            rgba[vy1:vy2, vx1:vx2, 3] = a_val
    return rgba


# ==============================================================================
# GPU POST-PROCESSING v3:
#   1. Confidence-Weighted Local OKLab Illumination Match (zero dark-wall halo)
#   2. Model-Driven Soft Residual Change-Map Gating (zero hardcoded anatomy, mic-safe)
#   3. Frame-Border-Aware Edge Taper (zero fade on video edges)
#   4. 4-Level GPU Laplacian Pyramid Multi-Band Blending
# ==============================================================================
_GAUSS_KERNEL_CACHE: dict[tuple[float, int, str], tuple] = {}


def _gauss_blur_gpu(x, sigma: float):
    """Fast separable 1D Gaussian blur on [B, C, H, W] GPU tensor with cached kernels."""
    import torch
    import torch.nn.functional as F

    if sigma < 0.35:
        return x
    radius = max(1, int(math.ceil(3.0 * sigma)))
    c = int(x.shape[1])
    key = (round(float(sigma), 4), c, str(x.device))
    cached = _GAUSS_KERNEL_CACHE.get(key)
    if cached is None:
        xs = torch.arange(-radius, radius + 1, dtype=torch.float32, device=x.device)
        k1d = torch.exp(-0.5 * (xs / max(1e-4, sigma)) ** 2)
        k1d = k1d / k1d.sum()
        kh = k1d.view(1, 1, 1, -1).expand(c, 1, 1, -1).contiguous()
        kv = k1d.view(1, 1, -1, 1).expand(c, 1, -1, 1).contiguous()
        _GAUSS_KERNEL_CACHE[key] = (kh, kv, radius)
    else:
        kh, kv, radius = cached
    x = F.pad(x, (radius, radius, 0, 0), mode="reflect")
    x = F.conv2d(x, kh, groups=c)
    x = F.pad(x, (0, 0, radius, radius), mode="reflect")
    return F.conv2d(x, kv, groups=c)


def _srgb_to_oklab_gpu(rgb):
    """Exact IEC 61966-2-1 sRGB [T, 3, H, W] in [0, 1] -> perceptual OKLab."""
    import torch

    rgb = rgb.clamp(0.0, 1.0)
    lin = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055).clamp(min=1e-7).pow(2.4))
    r, g, b = lin[:, 0:1], lin[:, 1:2], lin[:, 2:3]
    l_ = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).clamp(min=1e-7).pow(1.0 / 3.0)
    m_ = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).clamp(min=1e-7).pow(1.0 / 3.0)
    s_ = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).clamp(min=1e-7).pow(1.0 / 3.0)
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    A = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    B = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return torch.cat([L, A, B], dim=1)


def _oklab_to_srgb_gpu(lab):
    """Exact perceptual OKLab [T, 3, H, W] -> IEC 61966-2-1 sRGB in [0, 1]."""
    import torch

    L, A, B = lab[:, 0:1], lab[:, 1:2], lab[:, 2:3]
    l_ = (L + 0.3963377774 * A + 0.2158037573 * B).clamp(min=0.0)
    m_ = (L - 0.1055613458 * A - 0.0638541728 * B).clamp(min=0.0)
    s_ = (L - 0.0894841775 * A - 1.2914855480 * B).clamp(min=0.0)
    l, m, s = l_ * l_ * l_, m_ * m_ * m_, s_ * s_ * s_
    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    lin = torch.cat([r, g, b], dim=1).clamp(0.0, 1.0)
    return torch.where(
        lin <= 0.0031308, 12.92 * lin, 1.055 * lin.clamp(min=1e-7).pow(1.0 / 2.4) - 0.055
    ).clamp(0.0, 1.0)


def _build_edge_tapers_gpu(bboxes: list[list[int]], full_w: int, full_h: int, size: int = 512, device="cuda:0"):
    """Build per-frame [T, 1, S, S] cosine border taper (0 on interior tile edges, 1 on frame-clipped edges)."""
    import torch

    margin = max(16.0, size * 0.085)
    coord = torch.arange(size, dtype=torch.float32, device=device)
    d_l_base = coord.view(1, 1, 1, size)
    d_r_base = (size - 1.0 - coord).view(1, 1, 1, size)
    d_t_base = coord.view(1, 1, size, 1)
    d_b_base = (size - 1.0 - coord).view(1, 1, size, 1)

    t_l = torch.tensor([b[0] <= 0 for b in bboxes], dtype=torch.bool, device=device).view(-1, 1, 1, 1)
    t_t = torch.tensor([b[1] <= 0 for b in bboxes], dtype=torch.bool, device=device).view(-1, 1, 1, 1)
    t_r = torch.tensor([b[2] >= full_w for b in bboxes], dtype=torch.bool, device=device).view(-1, 1, 1, 1)
    t_b = torch.tensor([b[3] >= full_h for b in bboxes], dtype=torch.bool, device=device).view(-1, 1, 1, 1)

    m_t = torch.tensor(margin, dtype=torch.float32, device=device)
    dl = torch.where(t_l, m_t, d_l_base)
    dr = torch.where(t_r, m_t, d_r_base)
    dt = torch.where(t_t, m_t, d_t_base)
    db = torch.where(t_b, m_t, d_b_base)

    d_min = torch.minimum(torch.minimum(dl, dr), torch.minimum(dt, db)).clamp(0.0, margin)
    return 0.5 * (1.0 - torch.cos(math.pi * d_min / margin))


def _normalize_landmarks_5x2(lm) -> "np.ndarray | None":
    """Parse one frame's 5 facial landmarks (shape `(5, 2)` or flat 10) into float32 `(5, 2)`."""
    import numpy as np

    if lm is None:
        return None
    try:
        arr = np.asarray(lm, dtype=np.float32).reshape(-1)
    except Exception:
        return None
    if arr.size != 10 or not np.all(np.isfinite(arr)):
        return None
    return arr.reshape(5, 2)


def _default_lower_face_prior_row() -> list[float]:
    """Centered upright lower-face capsule parameters for 1.26x mouth-centered crops without landmarks."""
    # [ox, oy, ux, uy, vx, vy, inv_d, c_lat, r_lat, c_down, r_down, eye_lo, eye_hi]
    return [0.50, 0.69, 1.0, 0.0, 0.0, 1.0, 1.0 / 0.32, 0.0, 0.72, 0.22, 0.58, -0.78, -0.58]


def _compute_lower_face_prior_params(
    bboxes: list[list[int]] | None,
    landmarks: list | None = None,
    *,
    num_frames: int | None = None,
) -> "np.ndarray":
    """Compute per-frame `[T, 13]` pose-aware lower-face prior geometry in normalized `[0, 1]` crop space.

    Maps each frame's 5 RetinaFace landmarks `(eye0, eye1, nose, mouth0, mouth1)` from full-frame
    coordinates into its virtual-padded square `bbox = [x1, y1, x2, y2]` and builds an orthonormal
    head-aligned frame `(u_right, u_down)` anchored at `mouth_mid` with scale `d_em = ||mouth_mid - eye_mid||`:
      - Follows head roll/tilt cleanly (protects both eyes even under strong roll).
      - Adapts asymmetrically to 3/4 and 90-degree side profiles using nose lateral protrusion (`yaw`).
      - Covers mouth, philtrum, nasolabial folds, chin, beards/mustaches, and wide jaw drops (`s_down <= +0.80`
        core, soft feather to `+0.96`), while excluding eyes, glasses, cheekbones, ears, and lower neck.
      - Falls back cleanly to `_default_lower_face_prior_row()` when landmarks are missing or degenerate.
    """
    import numpy as np

    n = int(num_frames) if num_frames is not None else (len(bboxes) if bboxes is not None else 0)
    if n <= 0:
        return np.zeros((0, 13), dtype=np.float32)

    default_row = _default_lower_face_prior_row()
    rows: list[list[float]] = []

    for k in range(n):
        bbox = bboxes[k] if (bboxes is not None and k < len(bboxes)) else None
        lm_raw = landmarks[k] if (landmarks is not None and k < len(landmarks)) else None
        pts_full = _normalize_landmarks_5x2(lm_raw)
        if bbox is None or len(bbox) < 4 or pts_full is None:
            rows.append(default_row)
            continue

        x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        side = max(2.0, x2 - x1)
        pts = np.empty((5, 2), dtype=np.float32)
        pts[:, 0] = (pts_full[:, 0] - x1) / side
        pts[:, 1] = (pts_full[:, 1] - y1) / side

        eye_mid = 0.5 * (pts[0] + pts[1])
        nose = pts[2]
        mouth_mid = 0.5 * (pts[3] + pts[4])
        vx_raw = float(mouth_mid[0] - eye_mid[0])
        vy_raw = float(mouth_mid[1] - eye_mid[1])
        d_em = math.hypot(vx_raw, vy_raw)

        # Reject collapsed/corrupted or wildly off-crop landmark detections -> clean fallback
        if (
            not (0.08 <= d_em <= 0.75)
            or not (-0.25 <= float(mouth_mid[0]) <= 1.25)
            or not (-0.25 <= float(mouth_mid[1]) <= 1.25)
            or not (-0.25 <= float(eye_mid[0]) <= 1.25)
            or not (-0.25 <= float(eye_mid[1]) <= 1.25)
        ):
            rows.append(default_row)
            continue

        # Orthonormal head-aligned axes: u_down (eyes -> mouth), u_right (viewer-right when upright)
        vx = vx_raw / d_em
        vy = vy_raw / d_em
        ux = vy
        uy = -vx
        inv_d = 1.0 / d_em

        ox = float(mouth_mid[0])
        oy = float(mouth_mid[1])

        def _proj(pt) -> tuple[float, float]:
            dx_p = float(pt[0]) - ox
            dy_p = float(pt[1]) - oy
            return (dx_p * ux + dy_p * uy) * inv_d, (dx_p * vx + dy_p * vy) * inv_d

        n_lat, n_down = _proj(nose)
        m0_lat, _ = _proj(pts[3])
        m1_lat, _ = _proj(pts[4])
        m_lo = min(m0_lat, m1_lat)
        m_hi = max(m0_lat, m1_lat)

        # Clamp vertical nose anchor to realistic anatomical range so eyes stay strictly protected
        n_down_c = max(-0.62, min(-0.25, n_down))
        yaw = max(-1.0, min(1.0, n_lat / 0.45))

        # Yaw-aware lateral envelope:
        #   - Covers mouth corners + nasolabial folds + jaw on both sides
        #   - Boosts back cheek/jaw coverage when turned into 3/4 or 90-degree profile
        #   - Tracks protruding lips/chin past nose tip on the facing side
        back_boost_l = 0.28 * max(0.0, yaw)
        back_boost_r = 0.28 * max(0.0, -yaw)
        lat_lo = min(m_lo - 0.30 - back_boost_l, n_lat - 0.18)
        lat_hi = max(m_hi + 0.30 + back_boost_r, n_lat + 0.18)
        lat_lo = max(-1.05, min(-0.35, lat_lo))
        lat_hi = min(1.05, max(0.35, lat_hi))

        top_inner = min(-0.26, n_down_c + 0.10)
        bot_inner = 0.80  # full core down through chin, beards, and wide jaw drops

        c_lat = 0.5 * (lat_lo + lat_hi)
        r_lat = max(0.35, 0.5 * (lat_hi - lat_lo))
        c_down = 0.5 * (top_inner + bot_inner)
        r_down = max(0.35, 0.5 * (bot_inner - top_inner))

        rows.append([ox, oy, ux, uy, vx, vy, inv_d, c_lat, r_lat, c_down, r_down, -0.74, -0.56])

    return np.asarray(rows, dtype=np.float32)


def _build_lower_face_prior_np(
    bboxes: list[list[int]] | None,
    landmarks: list | None = None,
    *,
    size: int = 512,
    num_frames: int | None = None,
) -> "np.ndarray":
    """Evaluate pose-aware soft lower-face prior `[T, 1, S, S]` float32 in pure NumPy."""
    import numpy as np

    params = _compute_lower_face_prior_params(bboxes, landmarks, num_frames=num_frames)
    t = int(params.shape[0])
    s = int(size)
    if t == 0:
        return np.zeros((0, 1, s, s), dtype=np.float32)

    coords = (np.arange(s, dtype=np.float32) + 0.5) / float(s)
    gx = coords.reshape(1, 1, 1, s)
    gy = coords.reshape(1, 1, s, 1)

    p = params.reshape(t, 13, 1, 1)
    ox, oy = p[:, 0:1], p[:, 1:2]
    ux, uy = p[:, 2:3], p[:, 3:4]
    vx, vy = p[:, 4:5], p[:, 5:6]
    inv_d = p[:, 6:7]
    c_lat, r_lat = p[:, 7:8], p[:, 8:9]
    c_down, r_down = p[:, 9:10], p[:, 10:11]
    eye_lo, eye_hi = p[:, 11:12], p[:, 12:13]

    dx = gx - ox
    dy = gy - oy
    s_lat = (dx * ux + dy * uy) * inv_d
    s_down = (dx * vx + dy * vy) * inv_d

    v_rel = (s_down - c_down) / r_down
    t_chin = np.clip((v_rel + 0.20) / 1.20, 0.0, 1.0)
    t_top = np.clip((-v_rel - 0.20) / 0.80, 0.0, 1.0)
    width_scale = 1.0 - 0.22 * np.power(t_chin, 1.5) - 0.14 * np.power(t_top, 1.5)
    u_rel = (s_lat - c_lat) / (r_lat * width_scale)

    dist = np.power(np.power(np.abs(u_rel), 2.6) + np.power(np.abs(v_rel), 2.6) + 1e-8, 1.0 / 2.6)
    t_env = np.clip((1.28 - dist) / 0.28, 0.0, 1.0)
    env = t_env * t_env * (3.0 - 2.0 * t_env)

    t_eye = np.clip((s_down - eye_lo) / (eye_hi - eye_lo), 0.0, 1.0)
    eye_guard = t_eye * t_eye * (3.0 - 2.0 * t_eye)
    return (env * eye_guard).astype(np.float32)


def _build_lower_face_prior_gpu(
    bboxes: list[list[int]] | None,
    landmarks: list | None = None,
    *,
    size: int = 512,
    device="cuda:0",
    num_frames: int | None = None,
):
    """Build per-frame `[T, 1, S, S]` pose-aware soft lower-face prior directly on GPU (matches `_build_lower_face_prior_np`)."""
    import torch

    params = _compute_lower_face_prior_params(bboxes, landmarks, num_frames=num_frames)
    t = int(params.shape[0])
    s = int(size)
    if t == 0:
        return torch.zeros((0, 1, s, s), dtype=torch.float32, device=device)

    coords = (torch.arange(s, dtype=torch.float32, device=device) + 0.5) / float(s)
    gx = coords.view(1, 1, 1, s)
    gy = coords.view(1, 1, s, 1)

    p = torch.from_numpy(params).to(device=device, dtype=torch.float32).view(t, 13, 1, 1)
    ox, oy = p[:, 0:1], p[:, 1:2]
    ux, uy = p[:, 2:3], p[:, 3:4]
    vx, vy = p[:, 4:5], p[:, 5:6]
    inv_d = p[:, 6:7]
    c_lat, r_lat = p[:, 7:8], p[:, 8:9]
    c_down, r_down = p[:, 9:10], p[:, 10:11]
    eye_lo, eye_hi = p[:, 11:12], p[:, 12:13]

    dx = gx - ox
    dy = gy - oy
    s_lat = (dx * ux + dy * uy) * inv_d
    s_down = (dx * vx + dy * vy) * inv_d

    v_rel = (s_down - c_down) / r_down
    t_chin = ((v_rel + 0.20) / 1.20).clamp(0.0, 1.0)
    t_top = ((-v_rel - 0.20) / 0.80).clamp(0.0, 1.0)
    width_scale = 1.0 - 0.22 * t_chin.pow(1.5) - 0.14 * t_top.pow(1.5)
    u_rel = (s_lat - c_lat) / (r_lat * width_scale)

    dist = (u_rel.abs().pow(2.6) + v_rel.abs().pow(2.6) + 1e-8).pow(1.0 / 2.6)
    t_env = ((1.28 - dist) / 0.28).clamp(0.0, 1.0)
    env = t_env * t_env * (3.0 - 2.0 * t_env)

    t_eye = ((s_down - eye_lo) / (eye_hi - eye_lo)).clamp(0.0, 1.0)
    eye_guard = t_eye * t_eye * (3.0 - 2.0 * t_eye)
    return env * eye_guard


def _gpu_seamless_composite_batch(gen_tchw, ref_tchw, edge_taper, lower_face_prior=None):
    """V3_CRISP pose-aware landmark-gated GPU compositing -> (blended_u8 [T, H, W, 3], mask_u8 [T, H, W]):
      1. Gentle confidence-weighted OKLab illumination match (prevents dark-mic/beard glare leaks)
      2. Pose-aware lower-face prior intersected with tightened OKLab residual change gate
         (keeps eyes/blinks/glasses/ears/cheeks/neck untouched, mic/hand-safe, zero 50/50 beard ghosting)
      3. Compact 2-band frequency split (smooth illumination + crisp high-frequency edges) with
         smooth `< 0.02` alpha tail zeroing for compact ProRes 4444 overlays
      4. Returns outer mask so untouched pixels stay 100% bit-exact original (simultaneous-speaker safe)
    """
    import torch
    import torch.nn.functional as F

    T, _, S, _ = gen_tchw.shape
    if lower_face_prior is None:
        lower_face_prior = _build_lower_face_prior_gpu(
            None, None, size=S, device=gen_tchw.device, num_frames=T
        )

    gen_lab = _srgb_to_oklab_gpu(gen_tchw)
    ref_lab = _srgb_to_oklab_gpu(ref_tchw)

    # 1. Gentle confidence-weighted local+global OKLab illumination match (no glare near dark mics/chin)
    sigma_lp = S / 96.0  # ~5.3px at 512
    g_lp = _gauss_blur_gpu(gen_lab, sigma_lp)
    r_lp = _gauss_blur_gpu(ref_lab, sigma_lp)
    d0 = g_lp - r_lp
    struct_d = torch.sqrt(d0[:, 0:1] ** 2 + (1.5 * d0[:, 1:2]) ** 2 + (1.5 * d0[:, 2:3]) ** 2 + 1e-8)

    w_static = torch.exp(-(struct_d / 0.030) ** 2)
    ds = max(32, S // 4)
    w_ds = F.interpolate(w_static, size=(ds, ds), mode="area")
    delta_ds = F.interpolate(w_static * (ref_lab - gen_lab), size=(ds, ds), mode="area")
    sig_color_ds = ds / 5.5
    num = _gauss_blur_gpu(delta_ds, sig_color_ds)
    den = _gauss_blur_gpu(w_ds, sig_color_ds).clamp(min=1e-4)
    color_shift = F.interpolate(num / den, size=(S, S), mode="bilinear", align_corners=False)
    color_shift[:, 0:1].clamp_(-0.055, 0.055)
    color_shift[:, 1:3].clamp_(-0.040, 0.040)

    matched_lab = gen_lab + color_shift
    matched_rgb = _oklab_to_srgb_gpu(matched_lab)

    # 2. Tightened OKLab residual change gate intersected with pose-aware lower-face prior
    gm_lp = _gauss_blur_gpu(matched_lab, sigma_lp)
    d2 = gm_lp - r_lp
    change = torch.sqrt(d2[:, 0:1] ** 2 + (1.5 * d2[:, 1:2]) ** 2 + (1.5 * d2[:, 2:3]) ** 2 + 1e-8)
    lo, hi = 0.022, 0.046
    raw_gate = ((change - lo) / (hi - lo)).clamp(0.0, 1.0)
    raw_gate = raw_gate * raw_gate * (3.0 - 2.0 * raw_gate)
    raw_gate = raw_gate * lower_face_prior

    g_ds = F.interpolate(raw_gate, size=(ds, ds), mode="bilinear", align_corners=False)
    g_ds = _gauss_blur_gpu(g_ds, sigma=max(0.7, ds / 140.0))
    g_ds = ((g_ds - 0.12) / 0.88).clamp(0.0, 1.0)
    dil_r = max(2, int(round(ds * 0.036)))
    g_dil = F.max_pool2d(g_ds, kernel_size=2 * dil_r + 1, stride=1, padding=dil_r)

    # Light 3-frame max+avg stabilizer: eliminates flicker WITHOUT shrinking peak syllables or smearing beard
    if T >= 3:
        gf = g_dil.view(T, 1, ds * ds).permute(2, 1, 0)
        gf_pad = F.pad(gf, (1, 1), mode="replicate")
        gf_max = F.max_pool1d(gf_pad, kernel_size=3, stride=1)
        gf_avg = F.avg_pool1d(gf_pad, kernel_size=3, stride=1)
        g_stab = (0.5 * gf_max + 0.5 * gf_avg).permute(2, 1, 0).view(T, 1, ds, ds)
    else:
        g_stab = g_dil

    m_hi = (
        F.interpolate(
            (_gauss_blur_gpu(g_stab, sigma=max(1.0, ds * 0.015)) * 1.25).clamp(0.0, 1.0),
            size=(S, S),
            mode="bilinear",
            align_corners=False,
        )
        * edge_taper
        * lower_face_prior
    )
    m_lo = (
        F.interpolate(
            (_gauss_blur_gpu(g_stab, sigma=max(1.8, ds * 0.030)) * 1.15).clamp(0.0, 1.0),
            size=(S, S),
            mode="bilinear",
            align_corners=False,
        )
        * edge_taper
        * lower_face_prior
    )

    # Smoothly zero negligible alpha tails (< 0.02) so ProRes 4444 overlays stay crisp and compact
    alpha_floor = 0.02
    inv_floor = 1.0 / (1.0 - alpha_floor)
    m_hi = ((m_hi - alpha_floor) * inv_floor).clamp(0.0, 1.0)
    m_lo = ((m_lo - alpha_floor) * inv_floor).clamp(0.0, 1.0)

    # 3. 2-Band Frequency Split (smooth illumination blend + crisp high-frequency beard/skin/mic detail)
    sig_split = S / 42.0  # ~12.2px at 512
    g_lo_rgb = _gauss_blur_gpu(matched_rgb, sig_split)
    r_lo_rgb = _gauss_blur_gpu(ref_tchw, sig_split)
    cur = (m_lo * g_lo_rgb + (1.0 - m_lo) * r_lo_rgb) + (
        m_hi * (matched_rgb - g_lo_rgb) + (1.0 - m_hi) * (ref_tchw - r_lo_rgb)
    )

    blended_u8 = (cur.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous()
    outer_mask = torch.maximum(m_lo, m_hi)[:, 0]
    mask_u8 = (outer_mask.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).contiguous()
    return blended_u8, mask_u8


def _gpu_seamless_composite_span_gpu(
    gen_u8_tchw_gpu,
    ref_u8_list: list,
    span_bboxes: list[list[int]],
    full_w: int,
    full_h: int,
    *,
    span_landmarks: list | None = None,
    batch_size: int = 64,
    overlap: int = 2,
) -> tuple[list, list]:
    """Zero-roundtrip V3_CRISP compositing taking `[N, 3, S, S]` uint8 directly on GPU from VAE decode."""
    import numpy as np
    import torch

    n = min(int(gen_u8_tchw_gpu.shape[0]), len(ref_u8_list), len(span_bboxes))
    if n == 0:
        return [], []
    dev = gen_u8_tchw_gpu.device
    size = int(gen_u8_tchw_gpu.shape[2])
    out: list[np.ndarray] = []
    out_masks: list[np.ndarray] = []
    pos = 0
    with torch.inference_mode():
        while pos < n:
            end = min(n, pos + batch_size)
            pad_s = max(0, pos - overlap)
            pad_e = min(n, end + overlap)
            g_t = gen_u8_tchw_gpu[pad_s:pad_e].to(dtype=torch.float32) * (1.0 / 255.0)
            r_arr = np.stack(ref_u8_list[pad_s:pad_e], axis=0)
            r_t = torch.from_numpy(r_arr).to(device=dev, dtype=torch.float32, non_blocking=True).permute(0, 3, 1, 2) * (1.0 / 255.0)
            batch_bboxes = span_bboxes[pad_s:pad_e]
            batch_lm = span_landmarks[pad_s:pad_e] if span_landmarks is not None else None
            edge_t = _build_edge_tapers_gpu(batch_bboxes, full_w, full_h, size=size, device=dev)
            prior_t = _build_lower_face_prior_gpu(batch_bboxes, batch_lm, size=size, device=dev)
            blended_t, mask_t = _gpu_seamless_composite_batch(g_t, r_t, edge_t, lower_face_prior=prior_t)
            keep_l = pos - pad_s
            keep_r = keep_l + (end - pos)
            blended_u8 = blended_t[keep_l:keep_r].cpu().numpy()
            mask_u8 = mask_t[keep_l:keep_r].cpu().numpy()
            for j in range(blended_u8.shape[0]):
                out.append(blended_u8[j])
                out_masks.append(mask_u8[j])
            del g_t, r_t, edge_t, prior_t, blended_t, mask_t
            pos = end
    return out, out_masks
