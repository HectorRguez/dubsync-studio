"""Stage 5 (GPU) — 1.26x mouth-centered framing, bbox smoothing, and eye-protected OKLab V3_CRISP compositing."""

from __future__ import annotations

import math
import time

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
    import cv2
    import numpy as np

    h, w = dst_frame.shape[:2]
    x1, y1, x2, y2 = bbox
    side = max(2, x2 - x1)
    vx1, vy1 = max(0, x1), max(0, y1)
    vx2, vy2 = min(w, x2), min(h, y2)
    if vx2 <= vx1 or vy2 <= vy1:
        return
    interp = cv2.INTER_AREA if blended_crop.shape[0] > side else cv2.INTER_CUBIC
    resized = cv2.resize(blended_crop, (side, side), interpolation=interp)
    ox1, oy1 = vx1 - x1, vy1 - y1
    vh, vw = vy2 - vy1, vx2 - vx1
    patch = resized[oy1 : oy1 + vh, ox1 : ox1 + vw]

    if mask_u8 is not None:
        m_interp = cv2.INTER_AREA if mask_u8.shape[0] > side else cv2.INTER_LINEAR
        m_resized = cv2.resize(mask_u8, (side, side), interpolation=m_interp)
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

    Keeps un-multiplied source/blended RGB (never black) under the feathered alpha border so
    DaVinci Resolve and Adobe Premiere Pro composite the mouth patch with zero dark edge halo.
    """
    import numpy as np

    h, w = source_frame_rgb.shape[:2]
    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = source_frame_rgb
    rgba[:, :, 3] = 0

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
    rgba[vy1:vy2, vx1:vx2, :3] = resized[oy1 : oy1 + vh, ox1 : ox1 + vw]

    if mask_u8 is not None:
        m_resized = _resize_u8(mask_u8, side, is_mask=True)
        m_patch = np.clip(
            np.round(m_resized[oy1 : oy1 + vh, ox1 : ox1 + vw].astype(np.float32) * float(alpha)),
            0.0,
            255.0,
        ).astype(np.uint8)
        rgba[vy1:vy2, vx1:vx2, 3] = m_patch
    else:
        rgba[vy1:vy2, vx1:vx2, 3] = int(round(max(0.0, min(1.0, float(alpha))) * 255.0))
    return rgba


# ==============================================================================
# STAGE 4 GPU POST-PROCESSING v3:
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


def _gpu_seamless_composite_batch(gen_tchw, ref_tchw, edge_taper):
    """V3_CRISP non-hardcoded GPU compositing -> (blended_u8 [T, H, W, 3], mask_u8 [T, H, W]):
      1. Gentle confidence-weighted OKLab illumination match (prevents dark-mic/beard glare leaks)
      2. Saturated solid-core residual change gate + 3-frame max+avg stabilizer (zero 50/50 beard ghosting)
      3. 2-band frequency split (smooth lighting + razor-crisp high-frequency edges)
      4. Returns outer mask so untouched pixels stay 100% bit-exact original (simultaneous-speaker safe)
    """
    import torch
    import torch.nn.functional as F

    T, _, S, _ = gen_tchw.shape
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

    # 2. Saturated solid-core residual change gate + upper-face eye/blink protection
    #    Our 1.26x mouth-centered framing places eyes strictly in y <= 0.40 and lips/mustache/chin in y >= 0.54;
    #    protecting y <= 0.42 keeps original blinks, eyelashes, eyebrows, and glasses 100% bit-exact.
    gm_lp = _gauss_blur_gpu(matched_lab, sigma_lp)
    d2 = gm_lp - r_lp
    change = torch.sqrt(d2[:, 0:1] ** 2 + (1.5 * d2[:, 1:2]) ** 2 + (1.5 * d2[:, 2:3]) ** 2 + 1e-8)
    lo, hi = 0.020, 0.044
    raw_gate = ((change - lo) / (hi - lo)).clamp(0.0, 1.0)
    raw_gate = raw_gate * raw_gate * (3.0 - 2.0 * raw_gate)

    y_norm = torch.linspace(0.0, 1.0, S, device=gen_tchw.device, dtype=torch.float32).view(1, 1, S, 1)
    y_raw_ramp = ((y_norm - 0.42) / 0.10).clamp(0.0, 1.0)
    y_raw_ramp = y_raw_ramp * y_raw_ramp * (3.0 - 2.0 * y_raw_ramp)
    raw_gate = raw_gate * y_raw_ramp

    g_ds = F.interpolate(raw_gate, size=(ds, ds), mode="bilinear", align_corners=False)
    g_ds = _gauss_blur_gpu(g_ds, sigma=max(0.7, ds / 140.0))
    g_ds = ((g_ds - 0.12) / 0.88).clamp(0.0, 1.0)
    dil_r = max(3, int(round(ds * 0.068)))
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

    y_post_ramp = ((y_norm - 0.40) / 0.10).clamp(0.0, 1.0)
    y_post_ramp = y_post_ramp * y_post_ramp * (3.0 - 2.0 * y_post_ramp)

    m_hi = (
        F.interpolate(
            (_gauss_blur_gpu(g_stab, sigma=max(1.4, ds * 0.024)) * 1.35).clamp(0.0, 1.0),
            size=(S, S),
            mode="bilinear",
            align_corners=False,
        )
        * edge_taper
        * y_post_ramp
    )
    m_lo = (
        F.interpolate(
            (_gauss_blur_gpu(g_stab, sigma=max(2.8, ds * 0.052)) * 1.20).clamp(0.0, 1.0),
            size=(S, S),
            mode="bilinear",
            align_corners=False,
        )
        * edge_taper
        * y_post_ramp
    )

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


def _gpu_seamless_composite_span(
    gen_u8_list: list,
    ref_u8_list: list,
    span_bboxes: list[list[int]],
    full_w: int,
    full_h: int,
    *,
    batch_size: int = 64,
    overlap: int = 2,
) -> tuple[list, list]:
    """Apply V3_CRISP GPU compositing across a full span with overlapped batches -> (blended_list, mask_list)."""
    import numpy as np
    import torch

    n = min(len(gen_u8_list), len(ref_u8_list), len(span_bboxes))
    if n == 0:
        return [], []
    out: list[np.ndarray] = []
    out_masks: list[np.ndarray] = []
    pos = 0
    with torch.inference_mode():
        while pos < n:
            end = min(n, pos + batch_size)
            pad_s = max(0, pos - overlap)
            pad_e = min(n, end + overlap)
            g_arr = np.stack(gen_u8_list[pad_s:pad_e], axis=0)
            r_arr = np.stack(ref_u8_list[pad_s:pad_e], axis=0)
            g_t = torch.from_numpy(g_arr).to(device="cuda:0", dtype=torch.float32, non_blocking=True).permute(0, 3, 1, 2) * (1.0 / 255.0)
            r_t = torch.from_numpy(r_arr).to(device="cuda:0", dtype=torch.float32, non_blocking=True).permute(0, 3, 1, 2) * (1.0 / 255.0)
            edge_t = _build_edge_tapers_gpu(span_bboxes[pad_s:pad_e], full_w, full_h, size=int(g_t.shape[2]))
            blended_t, mask_t = _gpu_seamless_composite_batch(g_t, r_t, edge_t)
            blended_u8 = blended_t.cpu().numpy()
            mask_u8 = mask_t.cpu().numpy()
            keep_l = pos - pad_s
            keep_r = keep_l + (end - pos)
            for j in range(keep_l, keep_r):
                out.append(blended_u8[j])
                out_masks.append(mask_u8[j])
            del g_t, r_t, edge_t, blended_t, mask_t
            pos = end
    return out, out_masks


def _gpu_seamless_composite_span_gpu(
    gen_u8_tchw_gpu,
    ref_u8_list: list,
    span_bboxes: list[list[int]],
    full_w: int,
    full_h: int,
    *,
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
            edge_t = _build_edge_tapers_gpu(span_bboxes[pad_s:pad_e], full_w, full_h, size=size, device=dev)
            blended_t, mask_t = _gpu_seamless_composite_batch(g_t, r_t, edge_t)
            keep_l = pos - pad_s
            keep_r = keep_l + (end - pos)
            blended_u8 = blended_t[keep_l:keep_r].cpu().numpy()
            mask_u8 = mask_t[keep_l:keep_r].cpu().numpy()
            for j in range(blended_u8.shape[0]):
                out.append(blended_u8[j])
                out_masks.append(mask_u8[j])
            del g_t, r_t, edge_t, blended_t, mask_t
            pos = end
    return out, out_masks


# ==============================================================================
# STAGE 4 ENGINE CORE: FastDiT + Chunked Causal Streaming Wan2.2_VAE
