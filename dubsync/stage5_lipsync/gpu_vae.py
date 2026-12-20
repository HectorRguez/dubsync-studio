"""Stage 5 (GPU) — Bit-exact chunked Wan2.2_VAE encode and streaming chunk_t=4 decode."""

from __future__ import annotations

import sys
import time

from dubsync.stage5_lipsync.gpu_composite import _gpu_seamless_composite_span

def _fast_vae_encode_gpu(vae, video_bcthw, *, chunk_frames: int = 32):
    """Bit-exact chunked GPU-only Wan2.2_VAE encode (0 CPU copies, 0 O(N^2) cat, 0 PIL overhead)."""
    import torch

    sys.path.insert(0, "/opt/TBDub")
    from diffsynth.models.wan_video_vae import patchify

    m = vae.model
    m.clear_cache()
    x = patchify(video_bcthw, patch_size=2)
    t = int(x.shape[2])
    outs = []
    m._enc_conv_idx = [0]
    out0, m._enc_feat_map, m._enc_conv_idx = m.encoder(
        x[:, :, :1], feat_cache=m._enc_feat_map, feat_idx=m._enc_conv_idx
    )
    outs.append(out0)
    pos = 1
    while pos < t:
        end = min(t, pos + chunk_frames)
        # Ensure chunk length is a multiple of 4 (except possible final remainder, though TBDub always has 4k+1)
        m._enc_conv_idx = [0]
        out_c, m._enc_feat_map, m._enc_conv_idx = m.encoder(
            x[:, :, pos:end], feat_cache=m._enc_feat_map, feat_idx=m._enc_conv_idx
        )
        outs.append(out_c)
        pos = end
    out = torch.cat(outs, dim=2)
    mu, _ = m.conv1(out).chunk(2, dim=1)
    mean = vae.scale[0].to(dtype=mu.dtype, device=mu.device).view(1, m.z_dim, 1, 1, 1)
    inv_std = vae.scale[1].to(dtype=mu.dtype, device=mu.device).view(1, m.z_dim, 1, 1, 1)
    mu = (mu - mean) * inv_std
    m.clear_cache()
    return mu


def _fast_vae_decode_streaming_gpu(
    vae,
    latents_bcthw,
    span_ref_np: list,
    span_bboxes: list[list[int]],
    full_w: int,
    full_h: int,
    *,
    motion_drop_frames: int = 5,
    chunk_t: int = 6,
    apply_post: bool = True,
) -> tuple[list, list | None, float, float]:
    """Bit-exact continuous `feat_cache` streaming Wan2.2_VAE decode + V3_CRISP.

    Returns (rgb_u8_frames_list, masks_list, vae_s, post_s).
    """
    import numpy as np
    import torch

    sys.path.insert(0, "/opt/TBDub")
    from diffsynth.models.wan_video_vae import unpatchify

    t_vae = 0.0
    t_post = 0.0
    raw_gen_frames: list[np.ndarray] = []
    span_len = len(span_ref_np)

    m = vae.model
    m.clear_cache()
    z = latents_bcthw
    mean = vae.scale[0].to(dtype=z.dtype, device=z.device).view(1, m.z_dim, 1, 1, 1)
    inv_std = vae.scale[1].to(dtype=z.dtype, device=z.device).view(1, m.z_dim, 1, 1, 1)
    frames_seen = 0

    with torch.no_grad():
        torch.cuda.synchronize()
        tv0 = time.monotonic()
        z_denorm = z / inv_std + mean
        x = m.conv2(z_denorm)
        t_lat = int(x.shape[2])

        # Frame 0 (first_chunk=True -> 1 output frame, always dropped if motion_drop_frames >= 1)
        m._conv_idx = [0]
        dec0, m._feat_map, m._conv_idx = m.decoder(
            x[:, :, 0:1], feat_cache=m._feat_map, feat_idx=m._conv_idx, first_chunk=True
        )
        pix0 = unpatchify(dec0, patch_size=2).clamp_(-1.0, 1.0)
        torch.cuda.synchronize()
        t_vae += time.monotonic() - tv0

        if motion_drop_frames == 0 and span_len > 0:
            gen_01 = ((pix0[0].float() + 1.0) * 0.5).permute(1, 0, 2, 3)  # [1, 3, 512, 512]
            u8 = (gen_01 * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
            raw_gen_frames.append(u8[0])
        frames_seen += 1
        del dec0, pix0

        # Stream remaining latent frames in `chunk_t` batches carrying causal `feat_cache`
        pos = 1
        while pos < t_lat and len(raw_gen_frames) < span_len:
            end = min(t_lat, pos + chunk_t)
            torch.cuda.synchronize()
            tv0 = time.monotonic()
            m._conv_idx = [0]
            dec_c, m._feat_map, m._conv_idx = m.decoder(
                x[:, :, pos:end], feat_cache=m._feat_map, feat_idx=m._conv_idx, first_chunk=False
            )
            pix_c = unpatchify(dec_c, patch_size=2).clamp_(-1.0, 1.0)  # [1, 3, 4*chunk, 512, 512]
            torch.cuda.synchronize()
            t_vae += time.monotonic() - tv0

            n_c = int(pix_c.shape[2])
            skip = max(0, motion_drop_frames - frames_seen)
            frames_seen += n_c
            if skip < n_c:
                keep_start = skip
                rem_need = span_len - len(raw_gen_frames)
                keep_end = min(n_c, keep_start + rem_need)
                gen_01 = ((pix_c[0, :, keep_start:keep_end].float() + 1.0) * 0.5).permute(1, 0, 2, 3)
                u8_batch = (gen_01 * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
                for j in range(u8_batch.shape[0]):
                    raw_gen_frames.append(u8_batch[j])
            del dec_c, pix_c
            pos = end

    m.clear_cache()
    while len(raw_gen_frames) < span_len:
        raw_gen_frames.append(span_ref_np[len(raw_gen_frames)])

    if apply_post:
        torch.cuda.synchronize()
        tp0 = time.monotonic()
        out_frames, out_masks = _gpu_seamless_composite_span(
            raw_gen_frames, span_ref_np, span_bboxes, full_w, full_h
        )
        torch.cuda.synchronize()
        t_post = time.monotonic() - tp0
    else:
        out_frames = raw_gen_frames
        out_masks = None
    return out_frames, out_masks, t_vae, t_post

