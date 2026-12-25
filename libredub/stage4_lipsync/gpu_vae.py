"""Stage 4 (GPU) — Optimized Wan2.2_VAE encode and zero-roundtrip streaming decode."""

from __future__ import annotations

import time
import types

from libredub.stage4_lipsync.gpu_composite import _gpu_seamless_composite_span_gpu

_COMPILED_RMS_3D = None
_COMPILED_RMS_SILU_3D = None


def _get_compiled_vae_norms():
    global _COMPILED_RMS_3D, _COMPILED_RMS_SILU_3D
    if _COMPILED_RMS_3D is None:
        import torch
        import torch.nn.functional as F

        @torch.compile(mode="default", dynamic=True)
        def _fused_rms_norm_3d(x3d: torch.Tensor, gamma1d: torch.Tensor, scale: float) -> torch.Tensor:
            xf = x3d.float()
            inv_norm = torch.rsqrt((xf * xf).sum(dim=1, keepdim=True).clamp(min=1e-24))
            return (xf * inv_norm * scale).to(x3d.dtype) * gamma1d

        @torch.compile(mode="default", dynamic=True)
        def _fused_rms_norm_silu_3d(x3d: torch.Tensor, gamma1d: torch.Tensor, scale: float) -> torch.Tensor:
            xf = x3d.float()
            inv_norm = torch.rsqrt((xf * xf).sum(dim=1, keepdim=True).clamp(min=1e-24))
            return F.silu(xf * inv_norm * scale * gamma1d.float()).to(x3d.dtype)

        _COMPILED_RMS_3D = _fused_rms_norm_3d
        _COMPILED_RMS_SILU_3D = _fused_rms_norm_silu_3d
    return _COMPILED_RMS_3D, _COMPILED_RMS_SILU_3D


def _patch_wan_vae(vae) -> None:
    """Apply lossless kernel optimizations to Wan2.2_VAE:
      1. Native `F.conv3d` spatial padding in `CausalConv3d` (zero 5D `F.pad` copies when temporal pad is 0).
      2. Fused 3D-reshaped compiled `RMS_norm + SiLU` (1-pass Triton kernel, zero rank-mismatch recompiles).
      3. Native BF16 `Upsample` (removes redundant FP32 roundtrip).
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from diffsynth.models.wan_video_vae import CausalConv3d, RMS_norm, Upsample

    rms_3d, rms_silu_3d = _get_compiled_vae_norms()

    def _fast_causal_conv3d_fwd(self, x, cache_x=None):
        pad_w_l, _, pad_h_t, _, pad_t_f, _ = self._padding
        if cache_x is not None and pad_t_f > 0:
            if cache_x.device != x.device:
                cache_x = cache_x.to(x.device)
            x = torch.cat([cache_x, x], dim=2)
            pad_t_f -= cache_x.shape[2]
        if pad_t_f > 0:
            x = F.pad(x, (0, 0, 0, 0, pad_t_f, 0))
        return F.conv3d(x, self.weight, self.bias, self.stride, (0, pad_h_t, pad_w_l), self.dilation, self.groups)

    def _fast_upsample_fwd(self, x):
        return F.interpolate(x, scale_factor=self.scale_factor, mode=self.mode)

    def _fast_rms_fwd(self, x):
        orig_shape = x.shape
        y = rms_3d(x.reshape(orig_shape[0], orig_shape[1], -1), self.gamma.view(1, -1, 1), self.scale)
        return y.view(orig_shape)

    class _FusedRMSSiLU(nn.Module):
        def __init__(self, rms_mod: RMS_norm):
            super().__init__()
            self.gamma = rms_mod.gamma
            self.scale = rms_mod.scale

        def forward(self, x):
            orig_shape = x.shape
            y = rms_silu_3d(x.reshape(orig_shape[0], orig_shape[1], -1), self.gamma.view(1, -1, 1), self.scale)
            return y.view(orig_shape)

    for parent in vae.model.modules():
        if isinstance(parent, nn.Sequential):
            children = list(parent.children())
            i = 0
            while i < len(children) - 1:
                if (
                    isinstance(children[i], RMS_norm)
                    and isinstance(children[i + 1], nn.SiLU)
                ):
                    parent[i] = _FusedRMSSiLU(children[i])
                    parent[i + 1] = nn.Identity()
                    i += 2
                else:
                    i += 1

    for mod in vae.model.modules():
        if isinstance(mod, CausalConv3d):
            mod.forward = types.MethodType(_fast_causal_conv3d_fwd, mod)
        elif isinstance(mod, Upsample):
            mod.forward = types.MethodType(_fast_upsample_fwd, mod)
        elif isinstance(mod, RMS_norm):
            mod.forward = types.MethodType(_fast_rms_fwd, mod)


def _fast_vae_encode_gpu(vae, video_bcthw, *, chunk_frames: int = 32):
    """Bit-exact chunked GPU-only Wan2.2_VAE encode (0 CPU copies, 0 O(N^2) cat, 0 PIL overhead)."""
    import torch

    from diffsynth.models.wan_video_vae import patchify

    m = vae.model
    m.clear_cache()
    x = patchify(video_bcthw, patch_size=2)
    t = int(x.shape[2])
    outs = []
    bounds = [0, *range(1, t, chunk_frames), t]  # the causal VAE encodes frame 0 alone
    for pos, end in zip(bounds, bounds[1:]):
        m._enc_conv_idx = [0]
        out_c, m._enc_feat_map, m._enc_conv_idx = m.encoder(
            x[:, :, pos:end], feat_cache=m._enc_feat_map, feat_idx=m._enc_conv_idx
        )
        outs.append(out_c)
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
    span_landmarks: list | None = None,
    motion_drop_frames: int = 5,
    chunk_t: int = 4,
    composite_batch_size: int = 64,
    empty_cache_before_composite: bool = False,
) -> tuple[list, list, float, float]:
    """Continuous `feat_cache` streaming Wan2.2_VAE decode + zero-roundtrip GPU V3_CRISP.

    Keeps decoded frames in compact `uint8` on GPU (no per-chunk GPU->CPU->GPU roundtrip or
    per-chunk `torch.cuda.synchronize()` stalls) and feeds directly into compiled V3_CRISP.
    Returns (rgb_u8_frames_list, masks_list, vae_s, post_s).
    """
    import torch

    from diffsynth.models.wan_video_vae import unpatchify

    span_len = len(span_ref_np)
    m = vae.model
    m.clear_cache()
    z = latents_bcthw
    mean = vae.scale[0].to(dtype=z.dtype, device=z.device).view(1, m.z_dim, 1, 1, 1)
    inv_std = vae.scale[1].to(dtype=z.dtype, device=z.device).view(1, m.z_dim, 1, 1, 1)

    frames_seen = 0
    collected_n = 0
    # Store compact [k, 3, 512, 512] uint8 chunks on GPU (~0.75 MB/frame -> ~330 MB for 440 frames)
    gen_u8_chunks_gpu: list[torch.Tensor] = []

    with torch.inference_mode():
        torch.cuda.synchronize()
        tv0 = time.monotonic()
        z_denorm = z / inv_std + mean
        x = m.conv2(z_denorm)
        t_lat = int(x.shape[2])

        # Prime `feat_cache` with latent frame 0 (1 output frame, always a dropped motion frame)
        m._conv_idx = [0]
        dec0, m._feat_map, m._conv_idx = m.decoder(
            x[:, :, 0:1], feat_cache=m._feat_map, feat_idx=m._conv_idx, first_chunk=True
        )
        frames_seen += 1
        del dec0

        # Stream remaining latent frames in `chunk_t` batches carrying causal `feat_cache` (zero mid-loop sync!)
        pos = 1
        while pos < t_lat and collected_n < span_len:
            end = min(t_lat, pos + chunk_t)
            m._conv_idx = [0]
            dec_c, m._feat_map, m._conv_idx = m.decoder(
                x[:, :, pos:end], feat_cache=m._feat_map, feat_idx=m._conv_idx, first_chunk=False
            )
            pix_c = unpatchify(dec_c, patch_size=2).clamp_(-1.0, 1.0)  # [1, 3, 4*chunk, 512, 512]
            n_c = int(pix_c.shape[2])
            skip = max(0, motion_drop_frames - frames_seen)
            frames_seen += n_c
            if skip < n_c:
                keep_start = skip
                rem_need = span_len - collected_n
                keep_end = min(n_c, keep_start + rem_need)
                u8_c = (
                    ((pix_c[0, :, keep_start:keep_end].float() + 1.0) * 127.5)
                    .round()
                    .to(torch.uint8)
                    .permute(1, 0, 2, 3)
                    .contiguous()
                )
                gen_u8_chunks_gpu.append(u8_c)
                collected_n += int(u8_c.shape[0])
            del dec_c, pix_c
            pos = end

        m.clear_cache()
        del z_denorm, x
        torch.cuda.synchronize()
        t_vae = time.monotonic() - tv0
        if empty_cache_before_composite:
            torch.cuda.empty_cache()

        if collected_n < span_len:
            raise RuntimeError(f"Wan2.2_VAE decoded {collected_n} usable frames for a {span_len}-frame span.")

        gen_u8_gpu = torch.cat(gen_u8_chunks_gpu, dim=0)  # [span_len, 3, 512, 512] uint8 on GPU
        del gen_u8_chunks_gpu

        tp0 = time.monotonic()
        out_frames, out_masks = _gpu_seamless_composite_span_gpu(
            gen_u8_gpu,
            span_ref_np,
            span_bboxes,
            full_w,
            full_h,
            span_landmarks=span_landmarks,
            batch_size=int(composite_batch_size),
        )
        torch.cuda.synchronize()
        t_post = time.monotonic() - tp0
        del gen_u8_gpu

    return out_frames, out_masks, t_vae, t_post
