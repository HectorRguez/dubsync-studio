"""Stage 4 (GPU) — Multi-architecture FastDiT engine (Blackwell sm_120, Hopper sm_90, Ada sm_89, Ampere sm_86/80).

Auto-detects GPU compute capability and VRAM via `GPUProfile` and runtime-probes the fastest supported
linear and self-attention kernels so 24 GB cards (RTX 4090 / RTX 3090 / L4) work out of the box while
32 GB+ Blackwell cards (RTX 5090 sm_120) keep their exact full-speed configuration:
  - sm_120 / sm_90 / sm_89: Native cuBLASLt FP8 rowwise dynamic quantization (`torch._scaled_mm`) + SageAttention 2++ FP8
  - sm_86 / sm_80 (RTX 3090 / A100): Native Ampere INT8 W8A8 (`torch._int_mm`, ~6.3 GiB weights) + SageAttention 2 FP16
  - Universal fallback: BF16 `F.linear` + PyTorch SDPA (automatically offloads DiT before Wan2.2_VAE decode on <=26 GB GPUs)
  - Shared single `torch.compile(mode="default", fullgraph=True)` block function across all 30 layers
    with fused QKV, per-clip cached `audio_attn` K/V, mask-based modulation, and FP32 3D RoPE.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any

from libredub.gpu.profile import GPUProfile, detect_gpu_profile

_REGISTERED_SAGE_OPS: dict[str, Any] = {}


def build_tbdub_rope_tables(freqs_0, freqs_1, freqs_2, *, f: int = 20, h: int = 16, w: int = 16):
    """Build 3D RoPE `(cos, sin)` of shape `[1, 2*f*h*w, 1, C]` for TBDub `[ref_latents, tgt_latents]`.

    Reference tokens share temporal positions `[0..f-1]` with target tokens while occupying shifted
    spatial positions `[h..2h-1, w..2w-1]` so every target frame attends 1:1 to its reference face.
    Supports both PyTorch tensors and NumPy arrays.
    """
    if not hasattr(freqs_0, "is_cuda"):
        import numpy as np

        f0 = np.broadcast_to(freqs_0[:f].reshape(f, 1, 1, -1), (f, h, w, freqs_0.shape[-1]))
        f1_ref = np.broadcast_to(freqs_1[h : 2 * h].reshape(1, h, 1, -1), (f, h, w, freqs_1.shape[-1]))
        f2_ref = np.broadcast_to(freqs_2[w : 2 * w].reshape(1, 1, w, -1), (f, h, w, freqs_2.shape[-1]))
        f1_tgt = np.broadcast_to(freqs_1[:h].reshape(1, h, 1, -1), (f, h, w, freqs_1.shape[-1]))
        f2_tgt = np.broadcast_to(freqs_2[:w].reshape(1, 1, w, -1), (f, h, w, freqs_2.shape[-1]))
        ref_freqs = np.concatenate([f0, f1_ref, f2_ref], axis=-1)
        tgt_freqs = np.concatenate([f0, f1_tgt, f2_tgt], axis=-1)
        freqs_c = np.concatenate([ref_freqs, tgt_freqs], axis=0).reshape(1, 2 * f * h * w, 1, -1)
        return np.ascontiguousarray(freqs_c.real, dtype=np.float32), np.ascontiguousarray(freqs_c.imag, dtype=np.float32)

    import torch

    ref_freqs = torch.cat(
        [
            freqs_0[:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs_1[h : 2 * h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs_2[w : 2 * w].view(1, 1, w, -1).expand(f, h, w, -1),
        ],
        dim=-1,
    )
    tgt_freqs = torch.cat(
        [
            freqs_0[:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs_1[:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs_2[:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ],
        dim=-1,
    )
    freqs_c = torch.cat([ref_freqs, tgt_freqs], dim=0).reshape(1, 2 * f * h * w, 1, -1)
    return freqs_c.real.float().contiguous(), freqs_c.imag.float().contiguous()


def linear_candidate_chain(preferred: str) -> tuple[str, ...]:
    """Ordered fallback chain for DiT linear kernels starting at `preferred`."""
    p = str(preferred or "bf16").strip().lower()
    if p == "fp8_rowwise":
        return ("fp8_rowwise", "fp8_rowwise_unfused_bias", "int8_rowwise", "bf16")
    if p == "fp8_rowwise_unfused_bias":
        return ("fp8_rowwise_unfused_bias", "int8_rowwise", "bf16")
    if p == "int8_rowwise":
        return ("int8_rowwise", "bf16")
    return ("bf16",)


def attention_candidate_chain(preferred: str) -> tuple[str, ...]:
    """Ordered fallback chain for DiT self-attention kernels starting at `preferred`."""
    p = str(preferred or "sdpa").strip().lower()
    if p == "sage2pp_fp8_sm120":
        return ("sage2pp_fp8_sm120", "sdpa")
    if p == "sage2pp_fp8_sm90":
        return ("sage2pp_fp8_sm90", "sage2pp_fp8_sm89", "sdpa")
    if p == "sage2pp_fp8_sm89":
        return ("sage2pp_fp8_sm89", "sage2_fp16_sm80", "sage2_fp16_triton", "sdpa")
    if p == "sage2_fp16_sm80":
        return ("sage2_fp16_sm80", "sage2_fp16_triton", "sdpa")
    if p == "sage2_fp16_triton":
        return ("sage2_fp16_triton", "sdpa")
    return ("sdpa",)


# ---------------------------------------------------------------------------
# Weight packing & linear kernels (uniform 3-tensor `(w, scale, bias)` layout)
# ---------------------------------------------------------------------------
def _quantize_weight_fp8_rowwise(linear):
    """Pre-quantize linear weight per output channel to column-major `float8_e4m3fn` for `torch._scaled_mm`."""
    import torch

    w = linear.weight.detach().float()
    w_scale = (w.abs().amax(dim=1, keepdim=True) / 448.0).clamp(min=1e-12)
    w_fp8 = (w / w_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    bias = linear.bias.detach().to(torch.bfloat16).contiguous() if linear.bias is not None else None
    # Column-major view [K, N] with stride (1, K) required by cuBLASLt _scaled_mm
    return w_fp8.t(), w_scale.view(1, -1).contiguous(), bias


def _quantize_weight_int8_rowwise(linear):
    """Pre-quantize linear weight per output channel to column-major `int8` for Ampere/Ada/Blackwell `torch._int_mm`."""
    import torch

    w = linear.weight.detach().float()
    w_scale = (w.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-12)
    w_i8 = (w / w_scale).round().clamp(-127.0, 127.0).to(torch.int8)
    bias = linear.bias.detach().to(torch.bfloat16).contiguous() if linear.bias is not None else None
    return w_i8.t(), w_scale.view(1, -1).contiguous(), bias


def _pack_weight_bf16(linear):
    """Keep BF16 linear weight with a tiny 1-element dummy scale to preserve the uniform packed-block signature."""
    import torch

    w = linear.weight.detach().to(torch.bfloat16).contiguous()
    dummy_scale = torch.ones((1, 1), device=w.device, dtype=torch.float32)
    bias = linear.bias.detach().to(torch.bfloat16).contiguous() if linear.bias is not None else None
    return w, dummy_scale, bias


def _fp8_rowwise_linear(x, w_fp8_t, w_scale, bias):
    """Dynamic per-token rowwise FP8 linear with fused cuBLASLt scale + bias epilogue."""
    import torch

    orig_shape = x.shape[:-1]
    x2d = x.reshape(-1, x.shape[-1])
    x_scale = (x2d.abs().amax(dim=1, keepdim=True).float() * (1.0 / 448.0)).clamp(min=1e-12)
    inv_scale = (1.0 / x_scale).to(x2d.dtype)
    x_fp8 = (x2d * inv_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    out = torch._scaled_mm(
        x_fp8,
        w_fp8_t,
        scale_a=x_scale,
        scale_b=w_scale,
        bias=bias,
        out_dtype=torch.bfloat16,
        use_fast_accum=True,
    )
    return out.view(*orig_shape, -1)


def _fp8_rowwise_linear_unfused_bias(x, w_fp8_t, w_scale, bias):
    """Dynamic per-token rowwise FP8 linear applying bias outside `_scaled_mm` (for sm_89 drivers without fused bias)."""
    import torch

    orig_shape = x.shape[:-1]
    x2d = x.reshape(-1, x.shape[-1])
    x_scale = (x2d.abs().amax(dim=1, keepdim=True).float() * (1.0 / 448.0)).clamp(min=1e-12)
    inv_scale = (1.0 / x_scale).to(x2d.dtype)
    x_fp8 = (x2d * inv_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    out = torch._scaled_mm(
        x_fp8,
        w_fp8_t,
        scale_a=x_scale,
        scale_b=w_scale,
        bias=None,
        out_dtype=torch.bfloat16,
        use_fast_accum=True,
    )
    if bias is not None:
        out = out + bias
    return out.view(*orig_shape, -1)


def _int8_rowwise_linear(x, w_i8_t, w_scale, bias):
    """Dynamic per-token rowwise W8A8 INT8 linear via `torch._int_mm` (Ampere sm_80/sm_86, Ada sm_89, Blackwell)."""
    import torch

    orig_shape = x.shape[:-1]
    x2d = x.reshape(-1, x.shape[-1])
    x_scale = (x2d.abs().amax(dim=1, keepdim=True).float() * (1.0 / 127.0)).clamp(min=1e-12)
    inv_scale = (1.0 / x_scale).to(x2d.dtype)
    x_i8 = (x2d * inv_scale).round().clamp(-127.0, 127.0).to(torch.int8)
    out_i32 = torch._int_mm(x_i8, w_i8_t)
    # Associate left-to-right so Inductor fuses both 1D scales instead of materializing an (M, N) FP32 matrix!
    out = ((out_i32.float() * x_scale) * w_scale).to(torch.bfloat16)
    if bias is not None:
        out = out + bias
    return out.view(*orig_shape, -1)


def _bf16_linear(x, w_bf16, _unused_scale, bias):
    """Universal BF16 linear fallback."""
    import torch.nn.functional as F

    return F.linear(x, w_bf16, bias)


def _get_linear_impl(backend: str):
    if backend == "fp8_rowwise":
        return _quantize_weight_fp8_rowwise, _fp8_rowwise_linear
    if backend == "fp8_rowwise_unfused_bias":
        return _quantize_weight_fp8_rowwise, _fp8_rowwise_linear_unfused_bias
    if backend == "int8_rowwise":
        return _quantize_weight_int8_rowwise, _int8_rowwise_linear
    return _pack_weight_bf16, _bf16_linear


def _probe_linear_backend(backend: str, device) -> bool:
    """Verify a linear kernel executes cleanly on `device` with a tiny 1 ms probe."""
    import torch
    import torch.nn as nn

    if backend == "bf16":
        return True
    try:
        pack_fn, lin_fn = _get_linear_impl(backend)
        with torch.no_grad():
            lin = nn.Linear(64, 64, bias=True, device=device, dtype=torch.bfloat16)
            w, s, b = pack_fn(lin)
            x = torch.randn((32, 64), device=device, dtype=torch.bfloat16)
            y = lin_fn(x, w, s, b)
            torch.cuda.synchronize(device)
            return bool(y.shape == (32, 64) and torch.isfinite(y).all().item())
    except Exception:
        return False


def resolve_linear_backend(profile: GPUProfile, device) -> str:
    """Resolve the fastest verified linear kernel for `profile` on `device`."""
    override = (os.environ.get("LIBREDUB_DIT_LINEAR") or "").strip().lower()
    preferred = override or profile.dit_linear_precision
    for cand in linear_candidate_chain(preferred):
        if _probe_linear_backend(cand, device):
            return cand
    return "bf16"


# ---------------------------------------------------------------------------
# Self-attention kernels (compiled-graph-safe custom ops + SDPA fallback)
# ---------------------------------------------------------------------------
def _get_attention_op(backend: str):
    """Return a `torch.compile(fullgraph=True)`-safe NHD self-attention callable `(q, k, v) -> out`."""
    import torch
    import torch.nn.functional as F

    if backend == "sdpa":
        def _sdpa_nhd(q, k, v):
            return F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            ).transpose(1, 2)

        return _sdpa_nhd

    if backend in _REGISTERED_SAGE_OPS:
        return _REGISTERED_SAGE_OPS[backend]

    if backend in ("sage2pp_fp8_sm120", "sage2pp_fp8_sm89"):
        from sageattention import sageattn_qk_int8_pv_fp8_cuda

        op_name = f"libredub::{backend}_nhd"

        @torch.library.custom_op(op_name, mutates_args=(), schema="(Tensor q, Tensor k, Tensor v) -> Tensor")
        def _op(q, k, v):
            return sageattn_qk_int8_pv_fp8_cuda(
                q,
                k,
                v,
                tensor_layout="NHD",
                is_causal=False,
                pv_accum_dtype="fp32+fp16",
                smooth_k=True,
            )

        @_op.register_fake
        def _fake(q, k, v):
            return torch.empty_like(q)

        _REGISTERED_SAGE_OPS[backend] = _op
        return _op

    if backend == "sage2pp_fp8_sm90":
        from sageattention import sageattn_qk_int8_pv_fp8_cuda_sm90

        op_name = "libredub::sage2pp_fp8_sm90_nhd"

        @torch.library.custom_op(op_name, mutates_args=(), schema="(Tensor q, Tensor k, Tensor v) -> Tensor")
        def _op(q, k, v):
            return sageattn_qk_int8_pv_fp8_cuda_sm90(
                q,
                k,
                v,
                tensor_layout="NHD",
                is_causal=False,
                pv_accum_dtype="fp32+fp32",
                smooth_k=True,
            )

        @_op.register_fake
        def _fake(q, k, v):
            return torch.empty_like(q)

        _REGISTERED_SAGE_OPS[backend] = _op
        return _op

    if backend == "sage2_fp16_sm80":
        from sageattention import sageattn_qk_int8_pv_fp16_cuda

        op_name = "libredub::sage2_fp16_sm80_nhd"

        @torch.library.custom_op(op_name, mutates_args=(), schema="(Tensor q, Tensor k, Tensor v) -> Tensor")
        def _op(q, k, v):
            return sageattn_qk_int8_pv_fp16_cuda(
                q,
                k,
                v,
                tensor_layout="NHD",
                is_causal=False,
                pv_accum_dtype="fp32",
                smooth_k=True,
            )

        @_op.register_fake
        def _fake(q, k, v):
            return torch.empty_like(q)

        _REGISTERED_SAGE_OPS[backend] = _op
        return _op

    if backend == "sage2_fp16_triton":
        from sageattention import sageattn_qk_int8_pv_fp16_triton

        op_name = "libredub::sage2_fp16_triton_nhd"

        @torch.library.custom_op(op_name, mutates_args=(), schema="(Tensor q, Tensor k, Tensor v) -> Tensor")
        def _op(q, k, v):
            return sageattn_qk_int8_pv_fp16_triton(
                q,
                k,
                v,
                tensor_layout="NHD",
                is_causal=False,
                smooth_k=True,
            )

        @_op.register_fake
        def _fake(q, k, v):
            return torch.empty_like(q)

        _REGISTERED_SAGE_OPS[backend] = _op
        return _op

    raise ValueError(f"Unknown attention backend: {backend!r}")


def _probe_attention_backend(backend: str, device) -> bool:
    """Verify an attention backend executes cleanly on `device` with a tiny 1 ms probe."""
    import torch

    if backend == "sdpa":
        return True
    try:
        op = _get_attention_op(backend)
        with torch.no_grad():
            q = torch.randn((1, 128, 24, 128), device=device, dtype=torch.bfloat16)
            k = torch.randn((1, 128, 24, 128), device=device, dtype=torch.bfloat16)
            v = torch.randn((1, 128, 24, 128), device=device, dtype=torch.bfloat16)
            out = op(q, k, v)
            torch.cuda.synchronize(device)
            return bool(out.shape == q.shape and torch.isfinite(out).all().item())
    except Exception:
        return False


def resolve_attention_backend(profile: GPUProfile, device) -> str:
    """Resolve the fastest verified attention backend for `profile` on `device`."""
    override = (os.environ.get("LIBREDUB_DIT_ATTENTION") or "").strip().lower()
    preferred = override or profile.dit_attention_backend
    for cand in attention_candidate_chain(preferred):
        if _probe_attention_backend(cand, device):
            return cand
    return "sdpa"


def _rms_norm_bf16(x, weight, eps: float = 1e-6):
    import torch

    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * weight


def build_fast_dit_engine(pipeline, text_emb, *, gpu_profile: GPUProfile | None = None):
    """Build compiled multi-architecture FastDiT engine for TBDub V1.1 Teacher."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    profile = gpu_profile or detect_gpu_profile()
    dit = pipeline.dit
    device = torch.device("cuda:0")
    dtype = torch.bfloat16

    linear_backend = resolve_linear_backend(profile, device)
    attention_backend = resolve_attention_backend(profile, device)
    pack_weight_fn, linear_fn = _get_linear_impl(linear_backend)
    self_attn_op = _get_attention_op(attention_backend)

    # On <=26 GiB GPUs (`stagger_tbdub_load`), `dit` starts on CPU so we quantize block-by-block
    # directly into compact FP8/INT8 on GPU (~6.3 GiB peak) before moving `vae` (2.8 GiB) onto GPU!
    stagger = bool(profile.stagger_tbdub_load)
    if stagger:
        dit.eval()
        dit.text_embedding.to(device=device, dtype=dtype)
    else:
        dit.to(device=device, dtype=dtype).eval()
    text_emb = dit.text_embedding(text_emb.to(device=device, dtype=dtype))

    # Precompute FP32 3D RoPE cos/sin for fixed TBDub shape (f=20, h=16, w=16 -> 10,240 tokens)
    # to preserve exact high-frequency phase precision on fine lip/teeth articulation.
    f, hh, ww = 20, 16, 16
    freqs_cos_f32, freqs_sin_f32 = build_tbdub_rope_tables(
        dit.freqs[0], dit.freqs[1], dit.freqs[2], f=f, h=hh, w=ww
    )
    freqs_cos = freqs_cos_f32.to(device=device, dtype=torch.float32).contiguous()
    freqs_sin = freqs_sin_f32.to(device=device, dtype=torch.float32).contiguous()

    # Precompute split mask cache for mask-based modulation (zero torch.cat copies!)
    s_tot = 2 * f * hh * ww  # 10240
    half_tokens = f * hh * ww  # 5120
    num_heads = int(dit.blocks[0].self_attn.num_heads)
    head_dim = int(dit.blocks[0].self_attn.head_dim)
    dim = int(dit.dim)
    mask_cache: dict[int, torch.Tensor] = {}

    def _get_split_mask(split_idx: int) -> torch.Tensor:
        m = mask_cache.get(split_idx)
        if m is None:
            m = (torch.arange(s_tot, device=device) < split_idx).view(1, s_tot, 1)
            mask_cache[split_idx] = m
        return m

    # Pack all 30 blocks into pre-quantized (or BF16) weight tuples + fused QKV + cached text KV
    t_pack0 = time.monotonic()
    packed_blocks: list[tuple] = []
    aud_kv_layers: list[tuple[nn.Module, nn.Module, nn.Module]] = []

    with torch.no_grad():
        for blk in dit.blocks:
            if stagger:
                blk.to(device=device, dtype=dtype)
            q_mod, k_mod, v_mod = blk.self_attn.q, blk.self_attn.k, blk.self_attn.v
            has_qkv_bias = q_mod.bias is not None
            qkv_lin = nn.Linear(dim, 3 * dim, bias=has_qkv_bias, device=device, dtype=dtype)
            qkv_lin.weight.copy_(torch.cat([q_mod.weight, k_mod.weight, v_mod.weight], dim=0))
            if has_qkv_bias:
                qkv_lin.bias.copy_(torch.cat([q_mod.bias, k_mod.bias, v_mod.bias], dim=0))

            qkv_w, qkv_s, qkv_b = pack_weight_fn(qkv_lin)
            del qkv_lin
            o_w, o_s, o_b = pack_weight_fn(blk.self_attn.o)
            cq_w, cq_s, cq_b = pack_weight_fn(blk.cross_attn.q)
            co_w, co_s, co_b = pack_weight_fn(blk.cross_attn.o)
            aq_w, aq_s, aq_b = pack_weight_fn(blk.audio_attn.q)
            ao_w, ao_s, ao_b = pack_weight_fn(blk.audio_attn.o)
            ff0_w, ff0_s, ff0_b = pack_weight_fn(blk.ffn[0])
            ff2_w, ff2_s, ff2_b = pack_weight_fn(blk.ffn[2])

            k_ctx = (
                blk.cross_attn.norm_k(blk.cross_attn.k(text_emb))
                .view(1, -1, num_heads, head_dim)
                .transpose(1, 2)
                .contiguous()
            )
            v_ctx = (
                blk.cross_attn.v(text_emb)
                .view(1, -1, num_heads, head_dim)
                .transpose(1, 2)
                .contiguous()
            )

            packed_blocks.append(
                (
                    blk.modulation.detach().to(device=device, dtype=dtype).contiguous(),
                    qkv_w,
                    qkv_s,
                    qkv_b,
                    blk.self_attn.norm_q.weight.detach().to(device=device, dtype=dtype).contiguous(),
                    blk.self_attn.norm_k.weight.detach().to(device=device, dtype=dtype).contiguous(),
                    o_w,
                    o_s,
                    o_b,
                    blk.norm3.weight.detach().to(device=device, dtype=dtype).contiguous(),
                    blk.norm3.bias.detach().to(device=device, dtype=dtype).contiguous(),
                    cq_w,
                    cq_s,
                    cq_b,
                    blk.cross_attn.norm_q.weight.detach().to(device=device, dtype=dtype).contiguous(),
                    k_ctx,
                    v_ctx,
                    co_w,
                    co_s,
                    co_b,
                    blk.norm4.weight.detach().to(device=device, dtype=dtype).contiguous(),
                    blk.norm4.bias.detach().to(device=device, dtype=dtype).contiguous(),
                    aq_w,
                    aq_s,
                    aq_b,
                    blk.audio_attn.norm_q.weight.detach().to(device=device, dtype=dtype).contiguous(),
                    ao_w,
                    ao_s,
                    ao_b,
                    ff0_w,
                    ff0_s,
                    ff0_b,
                    ff2_w,
                    ff2_s,
                    ff2_b,
                )
            )
            # Keep only audio_attn K/V layers (tiny per-clip precomputation) and release original block weights!
            aud_kv_layers.append((blk.audio_attn.k, blk.audio_attn.norm_k, blk.audio_attn.v))
            blk.self_attn = None
            blk.cross_attn = None
            blk.ffn = None
            blk.audio_attn.q = None
            blk.audio_attn.o = None
            blk.audio_attn.norm_q = None

    if stagger:
        # Move remaining lightweight DiT modules (patchify, embeddings, head) onto GPU.
        # When `offload_vae_for_dit` is enabled (<=18 GiB), keep Wan2.2_VAE on CPU until encode/decode.
        dit.to(device=device, dtype=dtype).eval()
        if not profile.offload_vae_for_dit:
            pipeline.vae.to(device=device, dtype=dtype).eval()
        pipeline.device = "cuda:0"

    torch.cuda.empty_cache()

    # On <=26 GiB GPUs using INT8 W8A8 (`torch._int_mm`), split the token-wise FFN into two halves
    # (`:half_tokens` and `half_tokens:`) to halve the transient `int32` `[B*S, 14336]` FFN buffer (~-3 to 4 GiB).
    chunk_ffn = bool(profile.is_low_vram and linear_backend == "int8_rowwise")

    # Single shared block function compiled ONCE across all 30 layers!
    def _shared_fast_block(
        x: torch.Tensor,
        ka_b: torch.Tensor,
        va_b: torch.Tensor,
        t_mod_2: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask_ref: torch.Tensor,
        modulation: torch.Tensor,
        qkv_w: torch.Tensor,
        qkv_s: torch.Tensor,
        qkv_b: torch.Tensor | None,
        norm_q_w: torch.Tensor,
        norm_k_w: torch.Tensor,
        o_w: torch.Tensor,
        o_s: torch.Tensor,
        o_b: torch.Tensor | None,
        norm3_w: torch.Tensor,
        norm3_b: torch.Tensor,
        cq_w: torch.Tensor,
        cq_s: torch.Tensor,
        cq_b: torch.Tensor | None,
        c_norm_q_w: torch.Tensor,
        k_ctx: torch.Tensor,
        v_ctx: torch.Tensor,
        co_w: torch.Tensor,
        co_s: torch.Tensor,
        co_b: torch.Tensor | None,
        norm4_w: torch.Tensor,
        norm4_b: torch.Tensor,
        aq_w: torch.Tensor,
        aq_s: torch.Tensor,
        aq_b: torch.Tensor | None,
        a_norm_q_w: torch.Tensor,
        ao_w: torch.Tensor,
        ao_s: torch.Tensor,
        ao_b: torch.Tensor | None,
        ff0_w: torch.Tensor,
        ff0_s: torch.Tensor,
        ff0_b: torch.Tensor | None,
        ff2_w: torch.Tensor,
        ff2_s: torch.Tensor,
        ff2_b: torch.Tensor | None,
    ) -> torch.Tensor:
        B, S, C = x.shape
        H, D = num_heads, head_dim
        m = modulation + t_mod_2

        # 1. Self-Attention: mask-based modulation + fused QKV + FP32 3D RoPE + NHD attention
        xn = F.layer_norm(x, (C,), None, None, 1e-6)
        inp = xn * (1.0 + torch.where(mask_ref, m[0, 1], m[1, 1])) + torch.where(mask_ref, m[0, 0], m[1, 0])
        qkv = linear_fn(inp, qkv_w, qkv_s, qkv_b)
        q, k, v = qkv.chunk(3, dim=-1)
        q = _rms_norm_bf16(q, norm_q_w).view(B, S, H, D)
        k = _rms_norm_bf16(k, norm_k_w).view(B, S, H, D)
        v = v.view(B, S, H, D)

        qf = q.float().view(B, S, H, D // 2, 2)
        q_rot = torch.stack(
            (qf[..., 0] * cos - qf[..., 1] * sin, qf[..., 0] * sin + qf[..., 1] * cos), dim=-1
        ).view(B, S, H, D).to(q.dtype)
        kf = k.float().view(B, S, H, D // 2, 2)
        k_rot = torch.stack(
            (kf[..., 0] * cos - kf[..., 1] * sin, kf[..., 0] * sin + kf[..., 1] * cos), dim=-1
        ).view(B, S, H, D).to(k.dtype)

        sa = self_attn_op(q_rot, k_rot, v).reshape(B, S, C)
        sa = linear_fn(sa, o_w, o_s, o_b)
        x = x + torch.where(mask_ref, m[0, 2], m[1, 2]) * sa

        # 2. Target-only Text Cross-Attention (cached K,V) + Audio Cross-Attention (per-clip cached K,V)
        x_ref = x[:, :half_tokens]
        x_tgt = x[:, half_tokens:]

        xn3 = F.layer_norm(x_tgt, (C,), norm3_w, norm3_b, 1e-6)
        qc = _rms_norm_bf16(linear_fn(xn3, cq_w, cq_s, cq_b), c_norm_q_w)
        qc = qc.view(B, half_tokens, H, D).transpose(1, 2)
        kc = k_ctx.expand(B, -1, -1, -1) if B > 1 else k_ctx
        vc = v_ctx.expand(B, -1, -1, -1) if B > 1 else v_ctx
        xc = F.scaled_dot_product_attention(qc, kc, vc).transpose(1, 2).reshape(B, half_tokens, C)
        x_tgt = x_tgt + linear_fn(xc, co_w, co_s, co_b)

        xt_f = x_tgt.reshape(B * f, hh * ww, C)
        xn4 = F.layer_norm(xt_f, (C,), norm4_w, norm4_b, 1e-6)
        qa = _rms_norm_bf16(linear_fn(xn4, aq_w, aq_s, aq_b), a_norm_q_w)
        qa = qa.view(B * f, hh * ww, H, D).transpose(1, 2)
        xa = F.scaled_dot_product_attention(qa, ka_b, va_b).transpose(1, 2).reshape(B * f, hh * ww, C)
        x_tgt = (xt_f + linear_fn(xa, ao_w, ao_s, ao_b)).view(B, half_tokens, C)

        x = torch.cat([x_ref, x_tgt], dim=1)

        # 3. FFN with mask-based modulation + fused GELU -> linear
        xn2 = F.layer_norm(x, (C,), None, None, 1e-6)
        ff_in = xn2 * (1.0 + torch.where(mask_ref, m[0, 4], m[1, 4])) + torch.where(mask_ref, m[0, 3], m[1, 3])
        if chunk_ffn:
            ff_out_0 = linear_fn(
                F.gelu(linear_fn(ff_in[:, :half_tokens], ff0_w, ff0_s, ff0_b), approximate="tanh"),
                ff2_w,
                ff2_s,
                ff2_b,
            )
            ff_out_1 = linear_fn(
                F.gelu(linear_fn(ff_in[:, half_tokens:], ff0_w, ff0_s, ff0_b), approximate="tanh"),
                ff2_w,
                ff2_s,
                ff2_b,
            )
            ff_out = torch.cat([ff_out_0, ff_out_1], dim=1)
        else:
            ff_mid = F.gelu(linear_fn(ff_in, ff0_w, ff0_s, ff0_b), approximate="tanh")
            ff_out = linear_fn(ff_mid, ff2_w, ff2_s, ff2_b)
        return x + torch.where(mask_ref, m[0, 5], m[1, 5]) * ff_out

    compiled_block = torch.compile(_shared_fast_block, mode="default", fullgraph=True)
    print(
        f"[fast_dit] Packed 30 {linear_backend}+{attention_backend}(NHD) blocks on {profile.arch_tag} "
        f"(stagger={stagger}) in {time.monotonic() - t_pack0:.2f}s",
        flush=True,
    )

    sys.path.insert(0, "/opt/TBDub")
    from diffsynth.models.tbdub_dit import sinusoidal_embedding_1d

    _is_offloaded = [False]

    def _move_packed_blocks(target_device: str | torch.device) -> None:
        dev = torch.device(target_device)
        non_blocking = dev.type == "cuda"
        for idx, blk_tuple in enumerate(packed_blocks):
            moved = []
            for item in blk_tuple:
                if item is None:
                    moved.append(None)
                elif item.device != dev:
                    # Preserve column-major transpose layout (`w.t()`) across CPU <-> GPU transfers!
                    if item.ndim == 2 and not item.is_contiguous() and item.t().is_contiguous():
                        moved.append(item.t().to(device=dev, non_blocking=non_blocking).t())
                    else:
                        moved.append(item.to(device=dev, non_blocking=non_blocking))
                else:
                    moved.append(item)
            packed_blocks[idx] = tuple(moved)

    def offload_to_cpu() -> None:
        if _is_offloaded[0]:
            return
        _move_packed_blocks("cpu")
        _is_offloaded[0] = True
        torch.cuda.empty_cache()

    def onload_to_gpu() -> None:
        if not _is_offloaded[0]:
            return
        _move_packed_blocks(device)
        torch.cuda.synchronize(device)
        _is_offloaded[0] = False

    def prepare_clip_audio_kv(
        dit_model,
        audio_feats: torch.Tensor,
        *,
        sequential_cfg: bool = False,
    ) -> dict[int, tuple[list[torch.Tensor], list[torch.Tensor]]]:
        """Precompute `audio_embeds` and per-block `audio_attn` K/V ONCE per clip.

        Returns `{0: (uncond_B1), 1: (cond_B1)}` when `sequential_cfg=True` (zero B=3/B=2 cache bloat),
        or `{0, 1, 2, 3}` for batched CFG.
        """
        aud_pair = torch.cat([torch.zeros_like(audio_feats), audio_feats], dim=0)  # [2, f, s_a, C_a]
        ae2 = dit_model.audio_embedding(aud_pair)  # [2, 20, 8, 3072]
        f_lat, s_a = int(ae2.shape[1]), int(ae2.shape[2])
        ae_flat = ae2.reshape(2 * f_lat, s_a, dim)

        ka_0, va_0 = [], []
        ka_1, va_1 = [], []
        ka_2, va_2 = [], []
        ka_3, va_3 = [], []
        for k_l, nk_l, v_l in aud_kv_layers:
            ka = nk_l(k_l(ae_flat)).view(2, f_lat, s_a, num_heads, head_dim).transpose(2, 3).contiguous()
            va = v_l(ae_flat).view(2, f_lat, s_a, num_heads, head_dim).transpose(2, 3).contiguous()
            ka_0.append(ka[0].contiguous())
            va_0.append(va[0].contiguous())
            ka_1.append(ka[1].contiguous())
            va_1.append(va[1].contiguous())
            if not sequential_cfg:
                ka_3.append(ka[[0, 0, 1]].reshape(3 * f_lat, num_heads, s_a, head_dim).contiguous())
                va_3.append(va[[0, 0, 1]].reshape(3 * f_lat, num_heads, s_a, head_dim).contiguous())
                ka_2.append(ka.reshape(2 * f_lat, num_heads, s_a, head_dim).contiguous())
                va_2.append(va.reshape(2 * f_lat, num_heads, s_a, head_dim).contiguous())
        if sequential_cfg:
            return {0: (ka_0, va_0), 1: (ka_1, va_1)}
        return {3: (ka_3, va_3), 2: (ka_2, va_2), 1: (ka_1, va_1), 0: (ka_0, va_0)}

    def fast_model_fn(
        dit_model,
        latents: torch.Tensor,
        timestep: torch.Tensor,
        ref_latents: torch.Tensor,
        audio_feats: torch.Tensor,
        use_motion_latents: bool = True,
        motion_latents_num_frames: int = 2,
        audio_kv_cache: dict[int, tuple[list[torch.Tensor], list[torch.Tensor]]] | None = None,
        audio_kv_key: int | None = None,
        **_kwargs,
    ) -> torch.Tensor:
        if _is_offloaded[0]:
            onload_to_gpu()
        t_val = timestep.to(dtype=latents.dtype, device=latents.device).reshape(1)
        t_pair = torch.cat([torch.zeros_like(t_val), t_val], dim=0)
        t_emb_2 = dit_model.time_embedding(sinusoidal_embedding_1d(dit_model.freq_dim, t_pair).to(latents.dtype))
        t_mod_2 = dit_model.time_projection(t_emb_2).unflatten(1, (6, dim))

        B_sz = int(ref_latents.shape[0])
        cache_key = B_sz if audio_kv_key is None else int(audio_kv_key)
        if audio_kv_cache is not None and cache_key in audio_kv_cache:
            ka_list, va_list = audio_kv_cache[cache_key]
        else:
            ae = dit_model.audio_embedding(audio_feats)
            f_lat, s_a = int(ae.shape[1]), int(ae.shape[2])
            ae_flat = ae.reshape(B_sz * f_lat, s_a, dim)
            ka_list, va_list = [], []
            for k_l, nk_l, v_l in aud_kv_layers:
                ka_list.append(nk_l(k_l(ae_flat)).view(B_sz * f_lat, s_a, num_heads, head_dim).transpose(1, 2).contiguous())
                va_list.append(v_l(ae_flat).view(B_sz * f_lat, s_a, num_heads, head_dim).transpose(1, 2).contiguous())

        if latents.shape[0] != B_sz:
            latents = latents.expand(B_sz, -1, -1, -1, -1)
        x = torch.cat([ref_latents, latents], dim=2)
        x = dit_model.patchify(x)
        f_tot, cur_h, cur_w = x.shape[2:]
        f_half = f_tot // 2
        cur_half = f_half * cur_h * cur_w
        split_idx = cur_half + (motion_latents_num_frames * cur_h * cur_w if use_motion_latents else 0)
        mask_ref = _get_split_mask(split_idx)
        x = x.permute(0, 2, 3, 4, 1).reshape(B_sz, f_tot * cur_h * cur_w, dim).contiguous()

        for i in range(len(packed_blocks)):
            x = compiled_block(
                x,
                ka_list[i],
                va_list[i],
                t_mod_2,
                freqs_cos,
                freqs_sin,
                mask_ref,
                *packed_blocks[i],
            )

        x_tgt = x[:, cur_half:, :]
        m_tokens = split_idx - cur_half
        head = dit_model.head
        xn = head.norm(x_tgt)
        hmod = head.modulation.to(dtype=t_emb_2.dtype)
        s0_shift, s0_scale = hmod[0, 0] + t_emb_2[0], hmod[0, 1] + t_emb_2[0]
        s1_shift, s1_scale = hmod[0, 0] + t_emb_2[1], hmod[0, 1] + t_emb_2[1]
        if m_tokens > 0:
            xh = torch.cat(
                [xn[:, :m_tokens] * (1.0 + s0_scale) + s0_shift, xn[:, m_tokens:] * (1.0 + s1_scale) + s1_shift],
                dim=1,
            )
        else:
            xh = xn * (1.0 + s1_scale) + s1_shift
        return dit_model.unpatchify(head.head(xh), (f_half, cur_h, cur_w))

    fast_model_fn.prepare_clip_audio_kv = prepare_clip_audio_kv  # type: ignore[attr-defined]
    fast_model_fn.offload_to_cpu = offload_to_cpu  # type: ignore[attr-defined]
    fast_model_fn.onload_to_gpu = onload_to_gpu  # type: ignore[attr-defined]
    fast_model_fn.linear_backend = linear_backend  # type: ignore[attr-defined]
    fast_model_fn.attention_backend = attention_backend  # type: ignore[attr-defined]
    fast_model_fn.offload_dit_for_vae = bool(profile.offload_dit_for_vae or (profile.is_low_vram and linear_backend == "bf16"))  # type: ignore[attr-defined]
    return fast_model_fn
