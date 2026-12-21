"""Stage 5 (GPU) — Single verified RTX 5090 (sm_120) FastDiT engine.

Empirically optimal Blackwell `sm_120` configuration:
  - `torchao` INT8 W8A8 dynamic quantization (cuBLASLt `_int_mm`)
  - `SageAttention 2++` (`sm_120` INT8 QK + FP8 PV)
  - `torch.compile(mode="default")` (6.41 s/clip steady, 3.9 min faster cold compile than max-autotune)
"""

from __future__ import annotations

import sys
import time


def build_tbdub_rope_tables(freqs_0, freqs_1, freqs_2, *, f: int = 20, h: int = 16, w: int = 16):
    """Build 3D RoPE `(cos, sin)` of shape `[1, 2*f*h*w, 1, C]` for TBDub `[ref_latents, tgt_latents]`.

    Reference tokens share temporal positions `[0..f-1]` with target tokens while occupying shifted
    spatial positions `[h..2h-1, w..2w-1]` so every target frame attends 1:1 to its reference face.
    Accepts either `torch.Tensor` (GPU runtime) or `numpy.ndarray` (CPU unit tests).
    """
    import numpy as np

    if isinstance(freqs_0, np.ndarray):
        ref_freqs = np.concatenate(
            [
                np.broadcast_to(freqs_0[:f].reshape(f, 1, 1, -1), (f, h, w, freqs_0.shape[-1])),
                np.broadcast_to(freqs_1[h : 2 * h].reshape(1, h, 1, -1), (f, h, w, freqs_1.shape[-1])),
                np.broadcast_to(freqs_2[w : 2 * w].reshape(1, 1, w, -1), (f, h, w, freqs_2.shape[-1])),
            ],
            axis=-1,
        )
        tgt_freqs = np.concatenate(
            [
                np.broadcast_to(freqs_0[:f].reshape(f, 1, 1, -1), (f, h, w, freqs_0.shape[-1])),
                np.broadcast_to(freqs_1[:h].reshape(1, h, 1, -1), (f, h, w, freqs_1.shape[-1])),
                np.broadcast_to(freqs_2[:w].reshape(1, 1, w, -1), (f, h, w, freqs_2.shape[-1])),
            ],
            axis=-1,
        )
        freqs_c = np.concatenate([ref_freqs, tgt_freqs], axis=0).reshape(1, 2 * f * h * w, 1, -1)
        return np.ascontiguousarray(freqs_c.real, dtype=np.float32), np.ascontiguousarray(
            freqs_c.imag, dtype=np.float32
        )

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


def build_fast_dit_engine(pipeline, text_emb):
    """Build compiled INT8 W8A8 + SageAttention 2++ FastDiT forward function for TBDub V1.1 Teacher."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sageattention import sageattn_qk_int8_pv_fp8_cuda
    from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_

    dit = pipeline.dit
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    dit.to(device=device, dtype=dtype).eval()
    text_emb = dit.text_embedding(text_emb.to(device=device, dtype=dtype))

    @torch.library.custom_op(
        "dubsync::sage2pp_fp8",
        mutates_args=(),
        schema="(Tensor q, Tensor k, Tensor v) -> Tensor",
    )
    def _sage2pp_op(q, k, v):
        return sageattn_qk_int8_pv_fp8_cuda(
            q, k, v, tensor_layout="HND", is_causal=False, pv_accum_dtype="fp32+fp32"
        ).contiguous()

    @_sage2pp_op.register_fake
    def _sage2pp_fake(q, k, v):
        return torch.empty(q.shape, dtype=q.dtype, device=q.device)

    # Quantize all large projections (>=1024) in the 30 DiT blocks with INT8 W8A8
    q_cfg = Int8DynamicActivationInt8WeightConfig()
    filt = lambda m, _fqn: isinstance(m, nn.Linear) and m.in_features >= 1024 and m.out_features >= 1024
    for blk in dit.blocks:
        quantize_(blk, q_cfg, filter_fn=filt)

    # Precompute FP32 real 3D RoPE cos/sin for fixed TBDub shape (f=20, h=16, w=16 -> 10,240 tokens).
    freqs_cos, freqs_sin = build_tbdub_rope_tables(dit.freqs[0], dit.freqs[1], dit.freqs[2])
    freqs_cos = freqs_cos.to(device=device)
    freqs_sin = freqs_sin.to(device=device)

    class FastDiTBlock(nn.Module):
        def __init__(self, orig_block, txt_emb):
            super().__init__()
            self.num_heads = orig_block.self_attn.num_heads
            self.head_dim = orig_block.self_attn.head_dim
            self.norm1 = orig_block.norm1
            self.norm2 = orig_block.norm2
            self.norm3 = orig_block.norm3
            self.norm4 = getattr(orig_block, "norm4", None)
            self.self_attn = orig_block.self_attn
            self.cross_attn = orig_block.cross_attn
            self.audio_attn = orig_block.audio_attn
            self.ffn = orig_block.ffn
            self.modulation = orig_block.modulation
            with torch.no_grad():
                k_ctx = self.cross_attn.norm_k(self.cross_attn.k(txt_emb))
                v_ctx = self.cross_attn.v(txt_emb)
                self.register_buffer(
                    "k_ctx",
                    k_ctx.view(1, -1, self.num_heads, self.head_dim).transpose(1, 2).contiguous(),
                    persistent=False,
                )
                self.register_buffer(
                    "v_ctx",
                    v_ctx.view(1, -1, self.num_heads, self.head_dim).transpose(1, 2).contiguous(),
                    persistent=False,
                )

        def forward(
            self,
            x: torch.Tensor,
            audio_embeds: torch.Tensor,
            t_mod_2: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            split_idx: int,
        ) -> torch.Tensor:
            B, S, C = x.shape
            H, D = self.num_heads, self.head_dim
            m = self.modulation.to(dtype=t_mod_2.dtype) + t_mod_2

            # 1. Self-Attention with FP32 real RoPE + 2-scalar modulation
            xn = self.norm1(x)
            inp = torch.cat(
                [xn[:, :split_idx] * (1.0 + m[0, 1]) + m[0, 0], xn[:, split_idx:] * (1.0 + m[1, 1]) + m[1, 0]],
                dim=1,
            )
            q = self.self_attn.norm_q(self.self_attn.q(inp)).view(B, S, H, D)
            k = self.self_attn.norm_k(self.self_attn.k(inp)).view(B, S, H, D)
            v = self.self_attn.v(inp).view(B, S, H, D)

            qf = q.float().view(B, S, H, D // 2, 2)
            q_rot = torch.stack(
                (qf[..., 0] * cos - qf[..., 1] * sin, qf[..., 0] * sin + qf[..., 1] * cos), dim=-1
            ).view(B, S, H, D).to(q.dtype)
            kf = k.float().view(B, S, H, D // 2, 2)
            k_rot = torch.stack(
                (kf[..., 0] * cos - kf[..., 1] * sin, kf[..., 0] * sin + kf[..., 1] * cos), dim=-1
            ).view(B, S, H, D).to(k.dtype)

            sa = _sage2pp_op(q_rot.transpose(1, 2), k_rot.transpose(1, 2), v.transpose(1, 2))
            sa = self.self_attn.o(sa.transpose(1, 2).reshape(B, S, C))
            x = torch.cat(
                [x[:, :split_idx] + m[0, 2] * sa[:, :split_idx], x[:, split_idx:] + m[1, 2] * sa[:, split_idx:]],
                dim=1,
            )

            # 2. Target-only Text Cross-Attention (cached K, V) + Audio Cross-Attention
            half_s = S // 2
            x_ref, x_tgt = x[:, :half_s], x[:, half_s:]

            qc = self.cross_attn.norm_q(self.cross_attn.q(self.norm3(x_tgt)))
            qc = qc.view(B, half_s, H, D).transpose(1, 2)
            kc = self.k_ctx.expand(B, -1, -1, -1) if B > 1 else self.k_ctx
            vc = self.v_ctx.expand(B, -1, -1, -1) if B > 1 else self.v_ctx
            xc = F.scaled_dot_product_attention(qc, kc, vc).transpose(1, 2).reshape(B, half_s, C)
            x_tgt = x_tgt + self.cross_attn.o(xc)

            if self.audio_attn is not None and audio_embeds is not None:
                f_lat = audio_embeds.shape[1]
                hw = half_s // f_lat
                xt_f = x_tgt.view(B * f_lat, hw, C)
                ae_f = audio_embeds.view(B * f_lat, audio_embeds.shape[2], C)
                qa = self.audio_attn.norm_q(self.audio_attn.q(self.norm4(xt_f))).view(B * f_lat, hw, H, D).transpose(1, 2)
                ka = self.audio_attn.norm_k(self.audio_attn.k(ae_f)).view(B * f_lat, -1, H, D).transpose(1, 2)
                va = self.audio_attn.v(ae_f).view(B * f_lat, -1, H, D).transpose(1, 2)
                xa = F.scaled_dot_product_attention(qa, ka, va).transpose(1, 2).reshape(B * f_lat, hw, C)
                x_tgt = (xt_f + self.audio_attn.o(xa)).view(B, half_s, C)

            x = torch.cat([x_ref, x_tgt], dim=1)

            # 3. FFN with 2-scalar modulation
            xn2 = self.norm2(x)
            ff_in = torch.cat(
                [xn2[:, :split_idx] * (1.0 + m[0, 4]) + m[0, 3], xn2[:, split_idx:] * (1.0 + m[1, 4]) + m[1, 3]],
                dim=1,
            )
            ff_out = self.ffn(ff_in)
            return torch.cat(
                [x[:, :split_idx] + m[0, 5] * ff_out[:, :split_idx], x[:, split_idx:] + m[1, 5] * ff_out[:, split_idx:]],
                dim=1,
            )

    t_c0 = time.monotonic()
    fast_blocks = nn.ModuleList([FastDiTBlock(blk, text_emb) for blk in dit.blocks]).to(device=device)
    for idx in range(len(fast_blocks)):
        fast_blocks[idx] = torch.compile(fast_blocks[idx], mode="default", fullgraph=False)
    print(f"[fast_dit] Compiled 30 INT8+Sage2++ blocks (mode=default) in {time.monotonic() - t_c0:.2f}s", flush=True)

    sys.path.insert(0, "/opt/TBDub")
    from diffsynth.models.tbdub_dit import sinusoidal_embedding_1d

    def fast_model_fn(
        dit_model,
        latents: torch.Tensor,
        timestep: torch.Tensor,
        ref_latents: torch.Tensor,
        audio_feats: torch.Tensor,
        use_motion_latents: bool = True,
        motion_latents_num_frames: int = 2,
        **_kwargs,
    ) -> torch.Tensor:
        t_val = timestep.to(dtype=latents.dtype, device=latents.device).reshape(1)
        t_pair = torch.cat([torch.zeros_like(t_val), t_val], dim=0)
        t_emb_2 = dit_model.time_embedding(sinusoidal_embedding_1d(dit_model.freq_dim, t_pair).to(latents.dtype))
        t_mod_2 = dit_model.time_projection(t_emb_2).unflatten(1, (6, dit_model.dim))
        audio_embeds = dit_model.audio_embedding(audio_feats)

        B_sz = int(ref_latents.shape[0])
        if latents.shape[0] != B_sz:
            latents = latents.expand(B_sz, -1, -1, -1, -1)
        x = torch.cat([ref_latents, latents], dim=2)
        x = dit_model.patchify(x)
        f_tot, hh, ww = x.shape[2:]
        f_half = f_tot // 2
        half_tokens = f_half * hh * ww
        split_idx = half_tokens + (motion_latents_num_frames * hh * ww if use_motion_latents else 0)
        x = x.permute(0, 2, 3, 4, 1).reshape(B_sz, f_tot * hh * ww, dit_model.dim).contiguous()

        for blk in fast_blocks:
            x = blk(x, audio_embeds, t_mod_2, freqs_cos, freqs_sin, split_idx)

        x_tgt = x[:, half_tokens:, :]
        m_tokens = split_idx - half_tokens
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
        return dit_model.unpatchify(head.head(xh), (f_half, hh, ww))

    return fast_model_fn
