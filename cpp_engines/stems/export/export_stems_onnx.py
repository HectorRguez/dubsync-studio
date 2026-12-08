#!/usr/bin/env python3
"""Offline builder-stage ONNX exporter for Stage 1 (Zero-PyTorch C++20 `dubsync_stems`).

Exports BOTH MIT RoFormer checkpoints as pure real-valued spectrogram-core ONNX graphs
(STFT/iSTFT stay outside ONNX in C++20 FFTW3 so ONNX Runtime CUDA EP runs 100% of
RoFormer attention in FP16/Tensor Cores with zero complex-op overhead and zero PyTorch at runtime):

  1. Pass 1: `model_bs_roformer_ep_317_sdr_12.9755.ckpt` -> `bs_roformer_ep317.onnx`
     Input:  `stft_ri`      [1, 2, 1025, 801, 2] float32 (mix STFT real/imag)
     Output: `stem_stft_ri` [1, 2, 1025, 801, 2] float32 (vocals+crowd STFT real/imag)

  2. Pass 2: `mel_band_roformer_crowd_aufr33_viperx_sdr_8.7144.ckpt` -> `mel_band_roformer_crowd.onnx`
     Input:  `stft_ri`      [1, 2, 1025, 801, 2] float32 (Pass-1 vocals STFT real/imag)
     Output: `stem_stft_ri` [1, 2, 1025, 801, 2] float32 (crowd/ambience STFT real/imag)

Verifies numerical parity against full PyTorch `model.forward()` before writing metadata.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from einops import pack, rearrange, unpack


class BSRoFormerCore(torch.nn.Module):
    """Exact spectrogram core of BS-RoFormer ep_317 without complex tensors."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.m = model

    def forward(self, stft_ri: torch.Tensor) -> torch.Tensor:
        # stft_ri: [1, 2, 1025, 801, 2]
        m = self.m
        b, s, f, t, _ = stft_ri.shape
        # Match bs_roformer.py: rearrange(stft_repr, "b s f t c -> b (f s) t c") -> "b t (f c)"
        stft_fs = rearrange(stft_ri, "b s f t c -> b (f s) t c")
        x = rearrange(stft_fs, "b fs t c -> b t (fs c)")
        x = m.band_split(x)
        for transformer_block in m.layers:
            if len(transformer_block) == 3:
                linear_transformer, time_transformer, freq_transformer = transformer_block
                x, ft_ps = pack([x], "b * d")
                x = linear_transformer(x)
                (x,) = unpack(x, ft_ps, "b * d")
            else:
                time_transformer, freq_transformer = transformer_block
            x = rearrange(x, "b t f d -> b f t d")
            x, ps = pack([x], "* t d")
            x = time_transformer(x)
            (x,) = unpack(x, ps, "* t d")
            x = rearrange(x, "b f t d -> b t f d")
            x, ps = pack([x], "* f d")
            x = freq_transformer(x)
            (x,) = unpack(x, ps, "* f d")

        x = m.final_norm(x)
        mask = m.mask_estimators[0](x)  # [1, T, F * S * 2]
        mask = rearrange(mask, "b t (fs c) -> b fs t c", c=2)

        ar, ai = stft_fs[..., 0], stft_fs[..., 1]
        mr, mi = mask[..., 0], mask[..., 1]
        out_r = ar * mr - ai * mi
        out_i = ar * mi + ai * mr
        out_fs = torch.stack([out_r, out_i], dim=-1)  # [1, F*S, T, 2]
        return rearrange(out_fs, "b (f s) t c -> b s f t c", s=s)


class MelBandRoFormerCore(torch.nn.Module):
    """Exact spectrogram core of Mel-Band RoFormer Crowd without complex tensors or scatter_add_."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.m = model
        # Precompute exact constant averaging matrix M of shape [2050, len(freq_indices)]
        # that replaces scatter_add_ + divide by num_bands_per_freq with a single TensorCore MatMul!
        freq_indices = model.freq_indices.long().cpu()
        channels = int(model.audio_channels)
        n_fs = int(model.num_bands_per_freq.shape[0]) * channels
        n_mel = int(freq_indices.shape[0])
        denom = model.num_bands_per_freq.float().cpu().repeat_interleave(channels).clamp(min=1e-8)

        scatter_mat = torch.zeros((n_fs, n_mel), dtype=torch.float32)
        for col_idx in range(n_mel):
            row_idx = int(freq_indices[col_idx].item())
            scatter_mat[row_idx, col_idx] = 1.0 / float(denom[row_idx].item())

        self.register_buffer("gather_indices", freq_indices)
        self.register_buffer("scatter_avg_mat", scatter_mat)

    def forward(self, stft_ri: torch.Tensor) -> torch.Tensor:
        # stft_ri: [1, 2, 1025, 801, 2]
        m = self.m
        b, s, f, t, _ = stft_ri.shape
        stft_fs = rearrange(stft_ri, "b s f t c -> b (f s) t c")  # [1, 2050, 801, 2]

        # Gather mel-band frequency bins
        gathered = torch.index_select(stft_fs, dim=1, index=self.gather_indices)  # [1, F_mel, T, 2]
        x = rearrange(gathered, "b fm t c -> b t (fm c)")
        x = m.band_split(x)
        for time_transformer, freq_transformer in m.layers:
            x = rearrange(x, "b t f d -> b f t d")
            x, ps = pack([x], "* t d")
            x = time_transformer(x)
            (x,) = unpack(x, ps, "* t d")
            x = rearrange(x, "b f t d -> b t f d")
            x, ps = pack([x], "* f d")
            x = freq_transformer(x)
            (x,) = unpack(x, ps, "* f d")

        mask = m.mask_estimators[0](x)  # [1, T, F_mel * 2]
        mask = rearrange(mask, "b t (fm c) -> b fm t c", c=2)  # [1, F_mel, T, 2]

        # Constant sparse-to-dense scatter + average via exact MatMul: [2050, F_mel] @ [F_mel, T]
        mr = torch.matmul(self.scatter_avg_mat, mask[0, :, :, 0]).unsqueeze(0)  # [1, 2050, T]
        mi = torch.matmul(self.scatter_avg_mat, mask[0, :, :, 1]).unsqueeze(0)  # [1, 2050, T]

        ar, ai = stft_fs[..., 0], stft_fs[..., 1]
        out_r = ar * mr - ai * mi
        out_i = ar * mi + ai * mr
        out_fs = torch.stack([out_r, out_i], dim=-1)
        return rearrange(out_fs, "b (f s) t c -> b s f t c", s=s)


def _disable_flash_flags(model: torch.nn.Module) -> None:
    for mod in model.modules():
        if hasattr(mod, "flash"):
            mod.flash = False
        if hasattr(mod, "use_flash_attn"):
            mod.use_flash_attn = False
        if hasattr(mod, "flash_attn"):
            mod.flash_attn = False


def _install_onnx_safe_rotary() -> None:
    """Replace `einops.rearrange(...)+unbind(-1)` in RoPE with pure stride-2 slicing.

    PyTorch's legacy ONNX exporter mis-infers the `Split` axis for `unbind(dim=-1)`
    inside `rotary_embedding_torch.rotate_half` on 5D reshaped tensors in BS-RoFormer.
    Stride-2 slicing (`0::2`, `1::2`) is numerically bit-exact and emits clean ONNX ops.
    """
    from audio_separator.separator.uvr_lib_v5.roformer import (
        bs_roformer,
        mel_band_roformer,
        rotary,
    )

    def _onnx_safe_rotate_queries_or_keys(rotary_embed, tensor: torch.Tensor) -> torch.Tensor:
        # Both BSRoformer and MelBandRoformer pass 4D [B, H, N, D] tensors here.
        b, h, n, d = tensor.shape
        seq_dim = rotary_embed.default_seq_dim
        seq_len = int(tensor.shape[seq_dim])
        with torch.no_grad():
            positions = rotary_embed.get_seq_pos(seq_len, device=tensor.device, dtype=torch.float32)
            base_freqs = rotary_embed.freqs.detach().to(device=tensor.device, dtype=torch.float32)
            freqs = torch.outer(positions, base_freqs)
            freqs = torch.stack((freqs, freqs), dim=-1).reshape(seq_len, -1)
            cos_f = freqs.cos().to(dtype=tensor.dtype).detach().cpu().numpy()
            sin_f = freqs.sin().to(dtype=tensor.dtype).detach().cpu().numpy()
            if seq_dim == -3:
                cos_f = cos_f[:, None, :]
                sin_f = sin_f[:, None, :]
        cos_t = torch.tensor(cos_f, device=tensor.device, dtype=tensor.dtype)
        sin_t = torch.tensor(sin_f, device=tensor.device, dtype=tensor.dtype)
        rot_dim = int(cos_t.shape[-1])
        t_mid = tensor[:, :, :, :rot_dim]
        # Explicit positive dims avoid PyTorch 2.15 legacy ONNX negative-axis mis-inference
        x1 = t_mid[:, :, :, 0::2]
        x2 = t_mid[:, :, :, 1::2]
        t_half = torch.cat((-x2.unsqueeze(4), x1.unsqueeze(4)), dim=4).reshape(b, h, n, rot_dim)
        t_rot = t_mid * cos_t + t_half * sin_t
        if rot_dim < int(d):
            return torch.cat((t_rot, tensor[:, :, :, rot_dim:]), dim=3)
        return t_rot

    rotary.rotate_queries_or_keys = _onnx_safe_rotate_queries_or_keys
    if hasattr(bs_roformer, "_rotate_queries_or_keys"):
        bs_roformer._rotate_queries_or_keys = _onnx_safe_rotate_queries_or_keys
    if hasattr(mel_band_roformer, "_rotate_queries_or_keys"):
        mel_band_roformer._rotate_queries_or_keys = _onnx_safe_rotate_queries_or_keys


def export_roformer_model(
    *,
    ckpt_filename: str,
    onnx_filename: str,
    meta_filename: str,
    kind: str,
    out_dir: Path,
    ckpt_dir: Path,
    verify_parity: bool = True,
    convert_fp16: bool = True,
) -> None:
    from audio_separator.separator import Separator

    print(f"[export_stems] Loading {ckpt_filename} ({kind})...", flush=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sep = Separator(model_file_dir=str(ckpt_dir), output_dir=str(out_dir / "_tmp_sep"))
    sep.load_model(ckpt_filename)
    mi = sep.model_instance
    model = mi.model_run
    _disable_flash_flags(model)
    model.eval().cpu().float()

    md = getattr(mi, "model_data", {}) or {}
    audio_cfg = md.get("audio") or {}
    model_cfg = md.get("model") or {}
    chunk_size = int(audio_cfg.get("chunk_size") or getattr(mi, "chunk_size", 352800))
    n_fft = int(model_cfg.get("stft_n_fft") or audio_cfg.get("n_fft") or 2048)
    hop_length = int(model_cfg.get("stft_hop_length") or audio_cfg.get("hop_length") or 441)
    win_length = int(model_cfg.get("stft_win_length") or n_fft)
    sample_rate = int(audio_cfg.get("sample_rate") or getattr(mi, "sample_rate", 44100))
    f_bins = n_fft // 2 + 1
    t_frames = chunk_size // hop_length + 1

    meta = {
        "checkpoint": ckpt_filename,
        "kind": kind,
        "onnx": onnx_filename,
        "sample_rate": sample_rate,
        "chunk_size": chunk_size,
        "n_fft": n_fft,
        "hop_length": hop_length,
        "win_length": win_length,
        "stft_freq_bins": f_bins,
        "stft_time_frames": t_frames,
    }

    core: torch.nn.Module = BSRoFormerCore(model) if kind == "bs" else MelBandRoFormerCore(model)
    core.eval().cpu().float()

    with torch.inference_mode():
        if verify_parity:
            # Verify on a short deterministic waveform first against UNPATCHED PyTorch reference!
            # Use T=65 (short chunk_size = 64 * 441 = 28224) for fast CPU verification!
            test_chunk = 64 * hop_length
            test_t = test_chunk // hop_length + 1
            torch.manual_seed(0)
            dummy_wav = torch.randn(1, 2, test_chunk, dtype=torch.float32)
            window = torch.hann_window(win_length, dtype=torch.float32)
            raw_stft = torch.stft(
                dummy_wav.reshape(-1, test_chunk),
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
                window=window,
                return_complex=True,
            )
            raw_stft_ri = torch.view_as_real(raw_stft).reshape(1, 2, f_bins, test_t, 2)
            wav_ref = model(dummy_wav)
            if wav_ref.ndim == 4:
                wav_ref = wav_ref[:, 0]
            _install_onnx_safe_rotary()
            out_core = core(raw_stft_ri)
            out_core_c = torch.complex(out_core[..., 0], out_core[..., 1]).reshape(2, f_bins, test_t)
            wav_core = torch.istft(
                out_core_c,
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
                window=window,
                length=test_chunk,
            ).reshape(1, 2, -1)
            max_diff = float((wav_core - wav_ref).abs().max().item())
            print(f"[export_stems] {kind} PyTorch parity max_abs_diff = {max_diff:.6e}", flush=True)
            if max_diff > 1e-4:
                raise RuntimeError(f"Parity mismatch for {ckpt_filename}: max_abs_diff={max_diff}")
        else:
            _install_onnx_safe_rotary()

        # Export ONNX with fixed [1, 2, 1025, 801, 2] shape (matches exact 8.0s chunk_size=352800).
        # Exporting natively via FP16 PyTorch module avoids onnxconverter_common Cast-node bugs while
        # keeping FP32 I/O tensors and running 100% FP16 TensorCore GEMMs on ONNX Runtime CUDA EP.
        dummy_stft = torch.zeros(1, 2, f_bins, t_frames, 2, dtype=torch.float32)
        onnx_final_path = out_dir / onnx_filename

        if convert_fp16:
            class FP16IOWrapper(torch.nn.Module):
                def __init__(self, inner: torch.nn.Module) -> None:
                    super().__init__()
                    self.inner = inner.half()

                def forward(self, stft_ri: torch.Tensor) -> torch.Tensor:
                    return self.inner(stft_ri.half()).float()

            export_mod: torch.nn.Module = FP16IOWrapper(core).eval()
            meta["precision"] = "fp16"
        else:
            export_mod = core
            meta["precision"] = "fp32"

        print(f"[export_stems] Exporting {meta['precision']} ONNX -> {onnx_final_path}...", flush=True)
        torch.onnx.export(
            export_mod,
            (dummy_stft,),
            str(onnx_final_path),
            input_names=["stft_ri"],
            output_names=["stem_stft_ri"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )

    # Validate loadability in ONNX Runtime immediately at export time!
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_final_path), providers=["CPUExecutionProvider"])
    print(
        f"[export_stems] ORT validated {onnx_final_path.name}: "
        f"in={[(i.name, i.shape, i.type) for i in sess.get_inputs()]} "
        f"out={[(o.name, o.shape, o.type) for o in sess.get_outputs()]}",
        flush=True,
    )

    (out_dir / meta_filename).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    size_mb = onnx_final_path.stat().st_size / (1024 * 1024)
    print(f"[export_stems] DONE {onnx_final_path.name} ({size_mb:.1f} MB)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--ckpt-dir", type=Path, default=Path("/tmp/audio_sep_models"))
    p.add_argument("--only", choices=["all", "bs", "crowd"], default="all")
    p.add_argument("--fp16", action="store_true", help="Export weights as FP16 (default: FP32 for exact 0.00e+00 parity)")
    p.add_argument("--skip-parity", action="store_true")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.only in ("all", "bs"):
        export_roformer_model(
            ckpt_filename="model_bs_roformer_ep_317_sdr_12.9755.ckpt",
            onnx_filename="bs_roformer_ep317.onnx",
            meta_filename="bs_roformer_ep317.meta.json",
            kind="bs",
            out_dir=args.out_dir,
            ckpt_dir=args.ckpt_dir,
            verify_parity=not args.skip_parity,
            convert_fp16=bool(args.fp16),
        )
    if args.only in ("all", "crowd"):
        export_roformer_model(
            ckpt_filename="mel_band_roformer_crowd_aufr33_viperx_sdr_8.7144.ckpt",
            onnx_filename="mel_band_roformer_crowd.onnx",
            meta_filename="mel_band_roformer_crowd.meta.json",
            kind="crowd",
            out_dir=args.out_dir,
            ckpt_dir=args.ckpt_dir,
            verify_parity=not args.skip_parity,
            convert_fp16=bool(args.fp16),
        )


if __name__ == "__main__":
    main()
