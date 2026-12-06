#!/usr/bin/env python3
"""Offline ONNX exporter for LatentSync v1.6 (512x512) -> TensorRT C++ engine.

PyTorch is ONLY used here offline to emit static/profiled `.onnx` graphs.
At inference time, `dubsync_lipsync` (C++20 + CUDA + TensorRT + OpenCV) runs
with ZERO PyTorch and ZERO Python.

Exports:
  1. latentsync_whisper_enc.onnx : mel [1, 80, 3000] FP16 -> audio_feat [1, 1500, 384] FP16
  2. latentsync_vae_enc.onnx     : image [B, 3, 512, 512] FP16 -> scaled_latent [B, 4, 64, 64] FP16
  3. latentsync_vae_dec.onnx     : scaled_latent [B, 4, 64, 64] FP16 -> image [B, 3, 512, 512] FP16
  4. latentsync_unet3d.onnx      : sample [B, 13, F, 64, 64] FP16, timestep [1] FP32,
                                   audio_embeds [B*F, 50, 384] FP16 -> noise_pred [B, 4, F, 64, 64] FP16
  5. scheduler_ddim.json         : Exact DDIM alphas_cumprod / betas / shift / scaling constants
  6. mask_512.bin                : Pre-resized float32 [1, 512, 512] lower-face mask
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn


class WhisperEncoderWrapper(nn.Module):
    def __init__(self, whisper_model: nn.Module):
        super().__init__()
        self.encoder = whisper_model.encoder

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        # Exact match to LatentSync Audio2Feature (include_embeddings=True):
        # Collects pre-block + 4 transformer block outputs -> [1, 1500, 5, 384]
        enc = self.encoder
        x = torch.nn.functional.gelu(enc.conv1(mel))
        x = torch.nn.functional.gelu(enc.conv2(x))
        x = x.permute(0, 2, 1)
        x = (x + enc.positional_embedding).to(x.dtype)
        embs = [x]
        for block in enc.blocks:
            x = block(x)
            embs.append(x)
        # Stack along dim=2 -> [1, 1500, 5, 384]
        return torch.stack(embs, dim=2)


class VAEEncoderWrapper(nn.Module):
    def __init__(self, vae: nn.Module):
        super().__init__()
        self.vae = vae
        self.scaling = float(getattr(vae.config, "scaling_factor", 0.18215))
        self.shift = float(getattr(vae.config, "shift_factor", 0.0) or 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Deterministic posterior mean avoids per-call RNG divergence while preserving full fidelity
        mean = self.vae.encode(x).latent_dist.mean
        return (mean - self.shift) * self.scaling


class VAEDecoderWrapper(nn.Module):
    def __init__(self, vae: nn.Module):
        super().__init__()
        self.vae = vae
        self.scaling = float(getattr(vae.config, "scaling_factor", 0.18215))
        self.shift = float(getattr(vae.config, "shift_factor", 0.0) or 0.0)

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        z = latents / self.scaling + self.shift
        return self.vae.decode(z).sample


class UNet3DWrapper(nn.Module):
    def __init__(self, unet: nn.Module):
        super().__init__()
        self.unet = unet

    def forward(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self.unet(sample, timestep, encoder_hidden_states=encoder_hidden_states).sample


def export_all(
    latentsync_root: Path,
    out_dir: Path,
    *,
    num_frames: int = 16,
    resolution: int = 512,
    cfg_batch: int = 2,
    opset: int = 17,
) -> None:
    sys.path.insert(0, str(latentsync_root))
    import types
    for _mod in ("decord", "ffmpeg"):
        if _mod not in sys.modules:
            _m = types.ModuleType(_mod)
            _m.AudioReader = object
            _m.VideoReader = object
            sys.modules[_mod] = _m
    from diffusers import AutoencoderKL, DDIMScheduler
    from omegaconf import OmegaConf
    from latentsync.models.unet import UNet3DConditionModel
    from latentsync.whisper.whisper import load_model

    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    dtype = torch.float16

    # 1. Whisper Tiny Audio Encoder (export in FP32 so custom LayerNorm casts cleanly; TRT compiles to FP16!)
    print("[1/5] Exporting Whisper Tiny audio encoder -> ONNX...", flush=True)
    whisper_ckpt = latentsync_root / "checkpoints" / "whisper" / "tiny.pt"
    w_model = load_model(str(whisper_ckpt), device=device)
    w_model.eval().float()
    w_wrap = WhisperEncoderWrapper(w_model).eval()
    dummy_mel = torch.randn(1, 80, 3000, device=device, dtype=torch.float32)
    with torch.inference_mode():
        torch.onnx.export(
            w_wrap,
            (dummy_mel,),
            str(out_dir / "latentsync_whisper_enc.onnx"),
            input_names=["mel"],
            output_names=["audio_features"],
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )
    del w_model, w_wrap
    torch.cuda.empty_cache()

    # 2. AutoencoderKL (stabilityai/sd-vae-ft-mse)
    print("[2/5] Exporting VAE Encoder & Decoder -> ONNX...", flush=True)
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=dtype).to(device).eval()
    vae_enc = VAEEncoderWrapper(vae).eval()
    vae_dec = VAEDecoderWrapper(vae).eval()

    lat_h = resolution // 8
    dummy_img = torch.randn(num_frames, 3, resolution, resolution, device=device, dtype=dtype)
    dummy_lat = torch.randn(num_frames, 4, lat_h, lat_h, device=device, dtype=dtype)

    with torch.inference_mode():
        torch.onnx.export(
            vae_enc,
            (dummy_img,),
            str(out_dir / "latentsync_vae_enc.onnx"),
            input_names=["image"],
            output_names=["latent"],
            dynamic_axes={"image": {0: "batch"}, "latent": {0: "batch"}},
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )
        torch.onnx.export(
            vae_dec,
            (dummy_lat,),
            str(out_dir / "latentsync_vae_dec.onnx"),
            input_names=["latent"],
            output_names=["image"],
            dynamic_axes={"latent": {0: "batch"}, "image": {0: "batch"}},
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )

    vae_meta = {
        "scaling_factor": float(getattr(vae.config, "scaling_factor", 0.18215)),
        "shift_factor": float(getattr(vae.config, "shift_factor", 0.0) or 0.0),
    }
    del vae, vae_enc, vae_dec
    torch.cuda.empty_cache()

    # 3. LatentSync v1.6 UNet3D (512x512 -> 64x64 latent)
    # Load in FP16 directly to keep peak host RAM under ~8 GB (fits even 12.7 GB T4 VMs)
    print("[3/5] Exporting LatentSync v1.6 UNet3D -> ONNX (external data for TRT)...", flush=True)
    import gc
    config = OmegaConf.load(str(latentsync_root / "configs" / "unet" / "stage2_512.yaml"))
    unet_ckpt = latentsync_root / "checkpoints" / "latentsync_unet.pt"
    unet = UNet3DConditionModel(**OmegaConf.to_container(config.model)).half()
    sd = torch.load(str(unet_ckpt), map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    for k in list(sd.keys()):
        if isinstance(sd[k], torch.Tensor) and sd[k].is_floating_point():
            sd[k] = sd[k].half()
    unet.load_state_dict(sd, strict=True)
    del sd
    gc.collect()
    unet = unet.to(device=device, dtype=dtype).eval()
    unet_wrap = UNet3DWrapper(unet).eval()

    dummy_sample = torch.randn(cfg_batch, 13, num_frames, lat_h, lat_h, device=device, dtype=dtype)
    dummy_t = torch.tensor([500], device=device, dtype=torch.int64)
    dummy_audio = torch.randn(cfg_batch * num_frames, 50, 384, device=device, dtype=dtype)

    unet_dir = out_dir / "unet3d_onnx"
    unet_dir.mkdir(parents=True, exist_ok=True)
    unet_onnx_path = unet_dir / "latentsync_unet3d.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            unet_wrap,
            (dummy_sample, dummy_t, dummy_audio),
            str(unet_onnx_path),
            input_names=["sample", "timestep", "audio_embeds"],
            output_names=["noise_pred"],
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )
    del unet, unet_wrap
    torch.cuda.empty_cache()

    # 4. DDIM Scheduler exact constants
    print("[4/5] Writing exact DDIM scheduler & mask metadata...", flush=True)
    sched = DDIMScheduler.from_pretrained(str(latentsync_root / "configs"))
    sched_data = {
        "num_train_timesteps": int(sched.config.num_train_timesteps),
        "beta_start": float(sched.config.beta_start),
        "beta_end": float(sched.config.beta_end),
        "beta_schedule": str(sched.config.beta_schedule),
        "prediction_type": str(getattr(sched.config, "prediction_type", "epsilon")),
        "steps_offset": int(getattr(sched.config, "steps_offset", 1)),
        "alphas_cumprod": [float(x) for x in sched.alphas_cumprod.cpu().numpy().tolist()],
        "final_alpha_cumprod": float(sched.final_alpha_cumprod),
        "vae": vae_meta,
        "resolution": resolution,
        "num_frames": num_frames,
        "cfg_batch": cfg_batch,
    }
    (out_dir / "latentsync_meta.json").write_text(json.dumps(sched_data, indent=2), encoding="utf-8")

    # 5. Fixed 512x512 lower-face mask
    mask_path = latentsync_root / "latentsync" / "utils" / "mask.png"
    mask_bgr = cv2.imread(str(mask_path))
    mask_rgb = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2RGB)
    mask_res = cv2.resize(mask_rgb, (resolution, resolution), interpolation=cv2.INTER_LANCZOS4).astype(np.float32) / 255.0
    # Single-channel mask [H, W] float32 (matching mask_image[0:1])
    mask_gray = np.ascontiguousarray(mask_res[:, :, 0], dtype=np.float32)
    mask_gray.tofile(str(out_dir / f"mask_{resolution}.bin"))
    print(f"[5/5] Done! Exported LatentSync ONNX bundle to {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--latentsync-root", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--num-frames", type=int, default=16)
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--cfg-batch", type=int, default=2)
    args = p.parse_args()
    export_all(
        args.latentsync_root,
        args.out_dir,
        num_frames=args.num_frames,
        resolution=args.resolution,
        cfg_batch=args.cfg_batch,
    )


if __name__ == "__main__":
    main()
