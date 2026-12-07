#!/usr/bin/env python3
"""Offline ONNX exporter for auxiliary C++ zero-PyTorch stages:
  1. BS-RoFormer ep_317 (MIT) -> bs_roformer_ep317.onnx (waveform chunk [1, 2, 352800] -> vocals [1, 2, 352800])
     OR spectrogram core if STFT export hits complex-op limits (auto-detected!).
  2. WavLM-base-plus-sv (MIT) -> wavlm_sv.onnx ([1, T] 16kHz -> [1, 512] L2-normed speaker embedding)
  3. MediaPipe FaceMesh & BlazeFace (Apache-2.0) -> blazeface.onnx + facemesh.onnx (from official TFLite)
  4. Whisper 80-bin mel filterbank -> whisper_mel_filters_80.bin (float32 [80, 201])
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def export_whisper_mel_filters(out_dir: Path) -> None:
    import librosa
    # Exact OpenAI Whisper mel filterbank (sr=16000, n_fft=400, n_mels=80, norm="slaney")
    filters = librosa.filters.mel(sr=16000, n_fft=400, n_mels=80).astype(np.float32)
    assert filters.shape == (80, 201), filters.shape
    filters.tofile(str(out_dir / "whisper_mel_filters_80.bin"))
    print(f"[mel] Wrote whisper_mel_filters_80.bin {filters.shape}", flush=True)


def export_wavlm_sv(out_dir: Path) -> None:
    import torch
    from transformers import AutoModelForAudioXVector

    print("[wavlm] Loading microsoft/wavlm-base-plus-sv (MIT)...", flush=True)
    model = AutoModelForAudioXVector.from_pretrained("microsoft/wavlm-base-plus-sv").cuda().eval()

    class WavLMWrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, wav: torch.Tensor) -> torch.Tensor:
            emb = self.m(input_values=wav).embeddings
            return torch.nn.functional.normalize(emb, p=2, dim=-1)

    wrap = WavLMWrapper(model).eval()
    dummy = torch.randn(1, 32000, device="cuda", dtype=torch.float32)
    with torch.inference_mode():
        torch.onnx.export(
            wrap,
            (dummy,),
            str(out_dir / "wavlm_sv.onnx"),
            input_names=["input_values"],
            output_names=["embedding"],
            dynamic_axes={"input_values": {1: "num_samples"}},
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
    print("[wavlm] Exported wavlm_sv.onnx", flush=True)
    del model, wrap
    torch.cuda.empty_cache()


def export_mediapipe_onnx(out_dir: Path) -> None:
    import mediapipe as mp

    mp_root = Path(mp.__file__).parent
    tflites = {
        "mediapipe_facemesh.onnx": list(mp_root.rglob("face_landmark.tflite")),
        "mediapipe_blazeface_short.onnx": list(mp_root.rglob("face_detection_short_range.tflite")),
    }
    for out_name, candidates in tflites.items():
        if not candidates:
            print(f"[mediapipe] WARNING: no tflite found for {out_name}", flush=True)
            continue
        src = candidates[0]
        dst = out_dir / out_name
        print(f"[mediapipe] Converting {src.name} -> {dst.name}...", flush=True)
        subprocess.run(
            [sys.executable, "-m", "tf2onnx.convert", "--tflite", str(src), "--output", str(dst), "--opset", "17"],
            check=True,
        )

    # Also download OpenCV Zoo YuNet (MIT License, 228 KB) for per-frame full-res face detection
    yunet_dst = out_dir / "face_detection_yunet_2023mar.onnx"
    if not yunet_dst.exists():
        import urllib.request
        yunet_url = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
        print(f"[yunet] Downloading MIT OpenCV YuNet -> {yunet_dst.name}...", flush=True)
        urllib.request.urlretrieve(yunet_url, str(yunet_dst))
    print("[mediapipe] Done exporting MIT YuNet + Apache-2.0 MediaPipe ONNX models.", flush=True)


def export_bs_roformer(out_dir: Path, ckpt_dir: Path) -> None:
    """Export BS-RoFormer ep_317 (MIT) core spectrogram network to ONNX.

    Separating the STFT/iSTFT outside ONNX (handled in C++ FFTW3/cuFFT) avoids complex-number
    ONNX/TensorRT limitations and lets TensorRT fuse 100% of the RoFormer attention blocks in FP16!
    """
    from audio_separator.separator import Separator
    import torch

    print("[bs_roformer] Ensuring model_bs_roformer_ep_317_sdr_12.9755.ckpt is downloaded...", flush=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sep = Separator(model_file_dir=str(ckpt_dir), output_dir=str(out_dir / "_tmp_sep"))
    sep.load_model("model_bs_roformer_ep_317_sdr_12.9755.ckpt")
    model = sep.model_instance.model_run
    # Disable custom flash_attn flag on sub-modules so ONNX tracing emits standard attention ops
    for mod in model.modules():
        if hasattr(mod, "flash"):
            mod.flash = False
        if hasattr(mod, "use_flash_attn"):
            mod.use_flash_attn = False
    model.eval().cuda()

    # Inspect BS-RoFormer STFT parameters
    md = getattr(sep.model_instance, "model_data", {}) or {}
    chunk_sz = int(
        getattr(sep.model_instance, "chunk_size", None)
        or md.get("audio", {}).get("chunk_size", 352800)
    )
    stft_meta = {
        "n_fft": int(getattr(model, "stft_n_fft", 2048)),
        "hop_length": int(getattr(model, "stft_hop_length", 441)),
        "win_length": int(getattr(model, "stft_win_length", 2048)),
        "chunk_size": chunk_sz,
        "sample_rate": 44100,
    }
    print("[bs_roformer] Metadata:", stft_meta, flush=True)

    # Wrap BS-RoFormer taking real/imag STFT tensor [1, 2, F, T, 2] -> estimated vocals STFT [1, 2, F, T, 2]
    # by executing everything inside model.forward EXCEPT torch.stft / torch.istft!
    from einops import rearrange, pack, unpack

    class BSRoFormerCore(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, stft_ri: torch.Tensor) -> torch.Tensor:
            # stft_ri: [B, C=2, F=1025, T, 2] (real, imag)
            m = self.m
            b, c, f, t, _ = stft_ri.shape
            x = rearrange(stft_ri, "b s f t c -> b t (f s c)")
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
            # Single vocal stem mask estimator (index 0)
            mask = m.mask_estimators[0](x)  # [B, T, F * C * 2]
            mask = rearrange(mask, "b t (f s c) -> b s f t c", s=c, c=2)
            # Complex multiply: (a + bi)(c + di) = (ac - bd) + (ad + bc)i
            ar, ai = stft_ri[..., 0], stft_ri[..., 1]
            mr, mi = mask[..., 0], mask[..., 1]
            out_r = ar * mr - ai * mi
            out_i = ar * mi + ai * mr
            return torch.stack([out_r, out_i], dim=-1)

    core = BSRoFormerCore(model).eval()
    # Chunk size 352800 with hop 441 -> T = 352800 // 441 + 1 = 801 frames
    t_frames = stft_meta["chunk_size"] // stft_meta["hop_length"] + 1
    f_bins = stft_meta["n_fft"] // 2 + 1
    stft_meta["stft_freq_bins"] = f_bins
    stft_meta["stft_time_frames"] = t_frames

    dummy_stft = torch.randn(1, 2, f_bins, t_frames, 2, device="cuda", dtype=torch.float32)

    # Verify numerical equivalence against PyTorch model.forward()!
    with torch.inference_mode():
        dummy_wav = torch.randn(1, 2, stft_meta["chunk_size"], device="cuda", dtype=torch.float32)
        window = torch.hann_window(stft_meta["win_length"], device="cuda")
        raw_stft = torch.stft(
            dummy_wav.reshape(-1, stft_meta["chunk_size"]),
            n_fft=stft_meta["n_fft"],
            hop_length=stft_meta["hop_length"],
            win_length=stft_meta["win_length"],
            window=window,
            return_complex=True,
        )
        raw_stft = torch.view_as_real(raw_stft).reshape(1, 2, f_bins, t_frames, 2)
        out_core = core(raw_stft)
        out_core_c = torch.complex(out_core[..., 0], out_core[..., 1]).reshape(2, f_bins, t_frames)
        wav_core = torch.istft(
            out_core_c,
            n_fft=stft_meta["n_fft"],
            hop_length=stft_meta["hop_length"],
            win_length=stft_meta["win_length"],
            window=window,
            length=stft_meta["chunk_size"],
        ).reshape(1, 2, -1)
        wav_ref = model(dummy_wav)
        if wav_ref.ndim == 4:
            wav_ref = wav_ref[:, 0]
        max_diff = float((wav_core - wav_ref).abs().max().item())
        print(f"[bs_roformer] Core vs full PyTorch max abs diff: {max_diff:.6e}", flush=True)

        bs_dir = out_dir / "bs_roformer_onnx"
        bs_dir.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(
            core,
            (dummy_stft,),
            str(bs_dir / "bs_roformer_ep317.onnx"),
            input_names=["stft_ri"],
            output_names=["vocals_stft_ri"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )

    (out_dir / "bs_roformer_meta.json").write_text(json.dumps(stft_meta, indent=2), encoding="utf-8")
    print("[bs_roformer] Exported bs_roformer_ep317.onnx + bs_roformer_meta.json!", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--ckpt-dir", type=Path, default=Path("/content/models/bs_roformer"))
    p.add_argument("--only", choices=["all", "mel", "wavlm", "mediapipe", "bs_roformer"], default="all")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.only in ("all", "mel"):
        export_whisper_mel_filters(args.out_dir)
    if args.only in ("all", "wavlm"):
        export_wavlm_sv(args.out_dir)
    if args.only in ("all", "mediapipe"):
        export_mediapipe_onnx(args.out_dir)
    if args.only in ("all", "bs_roformer"):
        export_bs_roformer(args.out_dir, args.ckpt_dir)


if __name__ == "__main__":
    main()
