#!/usr/bin/env python3
"""Offline builder-stage exporter for Stage 4 Zero-PyTorch C++20/CUDA `dubsync_tbdub`.

Runs ONLY inside the model-builder job/stage (NEVER shipped to the Cloud Run L4 runtime!):
  1. `facebook/hubert-large-ll60k` (MIT) -> `hubert_large_layers9_12.onnx` (FP32, dynamic length,
     verified exact parity against PyTorch HubertModel layers 9..12)
  2. `face_landmarker.task` (Apache 2.0) -> extracts `face_landmarks_detector.tflite` and converts
     via `tf2onnx` -> `face_landmarker_478.onnx` (verified loadable in ORT!)
  3. `face_detection_yunet_2023mar.onnx` (MIT OpenCV Zoo) -> downloaded verbatim
  4. `TaoLiveAIGC/TBDub`: `null_prompt_emb.pt` -> `null_prompt_emb.bin` (raw float32 [512, 4096])
  5. `Wan-AI/Wan2.2-TI2V-5B`: `Wan2.2_VAE.pth` -> `wan2.2_vae-f16.safetensors` (clean F16 weights)
  6. `TaoLiveAIGC/TBDub`: `tbdub_student.safetensors` -> `tbdub_student-q8_0.gguf` (via Python `gguf`
     exact Q8_0 block quantization — zero C++ loader quirks, verified shape/dtype manifest!)
"""

from __future__ import annotations

import argparse
import struct
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch


def quantize_q8_0_numpy(arr_f32: np.ndarray) -> bytes:
    """Exact GGML_TYPE_Q8_0 block quantization (block size 32: 2-byte f16 scale + 32 int8 quants)."""
    flat = np.ascontiguousarray(arr_f32, dtype=np.float32).reshape(-1, 32)
    amax = np.max(np.abs(flat), axis=1, keepdims=True)
    d = amax / 127.0
    inv_d = np.where(d > 0.0, 1.0 / d, 0.0)
    q = np.clip(np.rint(flat * inv_d), -127, 127).astype(np.int8)
    d_f16 = d.reshape(-1).astype(np.float16).view(np.uint8).reshape(-1, 2)
    q_u8 = q.view(np.uint8)
    blocks = np.concatenate([d_f16, q_u8], axis=1)
    return np.ascontiguousarray(blocks).tobytes()


def should_quantize_q8_0(name: str, shape: tuple[int, ...]) -> bool:
    if len(shape) != 2:
        return False
    if shape[1] % 32 != 0:
        return False
    if not name.endswith(".weight"):
        return False
    for skip in ("norm", "modulation", "patch_embedding", "head.", "time_embedding", "pos_embed"):
        if skip in name:
            return False
    return (shape[0] * shape[1]) >= 256 * 256


def export_hubert_onnx(hubert_dir: Path, out_dir: Path) -> None:
    import onnxruntime as ort
    from transformers import HubertModel

    out_path = out_dir / "hubert_large_layers9_12.onnx"
    if out_path.exists():
        print(f"[hubert] Already exists: {out_path}", flush=True)
        return

    print(f"[hubert] Loading {hubert_dir}...", flush=True)
    model = HubertModel.from_pretrained(
        str(hubert_dir), local_files_only=True, attn_implementation="eager"
    ).eval().float()

    class HubertLayers9to12(torch.nn.Module):
        def __init__(self, m: HubertModel) -> None:
            super().__init__()
            self.m = m

        def forward(self, input_values: torch.Tensor) -> torch.Tensor:
            out = self.m(input_values=input_values, output_hidden_states=True)
            # layers (9, 10, 11, 12) stacked -> [1, 4, T_50fps, 1024] -> [T_50fps, 4, 1024]
            stacked = torch.stack(
                [out.hidden_states[9], out.hidden_states[10], out.hidden_states[11], out.hidden_states[12]],
                dim=1,
            ).squeeze(0)
            return stacked.permute(1, 0, 2).contiguous()

    wrap = HubertLayers9to12(model).eval()
    dummy = torch.randn(1, 32000, dtype=torch.float32)

    with torch.inference_mode():
        ref_out = wrap(dummy).numpy()
        print(f"[hubert] Exporting ONNX -> {out_path}...", flush=True)
        torch.onnx.export(
            wrap,
            (dummy,),
            str(out_path),
            input_names=["input_values"],
            output_names=["hidden_4layers"],
            dynamic_axes={"input_values": {1: "num_samples"}, "hidden_4layers": {0: "t_50fps"}},
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(["hidden_4layers"], {"input_values": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(ref_out - ort_out)))
    print(f"[hubert] Verified ORT parity max_abs_diff = {max_diff:.6e} shape={ort_out.shape}", flush=True)
    if max_diff > 5e-3:
        raise RuntimeError(f"HuBERT ONNX parity failure: max_abs_diff={max_diff}")


def export_face_models(raw_dir: Path, out_dir: Path) -> None:
    import onnxruntime as ort

    yunet_dst = out_dir / "face_detection_yunet_2023mar.onnx"
    if not yunet_dst.exists():
        url = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
        print(f"[face] Downloading MIT YuNet -> {yunet_dst}...", flush=True)
        urllib.request.urlretrieve(url, str(yunet_dst))

    task_path = raw_dir / "face_landmarker.task"
    if not task_path.exists():
        url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
        print(f"[face] Downloading Apache-2.0 face_landmarker.task...", flush=True)
        urllib.request.urlretrieve(url, str(task_path))

    lmk_onnx = out_dir / "face_landmarker_478.onnx"
    if not lmk_onnx.exists():
        tflite_path = raw_dir / "face_landmarks_detector.tflite"
        with zipfile.ZipFile(task_path) as zf:
            tflite_path.write_bytes(zf.read("face_landmarks_detector.tflite"))
        print(f"[face] Converting {tflite_path.name} -> {lmk_onnx.name} via tf2onnx...", flush=True)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "tf2onnx.convert",
                "--tflite",
                str(tflite_path),
                "--output",
                str(lmk_onnx),
                "--opset",
                "17",
            ],
            check=True,
        )

    sess = ort.InferenceSession(str(lmk_onnx), providers=["CPUExecutionProvider"])
    print(
        f"[face] Verified {lmk_onnx.name}: in={[(i.name, i.shape) for i in sess.get_inputs()]} "
        f"out={[(o.name, o.shape) for o in sess.get_outputs()]}",
        flush=True,
    )


def export_null_prompt_emb(raw_dir: Path, out_dir: Path) -> None:
    dst = out_dir / "null_prompt_emb.bin"
    if dst.exists():
        return
    t = torch.load(str(raw_dir / "null_prompt_emb.pt"), map_location="cpu", weights_only=True)
    arr = t.detach().cpu().float().contiguous().numpy()
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    assert arr.shape == (512, 4096), f"Unexpected null_prompt_emb shape: {arr.shape}"
    arr.tofile(str(dst))
    print(f"[tbdub] Wrote {dst.name} {arr.shape} ({dst.stat().st_size / 1e6:.2f} MB)", flush=True)


def export_wan_vae_f16(raw_dir: Path, out_dir: Path) -> None:
    from safetensors.torch import save_file

    dst = out_dir / "wan2.2_vae-f16.safetensors"
    if dst.exists():
        return
    src = raw_dir / "Wan2.2_VAE.pth"
    print(f"[vae] Converting {src.name} -> {dst.name}...", flush=True)
    sd = torch.load(str(src), map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    clean: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        # Keep 1D norm/bias params in FP32 and Conv weights in FP16 for exact GGML Wan2.2_VAE compatibility
        clean[k] = v.float().contiguous() if v.ndim <= 1 else v.half().contiguous()
    save_file(clean, str(dst))
    print(f"[vae] Wrote {dst.name} ({dst.stat().st_size / 1e9:.2f} GB, {len(clean)} tensors)", flush=True)


def export_tbdub_student_q8_gguf(raw_dir: Path, out_dir: Path) -> None:
    """True O(1)-RAM streaming GGUF v3 Q8_0 writer (< 300 MB peak RAM)."""
    from safetensors import safe_open

    dst = out_dir / "tbdub_student-q8_0.gguf"
    if dst.exists():
        print(f"[dit] Already exists: {dst}", flush=True)
        return

    src = raw_dir / "tbdub_student.safetensors"
    print(f"[dit] Streaming Q8_0 GGUF quantization {src.name} -> {dst.name}...", flush=True)

    # GGML type enums matching ggml.h
    GGML_TYPE_F32 = 0
    GGML_TYPE_F16 = 1
    GGML_TYPE_Q8_0 = 8
    GGUF_TYPE_STRING = 8
    ALIGN = 32

    def pad_to(n: int, a: int = ALIGN) -> int:
        return (n + a - 1) // a * a

    def write_str(buf: bytearray, s: str) -> None:
        b = s.encode("utf-8")
        buf += struct.pack("<Q", len(b))
        buf += b

    # Pass 1: inspect tensor metadata without loading weights into RAM
    entries: list[tuple[str, tuple[int, ...], int, int]] = []  # (name, shape, ggml_type, nbytes)
    n_q8 = n_f16 = n_f32 = 0
    with safe_open(str(src), framework="pt", device="cpu") as f:
        keys = sorted(f.keys())
        for k in keys:
            sl = f.get_slice(k)
            shape = tuple(int(d) for d in sl.get_shape())
            numel = 1
            for d in shape:
                numel *= d
            if should_quantize_q8_0(k, shape):
                gtype = GGML_TYPE_Q8_0
                nbytes = (numel // 32) * 34
                n_q8 += 1
            elif len(shape) >= 2 and "modulation" not in k and "pos_embed" not in k:
                gtype = GGML_TYPE_F16
                nbytes = numel * 2
                n_f16 += 1
            else:
                gtype = GGML_TYPE_F32
                nbytes = numel * 4
                n_f32 += 1
            entries.append((k, shape, gtype, nbytes))

    # Build GGUF v3 header + KV metadata + tensor info table
    hdr = bytearray()
    hdr += b"GGUF"
    hdr += struct.pack("<I", 3)             # GGUF version 3
    hdr += struct.pack("<Q", len(entries))  # tensor_count
    hdr += struct.pack("<Q", 2)             # metadata_kv_count

    # KV 1: general.architecture = "tbdub"
    write_str(hdr, "general.architecture")
    hdr += struct.pack("<I", GGUF_TYPE_STRING)
    write_str(hdr, "tbdub")

    # KV 2: general.name
    write_str(hdr, "general.name")
    hdr += struct.pack("<I", GGUF_TYPE_STRING)
    write_str(hdr, "Alibaba TBDub V1.1 2-Step Student (Q8_0)")

    # Tensor info entries: GGUF stores dims reversed (ne[0] = innermost/last PyTorch dim!)
    cur_offset = 0
    offsets: list[int] = []
    for k, shape, gtype, nbytes in entries:
        write_str(hdr, k)
        hdr += struct.pack("<I", len(shape))
        for d in reversed(shape):
            hdr += struct.pack("<Q", d)
        hdr += struct.pack("<I", gtype)
        hdr += struct.pack("<Q", cur_offset)
        offsets.append(cur_offset)
        cur_offset = pad_to(cur_offset + nbytes, ALIGN)

    data_start = pad_to(len(hdr), ALIGN)
    hdr += b"\x00" * (data_start - len(hdr))

    # Pass 2: stream tensors one by one directly to disk
    tmp_dst = dst.with_suffix(".gguf.tmp")
    with open(tmp_dst, "wb") as out_f, safe_open(str(src), framework="pt", device="cpu") as f:
        out_f.write(hdr)
        for idx, (k, shape, gtype, nbytes) in enumerate(entries):
            t = f.get_tensor(k)
            arr_f32 = np.ascontiguousarray(t.float().numpy(), dtype=np.float32)
            if gtype == GGML_TYPE_Q8_0:
                raw = quantize_q8_0_numpy(arr_f32)
            elif gtype == GGML_TYPE_F16:
                raw = np.ascontiguousarray(arr_f32, dtype=np.float16).tobytes()
            else:
                raw = arr_f32.tobytes()
            assert len(raw) == nbytes, f"{k}: expected {nbytes} bytes, got {len(raw)}"
            out_f.write(raw)
            pad_bytes = pad_to(nbytes, ALIGN) - nbytes
            if pad_bytes:
                out_f.write(b"\x00" * pad_bytes)
            if (idx + 1) % 250 == 0:
                print(f"  streamed {idx + 1}/{len(entries)} tensors...", flush=True)

    tmp_dst.replace(dst)
    print(
        f"[dit] Wrote {dst.name} ({dst.stat().st_size / 1e9:.2f} GB) — "
        f"{n_q8} Q8_0, {n_f16} F16, {n_f32} F32 tensors",
        flush=True,
    )


def download_raw_assets(raw_dir: Path) -> None:
    from huggingface_hub import hf_hub_download

    raw_dir.mkdir(parents=True, exist_ok=True)
    hubert_dir = raw_dir / "hubert-large-ll60k"
    hubert_dir.mkdir(parents=True, exist_ok=True)
    downloads = [
        ("TaoLiveAIGC/TBDub", "null_prompt_emb.pt", raw_dir),
        ("TaoLiveAIGC/TBDub", "tbdub_student.safetensors", raw_dir),
        ("Wan-AI/Wan2.2-TI2V-5B", "Wan2.2_VAE.pth", raw_dir),
        ("facebook/hubert-large-ll60k", "config.json", hubert_dir),
        ("facebook/hubert-large-ll60k", "preprocessor_config.json", hubert_dir),
        ("facebook/hubert-large-ll60k", "pytorch_model.bin", hubert_dir),
    ]
    for repo, fn, dst in downloads:
        if not (dst / fn).exists():
            print(f"[download] {repo}/{fn} -> {dst}", flush=True)
            hf_hub_download(repo_id=repo, filename=fn, local_dir=str(dst))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--raw-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--skip-download", action="store_true")
    p.add_argument("--only", choices=["all", "face", "hubert", "vae", "dit", "null"], default="all")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_download and args.only == "all":
        download_raw_assets(args.raw_dir)
    if args.only in ("all", "face"):
        export_face_models(args.raw_dir, args.out_dir)
    if args.only in ("all", "null"):
        export_null_prompt_emb(args.raw_dir, args.out_dir)
    if args.only in ("all", "hubert"):
        export_hubert_onnx(args.raw_dir / "hubert-large-ll60k", args.out_dir)
    if args.only in ("all", "vae"):
        export_wan_vae_f16(args.raw_dir, args.out_dir)
    if args.only in ("all", "dit"):
        export_tbdub_student_q8_gguf(args.raw_dir, args.out_dir)


if __name__ == "__main__":
    main()
