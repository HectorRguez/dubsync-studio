#!/usr/bin/env python3
"""Compile exported ONNX models into GPU-native TensorRT `.plan` engines.

Run ONCE per target GPU architecture (T4 sm_75, A100 sm_80, L4 sm_89, H100 sm_90, Blackwell sm_120).
At runtime, `dubsync_stems` and `dubsync_lipsync` (pure C++20) deserialize these `.plan` files
directly via `nvinfer1::IRuntime` with ZERO PyTorch and ZERO Python!
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import tensorrt as trt


def build_engine(
    onnx_path: Path,
    plan_path: Path,
    *,
    fp16: bool = True,
    fp8: bool = False,
    force_fp16_io: bool = False,
    workspace_gb: int = 8,
    profiles: dict[str, tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] | None = None,
) -> float:
    t0 = time.perf_counter()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    explicit_flag = getattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH", None)
    net_flags = (1 << int(explicit_flag)) if explicit_flag is not None else 0
    network = builder.create_network(net_flags)
    parser = trt.OnnxParser(network, logger)

    print(f"[TRT] Parsing {onnx_path.name} -> {plan_path.name} (fp16={fp16}, fp8={fp8})...", flush=True)
    if not parser.parse_from_file(str(onnx_path)):
        errs = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"ONNX parse failed for {onnx_path}:\n{errs}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb * (1 << 30))
    if fp16 and hasattr(trt.BuilderFlag, "FP16"):
        config.set_flag(trt.BuilderFlag.FP16)
    if fp8 and hasattr(trt.BuilderFlag, "FP8"):
        config.set_flag(trt.BuilderFlag.FP8)

    if profiles:
        prof = builder.create_optimization_profile()
        for name, (mn, opt, mx) in profiles.items():
            prof.set_shape(name, mn, opt, mx)
        config.add_optimization_profile(prof)

    plan_bytes = builder.build_serialized_network(network, config)
    if plan_bytes is None:
        raise RuntimeError(f"TensorRT build failed for {onnx_path}")

    plan_path.parent.mkdir(parents=True, exist_ok=True)
    with open(plan_path, "wb") as f:
        f.write(plan_bytes)
    dt = time.perf_counter() - t0
    mb = plan_path.stat().st_size / (1024 * 1024)
    print(f"[TRT] Built {plan_path.name} ({mb:.1f} MB) in {dt:.1f}s", flush=True)
    return dt


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--onnx-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--num-frames", type=int, default=16)
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--fp8", action="store_true", help="Enable FP8 Tensor Cores (L4/H100/Blackwell) on UNet3D")
    p.add_argument("--only", choices=["all", "latentsync", "bs_roformer"], default="all")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}
    nf = args.num_frames
    res = args.resolution
    lat = res // 8

    if args.only in ("all", "latentsync"):
        # Copy metadata & mask alongside .plan files so engine_dir is self-contained
        for fn in ["latentsync_meta.json", f"mask_{res}.bin"]:
            src = args.onnx_dir / fn
            if src.exists():
                shutil.copy2(src, args.out_dir / fn)

        timings["whisper_enc"] = build_engine(
            args.onnx_dir / "latentsync_whisper_enc.onnx",
            args.out_dir / "latentsync_whisper_enc.plan",
            fp16=True,
            force_fp16_io=True,
            workspace_gb=4,
        )
        timings["vae_enc"] = build_engine(
            args.onnx_dir / "latentsync_vae_enc.onnx",
            args.out_dir / "latentsync_vae_enc.plan",
            fp16=True,
            workspace_gb=6,
            profiles={"image": ((1, 3, res, res), (nf, 3, res, res), (nf, 3, res, res))},
        )
        timings["vae_dec"] = build_engine(
            args.onnx_dir / "latentsync_vae_dec.onnx",
            args.out_dir / "latentsync_vae_dec.plan",
            fp16=True,
            workspace_gb=6,
            profiles={"latent": ((1, 4, lat, lat), (nf, 4, lat, lat), (nf, 4, lat, lat))},
        )
        timings["unet3d"] = build_engine(
            args.onnx_dir / "unet3d_onnx" / "latentsync_unet3d.onnx",
            args.out_dir / "latentsync_unet3d.plan",
            fp16=True,
            fp8=args.fp8,
            workspace_gb=10,
        )

    if args.only in ("all", "bs_roformer"):
        bs_onnx = args.onnx_dir / "bs_roformer_onnx" / "bs_roformer_ep317.onnx"
        if bs_onnx.exists():
            timings["bs_roformer"] = build_engine(
                bs_onnx,
                args.out_dir / "bs_roformer_ep317.plan",
                fp16=True,
                workspace_gb=8,
            )

    (args.out_dir / "trt_build_timings.json").write_text(json.dumps(timings, indent=2), encoding="utf-8")
    print("[TRT] All requested TensorRT engines built:", json.dumps(timings, indent=2), flush=True)


if __name__ == "__main__":
    main()
