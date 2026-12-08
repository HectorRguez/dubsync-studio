#!/usr/bin/env python3
"""Downloads, converts, verifies, and uploads all DubSync Studio v3 C++ engine models to GCS."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from google.cloud import storage


def upload_if_missing(bucket: storage.Bucket, local_path: Path, gcs_prefix: str) -> None:
    blob_name = f"{gcs_prefix}/{local_path.name}"
    blob = bucket.blob(blob_name)
    if blob.exists() and blob.size == local_path.stat().st_size:
        print(f"[gcs] Already uploaded: gs://{bucket.name}/{blob_name} ({blob.size / 1e6:.1f} MB)", flush=True)
        return
    print(f"[gcs] Uploading {local_path.name} ({local_path.stat().st_size / 1e6:.1f} MB) -> gs://{bucket.name}/{blob_name}...", flush=True)
    blob.chunk_size = 32 * 1024 * 1024
    blob.upload_from_filename(str(local_path), timeout=600)
    print(f"[gcs] Uploaded {blob_name}", flush=True)


def main() -> None:
    bucket_name = os.environ.get("GCS_BUCKET", "dubsync-studio-hector-media")
    gcs_prefix = os.environ.get("MODELS_GCS_PREFIX", "models/v3").strip("/")
    work = Path(os.environ.get("WORK_DIR", "/tmp/model_build"))
    raw_dir = work / "raw"
    out_dir = work / "exported"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    client = storage.Client()
    bucket = client.bucket(bucket_name)

    def has_remote(fname: str) -> bool:
        return bucket.blob(f"{gcs_prefix}/{fname}").exists()

    # 1. Stage 1: BS-RoFormer ep_317 + Mel-Band RoFormer Crowd ONNX
    stems_dir = out_dir / "stems"
    stems_dir.mkdir(parents=True, exist_ok=True)
    if not (has_remote("bs_roformer_ep317.onnx") and has_remote("bs_roformer_ep317.meta.json")):
        subprocess.run(
            [sys.executable, "/builder/export_stems_onnx.py",
             "--out-dir", str(stems_dir), "--ckpt-dir", str(raw_dir / "audio_sep"), "--only", "bs"],
            check=True,
        )
        for f in ("bs_roformer_ep317.onnx", "bs_roformer_ep317.meta.json"):
            upload_if_missing(bucket, stems_dir / f, gcs_prefix)
            (stems_dir / f).unlink(missing_ok=True)

    if not (has_remote("mel_band_roformer_crowd.onnx") and has_remote("mel_band_roformer_crowd.meta.json")):
        subprocess.run(
            [sys.executable, "/builder/export_stems_onnx.py",
             "--out-dir", str(stems_dir), "--ckpt-dir", str(raw_dir / "audio_sep"), "--only", "crowd"],
            check=True,
        )
        for f in ("mel_band_roformer_crowd.onnx", "mel_band_roformer_crowd.meta.json"):
            upload_if_missing(bucket, stems_dir / f, gcs_prefix)
            (stems_dir / f).unlink(missing_ok=True)

    # 2. Stage 4: Face (YuNet + FaceLandmarker 478), Null prompt emb, HuBERT, Wan2.2_VAE, TBDubDiT Q8_0 GGUF
    tbdub_dir = out_dir / "tbdub"
    tbdub_dir.mkdir(parents=True, exist_ok=True)
    tbdub_targets = [
        ("face", ["face_detection_yunet_2023mar.onnx", "face_landmarker_478.onnx"]),
        ("null", ["null_prompt_emb.bin"]),
        ("hubert", ["hubert_large_layers9_12.onnx"]),
        ("vae", ["wan2.2_vae-f16.safetensors"]),
        ("dit", ["tbdub_student-q8_0.gguf"]),
    ]

    need_any = any(not all(has_remote(fn) for fn in files) for _, files in tbdub_targets)
    if need_any:
        # Download only what's needed via export_tbdub_models.py per target
        from export_tbdub_models import download_raw_assets

        download_raw_assets(raw_dir / "tbdub")
        for target, files in tbdub_targets:
            if all(has_remote(fn) for fn in files):
                print(f"[builder] Skipping '{target}' — already in gs://{bucket_name}/{gcs_prefix}", flush=True)
                continue
            subprocess.run(
                [sys.executable, "/builder/export_tbdub_models.py",
                 "--raw-dir", str(raw_dir / "tbdub"), "--out-dir", str(tbdub_dir),
                 "--skip-download", "--only", target],
                check=True,
            )
            for fn in files:
                p = tbdub_dir / fn
                upload_if_missing(bucket, p, gcs_prefix)
                p.unlink(missing_ok=True)

    print(f"\n[builder] ALL C++ ENGINE MODELS READY IN gs://{bucket_name}/{gcs_prefix}/", flush=True)


if __name__ == "__main__":
    main()
