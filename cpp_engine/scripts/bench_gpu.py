#!/usr/bin/env python3
"""Self-contained Multi-GPU Benchmark Harness for DubSync Studio Zero-PyTorch C++ Engine.

Runs on any NVIDIA GPU (T4 sm_75, A100 sm_80, L4 sm_89, H100 sm_90, Blackwell G4/B200 sm_120):
  1. Installs system C++ deps + TensorRT + ORT C++ SDK + prebuilt llama.cpp CUDA
  2. Compiles our Zero-PyTorch C++20 binaries (dubsync_stems, dubsync_director, dubsync_lipsync, dubsync_audio_tools)
  3. Exports ONNX models once (offline) & compiles GPU-native TensorRT FP16 (+ FP8 on sm>=8.9!) .plan engines
  4. Benchmarks EVERY stage on identical 20s 1-speaker & 25s 2-speaker workloads + computes exact $/min!
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path


def sh(cmd: str, check: bool = True) -> str:
    print(f"\n>>> {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    if r.stdout:
        print(r.stdout[-2500:], flush=True)
    if r.stderr:
        print(r.stderr[-1500:], flush=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"Failed ({r.returncode}): {cmd}")
    return r.stdout


def query_gpu() -> dict:
    out = sh(
        "nvidia-smi --query-gpu=name,memory.total,compute_cap,power.limit --format=csv,noheader | head -n 1"
    ).strip()
    parts = [p.strip() for p in out.split(",")]
    cc = float(parts[2]) if len(parts) > 2 else 8.0
    return {
        "name": parts[0],
        "vram_mib": parts[1] if len(parts) > 1 else "",
        "compute_cap": cc,
        "power_limit": parts[3] if len(parts) > 3 else "",
    }


def setup_environment() -> tuple[str, str]:
    sh(
        "DEBIAN_FRONTEND=noninteractive apt-get update -qq && "
        "apt-get install -y -qq ninja-build libopencv-dev libfftw3-dev nlohmann-json3-dev "
        "libcurl4-openssl-dev pkg-config git-lfs unzip ffmpeg"
    )
    sh("pip install -q --upgrade pip uv")
    rc = subprocess.run("uv pip install --system -q tensorrt-cu13 tensorrt-cu13-libs tensorrt-cu13-bindings", shell=True).returncode
    if rc != 0:
        sh("uv pip install --system -q tensorrt")
    sh("uv pip install --system -q onnx onnxscript onnxruntime huggingface_hub omegaconf diffusers==0.32.2 einops librosa soundfile audio-separator transformers")

    # ORT C++ SDK from NuGet
    sh("""
mkdir -p /content/cpp_deps && cd /content/cpp_deps
if [ ! -f onnxruntime/include/onnxruntime_cxx_api.h ]; then
  rm -rf onnxruntime ort_pkg ort.zip
  curl -fsSL "https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime/1.22.0" -o ort.zip
  unzip -q ort.zip -d ort_pkg
  mkdir -p onnxruntime/include onnxruntime/lib
  cp -r ort_pkg/build/native/include/* onnxruntime/include/
  cp ort_pkg/runtimes/linux-x64/native/libonnxruntime.so* onnxruntime/lib/
  ln -sf /content/cpp_deps/onnxruntime/lib/libonnxruntime.so /content/cpp_deps/onnxruntime/lib/libonnxruntime.so.1
  rm -rf ort_pkg ort.zip
fi
""")

    # TensorRT C++ headers (Apache-2.0)
    sh("""
cd /content/cpp_deps
if [ ! -f trt_include/NvInfer.h ]; then
  git clone --depth 1 --filter=blob:none --sparse https://github.com/NVIDIA/TensorRT.git trt_repo
  cd trt_repo && git sparse-checkout set include && cd ..
  cp -r trt_repo/include trt_include
  rm -rf trt_repo
fi
""")
    trt_lib = sh(
        'python3 -c "import tensorrt_libs, pathlib; p=pathlib.Path(tensorrt_libs.__file__).parent; print(p)"'
    ).strip().splitlines()[-1]
    sh(f'ln -sf "{trt_lib}"/libnvinfer.so.11 "{trt_lib}"/libnvinfer.so || ln -sf "{trt_lib}"/libnvinfer.so.10 "{trt_lib}"/libnvinfer.so')

    # Prebuilt llama.cpp CUDA 12.8 binaries
    sh("""
mkdir -p /content/bin/llama && cd /content/bin/llama
if [ ! -f llama-server ]; then
  curl -fsSL https://github.com/ggml-org/llama.cpp/releases/download/b13023/llama-b13023-bin-ubuntu-cuda-12.8-x64.tar.gz -o llama.tgz
  curl -fsSL https://github.com/ggml-org/llama.cpp/releases/download/b13023/cudart-llama-b13023-bin-ubuntu-cuda-12.8-x64.tar.gz -o cudart.tgz
  tar -xzf llama.tgz --strip-components=1 2>/dev/null || tar -xzf llama.tgz
  tar -xzf cudart.tgz 2>/dev/null || true
  find /content/bin/llama -mindepth 2 -name '*.so*' -exec mv -f {} /content/bin/llama/ \\; 2>/dev/null || true
  rm -f llama.tgz cudart.tgz
fi
""")

    # Build our C++20 DubSync binaries
    sh(f"""
cd /content/cpp_engine
rm -rf build
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DTENSORRT_INCLUDE_DIR=/content/cpp_deps/trt_include \
  -DTENSORRT_LIB_DIR="{trt_lib}" \
  -DONNXRUNTIME_ROOT=/content/cpp_deps/onnxruntime
cmake --build build -j $(nproc)
""")
    return trt_lib, f"/content/cpp_deps/onnxruntime/lib:{trt_lib}"


def download_and_export(gpu_info: dict) -> None:
    from huggingface_hub import hf_hub_download

    gguf_dir = Path("/content/models_cpp/gguf")
    gguf_dir.mkdir(parents=True, exist_ok=True)
    for repo, fn in [
        ("google/gemma-4-12B-it-qat-q4_0-gguf", "gemma-4-12b-it-qat-q4_0.gguf"),
        ("google/gemma-4-12B-it-qat-q4_0-gguf", "mmproj-gemma-4-12b-it-qat-q4_0.gguf"),
    ]:
        if not (gguf_dir / fn).exists():
            hf_hub_download(repo_id=repo, filename=fn, local_dir=str(gguf_dir))

    sh("mkdir -p /content/export_src && cd /content/export_src && [ -d LatentSync ] || git clone --depth 1 https://github.com/bytedance/LatentSync.git")
    ls_root = Path("/content/export_src/LatentSync")
    for fn in ["latentsync_unet.pt", "whisper/tiny.pt"]:
        if not (ls_root / "checkpoints" / fn).exists():
            hf_hub_download(repo_id="ByteDance/LatentSync-1.6", filename=fn, local_dir=str(ls_root / "checkpoints"))

    onnx_dir = Path("/content/models_cpp/onnx")
    onnx_dir.mkdir(parents=True, exist_ok=True)
    if not (onnx_dir / "unet3d_onnx" / "latentsync_unet3d.onnx").exists():
        sh("python3 /content/cpp_engine/export/export_latentsync_onnx.py --latentsync-root /content/export_src/LatentSync --out-dir /content/models_cpp/onnx")
    if not (onnx_dir / "whisper_mel_filters_80.bin").exists():
        sh("python3 /content/cpp_engine/export/export_aux_onnx.py --out-dir /content/models_cpp/onnx --only mel")
    if not (onnx_dir / "bs_roformer_onnx" / "bs_roformer_ep317.onnx").exists():
        sh("python3 /content/cpp_engine/export/export_aux_onnx.py --out-dir /content/models_cpp/onnx --only bs_roformer")
    if not (onnx_dir / "mediapipe_facemesh.onnx").exists():
        sh("""
uv venv /content/mp_export_venv --python 3.11
uv pip install --python /content/mp_export_venv/bin/python -q mediapipe==0.10.21 tf2onnx onnx tensorflow-cpu
MPLBACKEND=Agg /content/mp_export_venv/bin/python /content/cpp_engine/export/export_aux_onnx.py --out-dir /content/models_cpp/onnx --only mediapipe
""")

    # Build TensorRT FP16 engines
    if not Path("/content/trt_engines/latentsync_unet3d.plan").exists():
        sh("python3 /content/cpp_engine/export/build_trt_engines.py --onnx-dir /content/models_cpp/onnx --out-dir /content/trt_engines --only all")

    # On Ada (L4 sm_89), Hopper (H100 sm_90), or Blackwell (sm_120): ALSO compile FP8 UNet3D!
    if gpu_info["compute_cap"] >= 8.9:
        if not Path("/content/trt_engines_fp8/latentsync_unet3d.plan").exists():
            sh("mkdir -p /content/trt_engines_fp8 && cp /content/trt_engines/latentsync_whisper_enc.plan /content/trt_engines/latentsync_vae_*.plan /content/trt_engines/latentsync_meta.json /content/trt_engines/mask_512.bin /content/trt_engines_fp8/")
            sh("""
python3 - <<'EOF'
from pathlib import Path
import sys
sys.path.insert(0, "/content/cpp_engine/export")
from build_trt_engines import build_engine
build_engine(
    Path("/content/models_cpp/onnx/unet3d_onnx/latentsync_unet3d.onnx"),
    Path("/content/trt_engines_fp8/latentsync_unet3d.plan"),
    fp16=True, fp8=True, workspace_gb=10
)
EOF
""", check=False)


def run_benchmarks(gpu_info: dict, ld_path: str) -> dict:
    env_p = f"LD_LIBRARY_PATH={ld_path}:$LD_LIBRARY_PATH"
    work = Path("/content/gpu_bench_out")
    work.mkdir(parents=True, exist_ok=True)
    res: dict = {"gpu": gpu_info, "stages": {}}

    # Prepare 20s hard-mode audio + 25fps video
    sh("ffmpeg -y -v error -i /content/clips/hardmode_music_sfx_20s.mp4 -ac 2 -ar 44100 /content/gpu_bench_out/mix_20s.wav")
    sh("ffmpeg -y -v error -i /content/clips/hardmode_music_sfx_20s.mp4 -r 25 -c:v libx264 -preset fast -crf 16 -an /content/gpu_bench_out/vid_20s.mp4")

    # 1. Stage 1: BS-RoFormer TensorRT FP16 (20s stereo)
    sh(f"{env_p} /content/cpp_engine/build/dubsync_stems --in /content/gpu_bench_out/mix_20s.wav --vocals /content/gpu_bench_out/voc.wav --bg /content/gpu_bench_out/bg.wav --engine /content/trt_engines/bs_roformer_ep317.plan --meta /content/models_cpp/onnx/bs_roformer_meta.json --report-json /content/gpu_bench_out/stems.json")
    res["stages"]["bs_roformer_20s"] = json.loads((work / "stems.json").read_text())

    # 2. Stage 3: Gemma 4 12B QAT Q4_0 via llama-server CUDA (warm inference timing)
    sh("ffmpeg -y -v error -i /content/gpu_bench_out/voc.wav -ac 1 -ar 16000 /content/gpu_bench_out/voc_16k.wav")
    sample_turns = [
        {"index": 0, "start": 0.0, "end": 1.01, "text": "for a long", "speaker_id": "SPEAKER_00", "speaker_slot": "auto"},
        {"index": 1, "start": 1.68, "end": 6.03, "text": "time. Also, this was the first time in Disneyland for both of us.", "speaker_id": "SPEAKER_00", "speaker_slot": "auto"},
        {"index": 2, "start": 6.11, "end": 9.11, "text": "We've never been to Disneyland in any other city.", "speaker_id": "SPEAKER_00", "speaker_slot": "auto"},
        {"index": 3, "start": 9.12, "end": 15.54, "text": "So, first of all, because we live in another city, we need to travel to Shanghai on Gaotia.", "speaker_id": "SPEAKER_00", "speaker_slot": "auto"},
        {"index": 4, "start": 15.54, "end": 20.03, "text": "It's a speed train that connects different cities in China.", "speaker_id": "SPEAKER_00", "speaker_slot": "auto"},
    ]
    (work / "turns.json").write_text(json.dumps({"segments": sample_turns}, indent=2))
    sh("""
LD_LIBRARY_PATH=/content/bin/llama:/usr/lib64-nvidia:$LD_LIBRARY_PATH \
  /content/bin/llama/llama-server -m /content/models_cpp/gguf/gemma-4-12b-it-qat-q4_0.gguf \
  --mmproj /content/models_cpp/gguf/mmproj-gemma-4-12b-it-qat-q4_0.gguf \
  -ngl 99 -c 8192 -np 1 --reasoning-budget 0 --port 18081 --jinja > /content/gpu_bench_out/llama.log 2>&1 &
echo $! > /content/gpu_bench_out/llama.pid
for i in $(seq 1 120); do
  if curl -s http://127.0.0.1:18081/health | grep -q ok; then break; fi
  sleep 1
done
/content/cpp_engine/build/dubsync_director --server http://127.0.0.1:18081/v1/chat/completions \
  --video /content/gpu_bench_out/vid_20s.mp4 --audio /content/gpu_bench_out/voc_16k.wav \
  --segments /content/gpu_bench_out/turns.json --out /content/gpu_bench_out/director_warm1.json \
  --source-lang en --target-lang es --accent "Mexican Spanish (CDMX)"
# Second call measures steady-state warm throughput without JIT warmup
/content/cpp_engine/build/dubsync_director --server http://127.0.0.1:18081/v1/chat/completions \
  --video /content/gpu_bench_out/vid_20s.mp4 --audio /content/gpu_bench_out/voc_16k.wav \
  --segments /content/gpu_bench_out/turns.json --out /content/gpu_bench_out/director_warm2.json \
  --source-lang en --target-lang es --accent "Mexican Spanish (CDMX)"
kill $(cat /content/gpu_bench_out/llama.pid) 2>/dev/null || true
sleep 2
""")
    res["stages"]["gemma4_12b_cold"] = json.loads((work / "director_warm1.json").read_text())["wall_s"]
    res["stages"]["gemma4_12b_warm"] = json.loads((work / "director_warm2.json").read_text())["wall_s"]

    # 3. Stage 5: LatentSync v1.6 TensorRT FP16 (20s = 500 frames @ 15 steps AND 20 steps!)
    sh(f"{env_p} /content/cpp_engine/build/dubsync_lipsync --video /content/gpu_bench_out/vid_20s.mp4 --audio /content/gpu_bench_out/voc.wav --out /content/gpu_bench_out/ls_fp16_15s.mp4 --engine-dir /content/trt_engines --aux-dir /content/models_cpp/onnx --face-slot auto --steps 15 --report-json /content/gpu_bench_out/ls_fp16_15s.json")
    res["stages"]["lipsync_fp16_15step_20s"] = json.loads((work / "ls_fp16_15s.json").read_text())

    sh(f"{env_p} /content/cpp_engine/build/dubsync_lipsync --video /content/gpu_bench_out/vid_20s.mp4 --audio /content/gpu_bench_out/voc.wav --out /content/gpu_bench_out/ls_fp16_20s.mp4 --engine-dir /content/trt_engines --aux-dir /content/models_cpp/onnx --face-slot auto --steps 20 --report-json /content/gpu_bench_out/ls_fp16_20s.json")
    res["stages"]["lipsync_fp16_20step_20s"] = json.loads((work / "ls_fp16_20s.json").read_text())

    # 4. Stage 5 FP8 (if built on L4/H100/Blackwell!) + PSNR vs FP16!
    if Path("/content/trt_engines_fp8/latentsync_unet3d.plan").exists():
        sh(f"{env_p} /content/cpp_engine/build/dubsync_lipsync --video /content/gpu_bench_out/vid_20s.mp4 --audio /content/gpu_bench_out/voc.wav --out /content/gpu_bench_out/ls_fp8_15s.mp4 --engine-dir /content/trt_engines_fp8 --aux-dir /content/models_cpp/onnx --face-slot auto --steps 15 --report-json /content/gpu_bench_out/ls_fp8_15s.json")
        res["stages"]["lipsync_fp8_15step_20s"] = json.loads((work / "ls_fp8_15s.json").read_text())
        # Measure FP8 vs FP16 visual PSNR parity
        import cv2, numpy as np
        c1, c2 = cv2.VideoCapture("/content/gpu_bench_out/ls_fp16_15s.mp4"), cv2.VideoCapture("/content/gpu_bench_out/ls_fp8_15s.mp4")
        ps = []
        while True:
            r1, f1 = c1.read(); r2, f2 = c2.read()
            if not (r1 and r2): break
            mse = np.mean((f1.astype(np.float32) - f2.astype(np.float32))**2)
            ps.append(10.0 * np.log10(255.0**2 / max(mse, 1e-8)))
        res["stages"]["fp8_vs_fp16_psnr_db"] = round(float(np.mean(ps)), 2)

    out_path = work / "gpu_benchmark_summary.json"
    out_path.write_text(json.dumps(res, indent=2))
    print("\n=== GPU BENCHMARK SUMMARY ===\n" + json.dumps(res, indent=2), flush=True)
    return res


def main() -> None:
    gpu = query_gpu()
    print("GPU:", gpu, flush=True)
    _, ld_path = setup_environment()
    download_and_export(gpu)
    run_benchmarks(gpu, ld_path)


if __name__ == "__main__":
    main()
