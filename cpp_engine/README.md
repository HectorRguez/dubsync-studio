# DubSync Studio — Zero-PyTorch C++20 / CUDA Production Engine (`dubsync-cpp`)

A **100% Zero-PyTorch, Zero-Python runtime** C++20/CUDA implementation of the commercial-safe **DubSync Studio** 6-stage video dubbing & 512×512 lip-sync stack.

Every compiled binary (`dubsync_stems`, `dubsync_audio_tools`, `dubsync_director`, `dubsync_lipsync`, `dubsync_cli`) links **zero `libtorch`** and **zero `libpython`** at inference runtime (`ldd` verified). Python is used **strictly offline** once per GPU architecture to export ONNX graphs and build native NVIDIA TensorRT `.plan` engines.

---

## Architecture & Binaries

| Stage | C++ Binary / Runtime | Model & License | Key Engineering Details |
|---|---|---|---|
| **1. Stem Separation** | [`dubsync_stems`](src/dubsync_stems.cpp) (`TensorRT 11.5 FP16` + `FFTW3`) | **BS-RoFormer (`ep_317`)** — **MIT** | Exact FFTW3 overlap-add STFT/iSTFT (`5.02e-10` max abs diff vs PyTorch); automatic dry-room bleed gating (`gate_dry_room_bleed()`) silences studio vocal bleed while leaving loud Music+SFX untouched |
| **2+3. Unified Native Video+Audio Director *(Recommended)*** | [`dubsync_director`](src/dubsync_director.cpp) (`--backend vertex`, `libcurl`) | **`gemini-4-hydrogen`** on Google Cloud Vertex AI | Ingests a compact 480p MP4 proxy directly in **1 API call (~$0.04–$0.06/min)** — replaces Whisper, WavLM-SV, keyframe sampling, and local Gemma 4 12B (`~9.1 GB` smaller worker image/cache) while nailing rapid 2-speaker banter & exact timestamps. Decoupled `--director-plan <json>` lets a CPU/API tier feed a lean GPU worker. |
| **2+3 (Offline Fallback). ASR + Diarize + Local Director** | `whisper-cli` + [`dubsync_audio_tools`](src/dubsync_audio_tools.cpp) + `llama-server` (`--director local`) | **Whisper Large-v3-Turbo** + **WavLM-SV** + **Gemma 4 12B QAT** (**MIT / Apache 2.0**) | 100% offline fallback: sliding-window WavLM-SV (`1.0s` windows) + `[LEFT]`/`[RIGHT]` keyframes + 16 kHz audio + deterministic UTF-8 syllable budgets ([`isochrony.hpp`](include/dubsync/isochrony.hpp)) |
| **4. Zero-Accent Locked Voice Cloning & Mixing** | `qwentts.cpp` (`GGML CUDA`) + [`dubsync_audio_tools`](src/dubsync_audio_tools.cpp) | **Qwen3-TTS-1.7B** (`VoiceDesign` + `Base ICL` + `qwen-codec`) — **Apache 2.0 / MIT** | Bootstraps **one self-consistent `locked_<SPK>.wav`** per speaker (fusing original `.spk` timbre with regional `VoiceDesign` accent), then extracts **both `locked_<SPK>.spk` and `locked_<SPK>.rvq`** from that same WAV + deterministic seed & tight `--sub-temp 0.40` + uniform `-18 dBFS` speech RMS normalization — zero clip-to-clip voice drift; emits stereo mix + zero-cost `.srt`/`.vtt` |
| **5. 512×512 Commercial-Safe Lip-Sync** | [`dubsync_lipsync`](src/dubsync_lipsync.cpp) + [`ddim_kernels.cu`](src/ddim_kernels.cu) (`TensorRT 11.5 FP16` + `CUDA` + `OpenMP` + `ORT`) | **LatentSync v1.6 (512×512)** (OpenRAIL++-M) + **MediaPipe BlazeFace 896-anchor & FaceMesh 468-pt** (**Apache 2.0**) | 100% GPU-resident CUDA DDIM/CFG denoising kernels, 12-thread OpenMP face restoration, pose-invariant 468-landmark bounding-box tracking + extreme side-profile passthrough (`yaw_ratio < 0.62`), `--skip-silent-chunks` multi-speaker pass skipping (`-75%` Pass 2 latency) |
| **6. End-to-End Orchestrator** | [`dubsync_cli`](src/dubsync_cli.cpp) | Pure C++20 + FFmpeg | Single binary orchestrating Stages 1→6, automatic 1-pass or 2-pass (`left`→`right`) lip-sync, stereo AAC muxing, Liberation Sans caption burn-in, and JSON timing/cost reports ([`cost_model.hpp`](include/dubsync/cost_model.hpp)) |

---

## Verified Multi-GPU Benchmarks & Cloud Cost Analysis

All A100, L4, and T4 measurements below were collected empirically on Google Colab Pro+ running the compiled Zero-PyTorch C++20 binaries (`TensorRT 11.5`, `CUDA 12.8/13`, `llama.cpp b13023`, `ONNX Runtime 1.22.0`).

### 1. Stage-by-Stage Speedups (PyTorch L4 vs Zero-PyTorch C++ on L4 & A100)

| Stage (20s Reference Clip) | PyTorch L4 (Baseline) | **C++ Engine — NVIDIA L4 (24 GB, 72W)** | **C++ Engine — NVIDIA A100-40G (400W)** | C++ Speedup vs PyTorch L4 |
|---|---:|---:|---:|---:|
| **Stage 1:** BS-RoFormer `ep_317` | `38.0s` | **`6.28s`** | **`2.46s`** (`2.74s` cold) | **`6.1×` (L4) / `15.4×` (A100)** |
| **Stage 2:** ASR + WavLM-SV Diarize | `~15.0s` | `~3.2s` | **`1.93s`** | **`~7.8×`** |
| **Stage 3:** Multimodal Director + Isochrony | `113.0s` (Gemma 4 E4B) | **`13.28s`** (Gemma 4 **12B** warm) | **`6.90s`** warm (`12.1s` cold) | **`8.5×` (L4) / `16.4×` (A100)** *(with 3× larger model!)* |
| **Stage 4:** Zero-Accent Voice Cloning + Mix | `~45.0s` | `~36.0s` | **`26.02s`** (`0.246× RTF` synth) | **`~1.7×`** *(removes ChatterboxVC)* |
| **Stage 5:** LatentSync 512×512 (15 steps, 500 frames) | `~740s` (20 steps) | **`642.66s`** (`0.78 FPS`) | **`160.84s`** (`3.11 FPS`) | **`4.00×` faster on A100 vs L4** |
| **Stage 5:** LatentSync 512×512 (10 steps, `46.82 dB` PSNR) | — | `~461s` (`1.08 FPS`) | **`~120.3s`** (`4.15 FPS`, measured `3.84 FPS` on 9s) | **`-39.5%` diffusion latency** |
| **Stage 5 (2-Speaker Pass 2, `--skip-silent-chunks`)** | `~274s` (no skip) | `~240s` | **`60.79s`** (`10.30 FPS`, skipped `30/40` chunks) | **`-75%` Pass 2 compute** |
| **Total End-to-End (20s Single-Speaker, 15 steps)** | `~950s` (`47.5× RTF`) | **`~710s`** (`35.5× RTF`) | **`231.07s`** (`11.53× RTF`, incl. FFmpeg mux) | **`4.1×` end-to-end vs PyTorch L4** |

### 2. Diffusion Step Quality Audit (Close-Up Metal Braces, `Clip 3` 9s = 225 frames on A100)

| DDIM Steps | Render Time (A100) | Throughput | PSNR vs 20-Step Reference | Recommendation |
|---:|---:|---:|---:|---|
| **20 steps** | `96.82s` | `2.32 FPS` | Reference | Max fidelity archival |
| **15 steps** | `77.64s` | `2.90 FPS` | **`47.04 dB`** | **Default studio quality** |
| **10 steps** | **`58.59s`** | **`3.84 FPS`** | **`46.82 dB`** | **Best cost/quality (`-39.5%` Stage 5 time, visually identical braces)** |

### 3. Target GPU Comparison & Cloud Unit Economics (`$/minute of dubbed video`)

Because **LatentSync v1.6 512×512 UNet3D accounts for ~80–85% of total runtime** and is simultaneously **memory-bandwidth and FP16-compute bound**, low-TDP GPUs (`L4` 72W, `T4` 70W) suffer a `4×` throughput penalty that **makes them MORE expensive per dubbed minute than high-bandwidth GPUs**, despite cheaper hourly pricing.

| Target GPU | VRAM / BW / TDP | Status | Typical Cloud Rate ($/hr) | End-to-End RTF (15s / 10s, 1-spk) | **Cost / Dubbed Min (15s)** | **Cost / Dubbed Min (10s)** | Verdict |
|---|---|---|---|---|---:|---:|---|
| **Tesla T4** (`sm_75`) | 16 GB / 320 GB/s / 70W | **Measured (Disqualified)** | `$0.20–$0.35` | VAE-enc TRT build `404s`; VAE-dec OOMs >2.15 GB ws | N/A | N/A | **Too tight (<24 GB VRAM)** |
| **NVIDIA L4** (`sm_89`) | 24 GB / 300 GB/s / 72W | **Measured (Colab)** | `$0.44–$0.80` | `35.5×` / `26.4×` | `$0.26–$0.47` | `$0.19–$0.35` | `4×` slower than A100; **worse $/min** |
| **NVIDIA A100-40G** (`sm_80`) | 40 GB / 1,555 GB/s / 400W | **Measured (Colab)** | `$1.09–$1.64` | **`11.5×`** / **`8.9×`** | **`$0.21–$0.31`** | **`$0.16–$0.24`** | **Best measured enterprise cloud GPU** |
| **RTX 4090** (`sm_89`) | 24 GB / 1,008 GB/s / 450W | *Hardware-anchored est.* | `$0.34–$0.69` | `~12.5×` / `~9.6×` | **`$0.07–$0.14`** | **`$0.05–$0.11`** | **Best overall $/min winner (RunPod/Vast)** |
| **NVIDIA L40S** (`sm_89`) | 48 GB / 864 GB/s / 350W | *Hardware-anchored est.* | `$0.79–$1.14` | `~13.5×` / `~10.4×` | `$0.18–$0.26` | `$0.14–$0.20` | Strong serverless alternative (Modal/GCP) |
| **NVIDIA H100 SXM** (`sm_90`) | 80 GB / 3,350 GB/s / 700W | *Hardware-anchored est.* | `$1.99–$2.99` | `~5.2×` / `~4.1×` | `$0.17–$0.26` | `$0.14–$0.20` | **Fastest wall-clock (~5× RTF, interactive SLA)** |

> **FP8 Note (Measured on L4):** Enabling TensorRT's bare `BuilderFlag.FP8` without explicit quantization scales ran in `643.2s` vs `642.7s` FP16 (`47.19 dB` PSNR), confirming TensorRT 11 requires **explicit `nvidia-modelopt` FP8 QDQ calibration** on UNet3D to activate Ada/Hopper FP8 Tensor Cores (~`1.4–1.6×` additional UNet speedup). Combined with `cfg_batch=1` (`CFG=1.0`, already supported in [`ddim_kernels.cu`](src/ddim_kernels.cu)) and DeepCache split-UNet TensorRT engines, RTX 4090 unit cost drops further toward **`$0.02–$0.04 / dubbed minute`**.

---

## Build & Run

### 1. Build Pure C++20 Binaries (Zero PyTorch)

```bash
# Prerequisites: CUDA Toolkit 12+, TensorRT 10/11, ONNX Runtime 1.20+, OpenCV 4, FFTW3, libcurl, nlohmann-json
cmake -S cpp_engine -B cpp_engine/build -G Ninja \
  -DONNXRUNTIME_ROOT=/path/to/onnxruntime \
  -DTENSORRT_ROOT=/path/to/tensorrt
cmake --build cpp_engine/build -j

# Verify zero PyTorch / Python runtime linkage
ldd cpp_engine/build/dubsync_lipsync cpp_engine/build/dubsync_stems cpp_engine/build/dubsync_director | grep -E "torch|python" || echo "VERIFIED: ZERO PyTorch / Python!"
```

### 2. Offline Export & TensorRT Engine Build (Once per GPU Architecture)

```bash
python3 cpp_engine/export/export_latentsync_onnx.py --latentsync-root /path/to/LatentSync --out-dir ./onnx_models
python3 cpp_engine/export/export_aux_onnx.py --out-dir ./onnx_models --only all
python3 cpp_engine/export/build_trt_engines.py --onnx-dir ./onnx_models --out-dir ./trt_engines --only all
```

### 3. Run End-to-End Zero-PyTorch Dubbing

```bash
# Recommended: Lean Vertex AI Gemini 4 Hydrogen Director (skips Whisper, WavLM & local Gemma 4!)
./cpp_engine/build/dubsync_cli \
  --video podcast_2spk.mp4 \
  --work-dir ./work_es \
  --out ./out_es/podcast_es.mp4 \
  --director vertex \
  --vertex-project "$GOOGLE_CLOUD_PROJECT" \
  --vertex-model gemini-4-hydrogen \
  --source-lang en --target-lang es \
  --accent "Castilian Spanish (Spain)" \
  --max-speakers 2 \
  --steps 15 \
  --skip-silent-chunks \
  --trt-dir ./trt_engines \
  --models-dir ./models_cpp

# Decoupled CPU -> GPU worker mode (run dubsync_director --backend vertex on CPU, hand JSON to GPU):
./cpp_engine/build/dubsync_cli \
  --video podcast_2spk.mp4 \
  --director-plan ./hydrogen_plan.json \
  --work-dir ./work_es \
  --out ./out_es/podcast_es.mp4 \
  --max-speakers 2 --steps 15 --skip-silent-chunks \
  --trt-dir ./trt_engines --models-dir ./models_cpp
```

### 4. Local Core Unit Tests (CPU, No GPU Required)

```bash
g++ -std=c++20 -O2 -Wall -Wextra -Icpp_engine/include cpp_engine/tests/test_cpp_core.cpp -o /tmp/test_cpp_core && /tmp/test_cpp_core
```
