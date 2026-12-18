# DubSync Studio

**[Live Multi-Language Showcase (Hugging Face Space) →](https://huggingface.co/spaces/HectorRguez/dubsync-studio)** — switch between **Original**, **Spanish**, and **French** (or **Original ES**, **English**, and **French**) **while any video keeps playing** across 5 legally clear clips, including two ~2-minute multi-speaker U.S. government press briefings.

DubSync Studio is an open-source, end-to-end video dubbing and visual lip-sync pipeline tailored for a **single RunPod RTX 5090 (32 GB Blackwell `sm_120`)** — or any 24–32 GB+ NVIDIA GPU via Docker/Linux — paired with **Google Cloud Vertex AI** (`gemini-4-hydrogen` + `gemini-3.8-flash-lite-tts`). Both the FastAPI web studio and the headless CLI run the exact same universal 5-step pipeline (`Prepare ∥ Direct` → `Voice ∥ Route` → `Render`).

## Why this `"fast"` single-GPU stack

Everything in this repository is streamlined around **one verified `"fast"` setup** that fits inside **`<= 24.98 GiB` peak VRAM** (runs 100% GPU-resident on a 32 GB RTX 5090 / RTX PRO 6000, or on a 24 GB RTX 3090 / 4090 with `moe_cpu_expert_layers=5`) with zero multi-GPU orchestration or `vllm-omni` overhead:

| Stage | Engine / Model | Verified Speed & VRAM (Blackwell `sm_120`) |
|---|---|---|
| **Stage 1 · Prepare** | 3-pass MIT audio cascade (`BS-RoFormer ep_317` → `Mel-Band RoFormer Crowd` → `Resemble-Enhance` + 50 ms `+6 dB` SNR reference gate) + 25 fps GPU `RetinaFace-R34` + `OC-SORT` + `Light-ASD` | `~55 s` on 2m20s video · `<= 4.4 GiB` VRAM (immediately freed) |
| **Stage 2 · Direct** | `gemini-4-hydrogen` (Vertex AI native audio+video Director, runs concurrently with Stage 1) | `0 MB` local VRAM · speaker casting, syllable-budgeted translation, `[delivery_style]` & vocal tags |
| **Stage 3 · Voice (Setup B)** | 1-line `OpenVoice v2` (MIT) native target-language anchor → native C++/CUDA **`0xShug0/audio.cpp`** (`audiocpp_server`, `cuda_perf`) running **`Jmica/Drama-3-GGUF` V2** (`Q4_K` experts + `FP32` routers + `BF16` embed/head) + 10 Hz original-vocal envelope loudness matching | **`24.98 GiB`** peak VRAM (32 GB) · **`15.7 s` cold / `1.4 s` warm** boot · **`4.5–4.8× RT`** (`16.4 s` warm Pass-2 batch, stays hot across Hydrogen feedback) |
| **Stage 4 · Route** | `Light-ASD` first + unbiased `gemini-4-hydrogen` Vision contact-sheet tiebreak only for ambiguous multi-face shots (runs concurrently with Stage 3) | `0 s` added critical-path latency · `$0.00–$0.009` per clip |
| **Stage 5 · Lip-Sync Render** | **`TBDub V1.1` Teacher** (`8` steps, `sigma_shift=5.0`, **Scheduled `3→2→1` CFG = `17` NFEs/clip**) + chunked full **`Wan2.2_VAE`** decode (`chunk_t=4` on 24–32 GB) + **`INT8 W8A8` (`torchao 0.18`) + `SageAttention 2++` + `torch.compile(max-autotune-no-cudagraphs)`** + 5-frame real-frame pre-roll + eye-protected `V3_CRISP` | **`5.40 s/clip`** steady DiT + **`1.64 s/clip`** Wan2.2 VAE (`0.97×` mouth/beard sharpness) + `0.13 s/clip` post · **`<= 18.9 GiB`** VRAM · **`~2.4 min` warm per min of speaking video** |

> **100% MIT/Apache Commercial Mode:** Set `PipelineOptions(voice_cloning_engine="openvoice_v2")` to bypass Fish Audio Drama 3 and run strictly on MIT / Apache 2.0 weights + Google Cloud Vertex AI Commercial ToS (see [LICENSES.md](LICENSES.md)).

---

## Quick Start (RunPod RTX 5090 or Local 24–32 GB GPU)

All model weights are **100% ungated** (no Hugging Face token required). You only need `GOOGLE_CLOUD_PROJECT` (Vertex AI credentials for Stage 2/3a/4) and a single 24–32 GB+ NVIDIA GPU (production default: **RunPod RTX 5090 32 GB**, `$0.69/hr` Community / `$1.39/hr` Secure Cloud).

### Option A — Production (RunPod Serverless RTX 5090) + Development (Vast.ai RTX 5090)

Both environments run the **exact same single-GPU `Dockerfile` (`sm_120`) and `deploy/gpu_worker.py`**:

```bash
# 1. Build & push the sm_120 RTX 5090 Docker image once
docker build --build-arg CUDA_ARCH=120 --build-arg TORCH_CUDA_ARCH_LIST=12.0 -t <registry>/dubsync-studio:sm120 .
docker push <registry>/dubsync-studio:sm120

# 2a. Production — scale-to-zero RunPod Serverless RTX 5090 (workers-min=0, $0 idle spend)
./scripts/deploy_runpod_5090.sh --image <registry>/dubsync-studio:sm120 --name dubsync-rtx5090
# Then set RUNPOD_ENDPOINT_ID=<id> and RUNPOD_API_KEY=<key> in backend/.env

# 2b. Development — cheap on-demand Vast.ai RTX 5090 (~$0.47-$0.55/hr)
./scripts/deploy_vast_5090.sh --image <registry>/dubsync-studio:sm120
# Open SSH tunnel (-L 8080:127.0.0.1:8080) and run with auto-stop:
DUBSYNC_WORKER_URL=http://127.0.0.1:8080 \
GOOGLE_CLOUD_PROJECT=<your-gcp-project> \
backend/.venv/bin/python deploy/run_dubsync.py \
  --input /path/to/clip.mp4 \
  --src es --tgt en --accent "American (Natural US)" \
  --multi --stop-vast <instance-id>
```

### Option B — Reproducible Docker Image (RunPod or Local `--gpus all`)

Build once for your GPU's CUDA architecture (`120` = RTX 5090 / RTX PRO 6000, `89` = RTX 4090 / L40S, `86` = RTX 3090 / A10G):

```bash
# RTX 5090 (32 GB) / RTX PRO 6000 (96 GB) — default sm_120
docker build -t dubsync-studio:sm120 .

# RTX 4090 (24 GB) / L40S (48 GB) — sm_89
docker build --build-arg CUDA_ARCH=89 --build-arg TORCH_CUDA_ARCH_LIST=8.9 -t dubsync-studio:sm89 .

# RTX 3090 (24 GB) / A10G (24 GB) — sm_86
docker build --build-arg CUDA_ARCH=86 --build-arg TORCH_CUDA_ARCH_LIST=8.6 -t dubsync-studio:sm86 .
```

Run the container with a persistent `/models` volume and initialize weights on first boot:

```bash
docker run --gpus all --rm -it \
  -p 8000:8000 \
  -v dubsync_models:/models \
  -v "$(pwd)/outputs:/app/outputs" \
  -e GOOGLE_CLOUD_PROJECT=<your-gcp-project> \
  dubsync-studio:sm120 \
  bash -c "./scripts/init.sh --target local --skip-native-build --weights-dir /models && exec bash"
```

### Option C — Bare-Metal Linux / RunPod Pod (One-Command Init)

```bash
# Auto-detects GPU VRAM (24 GB vs 32 GB+) and SM arch via nvidia-smi,
# builds SageAttention 2++ and 0xShug0/audio.cpp, and downloads all ungated weights:
./scripts/init.sh --target runpod --weights-dir /workspace/models

# Or specify explicitly for a 24 GB RTX 4090:
./scripts/init.sh --target local --vram 24 --cuda-arch 89 --weights-dir ./models
```

#### 24 GB vs. 32 GB+ VRAM Knobs

`AudioCppDrama3Engine.for_vram_gb(...)` automatically selects the right `audio.cpp` Drama 3 profile (standalone JSON templates are in `deploy/configs/`):

- **32 GB+ GPUs (`deploy/configs/drama3_audiocpp_rtx5090_32gb.json`):** `moe_cpu_expert_layers: 0`, `fish_drama3.context_length: 4096` (`24.98 GiB` peak VRAM, 100% GPU-resident).
- **24 GB GPUs (`deploy/configs/drama3_audiocpp_24gb.json`):** `moe_cpu_expert_layers: 5`, `fish_drama3.context_length: 2048` (offloads 5 MoE expert layers to host RAM so Drama 3 stays safely under 24 GB VRAM; Stage 5 TBDub `"fast"` peaks at `<= 18.9 GiB` and fits natively on 24 GB).

---

## Local Web Studio & Test Suite (CPU Mock Mode)

```bash
# Backend unit tests (no GPU or Vertex credentials required)
PYTHONPATH=backend backend/.venv/bin/pytest backend/tests -q

# FastAPI backend (defaults to DUBSYNC_MOCK_PIPELINE=true for CPU-only UI dev)
cp backend/.env.example backend/.env
backend/.venv/bin/uvicorn app.main:app --app-dir backend --reload --port 8000

# React + Vite frontend
cd frontend && cp .env.example .env && npm install && npm run dev
```

---

## Architecture Highlights

1. **Audio & Voice Quality (`Stage 1` + `Stage 3`):**
   - **3-Pass RoFormer + Resemble-Enhance:** Separates Music/SFX (`BS-RoFormer ep_317`), rescues crowd/room chatter (`Mel-Band RoFormer Crowd`), and denoises dialogue cleanly (`Resemble-Enhance`).
   - **50 ms `+6 dB` Vocal-vs-BG SNR Reference Gate:** Strips background bleed bursts from speaker reference samples before voice cloning so `OpenVoice v2` and `Fish Audio Drama 3` never clone room noise.
   - **Zero-Accent-Bleed Setup B Cloning:** `gemini-3.8-flash-lite-tts` speaks one native target-language anchor per speaker → `OpenVoice v2` adapts it to the original speaker's timbre → `audio.cpp` Drama 3 synthesizes all lines **same-language (`EN→EN`, `ES→ES`, `FR→FR`)** with Hydrogen `[delivery_style]` and vocal tags (`[laugh]`, `[chuckle]`, `[sigh]`, `[short pause]`, `<whisper>`, `<emphasis>`).
   - **10 Hz Original-Vocal Envelope Loudness Matching:** Matches each dubbed utterance's 75th-percentile active RMS to the original Pass-3 vocal envelope, sums with preserved Music+SFX+Crowd at `0.0 dB`, and masters to `-16.0 LUFS` EBU R128.
2. **Shot Routing & Multi-Speaker Stability (`Stage 1` + `Stage 4`):**
   - Full 25 fps GPU `RetinaFace-R34` + `OC-SORT` + `Light-ASD` directly on Pass-3 denoised vocals.
   - Unbiased max-separation `gemini-4-hydrogen` Vision contact-sheet tiebreak only for genuinely ambiguous multi-face shots, clipping render spans strictly to `obs_range` across `union(raw, placed)`.
3. **Fast Lip-Sync Rendering (`Stage 5`):**
   - `TBDub V1.1` Teacher at **8 steps** with `sigma_shift=5.0` and **Scheduled `3→2→1` CFG (`[3,3,3,2,2,2,1,1]` = 17 NFEs vs. 36)**, `INT8 W8A8` (`torchao 0.18`), `SageAttention 2++`, `torch.compile(max-autotune-no-cudagraphs)` with persistent Inductor disk cache, and chunked full **`Wan2.2_VAE`** decode (`1.64 s/clip`, `0.97×` beard/mouth sharpness, `<= 18 GiB` VRAM).
   - 5-frame (`200 ms`) real-frame camera-cut pre-roll + Active-RMS lossless 16 kHz HuBERT + `1.26×` mouth-centered framing + eye-protected `V3_CRISP` OKLab illumination-matched compositing (keeping original eyes, blinks, and glasses rims 100% bit-exact).

For detailed RunPod RTX 5090 (32 GB) ablation benchmarks behind this stack, see [`reports/rtx5090_32gb_quant_engines.md`](reports/rtx5090_32gb_quant_engines.md) and [`reports/tbdub_fast_setups.md`](reports/tbdub_fast_setups.md).

---

## Samples

**[Watch all 5 legally clear clips with instant live language switching on Hugging Face Spaces →](https://huggingface.co/spaces/HectorRguez/dubsync-studio)**

Every showcase clip is CC-BY 3.0 (*Tears of Steel*, Blender Foundation) or U.S. Government Public Domain (17 U.S.C. § 105: *White House Press Briefing Q&A*, *NASA Artemis II Post-Launch Briefing*, *NASA Mars Report*, *NASA ISS Live Chat*).

## License

DubSync Studio application source code is licensed under the **MIT License** ([LICENSE](LICENSE)). See [LICENSES.md](LICENSES.md) for the complete model, runtime, and service license inventory.
