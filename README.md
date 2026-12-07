# DubSync Studio

**100% Commercial-Safe Open-Source Video Dubbing & 512×512 Lip-Sync Studio**

DubSync Studio is a clean, opinionated, production-ready web application and CLI pipeline for studio-grade AI video dubbing with **zero accent bleed**, **multimodal visual + audio direction**, **Music + SFX preservation**, **2-pass multi-speaker 512×512 lip-sync**, and **zero-cost speaker-labeled SRT/VTT subtitles**.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg" />
    <img alt="DubSync Studio end-to-end architecture" src="assets/architecture-light.svg" width="100%" />
  </picture>
</p>

Built as a **lean, commercial-safe 4-stage production stack** with zero GPL ML models, zero gated HF tokens, and zero non-commercial face-detection weights — pairing **Gemini 4 Hydrogen** (Vertex AI native video+audio director) with our **Zero-PyTorch C++20/CUDA/TensorRT** GPU worker in [`cpp_engine/`](cpp_engine/README.md) (with an optional 100% offline local fallback and Python FastAPI web studio). See [LICENSES.md](LICENSES.md) for the complete license audit.

---

## Samples (Before → After)

All samples below were rendered end-to-end by DubSync Studio's **Zero-PyTorch C++20/CUDA/TensorRT** engine (**Gemini 4 Hydrogen** native video+audio director → **BS-RoFormer TRT FP16** → **Self-Consistent Locked Qwen3-TTS 1.7B** in `qwentts.cpp` → **LatentSync v1.6 512×512 TRT FP16** + Apache-2.0 BlazeFace/FaceMesh).

### 1. Two-Speaker Studio Podcast (`EN → es-ES` Castilian & `EN → es-AR` Rioplatense Voseo)
*25s · 1280×720 · Gemini 4 Hydrogen native 2-speaker diarization & translation + single-locked voice anchors + 2-pass `left → right` LatentSync lip-sync (`7.8× RTF` on A100)*

**Before — Original English**

https://github.com/user-attachments/assets/7da6bbb4-00de-47a4-b27e-ba28a263cef1

**After — Castilian Spanish (`es-ES`)**

https://github.com/user-attachments/assets/5a914590-64e2-4083-ac2d-4d3d902df121

**After — Argentine Rioplatense Spanish (`es-AR`, voseo)**

https://github.com/user-attachments/assets/a6b05860-184c-4575-8fb4-2aa135729762

### 2. Hard-Mode Music + 4 Layered SFX (`EN → es-MX` CDMX)
*20s · 1080×1920 · BS-RoFormer Music+SFX stems preserved under the dubbed vocals*

**Before — Original English**

https://github.com/user-attachments/assets/9b8a21cf-7a35-404a-a36f-9aebcb374d8f

**After — Mexican Spanish (`es-MX`, CDMX)**

https://github.com/user-attachments/assets/df5d213b-c40a-46fe-a35d-534a747e60c1

### 3. Close-Up Metal Braces (`EN → fr-FR`)
*9s · 1080×1920 · extreme close-up lip-sync with metal braces preserved*

**Before — Original English**

https://github.com/user-attachments/assets/da934654-b894-4fbc-b7ab-d18b6f1ae16b

**After — Parisian French (`fr-FR`)**

https://github.com/user-attachments/assets/a4c3c40b-44bd-448d-a5e8-393c48bff43b

---

## The Lean 4-Stage Production Stack

| Stage | Runtime | Engine | License | Key Engineering Details |
|---|---|---|---|---|
| **1. Native Video+Audio Director** | Vertex AI API (`dubsync_director --backend vertex`, **0 MB GPU VRAM**) | **`gemini-4-hydrogen`** *(optional offline fallback: Whisper + WavLM + Gemma 4)* | Google Cloud / Apache 2.0 fallback | Ingests a compact 480p MP4 proxy in **1 API call (~`$0.04–$0.06`/min)** → exact chronological ASR, 2-speaker visual+audio diarization (`left`/`right`), per-speaker voice casting, and duration-matched idiomatic translation. Drops **~9.1 GB** of local models (`Whisper`, `WavLM-SV`, `Gemma 4`) from the GPU worker and supports decoupled `--director-plan <json>` CPU→GPU workers |
| **2. Stem Separation** | C++20 + TensorRT FP16 (`dubsync_stems`) / `stems.py` | **BS-RoFormer (`ep_317`)** | **MIT** | Exact FFTW3 STFT/iSTFT (`2.6s` on A100, ~1.5 GB VRAM); +5.1 dB better Music+SFX preservation (18.2 dB BG / 29.3 dB Vocals SI-SNR) + automatic dry-room bleed gating |
| **3. Locked Zero-Accent Voice Cloning** | C++20 + GGML CUDA (`qwentts.cpp` + `dubsync_audio_tools`) / `voice.py` | **Qwen3-TTS-1.7B** (`VoiceDesign` + `Base ICL` + `qwen-codec`) | **Apache 2.0** | Extracts clean solo original speaker `.spk` from 44.1 kHz vocals, generates **1×** regional-accent `VoiceDesign` anchor, bootstraps **1× coherent `locked_<SPK>.wav`**, and extracts **both `locked.spk` + `locked.rvq`** from that same WAV + deterministic seed & tight `--sub-temp 0.40` + `-18 dBFS` RMS normalization — **zero English accent bleed and zero clip-to-clip voice drift**; emits isolated `dry_<slot>.wav` tracks + zero-cost `.srt`/`.vtt` |
| **4. 512×512 Commercial-Safe Lip-Sync** | C++20 + TensorRT FP16 + CUDA (`dubsync_lipsync`) / `lipsync.py` | **LatentSync v1.6 (512×512)** + **MediaPipe BlazeFace & FaceMesh** | **Apache 2.0 / OpenRAIL++-M** | GPU-resident CUDA DDIM/CFG kernels, 468-landmark full-face ROI tracking + extreme side-profile passthrough (`yaw_ratio < 0.62`), `--skip-silent-chunks` multi-speaker pass skipping (`7.8× RTF` 2-speaker on A100). Chains **Pass 1 (`left`) → Pass 2 (`right`)** onto original frames before lossless `-c:v copy` + 44.1 kHz stereo AAC + `mov_text`/burned subtitles |

---

## Repository Layout

```text
dubsync-studio/
├── assets/               # Dual-theme dark/light architecture diagrams (SVG)
├── LICENSES.md           # 100% commercial-safe model & dependency license audit
├── cpp_engine/           # 100% Zero-PyTorch C++20/CUDA/TensorRT production engine (see cpp_engine/README.md)
│   ├── include/dubsync/  # Multilingual syllable isochrony, audio DSP + dry-room gate, SRT/VTT, GPU cost model
│   ├── src/              # dubsync_stems, dubsync_audio_tools, dubsync_director, dubsync_lipsync + ddim_kernels.cu, dubsync_cli
│   ├── export/           # Offline ONNX exporters + TensorRT 11 .plan builder (never loaded at runtime)
│   ├── scripts/          # Multi-GPU automated Colab/cloud benchmark harness
│   └── tests/            # Standalone C++20 core unit tests
├── backend/              # FastAPI API + 5-stage isolated-venv ML pipeline + CLI + pytest suite
│   ├── app/
│   │   ├── config.py     # Pydantic settings loaded from backend/.env
│   │   ├── main.py       # REST API + SSE progress stream + HTTP Range media streaming
│   │   ├── jobs.py       # Async job orchestration & event pub/sub
│   │   └── pipeline/
│   │       ├── stems.py                   # Stage 1: BS-RoFormer (ep_317, MIT)
│   │       ├── asr.py                     # Stage 2: Qwen3-ASR-1.7B + Qwen3-ForcedAligner-0.6B
│   │       ├── multispeaker.py            # Stage 2/4: WavLM-SV cosine clustering + MediaPipe tracking + per-speaker isolation
│   │       ├── translate.py               # Stage 3: Google Gemma 4 E4B Multimodal Director (Video + Audio + Text)
│   │       ├── voice.py                   # Stage 4: Per-speaker VoiceDesign -> 5s ChatterboxVC -> Qwen3-TTS ICL + -16 LUFS mix
│   │       ├── mediapipe_face_detector.py # Stage 5: Apache-2.0 MediaPipe FaceMesh drop-in (215 FPS, 45.47 dB PSNR, 0 MB VRAM)
│   │       ├── lipsync.py                 # Stage 5: LatentSync v1.6 (1-pass auto / 2-pass [LEFT]->[RIGHT]) + stereo AAC remux
│   │       ├── subtitles.py               # Zero-cost speaker-labeled SRT/VTT subtitle generator
│   │       └── audio_utils.py             # Pause clause splitting, silence trim, bounded atempo, -16 LUFS, BG mix, subtitle mux/burn
│   ├── scripts/
│   │   ├── setup_venvs.sh                 # One-command isolated Python 3.11 uv venv installer (6 commercial-safe venvs)
│   │   └── run_cli.py                     # Headless CLI runner
│   └── tests/
├── frontend/             # Clean React + Vite + TypeScript + Tailwind dark studio UI
│   ├── src/
│   │   ├── config.ts     # Reads VITE_API_BASE_URL from frontend/.env
│   │   └── components/   # UploadCard, PipelineConfigDrawer, ProgressStepper, ComparisonPlayer, JobHistory
│   ├── Dockerfile
│   └── nginx.conf
└── docker-compose.yml
```

---

## Key Capabilities

- **Regional Accents + Custom Guidance + Locked Single-Voice Anchors:** Choose regional accents (`Spain (Castilian Madrid)`, `Mexico (CDMX)`, `Colombia (Bogotá)`, `Argentina (Rioplatense)`, `Latin America (Neutral)`, `France (Parisian)`, etc.), add optional free-form delivery guidance, or upload a 5s native dialect WAV. Each speaker is locked to **one self-consistent `(.spk, .rvq)` voice anchor** extracted from a single target-language WAV — eliminating clip-to-clip voice drift.
- **Multi-Speaker Podcast Mode (`--max-speakers 2` / `--multi-speaker`):**
  1. **Gemini 4 Hydrogen** (`--director vertex`, Vertex AI) watches and listens to a compact 480p proxy MP4 in one call to produce exact chronological turns, visual+audio `left`/`right` speaker attribution (including rapid backchannels), per-speaker voice casting, and duration-matched translations *(optional 100% offline fallback uses `whisper.cpp` + sliding-window `WavLM-SV` + `Gemma 4 12B`)*.
  2. **BS-RoFormer TRT FP16** separates 44.1 kHz vocals from Music+SFX (with automatic dry-room bleed gating).
  3. **Locked Qwen3-TTS 1.7B (`qwentts.cpp`)** synthesizes each speaker independently from pure solo references, trims silence, normalizes speech RMS to `-18 dBFS`, and exports isolated `dry_left.wav` & `dry_right.wav` tracks plus speaker-labeled `.srt`/`.vtt` captions.
  4. **LatentSync v1.6 TRT FP16 + MediaPipe FaceMesh** chains **Pass 1 (`left`) → Pass 2 (`right`)** with 468-landmark full-face tracking, extreme side-profile passthrough (`yaw_ratio < 0.62`), and `--skip-silent-chunks` before remuxing lossless video + 44.1 kHz stereo 192k AAC + subtitles.
- **Zero-Cost Subtitles (SRT + WebVTT):** Emits speaker-labeled `.srt`/`.vtt` captions with zero extra GPU compute, soft-muxed as selectable `mov_text` (or optionally burned into frames).

---

## Quick Start (Local Development — CPU Mock Mode)

### 1. Backend

```bash
cd backend
cp .env.example .env
# backend/.env defaults to DUBSYNC_MOCK_PIPELINE=true for instant CPU-only verification
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run full test suite
pytest -v

# Start FastAPI server (http://localhost:8000)
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 2. Frontend

```bash
cd frontend
cp .env.example .env
npm install
npm run dev
```

Open `http://localhost:5173`.

---

## GPU Production Setup (6 Isolated Python 3.11 `uv` Environments)

On a Linux machine with an NVIDIA GPU (CUDA 12.4+, ≥ 20–24 GB VRAM recommended for Gemma 4 E4B BF16, e.g., L4 / A10 / RTX 3090 / 4090 / A100):

```bash
cd backend
cp .env.example .env
# Set DUBSYNC_MOCK_PIPELINE=false
VENV_ROOT=/opt/dubsync/venvs bash scripts/setup_venvs.sh
```

`setup_venvs.sh` creates 6 collision-free commercial-safe Python 3.11 `uv` environments (`stems`, `asr`, `gemma4`, `qtts`, `cbvc`, `lipsync`), installs `transformers>=5.x` + matching `torch`/`torchvision` in `gemma4`, clones LatentSync v1.6, applies the `cc >= 7` FP16 patch, and automatically installs our Apache-2.0 `mediapipe_face_detector.py` into `LatentSync/latentsync/utils/face_detector.py`.

### CLI Usage

```bash
cd backend
python scripts/run_cli.py \
  --input /path/to/podcast.mp4 \
  --output-dir ./out_job \
  --source-lang en \
  --target-lang es \
  --accent "Spain (Castilian Madrid)" \
  --accent-style-prompt "Warm Madrid broadcaster, natural Castilian idioms, relaxed conversational pace" \
  --multi-speaker \
  --inference-steps 20
```

---

## Docker Compose

```bash
cp backend/.env.example backend/.env
cp frontend/.env.example frontend/.env
docker compose up --build
```

- Frontend UI: `http://localhost:3000`
- Backend API & Docs: `http://localhost:8000/docs`

---

## API Overview

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Service status, CUDA GPU availability, and 6 isolated venv readiness checks |
| `GET` | `/api/config/defaults` | Supported languages, accents, read-only commercial-safe stack info, and default options |
| `POST` | `/api/jobs` | Upload video (`file`), optional 5s `dialect_anchor` WAV, and JSON `options`; starts async dubbing job |
| `GET` | `/api/jobs` | List all jobs (newest first) |
| `GET` | `/api/jobs/{job_id}` | Read job status, 5-stage telemetry, speaker-attributed segments, and artifact URLs |
| `GET` | `/api/jobs/{job_id}/events` | Server-Sent Events (`text/event-stream`) live 5-stage progress stream |
| `GET` | `/api/jobs/{job_id}/artifacts/{name}` | HTTP Range-capable streaming for `source.mp4`, `vocals_stem.wav`, `bg_stem.wav`, `dubbed_vocals_dry.wav`, `speaker_left_dry.wav`, `speaker_right_dry.wav`, `dubbed_audio.wav`, `final_dubbed.mp4`, and `.srt`/`.vtt` subtitles |
| `DELETE` | `/api/jobs/{job_id}` | Delete job metadata and its disk artifacts |

---

## License

DubSync Studio source code is licensed under **MIT** — see [LICENSE](LICENSE).
For the full license audit of every pretrained model in the stack, see [LICENSES.md](LICENSES.md).
