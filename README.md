# DubSync Studio

**Single Highest-Quality Commercial-Safe AI Video Dubbing & Visual Dubbing Studio**

DubSync Studio is an opinionated, production-ready web application and CLI pipeline built around **one uncompromising 4-stage stack** — pairing **2-Pass Surgical RoFormer Audio Separation**, **Google Cloud Vertex AI (`Gemini 4 Hydrogen` + `Gemini 3.8 Flash-Lite TTS`)**, and **Alibaba `TBDub V1.1` (2-Step Student)** for broadcast-grade dubbing with **zero accent bleed**, **constant live crowd + Music/SFX preservation**, **multi-speaker active-span visual dubbing**, and **zero-cost speaker-labeled SRT/VTT subtitles** on a single **Google Cloud L4 GPU (24 GB VRAM)**.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg" />
    <img alt="DubSync Studio v3 end-to-end 4-stage architecture" src="assets/architecture-light.svg" width="100%" />
  </picture>
</p>

100% commercial-safe open weights (**Apache 2.0 / MIT**) + Google Cloud Vertex AI — zero GPL ML dependencies, zero gated Hugging Face tokens, and zero competing fallback configurations. See [LICENSES.md](LICENSES.md) for the complete license audit.

---

## The Single 4-Stage Production Stack (GCP L4 Ready)

| Stage | Engine | License | Hardware / VRAM | Engineering Highlights |
|---|---|---|---|---|
| **1. 2-Pass Audio Separation** | **BS-RoFormer (`ep_317`)** → **Mel-Band RoFormer Crowd (`aufr33`)** via `audio-separator` | **MIT / MIT** | `stems` Python 3.11 venv (~2 GB VRAM) | Pass 1 preserves **18.23 dB SI-SNR** stereo Music+SFX; Pass 2 rescues live crowd/venue ambience from Pass-1 vocals with **0.00 dB Music+SFX loss** and **zero foreground speech bleed**. Conditional 2.0s broadcast ambience leveler eliminates handheld-mic AGC pumping (`+20.8 dB` → **`+1.8 dB`**) while leaving studio podcasts and music tracks 100% untouched. |
| **2. Unified Video+Audio Director** | **`gemini-4-hydrogen`** (Google Cloud Vertex AI) | Google Cloud Vertex AI | **0 MB local GPU VRAM** | Ingests a compact 480p proxy MP4 in **1 API call**: chronological ASR split on natural pauses (`>= 0.30s`), visual+audio `[LEFT]`/`[RIGHT]` speaker attribution, per-speaker Voice Design casting, `energy_offset_db`, and syllable-matched idiomatic translation. |
| **3. Native Voice Design & Mastering** | **`gemini-3.8-flash-lite-tts`** (`VOICE_TYPE_PROMPTED`, Vertex AI) | Google Cloud Vertex AI | **0 MB local GPU VRAM** | Creates 1 locked prompted voice per speaker from Stage 2 casting (auto-deleted in `finally:`), trims silence, applies bidirectional bounded `atempo` (`0.88x–1.18x`) + non-overlap placement, emits isolated `speaker_left_dry.wav` / `speaker_right_dry.wav` tracks, mixes Stage 1's surgical BG stem at **`-16 LUFS`**, and outputs 4 zero-cost `.srt`/`.vtt` files. |
| **4. Visual Dubbing & Master Remux** | **Alibaba `TBDub V1.1` (2-Step Student)** + **MediaPipe `FaceLandmarker`** + **OpenCV YuNet** | **Apache 2.0 / MIT** | `tbdub` Python 3.11 venv (**15.01 GiB** peak VRAM on L4 via `--cpu-offload`) | 2-step distilled `Wan2.2-5B` DiT + 48-ch `Wan2.2_VAE` + `HuBERT-large` + precomputed `null_prompt_emb.pt` (**15.27 GB** ungated weights, zero T5-XXL). Preserves glasses, real blinks, 80° side profiles, hand gestures, and native background sharpness. Active-span multi-speaker rendering + parallel LAB color correction + 6-frame cosine crossfade + 44.1 kHz stereo 192k AAC + `mov_text`/burned subtitles. |

---

## Repository Layout

```text
dubsync-studio/
├── assets/                          # Dual-theme dark/light 4-stage architecture diagrams (SVG)
├── LICENSES.md                      # 100% commercial-safe model & dependency license audit
├── backend/                         # FastAPI API + 4-stage ML pipeline + CLI + pytest suite
│   ├── app/
│   │   ├── config.py                # Pydantic settings loaded from backend/.env
│   │   ├── schemas.py               # Clean 4-stage schemas & PipelineOptions
│   │   ├── main.py                  # REST API + SSE live progress + HTTP Range media streaming
│   │   ├── jobs.py                  # Async job orchestration & event pub/sub
│   │   └── pipeline/
│   │       ├── stems.py             # Stage 1: BS-RoFormer ep_317 -> Mel-Band RoFormer Crowd + ambience leveler
│   │       ├── vertex_auth.py       # Zero-config GCP GCE metadata / ADC / gcloud token helper + BCP-47 locales
│   │       ├── director.py          # Stage 2: Vertex AI Gemini 4 Hydrogen native video+audio director
│   │       ├── voice.py             # Stage 3: Vertex AI Gemini 3.8 Flash-Lite TTS + guaranteed voice cleanup + -16 LUFS mix
│   │       ├── lipsync.py           # Stage 4: Alibaba TBDub V1.1 2-Step Student + MediaPipe/YuNet + 44.1 kHz AAC remux
│   │       ├── multispeaker.py      # Speaker profiles, active-span merging & isolated dry tracks
│   │       ├── subtitles.py         # Zero-cost speaker-labeled SRT/VTT subtitle generator
│   │       └── audio_utils.py       # Silence trim, bidirectional atempo [0.88x-1.18x], -16 LUFS mix, mov_text/burn remux
│   ├── scripts/
│   │   ├── setup_venvs.sh           # One-command 2-venv Python 3.11 uv installer (stems + tbdub) for GCP L4
│   │   └── run_cli.py               # Headless CLI runner
│   ├── Dockerfile                   # Python 3.11 container ready for GCP L4 / A100
│   └── tests/                       # Full unit, API, subtitle, and commercial-safe hygiene pytest suite
├── frontend/                        # React + Vite + TypeScript + Tailwind dark studio UI
│   ├── src/
│   │   ├── config.ts                # Reads VITE_API_BASE_URL from frontend/.env
│   │   └── components/              # UploadCard, PipelineConfigDrawer, ProgressStepper, ComparisonPlayer, JobHistory
│   ├── Dockerfile
│   └── nginx.conf
└── docker-compose.yml
```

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

## GPU Production Setup (Google Cloud L4 — `g2-standard-12`, 24 GB VRAM)

Only **2 isolated Python 3.11 `uv` environments** (`stems` and `tbdub`) are required locally — Stage 2 (`Gemini 4 Hydrogen`) and Stage 3 (`Gemini 3.8 Flash-Lite TTS`) use **0 MB GPU VRAM** on Vertex AI and authenticate automatically via the GCP VM's attached IAM service account.

```bash
cd backend
cp .env.example .env
# Edit backend/.env:
#   DUBSYNC_MOCK_PIPELINE=false
#   GOOGLE_CLOUD_PROJECT=your-gcp-project-id
#   TBDUB_CPU_OFFLOAD=auto    # 15.01 GiB peak VRAM on 24 GB L4; GPU-resident on 40 GB+ A100

VENV_ROOT=/opt/dubsync/venvs \
REPOS_DIR=/opt/dubsync/repos \
MODELS_DIR=/opt/dubsync/models \
  bash scripts/setup_venvs.sh
```

`setup_venvs.sh` creates `stems` and `tbdub`, pre-caches both MIT RoFormer audio separation checkpoints, clones `TaoLiveAIGC/TBDub`, and downloads all **15.27 GB** of ungated Apache-2.0 TBDub V1.1 Student weights (`tbdub_student.safetensors`, `null_prompt_emb.pt`, `Wan2.2_VAE.pth`, `facebook/hubert-large-ll60k`) plus MediaPipe `face_landmarker.task` and MIT OpenCV `face_detection_yunet_2023mar.onnx`.

### CLI Usage

```bash
cd backend
python scripts/run_cli.py \
  --input /path/to/interview.mp4 \
  --output-dir ./out_job \
  --source-lang en \
  --target-lang fr \
  --accent "Metropolitan French (France)" \
  --accent-style-prompt "Unhurried conversational Parisian delivery, natural idioms" \
  --multi-speaker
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
| `GET` | `/api/health` | Service status, CUDA GPU availability, and 2 isolated venv (`stems`, `tbdub`) readiness checks |
| `GET` | `/api/config/defaults` | Supported languages, regional accents, read-only 4-stage commercial-safe stack info, and default options |
| `POST` | `/api/jobs` | Upload video (`file`) and JSON `options`; starts async 4-stage dubbing job |
| `GET` | `/api/jobs` | List all jobs (newest first) |
| `GET` | `/api/jobs/{job_id}` | Read job status, 4-stage telemetry, speaker-attributed clauses, and artifact URLs |
| `GET` | `/api/jobs/{job_id}/events` | Server-Sent Events (`text/event-stream`) live 4-stage progress stream |
| `GET` | `/api/jobs/{job_id}/artifacts/{name}` | HTTP Range-capable streaming for `source.mp4`, `vocals_stem.wav`, `bg_stem.wav`, `dubbed_vocals_dry.wav`, `speaker_left_dry.wav`, `speaker_right_dry.wav`, `dubbed_audio.wav`, `final_dubbed.mp4`, and `.srt`/`.vtt` subtitles |
| `DELETE` | `/api/jobs/{job_id}` | Delete job metadata and its disk artifacts |

---

## License

DubSync Studio source code is licensed under **MIT** — see [LICENSE](LICENSE).
For the full license audit of every pretrained model and service in the stack, see [LICENSES.md](LICENSES.md).
