# DubSync Studio

**100% Apache 2.0 / MIT Open-Source Video Dubbing & Lip-Sync Studio**

DubSync Studio is a production-ready, two-service web application and CLI pipeline for studio-grade AI video dubbing with **zero accent bleed**, **natural pause alignment**, **room-tone preservation**, and **512x512 diffusion lip-sync**.

Every component in the default pipeline uses permissive commercial licenses (Apache 2.0 / MIT) and runs inside isolated Python 3.11 `uv` virtual environments so ML dependencies never collide.

---

## Architecture

The repository is cleanly split into two independently configurable, buildable, and deployable services:

```text
dubsync-studio/
├── backend/              # FastAPI API + 5-stage isolated-venv ML pipeline + CLI + pytest suite
│   ├── app/
│   │   ├── config.py     # Pydantic settings loaded from backend/.env
│   │   ├── main.py       # REST API + SSE progress stream + HTTP Range media streaming
│   │   ├── jobs.py       # Async job orchestration & event pub/sub
│   │   └── pipeline/
│   │       ├── stems.py       # Stage 1: Mel-Band RoFormer (ep_3005) / BS-RoFormer (ep_317)
│   │       ├── asr.py         # Stage 2: Parakeet-TDT-0.6B-v3 + Qwen3-ASR + Qwen3-ForcedAligner
│   │       ├── translate.py   # Stage 3: Duration-aware, pause-aligned LLM translator
│   │       ├── voice.py       # Stage 4: Zero-Accent-Bleed VoiceDesign -> Seed-VC -> Qwen3-TTS ICL
│   │       ├── lipsync.py     # Stage 5: LatentSync v1.6 (512x512, cc>=7 FP16) + 44.1kHz stereo remux
│   │       └── audio_utils.py # Pause clause splitting, silence trim, bounded atempo, -16 LUFS, room-tone mix
│   ├── scripts/
│   │   ├── setup_venvs.sh     # One-command isolated Python 3.11 uv venv installer
│   │   └── run_cli.py         # Headless CLI runner
│   └── tests/
├── frontend/             # React + Vite + TypeScript + Tailwind dark studio UI
│   ├── src/
│   │   ├── config.ts     # Reads VITE_API_BASE_URL from frontend/.env
│   │   └── components/   # UploadCard, PipelineConfigDrawer, ProgressStepper, ComparisonPlayer, JobHistory
│   ├── Dockerfile
│   └── nginx.conf
└── docker-compose.yml
```

---

## The 5-Stage Apache 2.0 / MIT Pipeline

| Stage | Module | Default Engine | License | Key Engineering Details |
|---|---|---|---|---|
| **1. Stem Separation** | `stems.py` | **Mel-Band RoFormer (`ep_3005`)** (or BS-RoFormer `ep_317`) | MIT | Extracts clean vocals + room-tone/ambience stem with zero vocal bleed in BG |
| **2. Pause-Aligned ASR** | `asr.py` | **Parakeet-TDT-0.6B-v3 (ONNX)** + **Qwen3-ASR-1.7B** + **Qwen3-ForcedAligner-0.6B** | Apache 2.0 | Exact word timestamps; splits clauses on real pauses (`>= 0.35s`) so TTS never collapses pauses into dead air |
| **3. Duration-Aware Translation** | `translate.py` | **OpenAI-compatible LLM** / local **Qwen2.5-7B-Instruct** / JSON `segments_override` | Apache 2.0 | Matches target clause duration and syllable budget per pause-delimited segment |
| **4. Zero-Accent-Bleed Voice** | `voice.py` | **Qwen3-TTS-VoiceDesign** (5s native bootstrap) -> **Seed-VC** -> **Qwen3-TTS-Base ICL** | Apache 2.0 | Eliminates source-language accent bleed; caches target-language speaker prompt; supports `native_chatterboxvc` (MIT, Perth no-op guard) & `qwen3_direct_icl`; trims TTS silence, clamps `atempo` to `[0.88, 1.15]`, normalizes to `-16 LUFS`, and mixes back room-tone stem |
| **5. 512x512 Lip-Sync** | `lipsync.py` | **LatentSync v1.6** (with **MuseTalk v1.5** fallback) | Apache 2.0 / MIT | Automatic `cc >= 7` FP16 fix for T4/Volta+ GPUs, `--vae_slicing`, optional face super-resolution (`none`/`codeformer`/`gpen`), and FFmpeg `-c:v copy` remux restoring **44.1 kHz stereo 192k AAC** audio |

---

## Quick Start (Local Development — No GPU Required for Mock Mode)

### 1. Backend

```bash
cd backend
cp .env.example .env
# Edit backend/.env — set DUBSYNC_MOCK_PIPELINE=true for CPU-only testing without a GPU
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run tests
pytest

# Start FastAPI server (default http://localhost:8000)
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 2. Frontend

```bash
cd frontend
cp .env.example .env
# Edit frontend/.env if your backend runs on a different host/port (VITE_API_BASE_URL)
npm install
npm run dev
```

Open `http://localhost:5173`.

---

## GPU Production Setup (Isolated Python 3.11 `uv` Environments)

On a Linux machine with an NVIDIA GPU (CUDA 12.4+, >= 16 GB VRAM recommended, e.g. T4/L4/A10/A100):

```bash
cd backend
cp .env.example .env
# Set DUBSYNC_MOCK_PIPELINE=false and configure LLM_BASE_URL / LLM_API_KEY / LLM_MODEL
VENV_ROOT=/opt/dubsync/venvs bash scripts/setup_venvs.sh
```

This creates six completely isolated Python 3.11 `uv` environments (`stems`, `asr`, `qtts`, `seedvc`, `cbvc`, `lipsync`), installs `torch==2.6.0+cu124`, `descript-audio-codec`, clones LatentSync v1.6, and automatically applies the `cc >= 7` FP16 patch for T4/Volta+ GPUs.

### CLI Usage

```bash
cd backend
python scripts/run_cli.py \
  --input /path/to/clip.mp4 \
  --output-dir ./out_job \
  --source-lang en \
  --target-lang es \
  --accent "Castilian Spanish (Spain)" \
  --voice-strategy bootstrap_seedvc_qwen3_icl \
  --lipsync-engine latentsync_v16 \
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

To enable GPU acceleration in Docker, uncomment the `deploy.resources.reservations.devices` block in `docker-compose.yml` and ensure `nvidia-container-toolkit` is installed.

---

## API Overview

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Service status, CUDA GPU availability, and isolated venv readiness |
| `GET` | `/api/config/defaults` | Supported languages, accents, models, and default pipeline options |
| `POST` | `/api/jobs` | Upload video (`file`) + JSON pipeline `options`; starts async dubbing job |
| `GET` | `/api/jobs` | List all jobs (newest first) |
| `GET` | `/api/jobs/{job_id}` | Read job status, stage telemetry, transcript/translation segments, and artifact URLs |
| `GET` | `/api/jobs/{job_id}/events` | Server-Sent Events (`text/event-stream`) live 5-stage progress stream |
| `GET` | `/api/jobs/{job_id}/artifacts/{name}` | HTTP Range-capable streaming for `source.mp4`, `vocals_stem.wav`, `bg_stem.wav`, `dubbed_audio.wav`, `final_dubbed.mp4` |
| `DELETE` | `/api/jobs/{job_id}` | Delete job metadata and its disk artifacts |

---

## License

MIT — see [LICENSE](LICENSE).
