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

## The Single 4-Stage Serverless Production Stack (GCP Cloud Run L4 — Zero PyTorch)

| Stage | Engine | License | Runtime / Hardware | Engineering Highlights |
|---|---|---|---|---|
| **1. 2-Pass Audio Separation** | **C++20/CUDA `dubsync_stems`** (`BS-RoFormer ep_317` → `Mel-Band RoFormer Crowd` ONNX CUDA EP) | **MIT / MIT** | Cloud Run L4 GPU (`23.6s` live, zero PyTorch) | Pass 1 preserves **18.23 dB SI-SNR** stereo Music+SFX; Pass 2 rescues live crowd/venue ambience from Pass-1 vocals with **0.00 dB Music+SFX loss** and **zero foreground speech bleed** (`<1e-6` RoPE-fixed ONNX parity). Conditional 2.0s broadcast ambience leveler eliminates handheld-mic AGC pumping while leaving studio podcasts and music tracks untouched. |
| **2. Unified Video+Audio Director** | **`gemini-4-hydrogen`** (Google Cloud Vertex AI) | Google Cloud Vertex AI | **0 MB local GPU VRAM** (`16.8s` live) | Ingests a compact 480p proxy MP4 in **1 API call**: chronological ASR split on natural pauses (`>= 0.30s`), visual+audio `[LEFT]`/`[RIGHT]` speaker attribution, per-speaker Voice Design casting, `energy_offset_db`, and syllable-matched idiomatic translation. Optionally pauses for interactive Director Plan editing in the UI. |
| **3. Native Voice Design & Mastering** | **`gemini-3.8-flash-lite-tts`** (`VOICE_TYPE_PROMPTED`, Vertex AI) | Google Cloud Vertex AI | **0 MB local GPU VRAM** (`56.8s` live) | Creates 1 locked prompted voice per speaker from Stage 2 casting (auto-deleted in `finally:`), trims silence, applies bidirectional bounded `atempo` (`0.88x–1.18x`) + non-overlap placement, emits isolated `speaker_left_dry.wav` / `speaker_right_dry.wav` tracks, mixes Stage 1's surgical BG stem at broadcast loudness, and outputs 4 zero-cost `.srt`/`.vtt` files. |
| **4. Visual Dubbing & Master Remux** | **C++20/GGML CUDA `dubsync_tbdub`** (Alibaba **`TBDub V1.1` 2-Step Student** Q8_0 GGUF + `Wan2.2_VAE` F16 + `HuBERT-large` + YuNet + 478-pt FaceLandmarker) | **Apache 2.0 / MIT** | Cloud Run L4 GPU (**100% GPU-resident, 0 MB CPU offload**, zero PyTorch) | Pre-converted **9.68 GiB** weights mounted directly via **Cloud Run native GCS FUSE** (`/mnt/gcs/models/v3`, **`1.28s`** worker startup). Pure ONNX Runtime YuNet 640×640 + 478-pt landmarks + Savitzky-Golay stabilization, `TBDubDiT-5B` Q8_0 GGUF (`~37s`/77-frame clip), 2×2 spatial + 1-frame stateful temporal `Wan2.2_VAE` decode, OpenMP CIE LAB color match + 6-frame cosine crossfade + 44.1 kHz stereo AAC + `mov_text`/burned subtitles. |

---

## Serverless Google Cloud & Firebase Architecture

DubSync Studio deploys as a **100% scale-to-zero serverless stack** on Google Cloud + Firebase (zero idle GPU billing):

- **Private Web UI (Firebase Hosting + Firebase Auth + TanStack Query):** React + Vite + TypeScript studio UI served over Firebase Hosting with `/api/**` rewritten directly to Cloud Run. Protected by Firebase Auth Email/Password + backend email allowlist (`DUBSYNC_ALLOWED_EMAILS`) + locked `firestore.rules`. TanStack Query drives authenticated job lists, live progress polling, direct browser-to-GCS V4 signed uploads, Director Plan editing (`PATCH /api/jobs/{id}/plan`), and per-stage re-runs (`POST /api/jobs/{id}/run`).
- **Control Plane (`dubsync-web`, Cloud Run Service):** Scale-to-zero CPU FastAPI service managing Firebase ID token verification, Firestore job state, keyless IAM `signBlob` GCS V4 signed URLs (uploads & streaming playback), and Cloud Run Job dispatches.
- **GPU Execution Plane (`dubsync-worker-l4`, Cloud Run NVIDIA L4 Job):** Scale-to-zero Cloud Run Job (`--gpu=1 --gpu-type=nvidia-l4 --no-gpu-zonal-redundancy --cpu=8 --memory=32Gi`) containing both compiled zero-PyTorch C++20/CUDA binaries (`dubsync_stems` & `dubsync_tbdub`) and a read-only **GCS FUSE** mount (`/mnt/gcs/models/v3`) for near-instant cold starts.

---

## Repository Layout

```text
dubsync-studio/
├── assets/                          # Dual-theme dark/light 4-stage architecture diagrams (SVG)
├── LICENSES.md                      # Commercial-safe model & C++20/CUDA runtime license audit
├── firebase.json / .firebaserc      # Firebase Hosting (/api/** -> Cloud Run) & Firestore rules
├── firestore.rules                  # Locked-down per-user Firestore access rules
├── cpp_engines/                     # Zero-PyTorch native C++20/CUDA inference engines
│   ├── common/                      # Shared WAV/JSON helpers & CMake utilities
│   ├── stems/                       # Stage 1: dubsync_stems (ONNX Runtime CUDA EP + FFTW3 + ambience leveler)
│   ├── tbdub/                       # Stage 4: dubsync_tbdub (GGML CUDA sm_89 + Wan2.2_VAE + ORT YuNet/478/HuBERT)
│   └── tools/                       # One-time offline ONNX & Q8_0 GGUF model exporters
├── deploy/                          # Serverless GCP deployment & container Dockerfiles
│   ├── Dockerfile.engines           # Multi-stage CUDA 12.6 + stable-diffusion.cpp + C++20 engines builder
│   ├── Dockerfile.worker            # Zero-PyTorch Cloud Run L4 GPU worker image
│   ├── Dockerfile.web               # Scale-to-zero Cloud Run FastAPI control-plane image
│   └── cloudbuild.*.yaml            # Cloud Build specs for the engines, worker-l4 and web images
├── .github/workflows/deploy.yml     # Auto-deploy to production on every push to main
├── backend/                         # FastAPI API + 4-stage pipeline + Cloud Run worker + pytest suite
│   ├── app/
│   │   ├── config.py                # Pydantic settings (local & GCP serverless modes)
│   │   ├── schemas.py               # 4-stage schemas, stage control & Director Plan patch models
│   │   ├── main.py                  # REST API + Firebase Auth + GCS V4 signed uploads + SSE
│   │   ├── jobs.py                  # Local async orchestrator + GCP Firestore/Cloud Run dispatcher
│   │   ├── worker.py                # Cloud Run L4 GPU Job entrypoint (GCS FUSE fast-path)
│   │   ├── gcp/                     # Firebase Auth verifier, Firestore store, GCS V4 signer, Cloud Run dispatcher
│   │   └── pipeline/
│   │       ├── stems.py             # Stage 1: dubsync_stems C++20/CUDA wrapper (+ Python fallback)
│   │       ├── vertex_auth.py       # Zero-config GCP metadata/ADC/gcloud token helper + transient retry
│   │       ├── director.py          # Stage 2: Vertex AI Gemini 4 Hydrogen native video+audio director
│   │       ├── voice.py             # Stage 3: Vertex AI Gemini 3.8 Flash-Lite TTS + cleanup + -16 LUFS mix
│   │       ├── lipsync.py           # Stage 4: dubsync_tbdub C++20/GGML CUDA wrapper + 44.1 kHz AAC remux
│   │       ├── multispeaker.py      # Speaker profiles, active-span merging & isolated dry tracks
│   │       ├── subtitles.py         # Zero-cost speaker-labeled SRT/VTT subtitle generator
│   │       └── audio_utils.py       # Silence trim, bidirectional atempo [0.88x-1.18x], -16 LUFS mix, remux
│   ├── scripts/
│   │   ├── setup_venvs.sh           # Optional local VM Python 3.11 uv installer
│   │   └── run_cli.py               # Headless CLI runner
│   └── tests/                       # Unit, API, serverless GCP mock, subtitle & hygiene pytest suite
└── frontend/                        # React + Vite + TypeScript + TanStack Query + Firebase Auth UI
    └── src/
        ├── firebase.ts              # Runtime Firebase Auth initialization from /api/auth/config
        ├── api.ts                   # Authenticated API client + direct GCS V4 upload
        └── components/              # AuthGate, UploadCard, DirectorPlanEditor, ProgressStepper, ComparisonPlayer, JobHistoryPanel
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

## Deploying (automatic on push to `main`)

Every push to `main` runs [`.github/workflows/deploy.yml`](.github/workflows/deploy.yml):

1. **Test:** backend `pytest` and the frontend type-check + build. Nothing deploys if either fails.
2. **Build:** the `web` and `worker-l4` images on Cloud Build. The `engines` image (about 30 minutes) is rebuilt only when `cpp_engines/` or its Dockerfile changed.
3. **Release:** `dubsync-web` (Cloud Run service) and `dubsync-worker-l4` (Cloud Run job) are moved to the new image digests, then the site and `firestore.rules` go to Firebase Hosting.

GitHub signs in to Google Cloud without a stored key (Workload Identity Federation). The `github` identity pool only accepts this repository's `main` branch and maps it to the `dubsync-deployer` service account. Pushes that touch only Markdown or `assets/` are skipped. A deploy can also be started by hand from the Actions tab ("Run workflow"), with an option to force an engines rebuild. Model weights are not part of a deploy; they stay on the GCS FUSE mount.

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
| `GET` | `/api/health` | Service status, backend mode (`local` vs `gcp`), CUDA GPU & C++ engine readiness |
| `GET` | `/api/auth/config` | Public Firebase Web App config and auth requirement status |
| `GET` | `/api/auth/me` | Verify Firebase ID token + allowlist membership |
| `GET` | `/api/config/defaults` | Supported languages, regional accents, 4-stage stack info, and default options |
| `POST` | `/api/uploads/sign` | Mint keyless IAM `signBlob` V4 GCS PUT upload URL for direct browser-to-GCS uploads |
| `POST` | `/api/jobs` | Create job from direct multipart upload (`local`) or signed `source_gcs_object` (`gcp`), with optional `stop_after_stage` |
| `GET` | `/api/jobs` | List jobs owned by the authenticated user (newest first) |
| `GET` | `/api/jobs/{job_id}` | Read job status, 4-stage telemetry, speaker-attributed clauses, voice casting, and signed `artifact_urls` |
| `PATCH` | `/api/jobs/{job_id}/plan` | Edit Stage 2 Director transcripts, translations, timestamps, energy offsets, and voice casting before resuming |
| `POST` | `/api/jobs/{job_id}/run` | Resume or re-run any job from a chosen `start_from_stage` (`stems`/`director`/`voice`/`lipsync`) with optional `stop_after_stage` |
| `GET` | `/api/jobs/{job_id}/events` | Server-Sent Events (`text/event-stream`) live 4-stage progress stream |
| `GET` | `/api/jobs/{job_id}/artifacts/{name}` | Signed GCS redirect or HTTP Range streaming for all 12 artifacts (`source.mp4`, stems, isolated speaker dry tracks, `dubbed_audio.wav`, `final_dubbed.mp4`, and `.srt`/`.vtt` subtitles) |
| `DELETE` | `/api/jobs/{job_id}` | Delete job metadata and all associated GCS/disk artifacts |

---

## License

DubSync Studio source code is licensed under **MIT** — see [LICENSE](LICENSE).
For the full license audit of every pretrained model and service in the stack, see [LICENSES.md](LICENSES.md).
