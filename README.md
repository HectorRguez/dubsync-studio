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

Built as **one single, 100% commercial-safe stack** with zero GPL ML models, zero gated HF tokens, and zero non-commercial face-detection weights — running inside 6 isolated Python 3.11 `uv` virtual environments (or our **Zero-PyTorch C++20/CUDA/TensorRT** engine in [`cpp_engine/`](cpp_engine/README.md)) so ML dependencies never collide. See [LICENSES.md](LICENSES.md) for the complete license audit.

---

## Samples (Before → After)

All samples below were rendered end-to-end by DubSync Studio's **Zero-PyTorch C++20/CUDA/TensorRT** engine (BS-RoFormer TRT FP16 → `whisper.cpp` + WavLM-SV ORT → Gemma 4 12B `llama.cpp` with per-turn prosody/mood tags → `qwentts.cpp` multi-mood ICL → LatentSync v1.6 512×512 TRT FP16 + Apache-2.0 BlazeFace/FaceMesh). Hosted via the [`v0.1.0-samples`](https://github.com/HectorRguez/dubsync-studio/releases/tag/v0.1.0-samples) release assets:

### 1. Two-Speaker Studio Podcast (`EN → es-ES` Castilian & `EN → es-AR` Rioplatense Voseo)
*25s · 1280×720 · 2-speaker WavLM diarization + 2-pass `left → right` LatentSync lip-sync + Gemma 4 per-turn prosody & mood casting*

[![2-Speaker Studio Podcast Before vs After](assets/samples/sample1_podcast_es.jpg)](https://github.com/HectorRguez/dubsync-studio/releases/download/v0.1.0-samples/sample1_podcast_after_es_es.mp4)

- **Before (Original English):** [sample1_podcast_before_en.mp4](https://github.com/HectorRguez/dubsync-studio/releases/download/v0.1.0-samples/sample1_podcast_before_en.mp4) *(8.9 MB)*
- **After — Castilian Spanish (`es-ES`):** [sample1_podcast_after_es_es.mp4](https://github.com/HectorRguez/dubsync-studio/releases/download/v0.1.0-samples/sample1_podcast_after_es_es.mp4) *(7.0 MB)*
- **After — Argentine Rioplatense (`es-AR`, voseo):** [sample1_podcast_after_es_ar.mp4](https://github.com/HectorRguez/dubsync-studio/releases/download/v0.1.0-samples/sample1_podcast_after_es_ar.mp4) *(7.0 MB)*

### 2. Hard-Mode Music + 4 Layered SFX (`EN → es-MX` CDMX) & Close-Up Metal Braces (`EN → fr-FR`)

| Hard-Mode Music + 4 SFX (`EN → es-MX`, 20s) | Close-Up Metal Braces (`EN → fr-FR`, 9s) |
| :---: | :---: |
| [![Hard-Mode Music+SFX Before vs After](assets/samples/sample2_hardmode_es_mx.jpg)](https://github.com/HectorRguez/dubsync-studio/releases/download/v0.1.0-samples/sample2_hardmode_after_es_mx.mp4) | [![Close-Up Metal Braces Before vs After](assets/samples/sample3_braces_fr.jpg)](https://github.com/HectorRguez/dubsync-studio/releases/download/v0.1.0-samples/sample3_braces_after_fr.mp4) |
| **Before (EN):** [sample2_hardmode_before_en.mp4](https://github.com/HectorRguez/dubsync-studio/releases/download/v0.1.0-samples/sample2_hardmode_before_en.mp4) *(8.1 MB)*<br>**After (`es-MX`):** [sample2_hardmode_after_es_mx.mp4](https://github.com/HectorRguez/dubsync-studio/releases/download/v0.1.0-samples/sample2_hardmode_after_es_mx.mp4) *(7.4 MB)* | **Before (EN):** [sample3_braces_before_en.mp4](https://github.com/HectorRguez/dubsync-studio/releases/download/v0.1.0-samples/sample3_braces_before_en.mp4) *(4.7 MB)*<br>**After (`fr-FR`):** [sample3_braces_after_fr.mp4](https://github.com/HectorRguez/dubsync-studio/releases/download/v0.1.0-samples/sample3_braces_after_fr.mp4) *(3.4 MB)* |

---

## The Single Commercial-Safe 5-Stage Stack

| Stage | Module | Engine | License | Key Engineering Details |
|---|---|---|---|---|
| **1. Stem Separation** | `stems.py` | **BS-RoFormer (`ep_317`)** | **MIT** | +5.1 dB better Music+SFX preservation (18.2 dB BG / 29.3 dB Vocals SI-SNR) and 2× faster; preserves original Music+SFX/room tone cleanly |
| **2. ASR, Alignment & Multi-Face Tracking** | `asr.py` + `multispeaker.py` | **Qwen3-ASR-1.7B** + **Qwen3-ForcedAligner-0.6B** + **WavLM-SV** + **MediaPipe FaceMesh** | **Apache 2.0 / MIT** | Exact word-level timestamps & ≥0.35s pause splits; ungated `microsoft/wavlm-base-plus-sv` cosine clustering (zero HF token) + MediaPipe FaceMesh with 2× upscaled half-frame ROI for wide podcast two-shots |
| **3. Unified Multimodal Director** | `translate.py` | **`google/gemma-4-E4B-it`** (`transformers>=5.x`) | **Apache 2.0** | Ungated native Video + Audio + Text (~16.5 GB BF16): ingests 4 `[LEFT]`/`[RIGHT]` annotated keyframes + 16 kHz WAV audio + pre-segmented turns → outputs verified speaker attribution, per-speaker VoiceDesign casting, and visually grounded duration-matched translations in ONE call (optional human-in-the-loop `segments_override` JSON supported) |
| **4. Zero-Accent Per-Speaker Voice Cloning** | `voice.py` | **Qwen3-TTS-1.7B VoiceDesign** → **5s ChatterboxVC** → **Qwen3-TTS-1.7B Base (ICL)** | **Apache 2.0 / MIT** | Per-speaker 5s native anchor (guided by Gemma 4 casting + accent or user-supplied 5s `dialect_anchor_path`) → 1-time MIT ChatterboxVC timbre bridge (with `PerthImplicitWatermarker` guard) → cached Qwen3-TTS ICL + `librosa.effects.trim` VAD trim + bounded `atempo` `[0.88, 1.15]` → isolated `speaker_<slot>_dry.wav` tracks + `-16 LUFS` master mix + zero-cost speaker-labeled `.srt`/`.vtt` |
| **5. 512×512 Commercial-Safe Lip-Sync** | `lipsync.py` + `mediapipe_face_detector.py` | **LatentSync v1.6 (512×512)** + **MediaPipe FaceMesh drop-in** | **Apache 2.0 / OpenRAIL++-M** | Verified Apache-2.0 MediaPipe FaceMesh `face_detector.py` drop-in (**215 FPS**, **45.47 dB PSNR**, **0 MB VRAM**, `DUBSYNC_FACE_SLOT=auto\|left\|right` with upscaled half-frame ROI), `DeepCache`, `--vae_slicing`, `cc>=7` FP16 patch, `MPLBACKEND=Agg`. In Multi-Speaker Podcast Mode, chains **Pass 1 (`left`) → Pass 2 (`right`)** onto the same original frames before remuxing 44.1 kHz stereo 192k AAC + `mov_text` subtitles |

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

- **Regional Accents + Custom Guidance + 5s Dialect Anchor:** Choose regional accents (`Spain (Castilian Madrid)`, `Mexico (CDMX)`, `Colombia (Bogotá)`, `Argentina (Rioplatense)`, `Latin America (Neutral)`, etc.), add optional free-form delivery guidance for Gemma 4 & VoiceDesign, or upload your own ~5s native human dialect WAV clip.
- **Multi-Speaker Podcast Mode (`multi_speaker=true` / `--multi-speaker`):**
  1. `microsoft/wavlm-base-plus-sv` (MIT) clusters pause-split clauses acoustically with zero gated HF tokens.
  2. `MediaPipe FaceMesh` (Apache 2.0) tracks faces with 2× upscaled half-frame ROIs for wide podcast two-shots.
  3. `google/gemma-4-E4B-it` inspects 4 `[LEFT]`/`[RIGHT]` annotated keyframes + 16 kHz audio to verify speaker attribution, generate per-speaker VoiceDesign casting, and translate duration-matched dialogue.
  4. Stage 4 synthesizes each speaker independently from overlap-free solo reference windows and exports isolated `speaker_left_dry.wav` & `speaker_right_dry.wav` tracks plus speaker-labeled `.srt`/`.vtt` captions.
  5. Stage 5 automatically chains **Pass 1 (`DUBSYNC_FACE_SLOT=left`) → Pass 2 (`DUBSYNC_FACE_SLOT=right`)**, compositing both synced faces onto the same original frames before remuxing the 44.1 kHz stereo 192k AAC master mix.
- **Zero-Cost Subtitles (SRT + WebVTT):** Emits `subtitles_target.srt/.vtt` (Stage 4 placed timestamps) and `subtitles_source.srt/.vtt` (Stage 2 timestamps) with zero extra GPU compute, soft-muxed into MP4 as selectable `mov_text` (or optionally burned into frames via `burn_subtitles=true`).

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
