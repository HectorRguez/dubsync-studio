# DubSync Studio

**Commercial-Safe Open-Source Video Dubbing & 512×512 Lip-Sync Studio**

DubSync Studio is a production-ready, two-service web application and CLI pipeline for studio-grade AI video dubbing with **zero accent bleed**, **natural pause alignment**, **Music + SFX + room-tone preservation**, **dry-vocal-driven 512×512 diffusion lip-sync**, and **zero-cost SRT/VTT subtitles**.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg" />
    <img alt="DubSync Studio end-to-end architecture" src="assets/architecture-light.svg" width="100%" />
  </picture>
</p>

The default pipeline eliminates GPL-3.0 dependencies completely (`BS-RoFormer` MIT → `Parakeet-TDT` CC-BY-4.0 + `Qwen3-ForcedAligner` Apache 2.0 → `Qwen3-4B-Instruct` Apache 2.0 → `VoiceDesign` + `ChatterboxVC` MIT + `Qwen3-TTS-1.7B` ICL Apache 2.0 → `LatentSync v1.6` Apache 2.0 code / CreativeML Open RAIL++-M weights + MediaPipe Apache 2.0) and runs inside isolated Python 3.11 `uv` virtual environments so ML dependencies never collide. See [LICENSES.md](LICENSES.md) for the complete model & dependency license audit.

---

## Repository Layout

The repository is cleanly split into two independently configurable, buildable, and deployable services:

```text
dubsync-studio/
├── assets/               # Dual-theme dark/light architecture diagrams (SVG)
├── LICENSES.md           # Complete, transparent license matrix for every model & library
├── backend/              # FastAPI API + 5-stage isolated-venv ML pipeline + CLI + pytest suite
│   ├── app/
│   │   ├── config.py     # Pydantic settings loaded from backend/.env
│   │   ├── main.py       # REST API + SSE progress stream + HTTP Range media streaming
│   │   ├── jobs.py       # Async job orchestration & event pub/sub
│   │   └── pipeline/
│   │       ├── stems.py        # Stage 1: BS-RoFormer (ep_317, default) / Mel-Band RoFormer (ep_3005)
│   │       ├── asr.py          # Stage 2: Parakeet-TDT-0.6B-v3 + Qwen3-ASR + Qwen3-ForcedAligner
│   │       ├── translate.py    # Stage 3: Local LLM / MT translator (Qwen3-4B default, Qwen3-1.7B, HY-MT1.5-1.8B, API)
│   │       ├── voice.py        # Stage 4: 5s Native Anchor -> ChatterboxVC (MIT) -> Qwen3-TTS ICL + dry/mix mastering
│   │       ├── multispeaker.py # Multi-speaker diarization, solo ref selection & per-face ASD audio routing scaffold
│   │       ├── subtitles.py    # Zero-cost SRT/VTT subtitle generator (Stage 2 + Stage 4 timestamps)
│   │       ├── lipsync.py      # Stage 5: LatentSync v1.6 (driven by DRY dubbed vocals) + 44.1kHz full-mix remux
│   │       └── audio_utils.py  # Pause clause splitting, silence trim, bounded atempo, -16 LUFS, BG mix, subtitle mux/burn
│   ├── scripts/
│   │   ├── setup_venvs.sh      # One-command isolated Python 3.11 uv venv installer
│   │   └── run_cli.py          # Headless CLI runner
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

## The 5-Stage Pipeline (Recommended Defaults)

| Stage | Module | Default Engine | License | Key Engineering Details |
|---|---|---|---|---|
| **1. Stem Separation** | `stems.py` | **BS-RoFormer (`bs_roformer`, `ep_317`)** *(or `mel_roformer`, `ep_3005`)* | **MIT** | **+5.1 dB better Music+SFX preservation** (18.2 dB BG / 29.3 dB Vocals SI-SNR) and **2× faster** than Mel-Band RoFormer |
| **2. Pause-Aligned ASR** | `asr.py` | **Parakeet-TDT-0.6B-v3 (ONNX)** + **Qwen3-ForcedAligner-0.6B** | **CC-BY-4.0 / Apache 2.0** | Exact word timestamps; splits clauses on real pauses (`>= 0.35s`) so TTS never collapses pauses into dead air |
| **3. Duration-Aware Translation** | `translate.py` | **Qwen3-4B-Instruct (`local_qwen3_4b`)** *(or `local_qwen3_1_7b`, `local_hy_mt_1_8b`, OpenAI API, `segments_override`)* | **Apache 2.0** *(default)* | Best commercial-safe small local translator (~8.1 GB FP16); obeys duration/syllable budgets, regional dialect presets, and free-form `accent_style_prompt` |
| **4. Zero-Accent-Bleed Voice** | `voice.py` | **5s Native Anchor (`VoiceDesign` or `dialect_anchor_path`) → ChatterboxVC (MIT) → Qwen3-TTS-1.7B Base ICL** (`bootstrap_cbvc_qwen3_icl`) | **Apache 2.0 / MIT** *(Zero GPL)* | Eliminates source-language accent bleed without GPL-3.0; caches target-language speaker prompt; trims TTS silence, clamps `atempo` to `[0.88, 1.15]`, masters dry vocals (`dubbed_vocals_dry.wav`, `-16 LUFS`) and full Music+SFX mix (`dubbed_audio.wav`). Optional isolated GPL-3.0 `bootstrap_seedvc_qwen3_icl`, `native_chatterboxvc`, and `qwen3_direct_icl` remain selectable |
| **5. 512×512 Lip-Sync & Subtitles** | `lipsync.py` + `subtitles.py` | **LatentSync v1.6** *(with MuseTalk v1.5 fallback)* + zero-cost SRT/VTT | **Apache 2.0 code / Open RAIL++-M weights** | **Driven by DRY dubbed vocals (`dubbed_vocals_dry.wav`)** so drums/music/SFX never trigger lip jitter, then remuxes (`-c:v copy`) with the **full mixed audio (`dubbed_audio.wav`)** at 44.1 kHz stereo 192k AAC + selectable MP4 `mov_text` captions (or optional burn-in). Includes `cc >= 7` FP16 T4/Volta+ patch & `--vae_slicing` |

---

## Enhanced Accent Guidance & Multi-Speaker Scaffold

- **Regional Presets + Custom Delivery Prompt:** Expanded Spanish regional presets (`Spain (Castilian Madrid)`, `Mexico (CDMX)`, `Colombia (Bogotá)`, `Argentina (Rioplatense)`, `Latin America (Neutral)`) plus an optional free-form `accent_style_prompt` wired into **both** Stage 3 dialect/idiom translation and Stage 4 `VoiceDesign` instruct synthesis.
- **Custom 5s Dialect Anchor (`dialect_anchor_path`):** Supply your own ~5s native human dialect WAV clip (CLI `--dialect-anchor`, UI config drawer, or multipart `dialect_anchor` upload on `POST /api/jobs`) to bypass synthetic `VoiceDesign` and transfer the speaker's timbre onto real native human cadence via MIT `ChatterboxVC`.
- **Multi-Speaker Core Scaffold (`multispeaker.py`):** Toggle `multi_speaker=true` (`--multi-speaker`) to enable `SpeakerProfile` & `FaceTrackAssociation` models, overlap-free solo reference window selection, per-speaker dry vocal track isolation (so Speaker B never moves Speaker A's lips), and isolated hooks for `pyannote/speaker-diarization-3.1` (MIT) + `TalkNet-ASD` / `Light-ASD` (MIT).

---

## Zero-Cost Subtitles (SRT + WebVTT)

Because Stage 2 (`ASR + ForcedAligner`) and Stage 4 (`Voice` timeline placement) already yield exact `start`/`end` timestamps for every source and dubbed clause, DubSync Studio emits **four broadcast-formatted subtitle tracks with zero extra GPU compute**:

- **`subtitles_target.srt` & `subtitles_target.vtt`** — synced to the final Stage 4 placed audio timestamps (100% aligned with the dubbed audio).
- **`subtitles_source.srt` & `subtitles_source.vtt`** — synced to the original Stage 2 speech timestamps.
- **Broadcast Line Wrapping** — balanced ~42 chars/line (max 2 lines) with strict SubRip (`HH:MM:SS,mmm`) and WebVTT (`WEBVTT\n\nHH:MM:SS.mmm`) formatting.
- **Zero-Reencode MP4 Soft-Mux (Default)** — `remux_high_quality_audio` soft-muxes `subtitles_target.srt` into `final_dubbed.mp4` as a selectable `mov_text` subtitle stream (`-c:v copy -c:a aac -b:a 192k -c:s mov_text -metadata:s:s:0 language=<iso>`) without re-encoding video frames.
- **Optional Burn-in Captions** — enable `burn_subtitles=true` (UI toggle or `--burn-subtitles`) to hardcode styled captions cleanly via FFmpeg's `subtitles=` filter.
- **Live Player Integration** — `ComparisonPlayer` attaches `subtitles_target.vtt` directly as an HTML5 `<track kind="subtitles" default />` with an inline **CC toggle** plus one-click downloads for Target `.srt`, Target `.vtt`, and Source `.srt`.

---

## Small Local Translation Models

Stage 3 defaults to commercial-safe local models that run fast on a single 12–16 GB GPU (no external API keys required):

| Preset ID | Model / Backend | Params | Est. VRAM (FP16) | License | Notes |
|---|---|---|---|---|---|
| `local_qwen3_4b` *(default)* | `Qwen/Qwen3-4B-Instruct-2507` | 4B | ~8.1 GB | **Apache 2.0** | Best commercial-safe small local translator with strong regional dialect & duration adherence |
| `local_qwen3_1_7b` | `Qwen/Qwen3-1.7B` | 1.7B | ~3.5 GB | **Apache 2.0** | Ultra-lightweight option running with `enable_thinking=False` for tight VRAM |
| `local_hy_mt_1_8b` | `tencent/HY-MT1.5-1.8B` | 1.8B | ~3.8 GB | **Tencent HY Community License** | Dedicated 1.8B MT specialist *(non-Apache/MIT community license)* |
| `openai_compatible` | Any OpenAI-compatible HTTP API | Remote | 0 GB local | External API | Configured via `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` in `backend/.env` |
| `segments_override` | Deterministic JSON override | N/A | 0 GB local | **MIT** | Uses exact pre-timed `segments_override` JSON without running an LLM |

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
pytest -v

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
# Set DUBSYNC_MOCK_PIPELINE=false
VENV_ROOT=/opt/dubsync/venvs bash scripts/setup_venvs.sh
```

This creates six completely isolated Python 3.11 `uv` environments (`stems`, `asr`, `qtts`, `seedvc`, `cbvc`, `lipsync`), installs `torch==2.6.0+cu124`, clones LatentSync v1.6, and automatically applies the `cc >= 7` FP16 patch for T4/Volta+ GPUs.

### CLI Usage

```bash
cd backend
python scripts/run_cli.py \
  --input /path/to/clip.mp4 \
  --output-dir ./out_job \
  --source-lang en \
  --target-lang es \
  --accent "Spain (Castilian Madrid)" \
  --accent-style-prompt "Warm Madrid broadcaster, natural Castilian idioms, relaxed conversational pace" \
  --stem-model bs_roformer \
  --translator local_qwen3_4b \
  --voice-strategy bootstrap_cbvc_qwen3_icl \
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
| `POST` | `/api/jobs` | Upload video (`file`), optional `dialect_anchor` WAV, and JSON pipeline `options`; starts async dubbing job |
| `GET` | `/api/jobs` | List all jobs (newest first) |
| `GET` | `/api/jobs/{job_id}` | Read job status, stage telemetry, transcript/translation segments, and artifact URLs |
| `GET` | `/api/jobs/{job_id}/events` | Server-Sent Events (`text/event-stream`) live 5-stage progress stream |
| `GET` | `/api/jobs/{job_id}/artifacts/{name}` | HTTP Range-capable streaming for `source.mp4`, `vocals_stem.wav`, `bg_stem.wav`, `dubbed_vocals_dry.wav`, `dubbed_audio.wav`, `final_dubbed.mp4`, `subtitles_target.srt`, `subtitles_target.vtt`, `subtitles_source.srt`, `subtitles_source.vtt` |
| `DELETE` | `/api/jobs/{job_id}` | Delete job metadata and its disk artifacts |

---

## License

DubSync Studio source code is licensed under **MIT** — see [LICENSE](LICENSE).
For the full, transparent breakdown of every ML model, weight file, and optional component license (including Open RAIL++-M, InsightFace non-commercial warnings, optional isolated GPL-3.0 Seed-VC, and Tencent HY Community License), see [LICENSES.md](LICENSES.md).
