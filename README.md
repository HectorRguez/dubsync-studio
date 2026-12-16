# DubSync Studio

**[Live Multi-Language Showcase (Hugging Face Space) →](https://huggingface.co/spaces/HectorRguez/dubsync-studio)** — click between **Original**, **Spanish**, and **French** (or **Original ES**, **English**, and **French**) **while any video keeps playing** across 5 legally clear clips, including two ~2-minute multi-speaker U.S. government press briefings.

Commercial AI video dubbing APIs charge $1.50–$5.20/min once visual lip-sync is enabled, and zero-shot cross-lingual voice cloning routinely bleeds source-language accents into the dubbed target language. Open-source stacks avoid the API bill, but usually fail on moving cameras, silent bystanders next to the speaker, press-room noise/laughter, camera-cut lip lag, and multi-speaker identity swaps.

DubSync Studio is a **100% open-weight, zero-Google-Cloud** end-to-end video dubbing and visual lip-sync pipeline built around **one universal 5-step DAG** (`Whisper-large-v3-turbo` + `SpeechBrain ECAPA/Light-ASD` → `Qwen/Qwen4-35B-A3B-FP8` + MIT `syllables.py` → `Fish Audio Drama 3` + `OpenVoice v2` → `TBDub V1.1 Teacher`). It runs cleanly on **one single NVIDIA GPU** (local workstation, single rented GPU VM, or Google Colab Pro via [`deploy/colab_dev_worker.py`](deploy/colab_dev_worker.py) with automatic stage-by-stage VRAM swapping) or on **cost-capped scale-to-zero Modal H100 workers** (`max_containers=1`, `scaledown_window=60s`).

Across legally clear CC-BY and U.S. Government Public Domain clips — including multi-speaker 2-minute press briefings (*White House Press Briefing* and *NASA Artemis II Post-Launch News Conference*) — warm steady-state open-weight runs deliver frame-exact BT.709 dubbed video with **12-step TBDub V1.1 Teacher lip-sync**, **44.1 kHz expressive voice cloning**, and **original-vocal 10 Hz envelope loudness matching** at **`$0.31–$0.46/min` active GPU compute** (**`$0.310/min`** on the 2m 18s 4-speaker White House briefing — **4.8× lower** than HeyGen Precision `$1.50/min` and **16.8× lower** than ElevenLabs + Sync Labs `$5.20/min`, or **$0 API cost** on your own single GPU).

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/cost-breakdown-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/cost-breakdown-light.svg" />
    <img alt="All-in cost per minute of lip-synced dubbed video: ElevenLabs v2 plus Sync Labs v2 $5.20/min (off scale); HeyGen Video Translate Precision API $1.50/min; DubSync Studio warm 30s clips and 2-minute US government briefings at $0.31 to $0.46/min active GPU compute on Modal H100 (or $0 API spend on a single local/Colab GPU)." src="assets/cost-breakdown-light.svg" width="100%" />
  </picture>
</p>

<sub>Published API pricing for commercial platforms vs. measured DubSync Studio warm active GPU compute (`Whisper-large-v3-turbo` + `Qwen4-35B-A3B-FP8` + `OpenVoice v2` + `Fish Audio Drama 3` + 10 Hz original-vocal envelope loudness matching + 12-step `TBDub V1.1 Teacher`). Zero proprietary LLM or TTS API bills.</sub>

## Contents

- [1. Architecture (100% Open-Weight, Single-GPU Ready)](#1-architecture-100-open-weight-single-gpu-ready)
- [2. ASD-first & Qwen4 vision-anchored shot routing](#2-asd-first--qwen4-vision-anchored-shot-routing)
- [3. Setup B open-weight voice cloning & Qwen4-directed acting](#3-setup-b-open-weight-voice-cloning--qwen4-directed-acting)
- [4. TBDub V1.1 Teacher (12-step), streaming VAE, and real-frame pre-roll](#4-tbdub-v11-teacher-12-step-streaming-vae-and-real-frame-pre-roll)
- [5. Benchmarks & licensing](#5-benchmarks--licensing)
- [Quickstart (Single GPU or Modal)](#quickstart) · [Samples](#samples)

## 1. Architecture (100% Open-Weight, Single-GPU Ready)

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg" />
    <img alt="DubSync Studio universal 5-step open-weight pipeline: Prepare (3-pass RoFormer plus Resemble-Enhance denoiser, 25 fps GPU RetinaFace-R34, OC-SORT, Light-ASD, Whisper-large-v3-turbo ASR, and audio-visual SpeechBrain ECAPA + F0 Cannot-Link diarization) feeds Direct (Qwen4-35B-A3B-FP8 Apache 2.0 plus MIT syllables.py verify-and-repair) and ASD-First Routing plus Qwen4 Vision tiebreak (executed back-to-back while Qwen4 is hot in single-GPU mode); then Voice (stock Fish Drama 3 target-language anchor adapted by OpenVoice v2 MIT with YIN F0 pitch guard into Fish Audio Drama 3 44.1 kHz target-to-target cloning, 10 Hz vocal-envelope loudness matching, and -16 LUFS mastering); finally Render runs TBDub V1.1 Teacher 12-step FP8+Sage with Active-RMS HuBERT, 1.26x mouth-centered framing, 5-frame real-frame pre-roll, and V3_CRISP and remuxes a frame-exact BT.709 MP4 with 192k AAC and mov_text subtitles." src="assets/architecture-light.svg" width="100%" />
  </picture>
</p>

Every video — whether 28 seconds or 20 minutes, single host or 5-speaker press briefing, web UI or CLI, **1 local GPU** or scale-to-zero Modal — executes the same five stages in [`backend/app/pipeline/runner.py`](backend/app/pipeline/runner.py). In default **`single_gpu_mode=True`**, Stage 4 Vision Tiebreak runs immediately after Stage 2 while `Qwen4` is already hot in VRAM so a single GPU never thrashes models back and forth:

1. **Prepare (`3-Pass Stems + 25 fps Vision/ASD + Clean-Vocal ASR/Diarization`):** Runs a 3-pass MIT audio cascade (`BS-RoFormer ep_317` → `Mel-Band RoFormer Crowd` → `Resemble-Enhance Denoise`), extracts a **10 Hz (`100 ms`) clean-vocal RMS envelope** for Stage 3 loudness matching, normalizes video to 25 fps BT.709, runs 25 fps GPU `RetinaFace-R34` + `OC-SORT` + `Light-ASD` (all MIT) directly on Pass-3 denoised vocals, and extracts word-timestamped clauses via **`Whisper-large-v3-turbo`** + audio-visual **`SpeechBrain ECAPA`** diarization with a **`55 Hz` YIN F0 cross-gender Cannot-Link guardrail** and CPU acoustic prosody.
2. **Direct (`Qwen/Qwen4-35B-A3B-FP8` Apache 2.0 + MIT [`syllables.py`](backend/app/pipeline/syllables.py)):** Ingests 1 fps sampled frames + grounded Whisper/ECAPA/prosody stats and emits `speaker_casting`, `speaker_visuals`, syllable-budgeted `segments`, plain-language `delivery_style` stage directions, and inline/scoped vocal cues (`<laugh>`, `<chuckle>`, `<sigh>`, `<gasp>`, `<breath>`, `<short pause>`, `<whisper>...</whisper>`, `<emphasis>...</emphasis>`). A zero-dependency MIT deterministic spoken-syllable verifier (`syllables.py`) checks every clause and triggers batched parallel Qwen4 surgical repairs (`<= 3` clauses/call), crushing budget error from `26.8% → 6.6%` with zero proprietary LLM API calls.
3. **Route (`shot_router.py` + `Light-ASD` + `Qwen4` Vision Tiebreak):** In `single_gpu_mode=True`, runs immediately after Stage 2 while Qwen4 is hot in VRAM (zero reload); in multi-GPU mode, overlaps with Stage 3. `Light-ASD` resolves clear speaking shots at `$0` Vision cost; only genuinely ambiguous multi-face shots render a hi-res `640×360` bold-`T#` contact sheet resolved by Qwen4 Vision (`9/9 = 100%` exact match on the White House briefing benchmark, `~$0.0027`), emitting `union(raw, placed)` spans clipped strictly to `obs_range`.
4. **Voice (`Stock Fish Drama 3 Anchors → OpenVoice v2 → Fish Audio Drama 3`, 44.1 kHz):**
   - **Step 3a (Zero-GCP Target-Language Base Anchor):** Zero-ref Fish Audio Drama 3 generates 1 clean native target-language base anchor per speaker, verified against the speaker's target gender via pure-NumPy **YIN (CMND) F0** (`_median_f0_hz`).
   - **Step 3b (Timbre Adaptation + YIN F0 Pitch Guard):** `OpenVoice v2` (MIT, 131 MB, `tau=0.30`) adapts each target-language anchor to the original speaker's Stage 1 denoised voice (`0.4–0.8 s`), guarded by a YIN F0 pitch-shift sanity check that rejects shout-induced gender flips (`> +55 Hz` across the gender boundary).
   - **Step 3c (Same-Language Expressive Synthesis):** `Fish Audio Drama 3` (`44.1 kHz` via `vllm-omni`) synthesizes all dialogue batches (plus optional 1-pass closed-loop Qwen4 duration rewrites) via **same-language cloning** (`ES→ES`, `FR→FR`, `EN→EN`) at **`7–12.8× real-time`** (`0.078–0.136 RTF`), acting out Qwen4's `[delivery_style]` and vocal/scoped tags with **zero cross-lingual accent bleed**.
   - **Original-Vocal 10 Hz Envelope Loudness Matching & Broadcast Mix:** Matches each dubbed clip's 75th-percentile active RMS against the original Pass-3 vocal 10 Hz RMS envelope over its exact `[start_s, end_s]` window (clamped `[-12, +10] dB` with `0.85×` downward damping and `-1.0 dBFS` peak protection), sums matched vocals + `bg_stem.wav` at `0.0 dB` to preserve the original vocal-to-background ratio, and applies one gentle master EBU R128 pass (`-16.0 LUFS`, `alimiter=0.95`). Exports isolated `speaker_<speaker_id>_dry.wav` tracks for HuBERT and writes four clean `.srt`/`.vtt` files (all vocal tags stripped).
5. **Render (`TBDub V1.1` Teacher 12-Step, FP8+SageAttention):** Runs Alibaba **`TBDub V1.1` Teacher (12-step)** (`audio_cfg=5.0, ref_cfg=2.5`) in `fast_fp8_sage_compile` mode (`41.9–46.5 dB` mouth-ROI PSNR vs. BF16) with Active-RMS HuBERT, `1.26×` mouth-centered framing, 5-frame real-frame camera-cut pre-roll, chunked causal `Wan2.2_VAE`, and `V3_CRISP` GPU compositing, then remuxes lossless 192k AAC + soft `mov_text` subtitles.

## 2. ASD-first & Qwen4 vision-anchored shot routing

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/routing-before-after-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/routing-before-after-light.svg" />
    <img alt="Shot routing before and after. Before: greedy centroid tracking, spatial seat_x heuristics, midpoint keyframes, and reactive gate override patches caused crossing hijacks and cutaway misfires. After: 25 fps GPU RetinaFace-R34 plus OC-SORT tracking, Light-ASD audiovisual scoring on Pass-3 Resemble-Enhance denoised vocals, ASD-first routing with Qwen4 Vision contact-sheet tiebreak only for ambiguous shots, and union(raw, placed) render spans clipped to obs_range." src="assets/routing-before-after-light.svg" width="100%" />
  </picture>
</p>

- **25 fps GPU `RetinaFace-R34` + `OC-SORT` + `Light-ASD` (`deploy/modal_worker.py`):** Full 25 fps GPU face detection, observation-centric tracking, and audiovisual active-speaker scoring directly against Pass-3 Resemble-Enhance denoised vocals. Across short clips (*Tears of Steel*, *NASA Mars Report*, *NASA ISS Live Chat*), Light-ASD resolves clear speaking shots directly at `$0.00` Vision cost.
- **Unbiased hi-res Qwen4 Vision tiebreak (`shot_router.py` + `qwen4_director.py`):** On dense multi-speaker scenes with silent people standing next to the active speaker (e.g., 3 officials at the White House podium or 5 seated NASA directors behind desk mics), only ambiguous shots render an unbiased `640×360`-per-panel bold-`T#` max-separation contact sheet mapped by `Qwen4-35B-A3B` (`9/9` exact match, `~$0.0027`, `1.8 s`).
- **Strict `obs_range` & `union(raw, placed)` spans:** Render spans clip strictly to each track's observed frames and cover the union of original source speech and placed dubbed audio so shorter translations close the speaker's mouth cleanly without stray source lip motion.

<p>
  <img alt="Unbiased 4-column contact sheet for Tears of Steel (28 s, CC-BY 3.0 Blender Foundation) showing raw T0/T1/T2 bounding boxes and neutral Speaking headers across candidate shots." src="assets/contact-sheet-tears-of-steel.jpg" width="100%" />
</p>

## 3. Setup B open-weight voice cloning & Qwen4-directed acting

Standard zero-shot cross-lingual TTS (cloning an English speaker's WAV directly into Spanish or French) bleeds English phonology into the dubbed audio. DubSync Studio's open-weight Setup B eliminates cross-lingual accent bleed with zero proprietary TTS APIs:

1. **Zero-ref native base anchor + `OpenVoice v2` (MIT):** Stock Fish Audio Drama 3 generates one clean, YIN-F0 gender-verified target-language anchor sentence per speaker; `OpenVoice v2` (`tau=0.30`) transfers the original speaker's Stage 1 denoised timbre onto that native anchor (`0.43–0.74 s`), guarded by a YIN F0 pitch sanity check against shout-induced gender flips.
2. **Same-language expressive cloning (`Fish Audio Drama 3`, 44.1 kHz):** Because the anchor is *already* spoken in native target Spanish/French/English with the original speaker's timbre, Fish Audio Drama 3 clones **same-language (`ES→ES`, `FR→FR`, `EN→EN`)** at **`7–12.8× real-time` (`0.08–0.14 RTF`)** with zero cross-lingual accent bleed and studio 44.1 kHz clarity.
3. **Qwen4-directed emotional acting & paralinguistics (`qwen4_director.py` → `modal_worker.py`):** Stage 2 `Qwen4-35B-A3B` emits per-segment `delivery_style` stage directions (e.g., `[Intense, hyped-up shouting]`, `[Warm, welcoming broadcast host]`, `[Calm, focused tactical report]`) plus inline/scoped cues (`<laugh>`, `<chuckle>`, `<sigh>`, `<gasp>`, `<breath>`, `<short pause>`, `<whisper>...</whisper>`, `<emphasis>...</emphasis>`), translated cleanly into Fish Audio Drama 3's native control syntax while stripping tags cleanly for subtitles and `ref_text`.
4. **MIT `syllables.py` verification + original-vocal envelope loudness matching:** Deterministic spoken-syllable accounting (`syllables.py`, zero external dependencies) verifies every line before synthesis and triggers surgical Qwen4 rewrites for out-of-band clauses, followed by optional 1-pass closed-loop timing feedback after TTS. A C-speed PCM16 mixer matches each clip's 75th-percentile active RMS against the original Pass-3 clean-vocal 10 Hz envelope, sums vocals + preserved RoFormer Music+SFX+Crowd at `0.0 dB` to retain the original vocal-to-background ratio, and applies one master `-16.0 LUFS` EBU R128 pass.

## 4. TBDub V1.1 Teacher (12-step), streaming VAE, and real-frame pre-roll

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/render-pipeline-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/render-pipeline-light.svg" />
    <img alt="Camera-cut real-frame pre-roll and 77-frame clip latency on H100. Feeding 5 frames (200 ms) of real preceding frames and lossless 16 kHz mono FLAC Active-RMS HuBERT audio before frame f0 eliminates frozen ref[0] lip lag at mid-speech camera cuts. Keeping Wan2.2_VAE streaming decode at chunk_t=12 (1.61 GiB) avoids cuDNN's 2 GiB INT32 64-bit Conv3d cliff (37.0 s at chunk_t=16 vs 1.06 s at chunk_t=12), bringing steady TBDub V1.1 Teacher 12-step per-clip inference to 7.90 s FastDiT plus 1.06 s VAE plus 0.15 s V3_CRISP (9.11 s/clip)." src="assets/render-pipeline-light.svg" width="100%" />
  </picture>
</p>

- **12-step `TBDub V1.1` Teacher (`fast_fp8_sage_compile`):** Full 12-step Teacher (`audio_cfg=5.0, ref_cfg=2.5`) with precomputed null text K/V, FP8 + SageAttention (self-attention only) + `torch.compile`, reaching **`7.90 s` steady DiT per 77-frame clip** on H100 (`41.9–46.5 dB` mouth-ROI PSNR vs. BF16 eager).
- **cuDNN INT32 VAE cliff fix:** Streaming `Wan2.2_VAE` decode at `chunk_t <= 12` (`1.61 GiB`) stays under cuDNN 9's 2 GiB INT32 stride bound (`1.06 s/clip` vs. `37.0 s/clip` 64-bit Conv3d fallback), bringing steady total clip time to **`9.11 s / 77-frame clip`**.
- **5-frame (`200 ms`) real-frame pre-roll & Active-RMS HuBERT:** Feeds real preceding frames + Active-RMS normalized lossless 16 kHz mono FLAC audio before mid-speech camera cuts so lip co-articulation starts cleanly on frame `f0` (`0.0`-frame A/V sync offset).
- **`1.26×` mouth-centered framing + `V3_CRISP` GPU compositing:** Tighter mouth-centered square crops maximize effective lip/teeth resolution, paired with local OKLab illumination matching (excluding moving mouth pixels so beards, glasses, and gooseneck mics stay clean) and 2-band frequency blending before BT.709 `libx264` + 192k AAC + `mov_text` remuxing.

## 5. Benchmarks & licensing

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/multilang-benchmarks-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/multilang-benchmarks-light.svg" />
    <img alt="Measured Setup B all-in cost per minute across 5 legally clear showcase clips (EN/ES/FR): Tears of Steel, White House Press Briefing (2m 18s, 4 speakers, $0.310/min on the open-weight Qwen4 + Fish Drama 3 stack), NASA Artemis II Briefing (2m 07s, 5 speakers), NASA Mars Report, and NASA ISS Live Chat (ES to EN/FR)." src="assets/multilang-benchmarks-light.svg" width="100%" />
  </picture>
</p>

<sub>Measured active GPU compute across the 5 showcase clips (12-step TBDub Teacher + 44.1 kHz Fish Audio Drama 3 + 10 Hz vocal-envelope loudness matching). Replacing proprietary APIs with `Whisper-large-v3-turbo` + `Qwen4-35B-A3B-FP8` + stock Fish Drama 3 anchors dropped the 2m 18s White House Press Briefing Director cost by **4×** (`$0.075` vs. `$0.303`) and Stage 4 Vision cost by **3.6×** (`$0.0027` vs. `$0.0093`), reaching **`$0.310/min`** active GPU compute with **$0 Google Cloud spend** — or **$0 total cloud cost** on a single local/Colab GPU.</sub>

All core pipeline models are **MIT** (`BS-RoFormer`, `Mel-Band RoFormer Crowd`, `Resemble-Enhance`, `Whisper-large-v3-turbo`, `RetinaFace-R34`, `OC-SORT`, `Light-ASD`, `OpenVoice v2`, `HuBERT-large`, `syllables.py`) or **Apache 2.0** (`Qwen/Qwen4-35B-A3B-FP8`, `SpeechBrain ECAPA`, `TBDub V1.1`, `Wan2.2_VAE`, `vLLM / vLLM-Omni`), plus `fishaudio/drama-3` under the **Fish Audio Community License v1.0** (free for research, non-commercial, and commercial use `< $500K`/yr revenue). Zero proprietary LLM/TTS APIs or GPL ML libraries. See [LICENSES.md](LICENSES.md) for the complete inventory.

## Quickstart

### 1. Option A — Single-GPU Local / VM / Google Colab Pro ($0 Modal, $0 GCP)

Run the entire 5-stage open-weight pipeline on **one NVIDIA GPU** (recommended: 80–96 GB H100/A100/G4 with FP8 Qwen4, or 40–48 GB GPU with Q4 Qwen4). `deploy/colab_dev_worker.py` automatically unloads each stage from VRAM before loading the next:

```bash
# Start the unified single-GPU worker (supports isolated venv binaries for vLLM + vLLM-Omni)
python deploy/colab_dev_worker.py \
  --models-dir /opt/dubsync/models \
  --qwen4-vllm-bin /opt/dubsync/venvs/qwen4/bin/vllm \
  --drama3-vllm-bin /opt/dubsync/venvs/drama3/bin/vllm \
  --port 8000
```

### 1. Option B — Cost-Capped Scale-to-Zero Modal H100 Workers

All three Modal classes default to `DUBSYNC_MODAL_MAX_CONTAINERS=1` and `DUBSYNC_MODAL_SCALEDOWN_S=60` (paired with `DUBSYNC_SINGLE_GPU_MODE=true`) to prevent multi-GPU fan-out and idle container burn:

```bash
modal deploy deploy/modal_worker.py
```

### 2. Run the unified CLI (Zero Google Cloud credentials required)

Requires Python 3.11+ and `ffmpeg`/`ffprobe`:

```bash
python -m venv backend/.venv
backend/.venv/bin/pip install -e "backend[dev]"

# Option A: Point at your local single-GPU worker or Colab tunnel ($0 Modal, $0 GCP)
backend/.venv/bin/python deploy/run_dubsync.py \
  --input /path/to/clip.mp4 \
  --src en --tgt es --accent "Spain (Castilian Madrid)" \
  --multi --colab-url http://127.0.0.1:8000

# Option B: Run on cost-capped Modal H100 (stops idle Modal containers immediately)
backend/.venv/bin/python deploy/run_dubsync.py \
  --input /path/to/clip.mp4 \
  --src en --tgt es --accent "Spain (Castilian Madrid)" \
  --multi --stop-after
```

### 3. Local web studio & test suite (CPU mock mode)

```bash
# Backend tests (including Qwen4 MIT syllables.py repair, single-GPU orchestration, Modal cost caps & zero-GCP hygiene)
backend/.venv/bin/pytest backend/tests -q

# FastAPI backend (defaults to DUBSYNC_MOCK_PIPELINE=true for CPU-only UI dev)
cp backend/.env.example backend/.env
backend/.venv/bin/uvicorn app.main:app --app-dir backend --reload --port 8000

# React + Vite frontend
cd frontend && cp .env.example .env && npm install && npm run dev
```

## Samples

**[Watch all 5 clips with instant live language switching on Hugging Face Spaces →](https://huggingface.co/spaces/HectorRguez/dubsync-studio)**

Built with [`hf_space/index.html`](hf_space/index.html) and [`deploy/build_hf_space_bundle.py`](deploy/build_hf_space_bundle.py) (`25 fps`, BT.709, `1 s` aligned GOP keyframes, `+faststart`). Every clip is legally clear **CC-BY 3.0** or **U.S. Government Public Domain (17 U.S.C. § 105)**:

| # | Clip & Source License | Duration | Speakers & Challenges | Languages | Active GPU Compute (Setup B + 12s Teacher) |
|---:|---|---:|---|---|---|
| **1** | **Tears of Steel** · CC-BY 3.0 ([Blender Foundation](https://mango.blender.org)) | `0:28` | 2 actors · camera motion, crossing & `+8 dB` whisper-to-shout dynamics | `EN → ES / FR` | `$0.215` ES open-weight (`$0.460/min`) · `$0.174` FR |
| **2** | **White House Press Briefing Q&A** · Public Domain (17 U.S.C. § 105, The White House) | `2:18` | 4 speakers · close podium mics vs. distant seated press corps, shutters & laughter | `EN → ES / FR` | **`$0.714` ES open-weight (`$0.310/min`)** · `$0.917` FR |
| **3** | **NASA Artemis II Post-Launch Briefing** · Public Domain (17 U.S.C. § 105, NASA KSC) | `2:07` | 5 speakers · seated gooseneck desk mics, quiet moderator & close handheld Q&A | `EN → ES / FR` | `$0.682` FR (`$0.322/min`) · `$0.722` ES (`$0.341/min`) |
| **4** | **NASA Mars Report** · Public Domain (17 U.S.C. § 105, NASA/JPL-Caltech) | `0:34` | 2 hosts · continuous `14.8 s` camera pan & studio/field cutaways | `EN → ES / FR` | `$0.226` ES (`$0.394/min`) |
| **5** | **NASA ISS Live Chat** · Public Domain (17 U.S.C. § 105, NASA) | `0:36` | 2 speakers · **bidirectional `ES → EN / FR`** (studio → zero-gravity ISS) | `ES → EN / FR` | `$0.247` EN (`$0.412/min`) · `$0.241` FR (`$0.402/min`) |

## License

DubSync Studio application source code is licensed under the **MIT License** ([LICENSE](LICENSE)). See [LICENSES.md](LICENSES.md) for the complete open-weight model, runtime, and license audit.
