# DubSync Studio

**[Live Multi-Language Showcase (Hugging Face Space) →](https://huggingface.co/spaces/HectorRguez/dubsync-studio)** — click between **Original**, **Spanish**, and **French** (or **Original ES**, **English**, and **French**) **while any video keeps playing** across 5 legally clear clips, including two ~2-minute multi-speaker U.S. government press briefings.

Commercial AI video dubbing APIs charge $1.50–$5.20/min once visual lip-sync is enabled, and zero-shot cross-lingual voice cloning routinely bleeds source-language accents into the dubbed target language. Open-source stacks avoid the API bill, but usually fail on moving cameras, silent bystanders next to the speaker, press-room noise/laughter, camera-cut lip lag, and multi-speaker identity swaps.

DubSync Studio is an end-to-end video dubbing and visual lip-sync pipeline built around **one universal 5-step DAG** running on **scale-to-zero NVIDIA H100 Modal workers (`DubSyncWorker` + `FishDrama3Worker`)** paired with **Google Cloud Vertex AI** (`gemini-4-hydrogen` + `gemini-3.8-flash-lite-tts`). Both the FastAPI web studio and the headless CLI run the exact same pipeline, with an optional $0 Modal Google Colab Pro HTTP dev worker drop-in.

Across 10 multi-language renders of 5 legally clear CC-BY and U.S. Government Public Domain clips — including two 2-minute 4–5 speaker press briefings (*White House Press Briefing* and *NASA Artemis II Post-Launch News Conference*) — warm steady-state runs deliver frame-exact BT.709 dubbed video with **12-step TBDub V1.1 Teacher lip-sync**, **44.1 kHz expressive voice cloning**, and **original-vocal 10 Hz envelope loudness matching** at **`$0.32–$0.41/min`** all-in (**`$0.362/min`** warm average on v2 2-minute briefings, down to **`$0.322/min`** on the 5-speaker Artemis II briefing — **4.1–4.7× lower** than HeyGen Precision `$1.50/min` and **14–16× lower** than ElevenLabs + Sync Labs `$5.20/min`).

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/cost-breakdown-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/cost-breakdown-light.svg" />
    <img alt="All-in cost per minute of lip-synced dubbed video: ElevenLabs v2 plus Sync Labs v2 $5.20/min (off scale); HeyGen Video Translate Precision API $1.50/min; DubSync Studio Setup B warm 30s clips $0.394/min ($0.372 to $0.412/min); DubSync Studio Setup B v2 warm 2-minute US government briefings $0.362/min ($0.322 to $0.398/min, 4.1x lower than HeyGen Precision)." src="assets/cost-breakdown-light.svg" width="100%" />
  </picture>
</p>

<sub>Published API pricing for commercial platforms vs. measured Modal H100 + Vertex AI billing for DubSync Studio Setup B v2 (`OpenVoice v2 → Fish Audio Drama 3` + 10 Hz original-vocal envelope loudness matching + 12-step `TBDub V1.1 Teacher`). Warm 2-minute v2 briefings average `$0.362/min` (`$0.682–$0.917` total for 2m 07s–2m 18s across 4–5 speakers; down to `$0.322/min` on NASA Artemis II FR).</sub>

## Contents

- [1. Architecture (Setup B)](#1-architecture-setup-b)
- [2. ASD-first & vision-anchored shot routing](#2-asd-first--vision-anchored-shot-routing)
- [3. Setup B voice cloning & Hydrogen-directed acting](#3-setup-b-voice-cloning--hydrogen-directed-acting)
- [4. TBDub V1.1 Teacher (12-step), streaming VAE, and real-frame pre-roll](#4-tbdub-v11-teacher-12-step-streaming-vae-and-real-frame-pre-roll)
- [5. Benchmarks & licensing](#5-benchmarks--licensing)
- [Quickstart](#quickstart) · [Samples](#samples)

## 1. Architecture (Setup B)

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg" />
    <img alt="DubSync Studio universal 5-step Setup B pipeline: Prepare on 1x H100 DubSyncWorker (3-pass RoFormer plus Resemble-Enhance denoiser and 25 fps GPU RetinaFace-R34, OC-SORT, and Light-ASD cached on local NVMe) runs concurrently with Direct on Vertex AI (gemini-4-hydrogen with clean-vocal timeline ruler, delivery_style, and vocal tags) and FishDrama3Worker warmup; then Voice (1-per-speaker Gemini TTS anchor adapted by OpenVoice v2 MIT into Fish Audio Drama 3 44.1 kHz target-to-target cloning with closed-loop feedback and -16 LUFS mastering) runs concurrently with ASD-First Routing plus Hydrogen Vision tiebreak; finally Render runs TBDub V1.1 Teacher 12-step FP8+Sage with Active-RMS HuBERT, 1.26x mouth-centered framing, 5-frame real-frame pre-roll, and V3_CRISP on DubSyncWorker reading local NVMe directly and remuxes a frame-exact BT.709 MP4 with 192k AAC and mov_text subtitles." src="assets/architecture-light.svg" width="100%" />
  </picture>
</p>

Every video — whether 28 seconds or 20 minutes, single host or 5-speaker press briefing, web UI or CLI — executes the same five steps in [`backend/app/pipeline/runner.py`](backend/app/pipeline/runner.py) (`Prepare ∥ Direct ∥ Drama3 Warmup` → `Voice ∥ Route` → `Render`):

1. **Prepare (`DubSyncWorker.prepare_media_and_stems`, 1× H100):** Runs a 3-pass MIT audio cascade (`BS-RoFormer ep_317` → `Mel-Band RoFormer Crowd` → `Resemble-Enhance Denoise`), extracts a **10 Hz (`100 ms`) clean-vocal RMS envelope** for Stage 3 loudness matching, normalizes video to 25 fps BT.709 on local NVMe (`norm_s = 0.0 s` on Render), and runs 25 fps GPU `RetinaFace-R34` + `OC-SORT` + `Light-ASD` (all MIT) directly against the studio-clean Pass-3 vocals. Also emits a grounded clean-vocal acoustic speech timeline ruler for Stage 2 and spawns `FishDrama3Worker.warmup` in parallel.
2. **Direct (`gemini-4-hydrogen`, Vertex AI, 0 MB local VRAM):** Ingests a compact proxy video+audio stream plus the Stage 1 clean-vocal timeline ruler and emits `speaker_casting`, `speaker_visuals`, clean baseline `speaker_voice_refs` (`[start_s, end_s]` per speaker), and syllable-budgeted `segments` annotated with plain-language `delivery_style` stage directions and inline/scoped vocal cues (`<laugh>`, `<chuckle>`, `<sigh>`, `<gasp>`, `<breath>`, `<short pause>`, `<whisper>...</whisper>`, `<emphasis>...</emphasis>`). Clips `<= 60 s` run in one call; longer videos extract a global speaker registry followed by parallel silence-aligned chunks.
3. **Voice — Setup B (`OpenVoice v2 → Fish Audio Drama 3`, default) or pure `OpenVoice v2`:**
   - **Step 3a (Target-Language Anchor):** `gemini-3.8-flash-lite-tts` synthesizes **only 1 clean target-language anchor sentence per speaker**, and `DubSyncWorker`'s `OpenVoice v2` (MIT, 131 MB) adapts each anchor to the speaker's Stage 1 denoised voice (`0.4–0.8 s` on H100).
   - **Step 3b (Same-Language Expressive Synthesis):** `FishDrama3Worker` (`fishaudio/drama-3`, 44.1 kHz via `vllm-omni` on H100) synthesizes all dialogue batches (plus 1-pass closed-loop Hydrogen duration rewrites) via **same-language cloning** (`ES→ES`, `FR→FR`, `EN→EN`) at **`7–12.8× real-time`** (`0.078–0.136 RTF`), acting out Hydrogen's `[delivery_style]` and vocal/scoped tags with **zero cross-lingual accent bleed**.
   - **Original-Vocal 10 Hz Envelope Loudness Matching & Broadcast Mix:** Matches each dubbed clip's 75th-percentile active RMS against the original Pass-3 vocal 10 Hz RMS envelope over its exact `[start_s, end_s]` window (clamped `[-12, +10] dB` with `0.85×` downward damping and `-1.0 dBFS` peak protection), sums matched vocals + `bg_stem.wav` at `0.0 dB` to preserve the original vocal-to-background ratio, and applies one gentle master EBU R128 pass (`-16.0 LUFS`, `alimiter=0.95`). Exports isolated `speaker_<speaker_id>_dry.wav` tracks for HuBERT and writes four clean `.srt`/`.vtt` files (all vocal tags stripped).
4. **Route (`shot_router.py` + `Light-ASD` + `gemini-4-hydrogen` Vision Tiebreak):** Runs concurrently with Step 3 (`0 s` added critical-path latency). `Light-ASD` resolves clear speaking shots directly at `$0` Vision cost; only genuinely ambiguous multi-face shots invoke an unbiased max-separation contact sheet mapped by Hydrogen Vision (`~$0.007–$0.009`), emitting `union(raw, placed)` spans clipped strictly to `obs_range`.
5. **Render (`DubSyncWorker.run_lipsync_slice`, 1× H100):** Runs Alibaba **`TBDub V1.1` Teacher (12-step)** (`audio_cfg=5.0, ref_cfg=2.5`) in `fast_fp8_sage_compile` mode (`41.9–46.5 dB` mouth-ROI PSNR vs. BF16) with Active-RMS HuBERT, `1.26×` mouth-centered framing, 5-frame real-frame camera-cut pre-roll, chunked causal `Wan2.2_VAE`, and `V3_CRISP` GPU compositing, then remuxes lossless 192k AAC + soft `mov_text` subtitles.

## 2. ASD-first & vision-anchored shot routing

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/routing-before-after-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/routing-before-after-light.svg" />
    <img alt="Shot routing before and after. Before: greedy centroid tracking, spatial seat_x heuristics, midpoint keyframes, and reactive gate override patches caused crossing hijacks and cutaway misfires. After: 25 fps GPU RetinaFace-R34 plus OC-SORT tracking, Light-ASD audiovisual scoring on Pass-3 Resemble-Enhance denoised vocals, ASD-first routing with Hydrogen Vision contact-sheet tiebreak only for ambiguous shots, and union(raw, placed) render spans clipped to obs_range." src="assets/routing-before-after-light.svg" width="100%" />
  </picture>
</p>

- **25 fps GPU `RetinaFace-R34` + `OC-SORT` + `Light-ASD` (`deploy/modal_worker.py`):** Replaces stride-3 CPU detection with full 25 fps GPU face detection, observation-centric tracking, and audiovisual active-speaker scoring directly against Pass-3 Resemble-Enhance denoised vocals. Across all 3 short clips (*Tears of Steel*, *NASA Mars Report*, *NASA ISS Live Chat*), Light-ASD resolved **100% of shots at `$0.00` Vision cost**.
- **Unbiased Hydrogen Vision tiebreak (`shot_router.py`):** On dense multi-speaker scenes with silent people standing next to the active speaker (e.g., 3 officials at the White House podium or 5 seated NASA directors behind desk mics), only ambiguous shots render an unbiased max-separation contact sheet mapped by Hydrogen Vision (`$0.0067–$0.0089`, `0 s` added wall time).
- **Strict `obs_range` & `union(raw, placed)` spans:** Render spans clip strictly to each track's observed frames and cover the union of original source speech and placed dubbed audio so shorter translations close the speaker's mouth cleanly without stray source lip motion.

<p>
  <img alt="Unbiased 4-column contact sheet for Tears of Steel (28 s, CC-BY 3.0 Blender Foundation) showing raw T0/T1/T2 bounding boxes and neutral Speaking headers across candidate shots." src="assets/contact-sheet-tears-of-steel.jpg" width="100%" />
</p>

## 3. Setup B voice cloning & Hydrogen-directed acting

Standard zero-shot cross-lingual TTS (cloning an English speaker's WAV directly into Spanish or French) bleeds English phonology into the dubbed audio. Setup B eliminates cross-lingual accent bleed in two fast hops:

1. **Native target-language anchor (`OpenVoice v2`, MIT):** Gemini Native TTS speaks one complete, unstrained target-language anchor sentence per speaker; `OpenVoice v2` (`tau=0.30`) transfers the original speaker's Stage 1 denoised timbre onto that native anchor (`0.43–0.74 s` on H100).
2. **Same-language expressive cloning (`Fish Audio Drama 3`, 44.1 kHz):** Because the anchor is *already* spoken in native target Spanish/French/English with the original speaker's timbre, Fish Audio Drama 3 clones **same-language (`ES→ES`, `FR→FR`, `EN→EN`)** at **`7–11× real-time` (`0.09–0.14 RTF`)** with zero cross-lingual accent bleed and studio 44.1 kHz clarity.
3. **Hydrogen-directed emotional acting & paralinguistics (`director.py` → `modal_worker.py`):** Stage 2 `gemini-4-hydrogen` emits per-segment `delivery_style` stage directions (e.g., `[Intense, hyped-up shouting]`, `[Warm, welcoming broadcast host]`, `[Calm, focused tactical report]`) plus inline/scoped cues (`<laugh>`, `<chuckle>`, `<sigh>`, `<gasp>`, `<breath>`, `<short pause>`, `<whisper>...</whisper>`, `<emphasis>...</emphasis>`), translated cleanly into Fish Audio Drama 3's native control syntax (`[delivery_style]`, `[chuckle]`, `[short pause]`, `<whisper>...</whisper>`, `<emphasis>...</emphasis>`) while stripping tags cleanly for subtitles and `ref_text`.
4. **1-pass closed-loop timing feedback & original-vocal envelope loudness matching:** Outliers outside `[0.82×, 1.18×]` of their slot undergo one text-only Hydrogen rewrite pass and re-synthesize on the exact same Drama 3 speaker anchor. A C-speed PCM16 mixer matches each clip's 75th-percentile active RMS against the original Pass-3 clean-vocal 10 Hz envelope (keeping cinema shouting roaring loud, distant seated press-room reporters naturally subtle, and trailing consonants smoothly padded/faded), sums vocals + preserved RoFormer Music+SFX+Crowd at `0.0 dB` to retain the original vocal-to-background ratio, and applies one master `-16.0 LUFS` EBU R128 pass.

> **100% MIT/Apache Commercial Mode:** Set `PipelineOptions(voice_cloning_engine="openvoice_v2")` to bypass `FishDrama3Worker` and run strictly on MIT / Apache 2.0 weights + Google Cloud Vertex AI Commercial ToS (see [LICENSES.md](LICENSES.md)).

## 4. TBDub V1.1 Teacher (12-step), streaming VAE, and real-frame pre-roll

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/render-pipeline-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/render-pipeline-light.svg" />
    <img alt="Camera-cut real-frame pre-roll and 77-frame clip latency on H100. Feeding 5 frames (200 ms) of real preceding frames and lossless 16 kHz mono FLAC Active-RMS HuBERT audio before frame f0 eliminates frozen ref[0] lip lag at mid-speech camera cuts. Keeping Wan2.2_VAE streaming decode at chunk_t=12 (1.61 GiB) avoids cuDNN's 2 GiB INT32 64-bit Conv3d cliff (37.0 s at chunk_t=16 vs 1.06 s at chunk_t=12), bringing steady TBDub V1.1 Teacher 12-step per-clip inference to 7.90 s FastDiT plus 1.06 s VAE plus 0.15 s V3_CRISP (9.11 s/clip)." src="assets/render-pipeline-light.svg" width="100%" />
  </picture>
</p>

- **12-step `TBDub V1.1` Teacher (`fast_fp8_sage_compile`):** Upgraded from the 2-step student to the full 12-step Teacher (`audio_cfg=5.0, ref_cfg=2.5`) with precomputed null text K/V, FP8 + SageAttention (self-attention only) + `torch.compile`, reaching **`7.90 s` steady DiT per 77-frame clip** on H100 (`41.9–46.5 dB` mouth-ROI PSNR vs. BF16 eager).
- **cuDNN INT32 VAE cliff fix:** Streaming `Wan2.2_VAE` decode at `chunk_t <= 12` (`1.61 GiB`) stays under cuDNN 9's 2 GiB INT32 stride bound (`1.06 s/clip` vs. `37.0 s/clip` 64-bit Conv3d fallback), bringing steady total clip time to **`9.11 s / 77-frame clip`**.
- **5-frame (`200 ms`) real-frame pre-roll & Active-RMS HuBERT:** Feeds real preceding frames + Active-RMS normalized lossless 16 kHz mono FLAC audio before mid-speech camera cuts so lip co-articulation starts cleanly on frame `f0` (`0.0`-frame A/V sync offset).
- **`1.26×` mouth-centered framing + `V3_CRISP` GPU compositing:** Tighter mouth-centered square crops maximize effective lip/teeth resolution, paired with local OKLab illumination matching (excluding moving mouth pixels so beards, glasses, and gooseneck mics stay clean) and 2-band frequency blending before BT.709 `libx264` + 192k AAC + `mov_text` remuxing.

## 5. Benchmarks & licensing

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/multilang-benchmarks-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/multilang-benchmarks-light.svg" />
    <img alt="Measured Setup B v2 all-in cost per minute across 5 legally clear showcase clips (EN/ES/FR): Tears of Steel FR $0.372/min warm (ES $0.561/min v2 1st compile); White House Press Briefing (2m 18s, 4 speakers) v2 ES $0.385/min, FR $0.398/min; NASA Artemis II Briefing (2m 07s, 5 speakers) v2 FR $0.322/min, ES $0.341/min; NASA Mars Report v2 ES $0.394/min warm; NASA ISS Live Chat (ES to EN/FR) EN $0.412/min, FR $0.402/min." src="assets/multilang-benchmarks-light.svg" width="100%" />
  </picture>
</p>

<sub>Measured Modal H100 + Vertex AI billing across all 5 showcase clips (`10` EN/ES/FR Setup B v2 renders, `32–47` TBDub Teacher clips per 2-minute briefing). Warm steady-state 2-minute v2 briefings average **`$0.362/min`** (`$0.322–$0.398/min`; `$0.682–$0.917` total) with `norm_s = 0.0 s` and Drama 3 synthesis at **`7.4–12.8× real-time`**.</sub>

All core pipeline models are MIT (`BS-RoFormer`, `Mel-Band RoFormer Crowd`, `Resemble-Enhance`, `RetinaFace-R34`, `OC-SORT`, `Light-ASD`, `OpenVoice v2`, `HuBERT-large`), Apache 2.0 (`TBDub V1.1`, `Wan2.2_VAE`, `vllm-omni`), and Google Cloud Vertex AI Commercial ToS (`gemini-4-hydrogen`, `gemini-3.8-flash-lite-tts`). Default Setup B adds `fishaudio/drama-3` under the **Fish Audio Community License v1.0** (free for research, non-commercial, and commercial use `< $500K`/yr revenue); switch `voice_cloning_engine="openvoice_v2"` for a 100% MIT/Apache + Vertex AI commercial stack with zero revenue cap. See [LICENSES.md](LICENSES.md) for the complete inventory.

## Quickstart

### 1. Deploy the Modal H100 workers (`DubSyncWorker` + `FishDrama3Worker`)

```bash
# Production: deploy DubSyncWorker + FishDrama3Worker to Modal H100
modal deploy deploy/modal_worker.py

# Or zero-Modal-spend development on Google Colab Pro (A100 40/80 GB)
python deploy/colab_dev_worker.py --models-dir /content/drive/MyDrive/dubsync_models --port 8000
```

### 2. Run the unified CLI

Requires Python 3.11+, `ffmpeg`/`ffprobe`, and Google Cloud Vertex AI credentials (`GOOGLE_CLOUD_PROJECT`):

```bash
python -m venv backend/.venv
backend/.venv/bin/pip install -e "backend[dev]"

# Run the universal 5-step Setup B pipeline on any video (stops idle Modal containers immediately)
backend/.venv/bin/python deploy/run_dubsync.py \
  --input /path/to/clip.mp4 \
  --src en --tgt es --accent "Spain (Castilian Madrid)" \
  --multi --stop-after

# Or point the exact same CLI at a Colab dev tunnel
backend/.venv/bin/python deploy/run_dubsync.py \
  --input /path/to/clip.mp4 \
  --src en --tgt fr --accent "France (Parisian)" \
  --colab-url https://your-tunnel.trycloudflare.com
```

### 3. Local web studio & test suite (CPU mock mode)

```bash
# Backend tests (75 tests, including Setup B wiring, envelope loudness matching & license hygiene)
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

| # | Clip & Source License | Duration | Speakers & Challenges | Languages | Warm Cost (Setup B + 12s Teacher) |
|---:|---|---:|---|---|---|
| **1** | **Tears of Steel** · CC-BY 3.0 ([Blender Foundation](https://mango.blender.org)) | `0:28` | 2 actors · camera motion, crossing & `+8 dB` whisper-to-shout dynamics | `EN → ES / FR` | `$0.174` FR (`$0.372/min`) · `$0.262` ES *(v2)* |
| **2** | **White House Press Briefing Q&A** · Public Domain (17 U.S.C. § 105, The White House) | `2:18` | 4 speakers · close podium mics vs. distant seated press corps, shutters & laughter | `EN → ES / FR` | `$0.886` ES (`$0.385/min`) · `$0.917` FR (`$0.398/min`) |
| **3** | **NASA Artemis II Post-Launch Briefing** · Public Domain (17 U.S.C. § 105, NASA KSC) | `2:07` | 5 speakers · seated gooseneck desk mics, quiet moderator & close handheld Q&A | `EN → ES / FR` | **`$0.682` FR (`$0.322/min`)** · `$0.722` ES (`$0.341/min`) |
| **4** | **NASA Mars Report** · Public Domain (17 U.S.C. § 105, NASA/JPL-Caltech) | `0:34` | 2 hosts · continuous `14.8 s` camera pan & studio/field cutaways | `EN → ES / FR` | `$0.226` ES (`$0.394/min`, v2 warm) |
| **5** | **NASA ISS Live Chat** · Public Domain (17 U.S.C. § 105, NASA) | `0:36` | 2 speakers · **bidirectional `ES → EN / FR`** (studio → zero-gravity ISS) | `ES → EN / FR` | `$0.247` EN (`$0.412/min`) · `$0.241` FR (`$0.402/min`) |

## License

DubSync Studio application source code is licensed under the **MIT License** ([LICENSE](LICENSE)). See [LICENSES.md](LICENSES.md) for the complete model, runtime, and service license audit.
