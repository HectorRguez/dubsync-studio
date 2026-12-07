# DubSync Studio — 100% Commercial-Safe Model & Dependency License Matrix

DubSync Studio's own application code (FastAPI backend, 5-stage pipeline orchestrator, Apache-2.0 MediaPipe FaceMesh drop-in, CLI, and React frontend) is released under the **MIT License** (see [LICENSE](LICENSE)).

DubSync Studio is built as **one single, opinionated, 100% commercial-safe open-source stack**:
- **Zero GPL ML dependencies**
- **Zero non-commercial research-only pretrained weights**
- **Zero gated Hugging Face tokens required**

---

## Complete Stack License Inventory

| Stage | Component / Model | Provider / Upstream | Code License | Weights License | Commercial Status & Notes |
|---|---|---|---|---|---|
| **App & UI** | DubSync Studio (FastAPI, React, Vite, Tailwind) | DubSync Studio | **MIT** | N/A | Fully commercial-safe. |
| **Stage 1 · Stems** | **BS-RoFormer (`model_bs_roformer_ep_317_sdr_12.9755.ckpt`)** via `audio-separator` | ByteDance / ZFTurbo / NomadKaraoke | **MIT** | **MIT** | +5.1 dB Music+SFX preservation (18.2 dB BG / 29.3 dB Vocals SI-SNR) & 2× faster. |
| **Stage 2 · ASR & Align** | **Qwen3-ASR-1.7B** & **Qwen3-ForcedAligner-0.6B** (`qwen-asr`) | Alibaba Qwen | **Apache 2.0** | **Apache 2.0** | Word-level timestamps, ≥0.35s pause splits, and zero-cost `.srt`/`.vtt` subtitles. |
| **Stage 2 · Multi-Speaker Audio** | **`microsoft/wavlm-base-plus-sv`** | Microsoft | **MIT** | **MIT** | Ungated speaker-verification embeddings for cosine clustering on pause-split clauses (zero gated HF tokens). |
| **Stage 2 & 5 · Face Tracking** | **OpenCV YuNet (`face_detection_yunet_2023mar.onnx`)** + **MediaPipe FaceMesh** | OpenCV Zoo / Google | **MIT / Apache 2.0** | **MIT / Apache 2.0** | 100% commercial-safe per-frame face detection + 468-point landmark alignment (zero non-commercial face weights, 0 MB GPU VRAM, sub-pixel landmark accuracy). |
| **Stage 3 · Multimodal Director** | **`google/gemma-4-E4B-it`** (`transformers>=5.x`) | Google | **Apache 2.0** | **Apache 2.0** | Ungated native Video + Audio + Text model (~16.5 GB BF16): verifies `[LEFT]`/`[RIGHT]` speaker attribution, writes per-speaker VoiceDesign casting, and outputs visually grounded duration-matched translations in one pass. |
| **Stage 4 · TTS** | **Qwen3-TTS-12Hz-1.7B-VoiceDesign** & **Qwen3-TTS-12Hz-1.7B-Base (ICL)** | Alibaba Qwen | **Apache 2.0** | **Apache 2.0** | Native accent VoiceDesign anchor + cached per-speaker ICL synthesis with `librosa.effects.trim` VAD trim. |
| **Stage 4 · Timbre Bridge** | **ChatterboxVC** (`chatterbox-tts`) | Resemble AI | **MIT** | **MIT** | 1-time 5s timbre bridge (with `PerthImplicitWatermarker` guard) eliminating source-language accent bleed. |
| **Stage 5 · Lip-Sync** | **LatentSync v1.6 (512×512)** | ByteDance | **Apache 2.0** | **CreativeML Open RAIL++-M** | Code is Apache 2.0; UNet weights inherit SD 1.5's CreativeML Open RAIL++-M license (commercial use permitted subject to standard RAIL++-M use-based restrictions). Uses our Apache-2.0 MediaPipe FaceMesh drop-in exclusively. |
| **Audio/Video Mux** | **FFmpeg** | FFmpeg Project | **LGPL 2.1+ / GPL 2+** *(build-dependent)* | N/A | Invoked strictly as an external CLI binary (`subprocess`), never linked into Python code. Use an LGPL FFmpeg build if redistributing binaries commercially without GPL obligations. |

---

## Commercial Deployment Checklist

1. **All 5 stages are commercial-safe out of the box** — no swappable non-commercial or GPL fallback models exist in the stack.
2. **Respect CreativeML Open RAIL++-M** use-based restrictions on ByteDance LatentSync v1.6 weights.
3. **FFmpeg binary distribution:** If bundling FFmpeg inside commercial installers/containers, select an LGPL build.
4. This document is provided for engineering transparency and is not legal advice; consult counsel for your specific distribution model.
