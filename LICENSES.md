# DubSync Studio — Model & Dependency License Matrix

DubSync Studio's own application code (FastAPI backend, pipeline orchestration, CLI, and React frontend) is released under the **MIT License** (see [LICENSE](LICENSE)).

Because AI video dubbing pipelines compose multiple pretrained models and external runtimes, this document provides an **honest, complete inventory** of every default and optional component's code license, model weight license, and commercial-deployment caveats.

---

## Default Pipeline Components (Zero GPL-3.0 in Default Path)

| Stage | Component / Model | Provider / Upstream | Code License | Weights License | Commercial Status & Notes |
|---|---|---|---|---|---|
| **App & UI** | DubSync Studio (FastAPI, React, Vite, Tailwind) | DubSync Studio | **MIT** | N/A | Fully commercial-safe. |
| **Stage 1 (Default)** | **BS-RoFormer (`ep_317`)** via `audio-separator` | ByteDance / ZFTurbo / NomadKaraoke | **MIT** | **MIT** | Default stem separator (+5.1 dB better Music+SFX preservation & 2× faster than Mel-Band RoFormer). |
| **Stage 1 (Alt)** | **Mel-Band RoFormer (`ep_3005`)** via `audio-separator` | ByteDance / ZFTurbo / NomadKaraoke | **MIT** | **MIT** | Selectable alternative stem separator. |
| **Stage 2 (ASR)** | **NVIDIA Parakeet-TDT-0.6B-v3** (`onnx-asr`) | NVIDIA / `onnx-asr` | **Apache 2.0 / MIT** | **CC-BY-4.0** | Commercial use permitted with attribution per CC-BY-4.0. |
| **Stage 2 (Align)** | **Qwen3-ForcedAligner-0.6B** & **Qwen3-ASR-1.7B** | Alibaba Qwen | **Apache 2.0** | **Apache 2.0** | Fully commercial-safe. |
| **Stage 3 (Default)** | **Qwen3-4B-Instruct-2507** (`local_qwen3_4b`) | Alibaba Qwen | **Apache 2.0** | **Apache 2.0** | Default local translator (~8.1 GB FP16); commercial-safe. |
| **Stage 3 (Alt)** | **Qwen3-1.7B** (`local_qwen3_1_7b`) | Alibaba Qwen | **Apache 2.0** | **Apache 2.0** | Ultra-lightweight (~3.5 GB FP16) local translator; commercial-safe. |
| **Stage 4 (TTS)** | **Qwen3-TTS-12Hz-1.7B-VoiceDesign** & **Qwen3-TTS-12Hz-1.7B-Base** | Alibaba Qwen | **Apache 2.0** | **Apache 2.0** | Commercial-safe zero-shot VoiceDesign + ICL base synthesis. |
| **Stage 4 (Default VC)** | **ChatterboxVC** (`chatterbox-tts`) | Resemble AI | **MIT** | **MIT** | Default 5s zero-accent-bleed timbre bootstrap (`bootstrap_cbvc_qwen3_icl`) & `native_chatterboxvc`. Replaces GPL-3.0 Seed-VC in the default path. |
| **Stage 5 (Default)** | **LatentSync v1.6 (512×512)** | ByteDance | **Apache 2.0** | **CreativeML Open RAIL++-M** | **Important:** Code is Apache 2.0, while the UNet weights inherit Stable Diffusion 1.5's **CreativeML Open RAIL++-M** license (commercial use permitted, subject to standard use-based restrictions in RAIL++-M). |
| **Stage 5 (Face Crop)** | **MediaPipe Face Mesh / Detection** | Google | **Apache 2.0** | **Apache 2.0** | Commercial-safe face detection & landmark cropping. See **InsightFace Warning** below. |
| **Audio/Video Mux** | **FFmpeg** | FFmpeg Project | **LGPL 2.1+ / GPL 2+** *(build-dependent)* | N/A | Invoked strictly as an external CLI binary (`subprocess`), never linked into Python code. Use an LGPL FFmpeg build if distributing binaries commercially without GPL obligations. |

---

## Optional / Opt-In Components & Non-Permissive Warnings

| Component | Preset / Hook | License | Deployment Caveats & Isolation Rules |
|---|---|---|---|
| **InsightFace** (`insightface` pretrained models) | LatentSync optional dependency | **MIT (code) / Non-Commercial Research Only (pretrained models)** | **WARNING:** While `insightface`'s Python library code is MIT-licensed, InsightFace's downloadable pretrained model packs (e.g. `buffalo_l`, `antelopev2`) are explicitly restricted to **non-commercial research purposes only**. For commercial deployments, rely on **MediaPipe (Apache 2.0)** for face detection/alignment and do **not** ship or invoke InsightFace pretrained weights without a commercial license from InsightFace. |
| **Seed-VC** | `bootstrap_seedvc_qwen3_icl` *(optional, not default)* | **GPL-3.0** | Removed from the default pipeline. When explicitly opted in, Seed-VC runs strictly inside a separate Python 3.11 virtual environment (`seedvc`) invoked as an isolated CLI subprocess (`subprocess.run`) and is **never imported** into DubSync Studio's MIT codebase. Review GPL-3.0 obligations before redistributing Seed-VC weights/code. |
| **HY-MT1.5-1.8B** (`tencent/HY-MT1.5-1.8B`) | `local_hy_mt_1_8b` *(optional, not default)* | **Tencent HY Community License** | Non-Apache/MIT community license with monthly active user (MAU) and geographic/redistribution terms. Review Tencent's license text before commercial use. |
| **MuseTalk v1.5** | `musetalk_v15` *(optional fallback)* | **MIT (code)** | Check upstream pretrained sub-component licenses (Whisper, SD-VAE, DWPose, face-parsing) before commercial deployment. |
| **CodeFormer / GPEN** | `face_sr` optional hooks | **S-Lab License 1.0 (Non-Commercial)** / Custom | Disabled by default (`face_sr="none"`). S-Lab License 1.0 restricts CodeFormer to non-commercial use; obtain commercial rights before enabling in commercial products. |
| **pyannote/speaker-diarization-3.1** | `multi_speaker=true` diarization hook | **MIT** *(gated Hugging Face access)* | MIT license; requires accepting upstream Hugging Face model conditions and supplying `HF_TOKEN`. |
| **TalkNet-ASD / Light-ASD** | `multi_speaker=true` ASD hook | **MIT** | Permissive MIT license for active speaker-to-face routing. |

---

## Summary for Commercial Deployments

1. **Keep the recommended defaults** (`bs_roformer`, `parakeet_qwen3_aligned`, `local_qwen3_4b`, `bootstrap_cbvc_qwen3_icl`, `latentsync_v16`, `face_sr="none"`).
2. **Avoid** `bootstrap_seedvc_qwen3_icl` (GPL-3.0), `local_hy_mt_1_8b` (Tencent HY Community License), `codeformer` (S-Lab non-commercial), and **InsightFace pretrained weights** (non-commercial research only).
3. Include **CC-BY-4.0 attribution** for NVIDIA Parakeet-TDT-0.6B-v3 and respect **CreativeML Open RAIL++-M** use restrictions for LatentSync v1.6 weights.
4. This document is provided for engineering transparency and is not legal advice; consult counsel for your specific distribution model.
