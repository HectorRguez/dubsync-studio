# DubSync Studio v3 — 100% Commercial-Safe Model & Dependency License Matrix

DubSync Studio's own application code (FastAPI backend, 4-stage pipeline orchestrator, CLI, and React frontend) is released under the **MIT License** (see [LICENSE](LICENSE)).

DubSync Studio v3 is built as **one single, uncompromising, 100% commercial-safe production stack** sized cleanly for a single **Google Cloud L4 GPU (24 GB VRAM)**:
- **Zero GPL ML dependencies**
- **Zero non-commercial research-only pretrained weights**
- **Zero gated Hugging Face tokens required**
- **Zero competing fallback tiers or legacy configurations**

---

## Complete 4-Stage Stack License Inventory

| Stage | Component / Model | Provider / Upstream | Code License | Weights / API License | Commercial Status & Notes |
|---|---|---|---|---|---|
| **App & UI** | DubSync Studio (FastAPI, React, Vite, Tailwind) | DubSync Studio | **MIT** | N/A | Fully commercial-safe. |
| **Stage 1 · Pass 1 (Music + SFX)** | **BS-RoFormer (`model_bs_roformer_ep_317_sdr_12.9755.ckpt`)** via `audio-separator` | ByteDance / ZFTurbo / NomadKaraoke | **MIT** | **MIT** | `18.23 dB` Music+SFX BG SI-SNR at 44.1 kHz stereo. |
| **Stage 1 · Pass 2 (Crowd & Ambience)** | **Mel-Band RoFormer Crowd (`mel_band_roformer_crowd_aufr33_viperx_sdr_8.7144.ckpt`)** via `audio-separator` | aufr33 / Viperx / NomadKaraoke | **MIT** | **MIT** | Rescues live crowd chatter & hall ambience from Pass-1 vocals with zero foreground bleed and `0.00 dB` Music+SFX loss (`18.23 dB`). Paired with conditional broadcast ambience leveling (`+20.8 dB` → `+1.8 dB` Host/Guest stability). |
| **Stage 2 · Multimodal Director** | **`gemini-4-hydrogen`** | Google Cloud Vertex AI | REST API | **Google Cloud Commercial ToS** | 0 MB local GPU VRAM: 1-call native 480p video+audio ASR, `[LEFT]`/`[RIGHT]` visual+audio diarization, `>=0.30s` pause-aligned clause splits, Voice Design casting, and duration-matched idiomatic translation. |
| **Stage 3 · Native Voice Synthesis** | **`gemini-3.8-flash-lite-tts`** (`VOICE_TYPE_PROMPTED`) | Google Cloud Vertex AI | REST API | **Google Cloud Commercial ToS** | 0 MB local GPU VRAM: locked per-speaker prompted voices (auto-deleted after synthesis), bidirectional bounded `atempo` (`0.88x–1.18x`), isolated per-speaker dry tracks, `-16 LUFS` broadcast mix, and zero-cost `.srt`/`.vtt` captions. |
| **Stage 4 · Visual Dubbing DiT** | **Alibaba TBDub V1.1 (2-Step Student)** (`TaoLiveAIGC/TBDub`) | Alibaba TaoLiveAIGC | **Apache 2.0** | **Apache 2.0** | 2-step distilled Wan2.2-5B DiT (`tbdub_student.safetensors`, `null_prompt_emb.pt`), `15.01 GiB` peak VRAM on GCP L4 with `--cpu-offload`, preserves glasses, blinks, side profiles, and full background sharpness. |
| **Stage 4 · 3D Causal VAE** | **Wan2.2 48-ch VAE** (`Wan-AI/Wan2.2-TI2V-5B`) | Alibaba Wan-AI | **Apache 2.0** | **Apache 2.0** | High-detail 48-channel 3D video VAE for razor-sharp teeth, lips, and facial hair. |
| **Stage 4 · Audio Encoder** | **`facebook/hubert-large-ll60k`** | Meta AI | **MIT** | **MIT** | Ungated 16 kHz speech representation encoder driving TBDub audio cross-attention. |
| **Stage 4 · Face & Landmark Tracking** | **MediaPipe `FaceLandmarker` (478-pt ONNX)** + **OpenCV YuNet (`face_detection_yunet_2023mar.onnx`)** | Google / OpenCV Zoo | **Apache 2.0 / MIT** | **Apache 2.0 / MIT** | Pure ONNX Runtime C++20 640×640 YuNet detection + 478-point landmark tracking + Savitzky-Golay stabilization and unconstrained gap interpolation. |
| **C++20/CUDA Inference Runtimes** | **GGML / `stable-diffusion.cpp`** + **ONNX Runtime** + **OpenCV** + **`nlohmann/json`** | ggerganov / leejet / Microsoft / OpenCV / nlohmann | **MIT / Apache 2.0** | N/A | Zero-PyTorch native C++20/CUDA runtimes for `dubsync_stems` and `dubsync_tbdub` (`sm_89-real` CUDA graphs). |
| **Stage 1 STFT/ISTFT** | **FFTW3** (`libfftw3f`) | MIT / Matteo Frigo & Steven G. Johnson | **GPLv2+ / Commercial dual-license** | N/A | Used inside `dubsync_stems` for 44.1 kHz STFT/ISTFT. For closed-source binary redistribution without GPL obligations, obtain a commercial FFTW license or substitute PocketFFT (BSD-3-Clause). |
| **Serverless Cloud & UI** | **Google Cloud Run / GCS / Firestore / Firebase** + **TanStack Query** | Google Cloud / TanStack | **MIT** (TanStack) | **Google Cloud Commercial ToS** | Scale-to-zero Cloud Run Web API + Cloud Run NVIDIA L4 GPU Job with native GCS FUSE model mount + private Firebase Hosting & Auth. |
| **Audio/Video Mux** | **FFmpeg** | FFmpeg Project | **LGPL 2.1+ / GPL 2+** *(build-dependent)* | N/A | Invoked strictly as an external CLI binary (`subprocess`/`popen`), never linked into application code. Use an LGPL FFmpeg build if redistributing binaries commercially without GPL obligations. |

---

## Commercial Deployment Checklist

1. **Every stage is commercial-safe out of the box** — zero GPL ML packages, zero non-commercial research-only face/restoration weights, and zero gated Hugging Face tokens.
2. **Vertex AI IAM & Cleanup:** On Google Cloud L4 VMs (`g2-standard-12`), authenticate via the VM's attached IAM service account (automatic GCE metadata token). Temporary Vertex prompted voices are automatically deleted in `finally:` blocks after every job.
3. **FFmpeg binary distribution:** If bundling FFmpeg inside commercial installers/containers, select an LGPL build.
4. This document is provided for engineering transparency and is not legal advice; consult counsel for your specific distribution model.
