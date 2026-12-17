# DubSync Studio — Model & Dependency License Matrix

DubSync Studio's application code (FastAPI backend, universal 5-step pipeline orchestrator, Modal/Colab GPU workers, CLI, and React frontend) is released under the **MIT License** (see [LICENSE](LICENSE)).

The production stack runs on a **single 24–32 GB+ NVIDIA GPU** (`DubSyncWorker` on scale-to-zero Modal, RunPod, or local Docker) paired with **Google Cloud Vertex AI**:
- **Zero GPL ML dependencies**
- **Zero gated Hugging Face tokens required**
- **Two voice-cloning engine modes:**
  - **Default (`fish_drama3_hybrid` — Setup B):** `OpenVoice v2` (MIT) target-language anchor → **`Fish Audio Drama 3`** (Fish Audio Community License v1.0: free for research, non-commercial, and commercial use under `$500K` annual revenue; separate Fish Audio license required above `$500K` revenue or for hosted TTS/voice-cloning services).
  - **100% Unrestricted Commercial (`openvoice_v2`):** Set `voice_cloning_engine="openvoice_v2"` to run strictly on MIT / Apache 2.0 weights + Google Cloud Vertex AI Commercial ToS with zero revenue caps.

---

## Complete 5-Step Stack License Inventory

| Step | Component / Model | Provider / Upstream | Code License | Weights / API License | Commercial Status & Notes |
|---|---|---|---|---|---|
| **App & UI** | DubSync Studio (FastAPI, React, Vite, Tailwind, TanStack Query) | DubSync Studio / TanStack | **MIT** | N/A | Fully commercial-safe. |
| **Step 1 · Stems (Pass 1)** | **BS-RoFormer (`model_bs_roformer_ep_317_sdr_12.9755.ckpt`)** via `audio-separator` | ByteDance / ZFTurbo / NomadKaraoke | **MIT** | **MIT** | `18.23 dB` Music+SFX BG SI-SNR at 44.1 kHz stereo (`batch_size=8, overlap=2`). |
| **Step 1 · Stems (Pass 2)** | **Mel-Band RoFormer Crowd (`mel_band_roformer_crowd_aufr33_viperx_sdr_8.7144.ckpt`)** via `audio-separator` | aufr33 / Viperx / NomadKaraoke | **MIT** | **MIT** | Rescues crowd chatter and room ambience from Pass-1 vocals with zero foreground bleed and `0.00 dB` Music+SFX loss. |
| **Step 1 · Speech Denoiser (Pass 3)** | **Resemble-Enhance Denoiser** (denoise-only pass) | Resemble AI | **MIT** | **MIT** | Produces studio-clean vocal stems for Stage 2 timeline grounding, Stage 3a OpenVoice v2 timbre extraction, Stage 3 10 Hz original-vocal envelope loudness matching, and Stage 1/4 Light-ASD scoring. |
| **Step 1 · Face Detection & Tracking** | **RetinaFace-R34 FP16** + **OC-SORT** | PyTorch / Cao et al. | **MIT** | **MIT** | 25 fps GPU face detection (`640p`) + observation-centric multi-object tracking on local NVMe frames. |
| **Step 1 & 4 · Active Speaker Detection** | **Light-ASD** | Liao et al. | **MIT** | **MIT** | 25 fps GPU audiovisual active-speaker scoring paired directly against Pass-3 denoised vocals; eliminates majority of Vision tiebreak calls. |
| **Step 2 & 4 · Director & Vision Tiebreak** | **`gemini-4-hydrogen`** | Google Cloud Vertex AI | REST API | **Google Cloud Commercial ToS** | 0 MB local GPU VRAM: clean-vocal timeline-grounded ASR, `speaker_casting`, `speaker_visuals`, `speaker_voice_refs`, syllable-budgeted translation, `delivery_style` & vocal/scoped tags, closed-loop duration rewrites, and contact-sheet Vision tiebreak only for ambiguous shots. |
| **Step 3a · Native Anchor TTS** | **`gemini-3.8-flash-lite-tts`** (`VOICE_TYPE_PROMPTED`) | Google Cloud Vertex AI | REST API | **Google Cloud Commercial ToS** | 0 MB local GPU VRAM: generates 1 clean native target-language anchor per speaker (or full lines in `openvoice_v2` / fallback mode); locked voices deleted in `finally:`. |
| **Step 3a · Anchor Timbre Adaptation** | **OpenVoice v2 ToneColorConverter** (`myshell-ai/OpenVoice`) | MyShell AI | **MIT** | **MIT** | 131 MB converter adapting each speaker's 1 native target-language anchor to their Stage 1 denoised voice (`~0.4–0.8 s` on H100). Also selectable as full-clip `voice_cloning_engine="openvoice_v2"`. |
| **Step 3b · Expressive Target→Target TTS (Default Setup B)** | **Fish Audio Drama 3 (`Jmica/Drama-3-GGUF` V2)** via **`0xShug0/audio.cpp`** | Fish Audio / `0xShug0/audio.cpp` | **MIT** (`audio.cpp`) | **Fish Audio Community License v1.0** | 44.1 kHz same-language cloning (`ES→ES`, `FR→FR`, `EN→EN`) driven by Hydrogen `[delivery_style]` and inline/scoped tags (`[laugh]`, `[chuckle]`, `[sigh]`, `[short pause]`, `<whisper>`, `<emphasis>`). Commercial use free under `$500K`/yr revenue (hosted TTS services & `>=$500K` revenue require a Fish Audio commercial license); switch `voice_cloning_engine="openvoice_v2"` for 100% MIT/Apache commercial stack. |
| **Step 5 · Visual Lip-Sync DiT** | **Alibaba TBDub V1.1 Teacher (8-Step Scheduled 3→2→1 CFG)** (`TaoLiveAIGC/TBDub`) | Alibaba TaoLiveAIGC | **Apache 2.0** | **Apache 2.0** | 8-step Wan2.2-5B DiT teacher (17 NFEs/clip, `sigma_shift=5.0`, `audio_cfg=5.0, ref_cfg=2.5`) in `fast_int8_sage2pp_autotune_compile` (`torchao` INT8 W8A8 + `SageAttention 2++`), Active-RMS HuBERT, `1.26×` mouth-centered framing, 5-frame real-frame camera-cut pre-roll, and `V3_CRISP` compositing. |
| **Step 5 · VAE Encode & Fast Decode** | **Wan2.2 48-ch VAE** (`Wan-AI/Wan2.2-TI2V-5B`) + **`lighttaew2_2_v2`** (`lightx2v/Autoencoders`) | Alibaba Wan-AI / LightX2V | **Apache 2.0** | **Apache 2.0** | Wan2.2 VAE encodes reference latents; chunked `lighttaew2_2_v2` decodes lip-synced video in `0.027 s/clip` (`<= 16.5 GiB` VRAM). |
| **Step 5 · Audio Encoder** | **`facebook/hubert-large-ll60k`** | Meta AI | **MIT** | **MIT** | Ungated 16 kHz speech encoder driven by Active-RMS normalized lossless 16 kHz mono FLAC audio with 5-frame (`200 ms`) real-frame pre-roll. |
| **GPU Runtime Libraries** | **PyTorch**, **TorchAO**, **SageAttention 2++**, **Diffusers**, **Transformers**, **`audio.cpp`**, **OpenCV**, **SciPy** | PyTorch / THU-ML / Hugging Face / `0xShug0` / OpenCV | **BSD-3 / MIT / Apache 2.0** | N/A | Standard permissive Python/CUDA/C++ ML stack inside the single-GPU Modal/Docker worker (`DubSyncWorker`). |
| **Cloud Infrastructure** | **Modal** (single-GPU scale-to-zero) / **RunPod** / **Local Docker** + **Google Cloud Vertex AI** | Modal / RunPod / Google Cloud | Managed Services | **Commercial ToS** | Scale-to-zero single-GPU execution (`DubSyncWorker` `scaledown_window=60`, `max_containers=1`) or self-hosted Docker/RunPod. |
| **Audio/Video Mux** | **FFmpeg / ffprobe** | FFmpeg Project | **LGPL 2.1+ / GPL 2+** *(build-dependent)* | N/A | Invoked strictly as an external CLI binary (`subprocess`), never linked into application code. Select an LGPL FFmpeg build if redistributing containers commercially without GPL obligations. |

---

## Commercial Deployment Checklist

1. **Unrestricted commercial deployment (`>=$500K` revenue or hosted SaaS TTS):** Either obtain a commercial license from Fish Audio for `fishaudio/drama-3`, or set `PipelineOptions(voice_cloning_engine="openvoice_v2")` to run 100% on MIT / Apache 2.0 weights + Google Cloud Vertex AI Commercial ToS.
2. **Vertex AI IAM & cleanup:** Authenticates via GCP metadata/ADC service accounts; temporary prompted Vertex voices are always deleted in `finally:` blocks after synthesis.
3. **Sample attribution:** All public demo reels in `README.md` and the Hugging Face Space use CC-BY 3.0 (*Tears of Steel*, Blender Foundation | mango.blender.org) or U.S. Government Public Domain (*White House Press Briefing*, *NASA Artemis II Post-Launch Briefing*, *NASA Mars Report*, *NASA ISS Live Chat*, 17 U.S.C. § 105) footage.
4. This document is provided for engineering transparency and is not legal advice; consult counsel for your specific distribution model.
