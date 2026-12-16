# DubSync Studio — Model & Dependency License Matrix

DubSync Studio's application code (FastAPI backend, universal 5-step pipeline orchestrator, single-GPU & Modal workers, MIT `syllables.py` spoken-syllable counter, CLI, and React frontend) is released under the **MIT License** (see [LICENSE](LICENSE)).

The production stack is **100% open-weight with zero Google Cloud / Vertex AI API dependencies**, running either on **one single NVIDIA GPU** (`deploy/colab_dev_worker.py` on a local workstation, single rented GPU VM, or Google Colab Pro — `$0` cloud APIs) or on **cost-capped scale-to-zero Modal H100 workers** (`max_containers=1`, `scaledown_window=60s`):
- **Zero proprietary LLM / TTS APIs required** (zero Google Cloud / Vertex AI credentials)
- **Zero GPL ML dependencies**
- **Zero gated Hugging Face tokens required**

---

## Complete 5-Step Open-Weight License Inventory

| Step | Component / Model | Provider / Upstream | Code License | Weights License | Commercial Status & Notes |
|---|---|---|---|---|---|
| **App & UI** | DubSync Studio (FastAPI, React, Vite, Tailwind, TanStack Query, `syllables.py`) | DubSync Studio / TanStack | **MIT** | N/A | Fully commercial-safe, zero-dependency MIT syllable counter. |
| **Step 1 · Stems (Pass 1)** | **BS-RoFormer (`model_bs_roformer_ep_317_sdr_12.9755.ckpt`)** via `audio-separator` | ByteDance / ZFTurbo / NomadKaraoke | **MIT** | **MIT** | `18.23 dB` Music+SFX BG SI-SNR at 44.1 kHz stereo (`batch_size=8, overlap=2`). |
| **Step 1 · Stems (Pass 2)** | **Mel-Band RoFormer Crowd (`mel_band_roformer_crowd_aufr33_viperx_sdr_8.7144.ckpt`)** via `audio-separator` | aufr33 / Viperx / NomadKaraoke | **MIT** | **MIT** | Rescues crowd chatter and room ambience from Pass-1 vocals with zero foreground bleed and `0.00 dB` Music+SFX loss. |
| **Step 1 · Speech Denoiser (Pass 3)** | **Resemble-Enhance Denoiser** (denoise-only pass) | Resemble AI | **MIT** | **MIT** | Produces studio-clean vocal stems for Stage 1 Whisper ASR/diarization, Stage 3b OpenVoice v2 timbre extraction, Stage 3 10 Hz original-vocal envelope loudness matching, and Stage 1/4 Light-ASD scoring. |
| **Step 1 · Clean-Vocal ASR** | **Whisper-large-v3-turbo** via `faster-whisper` (`CTranslate2`) | OpenAI / SYSTRAN | **MIT** | **MIT** | Word-level timestamps & pause-aligned clauses (`>= 0.35 s`) extracted directly on Pass-3 denoised vocals. |
| **Step 1 · Speaker Diarization** | **SpeechBrain ECAPA-TDNN** (`speechbrain/spkrec-ecapa-voxceleb`) + Audio-Visual `Light-ASD`/`OC-SORT` Must-Link + F0 Cannot-Link | SpeechBrain / DubSync | **Apache 2.0** | **Apache 2.0** | Fuses speaker embeddings with active-speaker visual tracks and a `55 Hz` YIN F0 cross-gender Cannot-Link guardrail; picks calm solo voice references per speaker. |
| **Step 1 · Face Detection & Tracking** | **RetinaFace-R34 FP16** + **OC-SORT** | PyTorch / Cao et al. | **MIT** | **MIT** | 25 fps GPU face detection (`640p`) + observation-centric multi-object tracking on local NVMe frames. |
| **Step 1 & 4 · Active Speaker Detection** | **Light-ASD** | Liao et al. | **MIT** | **MIT** | 25 fps GPU audiovisual active-speaker scoring paired directly against Pass-3 denoised vocals; eliminates majority of Vision tiebreak calls. |
| **Step 2 & 4 · Director & Vision Tiebreak** | **`Qwen/Qwen4-35B-A3B-FP8`** via `vLLM` + MIT `syllables.py` | Alibaba Qwen / vLLM | **Apache 2.0** | **Apache 2.0** | 100% open-weight multimodal Director: ingests 1 fps frames + Whisper/ECAPA/prosody, runs batched MIT `syllables.py` verify-and-repair (`6.6%` mean budget error), emits `speaker_casting`, `speaker_visuals`, `delivery_style`, and vocal/scoped tags, handles Stage 3 Pass-2 rewrites, and resolves ambiguous Stage 4 `640×360` contact-sheet shots (`9/9` exact match vs. proprietary frontier Vision). |
| **Step 3a & 3c · Stock Anchor & Target→Target TTS** | **Fish Audio Drama 3 (`fishaudio/drama-3`)** via `vllm-omni` | Fish Audio / vLLM | **Apache 2.0** (`vllm-omni`) | **Fish Audio Community License v1.0** | Generates YIN F0 gender-verified target-language base anchors (zero-ref, zero GCP TTS), then performs 44.1 kHz same-language cloning (`ES→ES`, `FR→FR`, `EN→EN`) at `7–12.8×` real-time driven by Qwen4 `[delivery_style]` and inline/scoped tags (`[laugh]`, `[chuckle]`, `[sigh]`, `[short pause]`, `<whisper>`, `<emphasis>`). Commercial use is free under `$500K`/yr revenue (hosted TTS services & `>=$500K` revenue require a Fish Audio commercial license). |
| **Step 3b · Anchor Timbre Adaptation** | **OpenVoice v2 ToneColorConverter** (`myshell-ai/OpenVoice`) | MyShell AI | **MIT** | **MIT** | 131 MB converter adapting each speaker's 1 native target-language anchor to their Stage 1 denoised voice (`~0.4–0.8 s` on H100), guarded by a pure-Python YIN F0 pitch-shift check to prevent shout-induced gender flips. |
| **Step 5 · Visual Lip-Sync DiT** | **Alibaba TBDub V1.1 Teacher (12-Step)** (`TaoLiveAIGC/TBDub`) | Alibaba TaoLiveAIGC | **Apache 2.0** | **Apache 2.0** | 12-step Wan2.2-5B DiT teacher (`audio_cfg=5.0, ref_cfg=2.5`) in `fast_fp8_sage_compile` (`41.9–46.5 dB` mouth-ROI PSNR vs. BF16), Active-RMS HuBERT, `1.26×` mouth-centered framing, 5-frame real-frame camera-cut pre-roll, and `V3_CRISP` compositing. |
| **Step 5 · 3D Causal VAE** | **Wan2.2 48-ch VAE** (`Wan-AI/Wan2.2-TI2V-5B`) | Alibaba Wan-AI | **Apache 2.0** | **Apache 2.0** | Chunked causal streaming decode (`chunk_t <= 12`, `0.92 s/clip`, `< 2 GiB` cuDNN INT32 stride bound). |
| **Step 5 · Audio Encoder** | **`facebook/hubert-large-ll60k`** | Meta AI | **MIT** | **MIT** | Ungated 16 kHz speech encoder driven by Active-RMS normalized lossless 16 kHz mono FLAC audio with 5-frame (`200 ms`) real-frame pre-roll. |
| **GPU Runtime Libraries** | **PyTorch**, **TorchAO**, **SageAttention**, **Diffusers**, **Transformers**, **vLLM / vLLM-Omni**, **CTranslate2**, **OpenCV**, **SciPy**, **scikit-learn**, **librosa** | PyTorch / THU-ML / Hugging Face / vLLM / OpenCV | **BSD-3 / Apache 2.0 / ISC** | N/A | Standard permissive Python/CUDA ML stack inside the Single-GPU worker (`deploy/colab_dev_worker.py`) and cost-capped Modal H100 workers (`deploy/modal_worker.py`). |
| **Optional Cloud Infrastructure** | **Modal** (`max_containers=1`, `scaledown_window=60s`) or **Local Single GPU / Google Colab Pro** | Modal / Self-Hosted | Managed or Self-Hosted | N/A | Zero cloud API lock-in; runs identically on a single local NVIDIA GPU, a single rented GPU VM, Google Colab Pro, or Modal H100. |
| **Audio/Video Mux** | **FFmpeg / ffprobe** | FFmpeg Project | **LGPL 2.1+ / GPL 2+** *(build-dependent)* | N/A | Invoked strictly as an external CLI binary (`subprocess`), never linked into application code. Select an LGPL FFmpeg build if redistributing containers commercially without GPL obligations. |

---

## Commercial Deployment Checklist

1. **Revenue / hosted TTS threshold:** Every model except `fishaudio/drama-3` is **MIT or Apache 2.0** (unrestricted commercial use). `fishaudio/drama-3` is free for research, non-commercial, and commercial use under `$500K`/yr revenue under the Fish Audio Community License v1.0; obtain a commercial license from Fish Audio above `$500K` revenue or for hosted TTS services.
2. **Zero external API keys:** DubSync Studio requires **zero** Google Cloud, Vertex AI, OpenAI, or ElevenLabs credentials — all 5 stages run on open weights.
3. **Sample attribution:** All public demo reels in `README.md` and the Hugging Face Space use CC-BY 3.0 (*Tears of Steel*, Blender Foundation | mango.blender.org) or U.S. Government Public Domain (*White House Press Briefing*, *NASA Artemis II Post-Launch Briefing*, *NASA Mars Report*, *NASA ISS Live Chat*, 17 U.S.C. § 105) footage.
4. This document is provided for engineering transparency and is not legal advice; consult counsel for your specific distribution model.
