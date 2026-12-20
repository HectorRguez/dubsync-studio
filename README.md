# DubSync Studio

Video dubbing with expressive voice cloning and neural lip-sync usually forces an expensive trade-off: commercial APIs charge $1.50–$5.20 per minute, while open-weight stacks split models across 80 GB datacenter GPUs.

Running the whole open stack—stem separation, active-speaker tracking, a 30B voice-cloning MoE, and a 5B diffusion lip-sync transformer—on one consumer 32 GB GPU runs out of memory before the second stage loads.

The goal of this project is fitting the entire multi-speaker dubbing and lip-sync pipeline onto a single **NVIDIA RTX 5090 (32 GB)** that scales to zero on RunPod Serverless (**$0.19/min**)—4× to 24× cheaper than commercial dubbing and lip-sync APIs.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-light.svg" />
    <img alt="All-in cost per minute of dubbed and lip-synced video across products: ElevenLabs v2 + Sync.so $4.60/min (off scale); HeyGen API Precision $1.50/min; Rask AI Creator Pro $0.99/min; HeyGen API Speed $0.81/min; DubSync Studio on RunPod Serverless RTX 5090 + Vertex AI $0.19/min." src="assets/benchmarks-light.svg" width="100%" />
  </picture>
</p>

<sub>Published API / plan rates vs. DubSync Studio warm on RunPod Serverless RTX 5090 ($1.89/hr) plus ~$0.025/min Vertex AI; drops to $0.07/min on Vast.ai ($0.50/hr).</sub>

## Contents

- [1. Pipeline](#1-pipeline)
- [2. Fitting the voice in 32 GB](#2-fitting-the-voice-in-32-gb)
- [3. Fitting lip-sync in 32 GB](#3-fitting-lip-sync-in-32-gb)
- [4. Stage breakdown](#4-stage-breakdown)
- [Quickstart](#quickstart) · [Samples](#samples)

## 1. Pipeline

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg" />
    <img alt="5-stage DubSync Studio pipeline on a single RTX 5090 32 GB GPU plus Vertex AI: Stage 1 Prepare (4.4 GiB VRAM), Stage 2 Direct on Vertex AI (0 GiB), Stage 3 Voice with OpenVoice v2 and audio.cpp Drama 3 (24.98 GiB), Stage 4 Route (0 GiB), Stage 5 Lip-Sync with TBDub 17-NFE DiT and Wan2.2 VAE (18.9 GiB)." src="assets/architecture-light.svg" width="100%" />
  </picture>
</p>

An MP4 enters and a lip-synced MP4 with soft subtitles leaves. One worker process (`dubsync/gpu/worker.py`) runs every GPU stage sequentially and unloads weights between stages, keeping peak VRAM under 25 GiB. Stage 1 separates vocals, background, and room noise (RoFormer + BF16 Resemble-Enhance) while tracking faces and lip activity at 25 fps (RetinaFace-R34 + OC-SORT + Light-ASD). Stage 2 sends a proxy to Vertex AI Gemini 4 Hydrogen for speaker-aware translation and syllable-budgeted phrasing. Stage 3 synthesizes voices, Stage 4 routes spans to face tracks via Light-ASD (escalating only ambiguous shots to Hydrogen Vision), and Stage 5 renders lip-sync and remuxes audio.

## 2. Fitting the voice in 32 GB

Fish Audio Drama 3 needs ~46 GiB in FP8, which OOMs a 32 GB card on load, and direct cross-lingual cloning bleeds the source accent into the target language.

We prevent accent bleed by generating one native target-language anchor per speaker and transferring only the actor's timbre with MIT OpenVoice v2 (~131 MB VRAM), gated by a 50 ms `+6 dB` vocal-vs-background SNR check so noise never leaks into the voice reference. Synthesis runs on `audio.cpp` (`Q4_K` GGUF with FP32 MoE routers and BF16 head): all experts fit on GPU in **24.98 GiB**, boot in **9.6 s** (`threads=16`), and run at **5.4×** real time.

## 3. Fitting lip-sync in 32 GB

Baseline 12-step TBDub V1.1 runs 36 DiT evaluations per 5-second clip in BF16: **13.37 s/clip** on RTX 5090.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/lipsync-waterfall-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/lipsync-waterfall-light.svg" />
    <img alt="Stage 5 TBDub DiT latency per 5-second clip on RTX 5090: T12_B3 36-NFE BF16 baseline 13.37 s/clip; T12 25-NFE scheduled 7.96 s/clip; T8 17-NFE FP8 + SageAttention 2++ 6.91 s/clip; T8 17-NFE INT8 W8A8 max-autotune 6.46 s/clip; T8 17-NFE INT8 W8A8 default compile 6.41 s/clip (2.08x faster)." src="assets/lipsync-waterfall-light.svg" width="100%" />
  </picture>
</p>

Dropping CFG branches as noise decays (`3→2→1` across 8 shifted steps) cuts evaluations from 36 to **17 NFEs** with 8% higher facial sharpness. Quantizing linear layers to cuBLASLt `INT8 W8A8`, switching self-attention to `SageAttention 2++`, and compiling with `mode="default"` brings the DiT down to **6.41 s/clip** (**2.08×** faster) while cutting cold compile time by **3.9 min** versus `max-autotune`. Decoding through `Wan2.2_VAE` in `chunk_t=4` slices adds **2.25 s/clip** while keeping peak VRAM at **18.9 GiB**.

## 4. Stage breakdown

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gantt-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/gantt-light.svg" />
    <img alt="End-to-end Gantt stage breakdown for a 2m 20s 3-speaker 1080p video on 1x RTX 5090 (14m 35s warm wall clock, 6.25 min per video min): Stage 1 Prepare 1m 20s (GPU 4.4 GiB); Stage 2 Direct 1m 13s (Vertex AI); Stage 3 Voice 1m 22s (GPU 24.98 GiB); Stage 4 Route 8s running in parallel behind Stage 3; Stage 5 Lip-Sync 10m 29s (TBDub DiT 6m 05s, Wan2.2 VAE 1m 56s, I/O and NVENC 2m 28s, GPU 18.9 GiB); Stage 5b Remux 12s (CPU FFmpeg)." src="assets/gantt-light.svg" width="100%" />
  </picture>
</p>

On a 2 m 20 s three-speaker 1080p podcast (56 lip-sync clips), the warm end-to-end run finishes in **14 m 35 s** (**~6.25 min per minute of video**, **5.16 active GPU min**). Stage 4 routing runs in parallel behind Stage 3 voice synthesis, and Stage 5 lip-sync accounts for 72% of total wall time (TBDub DiT `6 m 05 s`, `Wan2.2_VAE` `1 m 56 s`, Blackwell `h264_nvenc` `4.9 s`).

## Quickstart

```bash
pip install -e ".[cli]"
cp .env.example .env          # set GOOGLE_CLOUD_PROJECT + RunPod or worker keys
./scripts/deploy_runpod.sh --image ghcr.io/hectorrguez/dubsync-studio:latest --network-volume-id <vol_id>
dubsync input.mp4 --src en --tgt es --out outputs/demo
```

- **Dev / batch on Vast.ai RTX 5090:** `./scripts/deploy_vast.sh --image ghcr.io/hectorrguez/dubsync-studio:latest` then pass `--worker-url` and `--worker-token`.
- **Local RTX 5090 Docker:** `docker build -t dubsync-5090 . && docker run --rm --gpus all -p 8080:8080 -e DUBSYNC_WORKER_TOKEN=dev -v "$PWD/models:/models" dubsync-5090`.
- **Videos > 7.5 MB on RunPod Serverless:** pass `--video-url <presigned_get_url> --output-put-url <presigned_put_url>` to bypass the 10 MB Serverless JSON cap.

## Samples

Watch multi-speaker side-by-side demos (English, Spanish, French) on the [Hugging Face Space](https://huggingface.co/spaces/HectorRguez/dubsync-studio).

## License

Code in this repository is licensed under Apache-2.0 ([LICENSE](LICENSE)). Third-party model weights and upstream libraries carry their own licenses; see [LICENSES.md](LICENSES.md) before commercial redistribution.
