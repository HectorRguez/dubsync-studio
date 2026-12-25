# Technical Notes

Implementation details for hardware scaling, cross-lingual voice cloning, lip-sync optimization, and runtime profiling.

## Hardware Auto-Scaling (16 to 32 GB GPUs)

One sequential worker (`libredub/gpu/worker.py`) unloads weights between stages and detects VRAM and compute capability (`libredub/gpu/profile.py`) automatically. End-to-end runtimes below were measured on the 28 s *Tears of Steel* clip (fresh run, local GPU):

| GPU tier | Tested hardware | Auto-configured kernels & offloading | Peak VRAM | End-to-end (28 s clip) |
|---|---|---|---:|---:|
| **32 GB+** (`sm_120`/`90`) | RTX 5090 | Drama 3 100% GPU (`moe_cpu=0`) · FP8 + Sage2++ · `chunk_t=4` | **24.98 GiB** *(S4: 18.9)* | **2m 55s** (~6.3x RT) |
| **24 GB Ada** (`sm_89`) | RTX 4090, L4 | Drama 3 `moe_cpu=10` (12 on L4) + `mmap` · OV2 CPU · FP8 + Sage2++ · `chunk_t=2` | **20.70 GiB** *(S4: 15.3)* | **~4m 43s** (~10x RT) |
| **24 GB Ampere** (`sm_86`) | RTX 3090 | Drama 3 `moe_cpu=10` + `mmap` · OV2 CPU · INT8 W8A8 + Sage2 Triton · `chunk_t=2` | **20.75 GiB** | **~6m 36s** (~14x RT) |
| **16 GB** (`sm_86`/`89`/`120`) | RTX 5060 Ti | Drama 3 `moe_cpu=26` + `mmap` · `B=1` CFG · VAE/DiT swap · `chunk_t=1` | **13.70 GiB** *(S4: 8.9)* | **~7m 52s** (~17x RT) |

## Cross-Lingual Voice Cloning (16 to 32 GB)

Direct cross-lingual cloning tends to carry source-language accent into target speech, while FP8 Drama 3 (~46 GiB) exceeds consumer GPU VRAM. LibreDub selects from 38 bundled native studio voice anchors across 19 locales, transfers only the actor's timbre via **OpenVoice v2** (~131 MB) from calm denoised spans, and runs expressive synthesis on `audio.cpp` (`Q4_K` GGUF). All experts fit in VRAM on 32 GB cards (**24.98 GiB**, **5.4x** RT); 16 to 24 GB cards offload 10 to 26 MoE layers via `mmap` with OpenVoice v2 on CPU (**13.7 to 20.7 GiB**).

## Lip-Sync Optimization

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/lipsync-waterfall-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/lipsync-waterfall-light.svg" />
    <img alt="TBDub DiT latency per 5s clip on RTX 5090: 36-NFE BF16 13.37s; 25-NFE 7.96s; 17-NFE FP8 + SageAttention 2++ 6.91s; 17-NFE INT8 W8A8 + SageAttention 2++ 6.41s." src="assets/lipsync-waterfall-light.svg" width="100%" />
  </picture>
</p>

Dropping CFG branches as noise decays (`3 -> 2 -> 1` across 8 steps) reduces TBDub V1.1 from 36 to **17 NFEs** while improving sharpness by 8%. `FastDiT` selects native FP8 (`sm_120`/`sm_89`) + SageAttention 2++ or INT8 W8A8 (`sm_86`) + Sage2 Triton (**6.41 s/clip** on RTX 5090 with the earlier INT8 kernel, **10.2 s/clip** on RTX 4090), while chunked `Wan2.2_VAE` decoding and `B=1` sequential CFG keep Stage 4 peak VRAM at **18.9 / 15.3 / 8.9 GiB** (32 / 24 / 16 GB).

## End-to-End Timing Breakdown

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gantt-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/gantt-light.svg" />
    <img alt="End-to-end timing for a 2m 20s 3-speaker 1080p video on 1x RTX 5090 (14m 35s warm): Prepare 1m 20s, Direct 1m 13s, Voice 1m 22s, Lip-Sync 10m 29s, Remux 12s." src="assets/gantt-light.svg" width="100%" />
  </picture>
</p>

On a 2m 20s 3-speaker 1080p video (56 lip-sync clips), a warm run finishes in **14m 35s** (~6.25 min per video minute, 5.16 active GPU minutes). Stage 4 accounts for 72% of wall time (TBDub DiT `6m 05s`, `Wan2.2_VAE` `1m 56s`, NVENC `4.9s`).

## Attribution & Responsible Use

**Built with Fish Audio.** Downloaded model weights keep their own upstream licenses. [Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3) is free for commercial use under $500k annual revenue (separate license required above $500k or for hosted services) and requires consent or another legal right before cloning an identifiable person's voice.
