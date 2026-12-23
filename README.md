# LibreDub

Open-source single-GPU pipeline for multi-speaker video dubbing, zero-accent-bleed voice cloning, neural lip-sync, and DaVinci Resolve / Premiere Pro timeline export—driven by your coding agent with **zero external LLM API keys**.

Runs the full stack on one **16 GB+ NVIDIA GPU** (RTX 30-series / Ampere or newer) for **~$0.06/min** on a rented Vast.ai GPU, or **$0/min** on your own hardware.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-light.svg" />
    <img alt="Cost per minute of dubbed and lip-synced video on a true linear $0–$4 scale: ElevenLabs Native Lipsync $3.80/min; HeyGen Precision $1.50/min; Rask AI Creator Pro $0.99/min; HeyGen Speed $0.81/min; LibreDub ~$0.06/min on Vast.ai ($0/min on own GPU)." src="assets/benchmarks-light.svg" width="100%" />
  </picture>
</p>

## Samples

English original → Spanish & French dubs with neural lip-sync (*Tears of Steel*, 2 speakers):

https://github.com/user-attachments/assets/0caa81ae-5ec8-45f6-83c2-2b355209876a

See all 5 multi-speaker demos and commercial comparisons (HeyGen, ElevenLabs + Sync.so) on the [live showcase](https://hectorrguez.github.io/libredub/).

## Quickstart

Paste this into **Claude Code**, **Codex**, **Antigravity**, or **Cursor** (your agent reads [`AGENTS.md`](AGENTS.md), starts the GPU container locally or on Vast.ai, and drives every stage over HTTP—no local `pip install` or `ffmpeg` needed):

```text
Clone https://github.com/HectorRguez/libredub, read AGENTS.md, and dub film.mp4 into Spanish.
```

Under the hood, the container exposes three stateful HTTP stages (video uploaded once):

```text
POST /v1/jobs/prepare            -> proxy.mp4, shot sheet, optional Whisper transcript
POST /v1/jobs/<id>/voice         -> dubbed audio, timing report, ambiguous-shot tiebreak
POST /v1/jobs/<id>/render        -> final_dubbed.mp4 (+ optional timeline.otioz)
```

<details>
<summary><strong>DaVinci Resolve &amp; Premiere Pro export (<code>?nle_bundle=true</code>)</strong> — editable timeline, ProRes 4444 alpha mouth patches, 48 kHz stems</summary>

Exports `timeline.otioz` (self-contained 1-click Resolve bundle; on Mac App Store Resolve, move it into `~/Movies` first due to the macOS sandbox), `timeline.otio` (Resolve, Premiere 26+), and `timeline_fcp7.xml` (Resolve, Premiere 24/25+) conformed to source FPS: **V1** untouched master, **V2** trimmed ProRes 4444 (`yuva444p10le`) straight-alpha mouth patches per shot (`D` / `Shift+E` to toggle), **A1** 48 kHz 24-bit music/SFX stem, and **A2+** per-speaker dry dialogue stems across landscape, square, and vertical videos. Re-posting `dub_script.vtt` to `/voice` reuses cached voices and unchanged lines.

</details>

## Pipeline

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg" />
    <img alt="4-stage LibreDub pipeline on one 16 GB+ NVIDIA GPU: Prepare (4.4 GiB), Direct (coding agent, 0 GiB), Voice (OpenVoice v2 + Drama 3, 13.7–25.0 GiB), Lip-Sync & Export (TBDub + Wan2.2 VAE, 8.9–18.9 GiB)." src="assets/architecture-light.svg" width="100%" />
  </picture>
</p>

<details>
<summary><strong>Hardware auto-scaling &amp; end-to-end runtime (16–32 GB GPUs)</strong> — 2m 55s on RTX 5090, ~4m 43s on RTX 4090, ~7m 52s on RTX 5060 Ti</summary>

One sequential worker (`libredub/gpu/worker.py`) unloads weights between stages and auto-detects VRAM and compute capability (`libredub/gpu/profile.py`) with zero manual flags. End-to-end times below are measured on the 28 s *Tears of Steel* clip (fresh run, local GPU):

| GPU tier | Tested hardware | Auto-configured kernels & offloading | Peak VRAM | End-to-end (28s clip) |
|---|---|---|---:|---:|
| **32 GB+** (`sm_120`/`90`) | RTX 5090 | Drama 3 100% GPU (`moe_cpu=0`) · FP8 + Sage2++ · `chunk_t=4` | **24.98 GiB** *(S4: 18.9)* | **2m 55s** (~6.3× RT) |
| **24 GB Ada** (`sm_89`) | RTX 4090, L4 | Drama 3 `moe_cpu=10` + `mmap` · OV2 CPU · FP8 + Sage2++ · `chunk_t=2` | **20.70 GiB** *(S4: 15.3)* | **~4m 43s** (~10× RT) |
| **24 GB Ampere** (`sm_86`) | RTX 3090 | Drama 3 `moe_cpu=10` + `mmap` · OV2 CPU · INT8 W8A8 + Sage2 Triton · `chunk_t=2` | **20.75 GiB** | **~6m 36s** (~14× RT) |
| **16 GB** (`sm_86`/`89`/`120`) | RTX 5060 Ti | Drama 3 `moe_cpu=26` + `mmap` · `B=1` CFG · VAE↔DiT swap · `chunk_t=1` | **13.70 GiB** *(S4: 8.9)* | **~7m 52s** (~17× RT) |

</details>

### Current Stack

| Stage | Components |
|---|---|
| **Audio separation & ASR** | [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator) (BS-RoFormer + Mel-Band RoFormer), [Resemble-Enhance](https://huggingface.co/ResembleAI/resemble-enhance), optional [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) (`with_whisper=true`) |
| **Face tracking & ASD** | [RetinaFace-PyTorch](https://github.com/yakhyo/retinaface-pytorch), [OC-SORT](https://github.com/noahcao/OC_SORT), [Light-ASD](https://github.com/Junhua-Liao/Light-ASD) |
| **Direction & routing** | Your coding agent via [`AGENTS.md`](AGENTS.md) |
| **Voice cloning & TTS** | [OpenVoiceV2](https://huggingface.co/myshell-ai/OpenVoiceV2) ([code](https://github.com/myshell-ai/OpenVoice)), [Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3) ([Drama-3-GGUF](https://huggingface.co/Jmica/Drama-3-GGUF) via [audio.cpp](https://github.com/0xShug0/audio.cpp)) |
| **Neural lip-sync** | [TBDub](https://github.com/TaoLiveAIGC/TBDub) ([weights](https://huggingface.co/TaoLiveAIGC/TBDub)), [Wan2.2 VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B), [HuBERT](https://huggingface.co/facebook/hubert-large-ll60k), [SageAttention 2++](https://github.com/thu-ml/SageAttention) |

## Technical Notes

<details>
<summary><strong>Zero-bleed voice cloning (16–32 GB)</strong> — OpenVoice v2 timbre transfer + Drama 3 Q4_K</summary>

Direct cross-lingual cloning bleeds source accents into target speech, while FP8 Drama 3 (~46 GiB) OOMs consumer GPUs. LibreDub synthesizes a short native target-language anchor per speaker with Drama 3's default voice, transfers *only* the actor's timbre via **OpenVoice v2** (~131 MB) from calm denoised spans, and runs expressive synthesis on `audio.cpp` (`Q4_K` GGUF). All experts fit in VRAM on 32 GB cards (**24.98 GiB**, **5.4×** RT); 16–24 GB cards offload 10–26 MoE layers via `mmap` with OpenVoice v2 on CPU (**13.7–20.7 GiB**).

</details>

<details>
<summary><strong>Lip-sync optimization (2.08× faster)</strong> — 17-NFE DiT, FP8/INT8, SageAttention 2++, streaming VAE</summary>

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/lipsync-waterfall-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/lipsync-waterfall-light.svg" />
    <img alt="TBDub DiT latency per 5s clip on RTX 5090: 36-NFE BF16 13.37s; 25-NFE 7.96s; 17-NFE FP8 + SageAttention 2++ 6.91s; 17-NFE INT8 W8A8 + SageAttention 2++ 6.41s (2.08x faster)." src="assets/lipsync-waterfall-light.svg" width="100%" />
  </picture>
</p>

Dropping CFG branches as noise decays (`3→2→1` across 8 steps) cuts TBDub V1.1 from 36 to **17 NFEs** with 8% higher sharpness. `FastDiT` selects native FP8 (`sm_120`/`sm_89`) + SageAttention 2++ or INT8 W8A8 (`sm_86`) + Sage2 Triton (**6.41 s/clip** on RTX 5090, **10.2 s/clip** on RTX 4090), while chunked `Wan2.2_VAE` decoding + `B=1` sequential CFG keeps Stage 4 peak VRAM at **18.9 / 15.3 / 8.9 GiB** (32 / 24 / 16 GB).

</details>

<details>
<summary><strong>End-to-end timing breakdown</strong> — 14m 35s warm on 1× RTX 5090 (2m 20s 3-speaker 1080p)</summary>

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gantt-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/gantt-light.svg" />
    <img alt="End-to-end timing for a 2m 20s 3-speaker 1080p video on 1x RTX 5090 (14m 35s warm): Prepare 1m 20s, Direct 1m 13s, Voice 1m 22s, Face Route 8s, Lip-Sync 10m 29s, Remux 12s." src="assets/gantt-light.svg" width="100%" />
  </picture>
</p>

On a 2 m 20 s 3-speaker 1080p video (56 lip-sync clips), a warm run finishes in **14 m 35 s** (**~6.25 min/video min**, **5.16 active GPU min**). Stage 4 accounts for 72% of wall time (TBDub DiT `6 m 05 s`, `Wan2.2_VAE` `1 m 56 s`, NVENC `4.9 s`).

</details>

## License

Code in this repository is licensed under the MIT License ([LICENSE](LICENSE)). Downloaded model weights keep their own upstream licenses—notably [Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3) uses a community/research license with a commercial revenue threshold.
