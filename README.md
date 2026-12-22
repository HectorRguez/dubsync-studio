# LibreDub

Open-source single-GPU pipeline for multi-speaker video dubbing, zero-accent-bleed voice cloning, neural lip-sync, and DaVinci Resolve / Premiere Pro timeline export—driven by your coding agent with **zero external LLM API keys**.

Commercial dubbing APIs charge **$0.81–$6.89/min**, while open-weight stacks split models across 80 GB datacenter GPUs. LibreDub fits the entire open stack—stem separation, active-speaker tracking, a 30B voice-cloning MoE, and a 5B diffusion lip-sync transformer—onto one **16 GB+ NVIDIA GPU** (**RTX 5060 Ti / 4080 / 3090 / 4090 / 5090 / L4**) and lets **your coding agent** (Claude Code, Codex, Antigravity, Cursor) direct the dubbing, refine timing, and resolve ambiguous faces directly.

- **On a rented Vast.ai GPU:** **~$0.03–$0.06/min** GPU-only (**$0** external LLM API cost; verified **$0.030/min** on a $0.14/hr RTX 5060 Ti 16 GB).
- **On your own 16 GB+ NVIDIA GPU:** **$0/min**.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-light.svg" />
    <img alt="All-in cost per minute of dubbed and lip-synced video across products: ElevenLabs v2.5 + Sync.so Pro $6.89/min (off scale); ElevenLabs v2.5 + Sync.so $4.89/min (off scale); ElevenLabs Native Lipsync $3.80/min (off scale); HeyGen API Precision $1.50/min; Rask AI Creator Pro $0.99/min; HeyGen API Speed $0.81/min; LibreDub on Vast.ai GPU with no API key ~$0.03–$0.06/min." src="assets/benchmarks-light.svg" width="100%" />
  </picture>
</p>

<sub>Published API / plan rates vs. LibreDub (historical showcase comparison clips measured on RTX 5090 + API director at $0.09/min; agent-driven mode runs at ~$0.03–$0.06/min GPU-only on Vast.ai with $0 API keys, or $0/min on your own GPU).</sub>

## Samples

English original stitched into Spanish and French dubs with neural lip-sync (*Tears of Steel*, 2 speakers):

https://github.com/user-attachments/assets/0caa81ae-5ec8-45f6-83c2-2b355209876a

Watch all 5 multi-speaker demos and provider comparisons (LibreDub vs. HeyGen & ElevenLabs + Sync.so) on the [live showcase site](https://hectorrguez.github.io/libredub/).

## Quickstart (Coding Agent — Zero API Keys)

Clone the repo and open **Claude Code**, **Codex**, **Antigravity**, or **Cursor** inside it (they read [`AGENTS.md`](AGENTS.md) automatically—no global installers or third-party registries):

```bash
git clone https://github.com/HectorRguez/libredub
cd libredub
```

Then prompt your agent:

> *Dub `film.mp4` into Spanish and export a DaVinci Resolve timeline.*

Prefer installing the pure-Python CLI once so your agent can run it from any folder?
```bash
pip install git+https://github.com/HectorRguez/libredub.git
libredub guide   # prints the exact same workflow as AGENTS.md
```

What [`AGENTS.md`](AGENTS.md) guides your agent to do:
1. **Hardware routing:** uses your local 16 GB+ NVIDIA GPU via Docker if present—or asks before renting a cheap **Vast.ai** GPU (`$0.14–$0.75/hr`), tunnels the worker over SSH, and destroys the instance as soon as the render finishes.
2. **Self-selecting audio ears:** agents with native audio/video (e.g. Gemini / Antigravity) watch `proxy.mp4` directly (0 extra weights); text+image agents (e.g. Claude Code, Codex) pass `--with-whisper` to run local `whisper-large-v3-turbo` on music-stripped vocals plus deterministic **vocal-tail detection** (flagging untranscribed laughs and chuckles with zero extra models).
3. **Zero external API keys:** your agent authors `dub_script.vtt`, refines only the lines flagged in `voice/timing_report.json`, resolves any `ambiguous_shots.jpg` directly, and Stage 3 synthesizes native voice anchors directly with **Fish Audio Drama 3**'s default voice + **OpenVoice v2** timbre transfer (no extra TTS model required).

### Composable CLI Stages (used by your agent)

```bash
# 1. Separate stems, track faces, write proxy.mp4 (add --with-whisper for text+image agents)
libredub prepare film.mp4 --out outputs/demo --src en [--with-whisper]

# 2. Synthesize voices from your agent-authored dub_script.vtt (zero API keys via Drama 3 + OpenVoice v2)
libredub voice film.mp4 --script outputs/demo/dub_script.vtt --out outputs/demo

# 3. Render lip-sync, remux audio + subtitles, and optionally export a Resolve / Premiere bundle
libredub render film.mp4 --out outputs/demo [--nle-bundle]
```

### Editor / NLE Workflow (DaVinci Resolve & Adobe Premiere Pro)

Ask your agent to show `dub_script.vtt` for review before rendering, or request an editable DaVinci Resolve / Premiere Pro timeline (`--nle-bundle`) instead of a single baked MP4. Re-running `libredub voice` after script edits reuses cached voices and unedited lines.

`--nle-bundle` creates `nle_bundle/` containing:
- **`timeline.otio`** (native import in **DaVinci Resolve Free & Studio** and **Premiere Pro 26+**) and **`timeline_fcp7.xml`** (**Resolve** and **Premiere Pro 24/25+**) conformed to the source frame rate.
- **V1:** untouched original master · **V2:** trimmed **ProRes 4444 (`yuva444p10le`)** straight-alpha mouth-patch overlays per lip-synced shot (toggle any shot off with `D` in Resolve / `Shift+E` in Premiere).
- **A1:** clean 48 kHz 24-bit music/SFX stem · **A2+:** per-speaker dry dialogue clips placed at exact timestamps (plus continuous per-speaker stems in `media/stems/`).
- Works natively across landscape (`16:9`, `2.40:1`), square (`1:1`), and vertical (`9:16`) videos and containers (`.mp4`, `.mov`, `.mkv`, `.webm`).


## Details

- [1. Pipeline & hardware auto-scaling](#1-pipeline--hardware-auto-scaling)
- [2. Zero-bleed voice cloning (16–32 GB)](#2-zero-bleed-voice-cloning-1632-gb)
- [3. Fitting lip-sync in 16–32 GB](#3-fitting-lip-sync-in-1632-gb)
- [4. Stage breakdown](#4-stage-breakdown)

## 1. Pipeline & hardware auto-scaling

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg" />
    <img alt="4-stage LibreDub pipeline on a single 16 GB+ NVIDIA GPU driven by your coding agent: Prepare (4.4 GiB VRAM), Direct (coding agent, 0 GiB), Voice with OpenVoice v2 and audio.cpp Drama 3 (13.7–25.0 GiB), Lip-Sync and Export with TBDub 17-NFE DiT and Wan2.2 VAE (8.9–18.9 GiB)." src="assets/architecture-light.svg" width="100%" />
  </picture>
</p>

An MP4 enters and a lip-synced MP4 with soft subtitles (or an optional DaVinci Resolve / Premiere Pro NLE bundle) leaves. One worker process (`libredub/gpu/worker.py`) runs every GPU stage sequentially, unloads weights between stages, and auto-detects VRAM and CUDA compute capability (`libredub/gpu/profile.py`) so every tier runs losslessly with zero manual flags:

| GPU tier | Tested hardware | Auto-configured kernels & offloading | Measured peak VRAM |
|---|---|---|---:|
| **32 GB+** (`sm_120`, `sm_90`) | RTX 5090 (32 GB) | Drama 3 100% GPU (`moe_cpu=0`) · FP8 + SageAttention 2++ · `chunk_t=4` | **24.98 GiB** *(Stage 4: 18.9 GiB)* |
| **24 GB Ada** (`sm_89`) | RTX 4090 (24 GB), L4 | Drama 3 `moe_cpu=10` + `mmap` · OV2 on CPU · FP8 + Sage2++ · `chunk_t=2` | **20.7 GiB** *(Stage 4: 15.3 GiB)* |
| **24 GB Ampere** (`sm_86`) | RTX 3090 (24 GB) | Drama 3 `moe_cpu=10` + `mmap` · OV2 on CPU · INT8 W8A8 + Sage2 Triton · `chunk_t=2` | **20.75 GiB** |
| **16 GB** (`sm_86`/`89`/`120`) | RTX 5060 Ti (16 GB) | Drama 3 `moe_cpu=26` + `mmap` · `B=1` sequential CFG · VAE↔DiT CPU swap · `chunk_t=1` | **13.70 GiB** *(Stage 4 DiT: 7.6 GiB, VAE: 8.9 GiB)* |

1. **Prepare** — 3-pass vocal/music/crowd/noise separation, dual-threshold hysteresis vocal windows (preserving soft laughs and vocal reactions next to loud shouting), 25 fps face tracking with active-speaker scoring, and optional `Whisper large-v3-turbo` ASR (`--with-whisper`, for agents without native audio input).
2. **Direct** — Your coding agent reads `proxy.mp4` (or `transcript.json` + `contact_sheet.jpg`), translates to syllable budget, casts each speaker, picks calm baseline clone references, and tags delivery cues (`<laugh>`, `<chuckle>`, `<sigh>`).
3. **Voice** — Native target-language anchors via **Fish Audio Drama 3**'s default voice + **OpenVoice v2** zero-accent-bleed timbre transfer, expressive synthesis in **Drama 3**, loudness-balanced mixing with a vocal-over-BG intelligibility floor, plus `timing_report.json` and `ambiguous_shots.jpg` for agent review.
4. **Lip-Sync & Export** — Automatic Light-ASD face matching (plus any agent `face_overrides.json`), scheduled 17-NFE diffusion lip-sync, audio remux, and optional NLE bundle export.

Each output folder caches cloned voices and spoken lines under `voice/`, so re-running `libredub voice` after editing `dub_script.vtt` pays only for what you edited (delete `voice/anchor_cache/` for a fresh voice take).

### Current stack

- **Music, crowd & noise separation (+ optional ASR):** [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator) (BS-RoFormer + Mel-Band RoFormer), [Resemble-Enhance](https://huggingface.co/ResembleAI/resemble-enhance), and optional [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) (Stage 1 `--with-whisper` for agents without native audio)
- **Face detection, tracking & active-speaker scoring:** [RetinaFace-PyTorch](https://github.com/yakhyo/retinaface-pytorch), [OC-SORT](https://github.com/noahcao/OC_SORT), and [Light-ASD](https://github.com/Junhua-Liao/Light-ASD)
- **Translation, casting & delivery tags:** Your coding agent via [`AGENTS.md`](AGENTS.md) / `libredub guide`
- **Voice cloning & dubbing:** [OpenVoiceV2](https://huggingface.co/myshell-ai/OpenVoiceV2) ([code](https://github.com/myshell-ai/OpenVoice) — timbre transfer to eliminate accent bleed) and [Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3) ([Q4_K GGUF](https://huggingface.co/Jmica/Drama-3-GGUF) via [audio.cpp](https://github.com/0xShug0/audio.cpp))
- **Lip-sync:** [TBDub](https://github.com/TaoLiveAIGC/TBDub) ([weights](https://huggingface.co/TaoLiveAIGC/TBDub)), [Wan2.2 VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B), [HuBERT](https://huggingface.co/facebook/hubert-large-ll60k), and [SageAttention 2++](https://github.com/thu-ml/SageAttention)

## 2. Zero-bleed voice cloning (16–32 GB)

Direct cross-lingual voice cloning (feeding an English actor's voice straight into a multilingual TTS model) bleeds the source accent into the target language—softening Spanish trilled `r`s or French vowels—while Fish Audio Drama 3 needs ~46 GiB in FP8, which OOMs consumer cards on load.

We solve accent bleed with a two-step anchor built around MIT **[OpenVoiceV2](https://huggingface.co/myshell-ai/OpenVoiceV2)** (~131 MB): first we generate one short native target-language anchor per speaker (locking authentic native phonetics and cadence), then **OpenVoice v2** transfers *only* the original actor's vocal timbre onto that native anchor using calm baseline reference windows selected from the 3-pass denoised vocal stem (filtering out shouting, vocal spikes, and cross-speaker overlap so neither background noise nor shouted pitch shifts bias the clone). That timbre-matched native anchor then drives expressive multilingual synthesis on [`audio.cpp`](https://github.com/0xShug0/audio.cpp) running **[Drama 3](https://huggingface.co/Jmica/Drama-3-GGUF)** (`Q4_K` GGUF with FP32 MoE routers and BF16 head): on 32 GB cards all experts stay on GPU (**24.98 GiB**, **9.6 s** cold boot, **5.4×** real time); on 24 GB and 16 GB cards `libredub` automatically offloads 10–26 MoE expert layers via read-only `mmap` (`moe_cpu_expert_mmap=true`) and runs OpenVoice v2 on CPU (~1.5 s, 0 VRAM) so peak VRAM drops to **20.7 GiB** (24 GB) and **13.7 GiB** (16 GB) using the exact same weights.

## 3. Fitting lip-sync in 16–32 GB

Baseline 12-step TBDub V1.1 runs 36 DiT evaluations per 5-second clip in BF16: **13.37 s/clip** on RTX 5090.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/lipsync-waterfall-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/lipsync-waterfall-light.svg" />
    <img alt="Stage 4 TBDub DiT latency per 5-second clip on RTX 5090: T12_B3 36-NFE BF16 baseline 13.37 s/clip; T12 25-NFE scheduled 7.96 s/clip; T8 17-NFE FP8 + SageAttention 2++ 6.91 s/clip; T8 17-NFE INT8 W8A8 + SageAttention 2++ 6.41 s/clip (2.08x faster)." src="assets/lipsync-waterfall-light.svg" width="100%" />
  </picture>
</p>

Dropping CFG branches as noise decays (`3→2→1` across 8 shifted steps) cuts evaluations from 36 to **17 NFEs** with 8% higher facial sharpness. `FastDiT` automatically picks native FP8 rowwise (`torch._scaled_mm`) + `SageAttention 2++` on Blackwell/Ada (`sm_120`/`sm_89`) or Ampere `INT8 W8A8` (`torch._int_mm`) + `SageAttention 2` Triton on `sm_86`, compiled via a single shared `torch.compile` block kernel (**6.41 s/clip** on RTX 5090, **10.2 s/clip** on RTX 4090). Streaming `Wan2.2_VAE` decoding (`chunk_t=4` on 32 GB, `chunk_t=2` on 24 GB, `chunk_t=1` + VAE↔DiT CPU swap + mathematically identical `B=1` sequential CFG on 16 GB) keeps Stage 4 peak VRAM at **18.9 GiB** (32 GB), **15.3 GiB** (24 GB), and **8.9 GiB** (16 GB).

## 4. Stage breakdown

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gantt-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/gantt-light.svg" />
    <img alt="End-to-end Gantt stage breakdown for a 2m 20s 3-speaker 1080p video on 1x RTX 5090 (14m 35s warm wall clock, 6.25 min per video min): Stage 1 Prepare 1m 20s (GPU 4.4 GiB); Stage 2 Direct 1m 13s (coding agent); Stage 3 Voice 1m 22s (GPU 24.98 GiB); Face Route 8s; Stage 4 Lip-Sync 10m 29s (TBDub DiT 6m 05s, Wan2.2 VAE 1m 56s, I/O and NVENC 2m 28s, GPU 18.9 GiB); Remux 12s (CPU FFmpeg)." src="assets/gantt-light.svg" width="100%" />
  </picture>
</p>

On a 2 m 20 s three-speaker 1080p podcast (56 lip-sync clips), the warm end-to-end run finishes in **14 m 35 s** (**~6.25 min per minute of video**, **5.16 active GPU min**). Stage 4 lip-sync accounts for 72% of total wall time (TBDub DiT `6 m 05 s`, `Wan2.2_VAE` `1 m 56 s`, Blackwell `h264_nvenc` `4.9 s`).


## License

Code in this repository is licensed under Apache-2.0 ([LICENSE](LICENSE)). Third-party model weights and upstream libraries carry their own licenses; see [LICENSES.md](LICENSES.md) before commercial redistribution.
