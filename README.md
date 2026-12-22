# LibreDub

Video dubbing with expressive voice cloning and neural lip-sync usually forces an expensive trade-off: commercial APIs charge $0.81–$4.89 per minute, while open-weight stacks split models across 80 GB datacenter GPUs.

Running the whole open stack—stem separation, active-speaker tracking, a 30B voice-cloning MoE, and a 5B diffusion lip-sync transformer—on one consumer 32 GB GPU runs out of memory before the second stage loads.

The goal of this project is fitting the entire multi-speaker dubbing and lip-sync pipeline onto a single local **NVIDIA RTX 5090 (32 GB)**—bringing cost down to **~$0.09/min** on a rented 5090 (or **~$0.025/min** API-only on your own hardware).

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-light.svg" />
    <img alt="All-in cost per minute of dubbed and lip-synced video across products: ElevenLabs v2.5 + Sync.so $4.89/min (off scale); HeyGen API Precision $1.50/min; Rask AI Creator Pro $0.99/min; HeyGen API Speed $0.81/min; LibreDub on a self-hosted RTX 5090 + Vertex AI $0.09/min." src="assets/benchmarks-light.svg" width="100%" />
  </picture>
</p>

<sub>Published API / plan rates vs. LibreDub on a ~$0.75/hr RTX 5090 plus ~$0.025/min Vertex AI (~$0.025/min API-only on your own local RTX 5090).</sub>

## Samples

English original stitched into Spanish and French dubs with neural lip-sync (*Tears of Steel*, 2 speakers):

https://github.com/user-attachments/assets/0caa81ae-5ec8-45f6-83c2-2b355209876a

Watch all 5 multi-speaker demos and provider comparisons (LibreDub vs. HeyGen & ElevenLabs + Sync.so) on the [live showcase site](https://hectorrguez.github.io/libredub/).

## Quickstart

Install the `libredub` launcher (~11 GB Docker image; ~45 GB of model weights download once into `~/.cache/libredub/models` on first run):

```bash
curl -fsSL https://hectorrguez.github.io/libredub/install.sh | sh
export OPENROUTER_API_KEY=sk-or-...
libredub film.mp4 --src en --tgt es
```

Or run Docker directly on a local RTX 5090 (weights download once into `./models`):

```bash
docker run --rm --gpus all \
  -v "$PWD/models:/models" -v "$PWD:/work" \
  -e OPENROUTER_API_KEY="$OPENROUTER_API_KEY" \
  ghcr.io/hectorrguez/dubsync-studio:latest \
  libredub /work/input.mp4 --src en --tgt es --out /work/outputs/demo
```

- **Any OpenAI-compatible endpoint:** set `LIBREDUB_LLM_BASE_URL`, `LIBREDUB_LLM_API_KEY` (or `OPENAI_API_KEY`), and `LIBREDUB_LLM_MODEL` (defaults to `google/gemini-4-hydrogen` on OpenRouter). Native voice anchors use `LIBREDUB_ANCHOR_MODEL` (`openai/gpt-audio-mini` on OpenRouter) or any `/audio/speech` server via `LIBREDUB_TTS_BASE_URL`.
- **Optional Vertex AI:** if you prefer GCP instead of OpenRouter, set `GOOGLE_CLOUD_PROJECT` and mount `~/.config/gcloud`—no extra flags needed.
- **Keep a warm worker between runs:** start `docker run --rm --gpus all -p 127.0.0.1:8080:8080 -v "$PWD/models:/models" ghcr.io/hectorrguez/dubsync-studio:latest`, then run `pip install -e .` and `libredub input.mp4 --worker-url http://127.0.0.1:8080 --src en --tgt es`.
- **Build locally from source:** `docker build -t ghcr.io/hectorrguez/dubsync-studio:latest .`

### Editor / NLE Workflow (DaVinci Resolve & Adobe Premiere Pro)

Edit the translated script before rendering and export an uncompressed multi-track timeline bundle instead of a single baked MP4:

```bash
# 1. Generate a standard editable WebVTT script (`dub_script.vtt`) with speaker clone refs & emotion notes
libredub input.mov --src en --tgt es --plan-only --out outputs/demo

# 2. Edit lines, speaker voice cues, or clone ref ranges in `outputs/demo/dub_script.vtt`,
#    then render + export the NLE bundle (re-running only re-synthesizes edited lines)
libredub input.mov --script outputs/demo/dub_script.vtt --nle-bundle --out outputs/demo
```

`--nle-bundle` creates `nle_bundle/` containing:
- **`timeline.otio`** (native import in **DaVinci Resolve Free & Studio** and **Premiere Pro 26+**) and **`timeline_fcp7.xml`** (**Resolve** and **Premiere Pro 24/25+**) conformed to the source frame rate.
- **V1:** untouched original master · **V2:** trimmed **ProRes 4444 (`yuva444p10le`)** straight-alpha mouth-patch overlays per lip-synced shot (toggle any shot off with `D` in Resolve / `Shift+E` in Premiere).
- **A1:** clean 48 kHz 24-bit music/SFX stem · **A2+:** per-speaker dry dialogue clips placed at exact timestamps (plus continuous per-speaker stems in `media/stems/`).
- Works natively across landscape (`16:9`, `2.40:1`), square (`1:1`), and vertical (`9:16`) videos and containers (`.mp4`, `.mov`, `.mkv`, `.webm`).


## Details

- [1. Pipeline](#1-pipeline)
- [2. Zero-bleed voice cloning in 32 GB](#2-zero-bleed-voice-cloning-in-32-gb)
- [3. Fitting lip-sync in 32 GB](#3-fitting-lip-sync-in-32-gb)
- [4. Stage breakdown](#4-stage-breakdown)

## 1. Pipeline

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg" />
    <img alt="LibreDub pipeline on a single RTX 5090 32 GB GPU plus Vertex AI: Prepare (4.4 GiB VRAM), Direct on Vertex AI (0 GiB), Voice with OpenVoice v2 and audio.cpp Drama 3 (24.98 GiB), Lip-Sync with TBDub 17-NFE DiT and Wan2.2 VAE (18.9 GiB)." src="assets/architecture-light.svg" width="100%" />
  </picture>
</p>

An MP4 enters and a lip-synced MP4 with soft subtitles (or an optional DaVinci Resolve / Premiere Pro NLE bundle) leaves. One worker process (`libredub/gpu/worker.py`) runs every GPU stage sequentially and unloads weights between stages, keeping peak VRAM under 25 GiB:

1. **Prepare** — 3-pass vocal/music/crowd/noise separation, dual-threshold hysteresis vocal windows (preserving soft laughs and vocal reactions next to loud shouting), and 25 fps face tracking with active-speaker scoring.
2. **Direct** — Multimodal translation with speaker casting, calm baseline clone references, vocal reaction tags (`<laugh>`, `<chuckle>`, `<sigh>`), and syllable-budgeted phrasing.
3. **Voice** — Native target-language anchors with **OpenVoice v2** zero-accent-bleed timbre transfer, expressive synthesis in **Fish Audio Drama 3**, and loudness-balanced mixing with a local vocal-over-BG intelligibility floor.
4. **Lip-Sync & Export** — Automatic active-speaker face matching (overlapping in the background behind Voice), scheduled 17-NFE diffusion lip-sync, audio remux, and optional NLE bundle export.

Each output folder caches cloned voices, spoken lines, and timing rewrites under `voice/`, so `--script` re-runs pay only for what you edited (delete `voice/anchor_cache/` for a fresh voice take).

### Current stack

- **Music, crowd & noise separation:** [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator) (BS-RoFormer + Mel-Band RoFormer) and [Resemble-Enhance](https://huggingface.co/ResembleAI/resemble-enhance)
- **Face detection, tracking & active-speaker scoring:** [RetinaFace-PyTorch](https://github.com/yakhyo/retinaface-pytorch), [OC-SORT](https://github.com/noahcao/OC_SORT), and [Light-ASD](https://github.com/Junhua-Liao/Light-ASD)
- **Transcription, translation, casting & vocal cues:** Gemini 4 Hydrogen via OpenRouter, any OpenAI-compatible multimodal endpoint, or Vertex AI
- **Voice cloning & dubbing:** [OpenVoiceV2](https://huggingface.co/myshell-ai/OpenVoiceV2) ([code](https://github.com/myshell-ai/OpenVoice) — timbre transfer to eliminate accent bleed) and [Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3) ([Q4_K GGUF](https://huggingface.co/Jmica/Drama-3-GGUF) via [audio.cpp](https://github.com/0xShug0/audio.cpp))
- **Lip-sync:** [TBDub](https://github.com/TaoLiveAIGC/TBDub) ([weights](https://huggingface.co/TaoLiveAIGC/TBDub)), [Wan2.2 VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B), [HuBERT](https://huggingface.co/facebook/hubert-large-ll60k), and [SageAttention 2++](https://github.com/thu-ml/SageAttention)

## 2. Zero-bleed voice cloning in 32 GB

Direct cross-lingual voice cloning (feeding an English actor's voice straight into a multilingual TTS model) bleeds the source accent into the target language—softening Spanish trilled `r`s or French vowels—while Fish Audio Drama 3 needs ~46 GiB in FP8, which OOMs a 32 GB card on load.

We solve accent bleed with a two-step anchor built around MIT **[OpenVoiceV2](https://huggingface.co/myshell-ai/OpenVoiceV2)** (~131 MB VRAM): first we generate one short native target-language anchor per speaker (locking authentic native phonetics and cadence), then **OpenVoice v2** transfers *only* the original actor's vocal timbre onto that native anchor using calm baseline reference windows selected from the 3-pass denoised vocal stem (filtering out shouting, vocal spikes, and cross-speaker overlap so neither background noise nor shouted pitch shifts bias the clone). That timbre-matched native anchor then drives expressive multilingual synthesis on [`audio.cpp`](https://github.com/0xShug0/audio.cpp) running **[Drama 3](https://huggingface.co/Jmica/Drama-3-GGUF)** (`Q4_K` GGUF with FP32 MoE routers and BF16 head): all experts fit on GPU in **24.98 GiB**, boot in **9.6 s** (`threads=16`), and run at **5.4×** real time.

## 3. Fitting lip-sync in 32 GB

Baseline 12-step TBDub V1.1 runs 36 DiT evaluations per 5-second clip in BF16: **13.37 s/clip** on RTX 5090.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/lipsync-waterfall-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/lipsync-waterfall-light.svg" />
    <img alt="Stage 5 TBDub DiT latency per 5-second clip on RTX 5090: T12_B3 36-NFE BF16 baseline 13.37 s/clip; T12 25-NFE scheduled 7.96 s/clip; T8 17-NFE FP8 + SageAttention 2++ 6.91 s/clip; T8 17-NFE INT8 W8A8 + SageAttention 2++ 6.41 s/clip (2.08x faster)." src="assets/lipsync-waterfall-light.svg" width="100%" />
  </picture>
</p>

Dropping CFG branches as noise decays (`3→2→1` across 8 shifted steps) cuts evaluations from 36 to **17 NFEs** with 8% higher facial sharpness. Quantizing linear layers to cuBLASLt `INT8 W8A8`, switching self-attention to `SageAttention 2++`, and compiling with `torch.compile` brings the DiT down to **6.41 s/clip** (**2.08×** faster). Decoding through `Wan2.2_VAE` in `chunk_t=4` slices adds **2.25 s/clip** while keeping peak VRAM at **18.9 GiB**.

## 4. Stage breakdown

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gantt-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/gantt-light.svg" />
    <img alt="End-to-end Gantt stage breakdown for a 2m 20s 3-speaker 1080p video on 1x RTX 5090 (14m 35s warm wall clock, 6.25 min per video min): Stage 1 Prepare 1m 20s (GPU 4.4 GiB); Stage 2 Direct 1m 13s (Vertex AI); Stage 3 Voice 1m 22s (GPU 24.98 GiB); Stage 4 Route 8s running in parallel behind Stage 3; Stage 5 Lip-Sync 10m 29s (TBDub DiT 6m 05s, Wan2.2 VAE 1m 56s, I/O and NVENC 2m 28s, GPU 18.9 GiB); Stage 5b Remux 12s (CPU FFmpeg)." src="assets/gantt-light.svg" width="100%" />
  </picture>
</p>

On a 2 m 20 s three-speaker 1080p podcast (56 lip-sync clips), the warm end-to-end run finishes in **14 m 35 s** (**~6.25 min per minute of video**, **5.16 active GPU min**). Stage 4 routing runs in parallel behind Stage 3 voice synthesis, and Stage 5 lip-sync accounts for 72% of total wall time (TBDub DiT `6 m 05 s`, `Wan2.2_VAE` `1 m 56 s`, Blackwell `h264_nvenc` `4.9 s`).


## License

Code in this repository is licensed under Apache-2.0 ([LICENSE](LICENSE)). Third-party model weights and upstream libraries carry their own licenses; see [LICENSES.md](LICENSES.md) before commercial redistribution.
