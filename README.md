# DubSync Studio

Video dubbing with expressive voice cloning and neural lip-sync usually forces an expensive trade-off: commercial APIs charge $0.81–$4.89 per minute, while open-weight stacks split models across 80 GB datacenter GPUs.

Running the whole open stack—stem separation, active-speaker tracking, a 30B voice-cloning MoE, and a 5B diffusion lip-sync transformer—on one consumer 32 GB GPU runs out of memory before the second stage loads.

The goal of this project is fitting the entire multi-speaker dubbing and lip-sync pipeline onto a single local **NVIDIA RTX 5090 (32 GB)**—bringing cost down to **~$0.09/min** on a rented 5090 (or **~$0.025/min** API-only on your own hardware).

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-light.svg" />
    <img alt="All-in cost per minute of dubbed and lip-synced video across products: ElevenLabs v2.5 + Sync.so $4.89/min (off scale); HeyGen API Precision $1.50/min; Rask AI Creator Pro $0.99/min; HeyGen API Speed $0.81/min; DubSync Studio on a self-hosted RTX 5090 + Vertex AI $0.09/min." src="assets/benchmarks-light.svg" width="100%" />
  </picture>
</p>

<sub>Published API / plan rates vs. DubSync Studio on a ~$0.75/hr RTX 5090 plus ~$0.025/min Vertex AI (~$0.025/min API-only on your own local RTX 5090).</sub>

## Samples

English original stitched into Spanish and French dubs with neural lip-sync (*Tears of Steel*, 2 speakers):

https://github.com/user-attachments/assets/0caa81ae-5ec8-45f6-83c2-2b355209876a

Watch all 5 multi-speaker demos and provider comparisons (DubSync vs. HeyGen & ElevenLabs + Sync.so) on the [live showcase site](https://hectorrguez.github.io/dubsync-studio/).

## Quickstart

Run directly on a local RTX 5090 with Docker (weights download once into `./models` on first run):

```bash
docker run --rm --gpus all \
  -v "$PWD/models:/models" -v "$PWD:/work" \
  -e GOOGLE_CLOUD_PROJECT=your-gcp-project \
  -v "$HOME/.config/gcloud:/root/.config/gcloud:ro" \
  ghcr.io/hectorrguez/dubsync-studio:latest \
  dubsync /work/input.mp4 --src en --tgt es --out /work/outputs/demo
```

- **Keep a warm worker between runs:** start `docker run --rm --gpus all -p 127.0.0.1:8080:8080 -v "$PWD/models:/models" ghcr.io/hectorrguez/dubsync-studio:latest`, then run `pip install -e .` and `dubsync input.mp4 --worker-url http://127.0.0.1:8080 --src en --tgt es`.
- **Build locally from source:** `docker build -t ghcr.io/hectorrguez/dubsync-studio:latest .`

### Editor / NLE Workflow (DaVinci Resolve & Adobe Premiere Pro)

Edit the translated script before rendering and export an uncompressed multi-track timeline bundle instead of a single baked MP4:

```bash
# 1. Generate a standard editable WebVTT script (`dub_script.vtt`) with speaker clone refs & emotion notes
dubsync input.mov --src en --tgt es --plan-only --out outputs/demo

# 2. Edit lines, speaker voice cues, or clone ref ranges in `outputs/demo/dub_script.vtt`,
#    then render + export the NLE bundle (re-running only re-synthesizes edited lines)
dubsync input.mov --script outputs/demo/dub_script.vtt --nle-bundle --out outputs/demo
```

`--nle-bundle` creates `nle_bundle/` containing:
- **`timeline.otio`** (native import in **DaVinci Resolve Free & Studio** and **Premiere Pro 26+**) and **`timeline_fcp7.xml`** (**Resolve** and **Premiere Pro 24/25+**) conformed to the source frame rate.
- **V1:** untouched original master · **V2:** trimmed **ProRes 4444 (`yuva444p10le`)** straight-alpha mouth-patch overlays per lip-synced shot (toggle any shot off with `D` in Resolve / `Shift+E` in Premiere).
- **A1:** clean 48 kHz 24-bit music/SFX stem · **A2+:** per-speaker dry dialogue clips placed at exact timestamps (plus continuous per-speaker stems in `media/stems/`).
- Works natively across landscape (`16:9`, `2.40:1`), square (`1:1`), and vertical (`9:16`) videos and containers (`.mp4`, `.mov`, `.mkv`, `.webm`).


## Details

- [1. Pipeline](#1-pipeline)
- [2. Fitting the voice in 32 GB](#2-fitting-the-voice-in-32-gb)
- [3. Fitting lip-sync in 32 GB](#3-fitting-lip-sync-in-32-gb)
- [4. Stage breakdown](#4-stage-breakdown)

## 1. Pipeline

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg" />
    <img alt="5-stage DubSync Studio pipeline on a single RTX 5090 32 GB GPU plus Vertex AI: Stage 1 Prepare (4.4 GiB VRAM), Stage 2 Direct on Vertex AI (0 GiB), Stage 3 Voice with OpenVoice v2 and audio.cpp Drama 3 (24.98 GiB), Stage 4 Route (0 GiB), Stage 5 Lip-Sync with TBDub 17-NFE DiT and Wan2.2 VAE (18.9 GiB)." src="assets/architecture-light.svg" width="100%" />
  </picture>
</p>

An MP4 enters and a lip-synced MP4 with soft subtitles (or an optional DaVinci Resolve / Premiere Pro NLE bundle) leaves. One worker process (`dubsync/gpu/worker.py`) runs every GPU stage sequentially and unloads weights between stages, keeping peak VRAM under 25 GiB. Stage 1 separates vocals, background, and room noise (RoFormer + BF16 Resemble-Enhance), builds dual-threshold hysteresis vocal activity windows that preserve soft laughs and vocal reactions next to loud shouting, and tracks faces and lip activity at 25 fps (RetinaFace-R34 + OC-SORT + Light-ASD). Stage 2 sends a proxy to Vertex AI Gemini 4 Hydrogen for speaker-aware translation, vocal reaction tagging (`<laugh>`, `<chuckle>`, `<sigh>`), and syllable-budgeted phrasing. Stage 3 synthesizes voices, Stage 4 routes spans to face tracks via Light-ASD (escalating only ambiguous shots to Hydrogen Vision), and Stage 5 renders lip-sync and remuxes audio.

| Stage | One job | Start reading at |
|---|---|---|
| 1 Prepare | Split voices from background, track faces | `stage1_prepare/gpu_stems.py`, `gpu_active_speaker.py` |
| 2 Direct | Turn the clip into a timed, cast, translated script (one Vertex call) | `stage2_direct/director.py` |
| 3 Voice | Turn the script into mixed audio | `stage3_voice/synthesize.py` |
| 4 Route | Decide which face says which line | `stage4_route/route.py` |
| 5 Lip-Sync | Re-render the mouths and remux | `stage5_lipsync/gpu_tbdub.py` |

`dubsync/pipeline.py` calls them in that order, one function per stage. Each output folder caches cloned voices, spoken lines, and timing rewrites under `voice/`, so `--script` re-runs pay only for what you edited. Delete `voice/anchor_cache/` to get a fresh take of a voice.

## 2. Fitting the voice in 32 GB

Fish Audio Drama 3 needs ~46 GiB in FP8, which OOMs a 32 GB card on load, and direct cross-lingual cloning bleeds the source accent into the target language.

We prevent accent bleed by generating one native target-language anchor per speaker and transferring only the actor's timbre with MIT OpenVoice v2 (~131 MB VRAM), selecting calm baseline speaker references (filtering out shouting, vocal spikes, and cross-speaker overlap) from the 3-pass denoised vocal stem so neither background noise nor shouted pitch shifts bias the cloned voice. Synthesis runs on `audio.cpp` (`Q4_K` GGUF with FP32 MoE routers and BF16 head): all experts fit on GPU in **24.98 GiB**, boot in **9.6 s** (`threads=16`), and run at **5.4×** real time.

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
