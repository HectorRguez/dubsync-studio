# LibreDub

Open-source multi-speaker video dubbing, voice cloning, lip-sync, and DaVinci Resolve / Premiere Pro timeline export. Runs on a single 16 GB+ NVIDIA GPU (RTX 30-series or newer).

See all demos and comparisons [here](https://hectorrguez.github.io/libredub/).

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-light.svg" />
    <img alt="Cost per minute of dubbed and lip-synced video on a linear $0 to $4 scale: ElevenLabs Native Lipsync $3.80/min, HeyGen Precision $1.50/min, Rask AI Creator Pro $0.99/min, HeyGen Speed $0.81/min, LibreDub ~$0.06/min warm GPU runtime on Vast.ai." src="assets/benchmarks-light.svg" width="100%" />
  </picture>
</p>

https://github.com/user-attachments/assets/553bb0de-3fac-430a-960d-9d0788e79b78

## Quickstart

### With a coding agent

Paste this into **Claude Code**, **Codex**, **Antigravity**, or **Cursor**. Your agent reads [`AGENTS.md`](AGENTS.md), starts the Docker GPU worker locally or on Vast.ai, and runs each stage:

```text
Clone https://github.com/HectorRguez/libredub, read AGENTS.md, and dub film.mp4 into Spanish.
```

> [!WARNING]
> For the orchestration, models with native audio processing work best. They can hear the tone, pauses and laughs of the original and direct the new voices to match. Models without it work from a transcript and still frames, so the dub can lose some of that expression.

Ask your agent to include a **DaVinci Resolve / Premiere Pro timeline** if you want an editable project (`timeline.otioz`, `timeline.otio`, or FCP7 XML) with the untouched original video on V1, per-shot lip-sync overlays on V2, and separate music/SFX and per-speaker dialogue tracks.

### Direct Docker worker (no coding agent required)

Start the local GPU container and drive the HTTP API (`/v1/jobs/prepare`, `/v1/jobs/<id>/voice`, `/v1/jobs/<id>/render`) with `curl` and a standard WebVTT script (`dub_script.vtt`):

```bash
docker run -d --rm --name libredub-worker --gpus all \
  -p 127.0.0.1:8080:8080 \
  -v "$HOME/.cache/libredub/models:/models" \
  ghcr.io/hectorrguez/libredub:latest
```

See [`AGENTS.md`](AGENTS.md) for the exact HTTP endpoints, WebVTT cue format, and Vast.ai setup.

## Architecture

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg" />
    <img alt="4-stage LibreDub pipeline on one 16 GB+ NVIDIA GPU: Prepare (4.4 GiB), Direct (coding agent or manual WebVTT, 0 GiB), Voice (OpenVoice v2 and Drama 3, 13.7 to 25.0 GiB), Lip-Sync and Export (TBDub and Wan2.2, 8.9 to 18.9 GiB)." src="assets/architecture-light.svg" width="100%" />
  </picture>
</p>

Memory usage and model offloading adjust automatically to your GPU (measured end-to-end on the 28 s *Tears of Steel* clip):

| GPU | Peak VRAM | 28 s clip runtime |
|---|---:|---:|
| RTX 5090 (32 GB) | 24.98 GiB | 2m 55s |
| RTX 4090 / L4 (24 GB) | 20.70 GiB | ~4m 43s |
| RTX 3090 (24 GB) | 20.75 GiB | ~6m 36s |
| RTX 5060 Ti (16 GB) | 13.70 GiB | ~7m 52s |

See [TECHNICAL_NOTES.md](TECHNICAL_NOTES.md) for voice cloning, lip-sync optimization, and detailed timing breakdowns.

### Stack

| Stage | Components |
|---|---|
| **Audio separation & transcription** | [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator), [Resemble-Enhance](https://huggingface.co/ResembleAI/resemble-enhance), optional [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) |
| **Face tracking** | [RetinaFace-PyTorch](https://github.com/yakhyo/retinaface-pytorch), [OC-SORT](https://github.com/noahcao/OC_SORT), [Light-ASD](https://github.com/Junhua-Liao/Light-ASD) |
| **Direction** | Standard WebVTT (`dub_script.vtt`), authored manually or via [`AGENTS.md`](AGENTS.md) |
| **Voice cloning & synthesis** | [OpenVoiceV2](https://huggingface.co/myshell-ai/OpenVoiceV2) ([code](https://github.com/myshell-ai/OpenVoice)), [Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3) ([GGUF](https://huggingface.co/Jmica/Drama-3-GGUF) via [audio.cpp](https://github.com/0xShug0/audio.cpp)) |
| **Lip-sync** | [TBDub](https://github.com/TaoLiveAIGC/TBDub) ([weights](https://huggingface.co/TaoLiveAIGC/TBDub)), [Wan2.2 VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B), [HuBERT](https://huggingface.co/facebook/hubert-large-ll60k), [SageAttention 2++](https://github.com/thu-ml/SageAttention) |

## License & Attribution

**Built with Fish Audio.**

Code in this repository is licensed under the MIT License ([LICENSE](LICENSE)). Downloaded model weights keep their own upstream licenses. [Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3) is free for commercial use under $500k annual revenue (including agencies delivering finished dubs to clients), with a separate license required above that threshold or for hosted self-serve services. Only clone the voice of an identifiable person with their consent or another legal right.
