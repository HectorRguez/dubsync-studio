# LibreDub

Open-source multi-speaker video dubbing, voice cloning, lip-sync, and DaVinci Resolve / Premiere Pro timeline export, orchestrated by your coding agent.

Runs on a single 16 GB+ NVIDIA GPU (RTX 30-series or newer), locally or rented on Vast.ai (~$0.06/min).

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-light.svg" />
    <img alt="Cost per minute of dubbed and lip-synced video on a linear $0 to $4 scale: ElevenLabs Native Lipsync $3.80/min, HeyGen Precision $1.50/min, Rask AI Creator Pro $0.99/min, HeyGen Speed $0.81/min, LibreDub ~$0.06/min on Vast.ai." src="assets/benchmarks-light.svg" width="100%" />
  </picture>
</p>

## Samples

English original to Spanish and French dubs with lip-sync (*Tears of Steel*, 2 speakers):

https://github.com/user-attachments/assets/0caa81ae-5ec8-45f6-83c2-2b355209876a

See all 5 multi-speaker demos and commercial comparisons on the [live showcase](https://hectorrguez.github.io/libredub/).

## Quickstart

Paste this into **Claude Code**, **Codex**, **Antigravity**, or **Cursor**. Your agent reads [`AGENTS.md`](AGENTS.md), starts the Docker GPU worker locally or on Vast.ai, and runs each stage:

```text
Clone https://github.com/HectorRguez/libredub, read AGENTS.md, and dub film.mp4 into Spanish.
```

Ask your agent to include a **DaVinci Resolve / Premiere Pro timeline** if you want an editable project (`timeline.otioz`, `timeline.otio`, or FCP7 XML) with the untouched original video on V1, toggleable per-shot lip-sync overlays on V2 (`D` / `Shift+E`), and separate music/SFX and per-speaker dialogue tracks. On Mac App Store Resolve, move `timeline.otioz` into `~/Movies` before importing.

## Architecture

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg" />
    <img alt="4-stage LibreDub pipeline on one 16 GB+ NVIDIA GPU: Prepare (4.4 GiB), Direct (coding agent, 0 GiB), Voice (OpenVoice v2 and Drama 3, 13.7 to 25.0 GiB), Lip-Sync and Export (TBDub and Wan2.2, 8.9 to 18.9 GiB)." src="assets/architecture-light.svg" width="100%" />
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
| **Direction** | Your coding agent via [`AGENTS.md`](AGENTS.md) |
| **Voice cloning & synthesis** | [OpenVoiceV2](https://huggingface.co/myshell-ai/OpenVoiceV2) ([code](https://github.com/myshell-ai/OpenVoice)), [Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3) ([GGUF](https://huggingface.co/Jmica/Drama-3-GGUF) via [audio.cpp](https://github.com/0xShug0/audio.cpp)) |
| **Lip-sync** | [TBDub](https://github.com/TaoLiveAIGC/TBDub) ([weights](https://huggingface.co/TaoLiveAIGC/TBDub)), [Wan2.2 VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B), [HuBERT](https://huggingface.co/facebook/hubert-large-ll60k), [SageAttention 2++](https://github.com/thu-ml/SageAttention) |

## License

Code in this repository is licensed under the MIT License ([LICENSE](LICENSE)). Downloaded model weights keep their own upstream licenses. [Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3) uses a community/research license with a revenue threshold.
