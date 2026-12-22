---
name: libredub
description: Open-source video dubbing, zero-accent-bleed voice cloning, neural lip-sync, and DaVinci Resolve / Premiere Pro timeline export on a single 16 GB+ NVIDIA GPU (local or rented Vast.ai) with zero external LLM API keys. Use when the user asks to dub, translate, voice-clone, or lip-sync a video into another language.
license: Apache-2.0
compatibility: Requires ffmpeg and Python 3.11+ locally; GPU stages run on a local 16 GB+ NVIDIA GPU (Docker) or a rented Vast.ai GPU worker over SSH.
metadata:
  version: "2.1.0"
  repository: "https://github.com/HectorRguez/libredub"
---

# LibreDub

You are the Director, Script Doctor, and Visual Router for LibreDub. No OpenRouter, OpenAI, or Google Cloud API key is required—you orchestrate the GPU stages directly via `libredub prepare`, `libredub voice`, and `libredub render`, while local Kokoro-82M + OpenVoice v2 + Fish Audio Drama 3 + TBDub V1.1 handle all audio and lip-sync on one 16 GB+ NVIDIA GPU.

## 0. Pick Hardware & Start the GPU Worker

1. **Check local GPU first:** run `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader`.
   - **Local 16 GB+ NVIDIA GPU (RTX 3090 / 4080 / 4090 / 5060 Ti / 5080 / 5090 / L4):**
     Start the local worker container (caches weights once in `~/.cache/libredub/models`):
     ```bash
     docker run -d --rm --name libredub-worker --gpus all \
       -p 127.0.0.1:8080:8080 \
       -v "$HOME/.cache/libredub/models:/models" \
       ghcr.io/hectorrguez/libredub:latest
     ```
     Wait until `curl -sf http://127.0.0.1:8080/health` returns `{"ok": true}` and set `export LIBREDUB_WORKER_URL=http://127.0.0.1:8080`.
   - **No local GPU (e.g. MacBook / CPU laptop):**
     **Ask the user for confirmation before spending money**, quoting the current rate (~$0.14–$0.75/hr on **Vast.ai** → ~$0.03–$0.06/min of dubbed video; RTX 4090 / 3090 24 GB or RTX 5060 Ti 16 GB or RTX 5090 32 GB).
     Once approved:
     1. Rent a verified 16–32 GB CUDA GPU (`cuda_max_good >= 12.8`, `disk >= 65 GB`) running `ghcr.io/hectorrguez/libredub:latest` via Vast.ai (`vastai` CLI or REST API) with port `8080` exposed or SSH-forwarded:
        ```bash
        ssh -fNT -L 127.0.0.1:8080:127.0.0.1:8080 -p <SSH_PORT> root@<SSH_HOST>
        ```
     2. Set `export LIBREDUB_WORKER_URL=http://127.0.0.1:8080` and verify `/health`.
     3. **Billing safety (mandatory):** record the Vast.ai `contract_id` immediately and **ALWAYS destroy the instance** (`DELETE /api/v0/instances/<id>/` or `vastai destroy instance <id>`) as soon as `libredub render` completes or if the job is aborted.

2. **Install the tiny local CLI** if `libredub` is not on `PATH` (only pulls `httpx`, `requests`, `google-auth` — no PyTorch needed locally):
   ```bash
   pip install git+https://github.com/HectorRguez/libredub.git
   ```

## 1. Prepare (Self-Selecting Audio Ears)

Check your own tool capabilities:
- **If you can natively inspect video/audio files (`proxy.mp4` with audio):** skip Whisper (0 GB extra download, 0 s extra GPU time):
  ```bash
  libredub prepare "<video>" --out "<work_dir>" --src "<src_lang>"
  ```
  Then inspect `<work_dir>/prepare/proxy.mp4` directly to hear every word, inflection, laugh, and speaker.
- **If you are text+image only (no native audio file reading):** pass `--with-whisper` so the GPU runs `whisper-large-v3-turbo` on music-stripped Pass-1 vocals and flags untranscribed vocal tails:
  ```bash
  libredub prepare "<video>" --out "<work_dir>" --src "<src_lang>" --with-whisper
  ```
  Then read `<work_dir>/prepare/transcript.json` and view `<work_dir>/prepare/contact_sheet.jpg`:
  - Fix any minor phonetic proper-noun slips from context.
  - Check `untranscribed_vocal_tails`: any active vocal span with zero Whisper words (e.g. `1.12 s` right after `"you're a rock star."`) is usually a `<chuckle>`, `<laugh>`, `<sigh>`, or `<gasp>` — restore it inline!

## 2. Direct (`<work_dir>/dub_script.vtt`)

Write `<work_dir>/dub_script.vtt` using LibreDub's standard WebVTT format:

```vtt
WEBVTT

NOTE libredub: source_lang=en | target_lang=es | accent=Spain (Castilian Madrid)
NOTE libredub: speaker_casting SPEAKER_00=Warm male baritone, 40s, energetic conversational cadence
NOTE libredub: speaker_visuals SPEAKER_00=Man in red jacket with metal eye implant
NOTE libredub: speaker_ref_windows SPEAKER_00=0.85-2.50, 8.90-10.75

00:00:00.850 --> 00:00:03.650
NOTE style=Warm, encouraging banter | energy=0.0 | src='Course you're ready, you're a rockstar!
<v SPEAKER_00>Claro que estás listo, ¡eres una estrella del rock! <chuckle>
```

Rules for high-quality dubbing:
- **Target syllable budget:** match the spoken window duration so actors don't rush or leave dead air (roughly ~4.5–5.5 syllables/s in EN/ES/FR).
- **Calm clone references (`speaker_ref_windows`):** pick 1–3 calm, non-overlapping baseline spans per speaker (never shouting, radio static, or laughs).
- **Vocal tags:** preserve real laughs and reactions using ONLY `<laugh>`, `<chuckle>`, `<sigh>`, `<gasp>`, `<breath>`, `<short pause>`.
- If the user asked to review or tweak the translation/tone, show them the script before Step 3.

## 3. Voice, Timing Refinement & Face Check

Run Stage 3 (uses local Apache-2.0 **Kokoro-82M** + **OpenVoice v2** + **Fish Audio Drama 3** — `$0` external API keys):
```bash
libredub voice "<video>" --script "<work_dir>/dub_script.vtt" --out "<work_dir>"
```

Check the JSON printed to stdout:
1. **Timing refinement:** if `flagged_timing_count > 0`, read `<work_dir>/voice/timing_report.json`. Tighten lines marked `"tighten"` and naturally flesh out lines marked `"expand"` directly in `<work_dir>/dub_script.vtt` (preserving any `<laugh>`/`<chuckle>` tags), then re-run `libredub voice`. Unedited lines and cloned voices are cached and cost 0 s.
2. **Ambiguous faces:** if `ambiguous_shots_count > 0`, view `<work_dir>/ambiguous_shots.jpg` alongside `<work_dir>/ambiguous_shots.json` and write `<work_dir>/face_overrides.json`:
   ```json
   {"assignments": [{"shot_id": 1, "speaker_id": "SPEAKER_00", "track_id": 0}, {"shot_id": 2, "speaker_id": "SPEAKER_00", "track_id": null}]}
   ```
   Use `null` whenever the speaker is off-camera, over B-roll, or facing away.

## 4. Render, Export & Cleanup

Run Stage 4 lip-sync and export (add `--nle-bundle` if the user wants an editable DaVinci Resolve / Premiere Pro timeline with ProRes 4444 alpha mouth patches and separate stems):
```bash
libredub render "<video>" --out "<work_dir>" [--nle-bundle]
```

Deliver `<work_dir>/final_dubbed.mp4` (and `<work_dir>/nle_bundle/` if requested), then **immediately destroy any rented Vast.ai instance** (or stop the local worker container if the user doesn't want it kept warm).
