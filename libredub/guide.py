"""Built-in agent workflow guide printed by `libredub guide` (identical to repo-root `AGENTS.md`)."""

from __future__ import annotations

AGENT_GUIDE = """# LibreDub — Agent Workflow Guide

You are the Director, Script Doctor, and Visual Router for LibreDub. No OpenRouter, OpenAI, or Google Cloud API key is required—you orchestrate the GPU stages directly via `libredub prepare`, `libredub voice`, and `libredub render`, while local OpenVoice v2 + Fish Audio Drama 3 + TBDub V1.1 handle all audio and lip-sync on one 16 GB+ NVIDIA GPU.

## 0. Pick Hardware & Start the GPU Worker

1. **Check local GPU first:** run `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader`.
   - **Local 16 GB+ NVIDIA GPU (RTX 30-series / Ampere or newer):**
     Start the local worker container (caches weights once in `~/.cache/libredub/models`):
     ```bash
     docker run -d --rm --name libredub-worker --gpus all \\
       -p 127.0.0.1:8080:8080 \\
       -v "$HOME/.cache/libredub/models:/models" \\
       ghcr.io/hectorrguez/libredub:latest
     ```
     Wait until `curl -sf http://127.0.0.1:8080/health` returns `{"ok": true}` and set `export LIBREDUB_WORKER_URL=http://127.0.0.1:8080`.
   - **No local GPU (e.g. MacBook / CPU laptop):**
     **Ask the user for confirmation before spending money**, quoting the current rate (~$0.14–$0.75/hr on **Vast.ai** → ~$0.06/min of dubbed video; any 16 GB+ RTX 30-series / Ampere or newer GPU).
     Once approved:
     1. Rent a verified 16–32 GB CUDA GPU running `ghcr.io/hectorrguez/libredub:latest` via Vast.ai (`vastai` CLI or REST API):
        - Filter offers with `compute_cap >= 860` (Ampere / Ada / Blackwell), `cuda_max_good >= 12.8`, `disk >= 65` GB, and `verified = true`.
        - Launch with **`runtype: "args"`**, expose **`-p 8080:8080`**, and set a random **`LIBREDUB_WORKER_TOKEN`** in container `env` (the image intentionally omits `openssh-server`, and `LIBREDUB_WORKER_TOKEN` enforces Bearer authentication on the exposed HTTP port).
        - Vast.ai REST endpoints: search `POST /api/v0/bundles/`, rent `PUT /api/v0/asks/<id>/`, **poll/list `GET /api/v1/instances/`** (filter by `id`; `GET /api/v0/instances/` returns `410 Gone`), destroy `DELETE /api/v0/instances/<id>/`.
     2. Export `LIBREDUB_WORKER_URL="http://<PUBLIC_IP>:<MAPPED_8080_PORT>"` and `LIBREDUB_WORKER_TOKEN="<TOKEN>"`, then verify `curl -sf "$LIBREDUB_WORKER_URL/health"` returns `{"ok": true}`.
     3. **Billing safety (mandatory):** record the Vast.ai `contract_id` immediately and **ALWAYS destroy the instance** (`DELETE /api/v0/instances/<id>/` or `vastai destroy instance <id>`) as soon as `libredub render` completes or if the job is aborted, then confirm it is gone in `GET /api/v1/instances/`.

2. **Install the tiny local CLI** if `libredub` is not on `PATH` (pure Python client—only pulls `httpx`; no PyTorch or NumPy needed locally):
   ```bash
   # Inside a cloned repo (or create a venv if PEP 668 blocks system pip):
   pip install -e .
   # Or from anywhere:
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

Write `<work_dir>/dub_script.vtt` using LibreDub's standard W3C WebVTT format (**keep every `NOTE` block ABOVE its cue timestamp, separated by a blank line**):

```vtt
WEBVTT

NOTE libredub: v1 | src=en | tgt=es | accent=Spain (Castilian Madrid)

NOTE speaker SPEAKER_00 | ref: 00:00.850-00:02.500, 00:08.900-00:10.750 | voice: Warm male baritone, 40s, energetic conversational cadence | visual: Man in red jacket with metal eye implant

NOTE source: 'Course you're ready, you're a rockstar!
style: Warm, encouraging banter | energy: +0.0dB

1
00:00:00.850 --> 00:00:03.650
<v SPEAKER_00>Claro que estás listo, ¡eres una estrella del rock! <chuckle></v>
```

Rules for high-quality dubbing:
- **Target syllable budget:** match the spoken window duration so actors don't rush or leave dead air (roughly ~4.5–5.5 syllables/s in EN/ES/FR).
- **Calm clone references (`ref:`):** pick 1–3 calm, non-overlapping baseline spans per speaker (never shouting, radio static, or laughs).
- **Vocal tags:** preserve real laughs and reactions using ONLY `<laugh>`, `<chuckle>`, `<sigh>`, `<gasp>`, `<breath>`, `<short pause>`.
- If the user asked to review or tweak the translation/tone, show them the script before Step 3.

## 3. Voice, Timing Refinement & Face Check

Run Stage 3 (uses local **Fish Audio Drama 3** default native voice + **OpenVoice v2** timbre transfer — `$0` external API keys):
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

Run Stage 4 lip-sync and export (add `--nle-bundle` if the user wants an editable DaVinci Resolve / Premiere Pro timeline with `timeline.otioz`, ProRes 4444 alpha mouth patches, and 48 kHz 24-bit stems):
```bash
libredub render "<video>" --out "<work_dir>" [--nle-bundle]
```

Deliver `<work_dir>/final_dubbed.mp4` (and `<work_dir>/nle_bundle/` if requested), then **immediately destroy any rented Vast.ai instance** (or stop the local worker container if the user doesn't want it kept warm).
"""
