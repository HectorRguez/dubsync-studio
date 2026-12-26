"""Built-in agent workflow guide printed by `libredub guide` (identical to repo-root `AGENTS.md`)."""

from __future__ import annotations

AGENT_GUIDE = """# LibreDub — Agent Workflow Guide

You are the Director, Script Doctor, and Visual Router. Start the GPU worker container (locally or on Vast.ai) and talk to it over HTTP with `curl`—no local LibreDub install or `ffmpeg` is needed (only the `vastai` CLI if renting a Vast.ai GPU).

Target languages (`tgt`): ar, ca, de, en, es, fr, hi, it, ja, ko, nl, pl, pt, ru, sv, tr, zh. Check this before renting a GPU.

## 0. Start the GPU Worker

Check for a local GPU first: `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader`.

- **Local 16 GB+ NVIDIA GPU (RTX 30-series / Ampere+):**
  ```bash
  docker run -d --rm --name libredub-worker --gpus all \\
    -p 127.0.0.1:8080:8080 \\
    -v "$HOME/.cache/libredub/models:/models" \\
    ghcr.io/hectorrguez/libredub:latest
  export LIBREDUB_WORKER_URL="http://127.0.0.1:8080" LIBREDUB_WORKER_TOKEN=""
  ```
  Wait until `curl -sf "$LIBREDUB_WORKER_URL/health"` returns `{"ok": true}`.

- **No local GPU (Vast.ai):**
  1. If `vastai` is missing or `~/.config/vastai/vast_api_key` does not exist, ask the user to create a [vast.ai](https://cloud.vast.ai) account, add credit, and run locally (never paste keys into chat):
     ```bash
     pip install vastai && vastai set api-key "<YOUR_VAST_API_KEY>"
     ```
  2. **Ask confirmation before spending**, quoting live verified offers (~$0.08–$0.65/hr → ~$0.03–$0.12/min of video including cold model download; an RTX 5090 is ~2.7×, a 4090 ~1.7× and a 3090 ~1.2× as fast as a 16 GB card):
     ```bash
     vastai search offers 'verified=true rentable=true compute_cap>=860 cuda_vers>=12.8 gpu_ram>=16 disk_space>=65 inet_down>=500 direct_port_count>=1 geolocation!=CN num_gpus=1' -o 'dph_total+' --limit 5
     ```
  3. Launch once approved (omit `--ssh`/`--jupyter`/`--direct` and put `--args` as the **very last token**—any extra CLI flags like `--raw` must come *before* `--args`, otherwise Vast forwards them to the container entrypoint):
     ```bash
     export LIBREDUB_WORKER_TOKEN="$(openssl rand -hex 24)"
     vastai create instance <OFFER_ID> --image ghcr.io/hectorrguez/libredub:latest \\
       --disk 65 --cancel-unavail \\
       --env "-p 8080:8080 -e LIBREDUB_WORKER_TOKEN=$LIBREDUB_WORKER_TOKEN" --args
     ```
  4. Poll `vastai show instances --raw` until `actual_status == "running"`, set `LIBREDUB_WORKER_URL="http://<public_ipaddr>:<ports['8080/tcp'][0]['HostPort']>"`, and verify `curl -sf "$LIBREDUB_WORKER_URL/health"` returns `{"ok": true}`.
  5. **Billing safety (mandatory):** record `contract_id` and **ALWAYS destroy the instance** (`--yes` avoids interactive prompts) as soon as outputs are downloaded or on abort:
     ```bash
     vastai destroy instance <CONTRACT_ID> --yes && vastai show instances --raw
     ```

Pass `AUTH=(-H "Authorization: Bearer ${LIBREDUB_WORKER_TOKEN:-}")` on every `curl` request below. Note: `/prepare`, `/voice`, and `/render` are synchronous and can take **2–15 min** (especially on first cold-start model download or 16 GB GPUs)—check `vastai logs <CONTRACT_ID>` for progress instead of retrying prematurely.

## 1. Prepare (`POST /v1/jobs/prepare`)

- **If you can natively inspect video/audio files:** skip Whisper, upload once, and download + inspect `files.proxy_mp4`:
  ```bash
  curl -sS --fail-with-body "${AUTH[@]}" -F "file=@<video>" -F "src=<src_lang>" "$LIBREDUB_WORKER_URL/v1/jobs/prepare"
  ```
- **If you are text+image only:** add `-F "with_whisper=true"`, then download and inspect `files.transcript_json` and `files.contact_sheet_jpg` via `curl -sf "${AUTH[@]}" "$LIBREDUB_WORKER_URL<url>" -o <path>`. Fix phonetic proper-noun slips from context and restore laughs/reactions from `untranscribed_vocal_tails`.

Save the returned `job_id` as `JOB_ID` (the JSON also includes `speech_windows` and `shot_boundaries` to help align cue timestamps cleanly to cuts).

## 2. Direct (`dub_script.vtt`)

Write `dub_script.vtt` in W3C WebVTT (**keep every `NOTE` block ABOVE its cue timestamp, separated by a blank line**):

```vtt
WEBVTT

NOTE libredub: v1 | src=en | tgt=es | accent=Spain (Castilian Madrid)

NOTE speaker SPEAKER_00 | ref: 00:00.850-00:02.500, 00:08.900-00:10.750 | voice: Warm male baritone, 40s, energetic cadence | visual: Man in red jacket with metal eye implant

NOTE source: 'Course you're ready, you're a rockstar!
style: Warm, encouraging banter

1
00:00:00.850 --> 00:00:03.650
<v SPEAKER_00>Claro que estás listo, ¡eres una estrella del rock! <chuckle></v>
```

Rules:
- **Syllable budget:** keep cue timestamps tight to speech (not padded with silence) at natural target-language cadence — **~5.0–5.5 syl/s EN**, **~6.5–7.5 ES/IT** (~1.25–1.35× EN syllables), **~6.0–6.8 FR**, **~5.8–6.2 DE/PT**.
- **Clone refs (`ref:`):** 1–3 calm, non-overlapping baseline spans per speaker, at least 0.8 s in total (never shouting, radio static, or laughs).
- **Style & vocal tags (nothing adds them for you):** the voice model only hears the direction you write. Give every cue a `style:`, and add a tag wherever the original performance has one. Before `/voice`, go through the original once more, line by line, for missed reactions, pauses, whispers and stressed words.
  - Reactions and pauses, placed where they happen: `<laugh>`, `<chuckle>`, `<sigh>`, `<gasp>`, `<breath>`, `<short pause>`.
  - Delivery, placed right before the words it applies to: `<whisper>`, `<emphasis>`.
  - Use ONLY these tags, and only for what is really in the original: a neutral line needs none.

## 3. Voice, Timing & Faces (`POST /v1/jobs/$JOB_ID/voice`)

```bash
curl -sS --fail-with-body "${AUTH[@]}" --data-binary @dub_script.vtt "$LIBREDUB_WORKER_URL/v1/jobs/$JOB_ID/voice"
```

- **Timing:** if `flagged_timing_count > 0`, download `files.timing_report_json` (which reports each flagged line's `voice_units_per_s` and `target_units`), tighten `"tighten"` lines and flesh out `"expand"` lines in `dub_script.vtt` (keeping vocal tags), then re-POST `/v1/jobs/$JOB_ID/voice` (unchanged lines and cloned voices are cached, but without a `ref:` an edited cue can change its speaker's voice).
- **Ambiguous faces:** if `ambiguous_shots_count > 0`, download `files.ambiguous_shots_jpg` + `files.ambiguous_shots_json` and write `face_overrides.json` with an entry for **every `(shot_id, speaker_id)` pair** listed in `ambiguous_shots.json` (`null` when off-camera, over B-roll, or turned away):
  ```json
  {"assignments": [{"shot_id": 1, "speaker_id": "SPEAKER_00", "track_id": 0}, {"shot_id": 2, "speaker_id": "SPEAKER_00", "track_id": null}]}
  ```

## 4. Render, Download & Cleanup (`POST /v1/jobs/$JOB_ID/render`)

Add `?nle_bundle=true` if the user wants an editable DaVinci Resolve / Premiere Pro timeline (`timeline.otioz`), and `--data-binary @face_overrides.json` if written:
```bash
curl -sS --fail-with-body "${AUTH[@]}" -X POST [--data-binary @face_overrides.json] "$LIBREDUB_WORKER_URL/v1/jobs/$JOB_ID/render[?nle_bundle=true]"
```

Download `files.final_dubbed_mp4` (and `files.timeline_otioz` if requested) via `curl -sf "${AUTH[@]}" "$LIBREDUB_WORKER_URL<url>" -o <out>`, then **immediately destroy any rented Vast.ai instance** (or `curl -sS --fail-with-body "${AUTH[@]}" -X DELETE "$LIBREDUB_WORKER_URL/v1/jobs/$JOB_ID"` on a kept-warm local container).

HDR sources (HLG, PQ) come out as SDR when a face is lip-synced, subtitles are burned in or the video is ProRes, which MP4 cannot hold.
"""
