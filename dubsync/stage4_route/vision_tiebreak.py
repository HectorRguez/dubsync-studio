"""Stage 4 — Direct Vision-Anchored Shot Routing via Gemini 4 Hydrogen contact sheet."""

from __future__ import annotations

import base64
import json
import time
from typing import Callable, Sequence

from dubsync.common.vertex import resolve_gcp_access_token, vertex_api_base, vertex_http_json
from dubsync.config import Settings
from dubsync.stage2_direct.director import _hedged_call
from dubsync.stage2_direct.parsing import _extract_json_payload

def assign_shots_with_hydrogen(
    contact_sheet_jpg: bytes,
    anchor_candidates: Sequence[dict],
    *,
    speaker_visuals: dict[str, str] | None = None,
    speaker_casting: dict[str, str] | None = None,
    settings: Settings,
    log_cb: Callable[[str], None] | None = None,
) -> tuple[dict[tuple[int, str], int | None], float, dict[str, int]]:
    """Direct Vision-Anchored Shot Routing using Gemini 4 Hydrogen (`LOW`, ~$0.015, overlaps Stage 3).

    Inspects the unbiased annotated contact sheet (`S0`, `S1`, ... with colored face boxes
    `T0`, `T1`, ... and active speaking `SPEAKER_ID`s) and directly assigns every `(shot_id, speaker_id)`
    to its exact visible face track `int` or `None` (skip for cutaways, bystanders, B-roll, backs of heads).
    """
    if not contact_sheet_jpg or not anchor_candidates :
        # In mock mode, assign T0 cleanly for each active speaker in each candidate shot
        default_map: dict[tuple[int, str], int | None] = {}
        for c in anchor_candidates:
            sid = int(c["shot_id"])
            for idx_s, sp in enumerate(c.get("active_speakers") or []):
                tid = idx_s if idx_s < int(c.get("num_faces", 0)) else None
                default_map[(sid, str(sp["speaker_id"]))] = tid
        return default_map, 0.0, {}

    project_id = settings.google_cloud_project.strip()
    if not project_id:
        return {}, 0.0, {}

    t0 = time.monotonic()
    img_b64 = base64.b64encode(contact_sheet_jpg).decode("ascii")
    visuals_clean = {k: str(v)[:200] for k, v in (speaker_visuals or {}).items()}
    casting_clean = {k: str(v)[:160] for k, v in (speaker_casting or {}).items()}

    compact_shots = [
        {
            "shot_id": int(c["shot_id"]),
            "time_range": c.get("time_range", ""),
            "num_faces": int(c.get("num_faces", 0)),
            "speaking": [str(sp["speaker_id"]) for sp in (c.get("active_speakers") or [])],
            "available_tracks": [int(tr["track_id"]) for tr in (c.get("tracks") or [])],
        }
        for c in anchor_candidates
    ]

    prompt = (
        "You are the visual face-to-speaker router for a dubbing pipeline.\n"
        "Look at the attached contact sheet. Each panel `S<shot_id>` shows colored face boxes "
        "`T0`, `T1`, `T2`, ... and lists which speaker(s) are talking during that shot.\n\n"
        "SPEAKER VISUAL IDENTITIES (GROUND TRUTH — match every colored box T# against these first!):\n"
        f"{json.dumps(visuals_clean, ensure_ascii=False, indent=2)}\n\n"
        "SPEAKER VOICE PROFILES (gender/age backup context):\n"
        f"{json.dumps(casting_clean, ensure_ascii=False, indent=2)}\n\n"
        "SHOTS TO ASSIGN:\n"
        f"{json.dumps(compact_shots, ensure_ascii=False, indent=2)}\n\n"
        "ASSIGNMENT RULES (emit ONE entry for every `(shot_id, speaker_id)` listed in `speaking`):\n"
        "1. If the speaking person's visible face is inside box `T#` (matching their VISUAL IDENTITY: "
        "clothing, hair, gender, props like glasses/eye implant), set `\"track_id\": <int>`.\n"
        "2. Set `\"track_id\": null` (SKIP lip-sync) whenever:\n"
        "   - The speaker is off-camera / voiceover over B-roll or a DIFFERENT person (silent listener, "
        "reaction cutaway, wrong host, console operator).\n"
        "   - The box `T#` sits on the back of a head, silhouette, blurred shoulder, poster, or screen.\n"
        "3. Never assign two different speakers to the same `track_id` in the same shot.\n\n"
        "Keep internal thinking brief (under 100 words) and output compact minified JSON ONLY:\n"
        '{"assignments": [{"shot_id": 1, "speaker_id": "SPEAKER_00", "track_id": 0}, '
        '{"shot_id": 2, "speaker_id": "SPEAKER_00", "track_id": null}]}'
    )

    token = resolve_gcp_access_token(settings.vertex_access_token)
    model_id = settings.vertex_hydrogen_model
    location = settings.vertex_location
    url = (
        f"{vertex_api_base(location)}/v1beta1/projects/{project_id}/locations/{location}"
        f"/publishers/google/models/{model_id}:generateContent"
    )
    req_body = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"inlineData": {"mimeType": "image/jpeg", "data": img_b64}},
                    {"text": prompt},
                ],
            }
        ],
        "generationConfig": {
            "responseMimeType": "application/json",
            "thinkingConfig": {"thinkingLevel": "LOW"},
        },
    }
    resp = _hedged_call(
        lambda: vertex_http_json(url, method="POST", payload=req_body, access_token=token, timeout_s=35.0),
        hedge_after_s=7.5,
    )  # type: ignore[assignment]
    parts = resp.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    content = next((str(p.get("text", "")) for p in parts if p.get("text") and not p.get("thought")), "")
    if not content:
        content = next((str(p.get("text", "")) for p in parts if p.get("text")), "")
    if not content:
        return {}, 0.0, {}

    parsed = _extract_json_payload(content)
    raw_list = parsed.get("assignments", []) if isinstance(parsed, dict) else (parsed if isinstance(parsed, list) else [])

    valid_tracks_by_shot = {
        int(c["shot_id"]): {int(tr["track_id"]) for tr in (c.get("tracks") or [])}
        for c in anchor_candidates
    }
    assignments: dict[tuple[int, str], int | None] = {}
    for entry in raw_list:
        if not isinstance(entry, dict):
            continue
        try:
            sid = int(entry["shot_id"])
        except (KeyError, TypeError, ValueError):
            continue
        if sid not in valid_tracks_by_shot:
            continue
        spk_id = str(entry.get("speaker_id") or "").strip()
        if not spk_id:
            continue
        raw_tid = entry.get("track_id")
        if raw_tid is None:
            assignments[(sid, spk_id)] = None
        else:
            try:
                tid = int(raw_tid)
            except (TypeError, ValueError):
                assignments[(sid, spk_id)] = None
                continue
            assignments[(sid, spk_id)] = tid if tid in valid_tracks_by_shot[sid] else None

    raw_usage = resp.get("usageMetadata") or {}
    in_tok = int(raw_usage.get("promptTokenCount", 0) or 0)
    out_tok = int(raw_usage.get("candidatesTokenCount", 0) or 0)
    think_tok = int(raw_usage.get("thoughtsTokenCount", 0) or 0)
    est_usd = round((in_tok * 1.50 + (out_tok + think_tok) * 7.50) / 1_000_000.0, 5)
    usage = {"prompt_tokens": in_tok, "output_tokens": out_tok, "thinking_tokens": think_tok}
    if log_cb:
        n_ren = sum(1 for v in assignments.values() if v is not None)
        n_skip = sum(1 for v in assignments.values() if v is None)
        log_cb(
            f"Hydrogen Direct Vision Router assigned {len(anchor_candidates)} shot(s) in "
            f"{time.monotonic() - t0:.1f}s -> render={n_ren}, skip={n_skip} "
            f"[in={in_tok}, out={out_tok}, think={think_tok}, ~${est_usd:.4f}]."
        )
    return assignments, est_usd, usage
