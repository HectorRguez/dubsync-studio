"""Stage 4 (API, optional) — One Hydrogen Vision call for the shots where Light-ASD cannot tell who is speaking."""

from __future__ import annotations

import base64
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Callable, Sequence

from libredub.common.hydrogen import generate_json
from libredub.config import Settings
from libredub.stage2_direct.parsing import _extract_json_payload


def break_ties_with_vision(
    unclear_shots: Sequence[dict],
    *,
    speaker_visuals: dict[str, str],
    speaker_casting: dict[str, str],
    contact_sheet_path: Path,
    settings: Settings,
    log: Callable[[str], None],
) -> tuple[dict[tuple[int, str], int | None], float]:
    """Show the unclear shots to Hydrogen on one contact sheet. Returns `(assignments, cost_usd)`."""
    anchors = select_anchor_shots(unclear_shots, max_panels=24)
    sheet = build_contact_sheet_ffmpeg(anchors, ffmpeg_bin=settings.ffmpeg_bin)
    if not sheet:
        return {}, 0.0
    contact_sheet_path.write_bytes(sheet)
    return assign_shots_with_hydrogen(
        sheet,
        anchors,
        speaker_visuals=speaker_visuals,
        speaker_casting=speaker_casting,
        settings=settings,
        log_cb=log,
    )


def select_anchor_shots(candidates: Sequence[dict], *, max_panels: int = 24) -> list[dict]:
    """Select up to `max_panels` anchor shots for direct Vision assignment.

    For videos with <= `max_panels` active shots, ALL active shots are selected directly.
    For longer videos, guarantees >=3 high-speech anchors per speaker, prioritizes multi-face
    shots, and fills remaining slots uniformly across the timeline.
    """
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda c: int(c["shot_id"]))
    if len(ordered) <= max_panels:
        return ordered

    selected_ids: set[int] = set()
    # 1. Guarantee up to 3 longest-speech anchor shots per speaker
    per_spk_counts: dict[str, int] = {}
    for c in sorted(ordered, key=lambda x: int(x.get("total_speech_f", 0)), reverse=True):
        for sp in c["active_speakers"]:
            sid = sp["speaker_id"]
            if per_spk_counts.get(sid, 0) < 3 and len(selected_ids) < max_panels:
                selected_ids.add(int(c["shot_id"]))
                per_spk_counts[sid] = per_spk_counts.get(sid, 0) + 1

    # 2. Prioritize multi-face shots (highest risk of bystander/swap ambiguity)
    for c in sorted(
        (x for x in ordered if int(x["num_faces"]) >= 2),
        key=lambda x: int(x.get("total_speech_f", 0)),
        reverse=True,
    ):
        if len(selected_ids) >= max_panels:
            break
        selected_ids.add(int(c["shot_id"]))

    # 3. Fill remaining slots uniformly across the timeline
    remaining = [c for c in ordered if int(c["shot_id"]) not in selected_ids]
    need = max_panels - len(selected_ids)
    if need > 0 and remaining:
        step = max(1.0, len(remaining) / float(need))
        for k in range(min(need, len(remaining))):
            selected_ids.add(int(remaining[int(k * step)]["shot_id"]))

    return [c for c in ordered if int(c["shot_id"]) in selected_ids]


def _escape_drawtext(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace("%", "\\%")
        .replace(",", "\\,")
        .replace("[", "\\[")
        .replace("]", "\\]")
    )


def build_contact_sheet_ffmpeg(
    anchor_candidates: Sequence[dict],
    *,
    ffmpeg_bin: str = "ffmpeg",
) -> bytes:
    """Assemble an unbiased 4-column shot contact sheet JPEG via FFmpeg (~0.15s, 0 PIL/cv2 deps)."""
    panels = [c for c in anchor_candidates if c.get("keyframe_jpg")]
    if not panels:
        return b""

    cols = 4 if len(panels) >= 4 else max(1, len(panels))
    cell_w, img_h, bar_h = 320, 180, 40
    cell_h = img_h + bar_h

    with tempfile.TemporaryDirectory(prefix="libredub_sheet_") as tmp:
        work = Path(tmp)
        inputs: list[str] = []
        filter_parts: list[str] = []
        layout_parts: list[str] = []
        stack_inputs: list[str] = []

        for idx, c in enumerate(panels):
            sid = int(c["shot_id"])
            p_jpg = work / f"panel_{idx:02d}.jpg"
            p_jpg.write_bytes(c["keyframe_jpg"])
            inputs.extend(["-i", str(p_jpg)])

            hdr1 = _escape_drawtext(f"S{sid} {c['time_range']} ({c['num_faces']}f)")
            spk_short = ", ".join(
                sp["speaker_id"].replace("SPEAKER_", "S") for sp in c["active_speakers"][:3]
            )
            hdr2 = _escape_drawtext(f"Speaking: {spk_short}"[:46])

            lbl = f"[p{idx}]"
            filter_parts.append(
                f"[{idx}:v]scale={cell_w}:{img_h},"
                f"pad={cell_w}:{cell_h}:0:{bar_h}:color=0x181c24,"
                f"drawtext=text='{hdr1}':x=6:y=4:fontsize=12:fontcolor=white,"
                f"drawtext=text='{hdr2}':x=6:y=21:fontsize=12:fontcolor=0xa0f0ff,"
                f"drawbox=x=0:y=0:w={cell_w}:h={cell_h}:color=0x464c5a:t=1{lbl}"
            )
            stack_inputs.append(lbl)
            r, col = divmod(idx, cols)
            layout_parts.append(f"{col * cell_w}_{r * cell_h}")

        out_jpg = work / "contact_sheet.jpg"
        if len(panels) == 1:
            fc = filter_parts[0]
            out_map = "[p0]"
        else:
            fc = (
                ";".join(filter_parts)
                + f";{''.join(stack_inputs)}xstack=inputs={len(panels)}:layout={'|'.join(layout_parts)}:fill=0x101216[out]"
            )
            out_map = "[out]"

        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            *inputs,
            "-filter_complex",
            fc,
            "-map",
            out_map,
            "-frames:v",
            "1",
            "-q:v",
            "4",
            str(out_jpg),
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        return out_jpg.read_bytes()


def assign_shots_with_hydrogen(
    contact_sheet_jpg: bytes,
    anchor_candidates: Sequence[dict],
    *,
    speaker_visuals: dict[str, str] | None = None,
    speaker_casting: dict[str, str] | None = None,
    settings: Settings,
    log_cb: Callable[[str], None] | None = None,
) -> tuple[dict[tuple[int, str], int | None], float]:
    """Direct Vision-Anchored Shot Routing using Gemini 4 Hydrogen (`LOW`, ~$0.015, overlaps Stage 3).

    Inspects the unbiased annotated contact sheet (`S0`, `S1`, ... with colored face boxes
    `T0`, `T1`, ... and active speaking `SPEAKER_ID`s) and directly assigns every `(shot_id, speaker_id)`
    to its exact visible face track `int` or `None` (skip for cutaways, bystanders, B-roll, backs of heads).
    """
    if not contact_sheet_jpg or not anchor_candidates or not settings.google_cloud_project.strip():
        return {}, 0.0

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
        f"{json.dumps(visuals_clean, ensure_ascii=False)}\n\n"
        "SPEAKER VOICE PROFILES (gender/age backup context):\n"
        f"{json.dumps(casting_clean, ensure_ascii=False)}\n\n"
        "SHOTS TO ASSIGN:\n"
        f"{json.dumps(compact_shots, ensure_ascii=False)}\n\n"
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

    reply = generate_json(
        [{"inlineData": {"mimeType": "image/jpeg", "data": img_b64}}, {"text": prompt}],
        settings=settings,
        thinking_level="LOW",
        timeout_s=35.0,
        hedge_after_s=7.5,
    )
    if not reply.text:
        return {}, reply.cost_usd

    parsed = _extract_json_payload(reply.text)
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

    if log_cb:
        n_ren = sum(1 for v in assignments.values() if v is not None)
        n_skip = sum(1 for v in assignments.values() if v is None)
        log_cb(
            f"Hydrogen Direct Vision Router assigned {len(anchor_candidates)} shot(s) in "
            f"{time.monotonic() - t0:.1f}s -> render={n_ren}, skip={n_skip} "
            f"[{reply.describe()}]."
        )
    return assignments, reply.cost_usd
