"""Stage 4 — Shot contact-sheet assembly for visual inspection by the calling agent."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Sequence


def select_anchor_shots(candidates: Sequence[dict], *, max_panels: int = 24) -> list[dict]:
    """Select up to `max_panels` anchor shots for visual inspection.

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
    per_spk_counts: dict[str, int] = {}
    for c in sorted(ordered, key=lambda x: int(x.get("total_speech_f", 0)), reverse=True):
        for sp in c["active_speakers"]:
            sid = sp["speaker_id"]
            if per_spk_counts.get(sid, 0) < 3 and len(selected_ids) < max_panels:
                selected_ids.add(int(c["shot_id"]))
                per_spk_counts[sid] = per_spk_counts.get(sid, 0) + 1

    for c in sorted(
        (x for x in ordered if int(x["num_faces"]) >= 2),
        key=lambda x: int(x.get("total_speech_f", 0)),
        reverse=True,
    ):
        if len(selected_ids) >= max_panels:
            break
        selected_ids.add(int(c["shot_id"]))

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
    """Assemble a high-legibility shot contact sheet JPEG via FFmpeg (~0.2s, 0 PIL/cv2 deps).

    Uses larger 512x288 tiles in a 3-column grid (or 480x270 in 4 columns for >12 shots) so
    multi-face track labels (`T0..T7`) remain readable without manual zoom-cropping. Stage 1 keyframes come in at
    512x288 (used as is) or 640x360 (4+ faces, scaled down), so no tile is ever upscaled.
    """
    panels = [c for c in anchor_candidates if c.get("keyframe_jpg")]
    if not panels:
        return b""

    dense = any(int(c.get("num_faces") or 0) >= 4 for c in panels)
    if len(panels) <= 12 or dense:
        cols = min(3, len(panels))
        cell_w, img_h, bar_h = 512, 288, 44
        font_sz, y1, y2 = 15, 5, 24
    else:
        cols = 4
        cell_w, img_h, bar_h = 480, 270, 42
        font_sz, y1, y2 = 14, 5, 23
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
            hdr2 = _escape_drawtext(f"Speaking: {spk_short}"[:54])

            lbl = f"[p{idx}]"
            filter_parts.append(
                f"[{idx}:v]scale={cell_w}:{img_h}:flags=lanczos,setsar=1,"
                f"pad={cell_w}:{cell_h}:0:{bar_h}:color=0x181c24,"
                f"drawtext=text='{hdr1}':x=8:y={y1}:fontsize={font_sz}:fontcolor=white,"
                f"drawtext=text='{hdr2}':x=8:y={y2}:fontsize={font_sz}:fontcolor=0xa0f0ff,"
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
            "3",
            str(out_jpg),
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        return out_jpg.read_bytes()
