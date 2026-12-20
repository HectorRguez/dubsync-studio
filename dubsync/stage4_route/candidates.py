"""Stage 4 — Per-speaker render turns, shot routing candidates, and contact-sheet builder."""

from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path
from typing import Sequence

from dubsync.stage1_prepare.windows import group_segments_by_speaker
from dubsync.types import SpeechSegment

def build_speaker_render_turns(
    segments: Sequence[SpeechSegment],
    speaker_layout: dict[str, float] | None = None,
    *,
    total_frames: int,
    fps: float = 25.0,
    multi_speaker: bool = False,
    pad_s: float = 0.28,
    merge_gap_s: float = 1.00,
) -> list[dict]:
    """Build per-speaker active frame turns (`union(raw, placed)`) + unpadded `src_turns` for ASD routing.

    Every speaker gets:
      - `turns`: padded `union(raw, placed)` frame spans for TBDub lip-sync rendering
      - `src_turns`: unpadded original `[seg.start, seg.end]` source speech spans so Light-ASD
        evaluates strictly over original spoken frames (never padded silent tails).
    """
    del speaker_layout, multi_speaker
    if total_frames <= 0 or not segments:
        return []

    grouped = group_segments_by_speaker(segments)
    gap_frames = int(round(merge_gap_s * fps))
    src_gap_frames = max(2, int(round(0.20 * fps)))
    payloads: list[dict] = []

    for spk_id, spk_segs in grouped.items():
        raw_turns: list[tuple[int, int]] = []
        src_raw_turns: list[tuple[int, int]] = []
        for seg in spk_segs:
            raw_s, raw_e = float(seg.start), float(seg.end)
            if raw_e > raw_s:
                sf0 = max(0, int(math.floor(raw_s * fps)))
                sf1 = min(total_frames, int(math.ceil(raw_e * fps)))
                if sf1 > sf0:
                    src_raw_turns.append((sf0, sf1))
            if seg.placed_start is not None and seg.placed_end is not None:
                # Visual safety net: union(raw, placed) feeds silence on early-finish tails
                # so TBDub closes the speaker's mouth cleanly instead of exposing source speech.
                s_sec = min(raw_s, float(seg.placed_start))
                e_sec = max(raw_e, float(seg.placed_end))
            else:
                s_sec, e_sec = raw_s, raw_e
            if e_sec <= s_sec:
                continue
            f0 = max(0, int(math.floor((s_sec - pad_s) * fps)))
            f1 = min(total_frames, int(math.ceil((e_sec + pad_s) * fps)))
            if f1 > f0:
                raw_turns.append((f0, f1))

        if not raw_turns:
            continue

        merged: list[list[int]] = []
        for f0, f1 in sorted(raw_turns):
            if merged and f0 <= merged[-1][1] + gap_frames:
                merged[-1][1] = max(merged[-1][1], f1)
            else:
                merged.append([f0, f1])

        merged_src: list[list[int]] = []
        for sf0, sf1 in sorted(src_raw_turns):
            if merged_src and sf0 <= merged_src[-1][1] + src_gap_frames:
                merged_src[-1][1] = max(merged_src[-1][1], sf1)
            else:
                merged_src.append([sf0, sf1])

        payloads.append({"speaker_id": spk_id, "turns": merged, "src_turns": merged_src or merged})
    return payloads


def _merge_frame_spans(
    ivs: Sequence[tuple[int, int]],
    *,
    n_frames: int,
    gap_f: int = 25,
) -> list[tuple[int, int]]:
    if not ivs:
        return []
    ordered = sorted((max(0, int(a)), min(n_frames, int(b))) for a, b in ivs if int(b) > int(a))
    out: list[list[int]] = []
    for a, b in ordered:
        if out and a <= out[-1][1] + gap_f:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(x[0], x[1]) for x in out if x[1] - x[0] >= 4]


def build_shot_routing_candidates(
    raw_tracks: dict,
    speaker_turns: Sequence[dict],
    *,
    fps: float = 25.0,
) -> tuple[list[dict], dict]:
    """Pair tracked face shots with overlapping speaker turns (zero spatial/seat_x heuristics).

    Each `speaker_turns` entry has:
      `{"speaker_id": str, "audio_key": str, "turns": [[f0, f1, ...], ...]}`
    Returns `(candidates, prep_stats)`.
    """
    n_frames = int(raw_tracks["total_frames"])
    shots = raw_tracks.get("shots") or []

    candidates: list[dict] = []
    broll_shots_skipped = 0

    for shot in shots:
        shot_id = int(shot["shot_id"])
        s0, s1 = int(shot["s0"]), int(shot["s1"])
        tracks = shot.get("tracks") or []
        if s1 <= s0:
            continue

        active_speakers: list[dict] = []
        for sj in speaker_turns:
            ivs: list[tuple[int, int]] = []
            for t in sj.get("turns") or []:
                a = max(s0, int(t[0]))
                b = min(s1, int(t[1]))
                if b - a >= 2:
                    ivs.append((a, b))
            merged = _merge_frame_spans(ivs, n_frames=n_frames, gap_f=25)
            if merged:
                src_ivs: list[tuple[int, int]] = []
                for st in sj.get("src_turns") or sj.get("turns") or []:
                    sa = max(s0, int(st[0]))
                    sb = min(s1, int(st[1]))
                    if sb - sa >= 2:
                        src_ivs.append((sa, sb))
                merged_src = _merge_frame_spans(src_ivs, n_frames=n_frames, gap_f=6) or merged
                active_speakers.append(
                    {
                        "speaker_id": str(sj["speaker_id"]),
                        "audio_key": str(sj.get("audio_key") or f"spk_{sj['speaker_id']}.wav"),
                        "spans": merged,
                        "src_spans": merged_src,
                        "total_f": sum(b - a for a, b in merged),
                    }
                )

        if not active_speakers:
            continue
        if not tracks:
            broll_shots_skipped += 1
            continue

        active_speakers.sort(key=lambda d: d["total_f"], reverse=True)
        candidates.append(
            {
                "shot_id": shot_id,
                "s0": s0,
                "s1": s1,
                "time_range": f"{s0 / fps:.1f}s-{s1 / fps:.1f}s",
                "keyframe_idx": int(shot.get("keyframe_idx", (s0 + s1) // 2)),
                "keyframe_jpg": bytes(shot.get("keyframe_jpg") or b""),
                "num_faces": len(tracks),
                "total_speech_f": sum(d["total_f"] for d in active_speakers),
                "active_speakers": active_speakers,
                "tracks": tracks,
            }
        )

    base_stats = dict(raw_tracks.get("stats") or {})
    stats = {
        **base_stats,
        "active_shots": len(candidates),
        "broll_shots_skipped": broll_shots_skipped,
        "max_faces_in_shot": max((c["num_faces"] for c in candidates), default=0),
    }
    return candidates, stats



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

    with tempfile.TemporaryDirectory(prefix="dubsync_sheet_") as tmp:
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

