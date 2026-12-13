"""Multi-speaker timeline routing, active-span merging, and per-speaker dry audio isolation.

Used cleanly across Stage 2 (Gemini 4 Hydrogen `[LEFT]`/`[RIGHT]` speaker attribution),
Stage 3 (per-speaker Vertex TTS Voice Design + isolated dry tracks), and Stage 4
(Alibaba TBDub V1.1 active-span multi-speaker rendering with 6-frame cosine crossfade).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from app.pipeline.audio_utils import AlignedClip, assemble_timeline_and_mix
from app.schemas import FaceSlot, SpeechSegment


@dataclass
class SpeakerProfile:
    """Per-speaker vocal metadata and face slot assignment."""

    speaker_id: str
    speaker_slot: FaceSlot = "auto"
    segment_indices: list[int] = field(default_factory=list)
    total_speech_s: float = 0.0
    casting_instruction: str | None = None


def group_segments_by_speaker(
    segments: Sequence[SpeechSegment],
) -> dict[str, list[SpeechSegment]]:
    """Group speech segments by `speaker_id`, preserving chronological order within each speaker."""
    grouped: dict[str, list[SpeechSegment]] = {}
    for seg in sorted(segments, key=lambda s: (s.start, s.end, s.index)):
        spk = (seg.speaker_id or "SPEAKER_00").strip() or "SPEAKER_00"
        grouped.setdefault(spk, []).append(seg)
    return grouped


def _merge_intervals(
    intervals: Sequence[tuple[float, float]],
    *,
    merge_gap_s: float = 1e-6,
) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted((min(a, b), max(a, b)) for a, b in intervals if b > a)
    if not ordered:
        return []
    merged: list[tuple[float, float]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end + merge_gap_s:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def detect_overlapping_intervals(segments: Sequence[SpeechSegment]) -> list[tuple[float, float]]:
    """Return merged intervals where two or more distinct speakers speak simultaneously."""
    overlaps: list[tuple[float, float]] = []
    ordered = sorted(segments, key=lambda s: (s.start, s.end))
    for i, seg_a in enumerate(ordered):
        for seg_b in ordered[i + 1 :]:
            if seg_b.start >= seg_a.end:
                break
            if seg_a.speaker_id != seg_b.speaker_id:
                ov_start = max(seg_a.start, seg_b.start)
                ov_end = min(seg_a.end, seg_b.end)
                if ov_end > ov_start:
                    overlaps.append((round(ov_start, 3), round(ov_end, 3)))
    return _merge_intervals(overlaps)


def resolve_speaker_slot(
    speaker_id: str,
    spk_segments: Sequence[SpeechSegment],
    fallback_index: int,
) -> FaceSlot:
    """Determine canonical face slot ('left', 'right', or 'auto') for a speaker."""
    votes: dict[str, int] = {}
    for seg in spk_segments:
        if seg.speaker_slot in ("left", "right"):
            votes[seg.speaker_slot] = votes.get(seg.speaker_slot, 0) + 1
    if votes:
        winner = max(votes.items(), key=lambda kv: kv[1])[0]
        return "left" if winner == "left" else "right"

    upper = speaker_id.upper()
    if "LEFT" in upper:
        return "left"
    if "RIGHT" in upper:
        return "right"
    if fallback_index == 0:
        return "left"
    if fallback_index == 1:
        return "right"
    return "auto"


def build_speaker_profiles(
    segments: Sequence[SpeechSegment],
    *,
    multi_speaker: bool = False,
) -> dict[str, SpeakerProfile]:
    """Build per-speaker profiles with segment indices, face slots, and total speech time."""
    grouped = group_segments_by_speaker(segments)
    profiles: dict[str, SpeakerProfile] = {}
    is_multi = multi_speaker or len(grouped) > 1
    for idx, (spk_id, spk_segs) in enumerate(grouped.items()):
        total_s = round(sum(s.duration for s in spk_segs), 3)
        slot: FaceSlot = resolve_speaker_slot(spk_id, spk_segs, idx) if is_multi else "auto"
        profiles[spk_id] = SpeakerProfile(
            speaker_id=spk_id,
            speaker_slot=slot,
            segment_indices=[s.index for s in spk_segs],
            total_speech_s=total_s,
        )
    return profiles


def build_speaker_audio_mask_intervals(
    speaker_id: str,
    segments: Sequence[SpeechSegment],
    *,
    total_duration_s: float | None = None,
    pad_s: float = 0.04,
) -> list[tuple[float, float]]:
    """Build merged active speech intervals (seconds) for one speaker."""
    raw_spans: list[tuple[float, float]] = []
    for seg in segments:
        if seg.speaker_id != speaker_id:
            continue
        start = seg.placed_start if seg.placed_start is not None else seg.start
        end = seg.placed_end if seg.placed_end is not None else seg.end
        if end <= start:
            continue
        s = max(0.0, start - pad_s)
        e = end + pad_s
        if total_duration_s is not None:
            e = min(total_duration_s, e)
        if e > s:
            raw_spans.append((round(s, 3), round(e, 3)))
    return _merge_intervals(raw_spans)


def merge_speaker_active_spans(
    segments: Sequence[SpeechSegment],
    *,
    slot: FaceSlot,
    total_frames: int,
    fps: float = 25.0,
    pad_s: float = 0.40,
    merge_gap_s: float = 1.50,
) -> list[tuple[int, int]]:
    """Merge active speaking windows for `slot` into `[f0, f1)` frame spans for TBDub rendering.

    Only active speaking spans are sent through TBDub diffusion; silent listening frames stay
    100% pixel-identical to the original video, eliminating wasted compute and preventing
    spurious lip movement on silent listeners.
    """
    if total_frames <= 0:
        return []

    raw_ivs: list[tuple[float, float]] = []
    for seg in segments:
        if slot != "auto" and seg.speaker_slot != slot:
            continue
        raw_s, raw_e = float(seg.start), float(seg.end)
        if seg.placed_start is not None and seg.placed_end is not None:
            # Union of original spoken window and dubbed placement so early-finish tails feed
            # silence into TBDub (naturally closing the mouth) instead of leaking original lip motion.
            start_s = min(raw_s, float(seg.placed_start))
            end_s = max(raw_e, float(seg.placed_end))
        else:
            start_s, end_s = raw_s, raw_e
        if end_s > start_s:
            raw_ivs.append((start_s, end_s))

    if not raw_ivs:
        return []

    merged_s = _merge_intervals(raw_ivs, merge_gap_s=merge_gap_s)
    frame_spans: list[tuple[int, int]] = []
    for s_sec, e_sec in merged_s:
        f0 = max(0, int(math.floor((s_sec - pad_s) * fps)))
        f1 = min(total_frames, int(math.ceil((e_sec + pad_s) * fps)))
        if f1 > f0:
            if frame_spans and f0 <= frame_spans[-1][1]:
                frame_spans[-1] = (frame_spans[-1][0], max(frame_spans[-1][1], f1))
            else:
                frame_spans.append((f0, f1))
    return frame_spans


def isolate_speaker_audio_track(
    speaker_id: str,
    aligned_clips: Sequence[AlignedClip],
    segments: Sequence[SpeechSegment],
    *,
    total_duration_s: float,
    output_wav: Path,
    target_lufs: float = -16.0,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Assemble a DRY dubbed vocal track containing ONLY `speaker_id`'s aligned clips.

    Skips broadcast loudnorm (HuBERT performs per-utterance mean-variance normalization),
    making per-speaker dry isolation ~100x faster (~0.09s for 140s).
    """
    allowed_indices = {seg.index for seg in segments if seg.speaker_id == speaker_id}
    speaker_clips = [clip for clip in aligned_clips if clip.index in allowed_indices]
    return assemble_timeline_and_mix(
        speaker_clips,
        total_duration_s=total_duration_s,
        output_wav=output_wav,
        bg_stem_wav=None,
        mix_room_tone=False,
        target_lufs=target_lufs,
        normalize_loudness=False,
        ffmpeg_bin=ffmpeg_bin,
    )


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
    """Build generalized N-speaker Stage 4 routing payloads (supports 1, 2, 3, 4+ speakers).

    Each returned item has:
      {
        "speaker_id": str,
        "seat_x": float | None,          # normalized wide-shot seat position in [0.0, 1.0]
        "turns": [[f0, f1, x_or_none]],  # per-turn frame span + on-screen x (None = off-camera)
      }
    """
    if total_frames <= 0 or not segments:
        return []

    layout = speaker_layout or {}
    grouped = group_segments_by_speaker(segments)
    has_any_explicit_x = any(s.speaker_x is not None for s in segments)
    is_multi = multi_speaker or len(grouped) > 1

    def _fallback_seat_x(spk_id: str, spk_segs: Sequence[SpeechSegment]) -> float | None:
        if spk_id in layout:
            return round(max(0.0, min(1.0, float(layout[spk_id]))), 3)
        xs = [s.speaker_x for s in spk_segs if s.speaker_x is not None]
        if xs:
            xs_sorted = sorted(xs)
            return round(float(xs_sorted[len(xs_sorted) // 2]), 3)
        if not is_multi:
            return 0.5
        slot = resolve_speaker_slot(spk_id, spk_segs, 0)
        if slot == "left":
            return 0.25
        if slot == "right":
            return 0.75
        return 0.5

    payloads: list[dict] = []
    for spk_id, spk_segs in grouped.items():
        seat_x = _fallback_seat_x(spk_id, spk_segs)
        raw_turns: list[tuple[int, int, float | None]] = []
        for seg in spk_segs:
            raw_s, raw_e = float(seg.start), float(seg.end)
            if seg.placed_start is not None and seg.placed_end is not None:
                # Visual safety net: union(raw, placed) covers any early-finish tail with silent
                # dry audio through TBDub so the mouth closes naturally instead of exposing source speech.
                s_sec = min(raw_s, float(seg.placed_start))
                e_sec = max(raw_e, float(seg.placed_end))
            else:
                s_sec, e_sec = raw_s, raw_e
            if e_sec <= s_sec:
                continue
            f0 = max(0, int(math.floor((float(s_sec) - pad_s) * fps)))
            f1 = min(total_frames, int(math.ceil((float(e_sec) + pad_s) * fps)))
            if f1 <= f0:
                continue
            if seg.speaker_x is not None:
                tx: float | None = round(float(seg.speaker_x), 3)
            elif not is_multi:
                tx = 0.5
            elif not has_any_explicit_x:
                # Legacy plan with no speaker_x annotations -> assume on-camera at fallback seat
                tx = seat_x
            else:
                # Explicit null in an annotated plan means genuinely off-camera
                tx = None
            raw_turns.append((f0, f1, tx))

        if not raw_turns:
            continue

        # Merge nearby turns for the SAME speaker only when visibility matches (on-screen with on-screen)
        gap_frames = int(round(merge_gap_s * fps))
        merged: list[list] = []
        for f0, f1, tx in sorted(raw_turns, key=lambda r: (r[0], r[1])):
            if not merged:
                merged.append([f0, f1, tx])
                continue
            prev = merged[-1]
            same_vis = (prev[2] is None) == (tx is None)
            same_pos = same_vis and (
                tx is None or prev[2] is None or abs(float(prev[2]) - float(tx)) <= 0.22
            )
            if same_pos and f0 <= prev[1] + gap_frames:
                prev[1] = max(prev[1], f1)
                if tx is not None and prev[2] is not None:
                    prev[2] = round(0.5 * (float(prev[2]) + float(tx)), 3)
            else:
                merged.append([f0, f1, tx])

        payloads.append(
            {
                "speaker_id": spk_id,
                "seat_x": seat_x,
                "turns": merged,
            }
        )
    return payloads
