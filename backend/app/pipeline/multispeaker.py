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


def build_speaker_reference_windows(
    segments: Sequence[SpeechSegment],
    *,
    max_total_s: float = 20.0,
    min_seg_s: float = 0.35,
    edge_trim_s: float = 0.05,
) -> dict[str, list[list[float]]]:
    """Select up to `max_total_s` of clean non-overlapping source intervals per speaker for voice timbre extraction."""
    if not segments:
        return {}

    overlaps = detect_overlapping_intervals(segments)
    grouped = group_segments_by_speaker(segments)
    out: dict[str, list[list[float]]] = {}

    for spk_id, spk_segs in grouped.items():
        clean_pieces: list[tuple[float, float]] = []
        for seg in spk_segs:
            pieces = [(float(seg.start), float(seg.end))]
            for ov_s, ov_e in overlaps:
                next_pieces: list[tuple[float, float]] = []
                for a, b in pieces:
                    if ov_e <= a or ov_s >= b:
                        next_pieces.append((a, b))
                    else:
                        if ov_s > a:
                            next_pieces.append((a, ov_s))
                        if ov_e < b:
                            next_pieces.append((ov_e, b))
                pieces = next_pieces
            for a, b in pieces:
                if b - a > 0.60:
                    a += edge_trim_s
                    b -= edge_trim_s
                if b - a >= min_seg_s:
                    clean_pieces.append((round(a, 3), round(b, 3)))

        # Prefer longest clean utterances first up to max_total_s, then sort chronologically
        clean_pieces.sort(key=lambda iv: iv[1] - iv[0], reverse=True)
        picked: list[tuple[float, float]] = []
        acc = 0.0
        for a, b in clean_pieces:
            if acc >= max_total_s:
                break
            take = min(b - a, max_total_s - acc)
            if take >= min_seg_s:
                picked.append((round(a, 3), round(a + take, 3)))
                acc += take
        picked.sort(key=lambda iv: iv[0])
        if picked:
            out[spk_id] = [[a, b] for a, b in picked]
    return out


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


def snap_segments_to_vocal_envelope(
    segments: Sequence[SpeechSegment],
    vocal_rms_db: Sequence[float],
    *,
    fps: float = 25.0,
) -> tuple[list[SpeechSegment], int]:
    """Align Director clause boundaries to the actual Stage 1 clean-vocal energy envelope.

    A 1-2 fps video LLM can drift ±0.5s on short utterances inside noisy scenes (causing early speech
    during non-speaking motion or leaving an un-dubbed tail mouth). Using the studio-clean denoised
    foreground vocal envelope (`orig - bg_stem` at 25 fps, zero extra GPU/API cost):
      - Trims dead-silence leading drift onto the true vocal onset (`-0.04s` breath pad).
      - Extends cut-off tails cleanly across active speech into unallocated gap before `next.start`.
      - Pulls back mid-word late starts into unallocated gap after `prev.end`.
      - Never violates ordering, never steals neighbor speech, never shrinks a clause below 0.45s/50%.
    """
    if not segments or not vocal_rms_db or fps <= 0:
        return list(segments), 0

    n_f = len(vocal_rms_db)
    total_dur = n_f / float(fps)
    sorted_db = sorted(float(x) for x in vocal_rms_db)
    p95_db = sorted_db[int(0.95 * (n_f - 1))]
    if p95_db < -60.0:
        return list(segments), 0

    speech_thresh_db = max(-58.0, p95_db - 22.0)
    raw_sp = [float(d) >= speech_thresh_db for d in vocal_rms_db]
    # Bridge brief <=80ms (2-frame) plosive closures inside words
    sp = list(raw_sp)
    for idx in range(1, n_f - 2):
        if raw_sp[idx - 1] and (raw_sp[idx + 1] or raw_sp[idx + 2]):
            sp[idx] = True

    out = [seg.model_copy(deep=True) for seg in segments]
    snapped_count = 0

    for i, seg in enumerate(out):
        s0, s1 = float(seg.start), float(seg.end)
        if s1 <= s0:
            continue
        prev_end = float(out[i - 1].end) if i > 0 else 0.0
        next_start = float(out[i + 1].start) if i + 1 < len(out) else total_dur
        f0 = max(0, min(n_f - 1, int(round(s0 * fps))))
        f1 = max(0, min(n_f - 1, int(round(s1 * fps))))
        new_s0, new_s1 = s0, s1

        # Rule A: Leading dead silence -> advance start to actual vocal onset
        if not any(sp[f0 : min(n_f, f0 + 3)]):
            lim_f = min(n_f - 1, int(round(min(s1 - 0.35, s0 + 0.90) * fps)))
            for f in range(f0, lim_f + 1):
                if sp[f]:
                    cand = max(s0, f / fps - 0.04)
                    if cand - s0 >= 0.12:
                        new_s0 = round(cand, 3)
                    break
        # Rule C: Mid-word late start -> pull back cleanly if silence precedes before prev_end
        elif sp[f0] and (s0 - prev_end) >= 0.12:
            lim_b = max(int(round((prev_end + 0.04) * fps)), int(round((s0 - 0.50) * fps)))
            f_scan = f0
            found_sil = False
            while f_scan > lim_b:
                if not any(sp[max(0, f_scan - 3) : f_scan]):
                    found_sil = True
                    break
                f_scan -= 1
            if found_sil and (f0 - f_scan) >= 3:
                new_s0 = round(max(prev_end + 0.04, f_scan / fps - 0.04), 3)

        # Rule B: Mid-word cut-off end -> extend across active speech tail into gap before next_start
        if sp[f1] and (next_start - s1) >= 0.12:
            lim_e = min(n_f - 1, int(round(min(next_start - 0.04, s1 + 0.85) * fps)))
            f_scan = f1
            found_sil = False
            while f_scan < lim_e:
                if not any(sp[f_scan : min(n_f, f_scan + 3)]):
                    found_sil = True
                    break
                f_scan += 1
            if found_sil and (f_scan - f1) >= 2:
                new_s1 = round(min(next_start - 0.04, f_scan / fps + 0.04), 3)

        if (
            new_s0 >= prev_end - 1e-3
            and new_s1 <= next_start + 1e-3
            and (new_s1 - new_s0) >= max(0.45, 0.50 * (s1 - s0))
            and (abs(new_s0 - s0) >= 0.04 or abs(new_s1 - s1) >= 0.04)
        ):
            seg.start = round(max(prev_end, new_s0), 3)
            seg.end = round(min(next_start, new_s1), 3)
            snapped_count += 1

    return out, snapped_count


def snap_segments_to_source_vad(
    segments: Sequence[SpeechSegment],
    source_video: Path,
    bg_wav: Path,
    *,
    ffmpeg_bin: str = "ffmpeg",
    fps: float = 25.0,
) -> tuple[list[SpeechSegment], int]:
    """Compute the 25 fps clean-vocal envelope (`orig - bg_stem`) and snap Director timestamps."""
    import array
    import subprocess
    import tempfile
    import wave

    if not segments or not source_video.exists() or not bg_wav.exists():
        return list(segments), 0

    try:
        with tempfile.TemporaryDirectory(prefix="dubsync_vad_") as tmp:
            orig_wav = Path(tmp) / "orig_44k.wav"
            subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(source_video),
                    "-vn",
                    "-ac",
                    "2",
                    "-ar",
                    "44100",
                    "-c:a",
                    "pcm_s16le",
                    str(orig_wav),
                ],
                check=True,
            )

            def _read_mono(path: Path) -> tuple[int, list[float]]:
                with wave.open(str(path), "rb") as wf:
                    sr, ch, nf = wf.getframerate(), wf.getnchannels(), wf.getnframes()
                    buf = array.array("h")
                    buf.frombytes(wf.readframes(nf))
                if ch == 2:
                    return sr, [0.5 * (buf[k] + buf[k + 1]) / 32768.0 for k in range(0, len(buf) - 1, 2)]
                return sr, [x / 32768.0 for x in buf]

            sr_o, mono_o = _read_mono(orig_wav)
            sr_b, mono_b = _read_mono(bg_wav)
            if sr_o != sr_b or not mono_o or not mono_b:
                return list(segments), 0
            n = min(len(mono_o), len(mono_b))
            win = max(1, int(round(sr_o / float(fps))))
            rms_db: list[float] = []
            for start_i in range(0, n - win + 1, win):
                acc = 0.0
                for k in range(start_i, start_i + win):
                    diff = mono_o[k] - mono_b[k]
                    acc += diff * diff
                rms = math.sqrt(acc / float(win)) + 1e-12
                rms_db.append(20.0 * math.log10(rms))
    except Exception:
        return list(segments), 0

    return snap_segments_to_vocal_envelope(segments, rms_db, fps=fps)
