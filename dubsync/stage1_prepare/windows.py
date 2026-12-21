"""Stage 1 / Stage 3 speaker window & acoustic vocal-envelope helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from dubsync.types import FaceSlot, SpeechSegment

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


def extract_vocal_windows_from_envelope(
    vocal_rms_db: Sequence[float],
    *,
    fps: float = 25.0,
    min_window_s: float = 0.30,
    merge_gap_s: float = 0.28,
) -> list[tuple[float, float]]:
    """Extract clean foreground speech intervals `[(start_s, end_s), ...]` from a 25 fps vocal envelope.

    Uses an adaptive `max(-58 dB, p95 - 22 dB)` threshold so loud action movies (`p95 ~ -11 dB`)
    and quiet broadcasts (`p95 ~ -33 dB`) both yield exact vocal activity spans (zero extra ML models).
    Fed directly into Stage 2 Hydrogen Director as its acoustic timeline ruler so timestamps and
    syllable budgets are natively accurate with zero post-hoc boundary patching.
    """
    if not vocal_rms_db or fps <= 0:
        return []

    n_f = len(vocal_rms_db)
    sorted_db = sorted(float(x) for x in vocal_rms_db)
    p95_db = sorted_db[int(0.95 * (n_f - 1))]
    if p95_db < -60.0:
        return []

    thresh_db = max(-58.0, p95_db - 22.0)
    raw_sp = [float(d) >= thresh_db for d in vocal_rms_db]

    spans: list[list[float]] = []
    in_sp = False
    st_f = 0
    for f_idx, active in enumerate(raw_sp):
        if active and not in_sp:
            in_sp = True
            st_f = f_idx
        elif not active and in_sp:
            in_sp = False
            spans.append([st_f / float(fps), f_idx / float(fps)])
    if in_sp:
        spans.append([st_f / float(fps), n_f / float(fps)])

    merged: list[list[float]] = []
    for a, b in spans:
        if merged and (a - merged[-1][1]) < merge_gap_s:
            merged[-1][1] = b
        else:
            merged.append([a, b])

    return [(round(a, 2), round(b, 2)) for a, b in merged if (b - a) >= min_window_s]


def extract_clean_vocal_windows(
    source_video: Path,
    bg_wav: Path,
    *,
    ffmpeg_bin: str = "ffmpeg",
    fps: float = 25.0,
    min_window_s: float = 0.30,
    merge_gap_s: float = 0.28,
) -> list[tuple[float, float]]:
    """Measure the exact 25 fps clean-vocal speech windows (`orig_audio - bg_stem`) for Stage 2 input."""
    import array
    import subprocess
    import wave

    if not source_video.exists() or not bg_wav.exists():
        return []

    try:
        # Stream 44.1 kHz stereo PCM16 directly from FFmpeg stdout (zero temp file!)
        proc = subprocess.run(
            [
                ffmpeg_bin,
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
                "-f",
                "s16le",
                "pipe:1",
            ],
            capture_output=True,
            check=True,
        )
        with wave.open(str(bg_wav), "rb") as wf:
            sr_b, ch_b, nf_b = wf.getframerate(), wf.getnchannels(), wf.getnframes()
            bg_raw = wf.readframes(nf_b)
        if sr_b != 44100 or not proc.stdout or not bg_raw:
            return []

        try:
            import numpy as np

            orig_i16 = np.frombuffer(proc.stdout, dtype=np.int16)
            mono_o = orig_i16[: (len(orig_i16) // 2) * 2].reshape(-1, 2).mean(axis=1, dtype=np.float32) * (1.0 / 32768.0)
            bg_i16 = np.frombuffer(bg_raw, dtype=np.int16)
            if ch_b == 2:
                mono_b = bg_i16[: (len(bg_i16) // 2) * 2].reshape(-1, 2).mean(axis=1, dtype=np.float32) * (1.0 / 32768.0)
            else:
                mono_b = bg_i16.astype(np.float32) * (1.0 / 32768.0)
            n = min(len(mono_o), len(mono_b))
            win = max(1, int(round(sr_b / float(fps))))
            n_wins = n // win
            if n_wins <= 0:
                return []
            diff = (mono_o[: n_wins * win] - mono_b[: n_wins * win]).reshape(n_wins, win)
            rms = np.sqrt(np.mean(diff * diff, axis=1, dtype=np.float64)) + 1e-12
            rms_db = (20.0 * np.log10(rms)).tolist()
        except ImportError:
            buf_o = array.array("h")
            buf_o.frombytes(proc.stdout)
            mono_o_l = [0.5 * (buf_o[k] + buf_o[k + 1]) / 32768.0 for k in range(0, len(buf_o) - 1, 2)]
            buf_b = array.array("h")
            buf_b.frombytes(bg_raw)
            if ch_b == 2:
                mono_b_l = [0.5 * (buf_b[k] + buf_b[k + 1]) / 32768.0 for k in range(0, len(buf_b) - 1, 2)]
            else:
                mono_b_l = [x / 32768.0 for x in buf_b]
            n = min(len(mono_o_l), len(mono_b_l))
            win = max(1, int(round(sr_b / float(fps))))
            rms_db = []
            for start_i in range(0, n - win + 1, win):
                acc = 0.0
                for k in range(start_i, start_i + win):
                    d = mono_o_l[k] - mono_b_l[k]
                    acc += d * d
                rms_db.append(20.0 * math.log10(math.sqrt(acc / float(win)) + 1e-12))
    except Exception:
        return []

    return extract_vocal_windows_from_envelope(
        rms_db,
        fps=fps,
        min_window_s=min_window_s,
        merge_gap_s=merge_gap_s,
    )
