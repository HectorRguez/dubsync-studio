"""Speech windows and calm voice-clone reference windows derived from Stage 1 vocal loudness."""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Mapping, Sequence

from libredub.types import SpeechSegment

if TYPE_CHECKING:
    import numpy as np

_STRAINED_STYLE_RE = re.compile(
    r"\b(?:shout\w*|scream\w*|yell\w*|roar\w*|radio|walkie|phone|whisper\w*|laugh\w*|chuckl\w*|cry\w*|sob\w*|cheer\w*|hype\w*)\b",
    re.IGNORECASE,
)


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


def _is_strained_reference_segment(seg: SpeechSegment) -> bool:
    """True when a segment is shouting, radio-distorted, whispered, or laughing (poor timbre ref)."""
    if abs(float(seg.energy_offset_db or 0.0)) >= 1.2:
        return True
    style = (seg.delivery_style or "").strip()
    if style and _STRAINED_STYLE_RE.search(style):
        return True
    txt = f"{seg.text or ''} {seg.translated_text or ''}".lower()
    if any(tag in txt for tag in ("<laugh>", "<chuckle>", "<gasp>", "<whisper>")):
        return True
    return False


def _segment_active_rms_db(
    seg: SpeechSegment,
    env_10hz_db: Sequence[float] | None,
) -> float | None:
    if not env_10hz_db:
        return None
    i0 = max(0, min(len(env_10hz_db) - 1, int(math.floor(float(seg.start) * 10.0))))
    i1 = max(i0 + 1, min(len(env_10hz_db), int(math.ceil(float(seg.end) * 10.0))))
    active = sorted(float(v) for v in env_10hz_db[i0:i1] if float(v) > -48.0)
    if not active:
        return None
    return active[int(round((len(active) - 1) * 0.75))]


def _subtract_overlaps(
    span: tuple[float, float],
    overlaps: Sequence[tuple[float, float]],
    *,
    edge_trim_s: float = 0.05,
    min_seg_s: float = 0.35,
) -> list[tuple[float, float]]:
    pieces = [(float(span[0]), float(span[1]))]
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
    out: list[tuple[float, float]] = []
    for a, b in pieces:
        if b - a > 0.60:
            a += edge_trim_s
            b -= edge_trim_s
        if b - a >= min_seg_s:
            out.append((round(a, 3), round(b, 3)))
    return out


def build_speaker_reference_windows(
    segments: Sequence[SpeechSegment],
    *,
    max_total_s: float = 10.0,
    min_seg_s: float = 0.35,
    edge_trim_s: float = 0.05,
    preferred_voice_refs: Mapping[str, Sequence[float]] | None = None,
    source_vocal_rms_10hz_db: Sequence[float] | None = None,
) -> dict[str, list[list[float]]]:
    """Select clean, calm, non-overlapping baseline intervals per speaker for voice timbre cloning.

    Priority per speaker:
      1. `preferred_voice_refs[spk]` chosen by Stage 2 Director (clipped against cross-speaker overlaps)
         whenever it yields >= 1.0s of clean speech — avoids polluting timbre with shouting or radio lines.
      2. Non-overlapping calm segments (excluding shouting/radio/whisper/laugh metadata and acoustic
         loudness spikes > +4 dB above that speaker's median active RMS).
      3. Graceful fallback to all non-overlapping segments if a speaker has < 1.0s of calm speech.
    """
    if not segments:
        return {}

    overlaps = detect_overlapping_intervals(segments)
    grouped = group_segments_by_speaker(segments)
    pref_map = preferred_voice_refs or {}
    out: dict[str, list[list[float]]] = {}

    for spk_id, spk_segs in grouped.items():
        # 1. Prefer Stage 2 Director's explicit calm baseline span when valid & non-overlapping
        raw_pref = pref_map.get(spk_id)
        if raw_pref is not None and len(raw_pref) >= 2:
            try:
                pa, pb = float(raw_pref[0]), float(raw_pref[1])
            except (TypeError, ValueError):
                pa, pb = 0.0, 0.0
            if pb - pa >= 1.0:
                pref_pieces = _subtract_overlaps(
                    (pa, min(pb, pa + max_total_s)),
                    overlaps,
                    edge_trim_s=edge_trim_s,
                    min_seg_s=min_seg_s,
                )
                if sum(b - a for a, b in pref_pieces) >= 1.0:
                    out[spk_id] = [[a, b] for a, b in pref_pieces]
                    continue

        # 2. Score segments to prefer calm unstrained baseline speech over shouting/radio/laughter
        seg_rms: dict[int, float] = {}
        if source_vocal_rms_10hz_db:
            for seg in spk_segs:
                val = _segment_active_rms_db(seg, source_vocal_rms_10hz_db)
                if val is not None:
                    seg_rms[seg.index] = val
        rms_vals = sorted(seg_rms.values())
        med_rms_db = rms_vals[len(rms_vals) // 2] if len(rms_vals) >= 2 else None

        calm_pieces: list[tuple[float, float]] = []
        fallback_pieces: list[tuple[float, float]] = []
        for seg in spk_segs:
            pieces = _subtract_overlaps(
                (float(seg.start), float(seg.end)),
                overlaps,
                edge_trim_s=edge_trim_s,
                min_seg_s=min_seg_s,
            )
            if not pieces:
                continue
            loud_spike = (
                med_rms_db is not None
                and seg.index in seg_rms
                and (seg_rms[seg.index] - med_rms_db) > 4.0
            )
            if _is_strained_reference_segment(seg) or loud_spike:
                fallback_pieces.extend(pieces)
            else:
                calm_pieces.extend(pieces)

        source_pool = calm_pieces if sum(b - a for a, b in calm_pieces) >= 1.0 else (calm_pieces + fallback_pieces)

        # Prefer longest clean utterances first up to max_total_s, then sort chronologically
        source_pool.sort(key=lambda iv: iv[1] - iv[0], reverse=True)
        picked: list[tuple[float, float]] = []
        acc = 0.0
        for a, b in source_pool:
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


def extract_vocal_windows_from_envelope(
    vocal_rms_db: Sequence[float],
    *,
    fps: float = 25.0,
    min_window_s: float = 0.30,
    merge_gap_s: float = 0.35,
) -> list[tuple[float, float]]:
    """Extract clean foreground speech + vocal-reaction intervals `[(start_s, end_s), ...]` from a 25 fps vocal envelope.

    Uses dual-threshold hysteresis (`core_db = max(-58, p95 - 22)` for definite speech,
    `tail_db = max(-58, p95 - 30)` for soft vocal reactions like chuckles, laughs, sighs, or whispers
    attached to speech) so loud shouting later in a clip never clips quiet laughs earlier in the clip,
    while pure music/SFX silence remains excluded.
    """
    if not vocal_rms_db or fps <= 0:
        return []

    n_f = len(vocal_rms_db)
    vals = [float(x) for x in vocal_rms_db]
    sorted_db = sorted(vals)
    p95_db = sorted_db[int(0.95 * (n_f - 1))]
    if p95_db < -60.0:
        return []

    core_db = max(-58.0, p95_db - 22.0)
    tail_db = max(-58.0, p95_db - 30.0)

    # First mark frames above the softer vocal-tail floor, then keep any merged span that
    # contains at least one core speech frame (or is itself a sustained vocal burst >= min_window_s).
    # This avoids gating out soft chuckles/sighs (-30 to -35 dB) next to speech when shouting
    # raises clip-wide p95, without letting quiet background bleed create false windows.
    raw_spans: list[list[float]] = []
    in_sp = False
    st_f = 0
    has_core = False
    for f_idx, db in enumerate(vals):
        active = db >= tail_db
        if active and not in_sp:
            in_sp = True
            st_f = f_idx
            has_core = db >= core_db
        elif active and in_sp:
            if db >= core_db:
                has_core = True
        elif not active and in_sp:
            in_sp = False
            raw_spans.append([st_f / float(fps), f_idx / float(fps), 1.0 if has_core else 0.0])
    if in_sp:
        raw_spans.append([st_f / float(fps), n_f / float(fps), 1.0 if has_core else 0.0])

    merged: list[list[float]] = []
    for a, b, core_flag in raw_spans:
        if merged and (a - merged[-1][1]) < merge_gap_s:
            merged[-1][1] = b
            merged[-1][2] = max(merged[-1][2], core_flag)
        else:
            merged.append([a, b, core_flag])

    return [
        (round(a, 2), round(b, 2))
        for a, b, core_flag in merged
        if core_flag > 0.0 and (b - a) >= min_window_s
    ]


def vocal_envelope_db(source_pcm16: "np.ndarray", bg_pcm16: "np.ndarray", sample_rate: int, *, fps: float = 25.0) -> list[float]:
    """Per-frame loudness (dBFS) of `source - background`, i.e. every foreground voice incl. soft reactions.

    Both inputs are int16 `[samples, 2]`. Runs on the GPU worker, which already holds both signals.
    """
    import numpy as np

    n = min(len(source_pcm16), len(bg_pcm16))
    win = max(1, int(round(sample_rate / float(fps))))
    n_wins = n // win
    if n_wins <= 0:
        return []
    source = source_pcm16[: n_wins * win].mean(axis=1, dtype=np.float32) * (1.0 / 32768.0)
    background = bg_pcm16[: n_wins * win].mean(axis=1, dtype=np.float32) * (1.0 / 32768.0)
    diff = (source - background).reshape(n_wins, win)
    rms = np.sqrt(np.mean(diff * diff, axis=1, dtype=np.float64)) + 1e-12
    return (20.0 * np.log10(rms)).tolist()


def find_untranscribed_vocal_tails(
    vocal_windows: Sequence[tuple[float, float]],
    words: Sequence[Mapping[str, object]],
    *,
    min_tail_s: float = 0.45,
) -> list[dict[str, object]]:
    """Find active Stage 1 vocal spans with no transcribed ASR words (catches laughs, chuckles, sighs).

    Compares Stage 1 hysteresis vocal windows against ASR word timestamps. Any continuous gap
    `>= min_tail_s` inside an active vocal window that contains no transcribed words is reported
    along with the immediately preceding word so the calling agent can restore `<chuckle>`/`<laugh>`
    cues without running an extra audio LLM.
    """
    parsed_words: list[tuple[float, float, str]] = []
    for entry in words:
        w_txt = str(entry.get("w") or entry.get("word") or entry.get("text") or "").strip()
        if not w_txt:
            continue
        ts = entry.get("ts")
        if isinstance(ts, (list, tuple)) and len(ts) >= 2 and ts[0] is not None and ts[1] is not None:
            s, e = float(ts[0]), float(ts[1])
        else:
            raw_s = entry.get("start") if entry.get("start") is not None else entry.get("s")
            raw_e = entry.get("end") if entry.get("end") is not None else entry.get("e")
            if raw_s is None or raw_e is None:
                continue
            s, e = float(raw_s), float(raw_e)
        if e < s:
            e = s
        parsed_words.append((s, e, w_txt))
    parsed_words.sort(key=lambda t: (t[0], t[1]))

    tails: list[dict[str, object]] = []
    for win_s, win_e in vocal_windows:
        ws, we = float(win_s), float(win_e)
        if we - ws < min_tail_s:
            continue
        inside = [(max(ws, s), min(we, e), txt) for s, e, txt in parsed_words if e >= ws - 0.15 and s <= we + 0.15]
        if not inside:
            prev_word = next((txt for s, e, txt in reversed(parsed_words) if e <= ws + 0.2), "")
            tails.append(
                {
                    "start_s": round(ws, 2),
                    "end_s": round(we, 2),
                    "duration_s": round(we - ws, 2),
                    "after_word": prev_word,
                    "window": [round(ws, 2), round(we, 2)],
                    "hint": "untranscribed vocalization (possible laugh, chuckle, sigh, gasp, or quiet interjection)",
                }
            )
            continue

        # Leading untranscribed vocalization before first word in window
        first_s = inside[0][0]
        if first_s - ws >= min_tail_s:
            prev_word = next((txt for s, e, txt in reversed(parsed_words) if e <= ws + 0.2), "")
            tails.append(
                {
                    "start_s": round(ws, 2),
                    "end_s": round(first_s, 2),
                    "duration_s": round(first_s - ws, 2),
                    "after_word": prev_word,
                    "window": [round(ws, 2), round(we, 2)],
                    "hint": "untranscribed leading vocalization (possible breath, sigh, laugh, or quiet interjection)",
                }
            )

        # Interior gaps and trailing vocal tails (e.g. chuckle right after "rock star.")
        cursor = inside[0][1]
        last_word = inside[0][2]
        for s, e, txt in inside[1:]:
            if s - cursor >= min_tail_s:
                tails.append(
                    {
                        "start_s": round(cursor, 2),
                        "end_s": round(s, 2),
                        "duration_s": round(s - cursor, 2),
                        "after_word": last_word,
                        "window": [round(ws, 2), round(we, 2)],
                        "hint": "untranscribed vocalization (possible laugh, chuckle, sigh, or gasp)",
                    }
                )
            if e >= cursor:
                cursor = e
                last_word = txt
        if we - cursor >= min_tail_s:
            tails.append(
                {
                    "start_s": round(cursor, 2),
                    "end_s": round(we, 2),
                    "duration_s": round(we - cursor, 2),
                    "after_word": last_word,
                    "window": [round(ws, 2), round(we, 2)],
                    "hint": "untranscribed trailing vocalization (likely laugh, chuckle, sigh, or gasp)",
                }
            )
    return tails
