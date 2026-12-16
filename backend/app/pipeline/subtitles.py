"""Zero-cost SRT and WebVTT subtitle generation from Stage 2 (Director) and Stage 3 (Voice) timestamps.

Because Stage 2 (Whisper-large-v3-turbo + Qwen4-35B-A3B Director) already provides pause-aligned
timestamps in the source language and Stage 3 (Fish Audio Drama 3 + OpenVoice v2) places every
synthesized target-language clause onto the final timeline, all four subtitle files (`subtitles_target.srt`, `subtitles_target.vtt`,
`subtitles_source.srt`, `subtitles_source.vtt`) are produced deterministically on CPU with zero
extra GPU compute.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from app.pipeline.audio_utils import AlignedClip
from app.schemas import SpeechSegment

DEFAULT_MAX_CHARS_PER_LINE = 42
DEFAULT_MAX_LINES = 2

_WHITESPACE_RE = re.compile(r"\s+")
_VOCAL_TAG_RE = re.compile(r"<[^<>]{1,32}>")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")


@dataclass(frozen=True)
class SubtitleCue:
    """A single timed subtitle cue."""

    index: int
    start_s: float
    end_s: float
    text: str


@dataclass(frozen=True)
class SubtitleArtifacts:
    """Paths to all four zero-cost subtitle files generated for a dubbing job."""

    target_srt: Path
    target_vtt: Path
    source_srt: Path
    source_vtt: Path


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds strictly per SubRip spec: ``HH:MM:SS,mmm``."""
    total_ms = max(0, int(round(float(seconds) * 1000)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def format_vtt_timestamp(seconds: float) -> str:
    """Format seconds strictly per WebVTT spec: ``HH:MM:SS.mmm``."""
    total_ms = max(0, int(round(float(seconds) * 1000)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def _clean_text(text: str) -> str:
    cleaned = _VOCAL_TAG_RE.sub(" ", text)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned).strip()


def _split_long_word(word: str, max_chars: int) -> list[str]:
    if len(word) <= max_chars or max_chars < 2:
        return [word]
    return [word[i : i + max_chars] for i in range(0, len(word), max_chars)]


def _wrap_into_lines(text: str, max_chars_per_line: int) -> list[str]:
    cleaned = _clean_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= max_chars_per_line:
        return [cleaned]

    raw_words = cleaned.split(" ")
    words: list[str] = []
    for w in raw_words:
        words.extend(_split_long_word(w, max_chars_per_line))

    # Prefer balanced 2-line split when the full text fits cleanly in 2 lines
    best_split: tuple[float, str, str] | None = None
    for split_idx in range(1, len(words)):
        left = " ".join(words[:split_idx])
        right = " ".join(words[split_idx:])
        if len(left) <= max_chars_per_line and len(right) <= max_chars_per_line:
            balance_penalty = abs(len(left) - len(right))
            # Slight broadcast preference for breaking after natural clause punctuation
            punct_bonus = -3.0 if left.endswith((",", ";", ":", ".", "!", "?")) else 0.0
            score = balance_penalty + punct_bonus
            if best_split is None or score < best_split[0]:
                best_split = (score, left, right)
    if best_split is not None:
        return [best_split[1], best_split[2]]

    # Greedy line packing for longer passages
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        if len(candidate) <= max_chars_per_line:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def wrap_subtitle_text(
    text: str,
    *,
    max_chars_per_line: int = DEFAULT_MAX_CHARS_PER_LINE,
    max_lines: int = DEFAULT_MAX_LINES,
) -> str:
    """Wrap caption text cleanly (~42 chars/line, max 2 lines by default) for broadcast readability."""
    cleaned = _clean_text(text)
    if not cleaned:
        return ""
    if max_lines <= 1 or len(cleaned) <= max_chars_per_line:
        return cleaned

    lines = _wrap_into_lines(cleaned, max_chars_per_line)
    if len(lines) <= max_lines:
        return "\n".join(lines)

    # If a single unsplit cue exceeds max_lines, balance across max_lines without dropping words
    words = cleaned.split(" ")
    if max_lines == 2 and len(words) >= 2:
        best: tuple[int, str, str] | None = None
        for idx in range(1, len(words)):
            left = " ".join(words[:idx])
            right = " ".join(words[idx:])
            diff = abs(len(left) - len(right))
            if best is None or diff < best[0]:
                best = (diff, left, right)
        if best is not None:
            return f"{best[1]}\n{best[2]}"

    head = lines[: max_lines - 1]
    tail = " ".join(lines[max_lines - 1 :])
    return "\n".join([*head, tail])


def _split_text_into_cue_chunks(
    text: str,
    *,
    max_chars_per_line: int = DEFAULT_MAX_CHARS_PER_LINE,
    max_lines: int = DEFAULT_MAX_LINES,
) -> list[str]:
    """Split oversized dialogue into broadcast-sized chunks (each <= max_lines lines of <= max_chars)."""
    lines = _wrap_into_lines(text, max_chars_per_line)
    if not lines:
        return []
    if len(lines) <= max_lines:
        return ["\n".join(lines)]

    chunks: list[str] = []
    for i in range(0, len(lines), max_lines):
        group_text = " ".join(lines[i : i + max_lines])
        chunks.append(
            wrap_subtitle_text(
                group_text,
                max_chars_per_line=max_chars_per_line,
                max_lines=max_lines,
            )
        )
    return chunks


def _speaker_label_prefix(seg: SpeechSegment, *, unique_slots: bool = True) -> str:
    if unique_slots and seg.speaker_slot in ("left", "right"):
        return f"[{seg.speaker_slot.upper()}] "
    spk = (seg.speaker_id or "").strip()
    return f"[{spk}] " if spk else ""


def build_subtitle_cues(
    segments: Sequence[SpeechSegment],
    *,
    use_translated: bool,
    aligned_clips: Sequence[AlignedClip] | None = None,
    segment_placements: dict[int, tuple[float, float]] | None = None,
    include_speaker_labels: bool = False,
    max_chars_per_line: int = DEFAULT_MAX_CHARS_PER_LINE,
    max_lines: int = DEFAULT_MAX_LINES,
) -> list[SubtitleCue]:
    """Build ordered, non-overlapping subtitle cues from ASR or Voice-placed segments."""
    clip_by_index: dict[int, AlignedClip] = {c.index: c for c in (aligned_clips or [])}
    placements = segment_placements or {}
    # Use [LEFT]/[RIGHT] when each speaker owns a unique slot; for 3+ speakers, show [SPEAKER_XX]
    spk_slots: dict[str, str] = {}
    for s in segments:
        if s.speaker_id:
            spk_slots.setdefault(s.speaker_id, s.speaker_slot)
    slot_vals = list(spk_slots.values())
    unique_slots = len(spk_slots) <= 2 and len(set(slot_vals)) == len(slot_vals)

    raw_entries: list[tuple[float, float, str]] = []
    for seg in sorted(segments, key=lambda s: (s.start, s.index)):
        text = (seg.translated_text or seg.text) if use_translated else seg.text
        cleaned = _clean_text(text)
        if not cleaned:
            continue
        if include_speaker_labels:
            cleaned = f"{_speaker_label_prefix(seg, unique_slots=unique_slots)}{cleaned}"

        if use_translated:
            placed = placements.get(seg.index)
            clip = clip_by_index.get(seg.index)
            if placed is not None:
                start_s = max(0.0, float(placed[0]))
                end_s = max(start_s + 0.05, float(placed[1]))
            elif clip is not None:
                start_s = max(0.0, float(clip.start_s))
                end_s = max(start_s + 0.05, float(clip.end_s))
            elif seg.placed_start is not None and seg.placed_end is not None:
                start_s = max(0.0, float(seg.placed_start))
                end_s = max(start_s + 0.05, float(seg.placed_end))
            else:
                start_s = max(0.0, float(seg.start))
                end_s = max(start_s + 0.05, float(seg.end))
        else:
            start_s = max(0.0, float(seg.start))
            end_s = max(start_s + 0.05, float(seg.end))

        raw_entries.append((start_s, end_s, cleaned))

    # Ensure monotonic, non-overlapping boundaries between consecutive cues
    normalized: list[tuple[float, float, str]] = []
    for idx, (start_s, end_s, text) in enumerate(raw_entries):
        if idx + 1 < len(raw_entries):
            next_start = raw_entries[idx + 1][0]
            if next_start > start_s + 0.05 and end_s > next_start:
                end_s = next_start
        normalized.append((start_s, max(start_s + 0.05, end_s), text))

    # Expand oversized clauses into proportional broadcast-sized sub-cues
    cues: list[SubtitleCue] = []
    for start_s, end_s, text in normalized:
        chunks = _split_text_into_cue_chunks(
            text,
            max_chars_per_line=max_chars_per_line,
            max_lines=max_lines,
        )
        if len(chunks) == 1:
            cues.append(SubtitleCue(index=len(cues) + 1, start_s=start_s, end_s=end_s, text=chunks[0]))
            continue

        weights = [max(1, len(c.replace("\n", ""))) for c in chunks]
        total_weight = sum(weights)
        total_dur = max(0.05 * len(chunks), end_s - start_s)
        cursor = start_s
        for chunk_idx, (chunk_text, weight) in enumerate(zip(chunks, weights)):
            if chunk_idx == len(chunks) - 1:
                chunk_end = max(cursor + 0.05, end_s)
            else:
                chunk_end = cursor + total_dur * (weight / total_weight)
            cues.append(
                SubtitleCue(
                    index=len(cues) + 1,
                    start_s=round(cursor, 3),
                    end_s=round(chunk_end, 3),
                    text=chunk_text,
                )
            )
            cursor = chunk_end

    return cues


def render_srt(cues: Sequence[SubtitleCue]) -> str:
    """Render subtitle cues in strict SubRip (.srt) format."""
    blocks: list[str] = []
    for idx, cue in enumerate(cues, start=1):
        start_ts = format_srt_timestamp(cue.start_s)
        end_ts = format_srt_timestamp(cue.end_s)
        blocks.append(f"{idx}\n{start_ts} --> {end_ts}\n{cue.text}")
    if not blocks:
        return ""
    return "\n\n".join(blocks) + "\n"


def render_vtt(cues: Sequence[SubtitleCue]) -> str:
    """Render subtitle cues in strict WebVTT (.vtt) format."""
    blocks: list[str] = []
    for cue in cues:
        start_ts = format_vtt_timestamp(cue.start_s)
        end_ts = format_vtt_timestamp(cue.end_s)
        blocks.append(f"{start_ts} --> {end_ts}\n{cue.text}")
    if not blocks:
        return "WEBVTT\n\n"
    return "WEBVTT\n\n" + "\n\n".join(blocks) + "\n"


def generate_subtitle_files(
    segments: Sequence[SpeechSegment],
    job_dir: Path,
    *,
    aligned_clips: Sequence[AlignedClip] | None = None,
    segment_placements: dict[int, tuple[float, float]] | None = None,
    include_speaker_labels: bool | None = None,
    max_chars_per_line: int = DEFAULT_MAX_CHARS_PER_LINE,
    max_lines: int = DEFAULT_MAX_LINES,
) -> SubtitleArtifacts:
    """Generate all four zero-cost subtitle artifacts (.srt and .vtt for target and source).

    - ``subtitles_target.srt`` & ``subtitles_target.vtt`` use Stage 3 placed timestamps
      so captions stay 100% synced with the mastered dubbed audio.
    - ``subtitles_source.srt`` & ``subtitles_source.vtt`` use the original Stage 2 Director
      timestamps.
    - Automatically prefixes speaker labels (e.g. ``[LEFT]`` / ``[RIGHT]``) when multiple
      speakers are present or ``include_speaker_labels=True``.
    """
    job_dir.mkdir(parents=True, exist_ok=True)
    if include_speaker_labels is None:
        unique_speakers = {s.speaker_id for s in segments if s.speaker_id}
        include_speaker_labels = len(unique_speakers) > 1

    target_cues = build_subtitle_cues(
        segments,
        use_translated=True,
        aligned_clips=aligned_clips,
        segment_placements=segment_placements,
        include_speaker_labels=include_speaker_labels,
        max_chars_per_line=max_chars_per_line,
        max_lines=max_lines,
    )
    source_cues = build_subtitle_cues(
        segments,
        use_translated=False,
        aligned_clips=None,
        include_speaker_labels=include_speaker_labels,
        max_chars_per_line=max_chars_per_line,
        max_lines=max_lines,
    )

    target_srt = job_dir / "subtitles_target.srt"
    target_vtt = job_dir / "subtitles_target.vtt"
    source_srt = job_dir / "subtitles_source.srt"
    source_vtt = job_dir / "subtitles_source.vtt"

    target_srt.write_text(render_srt(target_cues), encoding="utf-8")
    target_vtt.write_text(render_vtt(target_cues), encoding="utf-8")
    source_srt.write_text(render_srt(source_cues), encoding="utf-8")
    source_vtt.write_text(render_vtt(source_cues), encoding="utf-8")

    return SubtitleArtifacts(
        target_srt=target_srt,
        target_vtt=target_vtt,
        source_srt=source_srt,
        source_vtt=source_vtt,
    )
