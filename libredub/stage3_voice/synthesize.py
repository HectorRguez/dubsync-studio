"""Stage 3 — turn the agent-authored script into mastered dubbed audio.

  1. Anchors:  one cloned native-accent reference per speaker (cached, else bundled native anchor -> OpenVoice v2)
  2. Lines:    Drama 3 speaks every line with its speaker's cloned anchor
  3. Report:   lines that badly miss their time window are written to `voice/timing_report.json` for the agent
  4. Fit:      gentle tempo change and hard non-overlap caps place every line on the timeline
  5. Mix:      original-loudness matching + background stem -> master, dry, and per-speaker tracks
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence, TypeVar

from libredub.common.speech import estimate_speech_units, get_speech_pace
from libredub.config import AUDIO_ATEMPO_MAX, AUDIO_ATEMPO_MIN, AUDIO_TARGET_LUFS, Settings
from libredub.stage3_voice.anchors import build_native_anchors
from libredub.stage3_voice.batching import TTSBatch, coalesce_tts_batches
from libredub.stage3_voice.engine import Anchor, VoiceEngine
from libredub.stage3_voice.gpu_drama3 import clean_text_for_drama3
from libredub.stage3_voice.mix import assemble_timeline_and_mix, isolate_speaker_audio_track
from libredub.stage3_voice.timing import fit_segment_to_window, trim_tts_silence, wav_duration
from libredub.types import AlignedClip, DubOptions, SpeechSegment

A = TypeVar("A")
B = TypeVar("B")


@dataclass
class VoiceResult:
    dubbed_audio_wav: Path
    dubbed_vocals_dry_wav: Path
    aligned_clips: list[AlignedClip]
    speaker_dry_tracks: dict[str, Path] = field(default_factory=dict)
    segment_placements: dict[int, tuple[float, float]] = field(default_factory=dict)
    flagged_count: int = 0
    gpu_cost_usd: float = 0.0


@dataclass
class _Take:
    """The silence-trimmed recording of one batch."""

    batch: TTSBatch
    wav: Path
    duration_s: float


def _parallel(fn: Callable[[A], B], items: Iterable[A]) -> list[B]:
    """Ordered parallel map for FFmpeg-bound work."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        return list(pool.map(fn, items))


def plan_takes(segments: Sequence[SpeechSegment]) -> list[TTSBatch]:
    """Group the script's cues into vocal takes, or raise `ValueError` for one with nothing to speak."""
    batches = coalesce_tts_batches(segments)
    for b in batches:
        if not re.search(r"\w", clean_text_for_drama3(b.text)):
            raise ValueError(
                f"The cue of {b.speaker_id} at {b.start} s has nothing to speak: {b.text!r}. "
                f"Supported vocal tags: {', '.join(f'<{tag}>' for tag in _VOCAL_TAG_OVERHEAD_S)}."
            )
    return batches


def run_voice_synthesis(
    batches: list[TTSBatch],
    bg_stem_wav: Path | None,
    job_dir: Path,
    *,
    engine: VoiceEngine,
    options: DubOptions,
    speaker_casting: dict[str, str],
    speaker_visuals: dict[str, str] | None = None,
    total_duration_s: float,
    source_vocal_rms_10hz_db: Sequence[float] | None = None,
    settings: Settings,
    log_cb: Callable[[str], None] | None = None,
) -> VoiceResult:
    """Run Stage 3 synthesis and return mastered tracks, placements, and any timing report."""
    log = log_cb or (lambda _msg: None)
    voice_dir = job_dir / "voice"
    duration_s = max(0.5, float(total_duration_s))

    log(f"Stage 3: {sum(len(b.segments) for b in batches)} clauses -> {len(batches)} continuous vocal takes.")

    # 1. Anchors
    anchors, gpu_usd = _prepare_anchors(
        batches, engine, options, speaker_casting, speaker_visuals, log
    )

    # 2. Lines
    raw, d3_stats = engine.synthesize_batches(anchors, batches)
    gpu_usd += float(d3_stats.get("usd") or 0.0)
    missing = [b for b in batches if b.index not in raw]
    if missing:
        raise RuntimeError(
            f"Drama 3 failed on {len(missing)}/{len(batches)} line(s): "
            f"{', '.join(f'#{b.index} [{b.speaker_id}] {b.text[:40]!r}' for b in missing[:5])}. "
            f"Details: {d3_stats.get('clips_failed')}. Re-run `libredub voice` to retry only uncached lines."
        )
    takes = _trim_takes(batches, raw, voice_dir / "trimmed", settings)

    # 3. Timing report for the calling agent
    flagged_count = _write_timing_report(takes, voice_dir, options.target_lang, log)

    # 4. Fit (with a source envelope the mixer sets each line's loudness, so the script's energy is not applied)
    clips, placements = _fit_takes_to_timeline(
        takes,
        voice_dir / "aligned",
        duration_s=duration_s,
        apply_energy=not source_vocal_rms_10hz_db,
        settings=settings,
    )

    # 5. Mix (master and per-speaker tracks in parallel)
    dubbed_wav, dry_wav = job_dir / "dubbed_audio.wav", job_dir / "dubbed_vocals_dry.wav"
    speakers = sorted({c.speaker_id for c in clips})
    tracks = (
        {spk: job_dir / f"speaker_{i:02d}_dry.wav" for i, spk in enumerate(speakers, start=1)}
        if len(speakers) > 1
        else {spk: dry_wav for spk in speakers}
    )

    def _mix_one(speaker_id: str | None) -> None:
        if speaker_id is not None:
            isolate_speaker_audio_track(
                speaker_id,
                clips,
                total_duration_s=duration_s,
                output_wav=tracks[speaker_id],
            )
            return
        assemble_timeline_and_mix(
            clips,
            total_duration_s=duration_s,
            output_wav=dubbed_wav,
            dry_vocals_out=dry_wav,
            bg_stem_wav=bg_stem_wav,
            target_lufs=AUDIO_TARGET_LUFS,
            source_vocal_rms_10hz_db=source_vocal_rms_10hz_db,
            ffmpeg_bin=settings.ffmpeg_bin,
        )

    _parallel(_mix_one, [None, *(speakers if len(speakers) > 1 else [])])

    return VoiceResult(
        dubbed_audio_wav=dubbed_wav,
        dubbed_vocals_dry_wav=dry_wav,
        aligned_clips=clips,
        speaker_dry_tracks=tracks,
        segment_placements=placements,
        flagged_count=flagged_count,
        gpu_cost_usd=round(gpu_usd, 5),
    )


def _prepare_anchors(
    batches: Sequence[TTSBatch],
    engine: VoiceEngine,
    options: DubOptions,
    speaker_casting: dict[str, str],
    speaker_visuals: dict[str, str] | None,
    log: Callable[[str], None],
) -> tuple[dict[str, Anchor], float]:
    """Return `(anchors, gpu_usd)`, building only the speakers missing from the cache."""
    native = build_native_anchors(
        {b.speaker_id for b in batches},
        speaker_casting=speaker_casting,
        speaker_visuals=speaker_visuals,
        target_lang=options.target_lang,
        accent=options.accent,
        log=log,
    )
    anchors = engine.cached_anchors(native)
    todo = {spk: anchor for spk, anchor in native.items() if spk not in anchors}
    if not todo:
        return anchors, 0.0
    cloned, stats = engine.convert_anchors(todo)
    return {**anchors, **cloned}, float(stats.get("usd") or 0.0)


def _trim_takes(
    batches: Sequence[TTSBatch], raw: dict[int, Path], out_dir: Path, settings: Settings
) -> list[_Take]:
    def _one(b: TTSBatch) -> _Take:
        wav = trim_tts_silence(raw[b.index], out_dir / f"trim_{b.index:04d}.wav", ffmpeg_bin=settings.ffmpeg_bin)
        return _Take(b, wav, wav_duration(wav))

    return _parallel(_one, batches)


_VOCAL_TAG_RE = re.compile(r"<(laugh|chuckle|sigh|gasp|breath|short pause)>", re.IGNORECASE)
_VOCAL_TAG_OVERHEAD_S: dict[str, float] = {
    "laugh": 0.85,
    "chuckle": 0.60,
    "sigh": 0.35,
    "gasp": 0.35,
    "breath": 0.30,
    "short pause": 0.40,
}


def _flag_mismatched_takes(takes: Sequence[_Take], target_lang: str) -> list[dict]:
    """Describe the takes that leave long dead air or would need an unnatural speed-up."""
    flagged: list[dict] = []
    for t in takes:
        b = t.batch
        units = estimate_speech_units(b.text, target_lang)
        if not units:
            continue  # only vocal tags: there are no words to add or cut
        target_s = max(0.25, b.duration)
        tags = [m.group(1).lower() for m in _VOCAL_TAG_RE.finditer(b.text or "")]
        tag_overhead_s = sum(_VOCAL_TAG_OVERHEAD_S.get(tag, 0.35) for tag in tags)
        ratio = t.duration_s / target_s
        # Account for non-speech vocal tags (<chuckle>, <laugh>, etc.) before flagging "tighten"
        # so short lines carrying a real reaction aren't repeatedly told to delete words.
        effective_tighten_target_s = target_s + tag_overhead_s
        tighten_ratio = t.duration_s / effective_tighten_target_s
        if target_s >= 1.50 and ratio < 0.86 and (target_s - t.duration_s) >= 0.50:
            direction = "expand"
        elif target_s >= 1.00 and tighten_ratio > 1.18 and (t.duration_s - effective_tighten_target_s) >= 0.35:
            direction = "tighten"
        else:
            continue
        # Add or cut words at the pace of this very take, so the target always agrees with the direction.
        words_s = t.duration_s - tag_overhead_s
        if direction == "expand":
            # A take cut short, or a laugh shorter than its allowance, measures faster than anyone speaks.
            words_s = max(words_s, units / get_speech_pace(target_lang))
        units_per_s = units / words_s
        round_away = math.floor if direction == "tighten" else math.ceil
        entry: dict[str, object] = {
            "batch_index": b.index,
            "speaker_id": b.speaker_id,
            "direction": direction,
            "target_s": target_s,
            "actual_s": t.duration_s,
            "voice_units_per_s": round(units_per_s, 2),
            "target_units": max(1, round_away(units + units_per_s * (target_s - t.duration_s))),
            "current_units": units,
            "source_text": " ".join(s.text.strip() for s in b.segments if (s.text or "").strip()),
            "current_text": b.text,
            "delivery_style": b.delivery_style,
        }
        if tags:
            entry["vocal_tags"] = tags
        flagged.append(entry)
    return flagged


def _write_timing_report(
    takes: list[_Take],
    voice_dir: Path,
    target_lang: str,
    log: Callable[[str], None],
) -> int:
    """Write `voice/timing_report.json` for the agent if any takes miss their duration band; return how many do."""
    flagged = _flag_mismatched_takes(takes, target_lang)
    report_path = voice_dir / "timing_report.json"
    if not flagged:
        report_path.unlink(missing_ok=True)
        return 0
    voice_dir.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps({"flagged": flagged}, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"Stage 3 (timing): {len(flagged)} line(s) out of timing band -> {report_path}")
    return len(flagged)


def _hard_end(batches: Sequence[TTSBatch], pos: int, start_s: float, duration_s: float) -> float:
    """Latest moment batch `pos` may still sound without stepping on a following turn."""
    batch = batches[pos]
    end = duration_s
    if pos + 1 < len(batches):
        nxt = batches[pos + 1]
        if nxt.speaker_id == batch.speaker_id or nxt.start >= batch.end - 0.05:
            end = min(end, max(start_s + 0.10, nxt.start - 0.02))
        else:
            own_next = next((b for b in batches[pos + 1 :] if b.speaker_id == batch.speaker_id), None)
            if own_next is not None:
                end = min(end, max(start_s + 0.10, own_next.start - 0.02))
            end = min(end, max(start_s + 0.15, batch.end + 0.15))
    return round(min(duration_s, end), 3)


def _fit_takes_to_timeline(
    takes: Sequence[_Take],
    aligned_dir: Path,
    *,
    duration_s: float,
    apply_energy: bool,
    settings: Settings,
) -> tuple[list[AlignedClip], dict[int, tuple[float, float]]]:
    """Fit every take to its window; return the placed clips and each segment's final `(start, end)`."""
    aligned_dir.mkdir(parents=True, exist_ok=True)
    batches = [t.batch for t in takes]

    def _fit(pos: int, target_s: float, cap_s: float) -> tuple[Path, float]:
        b = batches[pos]
        out = fit_segment_to_window(
            takes[pos].wav,
            aligned_dir / f"aligned_{b.index:04d}.wav",
            target_duration_s=target_s,
            min_atempo=AUDIO_ATEMPO_MIN,
            max_atempo=AUDIO_ATEMPO_MAX,
            max_duration_s=cap_s,
            energy_offset_db=b.energy_offset_db if apply_energy else 0.0,
            ffmpeg_bin=settings.ffmpeg_bin,
        )
        return out, wav_duration(out)

    def _first_fit(pos: int) -> tuple[Path, float]:
        b = batches[pos]
        cap_s = max(0.10, round(_hard_end(batches, pos, b.start, duration_s) - b.start, 3))
        return _fit(pos, max(0.25, b.duration), cap_s)

    clips: list[AlignedClip] = []
    placements: dict[int, tuple[float, float]] = {}
    prev_end: dict[str, float] = {}
    for pos, (wav, dur) in enumerate(_parallel(_first_fit, range(len(takes)))):
        b = batches[pos]
        start = round(min(duration_s - 0.05, max(b.start, prev_end.get(b.speaker_id, 0.0) + 0.02)), 3)
        max_end = _hard_end(batches, pos, start, duration_s)
        remaining = max(0.10, round(max_end - start, 3))
        if start > b.start + 0.015 and dur > remaining + 0.02:
            wav, dur = _fit(pos, max(0.25, min(b.duration, remaining)), remaining)
        end = round(min(max_end, start + max(0.05, dur)), 3)
        prev_end[b.speaker_id] = end
        clips.append(
            AlignedClip(
                index=b.index,
                start_s=start,
                end_s=end,
                audio_path=wav,
                speaker_id=b.speaker_id,
            )
        )
        placements.update(_place_segments(b, start, end))
    return clips, placements


def _place_segments(batch: TTSBatch, start: float, end: float) -> dict[int, tuple[float, float]]:
    """Map each clause of a batch proportionally onto its placed span (drives subtitles and lip-sync)."""
    raw_span = max(0.05, batch.end - batch.start)
    placed_span = max(0.05, end - start)
    out: dict[int, tuple[float, float]] = {}
    for seg in batch.segments:
        rel0 = max(0.0, min(1.0, (seg.start - batch.start) / raw_span))
        rel1 = max(rel0, min(1.0, (seg.end - batch.start) / raw_span))
        s = round(min(end - 0.05, start + rel0 * placed_span), 3)
        out[seg.index] = (s, round(max(s + 0.05, start + rel1 * placed_span), 3))
    return out
