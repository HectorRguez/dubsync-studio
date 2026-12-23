"""Stage 3 — turn the agent-authored script into mastered dubbed audio.

  1. Anchors:  one cloned native-accent reference per speaker (cached, else bundled native anchor -> OpenVoice v2)
  2. Pass 1:   Drama 3 speaks every line with its speaker's cloned anchor
  3. Report:   lines that badly miss their time window are written to `voice/timing_report.json` for the agent
  4. Fit:      gentle tempo change and hard non-overlap caps place every line on the timeline
  5. Mix:      original-loudness matching + background stem -> master, dry, and per-speaker tracks
"""

from __future__ import annotations

import concurrent.futures
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence, TypeVar

from libredub.common.speech import estimate_speech_units, get_speech_pace
from libredub.config import Settings
from libredub.stage3_voice.anchors import build_native_anchors, safe_speaker_key
from libredub.stage3_voice.batching import TTSBatch, coalesce_tts_batches
from libredub.stage3_voice.engine import Anchor, VoiceEngine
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
    feedback_stats: dict[str, object] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
    gpu_cost_usd: float = 0.0


@dataclass
class _Take:
    """The current best recording of one batch, silence-trimmed."""

    batch: TTSBatch
    wav: Path
    duration_s: float


def _parallel(fn: Callable[[A], B], items: Iterable[A]) -> list[B]:
    """Ordered parallel map for FFmpeg-bound work."""
    todo = list(items)
    if not todo:
        return []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, len(todo))) as pool:
        return list(pool.map(fn, todo))


def run_voice_synthesis(
    segments: Sequence[SpeechSegment],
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
    timings: dict[str, float] = {}
    t_start = t0 = time.monotonic()

    def _lap(name: str) -> None:
        nonlocal t0
        timings[name] = round(time.monotonic() - t0, 2)
        t0 = time.monotonic()

    batches = coalesce_tts_batches(segments)
    log(f"Stage 3: {len(segments)} clauses -> {len(batches)} continuous vocal takes.")

    # 1. Anchors
    anchors, gpu_usd = _prepare_anchors(
        batches, voice_dir / "anchors", engine, options, speaker_casting, speaker_visuals, settings, log
    )
    _lap("anchors_s")

    # 2. Pass 1
    raw, d3_stats = engine.synthesize_batches(anchors, batches, "")
    gpu_usd += float(d3_stats.get("usd") or 0.0)
    missing = [b for b in batches if b.index not in raw]
    if missing:
        raise RuntimeError(
            f"Drama 3 failed on {len(missing)}/{len(batches)} line(s): "
            f"{', '.join(f'#{b.index} [{b.speaker_id}] {b.text[:40]!r}' for b in missing[:5])}. "
            f"Details: {d3_stats.get('clips_failed')}. Re-run `libredub voice` to retry only uncached lines."
        )
    takes = _trim_takes(batches, raw, voice_dir / "trimmed", "", settings)
    _lap("pass1_s")

    # 3. Timing report for the calling agent
    feedback_stats = _write_timing_report(takes, voice_dir, options.target_lang, log)
    _lap("report_s")

    # 4. Fit
    clips, placements = _fit_takes_to_timeline(
        takes,
        voice_dir / "aligned",
        duration_s=duration_s,
        apply_energy=not source_vocal_rms_10hz_db,
        settings=settings,
    )
    _lap("fit_s")

    # 5. Mix (master and per-speaker tracks in parallel)
    dubbed_wav, dry_wav = job_dir / "dubbed_audio.wav", job_dir / "dubbed_vocals_dry.wav"
    speakers = sorted({c.speaker_id for c in clips})
    tracks = (
        {spk: job_dir / f"speaker_{safe_speaker_key(spk).lower()}_dry.wav" for spk in speakers}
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
                ffmpeg_bin=settings.ffmpeg_bin,
            )
            return
        assemble_timeline_and_mix(
            clips,
            total_duration_s=duration_s,
            output_wav=dubbed_wav,
            dry_vocals_out=dry_wav,
            bg_stem_wav=bg_stem_wav,
            mix_room_tone=options.mix_room_tone,
            target_lufs=settings.audio_target_lufs,
            source_vocal_rms_10hz_db=source_vocal_rms_10hz_db,
            ffmpeg_bin=settings.ffmpeg_bin,
        )

    _parallel(_mix_one, [None, *(speakers if len(speakers) > 1 else [])])
    _lap("mix_s")
    timings["total_s"] = round(time.monotonic() - t_start, 2)

    return VoiceResult(
        dubbed_audio_wav=dubbed_wav,
        dubbed_vocals_dry_wav=dry_wav,
        aligned_clips=clips,
        speaker_dry_tracks=tracks,
        segment_placements=placements,
        feedback_stats=feedback_stats,
        timings=timings,
        gpu_cost_usd=round(gpu_usd, 5),
    )


def _prepare_anchors(
    batches: Sequence[TTSBatch],
    anchor_dir: Path,
    engine: VoiceEngine,
    options: DubOptions,
    speaker_casting: dict[str, str],
    speaker_visuals: dict[str, str] | None,
    settings: Settings,
    log: Callable[[str], None],
) -> tuple[dict[str, Anchor], float]:
    """Return `(anchors, gpu_usd)`, building only the speakers missing from the cache."""
    by_speaker: dict[str, list[TTSBatch]] = {}
    for b in batches:
        by_speaker.setdefault(b.speaker_id, []).append(b)
    anchors = engine.cached_anchors(by_speaker)
    todo = {spk: spk_batches for spk, spk_batches in by_speaker.items() if spk not in anchors}
    if not todo:
        return anchors, 0.0
    native = build_native_anchors(
        todo,
        anchor_dir,
        speaker_casting=speaker_casting,
        speaker_visuals=speaker_visuals,
        source_lang=options.source_lang,
        target_lang=options.target_lang,
        accent=options.accent,
        accent_style_prompt=options.accent_style_prompt,
        settings=settings,
        log=log,
    )
    cloned, stats = engine.convert_anchors(native.by_speaker)
    return {**anchors, **cloned}, float(stats.get("usd") or 0.0)


def _trim_takes(
    batches: Sequence[TTSBatch], raw: dict[int, Path], out_dir: Path, suffix: str, settings: Settings
) -> list[_Take]:
    def _one(b: TTSBatch) -> _Take:
        wav = trim_tts_silence(raw[b.index], out_dir / f"trim_{b.index:04d}{suffix}.wav", ffmpeg_bin=settings.ffmpeg_bin)
        return _Take(b, wav, wav_duration(wav, ffprobe_bin=settings.ffprobe_bin))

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
    base_rate = get_speech_pace(target_lang).units_per_s
    units = {t.batch.index: estimate_speech_units(t.batch.text, target_lang) for t in takes}
    rate_samples: dict[str, list[float]] = {}
    for t in takes:
        if t.duration_s >= 0.45 and units[t.batch.index] >= 2.0:
            rate_samples.setdefault(t.batch.speaker_id, []).append(units[t.batch.index] / t.duration_s)
    voice_rate = {
        spk: round(max(base_rate * 0.65, min(base_rate * 1.45, sorted(rates)[len(rates) // 2])), 2)
        for spk, rates in rate_samples.items()
        if len(rates) >= 2
    }

    flagged: list[dict] = []
    for t in takes:
        b = t.batch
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
        rate = voice_rate.get(b.speaker_id, base_rate)
        entry: dict[str, object] = {
            "batch_index": b.index,
            "speaker_id": b.speaker_id,
            "direction": direction,
            "target_s": target_s,
            "actual_s": t.duration_s,
            "voice_units_per_s": rate,
            "target_units": max(2, int(round(max(0.25, target_s - tag_overhead_s) * rate))),
            "current_units": units[b.index],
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
) -> dict[str, object]:
    """Write `voice/timing_report.json` when any takes miss their duration band so the agent can edit `dub_script.vtt`."""
    flagged = _flag_mismatched_takes(takes, target_lang)
    stats: dict[str, object] = {"flagged_count": len(flagged)}
    report_path = voice_dir / "timing_report.json"
    if not flagged:
        report_path.unlink(missing_ok=True)
        return stats
    voice_dir.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps({"flagged": flagged}, ensure_ascii=False, indent=2), encoding="utf-8")
    stats["timing_report_json"] = str(report_path)
    stats["flagged"] = flagged
    log(f"Stage 3 (timing): {len(flagged)} line(s) out of timing band -> {report_path}")
    return stats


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

    def _fit(pos: int, target_s: float, cap_s: float) -> tuple[Path, float, float]:
        b = batches[pos]
        out, ratio = fit_segment_to_window(
            takes[pos].wav,
            aligned_dir / f"aligned_{b.index:04d}.wav",
            target_duration_s=target_s,
            min_atempo=settings.audio_atempo_min,
            max_atempo=settings.audio_atempo_max,
            max_duration_s=cap_s,
            energy_offset_db=b.energy_offset_db if apply_energy else 0.0,
            ffmpeg_bin=settings.ffmpeg_bin,
            ffprobe_bin=settings.ffprobe_bin,
        )
        return out, ratio, wav_duration(out, ffprobe_bin=settings.ffprobe_bin)

    def _first_fit(pos: int) -> tuple[Path, float, float]:
        b = batches[pos]
        cap_s = max(0.10, round(_hard_end(batches, pos, b.start, duration_s) - b.start, 3))
        return _fit(pos, max(0.25, b.duration), cap_s)

    clips: list[AlignedClip] = []
    placements: dict[int, tuple[float, float]] = {}
    prev_end: dict[str, float] = {}
    for pos, (wav, ratio, dur) in enumerate(_parallel(_first_fit, range(len(takes)))):
        b = batches[pos]
        start = round(min(duration_s - 0.05, max(b.start, prev_end.get(b.speaker_id, 0.0) + 0.02)), 3)
        max_end = _hard_end(batches, pos, start, duration_s)
        remaining = max(0.10, round(max_end - start, 3))
        if start > b.start + 0.015 and dur > remaining + 0.02:
            wav, ratio, dur = _fit(pos, max(0.25, min(b.duration, remaining)), remaining)
        end = round(min(max_end, start + max(0.05, dur)), 3)
        prev_end[b.speaker_id] = end
        clips.append(
            AlignedClip(
                index=b.index,
                start_s=start,
                end_s=max(round(start + 0.05, 3), end),
                audio_path=wav,
                applied_atempo=ratio,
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
        s = start + rel0 * placed_span
        s = round(max(start, min(end - 0.05, s)), 3) if end > start + 0.05 else round(start, 3)
        e = round(min(end, max(s + 0.05, start + rel1 * placed_span)), 3)
        out[seg.index] = (s, max(round(s + 0.05, 3), e))
    return out
