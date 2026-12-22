"""Stage 3 — turn the directed script into mastered dubbed audio.

  1. Anchors:  one cloned native-accent reference per speaker (cached, else Vertex TTS -> OpenVoice v2)
  2. Pass 1:   Drama 3 speaks every line with its speaker's anchor
  3. Pass 2:   lines that badly miss their time window are reworded by Hydrogen and spoken again
  4. Fit:      gentle tempo change and hard non-overlap caps place every line on the timeline
  5. Mix:      original-loudness matching + background stem -> master, dry, and per-speaker tracks
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterable, Sequence, TypeVar

from libredub.config import Settings
from libredub.stage2_direct.parsing import estimate_speech_units, get_speech_pace
from libredub.stage3_voice.anchors import build_native_anchors, safe_speaker_key
from libredub.stage3_voice.batching import (
    TTSBatch,
    _split_rewritten_text_across_segments,
    coalesce_tts_batches,
)
from libredub.stage3_voice.engine import Anchor, VoiceEngine
from libredub.stage3_voice.mix import assemble_timeline_and_mix, isolate_speaker_audio_track
from libredub.stage3_voice.timing import (
    fit_segment_to_window,
    rewrite_mismatched_batches_with_hydrogen,
    trim_tts_silence,
    wav_duration,
)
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
    updated_segment_texts: dict[int, str] = field(default_factory=dict)
    feedback_stats: dict[str, object] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
    vertex_cost_usd: float = 0.0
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
    total_duration_s: float,
    source_vocal_rms_10hz_db: Sequence[float] | None = None,
    settings: Settings,
    skip_rewrite: bool = False,
    log_cb: Callable[[str], None] | None = None,
) -> VoiceResult:
    """Run the five steps above and return the tracks plus every line's final placement."""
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
    anchors, vertex_usd, gpu_usd = _prepare_anchors(
        batches, voice_dir / "anchors", engine, options, speaker_casting, settings, log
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
            f"Details: {d3_stats.get('clips_failed')}. The other lines are cached: resume with --script to retry."
        )
    takes = _trim_takes(batches, raw, voice_dir / "trimmed", "", settings)
    _lap("pass1_s")

    # 3. Pass 2
    texts, feedback_stats, fb_vertex_usd, fb_gpu_usd = _duration_feedback(
        takes, anchors, engine, voice_dir, options, settings, log, skip_rewrite=skip_rewrite
    )
    _lap("pass2_s")

    # 4. Fit
    # With a source loudness envelope the mixer sets each line's level, so skip the per-clause energy offset.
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
        updated_segment_texts=texts,
        feedback_stats=feedback_stats,
        timings=timings,
        vertex_cost_usd=round(vertex_usd + fb_vertex_usd, 5),
        gpu_cost_usd=round(gpu_usd + fb_gpu_usd, 5),
    )


def _prepare_anchors(
    batches: Sequence[TTSBatch],
    anchor_dir: Path,
    engine: VoiceEngine,
    options: DubOptions,
    speaker_casting: dict[str, str],
    settings: Settings,
    log: Callable[[str], None],
) -> tuple[dict[str, Anchor], float, float]:
    """Return `(anchors, vertex_usd, gpu_usd)`, building only the speakers missing from the cache."""
    by_speaker: dict[str, list[TTSBatch]] = {}
    for b in batches:
        by_speaker.setdefault(b.speaker_id, []).append(b)
    anchors = engine.cached_anchors(by_speaker)
    todo = {spk: spk_batches for spk, spk_batches in by_speaker.items() if spk not in anchors}
    if not todo:
        return anchors, 0.0, 0.0
    native = build_native_anchors(
        todo,
        anchor_dir,
        speaker_casting=speaker_casting,
        source_lang=options.source_lang,
        target_lang=options.target_lang,
        accent=options.accent,
        accent_style_prompt=options.accent_style_prompt,
        settings=settings,
        log=log,
        gpu=getattr(engine, "_gpu", None),
    )
    cloned, stats = engine.convert_anchors(native.by_speaker)
    return {**anchors, **cloned}, native.cost_usd, float(stats.get("usd") or 0.0)


def _trim_takes(
    batches: Sequence[TTSBatch], raw: dict[int, Path], out_dir: Path, suffix: str, settings: Settings
) -> list[_Take]:
    def _one(b: TTSBatch) -> _Take:
        wav = trim_tts_silence(raw[b.index], out_dir / f"trim_{b.index:04d}{suffix}.wav", ffmpeg_bin=settings.ffmpeg_bin)
        return _Take(b, wav, wav_duration(wav, ffprobe_bin=settings.ffprobe_bin))

    return _parallel(_one, batches)


# ----------------------------------------------------------------------
# Pass 2: duration feedback
# ----------------------------------------------------------------------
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
        ratio = t.duration_s / target_s
        if target_s >= 1.50 and ratio < 0.86 and (target_s - t.duration_s) >= 0.50:
            direction = "expand"
        elif target_s >= 1.00 and ratio > 1.18 and (t.duration_s - target_s) >= 0.35:
            direction = "tighten"
        else:
            continue
        rate = voice_rate.get(b.speaker_id, base_rate)
        flagged.append(
            {
                "batch_index": b.index,
                "speaker_id": b.speaker_id,
                "direction": direction,
                "target_s": target_s,
                "actual_s": t.duration_s,
                "voice_units_per_s": rate,
                "target_units": max(2, int(round(target_s * rate))),
                "current_units": units[b.index],
                "source_text": " ".join(s.text.strip() for s in b.segments if (s.text or "").strip()),
                "current_text": b.text,
                "delivery_style": b.delivery_style,
            }
        )
    return flagged


def _duration_feedback(
    takes: list[_Take],
    anchors: dict[str, Anchor],
    engine: VoiceEngine,
    voice_dir: Path,
    options: DubOptions,
    settings: Settings,
    log: Callable[[str], None],
    *,
    skip_rewrite: bool = False,
) -> tuple[dict[int, str], dict[str, object], float, float]:
    """Reword and re-record flagged takes; keep whichever take fits better (updates `takes` in place).

    Returns `(updated_segment_texts, stats, vertex_usd, gpu_usd)`. Rewrites are remembered in
    `voice/rewrites.json`, so a resume keeps the wording of unedited lines instead of asking again.
    When `skip_rewrite` is True or no external LLM API is configured (agent-directed CLI mode), writes
    `voice/timing_report.json` so the calling agent can tighten/expand flagged lines in `dub_script.vtt`.
    """
    flagged = _flag_mismatched_takes(takes, options.target_lang)
    stats: dict[str, object] = {"flagged_count": len(flagged), "rewritten_count": 0, "accepted_count": 0}
    report_path = voice_dir / "timing_report.json"
    if not flagged:
        report_path.unlink(missing_ok=True)
        return {}, stats, 0.0, 0.0

    if skip_rewrite or not settings.has_llm_backend:
        voice_dir.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps({"flagged": flagged}, ensure_ascii=False, indent=2), encoding="utf-8")
        stats["timing_report_json"] = str(report_path)
        stats["flagged"] = flagged
        log(f"Stage 3 (pass 2): {len(flagged)} line(s) out of timing band -> {report_path}")
        return {}, stats, 0.0, 0.0

    memo_path = voice_dir / "rewrites.json"
    try:
        memo: dict[str, str] = json.loads(memo_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        memo = {}

    def _memo_key(item: dict) -> str:
        parts = [
            item["speaker_id"], item["current_text"], item["source_text"], item["delivery_style"], item["direction"],
            round(item["target_s"], 2), options.target_lang, options.accent, options.accent_style_prompt,
        ]
        return hashlib.sha256(json.dumps(parts).encode("utf-8")).hexdigest()[:20]

    keys = {int(item["batch_index"]): _memo_key(item) for item in flagged}
    rewrites = {idx: memo[key] for idx, key in keys.items() if key in memo}
    vertex_usd = 0.0
    try:
        fresh, vertex_usd = rewrite_mismatched_batches_with_hydrogen(
            [item for item in flagged if int(item["batch_index"]) not in rewrites],
            target_lang=options.target_lang,
            accent=options.accent,
            accent_style_prompt=options.accent_style_prompt,
            settings=settings,
            log_cb=log,
        )
    except Exception as exc:
        fresh = {}
        log(f"Warning: duration feedback skipped ({exc}); keeping Pass-1 audio.")
    if fresh:
        rewrites.update(fresh)
        memo.update({keys[idx]: txt for idx, txt in fresh.items()})
        memo_path.write_text(json.dumps(memo, ensure_ascii=False, indent=1), encoding="utf-8")

    pos_by_index = {t.batch.index: pos for pos, t in enumerate(takes)}
    candidates = [
        replace(takes[pos_by_index[idx]].batch, text=txt.strip())
        for idx, txt in sorted(rewrites.items())
        if txt.strip() and txt.strip() != takes[pos_by_index[idx]].batch.text.strip()
    ]
    stats["rewritten_count"] = len(candidates)
    if not candidates:
        return {}, stats, vertex_usd, 0.0

    raw, d3_stats = engine.synthesize_batches(anchors, candidates, "_v2")
    # A failed second take is not an error: Pass-1 audio is still there.
    retakes = _trim_takes([b for b in candidates if b.index in raw], raw, voice_dir / "trimmed", "_v2", settings)

    texts: dict[int, str] = {}
    details: list[dict] = []
    for new in retakes:
        pos = pos_by_index[new.batch.index]
        old = takes[pos]
        target_s = max(0.25, new.batch.duration)
        old_err = abs(math.log(max(0.05, old.duration_s) / target_s))
        new_err = abs(math.log(max(0.05, new.duration_s) / target_s))
        accepted = new_err < old_err - 0.01
        if accepted:
            takes[pos] = new
            texts.update(_split_rewritten_text_across_segments(new.batch.text, new.batch.segments))
        details.append(
            {
                "batch_index": new.batch.index,
                "speaker_id": new.batch.speaker_id,
                "target_s": round(target_s, 2),
                "pass1_s": round(old.duration_s, 2),
                "pass2_s": round(new.duration_s, 2),
                "accepted": accepted,
            }
        )
    stats["accepted_count"] = sum(1 for d in details if d["accepted"])
    stats["details"] = details
    log(f"Stage 3 (pass 2): kept {stats['accepted_count']}/{len(candidates)} reworded take(s) that fit better.")
    return texts, stats, vertex_usd, float(d3_stats.get("usd") or 0.0)


# ----------------------------------------------------------------------
# Fit and placement
# ----------------------------------------------------------------------
def _hard_end(batches: Sequence[TTSBatch], pos: int, start_s: float, duration_s: float) -> float:
    """Latest moment batch `pos` may still sound without stepping on a following turn."""
    batch = batches[pos]
    end = duration_s
    if pos + 1 < len(batches):
        nxt = batches[pos + 1]
        if nxt.speaker_id == batch.speaker_id or nxt.start >= batch.end - 0.05:
            # Same speaker, or a sequential turn by somebody else: stop just before it.
            end = min(end, max(start_s + 0.10, nxt.start - 0.02))
        else:
            # True banter overlaps play simultaneously, bounded by this speaker's own next turn.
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
        # Rare: this speaker's previous line pushed the start forward, so the clip no longer fits.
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
