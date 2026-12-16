"""Stage 3: 100% Open-Weight Voice Cloning, Synthesis & Studio Audio Mastering.

Zero Google Cloud / Vertex AI dependencies:
  1. Step 3a (Target-Language Base Anchor): Generates one clean native target-language base anchor
     per speaker using zero-ref Fish Audio Drama 3 (YIN F0 gender-verified) via `stock_anchor_synthesizer`.
  2. Step 3b (Timbre Adaptation): Adapts each speaker's base anchor to the original speaker's vocal
     timbre using OpenVoice v2 (MIT) with a YIN F0 pitch-shift sanity guard (`hybrid_anchor_builder`).
  3. Step 3c (Same-Language Expressive Synthesis): Synthesizes every coalesced clause batch at
     44.1 kHz via Fish Audio Drama 3 target->target cloning (`hybrid_batch_synthesizer`), acting out
     Qwen4's `[delivery_style]` and vocal/scoped tags with zero cross-lingual accent bleed.
  4. Optional Closed-Loop Duration Feedback: Rewrites out-of-band batches via Qwen4-35B-A3B
     (`feedback_rewriter`) and keeps Pass-2 only when it measurably improves target-duration fit.
  5. Studio Audio Mastering: Trims silence, applies bounded `atempo` [0.88x, 1.18x], matches
     per-clause vocal loudness to the original speaker's 10 Hz clean-vocal RMS envelope, exports
     isolated per-speaker dry vocal tracks for Stage 5 TBDub lip-sync, and runs one final
     master `-16 LUFS` EBU R128 pass over the combined vocals + preserved BG stem.
"""

from __future__ import annotations

import concurrent.futures
import math
import re
import shutil
import struct
import time
import wave
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

from app.config import Settings
from app.pipeline.audio_utils import (
    AlignedClip,
    assemble_timeline_and_mix,
    fast_wav_duration,
    fit_segment_to_window,
    probe_media_duration,
    run_ffmpeg,
    trim_tts_silence,
)
from app.pipeline.multispeaker import build_speaker_profiles, isolate_speaker_audio_track
from app.pipeline.qwen4_director import estimate_speech_units, get_speech_pace
from app.schemas import SpeechSegment, VoicePreviewRecord

OPEN_TTS_MODEL_DEFAULT = "fishaudio/drama-3 + openvoice-v2"

VOICE_PACE_PROMPT = (
    "Speaks with a natural, balanced conversational baseline pace that modulates expressively "
    "with emotional direction; avoids artificial slow-motion drags or long dead pauses inside a sentence."
)


def build_voice_design_prompt(
    accent: str,
    accent_style_prompt: str = "",
    casting_instruction: str = "",
) -> str:
    """Build a concise voice casting/style description for Stage 3 base anchors & previews."""
    parts: list[str] = []
    if casting_instruction.strip():
        parts.append(casting_instruction.strip())
    else:
        parts.append(
            f"Clear, natural studio voice of an authentic native {accent} speaker, "
            "warm conversational cadence, crisp articulation, zero foreign accent."
        )

    joined = " ".join(parts).lower()
    if accent.strip() and accent.strip().lower() not in joined:
        parts.append(f"Authentic native {accent} accent with zero foreign accent bleed.")

    parts.append(VOICE_PACE_PROMPT)

    extra = accent_style_prompt.strip()
    if extra:
        parts.append(f"Delivery & style guidance: {extra}")

    return " ".join(parts)


@dataclass(frozen=True)
class TTSBatch:
    """Coalesced continuous single-speaker utterance synthesized in one unbroken TTS take."""

    index: int  # anchor segment index (first segment in the batch)
    speaker_id: str
    speaker_slot: str
    start: float
    end: float
    text: str
    delivery_style: str
    energy_offset_db: float
    segments: tuple[SpeechSegment, ...]

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


_TAG_STRIP_RE = re.compile(r"<[^<>]{1,32}>")


def _ends_sentence(text: str) -> bool:
    plain = _TAG_STRIP_RE.sub("", text or "").rstrip(" \"'”’)]")
    return plain.endswith((".", "!", "?", "…"))


def _join_batch_texts(segs: Sequence[SpeechSegment]) -> str:
    pieces: list[str] = []
    for i, seg in enumerate(segs):
        txt = (seg.translated_text or seg.text).strip()
        if not txt:
            continue
        if pieces:
            prev_seg = segs[i - 1]
            gap = seg.start - prev_seg.end
            prev_txt = pieces[-1]
            prev_plain = _TAG_STRIP_RE.sub("", prev_txt).rstrip()
            if gap >= 0.55 and not _ends_sentence(prev_txt):
                pieces[-1] = f"{prev_txt} <short pause>"
            elif gap >= 0.22 and prev_plain and prev_plain[-1] not in ",.;:!?—-":
                pieces[-1] = f"{prev_txt},"
        pieces.append(txt)
    return " ".join(pieces).strip()


def coalesce_tts_batches(
    segments: Sequence[SpeechSegment],
    *,
    min_pause_s: float = 0.35,
    max_batch_s: float = 15.0,
    max_mid_sentence_batch_s: float = 18.0,
    max_energy_jump_db: float = 1.5,
) -> list[TTSBatch]:
    """Merge micro-split same-speaker clauses into natural breath/sentence-bounded TTS batches."""
    ordered = sorted(segments, key=lambda s: (s.start, s.end, s.index))
    if not ordered:
        return []

    by_speaker: dict[str, list[SpeechSegment]] = {}
    for seg in ordered:
        by_speaker.setdefault(seg.speaker_id, []).append(seg)

    def _has_intervening_full_turn(spk_id: str, gap_start: float, gap_end: float) -> bool:
        if gap_end <= gap_start + 0.15:
            return False
        for other in ordered:
            if other.speaker_id == spk_id:
                continue
            if other.start >= gap_start - 0.05 and other.end <= gap_end + 0.05 and other.duration >= 0.25:
                return True
        return False

    all_groups: list[list[SpeechSegment]] = []
    for spk_id, spk_segs in by_speaker.items():
        groups: list[list[SpeechSegment]] = [[spk_segs[0]]]
        for nxt in spk_segs[1:]:
            cur_group = groups[-1]
            prev = cur_group[-1]
            gap = nxt.start - prev.end
            prev_text = (prev.translated_text or prev.text).strip()
            sent_complete = _ends_sentence(prev_text)
            merged_dur = nxt.end - cur_group[0].start
            avg_energy = sum(s.energy_offset_db for s in cur_group) / len(cur_group)
            energy_jump = abs(nxt.energy_offset_db - avg_energy)

            should_merge = False
            if energy_jump < max_energy_jump_db and not _has_intervening_full_turn(spk_id, prev.end, nxt.start):
                if not sent_complete and gap <= 1.25 and merged_dur <= max_mid_sentence_batch_s:
                    should_merge = True
                elif gap < min_pause_s and merged_dur <= max_batch_s:
                    should_merge = True

            if should_merge:
                cur_group.append(nxt)
            else:
                groups.append([nxt])
        all_groups.extend(groups)

    batches: list[TTSBatch] = []
    for grp in all_groups:
        styled_segs = [s for s in grp if (s.delivery_style or "").strip()]
        dominant_style = (
            max(styled_segs, key=lambda s: s.duration).delivery_style.strip()
            if styled_segs
            else ""
        )
        total_w = sum(max(0.1, s.duration) for s in grp)
        weighted_energy = round(
            sum(s.energy_offset_db * max(0.1, s.duration) for s in grp) / max(0.1, total_w),
            2,
        )
        batches.append(
            TTSBatch(
                index=grp[0].index,
                speaker_id=grp[0].speaker_id,
                speaker_slot=grp[0].speaker_slot,
                start=grp[0].start,
                end=grp[-1].end,
                text=_join_batch_texts(grp),
                delivery_style=dominant_style,
                energy_offset_db=max(-2.0, min(2.0, weighted_energy)),
                segments=tuple(grp),
            )
        )
    batches.sort(key=lambda b: (b.start, b.end, b.index))
    return batches


def _split_rewritten_text_across_segments(
    new_text: str,
    segs: Sequence[SpeechSegment],
) -> dict[int, str]:
    """Map a rewritten batch's `translated_text` cleanly back onto its constituent SpeechSegments."""
    cleaned = new_text.strip()
    if not segs or not cleaned:
        return {}
    if len(segs) == 1:
        return {segs[0].index: cleaned}
    words = cleaned.split()
    if len(words) <= len(segs):
        out: dict[int, str] = {}
        for i, seg in enumerate(segs):
            out[seg.index] = words[i] if i < len(words) else ""
        return {k: v for k, v in out.items() if v}

    weights = [max(0.1, float(s.duration)) for s in segs]
    total_w = sum(weights)
    out = {}
    cursor = 0
    for i, seg in enumerate(segs):
        if i == len(segs) - 1:
            chunk = words[cursor:]
        else:
            rem_segs = len(segs) - 1 - i
            rem_words = len(words) - cursor
            want = max(1, int(round(len(words) * (weights[i] / total_w))))
            take = min(want, max(1, rem_words - rem_segs))
            chunk = words[cursor : cursor + take]
            cursor += take
        out[seg.index] = " ".join(chunk).strip()
    return {k: v for k, v in out.items() if v}


@dataclass(frozen=True)
class VoiceResult:
    dubbed_audio_wav: Path
    dubbed_vocals_dry_wav: Path
    aligned_clips: list[AlignedClip]
    speaker_dry_tracks: dict[str, Path] = field(default_factory=dict)
    speaker_dry_tracks_by_id: dict[str, Path] = field(default_factory=dict)
    segment_placements: dict[int, tuple[float, float]] = field(default_factory=dict)
    updated_segment_texts: dict[int, str] = field(default_factory=dict)
    feedback_stats: dict[str, object] = field(default_factory=dict)
    voice_cloning_stats: dict[str, object] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
    tts_model: str = OPEN_TTS_MODEL_DEFAULT
    estimated_cost_usd: float = 0.0


def _clean_text_for_drama3(text: str) -> str:
    """Strip inline tags and brackets into clean verbatim speech text for anchor selection."""
    t = re.sub(r"\[[^\]]*\]", " ", text)
    t = re.sub(r"\s*<short pause>\s*", ", ", t, flags=re.IGNORECASE)
    t = re.sub(r"\s*<breath>\s*", ", ", t, flags=re.IGNORECASE)
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r",\s*,+", ",", t)
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)
    t = re.sub(r"([¡¿])\s+", r"\1", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


_TARGET_LANG_ANCHOR_PAD: dict[str, str] = {
    "es": "Hoy vamos a repasar cada detalle paso a paso con total claridad y naturalidad.",
    "en": "Today we are going to walk through every detail clearly and naturally step by step.",
    "fr": "Aujourd'hui, nous allons passer en revue chaque détail avec clarté et naturel.",
    "de": "Heute gehen wir jedes Detail Schritt für Schritt klar und natürlich durch.",
    "pt": "Hoje vamos analisar cada detalhe passo a passo com toda a clareza e naturalidade.",
    "it": "Oggi vedremo ogni dettaglio passo dopo passo con grande chiarezza e naturalezza.",
    "zh": "今天我们将清晰自然地一步步了解每一个重要细节。",
    "ja": "今日はすべての重要なポイントをわかりやすく自然な口調で順番にご紹介します。",
    "ko": "오늘은 모든 중요한 내용을 자연스럽고 또렷하게 하나씩 살펴보겠습니다.",
}


def select_speaker_anchor_text(spk_batches: Sequence[TTSBatch], target_lang: str) -> str:
    """Pick a clean, complete-sentence ~5-8s target-language anchor text for Setup B cloning."""
    lang_key = (target_lang or "en").strip().lower().split("-")[0].split("_")[0]
    min_chars = 22 if lang_key in {"zh", "ja", "ko"} else 55
    ideal_chars = 48 if lang_key in {"zh", "ja", "ko"} else 125
    max_chars = 95 if lang_key in {"zh", "ja", "ko"} else 230

    cleaned: list[str] = []
    for b in spk_batches:
        txt = _clean_text_for_drama3(b.text)
        if txt:
            cleaned.append(txt)

    in_band = [t for t in cleaned if min_chars <= len(t) <= max_chars]
    if in_band:
        return min(in_band, key=lambda t: abs(len(t) - ideal_chars))

    long_ones = [t for t in cleaned if len(t) > max_chars]
    if long_ones:
        best = long_ones[0]
        parts = re.split(r"(?<=[.!?。！？])\s+", best)
        acc = ""
        for p in parts:
            cand = f"{acc} {p}".strip() if acc else p.strip()
            if len(cand) <= max_chars:
                acc = cand
                if len(acc) >= min_chars:
                    return acc
            elif not acc:
                cut = p[:max_chars]
                comma = max(cut.rfind(","), cut.rfind("，"), cut.rfind(" "))
                return (cut[:comma] if comma >= min_chars else cut).strip().rstrip(",") + "."
        if acc:
            return acc

    combined = ""
    for t in cleaned:
        t_term = t if t[-1] in ".!?。！？" else f"{t}."
        cand = f"{combined} {t_term}".strip() if combined else t_term
        if len(cand) <= max_chars:
            combined = cand
        if len(combined) >= min_chars:
            return combined

    pad_sent = _TARGET_LANG_ANCHOR_PAD.get(lang_key, _TARGET_LANG_ANCHOR_PAD["en"])
    if combined:
        return f"{combined} {pad_sent}".strip()
    return pad_sent


def _safe_speaker_key(speaker_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", (speaker_id or "SPEAKER_00").strip()).strip("_")
    return cleaned or "SPEAKER_00"


def _infer_target_gender(cast_desc: str, spk_f0: float) -> str:
    low_cast = (cast_desc or "").lower()
    if any(w in low_cast for w in ("female", "woman", "soprano", "alto", "mezzo", "lady", "girl")):
        return "female"
    if any(w in low_cast for w in ("male", "man", "baritone", "tenor", "bass", "guy", "boy")):
        return "male"
    if spk_f0 > 50.0:
        if spk_f0 < 162.0:
            return "male"
        if spk_f0 >= 182.0:
            return "female"
    return ""


def run_voice_synthesis(
    segments: Sequence[SpeechSegment],
    bg_stem_wav: Path | None,
    job_dir: Path,
    *,
    target_lang: str,
    accent: str,
    accent_style_prompt: str = "",
    speaker_casting: dict[str, str] | None = None,
    enable_duration_feedback: bool = True,
    multi_speaker: bool = False,
    mix_room_tone: bool = True,
    target_lufs: float = -16.0,
    total_duration_s: float,
    bg_stem_resolver: Callable[[], Path | None] | None = None,
    voice_converter: Callable[[list[AlignedClip], list[SpeechSegment]], tuple[list[AlignedClip], dict[str, object]]] | None = None,
    hybrid_anchor_builder: Callable[
        [dict[str, tuple[Path, str]], list[SpeechSegment]],
        tuple[dict[str, tuple[bytes, str]], dict[str, object]],
    ] | None = None,
    hybrid_batch_synthesizer: Callable[
        [dict[str, tuple[bytes, str]], list[TTSBatch], str],
        tuple[dict[int, Path], dict[str, object]],
    ] | None = None,
    stock_anchor_synthesizer: Callable[
        [list[dict[str, object]]],
        tuple[dict[str, Path], dict[str, object]],
    ] | None = None,
    feedback_rewriter: Callable[
        [list[dict[str, object]]],
        tuple[dict[int, str], float],
    ] | None = None,
    speaker_f0_hz: dict[str, float] | None = None,
    source_vocal_rms_10hz_db: Sequence[float] | None = None,
    settings: Settings,
    log_cb: Callable[[str], None] | None = None,
) -> VoiceResult:
    """Synthesize every directed clause using 100% open-weight Fish Audio Drama 3 + OpenVoice v2."""
    if stock_anchor_synthesizer is None or hybrid_batch_synthesizer is None:
        raise RuntimeError(
            "Stage 3 Open-Weight Voice Synthesis requires `stock_anchor_synthesizer` and "
            "`hybrid_batch_synthesizer` (Fish Audio Drama 3)."
        )

    voice_dir = job_dir / "voice"
    raw_dir = voice_dir / "raw_segments"
    trimmed_dir = voice_dir / "trimmed_segments"
    aligned_dir = voice_dir / "aligned_segments"
    anchor_dir = voice_dir / "anchors"
    for d in (raw_dir, trimmed_dir, aligned_dir, anchor_dir):
        d.mkdir(parents=True, exist_ok=True)

    duration_s = max(0.5, float(total_duration_s))
    casting_map = speaker_casting or {}
    f0_map = speaker_f0_hz or {}
    profiles = build_speaker_profiles(segments, multi_speaker=multi_speaker)
    ordered_segments = sorted(segments, key=lambda s: (s.start, s.end, s.index))

    raw_segment_wavs: dict[int, Path] = {}
    trimmed_segment_wavs: dict[int, Path] = {}
    trimmed_durs: dict[int, float] = {}
    updated_segment_texts: dict[int, str] = {}
    feedback_stats: dict[str, object] = {
        "enabled": bool(enable_duration_feedback and feedback_rewriter is not None),
        "flagged_count": 0,
        "rewritten_count": 0,
        "accepted_count": 0,
        "feedback_cost_usd": 0.0,
        "details": [],
    }
    feedback_cost_usd = 0.0
    t_stage0 = time.monotonic()
    timings: dict[str, float] = {}

    # 1. Coalesce micro-split same-speaker clauses into natural breath/sentence-bounded TTS batches
    tts_batches = coalesce_tts_batches(segments)
    if log_cb and len(tts_batches) < len(segments):
        log_cb(
            f"Coalesced {len(segments)} raw clauses -> {len(tts_batches)} natural vocal batches "
            "(eliminating mid-sentence & micro-gap voice splices)."
        )

    # 2. Step 3a: Synthesize 1 native target-language base anchor per speaker via stock Fish Audio Drama 3
    t_p1_tts0 = time.monotonic()
    batches_by_spk: dict[str, list[TTSBatch]] = {}
    for b in tts_batches:
        batches_by_spk.setdefault(b.speaker_id, []).append(b)

    anchor_batches: list[TTSBatch] = []
    anchor_specs: list[dict[str, object]] = []
    for a_idx, (spk_id, spk_bs) in enumerate(sorted(batches_by_spk.items())):
        anchor_txt = select_speaker_anchor_text(spk_bs, target_lang)
        first_b = spk_bs[0]
        ab = TTSBatch(
            index=9000 + a_idx,
            speaker_id=spk_id,
            speaker_slot=first_b.speaker_slot,
            start=0.0,
            end=max(3.0, min(10.0, len(anchor_txt) / 14.0)),
            text=anchor_txt,
            delivery_style=first_b.delivery_style,
            energy_offset_db=0.0,
            segments=first_b.segments[:1],
        )
        anchor_batches.append(ab)
        cast_desc = str(casting_map.get(spk_id) or "").strip()
        spk_f0 = float(f0_map.get(spk_id) or 0.0)
        target_gender = _infer_target_gender(cast_desc, spk_f0)
        style_parts = [f"Clear, natural native {accent} voice"]
        if cast_desc:
            style_parts.append(cast_desc[:120])
        if accent_style_prompt.strip():
            style_parts.append(accent_style_prompt.strip()[:120])
        anchor_specs.append(
            {
                "speaker_id": spk_id,
                "text": anchor_txt,
                "delivery_style": ", ".join(style_parts),
                "target_gender": target_gender,
                "target_f0_hz": spk_f0 if spk_f0 > 50.0 else None,
                "target_dur_s": max(3.0, ab.duration),
            }
        )

    t_anc_tts0 = time.monotonic()
    stock_wavs, stock_anchor_stats = stock_anchor_synthesizer(anchor_specs)
    native_anchors: dict[str, tuple[Path, str]] = {}
    for ab in anchor_batches:
        raw_anc = stock_wavs.get(ab.speaker_id)
        if raw_anc and raw_anc.exists():
            t_anc = anchor_dir / f"native_anchor_{_safe_speaker_key(ab.speaker_id)}.wav"
            trim_tts_silence(raw_anc, t_anc, ffmpeg_bin=settings.ffmpeg_bin)
            native_anchors[ab.speaker_id] = (t_anc, ab.text)
    timings["anchor_tts_s"] = round(time.monotonic() - t_anc_tts0, 2)

    # 3. Step 3b: OpenVoice v2 (MIT) timbre adaptation on the 1-per-speaker target-language anchors
    t_anc_vc0 = time.monotonic()
    hybrid_anchors: dict[str, tuple[bytes, str]] = {}
    hybrid_anchor_stats: dict[str, object] = {}
    if hybrid_anchor_builder is not None and native_anchors:
        hybrid_anchors, hybrid_anchor_stats = hybrid_anchor_builder(native_anchors, ordered_segments)
    for spk_id, (anc_p, anc_txt) in native_anchors.items():
        if spk_id not in hybrid_anchors and anc_p.exists():
            hybrid_anchors[spk_id] = (anc_p.read_bytes(), anc_txt)
    if stock_anchor_stats:
        hybrid_anchor_stats["stock_anchor_stats"] = stock_anchor_stats
        hybrid_anchor_stats["usd"] = round(
            float(hybrid_anchor_stats.get("usd") or 0.0) + float(stock_anchor_stats.get("usd") or 0.0),
            5,
        )
    timings["anchor_ov2_s"] = round(time.monotonic() - t_anc_vc0, 2)

    # 4. Step 3c: Fish Audio Drama 3 synthesizes all batches (44.1 kHz, target->target cloning)
    drama3_p1_stats: dict[str, object] = {}
    drama3_p2_stats: dict[str, object] = {}
    if tts_batches:
        d3_wavs, drama3_p1_stats = hybrid_batch_synthesizer(hybrid_anchors, tts_batches, "")
        raw_segment_wavs.update(d3_wavs)
    timings["pass1_tts_s"] = round(time.monotonic() - t_p1_tts0, 2)

    # 5. Fast parallel silence trim + duration audit -> optional Qwen4 closed-loop duration feedback
    def _trim_measure(item: tuple[int, Path, str]) -> tuple[int, Path, float]:
        b_idx, r_wav, sfx = item
        t_wav = trimmed_dir / f"trim_{b_idx:04d}{sfx}.wav"
        trim_tts_silence(r_wav, t_wav, ffmpeg_bin=settings.ffmpeg_bin)
        d = fast_wav_duration(t_wav)
        if d is None:
            d = probe_media_duration(t_wav, ffprobe_bin=settings.ffprobe_bin)
        return b_idx, t_wav, float(d)

    t_trim0 = time.monotonic()
    trim_workers = min(16, max(1, len(tts_batches)))
    trim_items = [(b.index, raw_segment_wavs[b.index], "") for b in tts_batches]
    if trim_workers > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=trim_workers) as tpool:
            for b_idx, t_wav, d in tpool.map(_trim_measure, trim_items):
                trimmed_segment_wavs[b_idx] = t_wav
                trimmed_durs[b_idx] = d
    else:
        for item in trim_items:
            b_idx, t_wav, d = _trim_measure(item)
            trimmed_segment_wavs[b_idx] = t_wav
            trimmed_durs[b_idx] = d
    timings["pass1_trim_s"] = round(time.monotonic() - t_trim0, 2)

    if enable_duration_feedback and feedback_rewriter is not None and not settings.mock_pipeline:
        base_rate = get_speech_pace(target_lang).units_per_s
        rates_by_spk: dict[str, list[float]] = {}
        units_by_batch: dict[int, float] = {}
        for b in tts_batches:
            u_cnt = estimate_speech_units(b.text, target_lang)
            units_by_batch[b.index] = u_cnt
            d = trimmed_durs.get(b.index, 0.0)
            if d >= 0.45 and u_cnt >= 2.0:
                rates_by_spk.setdefault(b.speaker_id, []).append(u_cnt / d)

        voice_rate_by_spk: dict[str, float] = {}
        for spk_id, samples in rates_by_spk.items():
            if len(samples) >= 2:
                med = sorted(samples)[len(samples) // 2]
                voice_rate_by_spk[spk_id] = round(
                    max(base_rate * 0.65, min(base_rate * 1.45, med)), 2
                )
            else:
                voice_rate_by_spk[spk_id] = base_rate

        flagged: list[dict[str, object]] = []
        pos_by_batch_idx: dict[int, int] = {}
        for pos, b in enumerate(tts_batches):
            pos_by_batch_idx[b.index] = pos
            target_s = max(0.25, b.duration)
            actual_s = trimmed_durs.get(b.index, target_s)
            ratio = actual_s / target_s
            direction: str | None = None
            if target_s >= 1.50 and ratio < 0.86 and (target_s - actual_s) >= 0.50:
                direction = "expand"
            elif target_s >= 1.00 and ratio > 1.18 and (actual_s - target_s) >= 0.35:
                direction = "tighten"
            if direction is not None:
                v_rate = voice_rate_by_spk.get(b.speaker_id, base_rate)
                src_joined = " ".join((s.text or "").strip() for s in b.segments if (s.text or "").strip())
                flagged.append(
                    {
                        "batch_index": b.index,
                        "speaker_id": b.speaker_id,
                        "direction": direction,
                        "target_s": target_s,
                        "actual_s": actual_s,
                        "ratio": ratio,
                        "voice_units_per_s": v_rate,
                        "target_units": max(2, int(round(target_s * v_rate))),
                        "current_units": units_by_batch.get(b.index, 0.0),
                        "source_text": src_joined,
                        "current_text": b.text,
                        "delivery_style": b.delivery_style,
                    }
                )

        feedback_stats["flagged_count"] = len(flagged)
        if flagged:
            t_fb0 = time.monotonic()
            try:
                rewrites, fb_usd = feedback_rewriter(flagged)
                feedback_cost_usd = float(fb_usd or 0.0)
                feedback_stats["feedback_cost_usd"] = feedback_cost_usd
            except Exception as fb_exc:
                rewrites = {}
                if log_cb:
                    log_cb(f"Warning: closed-loop duration feedback skipped ({fb_exc}); keeping Pass-1 audio.")
            timings["feedback_llm_s"] = round(time.monotonic() - t_fb0, 2)

            candidates: list[tuple[int, TTSBatch, float]] = []
            for item in flagged:
                b_idx = int(item["batch_index"])
                new_txt = (rewrites.get(b_idx) or "").strip()
                pos = pos_by_batch_idx[b_idx]
                old_batch = tts_batches[pos]
                if new_txt and new_txt != old_batch.text.strip():
                    candidates.append((pos, replace(old_batch, text=new_txt), float(item["actual_s"])))

            feedback_stats["rewritten_count"] = len(candidates)
            if candidates:
                t_p2_0 = time.monotonic()
                d3_cands = [cand_b for _, cand_b, _ in candidates]
                v2_raws, drama3_p2_stats = hybrid_batch_synthesizer(hybrid_anchors, d3_cands, "_v2")

                v2_trim_items = [(cand_b.index, v2_raws[cand_b.index], "_v2") for _, cand_b, _ in candidates]
                v2_trimmed: dict[int, tuple[Path, float]] = {}
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, len(v2_trim_items))) as vtpool:
                    for b_idx, t_wav, d in vtpool.map(_trim_measure, v2_trim_items):
                        v2_trimmed[b_idx] = (t_wav, d)
                timings["pass2_tts_trim_s"] = round(time.monotonic() - t_p2_0, 2)

                accepted = 0
                details: list[dict[str, object]] = []
                for pos, cand_b, old_d in candidates:
                    target_s = max(0.25, cand_b.duration)
                    v2_t_wav, new_d = v2_trimmed[cand_b.index]
                    old_err = abs(math.log(max(0.05, old_d) / target_s))
                    new_err = abs(math.log(max(0.05, new_d) / target_s))
                    keep_v2 = new_err < old_err - 0.01
                    details.append(
                        {
                            "batch_index": cand_b.index,
                            "speaker_id": cand_b.speaker_id,
                            "target_s": round(target_s, 2),
                            "pass1_s": round(old_d, 2),
                            "pass2_s": round(new_d, 2),
                            "accepted": keep_v2,
                        }
                    )
                    if keep_v2:
                        accepted += 1
                        tts_batches[pos] = cand_b
                        raw_segment_wavs[cand_b.index] = v2_raws[cand_b.index]
                        trimmed_segment_wavs[cand_b.index] = v2_t_wav
                        trimmed_durs[cand_b.index] = new_d
                        updated_segment_texts.update(
                            _split_rewritten_text_across_segments(cand_b.text, cand_b.segments)
                        )
                        if log_cb:
                            log_cb(
                                f"Closed-loop PASS-2 ACCEPTED Batch #{cand_b.index} [{cand_b.speaker_id}]: "
                                f"{old_d:.2f}s -> {new_d:.2f}s (target {target_s:.2f}s)"
                            )
                    elif log_cb:
                        log_cb(
                            f"Closed-loop PASS-2 kept Pass-1 for Batch #{cand_b.index}: "
                            f"pass1={old_d:.2f}s vs pass2={new_d:.2f}s (target {target_s:.2f}s)"
                        )
                feedback_stats["accepted_count"] = accepted
                feedback_stats["details"] = details

    # 6. Bounded atempo & strict non-overlap timeline placement
    t_fit0 = time.monotonic()

    def _compute_hard_end(pos: int, start_s: float) -> float:
        batch = tts_batches[pos]
        hard_end = duration_s
        if pos + 1 < len(tts_batches):
            nxt = tts_batches[pos + 1]
            if nxt.speaker_id == batch.speaker_id or nxt.start >= batch.end - 0.05:
                hard_end = min(hard_end, max(start_s + 0.10, nxt.start - 0.02))
            else:
                for k in range(pos + 1, len(tts_batches)):
                    if tts_batches[k].speaker_id == batch.speaker_id:
                        hard_end = min(hard_end, max(start_s + 0.10, tts_batches[k].start - 0.02))
                        break
                hard_end = min(hard_end, max(start_s + 0.15, batch.end + 0.15))
        return round(min(duration_s, hard_end), 3)

    use_env_match = bool(source_vocal_rms_10hz_db)

    def _fit_one(pos: int) -> tuple[int, Path, float, float]:
        batch = tts_batches[pos]
        src_wav = trimmed_segment_wavs.get(batch.index) or raw_segment_wavs[batch.index]
        is_trimmed = batch.index in trimmed_segment_wavs
        aligned_wav = aligned_dir / f"aligned_{batch.index:04d}.wav"
        target_dur = max(0.25, batch.duration)
        hard_end = _compute_hard_end(pos, batch.start)
        slot_cap = max(0.10, round(hard_end - batch.start, 3))
        _, ratio = fit_segment_to_window(
            src_wav,
            aligned_wav,
            target_duration_s=target_dur,
            min_atempo=settings.audio_atempo_min,
            max_atempo=settings.audio_atempo_max,
            max_duration_s=slot_cap,
            energy_offset_db=0.0 if use_env_match else batch.energy_offset_db,
            already_trimmed=is_trimmed,
            ffmpeg_bin=settings.ffmpeg_bin,
            ffprobe_bin=settings.ffprobe_bin,
        )
        aligned_dur = fast_wav_duration(aligned_wav)
        if aligned_dur is None:
            aligned_dur = probe_media_duration(aligned_wav, ffprobe_bin=settings.ffprobe_bin)
        return pos, aligned_wav, ratio, aligned_dur

    fit_workers = min(16, max(1, len(tts_batches)))
    if fit_workers > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=fit_workers) as fpool:
            fitted_rows = list(fpool.map(_fit_one, range(len(tts_batches))))
    else:
        fitted_rows = [_fit_one(p) for p in range(len(tts_batches))]

    aligned_clips: list[AlignedClip] = []
    segment_placements: dict[int, tuple[float, float]] = {}
    prev_end_by_speaker: dict[str, float] = {}

    for pos, aligned_wav, ratio, aligned_dur in fitted_rows:
        batch = tts_batches[pos]
        min_start = max(batch.start, prev_end_by_speaker.get(batch.speaker_id, 0.0) + 0.02)
        placed_start_s = round(min(duration_s - 0.05, min_start), 3)
        max_allowed_end = _compute_hard_end(pos, placed_start_s)

        rem_cap = max(0.10, round(max_allowed_end - placed_start_s, 3))
        if placed_start_s > batch.start + 0.015 and aligned_dur > rem_cap + 0.02:
            src_wav = trimmed_segment_wavs.get(batch.index) or raw_segment_wavs[batch.index]
            _, ratio = fit_segment_to_window(
                src_wav,
                aligned_wav,
                target_duration_s=max(0.25, min(batch.duration, rem_cap)),
                min_atempo=settings.audio_atempo_min,
                max_atempo=settings.audio_atempo_max,
                max_duration_s=rem_cap,
                energy_offset_db=0.0 if use_env_match else batch.energy_offset_db,
                already_trimmed=(batch.index in trimmed_segment_wavs),
                ffmpeg_bin=settings.ffmpeg_bin,
                ffprobe_bin=settings.ffprobe_bin,
            )
            aligned_dur = fast_wav_duration(aligned_wav) or probe_media_duration(
                aligned_wav, ffprobe_bin=settings.ffprobe_bin
            )

        placed_end_s = round(min(max_allowed_end, placed_start_s + max(0.05, aligned_dur)), 3)
        prev_end_by_speaker[batch.speaker_id] = placed_end_s

        aligned_clips.append(
            AlignedClip(
                index=batch.index,
                start_s=placed_start_s,
                end_s=max(round(placed_start_s + 0.05, 3), placed_end_s),
                audio_path=aligned_wav,
                applied_atempo=ratio,
                speaker_id=batch.speaker_id,
            )
        )

        raw_span = max(0.05, batch.end - batch.start)
        placed_span = max(0.05, placed_end_s - placed_start_s)
        for sub in batch.segments:
            rel0 = max(0.0, min(1.0, (sub.start - batch.start) / raw_span))
            rel1 = max(rel0, min(1.0, (sub.end - batch.start) / raw_span))
            raw_s = placed_start_s + rel0 * placed_span
            if placed_end_s > placed_start_s + 0.05:
                sub_s = round(max(placed_start_s, min(placed_end_s - 0.05, raw_s)), 3)
            else:
                sub_s = round(placed_start_s, 3)
            sub_e = round(min(placed_end_s, max(sub_s + 0.05, placed_start_s + rel1 * placed_span)), 3)
            segment_placements[sub.index] = (sub_s, max(round(sub_s + 0.05, 3), sub_e))

        if log_cb:
            span_label = (
                f"Batch #{batch.index} ({len(batch.segments)} clauses)"
                if len(batch.segments) > 1
                else f"Clause #{batch.index}"
            )
            log_cb(
                f"{span_label} [{batch.speaker_id}/{batch.speaker_slot} "
                f"{placed_start_s:.2f}s-{placed_end_s:.2f}s]: trimmed, atempo={ratio:.3f}x, "
                f"energy={batch.energy_offset_db:+.1f} dB"
            )
    timings["fit_s"] = round(time.monotonic() - t_fit0, 2)

    # 7. Voice cloning stats (or optional clip-level converter fallback)
    if voice_converter is not None and hybrid_anchor_builder is None and aligned_clips:
        t_vc0 = time.monotonic()
        aligned_clips, voice_cloning_stats = voice_converter(aligned_clips, ordered_segments)
        timings["voice_clone_s"] = round(time.monotonic() - t_vc0, 2)
    else:
        anc_s = float(hybrid_anchor_stats.get("wall_s") or hybrid_anchor_stats.get("convert_s") or 0.0)
        anc_usd = float(hybrid_anchor_stats.get("usd") or 0.0)
        d3_p1_s = float(drama3_p1_stats.get("wall_s") or 0.0)
        d3_p1_usd = float(drama3_p1_stats.get("usd") or 0.0)
        d3_p2_s = float(drama3_p2_stats.get("wall_s") or 0.0)
        d3_p2_usd = float(drama3_p2_stats.get("usd") or 0.0)
        total_vc_s = round(anc_s + d3_p1_s + d3_p2_s, 2)
        total_vc_usd = round(anc_usd + d3_p1_usd + d3_p2_usd, 5)
        voice_cloning_stats = {
            "enabled": True,
            "engine": "setup_b_openvoice_v2_fish_drama3",
            "speakers_cloned": sorted(hybrid_anchors.keys()),
            "speakers_skipped": hybrid_anchor_stats.get("speakers_skipped", {}),
            "clips_converted": int(drama3_p1_stats.get("clips_synthesized", 0))
            + int(drama3_p2_stats.get("clips_synthesized", 0)),
            "wall_s": total_vc_s,
            "usd": total_vc_usd,
            "anchor_stats": hybrid_anchor_stats,
            "drama3_pass1_stats": drama3_p1_stats,
            "drama3_pass2_stats": drama3_p2_stats,
        }
        timings["voice_clone_s"] = total_vc_s

    # 8. Per-speaker dry vocal tracks + envelope-matched master broadcast mix in parallel
    if bg_stem_wav is None and bg_stem_resolver is not None:
        t_bg0 = time.monotonic()
        bg_stem_wav = bg_stem_resolver()
        timings["wait_bg_stem_s"] = round(time.monotonic() - t_bg0, 2)
    t_mix0 = time.monotonic()
    speaker_dry_tracks: dict[str, Path] = {}
    speaker_dry_tracks_by_id: dict[str, Path] = {}
    dubbed_audio_wav = job_dir / "dubbed_audio.wav"
    dubbed_vocals_dry_wav = job_dir / "dubbed_vocals_dry.wav"

    if log_cb:
        mix_msg = (
            "with preserved surgical Music+SFX+Ambience stem"
            if (mix_room_tone and bg_stem_wav)
            else "vocals only"
        )
        log_cb(
            f"Mastering timeline to {target_lufs:.1f} LUFS "
            f"(dry vocals -> {dubbed_vocals_dry_wav.name}, master mix {mix_msg})..."
        )

    def _run_master_mix() -> Path:
        return assemble_timeline_and_mix(
            aligned_clips,
            total_duration_s=duration_s,
            output_wav=dubbed_audio_wav,
            dry_vocals_out=dubbed_vocals_dry_wav,
            bg_stem_wav=bg_stem_wav,
            mix_room_tone=mix_room_tone,
            target_lufs=target_lufs,
            bg_gain_db=settings.audio_bg_gain_db,
            source_vocal_rms_10hz_db=source_vocal_rms_10hz_db,
            ffmpeg_bin=settings.ffmpeg_bin,
        )

    if len(profiles) > 1:
        def _isolate_one(spk_id: str) -> tuple[str, Path]:
            key = _safe_speaker_key(spk_id).lower()
            spk_dry_wav = job_dir / f"speaker_{key}_dry.wav"
            isolate_speaker_audio_track(
                spk_id,
                aligned_clips,
                ordered_segments,
                total_duration_s=duration_s,
                output_wav=spk_dry_wav,
                target_lufs=target_lufs,
                ffmpeg_bin=settings.ffmpeg_bin,
            )
            if log_cb:
                log_cb(f"Exported isolated per-speaker dry vocal track: {spk_dry_wav.name}")
            return spk_id, spk_dry_wav

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(profiles) + 1) as mpool:
            master_fut = mpool.submit(_run_master_mix)
            iso_futs = [mpool.submit(_isolate_one, spk_id) for spk_id in profiles]
            master_fut.result()
            for fut in iso_futs:
                spk_id, spk_dry_wav = fut.result()
                speaker_dry_tracks[spk_id] = spk_dry_wav
                speaker_dry_tracks_by_id[spk_id] = spk_dry_wav
    else:
        _run_master_mix()
    timings["mix_and_isolate_s"] = round(time.monotonic() - t_mix0, 2)

    if not speaker_dry_tracks_by_id:
        for spk_id in profiles:
            speaker_dry_tracks_by_id[spk_id] = dubbed_vocals_dry_wav

    timings["total_s"] = round(time.monotonic() - t_stage0, 2)
    return VoiceResult(
        dubbed_audio_wav=dubbed_audio_wav,
        dubbed_vocals_dry_wav=dubbed_vocals_dry_wav,
        aligned_clips=aligned_clips,
        speaker_dry_tracks=speaker_dry_tracks,
        speaker_dry_tracks_by_id=speaker_dry_tracks_by_id,
        segment_placements=segment_placements,
        updated_segment_texts=updated_segment_texts,
        feedback_stats=feedback_stats,
        voice_cloning_stats=voice_cloning_stats,
        timings=timings,
        tts_model=OPEN_TTS_MODEL_DEFAULT,
        estimated_cost_usd=round(feedback_cost_usd, 5),
    )


def _pick_preview_sample_text(spk_segments: Sequence[SpeechSegment], fallback_accent: str) -> str:
    parts: list[str] = []
    total = 0
    for seg in spk_segments:
        txt = (seg.translated_text or seg.text or "").strip()
        if not txt:
            continue
        parts.append(txt)
        total += len(txt)
        if total >= 65 or len(parts) >= 2:
            break
    joined = " ".join(parts).strip()
    if joined:
        return joined[:220]
    return f"Hola, esta es una prueba de voz natural con acento {fallback_accent}."


def _write_mock_preview_wav(
    out_wav: Path,
    *,
    freq_hz: int = 440,
    duration_s: float = 2.0,
    ffmpeg_bin: str = "ffmpeg",
) -> float:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which(ffmpeg_bin):
        try:
            run_ffmpeg(
                [
                    "-f", "lavfi",
                    "-i", f"sine=frequency={freq_hz}:duration={duration_s:.2f}:sample_rate=24000",
                    "-af", "volume=-16dB,afade=t=in:d=0.05,afade=t=out:st=1.8:d=0.2",
                    "-ac", "1", "-c:a", "pcm_s16le", str(out_wav),
                ],
                ffmpeg_bin=ffmpeg_bin,
            )
            return duration_s
        except Exception:
            pass
    n_frames = int(duration_s * 16000)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(struct.pack("<h", 0) * n_frames)
    return duration_s


def generate_speaker_voice_previews(
    segments: Sequence[SpeechSegment],
    job_dir: Path,
    *,
    target_lang: str,
    accent: str,
    accent_style_prompt: str = "",
    speaker_casting: dict[str, str] | None = None,
    multi_speaker: bool = False,
    only_speaker_id: str | None = None,
    custom_sample_text: str | None = None,
    stock_anchor_synthesizer: Callable[
        [list[dict[str, object]]],
        tuple[dict[str, Path], dict[str, object]],
    ] | None = None,
    settings: Settings,
    log_cb: Callable[[str], None] | None = None,
) -> tuple[list[VoicePreviewRecord], list[tuple[str, Path]], float]:
    """Generate short playable audition WAVs per speaker using Fish Audio Drama 3 (or mock WAVs)."""
    casting_map = speaker_casting or {}
    profiles = build_speaker_profiles(segments, multi_speaker=multi_speaker)
    if not profiles:
        return [], [], 0.0

    target_speakers = [
        (spk_id, prof)
        for spk_id, prof in profiles.items()
        if not only_speaker_id or spk_id == only_speaker_id
    ]
    if not target_speakers:
        return [], [], 0.0

    previews: list[VoicePreviewRecord] = []
    artifacts_out: list[tuple[str, Path]] = []

    if settings.mock_pipeline or stock_anchor_synthesizer is None:
        for idx, (spk_id, profile) in enumerate(target_speakers):
            spk_segments = [s for s in segments if s.speaker_id == spk_id]
            sample_text = (custom_sample_text or "").strip() or _pick_preview_sample_text(spk_segments, accent)
            cast_str = (
                casting_map.get(spk_id)
                or casting_map.get(profile.speaker_slot)
                or casting_map.get(profile.speaker_slot.upper())
                or ""
            )
            voice_prompt = build_voice_design_prompt(
                accent=accent,
                accent_style_prompt=accent_style_prompt,
                casting_instruction=cast_str,
            )
            artifact_name = f"voice_preview_{_safe_speaker_key(spk_id)}.wav"
            out_wav = job_dir / artifact_name
            dur = _write_mock_preview_wav(out_wav, freq_hz=360 + idx * 120, ffmpeg_bin=settings.ffmpeg_bin)
            previews.append(
                VoicePreviewRecord(
                    speaker_id=spk_id,
                    speaker_slot=profile.speaker_slot,
                    artifact_name=artifact_name,
                    sample_text=sample_text,
                    casting_prompt=cast_str or voice_prompt,
                    duration_s=round(dur, 2),
                    updated_at=datetime.now(timezone.utc),
                )
            )
            artifacts_out.append((artifact_name, out_wav))
        return previews, artifacts_out, 0.0

    anchor_specs: list[dict[str, object]] = []
    meta_by_spk: dict[str, tuple[object, str, str]] = {}
    for spk_id, profile in target_speakers:
        spk_segments = [s for s in segments if s.speaker_id == spk_id]
        sample_text = (custom_sample_text or "").strip() or _pick_preview_sample_text(spk_segments, accent)
        cast_str = (
            casting_map.get(spk_id)
            or casting_map.get(profile.speaker_slot)
            or casting_map.get(profile.speaker_slot.upper())
            or ""
        )
        voice_prompt = build_voice_design_prompt(
            accent=accent,
            accent_style_prompt=accent_style_prompt,
            casting_instruction=cast_str,
        )
        meta_by_spk[spk_id] = (profile, sample_text, cast_str or voice_prompt)
        anchor_specs.append(
            {
                "speaker_id": spk_id,
                "text": _clean_text_for_drama3(sample_text),
                "delivery_style": f"Clear, natural native {accent} voice, {cast_str[:120]}" if cast_str else f"Clear, natural native {accent} voice",
                "target_gender": _infer_target_gender(cast_str, 0.0),
                "target_f0_hz": None,
                "target_dur_s": max(2.5, len(sample_text) / 14.0),
            }
        )

    if log_cb:
        log_cb(f"Generating {len(anchor_specs)} open-weight Fish Audio Drama 3 voice preview(s)...")
    stock_wavs, st_stats = stock_anchor_synthesizer(anchor_specs)
    for spk_id, profile in target_speakers:
        _, sample_text, cast_prompt = meta_by_spk[spk_id]
        artifact_name = f"voice_preview_{_safe_speaker_key(spk_id)}.wav"
        out_wav = job_dir / artifact_name
        src_wav = stock_wavs.get(spk_id)
        if src_wav and src_wav.exists():
            shutil.copy2(src_wav, out_wav)
        else:
            _write_mock_preview_wav(out_wav, ffmpeg_bin=settings.ffmpeg_bin)
        dur_s = fast_wav_duration(out_wav) or 0.0
        previews.append(
            VoicePreviewRecord(
                speaker_id=spk_id,
                speaker_slot=profile.speaker_slot,
                artifact_name=artifact_name,
                sample_text=sample_text,
                casting_prompt=cast_prompt,
                duration_s=round(dur_s, 2),
                updated_at=datetime.now(timezone.utc),
            )
        )
        artifacts_out.append((artifact_name, out_wav))
    return previews, artifacts_out, round(float(st_stats.get("usd") or 0.0), 5)
