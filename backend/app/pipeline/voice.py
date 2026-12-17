"""Stage 3: Native Voice Synthesis & Studio Audio Mastering via Vertex AI Gemini 3.8 Flash-Lite TTS.

Single uncompromising production voice engine (0 MB GPU VRAM, zero foreign accent bleed):
  1. For each detected speaker, creates a temporary prompted voice (`VOICE_TYPE_PROMPTED`) on
     Google Cloud Vertex AI from Stage 2 Gemini 4 Hydrogen's casting description + regional accent.
  2. Synthesizes every pause-aligned clause for that speaker with that locked voice ID via
     `gemini-3.8-flash-lite-tts` (`responseModalities: ["AUDIO"]`), guaranteeing 100% consistent
     timbre and native prosody across turns.
  3. Always deletes every temporary Vertex AI voice resource in a `finally:` block.
  4. Trims digital silence, applies bidirectional bounded `atempo` [0.88x, 1.18x] + per-clause
     `energy_offset_db`, enforces strict non-overlap timeline placement, exports isolated
     per-speaker dry vocal tracks (`speaker_left_dry.wav`, `speaker_right_dry.wav`) for Stage 4
     TBDub lip-sync, and masters the `-16 LUFS` broadcast mix with Stage 1's surgical BG stem.
"""

from __future__ import annotations

import base64
import concurrent.futures
import math
import re
import shutil
import struct
import threading
import time
import uuid
import wave
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

from app.config import Settings
from app.pipeline.audio_utils import (
    AlignedClip,
    assemble_timeline_and_mix,
    calibrate_anchor_pace,
    fast_wav_duration,
    fit_segment_to_window,
    probe_media_duration,
    run_ffmpeg,
    trim_tts_silence,
)
from app.pipeline.director import (
    estimate_speech_units,
    get_speech_pace,
    rewrite_mismatched_batches_with_hydrogen,
)
from app.pipeline.multispeaker import build_speaker_profiles, isolate_speaker_audio_track
from app.pipeline.vertex_auth import (
    resolve_bcp47_language_code,
    resolve_gcp_access_token,
    vertex_api_base,
    vertex_http_json,
)
from app.schemas import SpeechSegment, VoicePreviewRecord

VERTEX_TTS_MODEL_DEFAULT = "gemini-3.8-flash-lite-tts"

# Balanced conversational baseline pace that still allows expressive emotional modulation
# via per-segment `speechMetadata.style` and grounded inline vocal tags, while avoiding
# artificial slow-motion drags or long dead pauses inside sentences.
VOICE_PACE_PROMPT = (
    "Speaks with a natural, balanced conversational baseline pace that modulates expressively "
    "with emotional direction; avoids artificial slow-motion drags or long dead pauses inside a sentence."
)


def delete_vertex_voices(
    voice_ids: Sequence[str],
    *,
    settings: Settings,
    log_cb: Callable[[str], None] | None = None,
) -> None:
    """Best-effort parallel deletion of persisted Vertex AI `VOICE_TYPE_PROMPTED` voice resources."""
    ids = [vid.strip() for vid in voice_ids if vid and vid.strip()]
    if not ids or settings.mock_pipeline:
        return
    project_id = settings.google_cloud_project.strip()
    if not project_id:
        return
    try:
        token = resolve_gcp_access_token(settings.vertex_access_token)
    except Exception as exc:
        if log_cb:
            log_cb(f"Warning: skipped Vertex voice cleanup (auth unavailable: {exc})")
        return
    api_base = vertex_api_base(settings.vertex_location)
    voices_url = f"{api_base}/v1beta1/projects/{project_id}/locations/{settings.vertex_location}/voices"

    def _del(vid: str) -> None:
        try:
            vertex_http_json(
                f"{voices_url}/{vid}",
                method="DELETE",
                payload=None,
                access_token=token,
                timeout_s=30.0,
            )
            if log_cb:
                log_cb(f"Deleted Vertex AI voice {vid}.")
        except Exception as exc:
            if log_cb:
                log_cb(f"Warning: failed to delete Vertex AI voice {vid}: {exc}")

    if len(ids) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(ids))) as pool:
            list(pool.map(_del, ids))
    else:
        _del(ids[0])


def precreate_vertex_voices(
    speaker_casting: dict[str, str],
    *,
    target_lang: str,
    accent: str,
    accent_style_prompt: str = "",
    settings: Settings,
    log_cb: Callable[[str], None] | None = None,
) -> tuple[dict[str, str], float]:
    """Pre-create locked Vertex AI prompted voices in parallel as soon as Stage 2A speaker_casting is ready.

    Returns `(locked_voice_ids_by_speaker, estimated_cost_usd)`. Caller passes `locked_voice_ids`
    into `run_voice_synthesis(..., cleanup_locked_voices=True)` (or calls `delete_vertex_voices` on error).
    Hides ~15-21s of Vertex CreateVoice latency completely behind Stage 2B parallel chunks!
    """
    if not speaker_casting or settings.mock_pipeline:
        return {}, 0.0
    project_id = settings.google_cloud_project.strip()
    if not project_id:
        return {}, 0.0

    token = resolve_gcp_access_token(settings.vertex_access_token)
    api_base = vertex_api_base(settings.vertex_location)
    voices_url = f"{api_base}/v1beta1/projects/{project_id}/locations/{settings.vertex_location}/voices"
    bcp47_lang = resolve_bcp47_language_code(target_lang, accent)
    run_tag = uuid.uuid4().hex[:8]
    fallback_prompt = build_voice_design_prompt(accent=accent, accent_style_prompt="", casting_instruction="")

    def _create_one(item: tuple[str, str]) -> tuple[str, str, int, int]:
        t_cv0 = time.monotonic()
        spk_id, cast_str = item
        voice_prompt = build_voice_design_prompt(
            accent=accent,
            accent_style_prompt=accent_style_prompt,
            casting_instruction=cast_str,
        )
        created = None
        for cv_try in range(3):
            prompt_try = voice_prompt if cv_try < 2 else fallback_prompt
            try:
                created = vertex_http_json(
                    voices_url,
                    method="POST",
                    payload={
                        "store": True,
                        "voice": {
                            "type": "VOICE_TYPE_PROMPTED",
                            "displayName": f"dubsync-pre-{run_tag}-{_safe_speaker_key(spk_id).lower()}-{cv_try}",
                            "languageCode": bcp47_lang,
                            "prompted": {"input": prompt_try},
                        },
                    },
                    access_token=token,
                    timeout_s=45.0,
                )
                break
            except RuntimeError as exc:
                if "voice generation did not complete" in str(exc).lower() and cv_try < 2:
                    time.sleep(0.5)
                    continue
                raise
        assert created is not None
        vid = str(created.get("id") or "").strip()
        if not vid:
            raise RuntimeError(f"Vertex AI CreateVoice returned no voice ID for {spk_id}: {created}")
        usage = created.get("usage") or {}
        if log_cb:
            log_cb(
                f"[{spk_id}] Pre-created locked Vertex AI voice {vid} ({bcp47_lang}) "
                f"in {time.monotonic() - t_cv0:.1f}s."
            )
        return (
            spk_id,
            vid,
            int(usage.get("promptTokenCount", 0) or 0),
            int(usage.get("candidatesTokenCount", 0) or 0),
        )

    items = [(k.strip(), str(v or "").strip()) for k, v in speaker_casting.items() if k and k.strip()]
    locked: dict[str, str] = {}
    tot_pt = 0
    tot_ct = 0
    try:
        if len(items) > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(items)) as pool:
                for spk_id, vid, pt, ct in pool.map(_create_one, items):
                    locked[spk_id] = vid
                    tot_pt += pt
                    tot_ct += ct
        elif len(items) == 1:
            spk_id, vid, pt, ct = _create_one(items[0])
            locked[spk_id] = vid
            tot_pt += pt
            tot_ct += ct
    except Exception:
        if locked:
            delete_vertex_voices(list(locked.values()), settings=settings, log_cb=log_cb)
        raise

    est_usd = round((tot_pt * 0.50 + tot_ct * 10.0) / 1_000_000.0, 5)
    return locked, est_usd


def build_voice_design_prompt(
    accent: str,
    accent_style_prompt: str = "",
    casting_instruction: str = "",
) -> str:
    """Build the Vertex AI `VOICE_TYPE_PROMPTED` voice description for a speaker."""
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


def write_vertex_audio_payload(audio_bytes: bytes, mime_type: str, output_wav: Path) -> Path:
    """Write Vertex AI TTS audio bytes to a valid PCM16 WAV file (handles WAV or raw L16 PCM)."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    if audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        output_wav.write_bytes(audio_bytes)
        return output_wav

    # Fallback: raw linear PCM (`audio/L16;rate=24000`) -> wrap with standard RIFF WAV header
    sample_rate = 24000
    for token in (mime_type or "").split(";"):
        tok = token.strip().lower()
        if tok.startswith("rate="):
            try:
                sample_rate = int(tok.split("=", 1)[1])
            except ValueError:
                pass
    with wave.open(str(output_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio_bytes)
    return output_wav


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


_NO_COMMA_AFTER_WORDS: frozenset[str] = frozenset({
    "a", "an", "the", "of", "to", "in", "with", "for", "on", "at", "by", "from",
    "that", "which", "who", "and", "or", "but", "as", "into", "about", "our", "your", "their", "my", "his", "her",
    "de", "del", "el", "la", "los", "las", "un", "una", "unos", "unas", "que", "y", "o", "con", "en", "por", "para", "al",
    "le", "les", "du", "des", "un", "une", "et", "ou", "dans", "pour", "avec", "sur", "au", "aux", "qui",
})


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
            last_word = (prev_plain.split()[-1].strip(".,;:!?\"'”’()[]").lower()) if prev_plain.split() else ""
            # Real mid-sentence speaker pause (>= 0.55s) -> preserve as `<short pause>` inside one unbroken TTS take
            if gap >= 0.55 and not _ends_sentence(prev_txt):
                pieces[-1] = f"{prev_txt} <short pause>"
            # Brief breath (>= 0.28s) without punctuation -> add a light comma ONLY after content words (never "a," / "that,")
            elif (
                gap >= 0.28
                and prev_plain
                and prev_plain[-1] not in ",.;:!?—-"
                and last_word not in _NO_COMMA_AFTER_WORDS
            ):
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
    """Merge micro-split same-speaker clauses into natural breath/sentence-bounded TTS batches.

    Coalesces per speaker so an overlapping cross-speaker backchannel (e.g. "Yeah!" / "En el aire")
    never slices another speaker's continuous sentence in half, while still splitting cleanly on
    real pauses (>= `min_pause_s` at sentence boundaries), intervening full turns by another speaker,
    large energy jumps, or comfortable duration ceilings.
    """
    ordered = sorted(segments, key=lambda s: (s.start, s.end, s.index))
    if not ordered:
        return []

    by_speaker: dict[str, list[SpeechSegment]] = {}
    for seg in ordered:
        by_speaker.setdefault(seg.speaker_id, []).append(seg)

    def _has_intervening_full_turn(spk_id: str, gap_start: float, gap_end: float) -> bool:
        """True if another speaker completed a distinct non-overlapping turn inside [gap_start, gap_end]."""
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
                    # Never slice mid-sentence across moderate speaker pauses (<= 1.25s); bridge with <short pause>
                    should_merge = True
                elif gap < min_pause_s and merged_dur <= max_batch_s:
                    # Micro-gap (< 0.35s) within one continuous thought -> keep in one vocal take
                    should_merge = True

            if should_merge:
                cur_group.append(nxt)
            else:
                groups.append([nxt])
        all_groups.extend(groups)

    batches: list[TTSBatch] = []
    for grp in all_groups:
        # Dominant emotional direction = delivery_style of the longest styled segment in the batch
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
    tts_model: str = VERTEX_TTS_MODEL_DEFAULT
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


def _strip_scoped_tags_for_gemini_tts(text: str) -> str:
    """Unwrap Drama-3-only paired tags (`<whisper>`, `<emphasis>`) while keeping Gemini inline cues."""
    t = re.sub(r"</?(?:whisper|emphasis)>", "", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", t).strip()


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
    """Pick a clean, complete-sentence ~5-8s target-language anchor text for Setup B cloning.

    Avoids mid-word/mid-sentence slicing (which causes onset stutters) and ensures speakers with
    only short exclamations still get a rich >=55-char anchor for high-fidelity Fish Drama 3 cloning.
    """
    lang_key = (target_lang or "en").strip().lower().split("-")[0].split("_")[0]
    min_chars = 22 if lang_key in {"zh", "ja", "ko"} else 55
    ideal_chars = 48 if lang_key in {"zh", "ja", "ko"} else 125
    max_chars = 95 if lang_key in {"zh", "ja", "ko"} else 230

    cleaned: list[str] = []
    for b in spk_batches:
        txt = _clean_text_for_drama3(b.text)
        if txt:
            cleaned.append(txt)

    # 1. Prefer a single COMPLETE sentence/batch already in the sweet spot [min_chars, max_chars]
    #    (avoiding trailing mid-sentence fragments like "... where I'd say, well" which trigger slow hesitant pacing)
    in_band = [t for t in cleaned if min_chars <= len(t) <= max_chars]
    if in_band:
        complete_in_band = [t for t in in_band if _ends_sentence(t)]
        pool = complete_in_band if complete_in_band else in_band
        return min(pool, key=lambda t: abs(len(t) - ideal_chars))

    # 2. If a single batch is longer than max_chars, cleanly take its first 1-2 complete sentences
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
                # Single very long clause: trim at comma/space boundary cleanly
                cut = p[:max_chars]
                comma = max(cut.rfind(","), cut.rfind("，"), cut.rfind(" "))
                return (cut[:comma] if comma >= min_chars else cut).strip().rstrip(",") + "."
        if acc:
            return acc

    # 3. Combine short batches up to max_chars on clean sentence boundaries
    combined = ""
    for t in cleaned:
        t_term = t if t[-1] in ".!?。！？" else f"{t}."
        cand = f"{combined} {t_term}".strip() if combined else t_term
        if len(cand) <= max_chars:
            combined = cand
        if len(combined) >= min_chars:
            return combined

    # 4. Speaker only has tiny lines (<min_chars): append a neutral native anchor sentence
    pad_sent = _TARGET_LANG_ANCHOR_PAD.get(lang_key, _TARGET_LANG_ANCHOR_PAD["en"])
    if combined:
        return f"{combined} {pad_sent}".strip()
    return pad_sent


def run_voice_synthesis(
    segments: Sequence[SpeechSegment],
    bg_stem_wav: Path | None,
    job_dir: Path,
    *,
    source_lang: str = "",
    target_lang: str,
    accent: str,
    accent_style_prompt: str = "",
    speaker_casting: dict[str, str] | None = None,
    locked_voice_ids: dict[str, str] | None = None,
    cleanup_locked_voices: bool = True,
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
    source_vocal_rms_10hz_db: Sequence[float] | None = None,
    settings: Settings,
    log_cb: Callable[[str], None] | None = None,
) -> VoiceResult:
    """Synthesize every directed clause via Vertex AI `gemini-3.8-flash-lite-tts` & master audio."""
    project_id = settings.google_cloud_project.strip()
    if not project_id:
        raise RuntimeError(
            "GOOGLE_CLOUD_PROJECT must be set in backend/.env for Stage 3 Vertex AI Voice Synthesis."
        )

    voice_dir = job_dir / "voice"
    raw_dir = voice_dir / "raw_segments"
    trimmed_dir = voice_dir / "trimmed_segments"
    aligned_dir = voice_dir / "aligned_segments"
    raw_dir.mkdir(parents=True, exist_ok=True)
    trimmed_dir.mkdir(parents=True, exist_ok=True)
    aligned_dir.mkdir(parents=True, exist_ok=True)

    duration_s = max(0.5, float(total_duration_s))
    bcp47_lang = resolve_bcp47_language_code(target_lang, accent)
    casting_map = speaker_casting or {}
    locked_map = {k.strip(): v.strip() for k, v in (locked_voice_ids or {}).items() if k and v and v.strip()}
    profiles = build_speaker_profiles(segments, multi_speaker=multi_speaker)
    is_multi = multi_speaker or len(profiles) > 1

    token = resolve_gcp_access_token(settings.vertex_access_token)
    api_base = vertex_api_base(settings.vertex_location)
    voices_url = f"{api_base}/v1beta1/projects/{project_id}/locations/{settings.vertex_location}/voices"
    tts_model = settings.vertex_tts_model
    synth_url = (
        f"{api_base}/v1beta1/projects/{project_id}/locations/{settings.vertex_location}"
        f"/publishers/google/models/{tts_model}:generateContent"
    )

    active_voice_ids: dict[str, str] = {}
    ephemeral_voice_ids: dict[str, str] = {}
    reused_voice_ids: dict[str, str] = {}
    raw_segment_wavs: dict[int, Path] = {}
    trimmed_segment_wavs: dict[int, Path] = {}
    trimmed_durs: dict[int, float] = {}
    updated_segment_texts: dict[int, str] = {}
    feedback_stats: dict[str, object] = {
        "enabled": bool(enable_duration_feedback),
        "flagged_count": 0,
        "rewritten_count": 0,
        "accepted_count": 0,
        "feedback_cost_usd": 0.0,
        "details": [],
    }
    feedback_cost_usd = 0.0
    total_text_tokens = 0
    total_audio_tokens = 0
    run_tag = uuid.uuid4().hex[:8]
    voice_lock = threading.Lock()
    t_stage0 = time.monotonic()
    timings: dict[str, float] = {}
    cleanup_thread: threading.Thread | None = None
    cleanup_started = False

    def _run_voice_cleanup() -> None:
        to_delete: dict[str, str] = dict(ephemeral_voice_ids)
        if cleanup_locked_voices:
            to_delete.update(reused_voice_ids)
        if not to_delete:
            return

        def _delete_one_voice(item: tuple[str, str]) -> None:
            spk_id, voice_id = item
            try:
                vertex_http_json(
                    f"{voices_url}/{voice_id}",
                    method="DELETE",
                    payload=None,
                    access_token=token,
                    timeout_s=30.0,
                )
                if log_cb:
                    log_cb(f"[{spk_id}] Deleted Vertex AI voice {voice_id}.")
            except Exception as cleanup_exc:
                if log_cb:
                    log_cb(
                        f"[{spk_id}] Warning: failed to delete Vertex voice "
                        f"{voice_id}: {cleanup_exc}"
                    )

        if len(to_delete) > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(to_delete)) as dpool:
                list(dpool.map(_delete_one_voice, to_delete.items()))
        else:
            for item in to_delete.items():
                _delete_one_voice(item)

    def _create_one_voice(item: tuple[str, object]) -> tuple[str, str, int, int]:
        spk_id, profile = item
        hydrogen_cast = (
            casting_map.get(spk_id)
            or casting_map.get(profile.speaker_slot)
            or casting_map.get(profile.speaker_slot.upper())
            or ""
        )
        voice_prompt = build_voice_design_prompt(
            accent=accent,
            accent_style_prompt=accent_style_prompt,
            casting_instruction=hydrogen_cast,
        )
        if log_cb:
            log_cb(
                f"[{spk_id}/{profile.speaker_slot}] Creating Vertex AI prompted voice "
                f"({bcp47_lang})..."
            )
        fallback_prompt = build_voice_design_prompt(
            accent=accent,
            accent_style_prompt="",
            casting_instruction="",
        )
        created = None
        last_cv_err: Exception | None = None
        for cv_try in range(3):
            prompt_try = voice_prompt if cv_try < 2 else fallback_prompt
            try:
                created = vertex_http_json(
                    voices_url,
                    method="POST",
                    payload={
                        "store": True,
                        "voice": {
                            "type": "VOICE_TYPE_PROMPTED",
                            "displayName": f"dubsync-tmp-{run_tag}-{_safe_speaker_key(spk_id).lower()}-{cv_try}",
                            "languageCode": bcp47_lang,
                            "prompted": {"input": prompt_try},
                        },
                    },
                    access_token=token,
                    timeout_s=90.0,
                )
                break
            except RuntimeError as exc:
                last_cv_err = exc
                err_low = str(exc).lower()
                is_transient_cv = (
                    "voice generation did not complete" in err_low
                    or "vertex ai error (500)" in err_low
                    or "internal error" in err_low
                )
                if is_transient_cv and cv_try < 2:
                    if log_cb:
                        log_cb(f"[{spk_id}] Vertex CreateVoice retry {cv_try + 1}/2 after transient voice error...")
                    time.sleep(0.5)
                    continue
                raise
        if created is None:
            assert last_cv_err is not None
            raise last_cv_err
        voice_id = str(created.get("id") or "").strip()
        if not voice_id:
            raise RuntimeError(f"Vertex AI CreateVoice returned no voice ID: {created}")
        usage = created.get("usage") or {}
        return (
            spk_id,
            voice_id,
            int(usage.get("promptTokenCount", 0) or 0),
            int(usage.get("candidatesTokenCount", 0) or 0),
        )

    try:
        # 1. Reuse auditioned `locked_voice_ids` where present; create remaining speakers in parallel
        active_profiles = [
            (spk_id, profile)
            for spk_id, profile in profiles.items()
            if any(seg.speaker_id == spk_id for seg in segments)
        ]
        to_create: list[tuple[str, object]] = []
        for spk_id, profile in active_profiles:
            locked_vid = locked_map.get(spk_id)
            if locked_vid:
                active_voice_ids[spk_id] = locked_vid
                reused_voice_ids[spk_id] = locked_vid
                if log_cb:
                    log_cb(f"[{spk_id}/{profile.speaker_slot}] Using locked audition voice {locked_vid}.")
            else:
                to_create.append((spk_id, profile))

        t_cv0 = time.monotonic()
        if len(to_create) > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(to_create)) as vpool:
                for spk_id, voice_id, pt, ct in vpool.map(_create_one_voice, to_create):
                    active_voice_ids[spk_id] = voice_id
                    ephemeral_voice_ids[spk_id] = voice_id
                    total_text_tokens += pt
                    total_audio_tokens += ct
        elif len(to_create) == 1:
            spk_id, voice_id, pt, ct = _create_one_voice(to_create[0])
            active_voice_ids[spk_id] = voice_id
            ephemeral_voice_ids[spk_id] = voice_id
            total_text_tokens += pt
            total_audio_tokens += ct
        timings["create_voices_s"] = round(time.monotonic() - t_cv0, 2)

        def _ensure_fallback_voice(spk_id: str, failed_vid: str) -> tuple[str, int, int]:
            with voice_lock:
                cur = active_voice_ids.get(spk_id, "")
                if cur and cur != failed_vid:
                    return cur, 0, 0
                profile = profiles[spk_id]
                if log_cb:
                    log_cb(
                        f"[{spk_id}] Audition voice {failed_vid} unavailable/expired — "
                        "creating fresh Vertex AI voice..."
                    )
                _, new_vid, pt, ct = _create_one_voice((spk_id, profile))
                active_voice_ids[spk_id] = new_vid
                ephemeral_voice_ids[spk_id] = new_vid
                reused_voice_ids.pop(spk_id, None)
                return new_vid, pt, ct

        # 2. Coalesce micro-split same-speaker clauses into natural breath/sentence-bounded TTS batches
        tts_batches = coalesce_tts_batches(segments)
        if log_cb and len(tts_batches) < len(segments):
            log_cb(
                f"Coalesced {len(segments)} raw clauses -> {len(tts_batches)} natural vocal batches "
                "(eliminating mid-sentence & micro-gap voice splices)."
            )

        # Synthesize every batch in parallel with Lever A (`speechMetadata.style`), Lever B (inline tags),
        # runaway-hallucination duration guard, and expired-audition-voice fallback
        def _synth_one(batch: TTSBatch, suffix: str = "") -> tuple[int, Path, int, int]:
            text_to_speak = _strip_scoped_tags_for_gemini_tts(batch.text.strip())
            style_cue = batch.delivery_style.strip()
            voice_id = active_voice_ids.get(batch.speaker_id)
            if not voice_id:
                raise RuntimeError(f"No Vertex AI voice available for speaker '{batch.speaker_id}'.")

            target_dur = max(0.25, batch.duration)
            runaway_limit_s = max(target_dur * 2.4, target_dur + 5.0)
            raw_wav = raw_dir / f"seg_{batch.index:04d}{suffix}.wav"
            best_wav_bytes: bytes | None = None
            best_dur = float("inf")
            seg_pt = 0
            seg_ct = 0

            for attempt in range(3):
                prompt_text = text_to_speak
                if attempt > 0 and prompt_text and prompt_text[-1] not in ".!?":
                    prompt_text = f"{prompt_text}."
                part: dict[str, object] = {"text": prompt_text}
                if style_cue:
                    part["speechMetadata"] = {"style": style_cue}

                cur_vid = active_voice_ids.get(batch.speaker_id, voice_id)
                try:
                    res = vertex_http_json(
                        synth_url,
                        method="POST",
                        payload={
                            "contents": [{"role": "user", "parts": [part]}],
                            "generationConfig": {
                                "responseModalities": ["AUDIO"],
                                "speechConfig": {
                                    "languageCode": bcp47_lang,
                                    "voiceConfig": {"voice": cur_vid},
                                },
                            },
                        },
                        access_token=token,
                        timeout_s=90.0,
                    )
                except RuntimeError as synth_exc:
                    err_str = str(synth_exc).lower()
                    if cur_vid in reused_voice_ids.values() and (
                        "404" in err_str or "not found" in err_str or "400" in err_str
                    ):
                        new_vid, fpt, fct = _ensure_fallback_voice(batch.speaker_id, cur_vid)
                        seg_pt += fpt
                        seg_ct += fct
                        res = vertex_http_json(
                            synth_url,
                            method="POST",
                            payload={
                                "contents": [{"role": "user", "parts": [part]}],
                                "generationConfig": {
                                    "responseModalities": ["AUDIO"],
                                    "speechConfig": {
                                        "languageCode": bcp47_lang,
                                        "voiceConfig": {"voice": new_vid},
                                    },
                                },
                            },
                            access_token=token,
                            timeout_s=90.0,
                        )
                    else:
                        raise

                parts = res.get("candidates", [{}])[0].get("content", {}).get("parts", [])
                inline = next((p.get("inlineData") for p in parts if "inlineData" in p), None)
                if not inline or not inline.get("data"):
                    raise RuntimeError(
                        f"Vertex AI {tts_model} returned no audio inlineData for batch #{batch.index}."
                    )

                u = res.get("usageMetadata") or {}
                seg_pt += int(u.get("promptTokenCount", 0) or 0)
                seg_ct += int(u.get("candidatesTokenCount", 0) or 0)

                tmp_wav = raw_wav if attempt == 0 else raw_dir / f"seg_{batch.index:04d}{suffix}_try{attempt}.wav"
                write_vertex_audio_payload(
                    base64.b64decode(inline["data"]),
                    str(inline.get("mimeType") or "audio/wav"),
                    tmp_wav,
                )
                cand_dur = fast_wav_duration(tmp_wav)
                if cand_dur is None:
                    cand_dur = target_dur
                if cand_dur < best_dur:
                    best_dur = cand_dur
                    best_wav_bytes = tmp_wav.read_bytes()
                if tmp_wav != raw_wav:
                    tmp_wav.unlink(missing_ok=True)

                if cand_dur <= runaway_limit_s:
                    break
                if log_cb:
                    log_cb(
                        f"Batch #{batch.index} runaway TTS ({cand_dur:.1f}s vs target {target_dur:.2f}s, "
                        f"limit {runaway_limit_s:.1f}s) — retrying (attempt {attempt + 1}/3)..."
                    )

            if best_wav_bytes is not None:
                raw_wav.write_bytes(best_wav_bytes)
            return batch.index, raw_wav, seg_pt, seg_ct

        t_p1_tts0 = time.monotonic()
        ordered_segments = sorted(segments, key=lambda s: (s.start, s.end, s.index))
        use_setup_b = hybrid_anchor_builder is not None and hybrid_batch_synthesizer is not None
        hybrid_anchors: dict[str, tuple[bytes, str]] = {}
        hybrid_anchor_stats: dict[str, object] = {}
        drama3_p1_stats: dict[str, object] = {}
        drama3_p2_stats: dict[str, object] = {}

        if use_setup_b:
            assert hybrid_anchor_builder is not None and hybrid_batch_synthesizer is not None
            batches_by_spk: dict[str, list[TTSBatch]] = {}
            for b in tts_batches:
                batches_by_spk.setdefault(b.speaker_id, []).append(b)

            # Setup B Step 1: Synthesize ONLY 1 clean target-language anchor per speaker via Gemini Native TTS
            # Compute each speaker's natural target speaking rate from their actual source speech pace so a
            # brisk podcaster never gets poisoned by an artificially slow 'gravitas' reference anchor.
            tgt_base_rate = get_speech_pace(target_lang).units_per_s
            src_lang_eff = (source_lang or "").strip().lower()
            src_base_rate = get_speech_pace(src_lang_eff).units_per_s if src_lang_eff else 0.0
            target_anchor_rate_by_spk: dict[str, float] = {}
            for spk_id, spk_bs in batches_by_spk.items():
                pace_mult = 1.05  # slightly crisp conversational baseline for natural dubbing
                if src_base_rate > 0.5:
                    src_u = 0.0
                    src_d = 0.0
                    for b in spk_bs:
                        for s in b.segments:
                            if s.duration >= 0.40 and (s.text or "").strip():
                                src_u += estimate_speech_units(s.text, src_lang_eff)
                                src_d += float(s.duration)
                    if src_d >= 2.0 and src_u >= 5.0:
                        measured_src_rate = src_u / src_d
                        pace_mult = max(0.95, min(1.25, measured_src_rate / src_base_rate))
                target_anchor_rate_by_spk[spk_id] = round(tgt_base_rate * pace_mult, 2)

            anchor_dir = voice_dir / "anchors"
            anchor_dir.mkdir(parents=True, exist_ok=True)
            anchor_batches: list[TTSBatch] = []
            for a_idx, (spk_id, spk_bs) in enumerate(sorted(batches_by_spk.items())):
                anchor_txt = select_speaker_anchor_text(spk_bs, target_lang)
                first_b = spk_bs[0]
                t_rate = target_anchor_rate_by_spk.get(spk_id, tgt_base_rate)
                # Keep the reference anchor crisp & well-paced so Drama 3 clones natural tempo (never slow narration)
                anchor_style = (
                    "Brisk, energetic natural conversational pace, crisp articulation, no slow drags or long pauses"
                    if t_rate >= tgt_base_rate * 1.05
                    else "Natural, steady conversational pace, crisp articulation, no slow drags or long pauses"
                )
                anchor_batches.append(
                    TTSBatch(
                        index=9000 + a_idx,
                        speaker_id=spk_id,
                        speaker_slot=first_b.speaker_slot,
                        start=0.0,
                        end=max(3.0, min(9.0, estimate_speech_units(anchor_txt, target_lang) / max(1.0, t_rate))),
                        text=anchor_txt,
                        delivery_style=anchor_style,
                        energy_offset_db=0.0,
                        segments=first_b.segments[:1],
                    )
                )

            def _finalize_anchor(ab: TTSBatch, r_wav: Path) -> Path:
                t_anc = anchor_dir / f"native_anchor_{_safe_speaker_key(ab.speaker_id)}.wav"
                trim_tts_silence(r_wav, t_anc, ffmpeg_bin=settings.ffmpeg_bin)
                t_rate = target_anchor_rate_by_spk.get(ab.speaker_id, tgt_base_rate)
                anc_units = estimate_speech_units(ab.text, target_lang)
                d0, d1, applied_at = calibrate_anchor_pace(
                    t_anc,
                    speech_units=anc_units,
                    target_units_per_s=t_rate,
                    ffmpeg_bin=settings.ffmpeg_bin,
                    ffprobe_bin=settings.ffprobe_bin,
                )
                if log_cb and (abs(d1 - d0) >= 0.08 or abs(applied_at - 1.0) >= 0.03):
                    log_cb(
                        f"[{ab.speaker_id}] Calibrated anchor pace: {d0:.2f}s -> {d1:.2f}s "
                        f"(atempo={applied_at:.2f}x, target={t_rate:.2f} units/s)"
                    )
                return t_anc

            t_anc_tts0 = time.monotonic()
            native_anchors: dict[str, tuple[Path, str]] = {}
            if len(anchor_batches) > 1:
                with concurrent.futures.ThreadPoolExecutor(max_workers=len(anchor_batches)) as apool:
                    for b_idx, r_wav, pt, ct in apool.map(lambda ab: _synth_one(ab, "_anchor"), anchor_batches):
                        ab = next(x for x in anchor_batches if x.index == b_idx)
                        t_anc = _finalize_anchor(ab, r_wav)
                        native_anchors[ab.speaker_id] = (t_anc, ab.text)
                        total_text_tokens += pt
                        total_audio_tokens += ct
            elif len(anchor_batches) == 1:
                ab = anchor_batches[0]
                _, r_wav, pt, ct = _synth_one(ab, "_anchor")
                t_anc = _finalize_anchor(ab, r_wav)
                native_anchors[ab.speaker_id] = (t_anc, ab.text)
                total_text_tokens += pt
                total_audio_tokens += ct
            timings["anchor_tts_s"] = round(time.monotonic() - t_anc_tts0, 2)

            # Setup B Step 2: OpenVoice v2 (MIT) timbre adaptation on the 1-per-speaker target-language anchors
            t_anc_vc0 = time.monotonic()
            hybrid_anchors, hybrid_anchor_stats = hybrid_anchor_builder(native_anchors, ordered_segments)
            timings["anchor_ov2_s"] = round(time.monotonic() - t_anc_vc0, 2)

            # Setup B Step 3: Fish Audio Drama 3 synthesizes all batches for anchored speakers (target -> target!)
            drama3_batches = [b for b in tts_batches if b.speaker_id in hybrid_anchors]
            fallback_batches = [b for b in tts_batches if b.speaker_id not in hybrid_anchors]

            if drama3_batches:
                d3_wavs, drama3_p1_stats = hybrid_batch_synthesizer(hybrid_anchors, drama3_batches, "")
                raw_segment_wavs.update(d3_wavs)
            if fallback_batches:
                fb_workers = min(20, max(1, len(fallback_batches)))
                with concurrent.futures.ThreadPoolExecutor(max_workers=fb_workers) as fbpool:
                    for batch_idx, raw_wav, pt, ct in fbpool.map(_synth_one, fallback_batches):
                        raw_segment_wavs[batch_idx] = raw_wav
                        total_text_tokens += pt
                        total_audio_tokens += ct
        else:
            max_workers = min(20, max(1, len(tts_batches)))
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
                for batch_idx, raw_wav, pt, ct in pool.map(_synth_one, tts_batches):
                    raw_segment_wavs[batch_idx] = raw_wav
                    total_text_tokens += pt
                    total_audio_tokens += ct
        timings["pass1_tts_s"] = round(time.monotonic() - t_p1_tts0, 2)

        # 2b. Fast parallel silence trim + duration audit -> Closed-Loop Hydrogen feedback for out-of-band batches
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

        if enable_duration_feedback and not settings.mock_pipeline:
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

            flagged: list[dict] = []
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
                    rewrites, fb_usd, _ = rewrite_mismatched_batches_with_hydrogen(
                        flagged,
                        target_lang=target_lang,
                        accent=accent,
                        accent_style_prompt=accent_style_prompt,
                        settings=settings,
                        log_cb=log_cb,
                    )
                    feedback_cost_usd = fb_usd
                    feedback_stats["feedback_cost_usd"] = fb_usd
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
                    v2_raws: dict[int, Path] = {}
                    d3_cands = [cand_b for _, cand_b, _ in candidates if use_setup_b and cand_b.speaker_id in hybrid_anchors]
                    gem_cands = [(pos, cand_b, old_d) for pos, cand_b, old_d in candidates if not (use_setup_b and cand_b.speaker_id in hybrid_anchors)]
                    if d3_cands and hybrid_batch_synthesizer is not None:
                        d3_v2_wavs, drama3_p2_stats = hybrid_batch_synthesizer(hybrid_anchors, d3_cands, "_v2")
                        v2_raws.update(d3_v2_wavs)
                    if gem_cands:
                        with concurrent.futures.ThreadPoolExecutor(max_workers=min(20, len(gem_cands))) as rpool:
                            futs = {rpool.submit(_synth_one, cand_b, "_v2"): (pos, cand_b, old_d) for pos, cand_b, old_d in gem_cands}
                            for fut in concurrent.futures.as_completed(futs):
                                b_idx, v2_wav, pt, ct = fut.result()
                                v2_raws[b_idx] = v2_wav
                                total_text_tokens += pt
                                total_audio_tokens += ct

                    v2_trim_items = [(cand_b.index, v2_raws[cand_b.index], "_v2") for _, cand_b, _ in candidates]
                    v2_trimmed: dict[int, tuple[Path, float]] = {}
                    with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, len(v2_trim_items))) as vtpool:
                        for b_idx, t_wav, d in vtpool.map(_trim_measure, v2_trim_items):
                            v2_trimmed[b_idx] = (t_wav, d)
                    timings["pass2_tts_trim_s"] = round(time.monotonic() - t_p2_0, 2)

                    accepted = 0
                    details: list[dict] = []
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
                        else:
                            if log_cb:
                                log_cb(
                                    f"Closed-loop PASS-2 kept Pass-1 for Batch #{cand_b.index}: "
                                    f"pass1={old_d:.2f}s vs pass2={new_d:.2f}s (target {target_s:.2f}s)"
                                )
                    feedback_stats["accepted_count"] = accepted
                    feedback_stats["details"] = details
        # Start voice cleanup asynchronously now that all TTS synthesis is done,
        # so DELETE roundtrips overlap with local audio fit + mixing (joined in finally below).
        cleanup_started = True
        cleanup_thread = threading.Thread(target=_run_voice_cleanup, name="dubsync-voice-cleanup", daemon=True)
        cleanup_thread.start()

        # 3. Trim silence, apply bounded atempo, enforce strict non-overlap slot caps in parallel per batch
        t_fit0 = time.monotonic()

        def _compute_hard_end(pos: int, start_s: float) -> float:
            batch = tts_batches[pos]
            hard_end = duration_s
            if pos + 1 < len(tts_batches):
                nxt = tts_batches[pos + 1]
                # Always prevent same-speaker overlap; also prevent accidental cross-speaker bleed when
                # turns were sequential (nxt.start >= batch.end - 0.05). True banter overlaps
                # (nxt.start < batch.end - 0.05) play simultaneously while staying bounded before this
                # speaker's own next turn.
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

        # First pass: parallelize FFmpeg pause squeeze + atempo across 16 CPU threads (reusing trimmed WAVs)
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

            # Rare case: previous same-speaker batch pushed placed_start_s slightly forward
            # so the pre-fitted WAV now exceeds max_allowed_end; re-fit tightly to the remaining slot.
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

            # Proportionally map each constituent sub-segment onto [placed_start_s, placed_end_s] for exact subtitles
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

        # 3.5 Voice Cloning Stats (Setup B: OpenVoice v2 Anchor -> Fish Audio Drama 3) or Direct OpenVoice v2 VC
        voice_cloning_stats: dict[str, object] = {}
        if use_setup_b:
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
        elif voice_converter is not None and aligned_clips:
            t_vc0 = time.monotonic()
            aligned_clips, voice_cloning_stats = voice_converter(aligned_clips, ordered_segments)
            timings["voice_clone_s"] = round(time.monotonic() - t_vc0, 2)

        # 4 & 5. Run per-speaker dry vocal track isolation AND master broadcast mix IN PARALLEL!
        # Resolve deferred bg_stem_wav only right here so TTS + feedback never block on Stage 1 stems!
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
    finally:
        # Guaranteed parallel cleanup of temporary voices (plus reused audition voices when finishing Stage 3)
        t_cl0 = time.monotonic()
        if cleanup_started and cleanup_thread is not None:
            cleanup_thread.join(timeout=35.0)
        else:
            _run_voice_cleanup()
        timings["cleanup_wait_s"] = round(time.monotonic() - t_cl0, 2)

    if not speaker_dry_tracks_by_id:
        for spk_id in profiles:
            speaker_dry_tracks_by_id[spk_id] = dubbed_vocals_dry_wav

    timings["total_s"] = round(time.monotonic() - t_stage0, 2)
    est_usd = round((total_text_tokens * 0.50 + total_audio_tokens * 10.0) / 1_000_000.0 + feedback_cost_usd, 5)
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
        tts_model=tts_model,
        estimated_cost_usd=est_usd,
    )


def _safe_speaker_key(speaker_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", (speaker_id or "SPEAKER_00").strip()).strip("_")
    return cleaned or "SPEAKER_00"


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


def _write_mock_preview_wav(out_wav: Path, *, freq_hz: int = 440, duration_s: float = 2.0, ffmpeg_bin: str = "ffmpeg") -> float:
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
    persist_voices: bool = True,
    settings: Settings,
    log_cb: Callable[[str], None] | None = None,
) -> tuple[list[VoicePreviewRecord], list[tuple[str, Path]], float]:
    """Generate short playable audition WAVs per speaker (0 MB GPU VRAM, ~4-6s on Vertex AI).

    When `persist_voices=True` (default), keeps the created Vertex AI `VOICE_TYPE_PROMPTED`
    resource alive and records its `voice_id` on `VoicePreviewRecord` so Stage 3 renders with
    the exact auditioned voice. Caller is responsible for cleaning up superseded or finished IDs.

    Returns (voice_preview_records, [(artifact_name, local_path), ...], estimated_cost_usd).
    """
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

    bcp47_lang = resolve_bcp47_language_code(target_lang, accent)
    previews: list[VoicePreviewRecord] = []
    artifacts_out: list[tuple[str, Path]] = []

    if settings.mock_pipeline:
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

    project_id = settings.google_cloud_project.strip()
    if not project_id:
        raise RuntimeError("GOOGLE_CLOUD_PROJECT must be set to generate Vertex AI voice previews.")

    token = resolve_gcp_access_token(settings.vertex_access_token)
    api_base = vertex_api_base(settings.vertex_location)
    voices_url = f"{api_base}/v1beta1/projects/{project_id}/locations/{settings.vertex_location}/voices"
    tts_model = settings.vertex_tts_model
    synth_url = (
        f"{api_base}/v1beta1/projects/{project_id}/locations/{settings.vertex_location}"
        f"/publishers/google/models/{tts_model}:generateContent"
    )
    run_tag = uuid.uuid4().hex[:8]
    created_voice_ids: dict[str, str] = {}
    created_lock = threading.Lock()
    total_text_tokens = 0
    total_audio_tokens = 0
    succeeded = False

    def _audition_one(item: tuple[str, object]) -> tuple[VoicePreviewRecord, tuple[str, Path], int, int]:
        spk_id, profile = item
        spk_segments = [s for s in segments if s.speaker_id == spk_id]
        sample_text = (custom_sample_text or "").strip() or _pick_preview_sample_text(spk_segments, accent)
        preview_style = next((s.delivery_style.strip() for s in spk_segments if s.delivery_style.strip()), "")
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
        if log_cb:
            log_cb(f"[{spk_id}] Generating voice audition preview ({bcp47_lang})...")

        fallback_prompt = build_voice_design_prompt(accent=accent, accent_style_prompt="", casting_instruction="")
        created = None
        for cv_try in range(3):
            prompt_try = voice_prompt if cv_try < 2 else fallback_prompt
            try:
                created = vertex_http_json(
                    voices_url,
                    method="POST",
                    payload={
                        "store": True,
                        "voice": {
                            "type": "VOICE_TYPE_PROMPTED",
                            "displayName": f"dubsync-aud-{run_tag}-{_safe_speaker_key(spk_id).lower()}-{cv_try}",
                            "languageCode": bcp47_lang,
                            "prompted": {"input": prompt_try},
                        },
                    },
                    access_token=token,
                    timeout_s=90.0,
                )
                break
            except RuntimeError as exc:
                if "voice generation did not complete" in str(exc).lower() and cv_try < 2:
                    time.sleep(0.5)
                    continue
                raise
        assert created is not None
        voice_id = str(created.get("id") or "").strip()
        if not voice_id:
            raise RuntimeError(f"Vertex AI CreateVoice returned no voice ID for preview: {created}")
        with created_lock:
            created_voice_ids[spk_id] = voice_id
        usage = created.get("usage") or {}
        pt = int(usage.get("promptTokenCount", 0) or 0)
        ct = int(usage.get("candidatesTokenCount", 0) or 0)

        part: dict[str, object] = {"text": sample_text}
        if preview_style:
            part["speechMetadata"] = {"style": preview_style}
        res = vertex_http_json(
            synth_url,
            method="POST",
            payload={
                "contents": [{"role": "user", "parts": [part]}],
                "generationConfig": {
                    "responseModalities": ["AUDIO"],
                    "speechConfig": {
                        "languageCode": bcp47_lang,
                        "voiceConfig": {"voice": voice_id},
                    },
                },
            },
            access_token=token,
            timeout_s=90.0,
        )
        parts = res.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        inline = next((p.get("inlineData") for p in parts if "inlineData" in p), None)
        if not inline or not inline.get("data"):
            raise RuntimeError(f"Vertex AI {tts_model} returned no audio for {spk_id} preview.")

        artifact_name = f"voice_preview_{_safe_speaker_key(spk_id)}.wav"
        out_wav = job_dir / artifact_name
        write_vertex_audio_payload(
            base64.b64decode(inline["data"]),
            str(inline.get("mimeType") or "audio/wav"),
            out_wav,
        )
        u = res.get("usageMetadata") or {}
        pt += int(u.get("promptTokenCount", 0) or 0)
        ct += int(u.get("candidatesTokenCount", 0) or 0)

        dur_s = fast_wav_duration(out_wav) or 0.0
        if dur_s <= 0.0:
            try:
                dur_s = probe_media_duration(out_wav, ffprobe_bin=settings.ffprobe_bin)
            except Exception:
                pass

        rec = VoicePreviewRecord(
            speaker_id=spk_id,
            speaker_slot=profile.speaker_slot,
            artifact_name=artifact_name,
            voice_id=voice_id if persist_voices else "",
            sample_text=sample_text,
            casting_prompt=cast_str or voice_prompt,
            duration_s=round(dur_s, 2),
            updated_at=datetime.now(timezone.utc),
        )
        if log_cb:
            lock_note = f" (locked voice_id={voice_id})" if persist_voices else ""
            log_cb(f"[{spk_id}] Voice audition ready: {artifact_name} ({dur_s:.2f}s){lock_note}")
        return rec, (artifact_name, out_wav), pt, ct

    try:
        if len(target_speakers) > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(target_speakers)) as apool:
                rows = list(apool.map(_audition_one, target_speakers))
        else:
            rows = [_audition_one(target_speakers[0])]
        for rec, art, pt, ct in rows:
            previews.append(rec)
            artifacts_out.append(art)
            total_text_tokens += pt
            total_audio_tokens += ct
        succeeded = True
    finally:
        # Delete created preview voices in parallel only if persistence was disabled OR preview generation aborted
        if (not persist_voices or not succeeded) and created_voice_ids:
            delete_vertex_voices(list(created_voice_ids.values()), settings=settings, log_cb=log_cb)

    est_usd = round((total_text_tokens * 0.50 + total_audio_tokens * 10.0) / 1_000_000.0, 5)
    return previews, artifacts_out, est_usd
