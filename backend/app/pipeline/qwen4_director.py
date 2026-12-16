"""Open-Weight Stage 2 Multimodal Director, Stage 3 Script Doctor & Stage 4 Vision Router.

Powered by `Qwen/Qwen4-35B-A3B-FP8` (Apache 2.0 via Modal `Qwen4DirectorWorker` or any
OpenAI-compatible vLLM endpoint via `QWEN4_BASE_URL`) paired with:
  - Stage 1 clean-vocal `Whisper-large-v3-turbo` word timestamps + audio-visual `Light-ASD`/`OC-SORT`
    + `SpeechBrain ECAPA` speaker diarization + CPU acoustic prosody
  - Zero-dependency MIT `syllables.py` deterministic verify-and-repair loop (batched <= 3 clauses
    per parallel repair call at `max_tokens=12288` so reasoning never truncates)
  - Zero Google Cloud / Vertex AI credentials required.
"""

from __future__ import annotations

import base64
import concurrent.futures
import json
import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import httpx

from app.config import Settings
from app.schemas import SegmentOverride, SpeechSegment
from app.pipeline import syllables as syl_mod

LogCallback = Callable[[str], None]
ChatCompletionFn = Callable[..., dict[str, Any]]

_THINK_BLOCK_RE = re.compile(r"<(?:think|thought)>.*?</(?:think|thought)>", re.DOTALL | re.IGNORECASE)
_SQUARE_TAG_RE = re.compile(r"\[[^\[\]]{1,60}\]")
_ANGLE_TAG_RE = re.compile(r"<([^<>]{1,32})>")
_MULTI_SPACE_RE = re.compile(r"\s+")
ALLOWED_VOCAL_TAGS: tuple[str, ...] = ("laugh", "chuckle", "sigh", "gasp", "breath", "short pause")
ALLOWED_SCOPED_TAGS: tuple[str, ...] = ("whisper", "emphasis")
_ALLOWED_VOCAL_TAGS = frozenset(ALLOWED_VOCAL_TAGS)
_ALLOWED_SCOPED_TAGS = frozenset(ALLOWED_SCOPED_TAGS)
_LANG_NAMES: dict[str, str] = {
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Chinese (Mandarin)",
}
DEFAULT_QWEN4_MODEL = "Qwen/Qwen4-35B-A3B-FP8"


@dataclass(frozen=True)
class SpeechPace:
    """Calibrated target-language speaking rate (units per second) for Stage 2 & Stage 3 budgets."""

    unit: str
    units_per_s: float


def get_speech_pace(target_lang: str) -> SpeechPace:
    lang = (target_lang or "").strip().lower().split("-")[0].split("_")[0]
    rate = float(syl_mod.SPEAKING_RATES.get(lang, syl_mod._DEFAULT_RATE))
    unit = "morae" if lang == "ja" else ("characters" if lang in ("zh", "ko") else "syllables")
    return SpeechPace(unit=unit, units_per_s=rate)


def estimate_speech_units(text: str, target_lang: str) -> float:
    """Deterministic MIT spoken-syllable/mora estimator (includes internal pauses & vocal tags)."""
    return max(1.0, round(float(syl_mod.count_dubbing_units(text or "", target_lang)["total_units"]), 1))


@dataclass(frozen=True)
class DirectorResult:
    """Unified output of Stage 2 Open-Weight Qwen4-35B-A3B Director."""

    segments: list[SpeechSegment]
    speaker_casting: dict[str, str] = field(default_factory=dict)
    speaker_layout: dict[str, float] = field(default_factory=dict)
    speaker_visuals: dict[str, str] = field(default_factory=dict)
    speaker_voice_refs: dict[str, list[float]] = field(default_factory=dict)
    model_id: str = DEFAULT_QWEN4_MODEL
    usage: dict[str, int] = field(default_factory=dict)
    estimated_cost_usd: float = 0.0
    plan_json_path: Path | None = None


def sanitize_translated_text_tags(text: str) -> str:
    """Keep valid vocal tags and balanced `<whisper>`/`<emphasis>` pairs; strip unknown/leaked tags."""
    cleaned = _SQUARE_TAG_RE.sub("", text or "")

    def _keep_or_drop(m: re.Match[str]) -> str:
        inner = _MULTI_SPACE_RE.sub(" ", m.group(1)).strip().lower()
        base = inner[1:].strip() if inner.startswith("/") else inner
        if inner in _ALLOWED_VOCAL_TAGS:
            return f"<{inner}>"
        if base in _ALLOWED_SCOPED_TAGS:
            return f"</{base}>" if inner.startswith("/") else f"<{base}>"
        return " "

    cleaned = _ANGLE_TAG_RE.sub(_keep_or_drop, cleaned)
    for tag in _ALLOWED_SCOPED_TAGS:
        opens = len(re.findall(rf"<{tag}>", cleaned))
        closes = len(re.findall(rf"</{tag}>", cleaned))
        if opens != closes:
            cleaned = re.sub(rf"</?{tag}>", "", cleaned)
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


sanitize_vocal_tags = sanitize_translated_text_tags


def strip_vocal_tags(text: str) -> str:
    """Remove all `<...>` inline vocal/scoped tags for clean subtitle/caption display."""
    cleaned = _ANGLE_TAG_RE.sub(" ", text or "")
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"([¡¿])\s+", r"\1", cleaned)
    return cleaned.strip()


def apply_segments_override(overrides: Sequence[SegmentOverride]) -> list[SpeechSegment]:
    """Convert human-in-the-loop JSON segment overrides into SpeechSegment records."""
    return [
        SpeechSegment(
            index=idx,
            start=round(item.start, 3),
            end=round(item.end, 3),
            text=(item.source_text or strip_vocal_tags(item.text) or item.text).strip(),
            speaker_id=item.speaker_id,
            speaker_slot=item.speaker_slot,
            speaker_x=item.speaker_x,
            translated_text=sanitize_vocal_tags(item.text.strip()),
            delivery_style=item.delivery_style.strip(),
            energy_offset_db=round(max(-2.0, min(2.0, float(item.energy_offset_db))), 2),
        )
        for idx, item in enumerate(overrides)
    ]


def _extract_json_payload(raw_content: str) -> tuple[Any, bool, str]:
    cleaned = _THINK_BLOCK_RE.sub("", raw_content or "").strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        return json.loads(cleaned), True, ""
    except Exception as e1:
        obj = re.search(r"(\{.*\})", cleaned, re.DOTALL)
        if obj:
            try:
                return json.loads(obj.group(1)), False, f"regex_extract: {e1}"
            except Exception as e2:
                return None, False, f"decode_fail: {e2}"
        return None, False, f"decode_fail: {e1}"


def make_openai_vllm_chat_fn(
    base_url: str,
    *,
    model: str = DEFAULT_QWEN4_MODEL,
    api_key: str = "EMPTY",
    timeout_s: float = 300.0,
) -> ChatCompletionFn:
    """Create a `ChatCompletionFn` talking to any external OpenAI-compatible vLLM endpoint."""
    url = f"{base_url.rstrip('/')}/chat/completions"

    def _call(
        messages: list[dict[str, Any]],
        *,
        reasoning_effort: str = "low",
        max_tokens: int = 16384,
        temperature: float | None = None,
        top_p: float | None = None,
    ) -> dict[str, Any]:
        is_thinking = reasoning_effort != "off"
        eff_temp = (0.6 if is_thinking else 0.25) if temperature is None else float(temperature)
        eff_top_p = (0.95 if is_thinking else 0.80) if top_p is None else float(top_p)
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": eff_temp,
            "top_p": eff_top_p,
            "top_k": 20,
            "chat_template_kwargs": {
                "reasoning_effort": reasoning_effort,
                "enable_thinking": is_thinking,
            },
        }
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        t0 = time.monotonic()
        with httpx.Client(timeout=timeout_s) as client:
            resp = client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        wall_s = round(time.monotonic() - t0, 2)
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        usage = data.get("usage") or {}
        return {
            "content": str(msg.get("content") or ""),
            "reasoning": str(msg.get("reasoning_content") or msg.get("reasoning") or ""),
            "wall_s": wall_s,
            "ttft_s": wall_s,
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "decode_tps": 0.0,
            "finish_reason": str(choice.get("finish_reason") or ""),
            "usd": 0.0,
        }

    return _call


def _extract_1fps_frame_uris(
    source_video: Path,
    *,
    duration_s: float,
    ffmpeg_bin: str = "ffmpeg",
) -> list[tuple[float, str]]:
    """Extract compact 1-fps JPEG frames from `source_video` and return `[(sec, data_uri), ...]`."""
    max_w = 384 if duration_s > 60.0 else 480
    with tempfile.TemporaryDirectory(prefix="dubsync_q4_frames_") as tmp:
        out_pat = Path(tmp) / "frame_%04d.jpg"
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(source_video),
                "-vf",
                f"fps=1,scale='min({max_w},iw)':-2",
                "-q:v",
                "6",
                str(out_pat),
            ],
            check=True,
        )
        frames: list[tuple[float, str]] = []
        for idx, fp in enumerate(sorted(Path(tmp).glob("frame_*.jpg"))):
            b64 = base64.b64encode(fp.read_bytes()).decode("ascii")
            frames.append((float(idx), f"data:image/jpeg;base64,{b64}"))
        return frames


def _build_pass1_prompt(
    *,
    clauses: Sequence[dict[str, Any]],
    clip_dur_s: float,
    source_lang: str,
    target_lang: str,
    accent: str,
    accent_style_prompt: str = "",
    chunk_note: str = "",
    voice_refs: dict[str, list[float]] | None = None,
) -> str:
    src_name = _LANG_NAMES.get(source_lang.lower(), source_lang)
    tgt_name = _LANG_NAMES.get(target_lang.lower(), target_lang)
    rate = syl_mod.SPEAKING_RATES.get(target_lang.lower().split("-")[0], 6.3)

    enriched = []
    for cl in clauses:
        dur = max(0.15, float(cl["end"]) - float(cl["start"]))
        budget = syl_mod.compute_clause_budget(dur, target_lang)
        p = cl.get("prosody") or {}
        enriched.append(
            {
                "index": int(cl["index"]),
                "speaker_id": str(cl["speaker_id"]),
                "start": round(float(cl["start"]), 3),
                "end": round(float(cl["end"]), 3),
                "duration_s": round(dur, 2),
                "target_syllables": budget,
                "source_text": str(cl["source_text"]),
                "rms_rel_db": p.get("rms_rel_db", 0.0),
                "loudness_cue": p.get("loudness_cue", "NORMAL"),
                "internal_pauses": cl.get("internal_pauses", []),
            }
        )

    accent_line = f" Accent guidance: {accent_style_prompt}." if accent_style_prompt else ""
    return (
        "You are DubSync Studio's Multimodal Stage 2 Director.\n"
        f"Above are 1-fps video frames from a {clip_dur_s:.1f}s {src_name} clip. {chunk_note}\n"
        f"Adapt EVERY clause below into natural, idiomatic spoken {tgt_name} tailored for {accent}.{accent_line}\n\n"
        "IMPORTANT — DO NOT COUNT SYLLABLES IN YOUR REASONING:\n"
        "- NEVER hyphenate words or count syllables one-by-one in your thoughts! An external Python\n"
        "  spoken-syllable verifier will check exact counts right after this pass and run surgical trims if needed.\n"
        "- Focus 100% on natural native phrasing, approximate length near `target_syllables` "
        f"(~{rate:.1f} spoken syllables/sec), vivid `delivery_style`, and grounded expressive tags.\n\n"
        "EXPRESSIVE ACTING & FISH AUDIO DRAMA 3 TAG RULES:\n"
        "- Every segment MUST have a concise plain-English `delivery_style` (3–8 words, e.g. "
        "'Intense, hyped-up shouting', 'Warm, encouraging banter', 'Quiet, measured official aside', "
        "'Calm, crisp broadcast host').\n"
        "- Grounded inline tags ONLY where supported by prosody/video (NEVER invent fake laughs or `[square brackets]`):\n"
        "  * If `loudness_cue` is `SHOUTING` or `LOUD_EMPHATIC` (`rms_rel_db >= +2.0`), wrap the peak punch word/phrase\n"
        "    in `<emphasis>...</emphasis>`, e.g.: `¡<emphasis>Todo en marcha</emphasis>! ¡Sí, tú, venga!`\n"
        "  * ONLY use `<whisper>...</whisper>` for genuine theatrical/secretive whispering (`rms_rel_db <= -6.0 dB` in an\n"
        "    intimate/hushed scene). NEVER use `<whisper>` for normal quiet speech, brief remarks, calm banter, or\n"
        "    distant/off-camera press-room reporters!\n"
        "  * If `internal_pauses` lists a 0.25–0.55s pause inside a clause, place `<short pause>` at that break.\n"
        "  * Allowed standalone tags: `<laugh>`, `<chuckle>`, `<sigh>`, `<gasp>`, `<breath>`, `<short pause>`.\n"
        "  * Always close `<emphasis>...</emphasis>` and `<whisper>...</whisper>` cleanly.\n\n"
        "SPEAKER CONSISTENCY (CRITICAL — ACOUSTIC VOICEPRINT IDs ARE AUTHORITATIVE):\n"
        "- Preserve ALL clauses in exact chronological order with their exact `start`, `end`, and `speaker_id`.\n"
        "- NEVER change or swap a clause's `speaker_id`! Stage 1 already separated every speaker using 192-D acoustic\n"
        "  voiceprints + active-speaker face tracking (you only see silent frames, so never guess speaker IDs per clause).\n"
        "- ONLY if you are 100% certain two speaker IDs belong to the exact same on-screen person (e.g. a brief shouted\n"
        "  line split from their calm voice), list it in top-level `speaker_merges` as `[duplicate_id, canonical_id]` —\n"
        "  the pipeline will verify it against the 192-D voiceprint similarity matrix before merging.\n"
        "- Emit `speaker_layout` (typical wide-shot face X in `[0.0, 1.0]`, or `0.5` if solo/off-camera), "
        "`speaker_casting` (vivid English voice-actor casting description matching observed gender/age/timbre and "
        f"native {accent} accent; do NOT mention speaking speed), `speaker_visuals` (unmistakable visual appearance: "
        "gender, age, clothing, hair/beard/glasses, podium/seat position, or 'off-camera reporter'), and "
        "`speaker_voice_refs` (clean 3–8s solo `[start_s, end_s]` per speaker).\n\n"
        f"Auto-picked voice_refs: {json.dumps(voice_refs or {})}\n"
        f"Clauses JSON:\n{json.dumps(enriched, ensure_ascii=False)}\n\n"
        "Return ONLY valid compact JSON (no markdown fences) with exact keys:\n"
        '{"speaker_layout":{"SPEAKER_00":0.5},"speaker_casting":{"SPEAKER_00":"..."},'
        '"speaker_visuals":{"SPEAKER_00":"..."},"speaker_voice_refs":{"SPEAKER_00":[0.0,4.0]},'
        '"speaker_merges":[],"segments":[{"index":0,"speaker_id":"SPEAKER_00","speaker_slot":"left","speaker_x":0.5,'
        '"start":0.0,"end":2.0,"syllable_budget":12,"source_text":"...","translated_text":"...",'
        '"delivery_style":"..."}]}'
    )


def _build_surgical_repair_prompt(
    repairs: Sequence[dict[str, Any]],
    *,
    target_lang: str,
    accent: str,
) -> str:
    tgt_name = _LANG_NAMES.get(target_lang.lower(), target_lang)
    items = [
        {
            "index": r["index"],
            "source_text": r["source_text"],
            "current_translated_text": r["translated_text"],
            "delivery_style": r["delivery_style"],
            "python_audit": r["directive"],
            "target_units": r["budget"],
            "current_units": r["measured"],
            "delta": r["delta"],
        }
        for r in repairs
    ]
    return (
        f"You are DubSync's Surgical Script Doctor for {tgt_name} ({accent}).\n"
        "Our deterministic Python spoken-syllable counter audited these clauses and flagged them outside `[0.88x, 1.12x]`.\n"
        "Rewrite ONLY these clauses keeping exact meaning, authentic native tone, and any `<emphasis>`/`<whisper>`/`<short pause>` tags:\n"
        "- If `delta > 0` (TOO LONG): tighten phrasing / remove redundant words to trim ~`delta` syllables.\n"
        "- If `delta < 0` (TOO SHORT): expand naturally (spell out implied subject/connectors, fuller everyday phrasing) "
        "to add ~`-delta` syllables — never pad with fake fillers.\n"
        "- Keep reasoning concise (under 150 words per clause).\n\n"
        f"Clauses to repair:\n{json.dumps(items, ensure_ascii=False)}\n\n"
        'Return ONLY compact JSON: {"rewrites":[{"index":0,"translated_text":"..."}]}'
    )


def _reconcile_speaker_identities(
    raw_segments: list[dict[str, Any]],
    asr_clauses: Sequence[dict[str, Any]],
    *,
    proposed_merges: Sequence[tuple[str, str]] = (),
    speaker_ecapa_sim: dict[str, dict[str, float]] | None = None,
    visual_cannot_link_pairs: Sequence[Sequence[str]] = (),
    min_merge_ecapa_sim: float = 0.40,
    splinter_max_dur_s: float = 2.5,
    splinter_min_ecapa_sim: float = 0.28,
) -> dict[str, Any]:
    """Keep Stage 1's 192-D ECAPA + Light-ASD speaker IDs authoritative (gender-agnostic).

    1. Restores every segment's canonical Stage 1 `speaker_id` so a silent VLM can never
       drift or swap speakers per-chunk (works identically for M/M, F/F, and M/F speakers).
    2. Applies optional explicit `proposed_merges` (e.g. a shouted splinter of the same
       on-screen actor) ONLY when verified by 192-D ECAPA voiceprint similarity and NOT
       contradicted by same-shot Visual Cannot-Link.
    """
    if not raw_segments or not asr_clauses:
        return {"restored_count": 0, "accepted_merges": {}, "rejected_merges": []}

    asr_by_idx: dict[int, dict[str, Any]] = {}
    spk_dur: dict[str, float] = {}
    for cl in asr_clauses:
        idx = int(cl.get("index", -1))
        if idx >= 0:
            asr_by_idx[idx] = cl
        sp = str(cl.get("speaker_id") or "")
        if sp:
            spk_dur[sp] = spk_dur.get(sp, 0.0) + max(0.0, float(cl.get("end", 0.0)) - float(cl.get("start", 0.0)))

    # 1. Restore authoritative Stage 1 acoustic speaker_id on every segment
    restored = 0
    for seg in raw_segments:
        cl = asr_by_idx.get(int(seg.get("index", -1)))
        if cl is None:
            s0, s1 = float(seg.get("start", 0.0)), float(seg.get("end", 0.0))
            best_ov = 0.0
            for cand in asr_clauses:
                ov = min(s1, float(cand.get("end", 0.0))) - max(s0, float(cand.get("start", 0.0)))
                if ov > best_ov:
                    best_ov = ov
                    cl = cand
        if cl is None:
            continue
        asr_spk = str(cl.get("speaker_id") or "")
        if asr_spk and str(seg.get("speaker_id") or "") != asr_spk:
            seg["speaker_id"] = asr_spk
            restored += 1

    # 2. Verify optional explicit merge proposals against 192-D ECAPA similarity & Visual Cannot-Link
    cannot_link: set[frozenset[str]] = {
        frozenset((str(pair[0]), str(pair[1]))) for pair in visual_cannot_link_pairs if len(pair) >= 2
    }
    sim_tbl = speaker_ecapa_sim or {}
    accepted_merges: dict[str, str] = {}
    rejected_merges: list[dict[str, Any]] = []

    for src_raw, dst_raw in proposed_merges:
        src = str(src_raw or "").strip()
        dst = str(dst_raw or "").strip()
        if not src or not dst or src == dst:
            continue
        # Resolve transitive destination if already merged
        while dst in accepted_merges and accepted_merges[dst] != dst:
            dst = accepted_merges[dst]
        if src == dst:
            continue
        if frozenset((src, dst)) in cannot_link:
            rejected_merges.append({"src": src, "dst": dst, "reason": "visual_cannot_link"})
            continue
        sim = sim_tbl.get(src, {}).get(dst)
        if sim is None:
            sim = sim_tbl.get(dst, {}).get(src)
        if sim is None:
            rejected_merges.append({"src": src, "dst": dst, "reason": "no_ecapa_similarity"})
            continue
        src_d = spk_dur.get(src, 0.0)
        is_splinter = 0.0 < src_d <= splinter_max_dur_s
        thresh = splinter_min_ecapa_sim if is_splinter else min_merge_ecapa_sim
        if float(sim) >= thresh:
            accepted_merges[src] = dst
        else:
            rejected_merges.append({"src": src, "dst": dst, "sim": round(float(sim), 3), "threshold": thresh})

    if accepted_merges:
        for seg in raw_segments:
            sp = str(seg.get("speaker_id") or "")
            if sp in accepted_merges:
                seg["speaker_id"] = accepted_merges[sp]

    return {
        "restored_count": restored,
        "accepted_merges": accepted_merges,
        "rejected_merges": rejected_merges,
    }


def run_qwen4_director(
    source_video: Path,
    job_dir: Path,
    *,
    asr_diarization: dict[str, Any],
    chat_fn: ChatCompletionFn,
    source_lang: str,
    target_lang: str,
    accent: str,
    accent_style_prompt: str = "",
    multi_speaker: bool = True,
    pass1_effort: str = "low",
    repair_effort: str = "low",
    repair_batch_size: int = 3,
    max_repair_rounds: int = 2,
    settings: Settings,
    log_cb: LogCallback | None = None,
) -> DirectorResult:
    """Run the 100% open-weight Qwen4 Stage 2 Director + batched MIT `syllables.py` verify-and-repair."""
    t0 = time.monotonic()
    clauses = list(asr_diarization.get("clauses") or [])
    dur_s = float(asr_diarization.get("duration_s") or 0.0)
    voice_refs_auto: dict[str, list[float]] = dict(asr_diarization.get("speaker_voice_refs") or {})

    if not clauses:
        return DirectorResult(
            segments=[],
            speaker_casting={},
            speaker_visuals={},
            speaker_voice_refs={},
            estimated_cost_usd=0.0,
            usage={"prompt_tokens": 0, "completion_tokens": 0},
        )

    frames = _extract_1fps_frame_uris(source_video, duration_s=dur_s, ffmpeg_bin=settings.ffmpeg_bin)
    chunk_size = 10 if len(clauses) > 12 else len(clauses)
    chunks = [clauses[i : i + chunk_size] for i in range(0, len(clauses), chunk_size)]

    if log_cb:
        log_cb(
            f"Calling open-weight Qwen4-35B-A3B Director ({len(clauses)} clauses across {len(chunks)} chunk(s), "
            f"{len(frames)} 1fps frames, effort={pass1_effort})..."
        )

    total_usd = 0.0
    total_pt = 0
    total_ct = 0
    merged_layout: dict[str, float] = {}
    merged_casting: dict[str, str] = {}
    merged_visuals: dict[str, str] = {}
    merged_voice_refs: dict[str, list[float]] = dict(voice_refs_auto)
    raw_segments: list[dict[str, Any]] = []

    def _run_chunk(c_idx: int, ch_clauses: list[dict[str, Any]]) -> tuple[int, dict[str, Any] | None, dict[str, Any]]:
        t_start = max(0.0, float(ch_clauses[0]["start"]) - 1.0)
        t_end = min(max(dur_s, float(ch_clauses[-1]["end"]) + 1.0), float(ch_clauses[-1]["end"]) + 1.0)
        ch_frames = [(t, uri) for (t, uri) in frames if t_start <= t <= t_end] or frames[:10]
        if len(ch_frames) > 45:
            step = max(1, len(ch_frames) // 45)
            ch_frames = ch_frames[::step]
        chunk_note = (
            f"(Chunk {c_idx + 1}/{len(chunks)}: frames {t_start:.0f}s–{t_end:.0f}s.)"
            if len(chunks) > 1
            else ""
        )
        prompt_text = _build_pass1_prompt(
            clauses=ch_clauses,
            clip_dur_s=dur_s,
            source_lang=source_lang,
            target_lang=target_lang,
            accent=accent,
            accent_style_prompt=accent_style_prompt,
            chunk_note=chunk_note,
            voice_refs=voice_refs_auto,
        )
        blocks: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": uri}} for _, uri in ch_frames
        ]
        blocks.append({"type": "text", "text": prompt_text})

        res = chat_fn(
            [{"role": "user", "content": blocks}],
            reasoning_effort=pass1_effort,
            max_tokens=16384,
        )
        parsed, ok, err = _extract_json_payload(res.get("content", ""))
        if not ok or not isinstance(parsed, dict) or not parsed.get("segments"):
            # Safe 1-shot retry with effort="off" (guaranteed 100% JSON schema)
            if log_cb:
                log_cb(f"Qwen4 chunk {c_idx + 1} Pass-1 parse issue ({err}); retrying with effort=off...")
            res2 = chat_fn(
                [{"role": "user", "content": blocks}],
                reasoning_effort="off",
                max_tokens=8192,
            )
            res["usd"] = float(res.get("usd", 0.0)) + float(res2.get("usd", 0.0))
            res["prompt_tokens"] = int(res.get("prompt_tokens", 0)) + int(res2.get("prompt_tokens", 0))
            res["completion_tokens"] = int(res.get("completion_tokens", 0)) + int(res2.get("completion_tokens", 0))
            parsed, _ok2, _err2 = _extract_json_payload(res2.get("content", ""))
        return c_idx, parsed if isinstance(parsed, dict) else None, res

    if len(chunks) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(3, len(chunks))) as pool:
            futs = [pool.submit(_run_chunk, ci, ch) for ci, ch in enumerate(chunks)]
            chunk_outputs = [f.result() for f in futs]
    else:
        chunk_outputs = [_run_chunk(0, chunks[0])]

    chunk_outputs.sort(key=lambda x: x[0])
    proposed_merges: list[tuple[str, str]] = []
    for _ci, parsed, res in chunk_outputs:
        total_usd += float(res.get("usd") or 0.0)
        total_pt += int(res.get("prompt_tokens") or 0)
        total_ct += int(res.get("completion_tokens") or 0)
        if not parsed:
            continue
        for k, v in (parsed.get("speaker_layout") or {}).items():
            try:
                merged_layout[str(k)] = float(v)
            except Exception:
                pass
        for k, v in (parsed.get("speaker_casting") or {}).items():
            if str(v).strip():
                merged_casting.setdefault(str(k), str(v).strip())
        for k, v in (parsed.get("speaker_visuals") or {}).items():
            if str(v).strip():
                merged_visuals.setdefault(str(k), str(v).strip())
        for k, v in (parsed.get("speaker_voice_refs") or {}).items():
            if isinstance(v, (list, tuple)) and len(v) >= 2:
                try:
                    merged_voice_refs[str(k)] = [float(v[0]), float(v[1])]
                except Exception:
                    pass
        for mp in parsed.get("speaker_merges") or []:
            if isinstance(mp, (list, tuple)) and len(mp) >= 2:
                proposed_merges.append((str(mp[0]), str(mp[1])))
        for s in parsed.get("segments") or []:
            s_start = float(s.get("start", 0.0))
            s_end = max(s_start + 0.15, float(s.get("end", s_start + 0.5)))
            s["start"] = round(s_start, 3)
            s["end"] = round(s_end, 3)
            s["syllable_budget"] = syl_mod.compute_clause_budget(s_end - s_start, target_lang)
            raw_segments.append(s)

    raw_segments.sort(key=lambda s: float(s.get("start", 0.0)))
    for idx, s in enumerate(raw_segments):
        s["index"] = idx

    # Speaker-agnostic ECAPA + Audio-Visual identity reconciliation:
    # keeps Stage 1 voiceprint speaker IDs authoritative across all speakers (M/M, F/F, M/F)
    # and only accepts explicit `speaker_merges` verified by 192-D ECAPA similarity & Visual Cannot-Link.
    recon = _reconcile_speaker_identities(
        raw_segments,
        clauses,
        proposed_merges=proposed_merges,
        speaker_ecapa_sim=asr_diarization.get("speaker_ecapa_sim"),
        visual_cannot_link_pairs=asr_diarization.get("visual_cannot_link_pairs") or (),
    )
    if recon["restored_count"] or recon["accepted_merges"] or recon["rejected_merges"]:
        msg = (
            f"Speaker reconciliation: restored {recon['restored_count']} VLM drift(s), "
            f"accepted_merges={recon['accepted_merges']}, rejected_merges={recon['rejected_merges']}"
        )
        print(f"[qwen4_director] {msg}", flush=True)
        if log_cb:
            log_cb(msg)
        for src_sp in recon["accepted_merges"]:
            merged_layout.pop(src_sp, None)
            merged_casting.pop(src_sp, None)
            merged_visuals.pop(src_sp, None)
            merged_voice_refs.pop(src_sp, None)

    # Deterministic MIT `syllables.py` verify-and-repair loop (batched <= 3 clauses/call, max_tokens=12288)
    audit = syl_mod.evaluate_segments_budget(raw_segments, target_lang, low_ratio=0.88, high_ratio=1.12)
    p1_err = audit["mean_err_pct"]
    p1_oob = audit["pass2_oob_pct"]

    for r_idx in range(1, max_repair_rounds + 1):
        repairs = audit["repairs"]
        if not repairs:
            break
        batches = [repairs[i : i + max(1, repair_batch_size)] for i in range(0, len(repairs), max(1, repair_batch_size))]

        def _repair_batch(rb: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
            rp = _build_surgical_repair_prompt(rb, target_lang=target_lang, accent=accent)
            r_res = chat_fn(
                [{"role": "user", "content": rp}],
                reasoning_effort=repair_effort,
                max_tokens=12288,
            )
            r_parsed, _ok, _err = _extract_json_payload(r_res.get("content", ""))
            rewrites = r_parsed.get("rewrites") if isinstance(r_parsed, dict) else []
            return (rewrites if isinstance(rewrites, list) else []), r_res

        if len(batches) > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(batches))) as pool:
                batch_outs = list(pool.map(_repair_batch, batches))
        else:
            batch_outs = [_repair_batch(batches[0])]

        by_idx = {int(s["index"]): s for s in raw_segments}
        accepted = 0
        for rewrites, r_res in batch_outs:
            total_usd += float(r_res.get("usd") or 0.0)
            total_pt += int(r_res.get("prompt_tokens") or 0)
            total_ct += int(r_res.get("completion_tokens") or 0)
            for rw in rewrites:
                try:
                    c_i = int(rw["index"])
                    new_txt = str(rw.get("translated_text") or "").strip()
                except Exception:
                    continue
                if c_i not in by_idx or not new_txt:
                    continue
                seg = by_idx[c_i]
                budget = int(seg["syllable_budget"])
                old_u = syl_mod.count_dubbing_units(str(seg.get("translated_text") or ""), target_lang)["total_units"]
                new_u = syl_mod.count_dubbing_units(new_txt, target_lang)["total_units"]
                if abs(new_u - budget) < abs(old_u - budget):
                    seg["translated_text"] = new_txt
                    accepted += 1

        audit = syl_mod.evaluate_segments_budget(raw_segments, target_lang, low_ratio=0.88, high_ratio=1.12)
        if log_cb:
            log_cb(
                f"Qwen4 MIT-syllables repair R{r_idx}: accepted {accepted}/{len(repairs)} "
                f"-> mean_err={audit['mean_err_pct']:.1f}%, P90={audit['p90_err_pct']:.1f}%, "
                f"OOB={audit['pass2_oob_pct']:.1f}%"
            )
        if accepted == 0:
            break

    # Convert to canonical SpeechSegment list with sanitized Drama 3 tags
    final_segments: list[SpeechSegment] = []
    for idx, s in enumerate(raw_segments):
        spk = str(s.get("speaker_id") or "SPEAKER_00") if multi_speaker else "SPEAKER_00"
        sx = s.get("speaker_x")
        try:
            sx_f = float(sx) if sx is not None else merged_layout.get(spk)
        except Exception:
            sx_f = merged_layout.get(spk)
        raw_slot = str(s.get("speaker_slot") or "").strip().lower()
        if not multi_speaker:
            slot = "auto"
        elif raw_slot in ("left", "right"):
            slot = raw_slot
        else:
            slot = "left" if (sx_f is None or sx_f < 0.5) else "right"
        t_clean = sanitize_translated_text_tags(str(s.get("translated_text") or "").strip())
        final_segments.append(
            SpeechSegment(
                index=idx,
                start=float(s["start"]),
                end=float(s["end"]),
                text=str(s.get("source_text") or "").strip(),
                translated_text=t_clean,
                speaker_id=spk,
                speaker_slot=slot,  # type: ignore[arg-type]
                speaker_x=sx_f,
                delivery_style=str(s.get("delivery_style") or "").strip(),
                energy_offset_db=0.0,
            )
        )

    # Save debug director JSON into job_dir/director/
    dir_out = job_dir / "director"
    dir_out.mkdir(parents=True, exist_ok=True)
    (dir_out / "qwen4_director_summary.json").write_text(
        json.dumps(
            {
                "pass1_mean_err_pct": p1_err,
                "pass1_oob_pct": p1_oob,
                "final_mean_err_pct": audit["mean_err_pct"],
                "final_p90_err_pct": audit["p90_err_pct"],
                "final_oob_pct": audit["pass2_oob_pct"],
                "num_segments": len(final_segments),
                "num_speakers": len({s.speaker_id for s in final_segments}),
                "wall_s": round(time.monotonic() - t0, 2),
                "usd": round(total_usd, 5),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if log_cb:
        log_cb(
            f"Qwen4-35B-A3B directed {len(final_segments)} clauses ({len({s.speaker_id for s in final_segments})} speaker(s)) "
            f"in {time.monotonic() - t0:.1f}s [budget err {p1_err:.1f}% -> {audit['mean_err_pct']:.1f}%, "
            f"OOB {p1_oob:.1f}% -> {audit['pass2_oob_pct']:.1f}%, ~${total_usd:.4f}]."
        )

    return DirectorResult(
        segments=final_segments,
        speaker_casting=merged_casting,
        speaker_visuals=merged_visuals,
        speaker_voice_refs={k: (float(v[0]), float(v[1])) for k, v in merged_voice_refs.items() if len(v) >= 2},
        estimated_cost_usd=round(total_usd, 5),
        usage={"prompt_tokens": total_pt, "completion_tokens": total_ct},
    )


def rewrite_out_of_band_batches_with_qwen4(
    flagged_batches: Sequence[dict[str, Any]],
    *,
    chat_fn: ChatCompletionFn,
    target_lang: str,
    accent: str,
    accent_style_prompt: str = "",
    log_cb: LogCallback | None = None,
) -> tuple[dict[int, str], float]:
    """Stage 3 closed-loop Pass-2 duration feedback rewriter powered by Qwen4-35B-A3B (text-only)."""
    if not flagged_batches:
        return {}, 0.0
    tgt_name = _LANG_NAMES.get(target_lang.lower(), target_lang)
    t0 = time.monotonic()
    total_usd = 0.0
    rewrites_out: dict[int, str] = {}

    # Batch <= 3 flagged items per parallel call at max_tokens=8192 so reasoning never truncates
    groups = [list(flagged_batches[i : i + 3]) for i in range(0, len(flagged_batches), 3)]

    def _run_grp(grp: list[dict[str, Any]]) -> tuple[dict[int, str], float]:
        items = []
        for fb in grp:
            items.append(
                {
                    "batch_index": int(fb["batch_index"]),
                    "source_text": str(fb.get("source_text") or ""),
                    "current_text": str(fb.get("current_text") or ""),
                    "delivery_style": str(fb.get("delivery_style") or ""),
                    "direction": str(fb.get("direction") or "tighten"),
                    "actual_s": round(float(fb.get("actual_s") or 0.0), 2),
                    "target_s": round(float(fb.get("target_s") or 0.0), 2),
                    "target_units": int(round(float(fb.get("target_units") or 10))),
                }
            )
        prompt = (
            f"You are DubSync's Closed-Loop Timing Script Doctor for {tgt_name} ({accent}). "
            f"{accent_style_prompt}\n"
            "Fish Audio Drama 3 synthesized the lines below and their real spoken audio duration missed the slot.\n"
            "Rewrite ONLY these lines so they preserve meaning, idiomatic tone, and any `<emphasis>`/`<whisper>`/`<short pause>` tags "
            "while hitting `target_s` / `target_units` closely:\n"
            f"{json.dumps(items, ensure_ascii=False)}\n\n"
            'Return ONLY compact JSON: {"rewrites":[{"batch_index":0,"translated_text":"..."}]}'
        )
        res = chat_fn(
            [{"role": "user", "content": prompt}],
            reasoning_effort="low",
            max_tokens=8192,
        )
        parsed, _ok, _err = _extract_json_payload(res.get("content", ""))
        out_g: dict[int, str] = {}
        if isinstance(parsed, dict) and isinstance(parsed.get("rewrites"), list):
            for rw in parsed["rewrites"]:
                try:
                    bi = int(rw["batch_index"])
                    txt = sanitize_translated_text_tags(str(rw.get("translated_text") or "").strip())
                    if txt:
                        out_g[bi] = txt
                except Exception:
                    continue
        return out_g, float(res.get("usd") or 0.0)

    if len(groups) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(groups))) as pool:
            for g_map, g_usd in pool.map(_run_grp, groups):
                rewrites_out.update(g_map)
                total_usd += g_usd
    else:
        g_map, g_usd = _run_grp(groups[0])
        rewrites_out.update(g_map)
        total_usd += g_usd

    if log_cb:
        log_cb(
            f"Qwen4 closed-loop feedback ({len(groups)} grp) rewrote {len(rewrites_out)}/{len(flagged_batches)} "
            f"out-of-band batch(es) in {time.monotonic() - t0:.1f}s [~${total_usd:.4f}]."
        )
    return rewrites_out, round(total_usd, 5)


def assign_shots_with_qwen4(
    contact_sheet_jpg: bytes,
    anchor_candidates: Sequence[dict[str, Any]],
    *,
    chat_fn: ChatCompletionFn,
    speaker_visuals: dict[str, str],
    speaker_casting: dict[str, str] | None = None,
    reasoning_effort: str = "low",
    log_cb: LogCallback | None = None,
) -> tuple[dict[tuple[int, str], int | None], float, dict[str, int]]:
    """Stage 4 Vision Tiebreak powered by Qwen4-35B-A3B on the hi-res bold-T# contact sheet."""
    if not contact_sheet_jpg or not anchor_candidates:
        return {}, 0.0, {}

    compact_shots = []
    for c in anchor_candidates:
        compact_shots.append(
            {
                "shot_id": int(c["shot_id"]),
                "time_range": str(c.get("time_range") or ""),
                "num_faces": int(c.get("num_faces") or 0),
                "speaking": [str(sp["speaker_id"]) for sp in (c.get("active_speakers") or [])],
                "available_tracks": [int(tr["track_id"]) for tr in (c.get("tracks") or [])],
            }
        )

    prompt = (
        "You are DubSync Studio's Stage 4 Vision Shot Router.\n"
        "Above is a hi-res contact sheet of ambiguous multi-face shots. Each panel is labeled `S<shot_id>` "
        "at the top and shows colored face boxes with bold pill labels `T0`, `T1`, `T2`, ... directly above each face.\n\n"
        f"Known speakers (`speaker_visuals`):\n{json.dumps(speaker_visuals or speaker_casting or {}, indent=2, ensure_ascii=False)}\n\n"
        f"Shots to resolve (`compact_shots`):\n{json.dumps(compact_shots, indent=2, ensure_ascii=False)}\n\n"
        "RULES:\n"
        "- For EVERY `(shot_id, speaker_id)` pair listed in `compact_shots[*].speaking`, determine which visible "
        "face box `T<track_id>` is that exact speaker, OR return `null` if that speaker is OFF-CAMERA (e.g. a cutaway "
        "to an audience/crowd when an official is speaking, or an off-camera reporter not clearly visible).\n"
        "- NEVER assign a false-positive box (e.g. a necktie) or a silent bystander next to the active speaker.\n"
        "- Read the exact `T<number>` label printed directly above the face box.\n\n"
        'Return ONLY compact JSON: {"assignments":[{"shot_id":1,"speaker_id":"SPEAKER_00","track_id":null}]}'
    )

    img_uri = "data:image/jpeg;base64," + base64.b64encode(contact_sheet_jpg).decode("ascii")
    res = chat_fn(
        [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": img_uri}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        reasoning_effort=reasoning_effort,
        max_tokens=4096,
        temperature=0.0,
    )
    parsed, _ok, _err = _extract_json_payload(res.get("content", ""))
    out_map: dict[tuple[int, str], int | None] = {}
    if isinstance(parsed, dict) and isinstance(parsed.get("assignments"), list):
        for a in parsed["assignments"]:
            try:
                sid = int(a["shot_id"])
                spk = str(a["speaker_id"])
                tid = a.get("track_id")
                if isinstance(tid, str):
                    tid = tid.strip().upper().lstrip("T")
                    tid = int(tid) if tid.isdigit() else None
                out_map[(sid, spk)] = int(tid) if tid is not None else None
            except Exception:
                continue

    usd = round(float(res.get("usd") or 0.0), 5)
    usage = {
        "prompt_tokens": int(res.get("prompt_tokens") or 0),
        "completion_tokens": int(res.get("completion_tokens") or 0),
    }
    if log_cb:
        log_cb(
            f"Qwen4 Vision Tiebreak resolved {len(out_map)} ambiguous (shot, speaker) pair(s) "
            f"in {res.get('wall_s', 0.0)}s [~${usd:.4f}]."
        )
    return out_map, usd, usage
