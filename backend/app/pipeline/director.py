"""Stage 2: Unified Native Video+Audio Multimodal Director powered by Vertex AI Gemini 4 Hydrogen.

Ingests a compact 480p H.264 + 96k AAC proxy MP4 in ONE Vertex AI API call (0 MB GPU VRAM) and
returns in a single grounded JSON response:
  1. Exact chronological ASR split into pause-aligned sub-clauses (>= 0.30s breaths/pauses)
  2. Visual + audio speaker diarization (`SPEAKER_00`/`SPEAKER_01` <-> `left`/`right` in podcast mode)
  3. Per-speaker English Voice Design casting prompts for Stage 3 (`gemini-3.8-flash-lite-tts`)
  4. Idiomatic target-language translations written to a per-clause syllable budget (so each
     takes about as long to say as the original) + `energy_offset_db`

Also supports optional human-in-the-loop `segments_override` JSON for deterministic edited turns.
"""

from __future__ import annotations

import base64
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from app.config import Settings
from app.pipeline.audio_utils import run_ffmpeg
from app.pipeline.vertex_auth import (
    resolve_gcp_access_token,
    vertex_api_base,
    vertex_http_json,
)
from app.schemas import FaceSlot, SegmentOverride, SpeechSegment

VERTEX_HYDROGEN_MODEL_DEFAULT = "gemini-4-hydrogen"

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

# How fast the Stage 3 voice speaks each target language, as (unit, units per second). Hydrogen
# turns this into a per-clause budget so a translation takes about as long to say as the original.
# Spanish is measured from production dubs (10 clauses: 0.10s + syllables / 7.7, plus the pauses
# below). The other languages are published conversational speech rates, not yet checked against
# the TTS voice; correct them here when a dub in that language shows a consistent tempo offset.
_SPEECH_RATE: dict[str, tuple[str, float]] = {
    "es": ("syllables", 7.7),
    "ja": ("morae (one per kana)", 7.8),
    "fr": ("syllables", 7.2),
    "it": ("syllables", 7.0),
    "pt": ("syllables", 7.0),
    "ko": ("syllable blocks", 6.5),
    "en": ("syllables", 6.2),
    "de": ("syllables", 6.0),
    "zh": ("characters", 5.2),
}
_SPEECH_RATE_DEFAULT: tuple[str, float] = ("syllables", 6.5)
# Measured on the same dubs: the voice rests about 0.4s at a comma and 0.9s at a sentence mark.
_COMMA_PAUSE_S = 0.4
_SENTENCE_PAUSE_S = 0.9

_THINK_BLOCK_RE = re.compile(r"<(?:think|thought)>.*?</(?:think|thought)>", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class DirectorResult:
    """Unified output of Stage 2 Vertex AI Gemini 4 Hydrogen Director."""

    segments: list[SpeechSegment]
    speaker_casting: dict[str, str] = field(default_factory=dict)
    model_id: str = VERTEX_HYDROGEN_MODEL_DEFAULT
    usage: dict[str, int] = field(default_factory=dict)
    estimated_cost_usd: float = 0.0
    plan_json_path: Path | None = None


def transcode_director_proxy(
    source_video: Path,
    proxy_mp4: Path,
    *,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Create a compact <=640px H.264 + 96k AAC proxy MP4 for fast Vertex inline video upload."""
    proxy_mp4.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-i",
            str(source_video),
            "-vf",
            "scale='min(640,iw)':-2",
            "-c:v",
            "libx264",
            "-crf",
            "26",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
            str(proxy_mp4),
        ],
        ffmpeg_bin=ffmpeg_bin,
    )
    return proxy_mp4


def build_timing_rules(target_lang: str, tgt_name: str) -> str:
    """The per-clause speaking-time budget: how many syllables fit, and how to reach that count."""
    unit, rate = _SPEECH_RATE.get(target_lang.lower(), _SPEECH_RATE_DEFAULT)
    comma_units = round(_COMMA_PAUSE_S * rate)
    sentence_units = round(_SENTENCE_PAUSE_S * rate)
    example_s = 2.6
    example_budget = round(example_s * rate)
    return (
        "TIMING RULES (each translated clause must take as long to say as the original clause):\n"
        f"- The {tgt_name} voice speaks about {rate:.1f} {unit} per second. Inside a clause it also "
        f"rests about {_COMMA_PAUSE_S:.1f}s at each comma (count {comma_units}) and about "
        f"{_SENTENCE_PAUSE_S:.1f}s at each period, question mark or exclamation mark that is not the "
        f"last character (count {sentence_units}).\n"
        f"- For every clause set `syllable_budget` = round((end - start) x {rate:.1f}). Example: a "
        f"clause lasting {example_s:.1f}s has a budget of {example_budget}.\n"
        f"- Write `translated_text` so that its {unit} plus its pause counts land within 10% of "
        "`syllable_budget`, and report the total you reached as `translated_syllables`. Count "
        "them; do not estimate from the length of the source text.\n"
        "- Too short is as wrong as too long. When the speaker is slow, hesitant or draws words "
        "out, the budget is larger than a literal translation: choose the fuller natural phrasing "
        "and reproduce their cadence by placing a comma (or the natural filler, when they say one) "
        "exactly where they pause or hesitate. When the speaker is fast, choose the most compact "
        "natural phrasing.\n"
        "- Never add facts, never drop meaning, and never pad with words the speaker would not "
        "say. If the budget cannot be met naturally, get as close as a native speaker plausibly "
        "would.\n"
        "- `end` is the instant the last word of the clause stops sounding, not the start of the "
        "next clause, so the budget measures speech and not the silence after it.\n"
    )


def build_hydrogen_director_prompt(
    *,
    source_lang: str,
    target_lang: str,
    accent: str,
    accent_style_prompt: str = "",
    multi_speaker: bool = False,
) -> str:
    """Build the native video+audio direction prompt for Gemini 4 Hydrogen."""
    src_name = _LANG_NAMES.get(source_lang.lower(), source_lang)
    tgt_name = _LANG_NAMES.get(target_lang.lower(), target_lang)
    cleaned_style = accent_style_prompt.strip()

    speaker_rule = (
        "- Multi-speaker mode: identify who is speaking EVERY turn using BOTH visual lip movement "
        "and voice timbre. Assign `SPEAKER_00` (`left`) to the left-side speaker and `SPEAKER_01` "
        "(`right`) to the right-side speaker. Keep `speaker_id <-> speaker_slot` 100% consistent "
        "across all turns, and capture short backchannels/interjections cleanly.\n"
        if multi_speaker
        else "- Single-speaker mode: keep `speaker_id` = `SPEAKER_00` and `speaker_slot` = `auto` for all turns.\n"
    )
    style_rule = (
        f"- Follow this custom dialect, idiom, and delivery guidance closely: {cleaned_style}\n"
        if cleaned_style
        else ""
    )

    # Keep the schema example consistent with the budget rule: its clause runs 0.10s-2.35s.
    example_budget = round(2.25 * _SPEECH_RATE.get(target_lang.lower(), _SPEECH_RATE_DEFAULT)[1])

    return (
        "Watch this video carefully (both visual lip movement and audio voices).\n"
        f"Transcribe every spoken turn in exact chronological order from {src_name}, give exact "
        "decimal `start` and `end` timestamps in seconds, cast each speaker's voice once in "
        "English for Vertex TTS Voice Design, and adapt each turn into natural, idiomatic spoken "
        f"{tgt_name} tailored for {accent}.\n"
        "CRITICAL DUBBING RULES:\n"
        f"{speaker_rule}"
        "- Split long utterances at every natural spoken pause or breath (>= 0.30s) into separate "
        "timed sub-clauses so dubbed delivery mirrors the original speaker's exact cadence with "
        "zero awkward mid-sentence dead air.\n"
        "- For `speaker_casting`, describe each speaker's gender, age range, pitch, timbre, "
        f"natural pacing (e.g. unhurried/relaxed vs brisk), and authentic native {accent} delivery.\n"
        "- Use clean spoken punctuation (`¿?`, `¡!`, commas, periods) — NEVER put XML/SSML/bracket "
        "stage cues or trailing `...` ellipses inside `translated_text`.\n"
        "- Emit `energy_offset_db` in `[-2.0, 2.0]` (e.g. `0.0` normal, `-1.5` quiet backchannel, "
        "`+1.5` emphatic).\n"
        f"{style_rule}"
        f"{build_timing_rules(target_lang, tgt_name)}"
        "Output ONLY valid JSON matching this exact schema:\n"
        "{\n"
        '  "speaker_casting": {\n'
        '    "SPEAKER_00": "Adult male, 30s, warm baritone, measured conversational pace, native speaker..."\n'
        "  },\n"
        '  "segments": [\n'
        "    {\n"
        '      "index": 0,\n'
        '      "speaker_id": "SPEAKER_00",\n'
        '      "speaker_slot": "left",\n'
        '      "start": 0.10,\n'
        '      "end": 2.35,\n'
        '      "source_text": "...",\n'
        f'      "syllable_budget": {example_budget},\n'
        '      "translated_text": "...",\n'
        f'      "translated_syllables": {example_budget},\n'
        '      "energy_offset_db": 0.0\n'
        "    }\n"
        "  ]\n"
        "}"
    )


def _extract_json_payload(raw_content: str) -> object:
    cleaned = _THINK_BLOCK_RE.sub("", raw_content).strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        obj_match = re.search(r"(\{.*\})", cleaned, re.DOTALL)
        if not obj_match:
            raise
        return json.loads(obj_match.group(1))


def _normalize_slot(raw_slot: object, default_slot: FaceSlot = "auto") -> FaceSlot:
    val = str(raw_slot or "").strip().lower()
    if val in ("left", "l", "speaker_left"):
        return "left"
    if val in ("right", "r", "speaker_right"):
        return "right"
    if val == "auto":
        return "auto"
    return default_slot


def parse_hydrogen_director_json(
    raw_content: str,
    *,
    multi_speaker: bool = False,
) -> tuple[list[SpeechSegment], dict[str, str]]:
    """Parse Gemini 4 Hydrogen Director JSON into chronological SpeechSegments + speaker_casting."""
    parsed = _extract_json_payload(raw_content)

    speaker_casting: dict[str, str] = {}
    if isinstance(parsed, dict):
        raw_casting = parsed.get("speaker_casting") or {}
        if isinstance(raw_casting, dict):
            for spk, desc in raw_casting.items():
                txt = str(desc or "").strip()
                if txt:
                    speaker_casting[str(spk).strip()] = txt
        items = parsed.get("segments", [])
    elif isinstance(parsed, list):
        items = parsed
    else:
        raise ValueError("Gemini 4 Hydrogen Director response did not contain a JSON object or list.")

    if not isinstance(items, list) or not items:
        raise ValueError("Gemini 4 Hydrogen Director returned no spoken segments.")

    # Enforce consistent 1-to-1 speaker_id <-> speaker_slot mapping in multi-speaker mode
    slot_by_speaker: dict[str, FaceSlot] = {}
    if multi_speaker:
        votes: dict[str, dict[str, int]] = {}
        for item in items:
            if not isinstance(item, dict):
                continue
            spk = str(item.get("speaker_id") or "SPEAKER_00").strip() or "SPEAKER_00"
            raw_s = _normalize_slot(item.get("speaker_slot"), "auto")
            if raw_s in ("left", "right"):
                votes.setdefault(spk, {"left": 0, "right": 0})[raw_s] += 1

        # Deterministic assignment preserving majority vote per speaker
        ordered_spks = list(dict.fromkeys(
            (str(it.get("speaker_id") or "SPEAKER_00").strip() or "SPEAKER_00")
            for it in items
            if isinstance(it, dict)
        ))
        used_slots: set[str] = set()
        for idx, spk in enumerate(ordered_spks):
            v = votes.get(spk)
            if v and v["left"] != v["right"]:
                chosen: FaceSlot = "left" if v["left"] > v["right"] else "right"
            else:
                chosen = "left" if "left" not in used_slots else ("right" if "right" not in used_slots else ("left" if idx % 2 == 0 else "right"))
            slot_by_speaker[spk] = chosen
            used_slots.add(chosen)

    segments: list[SpeechSegment] = []
    for pos, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"Expected segment object at position {pos}.")
        start_s = max(0.0, float(item.get("start", 0.0)))
        end_s = max(start_s + 0.15, float(item.get("end", start_s + 1.0)))
        src_text = str(item.get("source_text") or item.get("text") or "").strip()
        tr_text = str(item.get("translated_text") or "").strip()
        if not tr_text:
            raise ValueError(f"Gemini 4 Hydrogen Director returned empty translated_text at index {pos}.")
        if not src_text:
            src_text = tr_text

        spk_id = str(item.get("speaker_id") or "SPEAKER_00").strip() or "SPEAKER_00"
        slot: FaceSlot = slot_by_speaker.get(spk_id, "auto") if multi_speaker else "auto"
        raw_energy = float(item.get("energy_offset_db", 0.0) or 0.0)
        energy_db = round(max(-2.0, min(2.0, raw_energy)), 2)

        segments.append(
            SpeechSegment(
                index=pos,
                start=round(start_s, 3),
                end=round(end_s, 3),
                text=src_text,
                speaker_id=spk_id,
                speaker_slot=slot,
                translated_text=tr_text,
                energy_offset_db=energy_db,
            )
        )

    # Sort chronologically and re-index cleanly
    segments.sort(key=lambda s: (s.start, s.end, s.index))
    reindexed = [seg.model_copy(update={"index": idx}) for idx, seg in enumerate(segments)]
    return reindexed, speaker_casting


def apply_segments_override(overrides: Sequence[SegmentOverride]) -> list[SpeechSegment]:
    """Convert human-in-the-loop JSON segment overrides into SpeechSegment records."""
    return [
        SpeechSegment(
            index=idx,
            start=round(item.start, 3),
            end=round(item.end, 3),
            text=(item.source_text or item.text).strip(),
            speaker_id=item.speaker_id,
            speaker_slot=item.speaker_slot,
            translated_text=item.text.strip(),
            energy_offset_db=0.0,
        )
        for idx, item in enumerate(overrides)
    ]


def run_hydrogen_director(
    source_video: Path,
    job_dir: Path,
    *,
    source_lang: str,
    target_lang: str,
    accent: str,
    accent_style_prompt: str = "",
    multi_speaker: bool = False,
    segments_override: Sequence[SegmentOverride] | None = None,
    settings: Settings,
    log_cb: Callable[[str], None] | None = None,
) -> DirectorResult:
    """Execute Stage 2 Unified Video+Audio Direction on Vertex AI (`gemini-4-hydrogen`)."""
    director_dir = job_dir / "director"
    director_dir.mkdir(parents=True, exist_ok=True)
    plan_path = director_dir / "director_plan.json"

    if segments_override:
        out = apply_segments_override(segments_override)
        plan_path.write_text(
            json.dumps(
                {
                    "model_id": "segments_override",
                    "speaker_casting": {},
                    "segments": [s.model_dump() for s in out],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        if log_cb:
            log_cb(f"Using human-in-the-loop segments_override ({len(out)} edited clauses).")
        return DirectorResult(
            segments=out,
            speaker_casting={},
            model_id="segments_override",
            plan_json_path=plan_path,
        )

    project_id = settings.google_cloud_project.strip()
    if not project_id:
        raise RuntimeError(
            "GOOGLE_CLOUD_PROJECT must be set in backend/.env for Stage 2 Gemini 4 Hydrogen Director."
        )

    t0 = time.monotonic()
    token = resolve_gcp_access_token(settings.vertex_access_token)

    proxy_mp4 = director_dir / "hydrogen_proxy_480p.mp4"
    if log_cb:
        log_cb("Transcoding compact 480p proxy MP4 for Gemini 4 Hydrogen native video+audio upload...")
    transcode_director_proxy(source_video, proxy_mp4, ffmpeg_bin=settings.ffmpeg_bin)
    try:
        video_b64 = base64.b64encode(proxy_mp4.read_bytes()).decode("ascii")
    finally:
        proxy_mp4.unlink(missing_ok=True)

    prompt = build_hydrogen_director_prompt(
        source_lang=source_lang,
        target_lang=target_lang,
        accent=accent,
        accent_style_prompt=accent_style_prompt,
        multi_speaker=multi_speaker,
    )

    model_id = settings.vertex_hydrogen_model
    location = settings.vertex_location
    url = (
        f"{vertex_api_base(location)}/v1beta1/projects/{project_id}/locations/{location}"
        f"/publishers/google/models/{model_id}:generateContent"
    )
    req_body = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"inlineData": {"mimeType": "video/mp4", "data": video_b64}},
                    {"text": prompt},
                ],
            }
        ],
        "generationConfig": {
            "responseMimeType": "application/json",
            "thinkingConfig": {"thinkingLevel": settings.vertex_thinking_level},
        },
    }

    if log_cb:
        log_cb(
            f"Calling Vertex AI {model_id} (project={project_id}, location={location}, "
            f"thinking={settings.vertex_thinking_level}, payload={len(video_b64) // 1024} KB b64)..."
        )

    resp = vertex_http_json(url, method="POST", payload=req_body, access_token=token, timeout_s=240.0)
    parts = resp.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    content = next((str(p.get("text", "")) for p in parts if p.get("text") and not p.get("thought")), "")
    if not content:
        content = next((str(p.get("text", "")) for p in parts if p.get("text")), "")
    if not content:
        raise RuntimeError(f"Gemini 4 Hydrogen returned no text content: {json.dumps(resp)[:400]}")

    segments, speaker_casting = parse_hydrogen_director_json(content, multi_speaker=multi_speaker)

    raw_usage = resp.get("usageMetadata") or {}
    in_tok = int(raw_usage.get("promptTokenCount", 0) or 0)
    out_tok = int(raw_usage.get("candidatesTokenCount", 0) or 0)
    think_tok = int(raw_usage.get("thoughtsTokenCount", 0) or 0)
    est_usd = round((in_tok * 1.50 + (out_tok + think_tok) * 7.50) / 1_000_000.0, 5)
    wall_s = round(time.monotonic() - t0, 2)

    plan_doc = {
        "model_id": model_id,
        "project": project_id,
        "location": location,
        "thinking_level": settings.vertex_thinking_level,
        "wall_s": wall_s,
        "usage": {
            "prompt_tokens": in_tok,
            "output_tokens": out_tok,
            "thinking_tokens": think_tok,
        },
        "estimated_cost_usd": est_usd,
        "speaker_casting": speaker_casting,
        "segments": [s.model_dump() for s in segments],
    }
    plan_path.write_text(json.dumps(plan_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    if log_cb:
        log_cb(
            f"Gemini 4 Hydrogen directed {len(segments)} pause-aligned clauses "
            f"({len(speaker_casting)} voice casting profile(s)) in {wall_s:.1f}s "
            f"[in={in_tok}, out={out_tok}, think={think_tok}, ~${est_usd:.4f}]."
        )

    return DirectorResult(
        segments=segments,
        speaker_casting=speaker_casting,
        model_id=model_id,
        usage=plan_doc["usage"],
        estimated_cost_usd=est_usd,
        plan_json_path=plan_path,
    )
