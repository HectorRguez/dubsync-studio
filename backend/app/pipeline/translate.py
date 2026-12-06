"""Stage 3: Unified Multimodal Director powered by Google Gemma 4 E4B (`google/gemma-4-E4B-it`).

Single commercial-safe engine (Apache 2.0, ungated, ~16.5 GB BF16, `transformers>=5.x`):
  - Ingests 4 annotated keyframes (`[LEFT]` / `[RIGHT]`) + 16 kHz WAV audio + pre-segmented turns
  - Outputs in ONE multimodal pass:
      1. Visually verified speaker attribution (`speaker_id` + `speaker_slot`: `left` | `right` | `auto`)
      2. Per-speaker `VoiceDesign` casting instructions tailored to visual age/gender/delivery + accent
      3. Visually grounded, duration-matched target-language translations

Also supports optional human-in-the-loop `segments_override` JSON for deterministic edited turns.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from app.config import Settings
from app.pipeline.audio_utils import probe_media_duration, run_ffmpeg
from app.pipeline.subprocess_utils import run_in_venv
from app.schemas import FaceSlot, SegmentOverride, SpeechSegment

GEMMA4_MODEL_ID = "google/gemma-4-E4B-it"
KEYFRAME_FRACTIONS: tuple[float, float, float, float] = (0.15, 0.40, 0.65, 0.85)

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
    "ru": "Russian",
}

_THINK_BLOCK_RE = re.compile(r"<(?:think|thought)>.*?</(?:think|thought)>", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class DirectorResult:
    """Unified output of Stage 3 Gemma 4 Multimodal Director."""

    segments: list[SpeechSegment]
    speaker_casting: dict[str, str] = field(default_factory=dict)
    keyframes: list[Path] = field(default_factory=list)
    model_id: str = GEMMA4_MODEL_ID


_GEMMA4_DIRECTOR_WORKER = r"""
import json
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw
import transformers


def _annotate_keyframe(image_path: Path, multi_speaker: bool) -> Image.Image:
    img = Image.open(image_path).convert("RGB")
    # Cap resolution to 768px wide for crisp visual context within fast token budgets
    max_w = 768
    if img.width > max_w:
        scale = max_w / float(img.width)
        img = img.resize((max_w, max(1, int(round(img.height * scale)))), Image.LANCZOS)

    if multi_speaker:
        draw = ImageDraw.Draw(img)
        w, h = img.size
        mid_x = w // 2
        # Subtle center divider + clear [LEFT] / [RIGHT] badges for multimodal speaker grounding
        draw.line([(mid_x, 0), (mid_x, h)], fill=(255, 255, 255), width=2)
        draw.rectangle([(10, 10), (96, 36)], fill=(15, 23, 42))
        draw.text((22, 17), "[LEFT]", fill=(56, 189, 248))
        draw.rectangle([(w - 104, 10), (w - 10, 36)], fill=(15, 23, 42))
        draw.text((w - 92, 17), "[RIGHT]", fill=(52, 211, 153))

    return img


def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    model_id = cfg["model_id"]
    keyframe_paths = [Path(p) for p in cfg["keyframe_paths"]]
    audio_16k = cfg["audio_16k"]
    system_prompt = cfg["system_prompt"]
    user_prompt = cfg["user_prompt"]
    multi_speaker = bool(cfg.get("multi_speaker", False))

    dtype = (
        torch.bfloat16
        if (torch.cuda.is_available() and getattr(torch.cuda, "is_bf16_supported", lambda: False)())
        else (torch.float16 if torch.cuda.is_available() else torch.float32)
    )
    print(f"Loading Gemma 4 Multimodal Director: {model_id} (Apache 2.0, dtype={dtype})...", flush=True)

    processor = transformers.AutoProcessor.from_pretrained(model_id)
    model_cls = getattr(
        transformers,
        "AutoModelForMultimodalLM",
        getattr(transformers, "AutoModelForImageTextToText", transformers.AutoModelForCausalLM),
    )
    model = model_cls.from_pretrained(
        model_id,
        dtype=dtype,
        device_map="auto",
    )

    user_content: list[dict] = []
    for kf_path in keyframe_paths:
        if kf_path.exists():
            user_content.append({"type": "image", "image": _annotate_keyframe(kf_path, multi_speaker)})
    if audio_16k and Path(audio_16k).exists():
        user_content.append({"type": "audio", "audio": audio_16k})
    user_content.append({"type": "text", "text": user_prompt})

    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": user_content},
    ]

    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    input_len = inputs["input_ids"].shape[-1]
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=2048,
            do_sample=False,
        )

    generated = outputs[0][input_len:]
    decoded = processor.decode(generated, skip_special_tokens=True)

    Path(sys.argv[2]).write_text(
        json.dumps({"content": decoded, "model_id": model_id}, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
"""


def extract_director_keyframes(
    source_video: Path,
    keyframes_dir: Path,
    *,
    total_duration_s: float | None = None,
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
) -> list[Path]:
    """Extract 4 evenly spaced keyframes from `source_video` for Gemma 4 multimodal direction."""
    keyframes_dir.mkdir(parents=True, exist_ok=True)
    dur = total_duration_s or probe_media_duration(source_video, ffprobe_bin=ffprobe_bin)
    dur = max(0.5, dur)

    frames: list[Path] = []
    for idx, frac in enumerate(KEYFRAME_FRACTIONS):
        ts = min(max(0.05, dur * frac), max(0.05, dur - 0.05))
        out_png = keyframes_dir / f"keyframe_{idx:02d}.png"
        run_ffmpeg(
            [
                "-ss",
                f"{ts:.3f}",
                "-i",
                str(source_video),
                "-frames:v",
                "1",
                "-q:v",
                "2",
                str(out_png),
            ],
            ffmpeg_bin=ffmpeg_bin,
        )
        if out_png.exists():
            frames.append(out_png)
    return frames


def build_director_prompts(
    segments: Sequence[SpeechSegment],
    *,
    source_lang: str,
    target_lang: str,
    accent: str,
    accent_style_prompt: str = "",
    multi_speaker: bool = False,
) -> tuple[str, str]:
    """Build multimodal director prompts for Gemma 4 E4B (speaker verify + casting + duration MT)."""
    src_name = _LANG_NAMES.get(source_lang.lower(), source_lang)
    tgt_name = _LANG_NAMES.get(target_lang.lower(), target_lang)
    cleaned_style = accent_style_prompt.strip()

    speaker_rule = (
        "1. Visually inspect the 4 [LEFT]/[RIGHT] annotated keyframes alongside the 16 kHz audio to "
        "verify which on-screen speaker delivers each timed clause. Assign `speaker_id` "
        "(`SPEAKER_00`, `SPEAKER_01`, ...) and `speaker_slot` (`left` or `right`).\n"
        if multi_speaker
        else "1. Inspect the 4 keyframes and 16 kHz audio to observe the speaker's age, gender, "
        "vocal warmth, and delivery style. Keep `speaker_id` as `SPEAKER_00` and `speaker_slot` as `auto`.\n"
    )
    style_rule = (
        f"5. Follow this custom dialect, idiom, and delivery guidance closely: {cleaned_style}\n"
        if cleaned_style
        else ""
    )

    system_prompt = (
        "You are DubSync Studio's Multimodal Dubbing Director. You receive 4 video keyframes, "
        "the 16 kHz vocals audio track, and pre-segmented timed ASR clauses.\n"
        f"Your job is to adapt the clip from {src_name} into natural, idiomatic {tgt_name} "
        f"tailored for {accent}, while casting each speaker's voice.\n"
        "CRITICAL CONSTRAINTS:\n"
        f"{speaker_rule}"
        "2. Provide `speaker_casting`: a concise English VoiceDesign instruction for each speaker_id "
        f"describing gender, age range, vocal timbre, energy, and native {accent} delivery.\n"
        "3. Preserve exact segment indices and count.\n"
        "4. Match each clause's spoken duration closely (~13-16 characters/second) using natural "
        f"spoken {accent} vocabulary so lip-sync requires minimal tempo adjustment.\n"
        f"{style_rule}"
        "Output ONLY valid JSON matching this exact schema:\n"
        '{\n'
        '  "speaker_casting": {"SPEAKER_00": "Warm adult male native speaker..."},\n'
        '  "segments": [\n'
        '    {"index": 0, "speaker_id": "SPEAKER_00", "speaker_slot": "left", "translated_text": "..."}\n'
        '  ]\n'
        '}'
    )

    payload = [
        {
            "index": seg.index,
            "initial_speaker_id": seg.speaker_id,
            "initial_speaker_slot": seg.speaker_slot,
            "start_s": round(seg.start, 2),
            "end_s": round(seg.end, 2),
            "duration_s": round(seg.duration, 2),
            "target_chars_budget": max(8, int(round(seg.duration * 15.0))),
            "source_text": seg.text,
        }
        for seg in segments
    ]
    user_body: dict[str, object] = {
        "source_lang": source_lang,
        "target_lang": target_lang,
        "accent": accent,
        "multi_speaker": multi_speaker,
        "segments": payload,
    }
    if cleaned_style:
        user_body["accent_style_prompt"] = cleaned_style

    return system_prompt, json.dumps(user_body, ensure_ascii=False, indent=2)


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


def _normalize_slot(raw_slot: object, default_slot: FaceSlot) -> FaceSlot:
    val = str(raw_slot or "").strip().lower()
    if val in ("left", "l", "speaker_left"):
        return "left"
    if val in ("right", "r", "speaker_right"):
        return "right"
    if val == "auto":
        return "auto"
    return default_slot


def parse_director_json(
    raw_content: str,
    segments: Sequence[SpeechSegment],
    *,
    multi_speaker: bool = False,
) -> tuple[list[SpeechSegment], dict[str, str]]:
    """Parse Gemma 4 Multimodal Director JSON into updated SpeechSegments + speaker_casting."""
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
        raise ValueError("Gemma 4 Director response did not contain a JSON object or list.")

    if not isinstance(items, list):
        raise ValueError("Gemma 4 Director 'segments' field must be a JSON list.")

    by_index: dict[int, dict[str, object]] = {}
    for pos, item in enumerate(items):
        if isinstance(item, dict):
            idx = int(item.get("index", pos))
            by_index[idx] = item
        elif isinstance(item, str) and item.strip():
            by_index[pos] = {"index": pos, "translated_text": item.strip()}

    if len(by_index) < len(segments):
        raise ValueError(
            f"Gemma 4 Director returned {len(by_index)} segments, expected {len(segments)}."
        )

    updated: list[SpeechSegment] = []
    for seg in segments:
        entry = by_index.get(seg.index)
        if not entry:
            raise ValueError(f"Gemma 4 Director omitted segment index {seg.index}.")
        translated = str(entry.get("translated_text") or entry.get("text") or "").strip()
        if not translated:
            raise ValueError(f"Gemma 4 Director returned empty translation for segment {seg.index}.")

        spk_id = str(entry.get("speaker_id") or seg.speaker_id or "SPEAKER_00").strip() or "SPEAKER_00"
        slot: FaceSlot = (
            _normalize_slot(entry.get("speaker_slot"), seg.speaker_slot)
            if multi_speaker
            else "auto"
        )
        updated.append(
            seg.model_copy(
                update={
                    "speaker_id": spk_id,
                    "speaker_slot": slot,
                    "translated_text": translated,
                }
            )
        )

    return updated, speaker_casting


def parse_llm_translation_json(raw_content: str, expected_count: int) -> dict[int, str]:
    """Convenience helper returning `{index: translated_text}` from Director JSON."""
    stub_segments = [
        SpeechSegment(index=i, start=float(i), end=float(i + 1), text=f"seg_{i}")
        for i in range(expected_count)
    ]
    updated, _ = parse_director_json(raw_content, stub_segments, multi_speaker=False)
    return {seg.index: seg.translated_text or "" for seg in updated}


def apply_segments_override(overrides: Sequence[SegmentOverride]) -> list[SpeechSegment]:
    """Convert human-in-the-loop JSON segment overrides into SpeechSegment records."""
    return [
        SpeechSegment(
            index=idx,
            start=round(item.start, 3),
            end=round(item.end, 3),
            text=item.source_text or item.text,
            speaker_id=item.speaker_id,
            speaker_slot=item.speaker_slot,
            translated_text=item.text.strip(),
        )
        for idx, item in enumerate(overrides)
    ]


def run_multimodal_director(
    segments: Sequence[SpeechSegment],
    job_dir: Path,
    *,
    source_video: Path,
    vocals_16k_wav: Path | None,
    source_lang: str,
    target_lang: str,
    accent: str,
    segments_override: Sequence[SegmentOverride] | None,
    settings: Settings,
    accent_style_prompt: str = "",
    multi_speaker: bool = False,
    total_duration_s: float | None = None,
    log_cb: Callable[[str], None] | None = None,
) -> DirectorResult:
    """Run Stage 3 Unified Multimodal Director (`google/gemma-4-E4B-it`, Apache 2.0)."""
    trans_dir = job_dir / "translation"
    trans_dir.mkdir(parents=True, exist_ok=True)

    if segments_override:
        if log_cb:
            log_cb(
                f"Using human-in-the-loop segments_override ({len(segments_override)} edited turns)."
            )
        out = apply_segments_override(segments_override)
        (trans_dir / "director_output.json").write_text(
            json.dumps(
                {"model_id": "segments_override", "speaker_casting": {}, "segments": [s.model_dump() for s in out]},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return DirectorResult(segments=out, speaker_casting={}, keyframes=[], model_id="segments_override")

    if not segments:
        return DirectorResult(segments=[], speaker_casting={}, keyframes=[], model_id=settings.gemma4_model_id)

    keyframes = extract_director_keyframes(
        source_video,
        trans_dir / "keyframes",
        total_duration_s=total_duration_s,
        ffmpeg_bin=settings.ffmpeg_bin,
        ffprobe_bin=settings.ffprobe_bin,
    )

    system_prompt, user_prompt = build_director_prompts(
        segments,
        source_lang=source_lang,
        target_lang=target_lang,
        accent=accent,
        accent_style_prompt=accent_style_prompt,
        multi_speaker=multi_speaker,
    )

    if log_cb:
        log_cb(
            f"Running Unified Multimodal Director ({settings.gemma4_model_id}, Apache 2.0) "
            f"with {len(keyframes)} keyframes + 16 kHz WAV audio + {len(segments)} clauses..."
        )

    res = run_in_venv(
        settings.venv_python("gemma4"),
        _GEMMA4_DIRECTOR_WORKER,
        {
            "model_id": settings.gemma4_model_id,
            "keyframe_paths": [str(kf) for kf in keyframes],
            "audio_16k": str(vocals_16k_wav) if vocals_16k_wav else "",
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "multi_speaker": multi_speaker,
        },
        log_cb=log_cb,
        stage_label="gemma4_director",
    )

    directed_segments, speaker_casting = parse_director_json(
        res["content"],
        segments,
        multi_speaker=multi_speaker,
    )

    (trans_dir / "director_output.json").write_text(
        json.dumps(
            {
                "model_id": settings.gemma4_model_id,
                "speaker_casting": speaker_casting,
                "segments": [s.model_dump() for s in directed_segments],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    if log_cb:
        log_cb(
            f"Gemma 4 directed {len(directed_segments)} clauses for {accent} "
            f"with {len(speaker_casting)} speaker casting profile(s)."
        )

    return DirectorResult(
        segments=directed_segments,
        speaker_casting=speaker_casting,
        keyframes=keyframes,
        model_id=settings.gemma4_model_id,
    )
