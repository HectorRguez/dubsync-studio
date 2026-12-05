"""Stage 3: Duration-Aware, Pause-Aligned Translation.

Supports lightweight local models that fit comfortably on a single 12-16 GB GPU as well
as external OpenAI-compatible endpoints and deterministic JSON overrides:
  1. `local_qwen3_4b` (Default): `Qwen/Qwen3-4B-Instruct-2507` (Apache 2.0, ~8.1 GB FP16 —
     best commercial-safe small local translator with strong regional dialect/idiom fidelity).
  2. `local_qwen3_1_7b`: `Qwen/Qwen3-1.7B` (Apache 2.0, ~3.5 GB FP16, non-thinking mode
     `enable_thinking=False` for ultra-low-VRAM GPUs).
  3. `local_hy_mt_1_8b`: `tencent/HY-MT1.5-1.8B` (1.8B MT specialist;
     Tencent HY Community License).
  4. `openai_compatible`: OpenAI-compatible HTTP API (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`).
  5. `segments_override`: Deterministic JSON override bypassing LLM translation.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, Sequence

import httpx

from app.config import Settings
from app.pipeline.subprocess_utils import PipelineStageError, run_in_venv
from app.schemas import SegmentOverride, SpeechSegment

LOCAL_TRANSLATOR_MODELS: dict[str, str] = {
    "local_qwen3_1_7b": "Qwen/Qwen3-1.7B",
    "local_qwen3_4b": "Qwen/Qwen3-4B-Instruct-2507",
    "local_hy_mt_1_8b": "tencent/HY-MT1.5-1.8B",
}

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

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

_LOCAL_QWEN3_WORKER = r"""
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def _select_dtype() -> torch.dtype:
    if not torch.cuda.is_available():
        return torch.float32
    if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    model_id = cfg["model_id"]
    system_prompt = cfg["system_prompt"]
    user_prompt = cfg["user_prompt"]
    disable_thinking = bool(cfg.get("disable_thinking", True))

    dtype = _select_dtype()
    print(f"Loading lightweight local translator: {model_id} (dtype={dtype})", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto",
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    template_kwargs = {"tokenize": False, "add_generation_prompt": True}
    if disable_thinking:
        try:
            text = tokenizer.apply_chat_template(
                messages,
                enable_thinking=False,
                **template_kwargs,
            )
        except TypeError:
            text = tokenizer.apply_chat_template(messages, **template_kwargs)
    else:
        text = tokenizer.apply_chat_template(messages, **template_kwargs)

    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=2048,
            temperature=0.2,
            top_p=0.8,
            do_sample=True,
        )
    generated = outputs[0][inputs.input_ids.shape[1] :]
    decoded = tokenizer.decode(generated, skip_special_tokens=True)

    Path(sys.argv[2]).write_text(
        json.dumps({"content": decoded}, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
"""

_LOCAL_HY_MT_WORKER = r"""
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def _select_dtype() -> torch.dtype:
    if not torch.cuda.is_available():
        return torch.float32
    if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    model_id = cfg["model_id"]
    target_language = cfg["target_language"]
    accent = cfg["accent"]
    accent_style_prompt = str(cfg.get("accent_style_prompt") or "").strip()
    items = cfg["segments"]

    dtype = _select_dtype()
    print(f"Loading dedicated MT specialist: {model_id} (dtype={dtype})", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto",
    )

    style_clause = f" Delivery & dialect guidance: {accent_style_prompt}." if accent_style_prompt else ""
    translated_items = []
    for seg in items:
        prompt = (
            f"Translate the following spoken segment into natural {target_language} "
            f"({accent}), matching a spoken length of roughly {seg['target_chars_budget']} "
            f"characters, without additional explanation.{style_clause}\n\n{seg['source_text']}"
        )
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer([text], return_tensors="pt").to(model.device)
        inputs.pop("token_type_ids", None)
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.2,
                top_p=0.6,
                repetition_penalty=1.05,
                do_sample=True,
            )
        generated = outputs[0][inputs.input_ids.shape[1] :]
        decoded = tokenizer.decode(generated, skip_special_tokens=True).strip()
        # Take first non-empty line cleanly in case the MT model appends whitespace
        clean_line = " ".join(line.strip() for line in decoded.splitlines() if line.strip())
        translated_items.append({"index": seg["index"], "translated_text": clean_line or seg["source_text"]})

    Path(sys.argv[2]).write_text(
        json.dumps({"segments": translated_items}, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
"""


def resolve_local_translator_model(provider: str, settings: Settings | None = None) -> str:
    """Resolve a local translator preset ID to its Hugging Face model identifier."""
    if provider in LOCAL_TRANSLATOR_MODELS:
        return LOCAL_TRANSLATOR_MODELS[provider]
    if provider == "local_qwen25":
        return LOCAL_TRANSLATOR_MODELS["local_qwen3_4b"]
    if settings is not None and settings.local_llm_model:
        return settings.local_llm_model
    return LOCAL_TRANSLATOR_MODELS["local_qwen3_4b"]


def build_translation_prompts(
    segments: Sequence[SpeechSegment],
    *,
    source_lang: str,
    target_lang: str,
    accent: str,
    accent_style_prompt: str = "",
) -> tuple[str, str]:
    """Construct duration-aware dubbing prompts preserving clause-by-clause speech cadence."""
    cleaned_style = accent_style_prompt.strip()
    style_constraint = (
        f"4. Follow this dialect, idiom, and delivery guidance closely: {cleaned_style}\n"
        '5. Output ONLY valid JSON: {"segments": [{"index": 0, "translated_text": "..."}, ...]}.'
        if cleaned_style
        else '4. Output ONLY valid JSON: {"segments": [{"index": 0, "translated_text": "..."}, ...]}.'
    )
    system_prompt = (
        "You are an expert audiovisual dubbing adaptor. Translate each timed speech clause "
        f"from {source_lang} into natural, idiomatic {target_lang} tailored for {accent}. "
        "CRITICAL CONSTRAINTS:\n"
        "1. Preserve exact segment indices and count.\n"
        "2. Match the target duration of each clause closely (roughly 13-16 characters per second "
        "for natural speech) so lip-sync and pause alignment remain effortless without heavy speed-up.\n"
        "3. Use natural spoken phrasing, pronouns, and regional vocabulary for the specified accent.\n"
        f"{style_constraint}"
    )

    payload = [
        {
            "index": seg.index,
            "speaker_id": seg.speaker_id,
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
    }
    if cleaned_style:
        user_body["accent_style_prompt"] = cleaned_style
    user_body["segments"] = payload
    user_prompt = json.dumps(
        user_body,
        ensure_ascii=False,
        indent=2,
    )
    return system_prompt, user_prompt


def parse_llm_translation_json(raw_content: str, expected_count: int) -> dict[int, str]:
    """Extract segment index -> translated_text mapping from an LLM response."""
    # Strip any accidental <think>...</think> reasoning traces before JSON extraction
    cleaned = _THINK_BLOCK_RE.sub("", raw_content).strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        obj_match = re.search(r"(\{.*\})", cleaned, re.DOTALL)
        if not obj_match:
            raise
        parsed = json.loads(obj_match.group(1))

    items = parsed.get("segments", parsed) if isinstance(parsed, dict) else parsed
    if not isinstance(items, list):
        raise ValueError("Translator response did not contain a JSON list of segments.")

    mapping: dict[int, str] = {}
    for pos, item in enumerate(items):
        if isinstance(item, dict):
            idx = int(item.get("index", pos))
            txt = str(item.get("translated_text") or item.get("text") or "").strip()
            if txt:
                mapping[idx] = txt
        elif isinstance(item, str) and item.strip():
            mapping[pos] = item.strip()

    if len(mapping) < expected_count:
        raise ValueError(
            f"Translator returned {len(mapping)} segments, expected {expected_count}."
        )
    return mapping


def apply_segments_override(overrides: Sequence[SegmentOverride]) -> list[SpeechSegment]:
    """Convert deterministic JSON segment overrides into SpeechSegment records."""
    return [
        SpeechSegment(
            index=idx,
            start=round(item.start, 3),
            end=round(item.end, 3),
            text=item.source_text or item.text,
            speaker_id=item.speaker_id,
            translated_text=item.text.strip(),
        )
        for idx, item in enumerate(overrides)
    ]


def _translate_openai_compatible(
    system_prompt: str,
    user_prompt: str,
    settings: Settings,
) -> str:
    base_url = settings.llm_base_url.rstrip("/")
    headers = {"Content-Type": "application/json"}
    if settings.llm_api_key:
        headers["Authorization"] = f"Bearer {settings.llm_api_key}"

    body = {
        "model": settings.llm_model,
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }

    with httpx.Client(timeout=120.0) as client:
        resp = client.post(f"{base_url}/chat/completions", headers=headers, json=body)
        if resp.status_code >= 400:
            raise PipelineStageError(
                f"LLM API error ({resp.status_code}) at {base_url}: {resp.text[:400]}"
            )
        data = resp.json()
        return data["choices"][0]["message"]["content"]


def run_translation(
    segments: Sequence[SpeechSegment],
    job_dir: Path,
    *,
    source_lang: str,
    target_lang: str,
    accent: str,
    provider: str,
    segments_override: Sequence[SegmentOverride] | None,
    settings: Settings,
    accent_style_prompt: str = "",
    log_cb: Callable[[str], None] | None = None,
) -> list[SpeechSegment]:
    """Produce duration-aware translated segments."""
    trans_dir = job_dir / "translation"
    trans_dir.mkdir(parents=True, exist_ok=True)

    if segments_override:
        if log_cb:
            log_cb(f"Using deterministic segments_override ({len(segments_override)} clauses).")
        out = apply_segments_override(segments_override)
        (trans_dir / "translated_segments.json").write_text(
            json.dumps([s.model_dump() for s in out], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return out

    if not segments:
        return []

    if source_lang.lower() == target_lang.lower():
        if log_cb:
            log_cb("Source and target languages match; keeping original transcript verbatim.")
        out = [seg.model_copy(update={"translated_text": seg.text}) for seg in segments]
        (trans_dir / "translated_segments.json").write_text(
            json.dumps([s.model_dump() for s in out], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return out

    system_prompt, user_prompt = build_translation_prompts(
        segments,
        source_lang=source_lang,
        target_lang=target_lang,
        accent=accent,
        accent_style_prompt=accent_style_prompt,
    )

    if provider in ("local_qwen3_1_7b", "local_qwen3_4b", "local_qwen25"):
        model_id = resolve_local_translator_model(provider, settings)
        if log_cb:
            log_cb(
                f"Translating {len(segments)} clauses locally via {model_id} "
                f"(non-thinking mode enabled)..."
            )
        res = run_in_venv(
            settings.venv_python("asr"),
            _LOCAL_QWEN3_WORKER,
            {
                "model_id": model_id,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "disable_thinking": True,
            },
            log_cb=log_cb,
            stage_label="translate",
        )
        mapping = parse_llm_translation_json(res["content"], expected_count=len(segments))
    elif provider == "local_hy_mt_1_8b":
        model_id = resolve_local_translator_model(provider, settings)
        target_language_name = _LANG_NAMES.get(target_lang.lower(), target_lang)
        if log_cb:
            log_cb(
                f"Translating {len(segments)} clauses locally via {model_id} "
                f"(MT specialist, Tencent HY Community License)..."
            )
        mt_segments = [
            {
                "index": seg.index,
                "source_text": seg.text,
                "target_chars_budget": max(8, int(round(seg.duration * 15.0))),
            }
            for seg in segments
        ]
        res = run_in_venv(
            settings.venv_python("asr"),
            _LOCAL_HY_MT_WORKER,
            {
                "model_id": model_id,
                "target_language": target_language_name,
                "accent": accent,
                "accent_style_prompt": accent_style_prompt,
                "segments": mt_segments,
            },
            log_cb=log_cb,
            stage_label="translate",
        )
        mapping = {
            int(item["index"]): str(item["translated_text"]).strip()
            for item in res["segments"]
        }
    elif provider == "openai_compatible":
        if (
            not settings.llm_api_key
            and "localhost" not in settings.llm_base_url
            and "127.0.0.1" not in settings.llm_base_url
        ):
            raise PipelineStageError(
                "LLM_API_KEY is empty in backend/.env. Set LLM_API_KEY, point LLM_BASE_URL "
                "to a local OpenAI-compatible server, switch to local_qwen3_1_7b / "
                "local_qwen3_4b / local_hy_mt_1_8b, or provide segments_override."
            )
        if log_cb:
            log_cb(
                f"Translating {len(segments)} clauses via {settings.llm_model} ({settings.llm_base_url})..."
            )
        raw_content = _translate_openai_compatible(system_prompt, user_prompt, settings)
        mapping = parse_llm_translation_json(raw_content, expected_count=len(segments))
    elif provider in ("segments_override", "override_only"):
        raise PipelineStageError(
            "translator='segments_override' requires segments_override JSON."
        )
    else:
        raise PipelineStageError(f"Unsupported translator preset: {provider}")

    translated = [
        seg.model_copy(update={"translated_text": mapping[seg.index]}) for seg in segments
    ]

    (trans_dir / "translated_segments.json").write_text(
        json.dumps([s.model_dump() for s in translated], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if log_cb:
        log_cb(f"Translated {len(translated)} clauses tailored for {accent}.")
    return translated
