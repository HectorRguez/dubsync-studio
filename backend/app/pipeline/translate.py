"""Stage 3: Duration-Aware, Pause-Aligned Translation.

Supports:
  1. Direct JSON `segments_override` for deterministic reproduction / manual script polishing.
  2. OpenAI-compatible HTTP APIs (configured via backend/.env: LLM_BASE_URL, LLM_API_KEY, LLM_MODEL).
  3. Local `Qwen2.5-7B-Instruct` inside the isolated `asr` / transformers venv.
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

_LOCAL_QWEN_WORKER = r"""
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    model_id = cfg["model_id"]
    system_prompt = cfg["system_prompt"]
    user_prompt = cfg["user_prompt"]

    print(f"Loading local translator model: {model_id}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=2048, temperature=0.2, do_sample=True)
    generated = outputs[0][inputs.input_ids.shape[1] :]
    decoded = tokenizer.decode(generated, skip_special_tokens=True)

    Path(sys.argv[2]).write_text(json.dumps({"content": decoded}, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
"""


def build_translation_prompts(
    segments: Sequence[SpeechSegment],
    *,
    source_lang: str,
    target_lang: str,
    accent: str,
) -> tuple[str, str]:
    """Construct duration-aware dubbing prompts preserving clause-by-clause speech cadence."""
    system_prompt = (
        "You are an expert audiovisual dubbing adaptor. Translate each timed speech clause "
        f"from {source_lang} into natural, idiomatic {target_lang} tailored for {accent}. "
        "CRITICAL CONSTRAINTS:\n"
        "1. Preserve exact segment indices and count.\n"
        "2. Match the target duration of each clause closely (roughly 13-16 characters per second "
        "for natural speech) so lip-sync and pause alignment remain effortless without heavy speed-up.\n"
        "3. Use natural spoken phrasing for the specified regional accent.\n"
        "4. Output ONLY valid JSON: {\"segments\": [{\"index\": 0, \"translated_text\": \"...\"}, ...]}."
    )

    payload = [
        {
            "index": seg.index,
            "start_s": round(seg.start, 2),
            "end_s": round(seg.end, 2),
            "duration_s": round(seg.duration, 2),
            "target_chars_budget": max(8, int(round(seg.duration * 15.0))),
            "source_text": seg.text,
        }
        for seg in segments
    ]
    user_prompt = json.dumps(
        {
            "source_lang": source_lang,
            "target_lang": target_lang,
            "accent": accent,
            "segments": payload,
        },
        ensure_ascii=False,
        indent=2,
    )
    return system_prompt, user_prompt


def parse_llm_translation_json(raw_content: str, expected_count: int) -> dict[int, str]:
    """Extract segment index -> translated_text mapping from an LLM response."""
    cleaned = raw_content.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)

    parsed = json.loads(cleaned)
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
    )

    if provider == "local_qwen25":
        if log_cb:
            log_cb(f"Translating {len(segments)} clauses locally via {settings.local_llm_model}...")
        res = run_in_venv(
            settings.venv_python("asr"),
            _LOCAL_QWEN_WORKER,
            {
                "model_id": settings.local_llm_model,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            },
            log_cb=log_cb,
            stage_label="translate",
        )
        raw_content = res["content"]
    elif provider == "openai_compatible":
        if not settings.llm_api_key and "localhost" not in settings.llm_base_url and "127.0.0.1" not in settings.llm_base_url:
            raise PipelineStageError(
                "LLM_API_KEY is empty in backend/.env. Set LLM_API_KEY, point LLM_BASE_URL "
                "to a local OpenAI-compatible server, switch to local_qwen25, or provide segments_override."
            )
        if log_cb:
            log_cb(
                f"Translating {len(segments)} clauses via {settings.llm_model} ({settings.llm_base_url})..."
            )
        raw_content = _translate_openai_compatible(system_prompt, user_prompt, settings)
    else:
        raise PipelineStageError(
            "translation_provider='override_only' requires segments_override JSON."
        )

    mapping = parse_llm_translation_json(raw_content, expected_count=len(segments))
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
