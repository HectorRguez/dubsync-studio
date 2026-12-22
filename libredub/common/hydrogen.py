"""One place that calls the Director / Vision / Rewrite LLM in JSON mode, extracts text, and prices tokens.

Supports:
  - OpenRouter and any OpenAI-compatible multimodal `/chat/completions` endpoint
    (`OPENROUTER_API_KEY`, `OPENAI_API_KEY`, or `LIBREDUB_LLM_BASE_URL`)
  - Vertex AI (`GOOGLE_CLOUD_PROJECT`, Gemini 4 Hydrogen `generateContent`)

Used by the Stage 2 Director, the Stage 3 duration rewrite, and the Stage 4 vision tiebreak.
"""

from __future__ import annotations

import concurrent.futures
import json
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, TypeVar

from libredub.common.vertex import resolve_gcp_access_token, vertex_api_base, vertex_http_json
from libredub.config import HYDROGEN_USD_PER_M_INPUT, HYDROGEN_USD_PER_M_OUTPUT, Settings

T = TypeVar("T")

_OPENROUTER_HEADERS = {
    "HTTP-Referer": "https://hectorrguez.github.io/libredub/",
    "X-Title": "LibreDub",
}


@dataclass(frozen=True)
class HydrogenReply:
    """Text answer plus token usage of one LLM call."""

    text: str
    prompt_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    cost_usd_override: float | None = None

    @property
    def usage(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "thinking_tokens": self.thinking_tokens,
        }

    @property
    def cost_usd(self) -> float:
        if self.cost_usd_override is not None:
            return round(float(self.cost_usd_override), 5)
        billed_out = self.output_tokens + self.thinking_tokens
        return round(
            (self.prompt_tokens * HYDROGEN_USD_PER_M_INPUT + billed_out * HYDROGEN_USD_PER_M_OUTPUT) / 1_000_000.0, 5
        )

    def describe(self) -> str:
        return (
            f"in={self.prompt_tokens}, out={self.output_tokens}, think={self.thinking_tokens}, ~${self.cost_usd:.4f}"
        )


def hedged_call(fn: Callable[[], T], *, hedge_after_s: float) -> T:
    """Run `fn()` and fire one speculative duplicate if it has not returned within `hedge_after_s`."""
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)
    try:
        first = pool.submit(fn)
        done, _ = concurrent.futures.wait([first], timeout=max(1.0, float(hedge_after_s)))
        if done:
            return first.result()
        pending = {first, pool.submit(fn)}
        last_exc: Exception | None = None
        while pending:
            finished, pending = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
            for fut in finished:
                try:
                    return fut.result()
                except Exception as exc:
                    last_exc = exc
        assert last_exc is not None
        raise last_exc
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def parts_to_openai_content(parts: list[dict]) -> str | list[dict]:
    """Convert Gemini-style `parts` (`text` / `inlineData`) into OpenAI/OpenRouter `messages[].content`."""
    if len(parts) == 1 and "text" in parts[0] and "inlineData" not in parts[0]:
        return str(parts[0]["text"])

    blocks: list[dict] = []
    for part in parts:
        inline = part.get("inlineData")
        if inline:
            mime = str(inline.get("mimeType") or "application/octet-stream").strip()
            data = str(inline.get("data") or "")
            if mime.startswith("image/"):
                blocks.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}})
            elif mime.startswith("video/"):
                blocks.append({"type": "video_url", "video_url": {"url": f"data:{mime};base64,{data}"}})
            elif mime.startswith("audio/"):
                fmt = mime.split("/", 1)[1].split(";", 1)[0].strip() or "wav"
                blocks.append({"type": "input_audio", "input_audio": {"data": data, "format": fmt}})
            else:
                blocks.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}})
        if part.get("text"):
            blocks.append({"type": "text", "text": str(part["text"])})
    return blocks


def openai_http_json(
    url: str,
    *,
    payload: dict,
    api_key: str = "",
    timeout_s: float = 120.0,
    max_retries: int = 4,
    extra_headers: dict[str, str] | None = None,
) -> dict:
    """POST JSON to an OpenRouter / OpenAI-compatible endpoint with bounded retry on transient errors."""
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"
    if extra_headers:
        headers.update(extra_headers)
    data = json.dumps(payload).encode("utf-8")

    last_err: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="replace").strip()
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                delay = min(15.0, (1.5 * (2**attempt)) + random.uniform(0.0, 0.5))
                time.sleep(delay)
                last_err = RuntimeError(f"OpenAI-compatible API error ({exc.code}): {body[:600]}")
                continue
            raise RuntimeError(f"OpenAI-compatible API error ({exc.code}): {body[:800]}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(min(10.0, 1.0 * (2**attempt)))
                continue
            raise RuntimeError(f"OpenAI-compatible API network error: {exc}") from exc

    raise RuntimeError(f"OpenAI-compatible API request failed after {max_retries} attempts: {last_err}")


def _extract_openai_text(resp: dict) -> str:
    choices = resp.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") != "thinking")
    return ""


def _generate_json_openai(
    parts: list[dict],
    *,
    settings: Settings,
    thinking_level: str,
    timeout_s: float,
    hedge_after_s: float | None,
) -> HydrogenReply:
    url = f"{settings.effective_llm_base_url}/chat/completions"
    body: dict = {
        "model": settings.active_llm_model,
        "messages": [{"role": "user", "content": parts_to_openai_content(parts)}],
        "response_format": {"type": "json_object"},
    }
    effort = (thinking_level or "").strip().lower()
    if settings.is_openrouter and effort in ("low", "medium", "high"):
        body["reasoning"] = {"effort": effort}
    extra_headers = _OPENROUTER_HEADERS if settings.is_openrouter else None

    def _call() -> dict:
        try:
            return openai_http_json(
                url,
                payload=body,
                api_key=settings.llm_api_key,
                timeout_s=timeout_s,
                extra_headers=extra_headers,
            )
        except RuntimeError as exc:
            # Strict third-party OpenAI-compatible servers occasionally reject `response_format` or `reasoning`.
            msg = str(exc).lower()
            if "(400)" in msg and ("response_format" in msg or "reasoning" in msg):
                fallback = {k: v for k, v in body.items() if k not in ("response_format", "reasoning")}
                return openai_http_json(
                    url,
                    payload=fallback,
                    api_key=settings.llm_api_key,
                    timeout_s=timeout_s,
                    extra_headers=extra_headers,
                )
            raise

    resp = _call() if hedge_after_s is None else hedged_call(_call, hedge_after_s=hedge_after_s)
    usage = resp.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
    completion_tokens = int(usage.get("completion_tokens", 0) or 0)
    reasoning_tokens = int(details.get("reasoning_tokens", 0) or 0)
    output_tokens = max(0, completion_tokens - reasoning_tokens)
    raw_cost = usage.get("cost")
    cost_override = float(raw_cost) if isinstance(raw_cost, (int, float)) else None
    return HydrogenReply(
        text=_extract_openai_text(resp),
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        thinking_tokens=reasoning_tokens,
        cost_usd_override=cost_override,
    )


def generate_json(
    parts: list[dict],
    *,
    settings: Settings,
    thinking_level: str,
    timeout_s: float,
    hedge_after_s: float | None = None,
) -> HydrogenReply:
    """Send `parts` in JSON mode via OpenRouter / OpenAI-compatible API or Vertex AI.

    `reply.text` is empty when the model answered without text. `hedge_after_s` cuts tail latency on small calls.
    """
    provider = settings.llm_provider
    if provider == "openai":
        return _generate_json_openai(
            parts,
            settings=settings,
            thinking_level=thinking_level,
            timeout_s=timeout_s,
            hedge_after_s=hedge_after_s,
        )
    if provider != "vertex":
        raise RuntimeError(
            "No LLM API configured. Set OPENROUTER_API_KEY (recommended), "
            "LIBREDUB_LLM_BASE_URL / OPENAI_API_KEY, or GOOGLE_CLOUD_PROJECT."
        )

    project_id = settings.google_cloud_project.strip()
    token = resolve_gcp_access_token(settings.vertex_access_token)
    location = settings.vertex_location
    url = (
        f"{vertex_api_base(location)}/v1beta1/projects/{project_id}/locations/{location}"
        f"/publishers/google/models/{settings.vertex_hydrogen_model}:generateContent"
    )
    body = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "thinkingConfig": {"thinkingLevel": thinking_level},
        },
    }

    def _call() -> dict:
        return vertex_http_json(url, method="POST", payload=body, access_token=token, timeout_s=timeout_s)

    resp = _call() if hedge_after_s is None else hedged_call(_call, hedge_after_s=hedge_after_s)

    reply_parts = resp.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    texts = [p for p in reply_parts if p.get("text")]
    answer: dict = next((p for p in texts if not p.get("thought")), texts[0] if texts else {})
    usage = resp.get("usageMetadata") or {}
    return HydrogenReply(
        text=str(answer.get("text") or ""),
        prompt_tokens=int(usage.get("promptTokenCount", 0) or 0),
        output_tokens=int(usage.get("candidatesTokenCount", 0) or 0),
        thinking_tokens=int(usage.get("thoughtsTokenCount", 0) or 0),
    )
