"""One place that calls Gemini 4 Hydrogen (`generateContent`), extracts its text, and prices the tokens.

Used by the Stage 2 Director, the Stage 3 duration rewrite, and the Stage 4 vision tiebreak.
"""

from __future__ import annotations

import concurrent.futures
from dataclasses import dataclass
from typing import Callable, TypeVar

from libredub.common.vertex import resolve_gcp_access_token, vertex_api_base, vertex_http_json
from libredub.config import HYDROGEN_USD_PER_M_INPUT, HYDROGEN_USD_PER_M_OUTPUT, Settings

T = TypeVar("T")


@dataclass(frozen=True)
class HydrogenReply:
    """Text answer plus token usage of one Hydrogen call."""

    text: str
    prompt_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0

    @property
    def usage(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "thinking_tokens": self.thinking_tokens,
        }

    @property
    def cost_usd(self) -> float:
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


def generate_json(
    parts: list[dict],
    *,
    settings: Settings,
    thinking_level: str,
    timeout_s: float,
    hedge_after_s: float | None = None,
) -> HydrogenReply:
    """Send `parts` to Hydrogen in JSON mode. `reply.text` is empty when the model answered without text.

    `hedge_after_s` cuts tail latency on small calls. A hedged duplicate is billed by Vertex but only the
    winning reply is counted in `HydrogenReply`.
    """
    project_id = settings.google_cloud_project.strip()
    if not project_id:
        raise RuntimeError("GOOGLE_CLOUD_PROJECT must be set (environment or .env) for Gemini 4 Hydrogen calls.")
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
