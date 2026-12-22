"""Stage 2 — Gemini 4 Hydrogen Director: one native audio+video call returns the whole dub plan."""

from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from libredub.common.hydrogen import generate_json
from libredub.config import Settings
from libredub.stage2_direct.parsing import (
    parse_hydrogen_director_payload,
    parse_hydrogen_speaker_visuals,
    parse_hydrogen_voice_refs,
)
from libredub.stage2_direct.prompts import build_hydrogen_director_prompt
from libredub.stage2_direct.proxies import transcode_director_proxy
from libredub.types import SpeechSegment


@dataclass
class DirectorResult:
    """Everything Stages 3-5 need to know about the clip."""

    segments: list[SpeechSegment]
    speaker_casting: dict[str, str] = field(default_factory=dict)
    speaker_layout: dict[str, float] = field(default_factory=dict)
    speaker_visuals: dict[str, str] = field(default_factory=dict)
    speaker_voice_refs: dict[str, list[float]] = field(default_factory=dict)
    usage: dict[str, int] = field(default_factory=dict)
    estimated_cost_usd: float = 0.0


def run_hydrogen_director(
    source_video: Path,
    director_dir: Path,
    *,
    source_lang: str,
    target_lang: str,
    accent: str,
    accent_style_prompt: str = "",
    multi_speaker: bool = False,
    acoustic_speech_windows: Sequence[tuple[float, float]] | None = None,
    settings: Settings,
    log_cb: Callable[[str], None] | None = None,
) -> DirectorResult:
    """Transcribe, cast, and translate the clip in one call; also writes `director_plan.json` for debugging."""
    log = log_cb or (lambda _msg: None)
    if not settings.has_llm_backend:
        raise RuntimeError(
            "No LLM API configured for Stage 2 Director. Set OPENROUTER_API_KEY (recommended), "
            "LIBREDUB_LLM_BASE_URL / OPENAI_API_KEY, or GOOGLE_CLOUD_PROJECT."
        )
    director_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    proxy_mp4 = director_dir / "hydrogen_proxy.mp4"
    try:
        transcode_director_proxy(source_video, proxy_mp4, ffmpeg_bin=settings.ffmpeg_bin)
        video_b64 = base64.b64encode(proxy_mp4.read_bytes()).decode("ascii")
    finally:
        proxy_mp4.unlink(missing_ok=True)

    prompt = build_hydrogen_director_prompt(
        source_lang=source_lang,
        target_lang=target_lang,
        accent=accent,
        accent_style_prompt=accent_style_prompt,
        multi_speaker=multi_speaker,
        acoustic_speech_windows=acoustic_speech_windows,
    )
    log(
        f"Calling {settings.active_llm_model} ({settings.llm_provider}, thinking={settings.vertex_thinking_level}, "
        f"video proxy {len(video_b64) // 1024} KB b64)..."
    )
    reply = generate_json(
        [{"inlineData": {"mimeType": "video/mp4", "data": video_b64}}, {"text": prompt}],
        settings=settings,
        thinking_level=settings.vertex_thinking_level,
        timeout_s=240.0,
    )
    if not reply.text:
        raise RuntimeError(f"The Stage 2 Director returned no text [{reply.describe()}].")

    segments, casting, layout = parse_hydrogen_director_payload(reply.text, multi_speaker=multi_speaker)
    result = DirectorResult(
        segments=segments,
        speaker_casting=casting,
        speaker_layout=layout,
        speaker_visuals=parse_hydrogen_speaker_visuals(reply.text),
        speaker_voice_refs=parse_hydrogen_voice_refs(reply.text),
        usage=reply.usage,
        estimated_cost_usd=reply.cost_usd,
    )
    wall_s = round(time.monotonic() - t0, 2)
    plan = {
        "provider": settings.llm_provider,
        "model_id": settings.active_llm_model,
        "thinking_level": settings.vertex_thinking_level,
        "wall_s": wall_s,
        "usage": result.usage,
        "estimated_cost_usd": result.estimated_cost_usd,
        "speaker_casting": result.speaker_casting,
        "speaker_layout": result.speaker_layout,
        "speaker_visuals": result.speaker_visuals,
        "speaker_voice_refs": result.speaker_voice_refs,
        "segments": [s.model_dump() for s in segments],
    }
    (director_dir / "director_plan.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log(f"Directed {len(segments)} clauses, {len(casting)} speaker(s) in {wall_s:.1f}s [{reply.describe()}].")
    return result
