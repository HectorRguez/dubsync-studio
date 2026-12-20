"""Stage 3 — Vertex AI native anchor voice creation, cleanup, and WAV decoding."""

from __future__ import annotations

import concurrent.futures
import re
import time
import uuid
import wave
from pathlib import Path
from typing import Callable, Sequence

from dubsync.common.vertex import (
    resolve_bcp47_language_code,
    resolve_gcp_access_token,
    vertex_api_base,
    vertex_http_json,
)
from dubsync.config import Settings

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
    if not ids :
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
    if not speaker_casting :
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



def _safe_speaker_key(speaker_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", (speaker_id or "SPEAKER_00").strip()).strip("_")
    return cleaned or "SPEAKER_00"


