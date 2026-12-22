"""Stage 3a (Vertex) — one short native target-language anchor line per speaker.

Per speaker, in parallel: create a prompted voice -> speak one line -> trim and pace it -> delete the voice.
"""

from __future__ import annotations

import base64
import concurrent.futures
import re
import threading
import time
import uuid
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from libredub.common.vertex import (
    resolve_bcp47_language_code,
    resolve_gcp_access_token,
    vertex_api_base,
    vertex_http_json,
)
from libredub.config import TTS_USD_PER_M_AUDIO, TTS_USD_PER_M_INPUT, Settings
from libredub.stage2_direct.parsing import estimate_speech_units, get_speech_pace
from libredub.stage3_voice.batching import TTSBatch, select_speaker_anchor_text
from libredub.stage3_voice.timing import calibrate_anchor_pace, trim_tts_silence, wav_duration

# Balanced conversational baseline pace that still allows expressive emotional modulation
# via `speechMetadata.style`, while avoiding artificial slow-motion drags or long dead pauses.
VOICE_PACE_PROMPT = (
    "Speaks with a natural, balanced conversational baseline pace that modulates expressively "
    "with emotional direction; avoids artificial slow-motion drags or long dead pauses inside a sentence."
)


@dataclass
class NativeAnchors:
    """`{speaker_id: (wav, spoken_text)}` plus what Vertex charged for them."""

    by_speaker: dict[str, tuple[Path, str]] = field(default_factory=dict)
    cost_usd: float = 0.0


class _VertexVoices:
    """Minimal Vertex AI voice client: create, speak, delete."""

    def __init__(self, settings: Settings, *, target_lang: str, accent: str, log: Callable[[str], None]) -> None:
        project_id = settings.google_cloud_project.strip()
        if not project_id:
            raise RuntimeError("GOOGLE_CLOUD_PROJECT must be set (environment or .env) for Stage 3 voices.")
        self._token = resolve_gcp_access_token(settings.vertex_access_token)
        base = (
            f"{vertex_api_base(settings.vertex_location)}/v1beta1/projects/{project_id}"
            f"/locations/{settings.vertex_location}"
        )
        self._voices_url = f"{base}/voices"
        self._synth_url = f"{base}/publishers/google/models/{settings.vertex_tts_model}:generateContent"
        self._lang = resolve_bcp47_language_code(target_lang, accent)
        self._accent = accent
        self._log = log
        self._run_tag = uuid.uuid4().hex[:8]
        self._lock = threading.Lock()
        self._usd = 0.0

    @property
    def cost_usd(self) -> float:
        return round(self._usd, 5)

    def _bill(self, usage: dict | None) -> None:
        u = usage or {}
        usd = (
            int(u.get("promptTokenCount", 0) or 0) * TTS_USD_PER_M_INPUT
            + int(u.get("candidatesTokenCount", 0) or 0) * TTS_USD_PER_M_AUDIO
        ) / 1_000_000.0
        with self._lock:
            self._usd += usd

    def create(self, speaker_id: str, casting: str, accent_style_prompt: str) -> str:
        """Create a prompted voice. The third try falls back to a generic native voice."""
        prompt = build_voice_design_prompt(self._accent, accent_style_prompt, casting)
        generic = build_voice_design_prompt(self._accent)
        for attempt in range(3):
            try:
                created = vertex_http_json(
                    self._voices_url,
                    method="POST",
                    payload={
                        "store": True,
                        "voice": {
                            "type": "VOICE_TYPE_PROMPTED",
                            "displayName": f"libredub-{self._run_tag}-{safe_speaker_key(speaker_id).lower()}-{attempt}",
                            "languageCode": self._lang,
                            "prompted": {"input": prompt if attempt < 2 else generic},
                        },
                    },
                    access_token=self._token,
                    timeout_s=90.0,
                )
                break
            except RuntimeError as exc:
                msg = str(exc).lower()
                transient = any(
                    t in msg
                    for t in ("voice generation did not complete", "vertex ai error (500)", "internal error")
                )
                if not transient or attempt == 2:
                    raise
                self._log(f"[{speaker_id}] Vertex CreateVoice retry {attempt + 1}/2 after a transient error...")
                time.sleep(0.5)
        self._bill(created.get("usage"))
        voice_id = str(created.get("id") or "").strip()
        if not voice_id:
            raise RuntimeError(f"Vertex AI CreateVoice returned no voice ID for {speaker_id}: {created}")
        return voice_id

    def speak(self, voice_id: str, text: str, style: str, *, target_s: float, out_wav: Path) -> Path:
        """Synthesize one line; retries runaway takes and keeps the shortest one."""
        limit_s = max(target_s * 2.4, target_s + 5.0)
        best: tuple[float, bytes] | None = None
        for attempt in range(3):
            prompt = f"{text}." if attempt > 0 and text[-1:] not in ".!?" else text
            res = vertex_http_json(
                self._synth_url,
                method="POST",
                payload={
                    "contents": [{"role": "user", "parts": [{"text": prompt, "speechMetadata": {"style": style}}]}],
                    "generationConfig": {
                        "responseModalities": ["AUDIO"],
                        "speechConfig": {"languageCode": self._lang, "voiceConfig": {"voice": voice_id}},
                    },
                },
                access_token=self._token,
                timeout_s=90.0,
            )
            self._bill(res.get("usageMetadata"))
            parts = res.get("candidates", [{}])[0].get("content", {}).get("parts", [])
            inline = next((p["inlineData"] for p in parts if (p.get("inlineData") or {}).get("data")), None)
            if inline is None:
                raise RuntimeError("Vertex AI TTS returned no audio for a speaker anchor.")
            write_vertex_audio_payload(
                base64.b64decode(inline["data"]), str(inline.get("mimeType") or "audio/wav"), out_wav
            )
            dur = wav_duration(out_wav)
            if best is None or dur < best[0]:
                best = (dur, out_wav.read_bytes())
            if dur <= limit_s:
                break
            self._log(f"Runaway anchor take ({dur:.1f}s, limit {limit_s:.1f}s), retry {attempt + 1}/3...")
        assert best is not None
        out_wav.write_bytes(best[1])
        return out_wav

    def delete(self, voice_id: str) -> None:
        """Best effort: a leftover voice is only clutter, never a reason to fail the dub."""
        try:
            vertex_http_json(
                f"{self._voices_url}/{voice_id}",
                method="DELETE",
                access_token=self._token,
                timeout_s=30.0,
                max_retries=2,
            )
        except Exception as exc:
            self._log(f"Warning: failed to delete Vertex AI voice {voice_id}: {exc}")


def anchor_speaking_rate(batches: Sequence[TTSBatch], *, source_lang: str, target_lang: str) -> float:
    """Target anchor pace (units/s): the language baseline scaled by how fast this actor really speaks.

    Drama 3 copies the cadence of its reference, so a slow anchor would slow down every line of the speaker.
    """
    base = get_speech_pace(target_lang).units_per_s
    mult = 1.05  # slightly crisp conversational baseline for natural dubbing
    src = (source_lang or "").strip().lower()
    if src:
        spoken = [s for b in batches for s in b.segments if s.duration >= 0.40 and (s.text or "").strip()]
        units = sum(estimate_speech_units(s.text, src) for s in spoken)
        secs = sum(float(s.duration) for s in spoken)
        if secs >= 2.0 and units >= 5.0:
            mult = max(0.95, min(1.25, (units / secs) / get_speech_pace(src).units_per_s))
    return round(base * mult, 2)


def build_native_anchors(
    batches_by_speaker: dict[str, list[TTSBatch]],
    out_dir: Path,
    *,
    speaker_casting: dict[str, str],
    source_lang: str,
    target_lang: str,
    accent: str,
    accent_style_prompt: str,
    settings: Settings,
    log: Callable[[str], None],
) -> NativeAnchors:
    """Build every speaker's native anchor in parallel (each speaker waits only for its own voice)."""
    if not batches_by_speaker:
        return NativeAnchors()
    voices = _VertexVoices(settings, target_lang=target_lang, accent=accent, log=log)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_rate = get_speech_pace(target_lang).units_per_s

    def _one(item: tuple[str, list[TTSBatch]]) -> tuple[str, tuple[Path, str]]:
        spk, batches = item
        t0 = time.monotonic()
        text = select_speaker_anchor_text(batches, target_lang)
        rate = anchor_speaking_rate(batches, source_lang=source_lang, target_lang=target_lang)
        units = estimate_speech_units(text, target_lang)
        pace_word = "Brisk, energetic natural" if rate >= base_rate * 1.05 else "Natural, steady"
        key = safe_speaker_key(spk)
        voice_id = voices.create(spk, speaker_casting.get(spk, ""), accent_style_prompt)
        try:
            raw = voices.speak(
                voice_id,
                text,
                f"{pace_word} conversational pace, crisp articulation, no slow drags or long pauses",
                target_s=max(3.0, min(9.0, units / max(1.0, rate))),
                out_wav=out_dir / f"raw_anchor_{key}.wav",
            )
        finally:
            # Non-daemon thread: deletion overlaps the next stage and still finishes if the pipeline fails.
            threading.Thread(target=voices.delete, args=(voice_id,), name="libredub-voice-delete").start()
        wav = trim_tts_silence(raw, out_dir / f"native_anchor_{key}.wav", ffmpeg_bin=settings.ffmpeg_bin)
        raw.unlink(missing_ok=True)
        d0, d1, tempo = calibrate_anchor_pace(
            wav,
            speech_units=units,
            target_units_per_s=rate,
            ffmpeg_bin=settings.ffmpeg_bin,
            ffprobe_bin=settings.ffprobe_bin,
        )
        log(
            f"[{spk}] Native anchor ready in {time.monotonic() - t0:.1f}s "
            f"({d0:.2f}s -> {d1:.2f}s, atempo={tempo:.2f}x, target {rate:.2f} units/s)."
        )
        return spk, (wav, text)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(batches_by_speaker)) as pool:
        by_speaker = dict(pool.map(_one, sorted(batches_by_speaker.items())))
    return NativeAnchors(by_speaker=by_speaker, cost_usd=voices.cost_usd)


def build_voice_design_prompt(
    accent: str,
    accent_style_prompt: str = "",
    casting_instruction: str = "",
) -> str:
    """Build the Vertex AI `VOICE_TYPE_PROMPTED` voice description for a speaker."""
    parts = [
        casting_instruction.strip()
        or (
            f"Clear, natural studio voice of an authentic native {accent} speaker, "
            "warm conversational cadence, crisp articulation, zero foreign accent."
        )
    ]
    if accent.strip() and accent.strip().lower() not in parts[0].lower():
        parts.append(f"Authentic native {accent} accent with zero foreign accent bleed.")
    parts.append(VOICE_PACE_PROMPT)
    if accent_style_prompt.strip():
        parts.append(f"Delivery & style guidance: {accent_style_prompt.strip()}")
    return " ".join(parts)


def write_vertex_audio_payload(audio_bytes: bytes, mime_type: str, output_wav: Path) -> Path:
    """Write Vertex AI TTS audio bytes to a valid PCM16 WAV file (handles WAV or raw L16 PCM)."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    if audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        output_wav.write_bytes(audio_bytes)
        return output_wav

    # Raw linear PCM (`audio/L16;rate=24000`) -> wrap with a standard RIFF WAV header
    rate_match = re.search(r"rate=(\d+)", mime_type or "")
    with wave.open(str(output_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(rate_match.group(1)) if rate_match else 24000)
        wf.writeframes(audio_bytes)
    return output_wav


def safe_speaker_key(speaker_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", (speaker_id or "SPEAKER_00").strip()).strip("_")
    return cleaned or "SPEAKER_00"
