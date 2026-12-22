"""Stage 3a (API) — one short native target-language anchor line per speaker.

Supports:
  - OpenRouter / OpenAI-compatible chat-audio (`openai/gpt-audio-mini` over `/chat/completions`, default when
    `OPENROUTER_API_KEY` / `OPENAI_API_KEY` / `LIBREDUB_LLM_BASE_URL` is configured, with automatic fallback to
    `/audio/speech` on custom gateways)
  - Dedicated OpenAI-compatible `/audio/speech` (`LIBREDUB_TTS_BASE_URL`)
  - Vertex AI prompted voices (`GOOGLE_CLOUD_PROJECT`, `gemini-3.8-flash-lite-tts`)

Per speaker, in parallel: synthesize one native anchor line -> trim silence -> calibrate pace.
"""

from __future__ import annotations

import base64
import concurrent.futures
import json
import random
import re
import threading
import time
import uuid
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import httpx

from libredub.common.vertex import (
    resolve_bcp47_language_code,
    resolve_gcp_access_token,
    vertex_api_base,
    vertex_http_json,
)
from libredub.config import (
    OPENAI_AUDIO_MINI_USD_PER_M_AUDIO,
    OPENAI_AUDIO_MINI_USD_PER_M_INPUT,
    OPENAI_TTS_MODEL,
    TTS_USD_PER_M_AUDIO,
    TTS_USD_PER_M_INPUT,
    Settings,
)
from libredub.stage2_direct.parsing import estimate_speech_units, get_speech_pace
from libredub.stage3_voice.batching import TTSBatch, select_speaker_anchor_text
from libredub.stage3_voice.timing import calibrate_anchor_pace, trim_tts_silence, wav_duration

# Balanced conversational baseline pace that still allows expressive emotional modulation
# via `speechMetadata.style`, while avoiding artificial slow-motion drags or long dead pauses.
VOICE_PACE_PROMPT = (
    "Speaks with a natural, balanced conversational baseline pace that modulates expressively "
    "with emotional direction; avoids artificial slow-motion drags or long dead pauses inside a sentence."
)

_OPENROUTER_HEADERS = {
    "HTTP-Referer": "https://hectorrguez.github.io/libredub/",
    "X-Title": "LibreDub",
}

_FEMALE_VOICES = ("coral", "shimmer", "sage", "alloy")
_MALE_VOICES = ("ash", "echo", "verse", "ballad")
_NEUTRAL_VOICES = ("alloy", "sage", "ash", "coral")
_FEMALE_RE = re.compile(r"\b(female|woman|girl|lady|soprano|alto|mezzo|she|her|mother|sister|actress)\b", re.I)
_MALE_RE = re.compile(r"\b(male|man|boy|gentleman|baritone|bass|tenor|he|him|father|brother|actor)\b", re.I)

# Apache-2.0 Kokoro-82M voice table (runs on CPU in ~0.4s, 0 GPU VRAM, zero external API keys).
_KOKORO_VOICES: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {
    "en": ("a", ("af_heart", "af_bella", "af_nicole"), ("am_michael", "am_fenrir", "am_adam")),
    "en-gb": ("b", ("bf_emma", "bf_isabella"), ("bm_george", "bm_lewis")),
    "es": ("e", ("ef_dora",), ("em_alex", "em_santa")),
    "fr": ("f", ("ff_siwis",), ("ff_siwis",)),
    "it": ("i", ("if_sara",), ("im_nicola",)),
    "pt": ("p", ("pf_dora",), ("pm_alex", "pm_santa")),
    "ja": ("j", ("jf_alpha", "jf_gongitsune"), ("jm_kumo",)),
    "zh": ("z", ("zf_xiaobei", "zf_xiaoni"), ("zm_yunjian", "zm_yunxi")),
    "hi": ("h", ("hf_alpha", "hf_beta"), ("hm_omega", "hm_psi")),
}


def pick_kokoro_voice(target_lang: str, accent: str, casting: str, speaker_id: str) -> tuple[str, str]:
    """Return `(kokoro_lang_code, voice_id)` matched to language, accent, and Stage 2 gender cues."""
    lang = (target_lang or "en").strip().lower().split("-")[0].split("_")[0]
    acc_low = (accent or "").strip().lower()
    key = "en-gb" if lang == "en" and any(k in acc_low for k in ("british", "uk", "england", "london", "gb")) else lang
    if key not in _KOKORO_VOICES:
        supported = ", ".join(sorted(k for k in _KOKORO_VOICES if "-" not in k))
        raise RuntimeError(
            f"Local Kokoro-82M anchor TTS does not support target language '{target_lang}' "
            f"(supported: {supported}). Set OPENROUTER_API_KEY, LIBREDUB_TTS_BASE_URL, or GOOGLE_CLOUD_PROJECT."
        )
    lang_code, f_voices, m_voices = _KOKORO_VOICES[key]
    digits = re.findall(r"\d+", speaker_id or "")
    idx = int(digits[-1]) if digits else sum(ord(c) for c in (speaker_id or ""))
    text = casting or ""
    has_f = bool(_FEMALE_RE.search(text))
    has_m = bool(_MALE_RE.search(text))
    if has_f and not has_m:
        pool = f_voices
    elif has_m and not has_f:
        pool = m_voices
    else:
        pool = m_voices if (idx % 2 == 0) else f_voices
    return lang_code, pool[idx % len(pool)]


def synthesize_kokoro_anchor_bytes(
    text: str,
    *,
    target_lang: str,
    accent: str,
    casting: str,
    speaker_id: str,
) -> bytes:
    """Synthesize one native target-language anchor WAV (24 kHz PCM16) locally via Kokoro-82M on CPU."""
    import io

    try:
        import numpy as np
        from kokoro import KPipeline
    except Exception as exc:
        raise RuntimeError(
            "Local Kokoro-82M anchor TTS requires `kokoro` and `espeak-ng` "
            "(pre-installed in the LibreDub Docker image, or `pip install kokoro` + `apt install espeak-ng`). "
            "Alternatively set OPENROUTER_API_KEY / LIBREDUB_TTS_BASE_URL / GOOGLE_CLOUD_PROJECT."
        ) from exc

    lang_code, voice = pick_kokoro_voice(target_lang, accent, casting, speaker_id)
    pipe = KPipeline(lang_code=lang_code, repo_id="hexgrad/Kokoro-82M", device="cpu")
    chunks: list[np.ndarray] = []
    for _gs, _ps, audio in pipe(text, voice=voice, speed=1.05):
        if audio is None:
            continue
        arr = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio, dtype=np.float32)
        if arr.size:
            chunks.append(arr.astype(np.float32).reshape(-1))
    if not chunks:
        raise RuntimeError(f"Kokoro-82M produced empty audio for {speaker_id} ({lang_code}/{voice}).")
    mono = np.clip(np.concatenate(chunks, axis=0), -0.99, 0.99)
    pcm16 = (mono * 32767.0).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(pcm16)
    return buf.getvalue()


class _KokoroLocalVoices:
    """Zero-API-key native anchor synthesizer backed by Apache-2.0 Kokoro-82M (local or via GPU worker RPC)."""

    def __init__(
        self,
        *,
        target_lang: str,
        accent: str,
        gpu: object | None = None,
        log: Callable[[str], None] = lambda _m: None,
    ) -> None:
        self._target_lang = target_lang
        self._accent = accent
        self._gpu = gpu
        self._log = log

    @property
    def cost_usd(self) -> float:
        return 0.0

    def synthesize(
        self,
        speaker_id: str,
        text: str,
        _style: str,
        *,
        casting: str,
        accent_style_prompt: str,
        target_s: float,
        out_wav: Path,
    ) -> Path:
        del accent_style_prompt, target_s
        rpc_fn = getattr(self._gpu, "synthesize_anchor", None) if self._gpu is not None else None
        if callable(rpc_fn):
            wav_bytes = rpc_fn(
                text,
                target_lang=self._target_lang,
                accent=self._accent,
                casting=casting,
                speaker_id=speaker_id,
            )
        else:
            wav_bytes = synthesize_kokoro_anchor_bytes(
                text,
                target_lang=self._target_lang,
                accent=self._accent,
                casting=casting,
                speaker_id=speaker_id,
            )
        return write_vertex_audio_payload(wav_bytes, "audio/wav", out_wav)


def pick_openai_voice(casting: str, speaker_id: str) -> str:
    """Pick a pitch-register-appropriate OpenAI/OpenRouter audio voice from Stage 2 casting."""
    digits = re.findall(r"\d+", speaker_id or "")
    idx = int(digits[-1]) if digits else sum(ord(c) for c in (speaker_id or ""))
    text = casting or ""
    has_f = bool(_FEMALE_RE.search(text))
    has_m = bool(_MALE_RE.search(text))
    if has_f and not has_m:
        return _FEMALE_VOICES[idx % len(_FEMALE_VOICES)]
    if has_m and not has_f:
        return _MALE_VOICES[idx % len(_MALE_VOICES)]
    return _NEUTRAL_VOICES[idx % len(_NEUTRAL_VOICES)]


def openai_stream_chat_audio(
    url: str,
    *,
    payload: dict,
    api_key: str = "",
    timeout_s: float = 90.0,
    max_retries: int = 3,
    extra_headers: dict[str, str] | None = None,
) -> tuple[bytes, str, dict]:
    """POST a streaming chat-audio request (`modalities: ["text", "audio"]`) and collect audio bytes + usage.

    Handles both Server-Sent Events (`text/event-stream`, required by OpenRouter for `pcm16` audio output)
    and non-streaming JSON responses (`message.audio.data`).
    """
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream, application/json"}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"
    if extra_headers:
        headers.update(extra_headers)

    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            with httpx.Client(timeout=httpx.Timeout(timeout_s, connect=15.0)) as client:
                with client.stream("POST", url, json=payload, headers=headers) as resp:
                    if resp.status_code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                        body = resp.read().decode("utf-8", errors="replace")
                        last_err = RuntimeError(f"OpenAI-compatible audio error ({resp.status_code}): {body[:400]}")
                        time.sleep(min(12.0, (1.5 * (2**attempt)) + random.uniform(0.0, 0.5)))
                        continue
                    if resp.status_code >= 400:
                        body = resp.read().decode("utf-8", errors="replace")
                        raise RuntimeError(f"OpenAI-compatible audio error ({resp.status_code}): {body[:600]}")

                    ctype = (resp.headers.get("content-type") or "").lower()
                    if "application/json" in ctype and "event-stream" not in ctype:
                        data = json.loads(resp.read().decode("utf-8", errors="replace"))
                        msg = (data.get("choices") or [{}])[0].get("message") or {}
                        b64 = str((msg.get("audio") or {}).get("data") or "")
                        if not b64:
                            raise RuntimeError("OpenAI-compatible chat-audio returned no audio payload.")
                        raw = base64.b64decode(b64)
                        mime = "audio/wav" if raw[:4] == b"RIFF" else "audio/L16;rate=24000"
                        return raw, mime, dict(data.get("usage") or {})

                    chunks: list[bytes] = []
                    usage: dict = {}
                    for raw_line in resp.iter_lines():
                        line = raw_line.strip()
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            event = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(event.get("usage"), dict) and event["usage"]:
                            usage = event["usage"]
                        choices = event.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or choices[0].get("message") or {}
                        audio_obj = delta.get("audio") or {}
                        b64_part = audio_obj.get("data")
                        if b64_part:
                            chunks.append(base64.b64decode(b64_part))
                    if not chunks:
                        raise RuntimeError("OpenAI-compatible chat-audio stream contained no audio chunks.")
                    raw = b"".join(chunks)
                    mime = "audio/wav" if raw[:4] == b"RIFF" else "audio/L16;rate=24000"
                    return raw, mime, usage
        except (httpx.HTTPError, TimeoutError, OSError) as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(min(8.0, 1.0 * (2**attempt)))
                continue
            raise RuntimeError(f"OpenAI-compatible audio network error: {exc}") from exc

    raise RuntimeError(f"OpenAI-compatible audio request failed after {max_retries} attempts: {last_err}")


def openai_http_speech(
    url: str,
    *,
    payload: dict,
    api_key: str = "",
    timeout_s: float = 90.0,
    max_retries: int = 3,
    extra_headers: dict[str, str] | None = None,
) -> bytes:
    """POST to an OpenAI-compatible `/audio/speech` endpoint and return raw audio bytes."""
    headers = {"Content-Type": "application/json"}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"
    if extra_headers:
        headers.update(extra_headers)

    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            with httpx.Client(timeout=httpx.Timeout(timeout_s, connect=15.0)) as client:
                resp = client.post(url, json=payload, headers=headers)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                last_err = RuntimeError(f"OpenAI-compatible speech error ({resp.status_code}): {resp.text[:400]}")
                time.sleep(min(12.0, (1.5 * (2**attempt)) + random.uniform(0.0, 0.5)))
                continue
            if resp.status_code >= 400:
                raise RuntimeError(f"OpenAI-compatible speech error ({resp.status_code}): {resp.text[:600]}")
            if len(resp.content) < 200:
                raise RuntimeError(f"OpenAI-compatible speech returned short audio ({len(resp.content)} bytes).")
            return resp.content
        except (httpx.HTTPError, TimeoutError, OSError) as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(min(8.0, 1.0 * (2**attempt)))
                continue
            raise RuntimeError(f"OpenAI-compatible speech network error: {exc}") from exc

    raise RuntimeError(f"OpenAI-compatible speech request failed after {max_retries} attempts: {last_err}")


@dataclass
class NativeAnchors:
    """`{speaker_id: (wav, spoken_text)}` plus API cost for synthesizing them."""

    by_speaker: dict[str, tuple[Path, str]] = field(default_factory=dict)
    cost_usd: float = 0.0


class _OpenAISpeechVoices:
    """OpenAI-compatible `POST /audio/speech` anchor synthesizer (OpenAI, Kokoro-FastAPI, Speaches, etc.)."""

    def __init__(
        self,
        settings: Settings,
        *,
        base_url: str,
        api_key: str,
        model: str,
        accent: str,
        log: Callable[[str], None],
    ) -> None:
        self._url = f"{base_url.rstrip('/')}/audio/speech"
        self._api_key = api_key
        self._model = model
        self._accent = accent
        self._log = log
        self._extra_headers = _OPENROUTER_HEADERS if "openrouter.ai" in base_url.lower() else None

    @property
    def cost_usd(self) -> float:
        return 0.0

    def synthesize(
        self,
        speaker_id: str,
        text: str,
        style: str,
        *,
        casting: str,
        accent_style_prompt: str,
        target_s: float,
        out_wav: Path,
    ) -> Path:
        voice = pick_openai_voice(casting, speaker_id)
        instructions = f"{build_voice_design_prompt(self._accent, accent_style_prompt, casting)} {style}"
        limit_s = max(target_s * 2.4, target_s + 5.0)
        best: tuple[float, bytes] | None = None
        for attempt in range(3):
            prompt_text = f"{text}." if attempt > 0 and text[-1:] not in ".!?" else text
            payload = {
                "model": self._model,
                "voice": voice,
                "input": prompt_text,
                "instructions": instructions,
                "response_format": "wav",
            }
            try:
                audio_bytes = openai_http_speech(
                    self._url,
                    payload=payload,
                    api_key=self._api_key,
                    extra_headers=self._extra_headers,
                )
            except RuntimeError as exc:
                if "(400)" in str(exc) and "instructions" in str(exc).lower():
                    payload.pop("instructions", None)
                    audio_bytes = openai_http_speech(
                        self._url,
                        payload=payload,
                        api_key=self._api_key,
                        extra_headers=self._extra_headers,
                    )
                else:
                    raise
            write_vertex_audio_payload(audio_bytes, "audio/wav", out_wav)
            dur = wav_duration(out_wav)
            if best is None or dur < best[0]:
                best = (dur, out_wav.read_bytes())
            if dur <= limit_s:
                break
            self._log(f"Runaway anchor take ({dur:.1f}s, limit {limit_s:.1f}s), retry {attempt + 1}/3...")
        assert best is not None
        out_wav.write_bytes(best[1])
        return out_wav


class _OpenAIChatAudioVoices:
    """OpenRouter / OpenAI-compatible chat-audio anchor synthesizer (`openai/gpt-audio-mini`)."""

    def __init__(self, settings: Settings, *, accent: str, log: Callable[[str], None]) -> None:
        self._settings = settings
        self._base_url = settings.effective_llm_base_url
        self._url = f"{self._base_url}/chat/completions"
        self._api_key = settings.llm_api_key
        self._model = settings.active_anchor_model
        self._accent = accent
        self._log = log
        self._extra_headers = _OPENROUTER_HEADERS if settings.is_openrouter else None
        self._lock = threading.Lock()
        self._usd = 0.0

    @property
    def cost_usd(self) -> float:
        return round(self._usd, 5)

    def _bill(self, usage: dict | None) -> None:
        u = usage or {}
        raw_cost = u.get("cost")
        if isinstance(raw_cost, (int, float)):
            usd = float(raw_cost)
        else:
            usd = (
                int(u.get("prompt_tokens", 0) or 0) * OPENAI_AUDIO_MINI_USD_PER_M_INPUT
                + int(u.get("completion_tokens", 0) or 0) * OPENAI_AUDIO_MINI_USD_PER_M_AUDIO
            ) / 1_000_000.0
        with self._lock:
            self._usd += usd

    def synthesize(
        self,
        speaker_id: str,
        text: str,
        style: str,
        *,
        casting: str,
        accent_style_prompt: str,
        target_s: float,
        out_wav: Path,
    ) -> Path:
        voice = pick_openai_voice(casting, speaker_id)
        profile = build_voice_design_prompt(self._accent, accent_style_prompt, casting)
        limit_s = max(target_s * 2.4, target_s + 5.0)
        best: tuple[float, bytes] | None = None
        for attempt in range(3):
            spoken = f"{text}." if attempt > 0 and text[-1:] not in ".!?" else text
            payload: dict = {
                "model": self._model,
                "modalities": ["text", "audio"],
                "audio": {"voice": voice, "format": "pcm16"},
                "stream": True,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a professional native voice actor recording a clean studio reference take. "
                            "Read ONLY the exact target text verbatim with zero commentary, greetings, or extra words. "
                            f"Voice direction: {profile} {style}"
                        ),
                    },
                    {"role": "user", "content": f"Read ONLY this exact text verbatim:\n{spoken}"},
                ],
            }
            if self._settings.is_openrouter or "api.openai.com" in self._base_url.lower():
                payload["stream_options"] = {"include_usage": True}
            try:
                raw_bytes, mime, usage = openai_stream_chat_audio(
                    self._url,
                    payload=payload,
                    api_key=self._api_key,
                    timeout_s=90.0,
                    extra_headers=self._extra_headers,
                )
            except RuntimeError as exc:
                msg = str(exc)
                # Custom OpenAI-compatible gateways without chat-audio support fall back to /audio/speech.
                if not self._settings.is_openrouter and any(c in msg for c in ("(400)", "(404)", "(422)")):
                    self._log(f"[{speaker_id}] Chat-audio unsupported by endpoint; falling back to /audio/speech...")
                    fallback = _OpenAISpeechVoices(
                        self._settings,
                        base_url=self._base_url,
                        api_key=self._settings.tts_api_key or self._api_key,
                        model=self._settings.tts_model or OPENAI_TTS_MODEL,
                        accent=self._accent,
                        log=self._log,
                    )
                    return fallback.synthesize(
                        speaker_id,
                        text,
                        style,
                        casting=casting,
                        accent_style_prompt=accent_style_prompt,
                        target_s=target_s,
                        out_wav=out_wav,
                    )
                raise
            self._bill(usage)
            write_vertex_audio_payload(raw_bytes, mime, out_wav)
            dur = wav_duration(out_wav)
            if best is None or dur < best[0]:
                best = (dur, out_wav.read_bytes())
            if dur <= limit_s:
                break
            self._log(f"Runaway anchor take ({dur:.1f}s, limit {limit_s:.1f}s), retry {attempt + 1}/3...")
        assert best is not None
        out_wav.write_bytes(best[1])
        return out_wav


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
    gpu: object | None = None,
) -> NativeAnchors:
    """Build every speaker's native anchor in parallel (each speaker waits only for its own voice)."""
    if not batches_by_speaker:
        return NativeAnchors()
    provider = settings.anchor_provider
    if provider == "kokoro":
        voices: _VertexVoices | _OpenAIChatAudioVoices | _OpenAISpeechVoices | _KokoroLocalVoices = _KokoroLocalVoices(
            target_lang=target_lang,
            accent=accent,
            gpu=gpu,
            log=log,
        )
    elif provider == "openai_speech":
        voices = _OpenAISpeechVoices(
            settings,
            base_url=settings.tts_base_url,
            api_key=settings.tts_api_key or settings.llm_api_key,
            model=settings.active_anchor_model,
            accent=accent,
            log=log,
        )
    elif provider == "openai_audio":
        voices = _OpenAIChatAudioVoices(settings, accent=accent, log=log)
    elif provider == "vertex":
        voices = _VertexVoices(settings, target_lang=target_lang, accent=accent, log=log)
    else:
        raise RuntimeError(
            "No anchor voice API configured for Stage 3. Set OPENROUTER_API_KEY (recommended), "
            "LIBREDUB_LLM_BASE_URL / OPENAI_API_KEY, LIBREDUB_TTS_BASE_URL, or GOOGLE_CLOUD_PROJECT."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    base_rate = get_speech_pace(target_lang).units_per_s

    def _one(item: tuple[str, list[TTSBatch]]) -> tuple[str, tuple[Path, str]]:
        spk, batches = item
        t0 = time.monotonic()
        text = select_speaker_anchor_text(batches, target_lang)
        rate = anchor_speaking_rate(batches, source_lang=source_lang, target_lang=target_lang)
        units = estimate_speech_units(text, target_lang)
        pace_word = "Brisk, energetic natural" if rate >= base_rate * 1.05 else "Natural, steady"
        style = f"{pace_word} conversational pace, crisp articulation, no slow drags or long pauses"
        target_s = max(3.0, min(9.0, units / max(1.0, rate)))
        key = safe_speaker_key(spk)
        raw_path = out_dir / f"raw_anchor_{key}.wav"
        if isinstance(voices, _VertexVoices):
            voice_id = voices.create(spk, speaker_casting.get(spk, ""), accent_style_prompt)
            try:
                raw = voices.speak(voice_id, text, style, target_s=target_s, out_wav=raw_path)
            finally:
                # Non-daemon thread: deletion overlaps the next stage and still finishes if the pipeline fails.
                threading.Thread(target=voices.delete, args=(voice_id,), name="libredub-voice-delete").start()
        else:
            raw = voices.synthesize(
                spk,
                text,
                style,
                casting=speaker_casting.get(spk, ""),
                accent_style_prompt=accent_style_prompt,
                target_s=target_s,
                out_wav=raw_path,
            )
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
            f"[{spk}] Native anchor ready ({provider}/{settings.active_anchor_model}) in {time.monotonic() - t0:.1f}s "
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
