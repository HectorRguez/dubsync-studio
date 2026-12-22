"""Stage 3a — one short native target-language anchor per speaker via local Drama 3 default voice.

Per speaker: synthesize one native anchor line on the GPU worker -> trim silence -> calibrate pace.
OpenVoice v2 then transfers the original actor's timbre onto that native anchor (zero accent bleed).
"""

from __future__ import annotations

import concurrent.futures
import re
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from libredub.common.speech import estimate_speech_units, get_speech_pace
from libredub.config import Settings
from libredub.stage3_voice.batching import TTSBatch, select_speaker_anchor_text
from libredub.stage3_voice.timing import calibrate_anchor_pace, trim_tts_silence


@dataclass
class NativeAnchors:
    """One native-accent anchor WAV and its spoken text per speaker (prior to OpenVoice v2 timbre transfer)."""

    by_speaker: dict[str, tuple[Path, str]] = field(default_factory=dict)


def format_drama3_anchor_input(
    text: str,
    *,
    target_lang: str = "",
    accent: str = "",
    casting: str = "",
) -> str:
    """Format a bracketed casting/accent directive for Drama 3's default voice anchor."""
    from libredub.stage3_voice.gpu_drama3 import clean_text_for_drama3

    parts: list[str] = []
    if casting.strip():
        parts.append(casting.strip().rstrip("."))
    acc = accent.strip() or target_lang.strip()
    if acc and acc.lower() not in (casting or "").lower():
        parts.append(f"native {acc} accent")
    parts.append("calm steady conversational voice")
    return clean_text_for_drama3(text, delivery_style=", ".join(parts))


def anchor_speaking_rate(batches: Sequence[TTSBatch], *, source_lang: str, target_lang: str) -> float:
    """Target anchor pace (units/s): the language baseline scaled by how fast this actor really speaks."""
    base = get_speech_pace(target_lang).units_per_s
    src = (source_lang or "").strip().lower()
    if not src:
        return base
    spoken = [s for b in batches for s in b.segments if (s.text or "").strip() and s.duration >= 0.4]
    units = sum(estimate_speech_units(s.text, src) for s in spoken)
    secs = sum(s.duration for s in spoken)
    if units < 6.0 or secs < 1.5:
        return base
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
    accent_style_prompt: str = "",
    settings: Settings,
    log: Callable[[str], None] = lambda _m: None,
    gpu: object | None = None,
) -> NativeAnchors:
    """Synthesize and pace-calibrate one native-accent anchor WAV per speaker via Drama 3 on the GPU worker."""
    del accent_style_prompt
    if not batches_by_speaker:
        return NativeAnchors()
    rpc_fn = getattr(gpu, "synthesize_anchor", None) if gpu is not None else None
    if not callable(rpc_fn):
        raise RuntimeError("Native anchor synthesis requires an active LibreDub GPU worker/client.")

    out_dir.mkdir(parents=True, exist_ok=True)

    def _one(item: tuple[str, list[TTSBatch]]) -> tuple[str, tuple[Path, str]]:
        spk, batches = item
        t0 = time.monotonic()
        text = select_speaker_anchor_text(batches, target_lang)
        rate = anchor_speaking_rate(batches, source_lang=source_lang, target_lang=target_lang)
        units = estimate_speech_units(text, target_lang)
        key = safe_speaker_key(spk)
        raw_path = out_dir / f"raw_anchor_{key}.wav"

        wav_bytes = rpc_fn(
            text,
            target_lang=target_lang,
            accent=accent,
            casting=speaker_casting.get(spk, ""),
            speaker_id=spk,
        )
        raw = write_wav_bytes(wav_bytes, raw_path)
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
            f"[{spk}] Native anchor ready ({settings.active_anchor_model}) in {time.monotonic() - t0:.1f}s "
            f"({d0:.2f}s -> {d1:.2f}s, atempo={tempo:.2f}x, target {rate:.2f} units/s)."
        )
        return spk, (wav, text)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(batches_by_speaker)) as pool:
        by_speaker = dict(pool.map(_one, sorted(batches_by_speaker.items())))
    return NativeAnchors(by_speaker=by_speaker)


def write_wav_bytes(audio_bytes: bytes, output_wav: Path) -> Path:
    """Write WAV or raw 24 kHz mono PCM16 bytes to a valid PCM16 WAV file."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    if audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        output_wav.write_bytes(audio_bytes)
        return output_wav

    with wave.open(str(output_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(audio_bytes)
    return output_wav


def safe_speaker_key(speaker_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", (speaker_id or "SPEAKER_00").strip()).strip("_")
    return cleaned or "SPEAKER_00"
