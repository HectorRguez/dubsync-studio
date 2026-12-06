"""Stage 2: Pause-Aligned ASR & Forced Alignment using Qwen3-ASR-1.7B + Qwen3-ForcedAligner-0.6B.

Single commercial-safe engine (Apache 2.0) running inside the isolated `asr` Python 3.11 uv venv:
  - Transcribes speech with `Qwen/Qwen3-ASR-1.7B` (Apache 2.0)
  - Extracts exact word-level timestamps with `Qwen/Qwen3-ForcedAligner-0.6B` (Apache 2.0)
  - Splits clauses on real acoustic pauses (>= 0.35s) for natural dubbing cadence & zero-cost SRT/VTT
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from app.config import Settings
from app.pipeline.audio_utils import run_ffmpeg, split_words_on_pauses
from app.pipeline.subprocess_utils import run_in_venv
from app.schemas import SpeechSegment, WordTimestamp

QWEN3_ASR_MODEL = "Qwen/Qwen3-ASR-1.7B"
QWEN3_ALIGNER_MODEL = "Qwen/Qwen3-ForcedAligner-0.6B"

LANG_CODE_TO_QWEN_NAME: dict[str, str] = {
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Chinese",
    "ru": "Russian",
}

_ASR_WORKER_SCRIPT = r"""
import json
import sys
from pathlib import Path

import torch
from qwen_asr import Qwen3ASRModel, Qwen3ForcedAligner


def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    audio_16k = cfg["audio_16k"]
    language_name = cfg["language_name"]
    asr_model_id = cfg["asr_model_id"]
    aligner_model_id = cfg["aligner_model_id"]

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = (
        torch.bfloat16
        if (torch.cuda.is_available() and getattr(torch.cuda, "is_bf16_supported", lambda: False)())
        else (torch.float16 if torch.cuda.is_available() else torch.float32)
    )

    print(f"Loading {asr_model_id} (Apache 2.0, dtype={dtype})...", flush=True)
    asr_model = Qwen3ASRModel.from_pretrained(
        asr_model_id,
        dtype=dtype,
        device_map=device,
        max_new_tokens=512,
    )
    asr_results = asr_model.transcribe(audio=audio_16k, language=language_name)
    transcript = asr_results[0].text.strip()
    del asr_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    words: list[dict] = []
    if transcript:
        print(f"Aligning words with {aligner_model_id} ({language_name})...", flush=True)
        aligner = Qwen3ForcedAligner.from_pretrained(
            aligner_model_id,
            dtype=dtype,
            device_map=device,
        )
        aligned = aligner.align(audio=audio_16k, text=transcript, language=language_name)
        if aligned and len(aligned) > 0:
            for item in aligned[0]:
                w_text = getattr(item, "text", "").strip()
                if not w_text:
                    continue
                words.append(
                    {
                        "word": w_text,
                        "start": float(getattr(item, "start_time", 0.0)),
                        "end": float(getattr(item, "end_time", 0.0)),
                    }
                )
        del aligner
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    Path(sys.argv[2]).write_text(
        json.dumps({"transcript": transcript, "words": words}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
"""


@dataclass(frozen=True)
class ASRResult:
    transcript: str
    words: list[WordTimestamp]
    segments: list[SpeechSegment]
    vocals_16k_wav: Path


def run_asr_alignment(
    vocals_wav: Path,
    job_dir: Path,
    *,
    source_lang: str,
    pause_threshold_s: float,
    settings: Settings,
    log_cb: Callable[[str], None] | None = None,
) -> ASRResult:
    """Run Qwen3-ASR-1.7B + Qwen3-ForcedAligner-0.6B and split clauses on pauses >= threshold."""
    asr_dir = job_dir / "asr"
    asr_dir.mkdir(parents=True, exist_ok=True)
    vocals_16k = asr_dir / "vocals_16k_mono.wav"

    run_ffmpeg(
        [
            "-i",
            str(vocals_wav),
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(vocals_16k),
        ],
        ffmpeg_bin=settings.ffmpeg_bin,
    )

    language_name = LANG_CODE_TO_QWEN_NAME.get(source_lang.lower(), "English")
    if log_cb:
        log_cb(
            f"Running {QWEN3_ASR_MODEL} + {QWEN3_ALIGNER_MODEL} "
            f"(Apache 2.0, lang={language_name}, pause_split>={pause_threshold_s:.2f}s)..."
        )

    result = run_in_venv(
        settings.venv_python("asr"),
        _ASR_WORKER_SCRIPT,
        {
            "audio_16k": str(vocals_16k),
            "language_name": language_name,
            "asr_model_id": QWEN3_ASR_MODEL,
            "aligner_model_id": QWEN3_ALIGNER_MODEL,
        },
        log_cb=log_cb,
        stage_label="asr",
    )

    words = [
        WordTimestamp(word=w["word"], start=float(w["start"]), end=float(w["end"]))
        for w in result.get("words", [])
    ]
    segments = split_words_on_pauses(words, pause_threshold_s=pause_threshold_s)
    transcript = result.get("transcript", "").strip()

    if not segments and transcript:
        segments = [
            SpeechSegment(
                index=0,
                start=0.0,
                end=max(1.0, len(transcript) * 0.065),
                text=transcript,
            )
        ]

    (asr_dir / "segments.json").write_text(
        json.dumps([s.model_dump() for s in segments], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if log_cb:
        log_cb(f"Extracted {len(words)} words split into {len(segments)} pause-aligned clauses.")

    return ASRResult(
        transcript=transcript,
        words=words,
        segments=segments,
        vocals_16k_wav=vocals_16k,
    )
