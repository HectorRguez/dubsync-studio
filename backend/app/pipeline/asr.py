"""Stage 2: Pause-Aligned ASR & Forced Alignment.

Combines NVIDIA Parakeet-TDT-0.6B-v3 (ONNX) + Qwen3-ASR-1.7B + Qwen3-ForcedAligner-0.6B
inside the isolated `asr` Python 3.11 uv environment to obtain exact word-level timestamps,
then splits clauses on real acoustic pauses (>= 0.35s) so TTS never collapses pauses into
dead air.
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


def transcribe_parakeet_onnx(audio_16k: str) -> tuple[str, list[dict]]:
    import onnx_asr

    print("Loading NVIDIA Parakeet-TDT-0.6B-v3 (ONNX)...", flush=True)
    model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3").with_timestamps()
    res = model.recognize(audio_16k)
    text = getattr(res, "text", str(res)).strip()
    words: list[dict] = []

    tokens = getattr(res, "tokens", None) or []
    timestamps = getattr(res, "timestamps", None) or []
    if tokens and timestamps and len(tokens) == len(timestamps):
        # Merge subword SentencePiece tokens into word spans
        cur_word = ""
        cur_start = None
        cur_end = None
        for idx, (tok, ts) in enumerate(zip(tokens, timestamps)):
            next_ts = timestamps[idx + 1] if idx + 1 < len(timestamps) else ts + 0.12
            is_new_word = tok.startswith(" ") or tok.startswith("\u2581")
            clean_tok = tok.lstrip(" \u2581")
            if not clean_tok:
                continue
            if is_new_word and cur_word:
                words.append({"word": cur_word, "start": float(cur_start), "end": float(cur_end)})
                cur_word = clean_tok
                cur_start = float(ts)
                cur_end = float(max(ts + 0.04, next_ts))
            else:
                if cur_start is None:
                    cur_start = float(ts)
                cur_word += clean_tok
                cur_end = float(max(ts + 0.04, next_ts))
        if cur_word and cur_start is not None:
            words.append({"word": cur_word, "start": float(cur_start), "end": float(cur_end)})

    return text, words


def transcribe_and_align_qwen3(
    audio_16k: str,
    language_name: str,
    override_transcript: str | None = None,
) -> tuple[str, list[dict]]:
    import torch
    from qwen_asr import Qwen3ASRModel, Qwen3ForcedAligner

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    transcript = (override_transcript or "").strip()
    if not transcript:
        print("Loading Qwen/Qwen3-ASR-1.7B...", flush=True)
        asr_model = Qwen3ASRModel.from_pretrained(
            "Qwen/Qwen3-ASR-1.7B",
            dtype=dtype,
            device_map=device,
            max_new_tokens=512,
        )
        asr_results = asr_model.transcribe(audio=audio_16k, language=language_name)
        transcript = asr_results[0].text.strip()
        del asr_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"Aligning words with Qwen/Qwen3-ForcedAligner-0.6B ({language_name})...", flush=True)
    aligner = Qwen3ForcedAligner.from_pretrained(
        "Qwen/Qwen3-ForcedAligner-0.6B",
        dtype=dtype,
        device_map=device,
    )
    aligned = aligner.align(audio=audio_16k, text=transcript, language=language_name)
    words: list[dict] = []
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
    return transcript, words


def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    audio_16k = cfg["audio_16k"]
    engine = cfg["engine"]
    language_name = cfg["language_name"]

    transcript = ""
    words: list[dict] = []

    if engine == "parakeet_onnx":
        transcript, words = transcribe_parakeet_onnx(audio_16k)
    elif engine == "qwen3_asr_aligned":
        transcript, words = transcribe_and_align_qwen3(audio_16k, language_name)
    else:
        # Default: parakeet_qwen3_aligned
        # Parakeet-TDT-0.6B-v3 gives fast high-accuracy transcription for European languages;
        # Qwen3-ForcedAligner-0.6B yields razor-sharp word boundaries for pause splitting.
        try:
            transcript, parakeet_words = transcribe_parakeet_onnx(audio_16k)
        except Exception as exc:
            print(f"Parakeet ONNX unavailable ({exc}), falling back to Qwen3-ASR-1.7B", flush=True)
            transcript, parakeet_words = "", []

        try:
            transcript, words = transcribe_and_align_qwen3(
                audio_16k,
                language_name,
                override_transcript=transcript or None,
            )
        except Exception as exc:
            if parakeet_words:
                print(
                    f"Qwen3-ForcedAligner fallback triggered ({exc}); using Parakeet timestamps",
                    flush=True,
                )
                words = parakeet_words
            else:
                raise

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


def run_asr_alignment(
    vocals_wav: Path,
    job_dir: Path,
    *,
    source_lang: str,
    asr_engine: str,
    pause_threshold_s: float,
    settings: Settings,
    log_cb: Callable[[str], None] | None = None,
) -> ASRResult:
    """Run ASR + forced word alignment and split clauses on acoustic pauses >= pause_threshold_s."""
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
            f"Running ASR ({asr_engine}, lang={language_name}, pause_split>={pause_threshold_s:.2f}s)..."
        )

    result = run_in_venv(
        settings.venv_python("asr"),
        _ASR_WORKER_SCRIPT,
        {
            "audio_16k": str(vocals_16k),
            "engine": asr_engine,
            "language_name": language_name,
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
        # Fallback single segment if aligner yielded no word spans
        segments = [SpeechSegment(index=0, start=0.0, end=max(1.0, len(transcript) * 0.065), text=transcript)]

    (asr_dir / "segments.json").write_text(
        json.dumps([s.model_dump() for s in segments], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if log_cb:
        log_cb(f"Extracted {len(words)} words split into {len(segments)} pause-aligned clauses.")

    return ASRResult(transcript=transcript, words=words, segments=segments)
