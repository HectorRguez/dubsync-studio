"""Optional Stage 1 local ASR (`openai/whisper-large-v3-turbo`, MIT, ~1.6 GB, lazy-loaded).

Used ONLY when `--with-whisper` is passed (for text+image coding agents without native audio input).
Native audio/video agents skip this completely (0 GB extra download, 0 s GPU time).
Runs on Pass-1 BS-RoFormer vocals (music stripped, before Pass-3 Resemble denoising) and diffs
word timestamps against Stage 1 hysteresis vocal windows to flag untranscribed laughs/chuckles.
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any, Sequence

from libredub.stage1_prepare.windows import find_untranscribed_vocal_tails

WHISPER_MODEL_ID = "openai/whisper-large-v3-turbo"


def _group_words_into_segments(
    words: Sequence[dict[str, Any]],
    *,
    pause_split_s: float = 0.65,
    max_words: int = 24,
) -> list[dict[str, Any]]:
    """Group word-level timestamps into readable clause/sentence turns for the calling agent."""
    segments: list[dict[str, Any]] = []
    cur: list[dict[str, Any]] = []
    for w in words:
        if cur:
            prev = cur[-1]
            gap = float(w["start"]) - float(prev["end"])
            ends_sentence = str(prev["w"]).rstrip().endswith((".", "!", "?"))
            if gap >= pause_split_s or (ends_sentence and (gap >= 0.25 or len(cur) >= 8)) or len(cur) >= max_words:
                segments.append(
                    {
                        "start": round(float(cur[0]["start"]), 2),
                        "end": round(float(cur[-1]["end"]), 2),
                        "text": " ".join(str(x["w"]) for x in cur),
                    }
                )
                cur = []
        cur.append(dict(w))
    if cur:
        segments.append(
            {
                "start": round(float(cur[0]["start"]), 2),
                "end": round(float(cur[-1]["end"]), 2),
                "text": " ".join(str(x["w"]) for x in cur),
            }
        )
    return segments


def transcribe_whisper_turbo(
    wav_16k: Path,
    *,
    vocal_windows: Sequence[tuple[float, float]] = (),
    source_lang: str = "",
    device: str = "cuda:0",
    model_id: str = WHISPER_MODEL_ID,
) -> dict[str, Any]:
    """Transcribe 16 kHz mono vocals with `openai/whisper-large-v3-turbo` and word-level timestamps."""
    import soundfile as sf
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

    t0 = time.monotonic()
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    run_device = device if use_cuda else "cpu"
    dtype = torch.bfloat16 if use_cuda else torch.float32

    arr, sr = sf.read(str(wav_16k), dtype="float32")
    if arr.ndim > 1:
        arr = arr.mean(axis=1)

    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=dtype, low_cpu_mem_usage=True).to(run_device)
    proc = AutoProcessor.from_pretrained(model_id)
    pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=proc.tokenizer,
        feature_extractor=proc.feature_extractor,
        dtype=dtype,
        device=run_device,
    )
    gen_kwargs: dict[str, Any] = {"task": "transcribe"}
    lang_clean = (source_lang or "").strip().lower()
    if lang_clean and lang_clean != "auto":
        gen_kwargs["language"] = lang_clean

    try:
        res = pipe(
            {"array": arr, "sampling_rate": int(sr)},
            generate_kwargs=gen_kwargs,
            return_timestamps="word",
        )
    finally:
        del pipe, model, proc
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

    raw_chunks = res.get("chunks") or []
    words: list[dict[str, Any]] = []
    last_end = 0.0
    for ch in raw_chunks:
        w = str(ch.get("text") or "").strip()
        if not w:
            continue
        ts = ch.get("timestamp") or (None, None)
        s = float(ts[0]) if ts[0] is not None else last_end
        e = float(ts[1]) if ts[1] is not None else max(s + 0.15, last_end)
        if e < s:
            e = s
        last_end = e
        words.append({"w": w, "start": round(s, 2), "end": round(e, 2)})

    full_text = str(res.get("text") or "").strip() or " ".join(x["w"] for x in words)
    segments = _group_words_into_segments(words)
    tails = find_untranscribed_vocal_tails(vocal_windows, words)
    return {
        "model": model_id,
        "language": lang_clean or "auto",
        "wall_s": round(time.monotonic() - t0, 2),
        "full_text": full_text,
        "segments": segments,
        "words": words,
        "untranscribed_vocal_tails": tails,
    }
