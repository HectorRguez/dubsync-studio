"""Stage 3b/3c — GPU voice work (OpenVoice v2 timbre, Drama 3 lines) behind an on-disk cache.

Two caches in `<out>/voice/` make `--script` resumes cheap and keep unedited lines identical:
  - `anchor_cache/`: each speaker's cloned anchor. Changing the casting, gender, accent, language, reference
    windows, or source video rebuilds it. Without a `ref:` note, the windows come from the cues, so editing one can too.
  - `drama3_cache/`: each synthesized line, keyed by its text, style, speaker, and anchor.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

from libredub.common.script_vtt import hash_voice_job
from libredub.config import BUNDLED_ANCHOR_MODEL
from libredub.gpu.client import GPUClient
from libredub.stage3_voice.batching import TTSBatch
from libredub.stage3_voice.gpu_openvoice import OPENVOICE_TAU
from libredub.types import DubOptions

Anchor = tuple[bytes, str]  # (wav bytes, spoken text)


def _write_atomic(path: Path, data: bytes) -> None:
    """Never leave a half-written file in a cache."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


class VoiceEngine:
    def __init__(
        self,
        gpu: GPUClient,
        voice_dir: Path,
        *,
        job_id: str,
        video_bytes: bytes,
        ref_windows: dict[str, list[list[float]]],
        speaker_casting: dict[str, str],
        options: DubOptions,
        log: Callable[[str], None],
    ) -> None:
        self._gpu = gpu
        self._job_id = job_id
        self._video_bytes = video_bytes
        self._ref_windows = ref_windows
        self._casting = speaker_casting
        self._log = log
        self._anchor_recipe = [
            hashlib.sha256(video_bytes).hexdigest(),
            options.target_lang,
            options.accent,
            "",  # slot of a removed option: keeps existing anchor caches valid
            BUNDLED_ANCHOR_MODEL,
            OPENVOICE_TAU,
        ]
        self._anchor_cache = voice_dir / "anchor_cache"
        self._line_cache = voice_dir / "drama3_cache"

    def _anchor_path(self, speaker_id: str) -> Path:
        # Text goes through the WebVTT script on resumes, which collapses whitespace and swaps "|" for "/".
        recipe = [
            v.replace("|", "/").split() if isinstance(v, str) else v
            for v in (*self._anchor_recipe, speaker_id, self._casting.get(speaker_id, ""))
        ]
        windows = [[round(float(a), 3), round(float(b), 3)] for a, b in self._ref_windows.get(speaker_id, [])]
        digest = hashlib.sha256(json.dumps([recipe, windows]).encode("utf-8")).hexdigest()[:20]
        return self._anchor_cache / f"{digest}.wav"

    def cached_anchors(self, native_anchors: dict[str, tuple[Path, str]]) -> dict[str, Anchor]:
        """Return the cloned anchors that earlier runs already built from these native anchors."""
        found: dict[str, Anchor] = {}
        for spk, (_path, text) in native_anchors.items():
            wav, txt = self._anchor_path(spk), self._anchor_path(spk).with_suffix(".txt")
            # Every bundled recording speaks its own text, so the text tells which one a cached voice came from.
            if wav.exists() and txt.exists() and txt.read_text(encoding="utf-8") == text:
                found[spk] = (wav.read_bytes(), text)
        if found:
            self._log(f"Stage 3: reusing cached voice(s) for {', '.join(sorted(found))}.")
        return found

    def convert_anchors(
        self, native_anchors: dict[str, tuple[Path, str]]
    ) -> tuple[dict[str, Anchor], dict[str, Any]]:
        """Give each native anchor the original actor's timbre (OpenVoice v2) and cache the result."""
        native = {spk: (path.read_bytes(), text) for spk, (path, text) in native_anchors.items()}
        converted, stats = self._gpu.convert_voices(
            {spk: self._ref_windows.get(spk, []) for spk in native},
            {spk: [(f"anchor_{spk}", wav)] for spk, (wav, _text) in native.items()},
            stage_job_id=self._job_id,
            fallback_video_bytes=self._video_bytes,
        )
        anchors: dict[str, Anchor] = {}
        for spk, (wav, text) in native.items():
            cloned = converted.get(f"anchor_{spk}")
            if cloned:
                path = self._anchor_path(spk)
                _write_atomic(path, cloned)
                _write_atomic(path.with_suffix(".txt"), text.encode("utf-8"))
            else:
                reason = stats.get("speakers_skipped", {}).get(spk)
                self._log(
                    f"Warning: [{spk}] has no usable reference audio ({reason}); dubbing with an uncloned native voice."
                )
            anchors[spk] = (cloned or wav, text)
        return anchors, stats

    def synthesize_batches(
        self, anchors: dict[str, Anchor], batches: list[TTSBatch]
    ) -> tuple[dict[int, Path], dict[str, Any]]:
        """Return `{batch index: wav}`, sending only uncached lines to Drama 3. Failed lines are absent."""
        anchor_hash = {spk: hashlib.sha256(wav).hexdigest()[:16] for spk, (wav, _text) in anchors.items()}
        path_by_idx = {
            b.index: self._line_cache
            / f"{hash_voice_job(b.speaker_id, b.text, b.delivery_style, anchor_hash[b.speaker_id])}.wav"
            for b in batches
        }
        misses = [b for b in batches if not path_by_idx[b.index].exists()]
        hits = len(batches) - len(misses)
        stats: dict[str, Any] = {"usd": 0.0}
        if hits:
            self._log(f"Stage 3 (lines): reusing {hits}/{len(batches)} cached line(s).")
        if misses:
            speakers = {b.speaker_id for b in misses}
            wavs, stats = self._gpu.synthesize_drama3(
                {spk: {"wav_bytes": wav, "text": text} for spk, (wav, text) in anchors.items() if spk in speakers},
                [
                    {
                        "key": str(b.index),
                        "speaker_id": b.speaker_id,
                        "text": b.text,
                        "delivery_style": b.delivery_style,
                    }
                    for b in misses
                ],
            )
            for b in misses:
                wav = wavs.get(str(b.index))
                if wav:
                    _write_atomic(path_by_idx[b.index], wav)
        ready = {idx: path for idx, path in path_by_idx.items() if path.exists()}
        return ready, stats
