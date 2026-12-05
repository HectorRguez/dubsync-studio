"""Stage 1: Stem Separation using BS-RoFormer (ep_317) or Mel-Band RoFormer (ep_3005).

Runs inside the isolated `stems` Python 3.11 uv environment via `audio-separator`.
BS-RoFormer (`bs_roformer`, ep_317, MIT) is the default: +5.1 dB better Music+SFX preservation
(18.2 dB BG / 29.3 dB Vocals SI-SNR) and 2x faster than Mel-Band RoFormer (`mel_roformer`, ep_3005).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from app.config import Settings
from app.pipeline.audio_utils import extract_audio_wav
from app.pipeline.subprocess_utils import PipelineStageError, run_in_venv

STEM_MODEL_CHECKPOINTS: dict[str, str] = {
    "bs_roformer": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
    "mel_roformer": "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt",
    # Backward-compatible aliases
    "bs_roformer_ep317": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
    "mel_band_roformer_ep3005": "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt",
}

_STEMS_WORKER_SCRIPT = r"""
import json
import shutil
import sys
from pathlib import Path

from audio_separator.separator import Separator


def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    input_wav = Path(cfg["input_wav"])
    work_dir = Path(cfg["work_dir"])
    vocals_out = Path(cfg["vocals_out"])
    bg_out = Path(cfg["bg_out"])
    model_filename = cfg["model_filename"]
    model_dir = Path(cfg["model_dir"])
    work_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading audio-separator model: {model_filename}", flush=True)
    separator = Separator(
        output_dir=str(work_dir),
        output_format="WAV",
        model_file_dir=str(model_dir),
        normalization_threshold=0.95,
    )
    separator.load_model(model_filename=model_filename)
    output_files = separator.separate(str(input_wav))
    print(f"audio-separator produced: {output_files}", flush=True)

    vocals_src = None
    bg_src = None
    for f in output_files:
        p = Path(f)
        if not p.is_absolute():
            p = work_dir / p
        lower = p.name.lower()
        if "(vocals)" in lower or "vocal" in lower and "instrumental" not in lower and "no_vocals" not in lower:
            vocals_src = p
        else:
            bg_src = p

    if vocals_src is None or bg_src is None:
        raise RuntimeError(f"Expected vocals + instrumental stems, got: {output_files}")

    shutil.copy2(vocals_src, vocals_out)
    shutil.copy2(bg_src, bg_out)

    Path(sys.argv[2]).write_text(
        json.dumps(
            {
                "vocals_wav": str(vocals_out),
                "bg_wav": str(bg_out),
                "model_filename": model_filename,
            }
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
"""


@dataclass(frozen=True)
class StemResult:
    source_wav: Path
    vocals_wav: Path
    bg_wav: Path
    model_filename: str


def run_stem_separation(
    source_video: Path,
    job_dir: Path,
    *,
    stem_model: str,
    settings: Settings,
    log_cb: Callable[[str], None] | None = None,
) -> StemResult:
    """Extract clean vocals + room-tone/background stems from source video."""
    model_filename = STEM_MODEL_CHECKPOINTS.get(stem_model)
    if not model_filename:
        raise PipelineStageError(
            f"Unsupported stem model '{stem_model}'. "
            f"Choose from: {', '.join(STEM_MODEL_CHECKPOINTS.keys())}"
        )

    stems_dir = job_dir / "stems"
    stems_dir.mkdir(parents=True, exist_ok=True)
    source_wav = stems_dir / "source_audio.wav"
    vocals_out = job_dir / "vocals_stem.wav"
    bg_out = job_dir / "bg_stem.wav"

    if log_cb:
        log_cb(f"Extracting 44.1 kHz stereo PCM audio from {source_video.name}...")
    extract_audio_wav(
        source_video,
        source_wav,
        sample_rate=44100,
        channels=2,
        ffmpeg_bin=settings.ffmpeg_bin,
    )

    if log_cb:
        log_cb(f"Separating stems with {stem_model} ({model_filename})...")

    run_in_venv(
        settings.venv_python("stems"),
        _STEMS_WORKER_SCRIPT,
        {
            "input_wav": str(source_wav),
            "work_dir": str(stems_dir / "raw"),
            "vocals_out": str(vocals_out),
            "bg_out": str(bg_out),
            "model_filename": model_filename,
            "model_dir": str(settings.models_dir / "audio_separator"),
        },
        log_cb=log_cb,
        stage_label="stems",
    )

    return StemResult(
        source_wav=source_wav,
        vocals_wav=vocals_out,
        bg_wav=bg_out,
        model_filename=model_filename,
    )
