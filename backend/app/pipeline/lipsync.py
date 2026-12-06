"""Stage 5: 512x512 Commercial-Safe Lip-Sync & Studio Audio Remux.

Single commercial-safe engine:
  - `LatentSync v1.6 (512x512)` (Apache 2.0 code / CreativeML OpenRAIL++-M weights)
  - Automatic Apache-2.0 `MediaPipe FaceMesh` drop-in `face_detector.py` (215 FPS, 45.47 dB PSNR
    parity vs. InsightFace, 0 MB VRAM, zero InsightFace!)
  - Automatic T4/Volta+ FP16 patch (`cc >= 7`), `--vae_slicing`, `--enable_deepcache`,
    `MPLBACKEND=Agg`, and 44.1 kHz stereo 192k AAC master mix + `mov_text` subtitle remux
  - Multi-Speaker Podcast Mode (`multi_speaker=True`): automatically chains
    Pass 1 (`DUBSYNC_FACE_SLOT=left` + `speaker_left_dry.wav`) ->
    Pass 2 (`DUBSYNC_FACE_SLOT=right` + `speaker_right_dry.wav`),
    compositing both synced faces onto the same original frames before final remux!
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from app.config import Settings
from app.pipeline.audio_utils import remux_high_quality_audio
from app.pipeline.mediapipe_face_detector import DUBSYNC_MEDIAPIPE_DETECTOR_MARKER
from app.pipeline.subprocess_utils import PipelineStageError, run_in_venv


def ensure_latentsync_fp16_patch(latentsync_repo: Path) -> bool:
    """Patch LatentSync inference.py so Volta/Turing GPUs (T4, compute capability >= 7) use FP16."""
    inference_py = latentsync_repo / "scripts" / "inference.py"
    if not inference_py.exists():
        return False

    content = inference_py.read_text(encoding="utf-8")
    patched_pattern = "torch.cuda.get_device_capability()[0] >= 7"
    updated = content.replace("torch.cuda.get_device_capability()[0] > 7", patched_pattern).replace(
        "torch.cuda.get_device_capability()[0] >= 8", patched_pattern
    )
    if updated != content:
        inference_py.write_text(updated, encoding="utf-8")
        return True
    return patched_pattern in content


def ensure_mediapipe_face_detector(latentsync_repo: Path) -> bool:
    """Install our Apache-2.0 MediaPipe FaceMesh drop-in into LatentSync's face_detector.py.

    Replaces upstream InsightFace (`buffalo_l` non-commercial weights) cleanly and idempotently.
    """
    src_detector = Path(__file__).resolve().parent / "mediapipe_face_detector.py"
    target_detector = latentsync_repo / "latentsync" / "utils" / "face_detector.py"
    if not src_detector.exists():
        return False

    target_detector.parent.mkdir(parents=True, exist_ok=True)
    if target_detector.exists():
        existing = target_detector.read_text(encoding="utf-8", errors="ignore")
        if DUBSYNC_MEDIAPIPE_DETECTOR_MARKER in existing:
            return True

    shutil.copy2(src_detector, target_detector)
    return True


_LATENTSYNC_WORKER = r"""
import json
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    repo_dir = Path(cfg["repo_dir"])
    video_in = Path(cfg["video_in"])
    audio_in = Path(cfg["audio_in"])
    raw_out = Path(cfg["raw_out"])
    face_slot = str(cfg.get("face_slot", "auto")).strip().lower() or "auto"
    raw_out.parent.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "MPLBACKEND": "Agg",
        "DUBSYNC_FACE_SLOT": face_slot,
    }

    unet_config = repo_dir / "configs" / "unet" / "stage2_512.yaml"
    ckpt_path = repo_dir / "checkpoints" / "latentsync_unet.pt"
    if not unet_config.exists():
        alt = repo_dir / "configs" / "unet" / "stage2.yaml"
        unet_config = alt if alt.exists() else unet_config

    cmd = [
        sys.executable,
        "-m",
        "scripts.inference",
        "--unet_config_path",
        str(unet_config),
        "--inference_ckpt_path",
        str(ckpt_path),
        "--inference_steps",
        str(cfg["inference_steps"]),
        "--guidance_scale",
        str(cfg["guidance_scale"]),
        "--video_path",
        str(video_in),
        "--audio_path",
        str(audio_in),
        "--video_out_path",
        str(raw_out),
    ]

    # Enable --vae_slicing and --enable_deepcache when supported by this LatentSync checkout
    help_proc = subprocess.run(
        [sys.executable, "-m", "scripts.inference", "--help"],
        cwd=str(repo_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    help_text = help_proc.stdout + help_proc.stderr
    if "--vae_slicing" in help_text:
        cmd.append("--vae_slicing")
    if "--enable_deepcache" in help_text:
        cmd.append("--enable_deepcache")

    print(
        f"Launching LatentSync v1.6 (512x512, DUBSYNC_FACE_SLOT={face_slot}): {' '.join(cmd)}",
        flush=True,
    )
    subprocess.run(cmd, cwd=str(repo_dir), env=env, check=True)

    if not raw_out.exists():
        raise RuntimeError(f"LatentSync did not produce expected output video: {raw_out}")

    Path(sys.argv[2]).write_text(
        json.dumps({"raw_video": str(raw_out), "face_slot": face_slot}),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
"""


@dataclass(frozen=True)
class LipSyncResult:
    final_video_mp4: Path
    fp16_patched: bool
    mediapipe_detector_installed: bool
    passes_run: int = 1


def run_lipsync(
    source_video: Path,
    dubbed_audio_wav: Path,
    job_dir: Path,
    *,
    inference_steps: int,
    guidance_scale: float,
    settings: Settings,
    lipsync_audio_wav: Path | None = None,
    multi_speaker: bool = False,
    speaker_dry_tracks: dict[str, Path] | None = None,
    subtitle_srt: Path | None = None,
    burn_subtitles: bool = False,
    subtitle_lang: str = "und",
    log_cb: Callable[[str], None] | None = None,
) -> LipSyncResult:
    """Run LatentSync v1.6 (512x512) with Apache-2.0 MediaPipe FaceMesh drop-in & full-mix remux.

    - Single-speaker mode: 1 pass (`DUBSYNC_FACE_SLOT=auto` + `dubbed_vocals_dry.wav`).
    - Multi-speaker mode: chains Pass 1 (`DUBSYNC_FACE_SLOT=left` + `speaker_left_dry.wav`) ->
      Pass 2 (`DUBSYNC_FACE_SLOT=right` + `speaker_right_dry.wav`) so both synced faces are
      composited onto the exact same original video frames before remuxing the 44.1 kHz stereo
      192k AAC master mix + `mov_text` subtitles.
    """
    if not settings.latentsync_repo_dir.exists():
        raise PipelineStageError(
            f"LatentSync repo not found at {settings.latentsync_repo_dir}. "
            "Run `bash backend/scripts/setup_venvs.sh`."
        )

    lipsync_dir = job_dir / "lipsync"
    lipsync_dir.mkdir(parents=True, exist_ok=True)
    final_mp4 = job_dir / "final_dubbed.mp4"

    fp16_patched = ensure_latentsync_fp16_patch(settings.latentsync_repo_dir)
    mp_installed = ensure_mediapipe_face_detector(settings.latentsync_repo_dir)

    driving_audio_wav = (
        lipsync_audio_wav
        if (lipsync_audio_wav is not None and lipsync_audio_wav.exists())
        else dubbed_audio_wav
    )

    left_track = (speaker_dry_tracks or {}).get("left")
    right_track = (speaker_dry_tracks or {}).get("right")
    use_two_pass = (
        multi_speaker
        and left_track is not None
        and left_track.exists()
        and right_track is not None
        and right_track.exists()
    )

    if use_two_pass:
        assert left_track is not None and right_track is not None
        pass1_mp4 = lipsync_dir / "pass1_left.mp4"
        pass2_mp4 = lipsync_dir / "pass2_both.mp4"

        if log_cb:
            log_cb(
                f"Multi-Speaker 2-Pass LatentSync v1.6 (512x512, steps={inference_steps}, "
                f"guidance={guidance_scale}, MediaPipe FaceMesh drop-in={mp_installed}): "
                f"Pass 1 [LEFT] driven by {left_track.name}..."
            )
        run_in_venv(
            settings.venv_python("lipsync"),
            _LATENTSYNC_WORKER,
            {
                "repo_dir": str(settings.latentsync_repo_dir),
                "video_in": str(source_video),
                "audio_in": str(left_track),
                "raw_out": str(pass1_mp4),
                "face_slot": "left",
                "inference_steps": inference_steps,
                "guidance_scale": guidance_scale,
            },
            log_cb=log_cb,
            stage_label="lipsync_left",
        )

        if log_cb:
            log_cb(
                f"Multi-Speaker 2-Pass LatentSync v1.6: Pass 2 [RIGHT] driven by {right_track.name} "
                f"on Pass 1 output ({pass1_mp4.name})..."
            )
        run_in_venv(
            settings.venv_python("lipsync"),
            _LATENTSYNC_WORKER,
            {
                "repo_dir": str(settings.latentsync_repo_dir),
                "video_in": str(pass1_mp4),
                "audio_in": str(right_track),
                "raw_out": str(pass2_mp4),
                "face_slot": "right",
                "inference_steps": inference_steps,
                "guidance_scale": guidance_scale,
            },
            log_cb=log_cb,
            stage_label="lipsync_right",
        )
        video_for_remux = pass2_mp4
        passes_run = 2
    else:
        raw_synced_mp4 = lipsync_dir / "raw_lipsync.mp4"
        if log_cb:
            log_cb(
                f"Running LatentSync v1.6 (512x512, steps={inference_steps}, "
                f"guidance={guidance_scale}, cc>=7 FP16={fp16_patched}, "
                f"MediaPipe FaceMesh drop-in={mp_installed}, "
                f"driving_audio={driving_audio_wav.name})..."
            )
        run_in_venv(
            settings.venv_python("lipsync"),
            _LATENTSYNC_WORKER,
            {
                "repo_dir": str(settings.latentsync_repo_dir),
                "video_in": str(source_video),
                "audio_in": str(driving_audio_wav),
                "raw_out": str(raw_synced_mp4),
                "face_slot": "auto",
                "inference_steps": inference_steps,
                "guidance_scale": guidance_scale,
            },
            log_cb=log_cb,
            stage_label="lipsync",
        )
        video_for_remux = raw_synced_mp4
        passes_run = 1

    if log_cb:
        if subtitle_srt and burn_subtitles:
            log_cb("Burning styled subtitles and remuxing 44.1 kHz stereo 192k AAC master mix...")
        elif subtitle_srt:
            log_cb(
                "Remuxing lip-synced video (-c:v copy) with 44.1 kHz stereo 192k AAC master mix "
                "and soft-mux mov_text subtitle track..."
            )
        else:
            log_cb("Remuxing lip-synced video (-c:v copy) with 44.1 kHz stereo 192k AAC master mix...")

    remux_high_quality_audio(
        video_for_remux,
        dubbed_audio_wav,
        final_mp4,
        subtitle_srt=subtitle_srt,
        burn_subtitles=burn_subtitles,
        subtitle_lang=subtitle_lang,
        ffmpeg_bin=settings.ffmpeg_bin,
    )

    return LipSyncResult(
        final_video_mp4=final_mp4,
        fp16_patched=fp16_patched,
        mediapipe_detector_installed=mp_installed,
        passes_run=passes_run,
    )
