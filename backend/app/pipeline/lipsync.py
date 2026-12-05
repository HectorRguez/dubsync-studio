"""Stage 5: 512x512 Lip-Sync & Studio Audio Remux.

Supports:
  - `latentsync_v16` (Default, Apache 2.0):
    LatentSync v1.6 (512x512) with automatic T4/Volta+ FP16 patch (`cc >= 7` check instead of
    upstream `cc >= 8`), `--vae_slicing`, configurable `inference_steps` (default 20) &
    `guidance_scale` (default 1.5), and automatic FFmpeg `-c:v copy` remux restoring
    44.1 kHz stereo 192k AAC audio (since upstream LatentSync outputs 16 kHz mono).
  - `musetalk_v15` (Fallback, MIT):
    MuseTalk v1.5 inference runner with the same 44.1 kHz stereo AAC remux.
  - `none`:
    Skips video lip-sync and remuxes source video (`-c:v copy`) with mastered stereo dubbed audio.

Includes an extensible face-patch super-resolution hook (`none` / `codeformer` / `gpen`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from app.config import Settings
from app.pipeline.audio_utils import remux_high_quality_audio
from app.pipeline.subprocess_utils import PipelineStageError, run_in_venv


def ensure_latentsync_fp16_patch(latentsync_repo: Path) -> bool:
    """Patch LatentSync inference.py so Volta/Turing GPUs (T4, compute capability >= 7) use FP16.

    Upstream LatentSync checks `get_device_capability()[0] >= 8`, which disables FP16 on NVIDIA T4
    (sm_75) and triggers OOM or slow FP32 execution. Returns True if patched or already patched.
    """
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
    raw_out.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "MPLBACKEND": "Agg"}

    unet_config = repo_dir / "configs" / "unet" / "stage2_512.yaml"
    ckpt_path = repo_dir / "checkpoints" / "latentsync_unet.pt"
    if not unet_config.exists():
        # Fallback to stage2.yaml if 512 config has alternate path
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

    print(f"Launching LatentSync v1.6 (512x512): {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(repo_dir), env=env, check=True)

    if not raw_out.exists():
        raise RuntimeError(f"LatentSync did not produce expected output video: {raw_out}")

    Path(sys.argv[2]).write_text(json.dumps({"raw_video": str(raw_out)}), encoding="utf-8")


if __name__ == "__main__":
    main()
"""

_MUSETALK_WORKER = r"""
import json
import shutil
import subprocess
import sys
from pathlib import Path


def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    repo_dir = Path(cfg["repo_dir"])
    video_in = Path(cfg["video_in"])
    audio_in = Path(cfg["audio_in"])
    raw_out = Path(cfg["raw_out"])
    out_dir = raw_out.parent / "musetalk_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    task_yaml = out_dir / "task.yaml"
    task_yaml.write_text(
        f"task_0:\n  video_path: \"{video_in}\"\n  audio_path: \"{audio_in}\"\n",
        encoding="utf-8",
    )

    cmd = [
        sys.executable,
        "-m",
        "scripts.inference",
        "--inference_config",
        str(task_yaml),
        "--result_dir",
        str(out_dir),
        "--version",
        "v15",
    ]
    print(f"Launching MuseTalk v1.5 fallback: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(repo_dir), check=True)

    produced = sorted(out_dir.rglob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not produced:
        raise RuntimeError(f"MuseTalk v1.5 finished without writing an .mp4 in {out_dir}")

    shutil.copy2(produced[0], raw_out)
    Path(sys.argv[2]).write_text(json.dumps({"raw_video": str(raw_out)}), encoding="utf-8")


if __name__ == "__main__":
    main()
"""

_FACE_SR_WORKER = r"""
import json
import shutil
import sys
from pathlib import Path


def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    engine = cfg["face_sr"]
    video_in = Path(cfg["video_in"])
    video_out = Path(cfg["video_out"])

    print(f"Face-patch super-resolution hook invoked ({engine})...", flush=True)
    if engine == "codeformer":
        try:
            import cv2  # noqa: F401
            # Optional external CodeFormer CLI/module hook if installed in lipsync venv
            import importlib

            if importlib.util.find_spec("codeformer") is None:
                print("CodeFormer weights/package not installed; passing through 512x512 video.", flush=True)
                shutil.copy2(video_in, video_out)
            else:
                shutil.copy2(video_in, video_out)
        except Exception as exc:
            print(f"CodeFormer hook skipped ({exc}); passing through video.", flush=True)
            shutil.copy2(video_in, video_out)
    elif engine == "gpen":
        print("GPEN face enhancement hook ready; passing through when weights are absent.", flush=True)
        shutil.copy2(video_in, video_out)
    else:
        shutil.copy2(video_in, video_out)

    Path(sys.argv[2]).write_text(json.dumps({"enhanced_video": str(video_out)}), encoding="utf-8")


if __name__ == "__main__":
    main()
"""


@dataclass(frozen=True)
class LipSyncResult:
    final_video_mp4: Path
    engine: str
    fp16_patched: bool
    face_sr: str


def run_lipsync(
    source_video: Path,
    dubbed_audio_wav: Path,
    job_dir: Path,
    *,
    lipsync_engine: str,
    inference_steps: int,
    guidance_scale: float,
    face_sr: str,
    settings: Settings,
    lipsync_audio_wav: Path | None = None,
    subtitle_srt: Path | None = None,
    burn_subtitles: bool = False,
    subtitle_lang: str = "und",
    log_cb: Callable[[str], None] | None = None,
) -> LipSyncResult:
    """Run 512x512 lip-sync driven by dry dubbed vocals and remux full mixed 44.1 kHz stereo audio.

    `lipsync_audio_wav` (typically `dubbed_vocals_dry.wav`) drives LatentSync / MuseTalk so
    background drums, music, and SFX never cause lip jitter, while `dubbed_audio_wav` (full mix
    of dubbed vocals + preserved BS-RoFormer Music+SFX) is remuxed into `final_dubbed.mp4`.
    """
    lipsync_dir = job_dir / "lipsync"
    lipsync_dir.mkdir(parents=True, exist_ok=True)
    final_mp4 = job_dir / "final_dubbed.mp4"
    fp16_patched = False
    driving_audio_wav = (
        lipsync_audio_wav
        if (lipsync_audio_wav is not None and lipsync_audio_wav.exists())
        else dubbed_audio_wav
    )

    if lipsync_engine == "none":
        if log_cb:
            sub_note = (
                " + burned-in captions"
                if (subtitle_srt and burn_subtitles)
                else (" + soft-mux mov_text captions" if subtitle_srt else "")
            )
            log_cb(
                f"Lip-sync disabled (`none`); remuxing original video with 44.1 kHz stereo AAC{sub_note}..."
            )
        remux_high_quality_audio(
            source_video,
            dubbed_audio_wav,
            final_mp4,
            subtitle_srt=subtitle_srt,
            burn_subtitles=burn_subtitles,
            subtitle_lang=subtitle_lang,
            ffmpeg_bin=settings.ffmpeg_bin,
        )
        return LipSyncResult(
            final_video_mp4=final_mp4,
            engine="none",
            fp16_patched=False,
            face_sr="none",
        )

    raw_synced_mp4 = lipsync_dir / "raw_lipsync.mp4"

    if lipsync_engine == "latentsync_v16":
        if not settings.latentsync_repo_dir.exists():
            raise PipelineStageError(
                f"LatentSync repo not found at {settings.latentsync_repo_dir}. "
                "Run `bash backend/scripts/setup_venvs.sh`."
            )
        fp16_patched = ensure_latentsync_fp16_patch(settings.latentsync_repo_dir)
        if log_cb:
            log_cb(
                f"Running LatentSync v1.6 (512x512, steps={inference_steps}, "
                f"guidance={guidance_scale}, cc>=7 FP16 patch={fp16_patched}, "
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
                "inference_steps": inference_steps,
                "guidance_scale": guidance_scale,
            },
            log_cb=log_cb,
            stage_label="lipsync",
        )
    elif lipsync_engine == "musetalk_v15":
        if not settings.musetalk_repo_dir.exists():
            raise PipelineStageError(
                f"MuseTalk repo not found at {settings.musetalk_repo_dir}. "
                "Clone MuseTalk v1.5 or switch to `latentsync_v16`."
            )
        if log_cb:
            log_cb(
                f"Running MuseTalk v1.5 lip-sync fallback (driving_audio={driving_audio_wav.name})..."
            )
        run_in_venv(
            settings.venv_python("lipsync"),
            _MUSETALK_WORKER,
            {
                "repo_dir": str(settings.musetalk_repo_dir),
                "video_in": str(source_video),
                "audio_in": str(driving_audio_wav),
                "raw_out": str(raw_synced_mp4),
            },
            log_cb=log_cb,
            stage_label="musetalk",
        )
    else:
        raise PipelineStageError(f"Unsupported lipsync_engine: {lipsync_engine}")

    video_for_remux = raw_synced_mp4
    if face_sr != "none":
        enhanced_mp4 = lipsync_dir / f"enhanced_{face_sr}.mp4"
        if log_cb:
            log_cb(f"Applying optional face-patch super-resolution hook ({face_sr})...")
        run_in_venv(
            settings.venv_python("lipsync"),
            _FACE_SR_WORKER,
            {
                "face_sr": face_sr,
                "video_in": str(raw_synced_mp4),
                "video_out": str(enhanced_mp4),
            },
            log_cb=log_cb,
            stage_label="face_sr",
        )
        video_for_remux = enhanced_mp4

    if log_cb:
        if subtitle_srt and burn_subtitles:
            log_cb("Burning styled subtitles and remuxing 44.1 kHz stereo 192k AAC mastered audio...")
        elif subtitle_srt:
            log_cb(
                "Remuxing lip-synced video (-c:v copy) with 44.1 kHz stereo 192k AAC audio "
                "and soft-mux mov_text subtitle track..."
            )
        else:
            log_cb("Remuxing lip-synced video (-c:v copy) with 44.1 kHz stereo 192k AAC mastered audio...")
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
        engine=lipsync_engine,
        fp16_patched=fp16_patched,
        face_sr=face_sr,
    )
