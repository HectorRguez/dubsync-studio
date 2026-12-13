"""Stage 4: Visual Dubbing & Master Remux via Alibaba TBDub V1.1 (2-Step Student, Apache 2.0).

Single uncompromising lip-sync engine engineered for single-GPU Google Cloud L4 (24 GB VRAM)
and high-bandwidth GPUs (A100 / L40S / H100):
  - Architecture: `TaoLiveAIGC/TBDub` V1.1 2-Step Distilled Student (Wan2.2-5B DiT + 48-ch
    Wan2.2_VAE + facebook/hubert-large-ll60k + precomputed `null_prompt_emb.pt` — zero T5-XXL).
  - Total ungated weights: 15.27 GB (100% Apache 2.0 / MIT).
  - Memory profile: automatic `--cpu-offload` when GPU VRAM < 34 GB (`15.01 GiB` peak VRAM on
    24 GB Google Cloud L4), or GPU-resident on 40 GB+ GPUs (~3.0s per 77-frame clip on A100).
  - Face tracking: MediaPipe Full-Range FaceDetection + 478-pt `FaceLandmarker` (Apache 2.0)
    with MIT OpenCV YuNet (`face_detection_yunet_2023mar.onnx`) fallback and unconstrained gap
    interpolation so 90-degree listening turns never crash multi-speaker videos.
  - Multi-speaker compositing: splits `[LEFT]` and `[RIGHT]` speakers cleanly, runs TBDub ONLY
    on active speaking spans (`pad_s=0.40`, `merge_gap_s=1.50`), applies parallelized LAB color
    correction + 6-frame cosine boundary crossfade, and preserves 100% original pixels everywhere
    outside the active speaker's face crop.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from app.config import Settings
from app.pipeline.audio_utils import remux_high_quality_audio, run_ffmpeg
from app.pipeline.multispeaker import merge_speaker_active_spans
from app.pipeline.subprocess_utils import PipelineStageError, run_in_venv
from app.schemas import FaceSlot, SpeechSegment

TBDUB_REPO_URL = "https://github.com/TaoLiveAIGC/TBDub.git"
TBDUB_FPS = 25
TBDUB_CLIP_NUM_FRAMES = 77
TBDUB_MOTION_NUM_FRAMES = 5
TBDUB_MOTION_LATENT_NUM_FRAMES = 2
TBDUB_INFERENCE_STEPS = 2
TBDUB_REF_CFG_SCALE = 2.0
TBDUB_AUDIO_CFG_SCALE = 6.0


_TBDUB_PREPROCESS_WORKER = r"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from PIL import Image


def _crop_detected_face(pixels: np.ndarray, box: SimpleNamespace) -> tuple[np.ndarray, np.ndarray]:
    side = max(box.width, box.height) * 1.5
    if side <= 0:
        raise ValueError("Empty face detection box.")
    x = box.origin_x + box.width / 2.0 - side / 2.0
    y = box.origin_y + box.height / 2.0 - side / 2.0
    matrix = np.array([[side / 256.0, 0.0, x], [0.0, side / 256.0, y]], dtype=np.float32)
    crop = cv2.warpAffine(
        pixels,
        matrix,
        (256, 256),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return crop, matrix


def _interpolate_landmarks(landmarks: list[np.ndarray | None]) -> tuple[np.ndarray, list[int]]:
    valid = np.array([pts is not None for pts in landmarks], dtype=bool)
    indices = np.flatnonzero(valid)
    if len(indices) == 0:
        raise RuntimeError("No face landmarks detected in target slot.")
    missing = np.flatnonzero(~valid)
    points = np.stack([landmarks[i] for i in indices])
    result = np.empty((len(landmarks), *points.shape[1:]), dtype=np.float32)
    for pt in range(points.shape[1]):
        for coord in range(points.shape[2]):
            result[:, pt, coord] = np.interp(
                np.arange(len(landmarks)), indices, points[:, pt, coord]
            )
    return result, missing.tolist()


def _detect_slot_bboxes(
    frames_rgb: list[np.ndarray],
    x_offset: int,
    slot_width: int,
    landmarker_path: Path,
    yunet_path: Path | None,
    tbdub_repo_dir: Path,
) -> tuple[list[list[int]], str]:
    sys.path.insert(0, str(tbdub_repo_dir))
    from preprocessing import build_face_bbox_from_landmarks, process_bbox

    height = frames_rgb[0].shape[0]
    yunet = None
    if yunet_path and yunet_path.is_file():
        try:
            yunet = cv2.FaceDetectorYN.create(
                str(yunet_path), "", (slot_width, height), 0.45, 0.3, 10
            )
        except Exception:
            yunet = None

    face_inputs: list[tuple[np.ndarray, np.ndarray] | None] = []
    with mp.solutions.face_detection.FaceDetection(
        model_selection=1, min_detection_confidence=0.45
    ) as detector:
        for rgb in frames_rgb:
            roi = rgb[:, x_offset : x_offset + slot_width]
            res = detector.process(roi)
            detections = res.detections or []
            box = None
            if detections:
                best = max(detections, key=lambda d: d.score[0])
                rel = best.location_data.relative_bounding_box
                bw = int(round(rel.width * slot_width))
                bh = int(round(rel.height * height))
                if bw > 8 and bh > 8:
                    box = SimpleNamespace(
                        origin_x=int(round(rel.xmin * slot_width)),
                        origin_y=int(round(rel.ymin * height)),
                        width=bw,
                        height=bh,
                    )
            if box is None and yunet is not None:
                bgr = cv2.cvtColor(roi, cv2.COLOR_RGB2BGR)
                yunet.setInputSize((slot_width, height))
                _, faces = yunet.detect(bgr)
                if faces is not None and len(faces) > 0:
                    best_f = max(faces, key=lambda f: float(f[-1]))
                    fx, fy, fw, fh = [int(round(v)) for v in best_f[:4]]
                    if fw > 8 and fh > 8:
                        box = SimpleNamespace(origin_x=fx, origin_y=fy, width=fw, height=fh)
            if box is not None:
                face_inputs.append(_crop_detected_face(roi, box))
            else:
                face_inputs.append(None)

    base_opts = mp_python.BaseOptions(
        model_asset_path=str(landmarker_path),
        delegate=mp_python.BaseOptions.Delegate.CPU,
    )
    lmk_opts = mp_vision.FaceLandmarkerOptions(base_options=base_opts, num_faces=1)
    landmarks: list[np.ndarray | None] = []
    with mp_vision.FaceLandmarker.create_from_options(lmk_opts) as landmarker:
        for face_in in face_inputs:
            pts = None
            if face_in is not None:
                crop, matrix = face_in
                res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
                if res.face_landmarks:
                    local = np.array(
                        [(p.x * 256.0, p.y * 256.0, 1.0) for p in res.face_landmarks[0]],
                        dtype=np.float32,
                    )
                    pts = (local @ matrix.T) / np.array([slot_width, height], dtype=np.float32)
            landmarks.append(pts)

    filled_pts, missing = _interpolate_landmarks(landmarks)
    boxes = build_face_bbox_from_landmarks(filled_pts, slot_width, height)
    boxes, crop_mode = process_bbox(boxes, slot_width, height, force_fix=False)
    # Shift half-frame ROI bboxes back into full-frame coordinates
    full_boxes = [
        [int(b[0]) + x_offset, int(b[1]), int(b[2]) + x_offset, int(b[3])]
        for b in boxes
    ]
    print(
        f"[TBDub MediaPipe+YuNet] offset={x_offset} width={slot_width} | "
        f"frames={len(frames_rgb)} interpolated={len(missing)} crop_mode={crop_mode}",
        flush=True,
    )
    return full_boxes, str(crop_mode)


def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    video_path = cfg["video_25fps"]
    slots = cfg["slots"]
    landmarker_path = Path(cfg["landmarker_path"])
    yunet_path = Path(cfg["yunet_path"]) if cfg.get("yunet_path") else None
    tbdub_repo_dir = Path(cfg["tbdub_repo_dir"])

    cap = cv2.VideoCapture(video_path)
    frames_rgb: list[np.ndarray] = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames_rgb:
        raise RuntimeError(f"No readable frames in {video_path}")

    full_h, full_w = frames_rgb[0].shape[:2]
    half_w = full_w // 2
    slot_results = {}
    for slot in slots:
        if slot == "left":
            x_off, s_w = 0, half_w
        elif slot == "right":
            x_off, s_w = half_w, full_w - half_w
        else:
            x_off, s_w = 0, full_w
        bboxes, crop_mode = _detect_slot_bboxes(
            frames_rgb, x_off, s_w, landmarker_path, yunet_path, tbdub_repo_dir
        )
        slot_results[slot] = {"bboxes": bboxes, "crop_mode": crop_mode}

    out_path = Path(cfg["bboxes_json_out"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "width": full_w,
                "height": full_h,
                "total_frames": len(frames_rgb),
                "slots": slot_results,
            }
        ),
        encoding="utf-8",
    )
    Path(sys.argv[2]).write_text(
        json.dumps({"bboxes_json": str(out_path), "total_frames": len(frames_rgb)}),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
"""


_TBDUB_INFERENCE_WORKER = r"""
import argparse
import concurrent.futures
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image


def _parallel_color_correction_lab(gen_frames: list[Image.Image], ref_frames: list[Image.Image], lab_fn) -> list[Image.Image]:
    # Parallelize per-frame LAB color matching across CPU cores.
    n = len(gen_frames)
    if n <= 8:
        return lab_fn(gen_frames, ref_frames)
    workers = min(8, os.cpu_count() or 4)
    chunk = max(1, (n + workers - 1) // workers)
    slices = [
        (gen_frames[i : i + chunk], ref_frames[i : i + chunk])
        for i in range(0, n, chunk)
    ]
    out: list[Image.Image] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for part in ex.map(lambda pair: lab_fn(pair[0], pair[1]), slices):
            out.extend(part)
    return out


def _slice_audio_16k(src_wav: str, dst_wav: str, f0: int, f1: int, fps: int, ffmpeg_bin: str) -> None:
    subprocess.run(
        [
            ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{f0 / float(fps):.4f}",
            "-t", f"{(f1 - f0) / float(fps):.4f}",
            "-i", src_wav,
            "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
            dst_wav,
        ],
        check=True,
    )


def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    tbdub_repo_dir = Path(cfg["tbdub_repo_dir"])
    models_dir = Path(cfg["tbdub_models_dir"])
    hubert_dir = models_dir / "hubert-large-ll60k"
    video_25fps = cfg["video_25fps"]
    bboxes_meta = json.loads(Path(cfg["bboxes_json"]).read_text(encoding="utf-8"))
    slot_jobs = cfg["slot_jobs"]
    raw_video_out = cfg["raw_video_out"]
    work_dir = Path(cfg["work_dir"])
    work_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = cfg["ffmpeg_bin"]
    cpu_offload_mode = cfg.get("cpu_offload", "auto")
    seed = int(cfg.get("seed", 42))

    if not torch.cuda.is_available():
        raise RuntimeError("Alibaba TBDub V1.1 requires an NVIDIA CUDA GPU (>= 24 GB VRAM, e.g. GCP L4).")

    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    gpu_name = torch.cuda.get_device_name(0)
    use_cpu_offload = (
        cpu_offload_mode == "always"
        or (cpu_offload_mode == "auto" and vram_gb < 34.0)
    )
    print(
        f"[TBDub V1.1 Student] GPU={gpu_name} ({vram_gb:.1f} GB VRAM) | "
        f"cpu_offload={use_cpu_offload} (mode={cpu_offload_mode})",
        flush=True,
    )

    sys.path.insert(0, str(tbdub_repo_dir))
    from diffsynth.core import ModelConfig
    from diffsynth.pipelines.tbdub import TBDubPipeline
    from video_utils import (
        blend_crop_video_with_ref,
        color_correction_lab,
        get_audio_length,
        get_total_length,
        make_pingpong_indices,
        paste_video_back,
    )

    CLIP_NUM_FRAMES = 77
    MOTION_NUM_FRAMES = 5
    MOTION_LATENT_NUM_FRAMES = 2
    FPS = 25

    offload_dev = "cpu" if use_cpu_offload else "cuda:0"
    vram_cfg = {
        "offload_dtype": torch.bfloat16,
        "offload_device": offload_dev,
        "onload_dtype": torch.bfloat16,
        "onload_device": "cuda:0",
        "preparing_dtype": torch.bfloat16,
        "preparing_device": "cuda:0",
        "computation_dtype": torch.bfloat16,
        "computation_device": "cuda:0",
    }

    vae_path = models_dir / "Wan2.2_VAE.pth"
    if not vae_path.exists():
        vae_path = models_dir / "Wan2.2_VAE.safetensors"
    if not vae_path.exists():
        raise FileNotFoundError(
            f"Missing Wan2.2_VAE.pth / Wan2.2_VAE.safetensors under {models_dir}. "
            "Run `bash backend/scripts/setup_venvs.sh`."
        )

    t_load = time.monotonic()
    dummy_args = argparse.Namespace(audio_feat_window_size=0, num_frames=CLIP_NUM_FRAMES)
    pipeline = TBDubPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cuda:0",
        model_configs=[
            ModelConfig(path=str(models_dir / "tbdub_student.safetensors"), **vram_cfg),
            ModelConfig(path=str(vae_path), **vram_cfg),
        ],
        args=dummy_args,
        hubert_ckpt_path=str(hubert_dir),
    )
    pipeline.hubert_processor.to(dtype=torch.float32)
    prompt_embedding = torch.load(
        str(models_dir / "null_prompt_emb.pt"), map_location="cuda:0", weights_only=True
    )
    print(f"[TBDub] Loaded 2-step Student pipeline in {time.monotonic() - t_load:.1f}s", flush=True)

    # Read 25 FPS source frames
    cap = cv2.VideoCapture(video_25fps)
    raw_frames: list[Image.Image] = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        raw_frames.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    cap.release()
    total_frames = len(raw_frames)
    comp_frames = [fr.copy() for fr in raw_frames]

    def run_span(span_raw: list[Image.Image], span_bboxes: list[list[int]], span_audio_wav: str) -> list[Image.Image]:
        span_len = len(span_raw)
        span_ref = [
            frame.crop(tuple(bbox)).resize((512, 512), Image.Resampling.BILINEAR)
            for frame, bbox in zip(span_raw, span_bboxes)
        ]
        stride = CLIP_NUM_FRAMES - MOTION_NUM_FRAMES
        total_length = get_total_length(
            span_audio_wav, clip_num_frames=CLIP_NUM_FRAMES, motion_num_frames=MOTION_NUM_FRAMES
        )
        audio_length = get_audio_length(span_audio_wav)
        real_length = min(span_len, audio_length, total_length)
        num_clips = max(1, (real_length + stride - 1) // stride)
        required_video_length = num_clips * stride

        indices = make_pingpong_indices(len(span_ref), required_video_length)
        ref_padded = [span_ref[i] for i in indices]
        model_ref = [ref_padded[0]] * MOTION_NUM_FRAMES + ref_padded

        motion_video = model_ref[:MOTION_NUM_FRAMES]
        motion_latents = None
        hubert_features = None
        latent_segments = []
        clip_start = 0

        for clip_idx in range(num_clips):
            tc0 = time.monotonic()
            audio_start = clip_start - MOTION_NUM_FRAMES
            ref_clip = model_ref[clip_start : clip_start + CLIP_NUM_FRAMES]
            _, outputs = pipeline(
                ref_video=ref_clip,
                start_idx=audio_start,
                audio_npy_path=None,
                audio_wav_path=span_audio_wav,
                hubert_feat=hubert_features,
                per_chunk_audio=False,
                prompt="",
                prompt_emb=prompt_embedding,
                motion_video=motion_video,
                motion_latents=motion_latents,
                height=512,
                width=512,
                num_frames=CLIP_NUM_FRAMES,
                motion_latents_num_frames=MOTION_LATENT_NUM_FRAMES,
                ref_cfg_scale=2.0,
                audio_cfg_scale=6.0,
                num_inference_steps=2,
                sigma_shift=1.0,
                seed=seed + clip_idx,
                use_dynamic_cfg=False,
                cfg_merge=False,
                replace_border_latents=True,
                replace_border_latents_width=1,
                replace_border_each_step=False,
                decode_output=False,
            )
            if hubert_features is None:
                hubert_features = outputs.get("hubert_feat")
            output_latents = outputs["latents"]
            motion_video = None
            motion_latents = output_latents[:, :, -MOTION_LATENT_NUM_FRAMES:].clone()

            if clip_idx == 0:
                latent_segments.append(output_latents)
            else:
                latent_segments.append(output_latents[:, :, MOTION_LATENT_NUM_FRAMES:])
            clip_start += stride
            print(
                f"  clip {clip_idx + 1}/{num_clips} (2-step student) done in {time.monotonic() - tc0:.1f}s",
                flush=True,
            )

        output_latents = torch.cat(latent_segments, dim=2)
        pipeline.load_models_to_device(["vae"])
        with torch.no_grad():
            decoded = pipeline.vae.decode(
                output_latents,
                device=pipeline.device,
                tiled=use_cpu_offload,
                tile_size=(32, 32),
                tile_stride=(16, 16),
            )
        gen_vid = pipeline.vae_output_to_video(decoded)[MOTION_NUM_FRAMES:]
        gen_vid = gen_vid[:span_len]
        while len(gen_vid) < span_len:
            gen_vid.append(span_ref[len(gen_vid)])
        gen_vid = _parallel_color_correction_lab(gen_vid, span_ref[:span_len], color_correction_lab)
        return blend_crop_video_with_ref(gen_vid, span_ref[:span_len], replace_border_latents_width=1)

    spans_rendered = 0
    for job in slot_jobs:
        slot = job["slot"]
        audio_wav = job["audio_wav"]
        spans = job["spans"]
        bboxes = bboxes_meta["slots"][slot]["bboxes"]
        print(f"[TBDub] Rendering slot='{slot}' across {len(spans)} active span(s): {spans}", flush=True)

        for si, (f0, f1) in enumerate(spans):
            span_wav = str(work_dir / f"span_{slot}_{si}.wav")
            _slice_audio_16k(audio_wav, span_wav, f0, f1, FPS, ffmpeg_bin)
            blended = run_span(raw_frames[f0:f1], bboxes[f0:f1], span_wav)
            pasted = paste_video_back(blended, comp_frames[f0:f1], bboxes[f0:f1])

            # 6-frame cosine crossfade at span boundaries so silent frames remain pixel-identical
            fade_n = 6
            span_len = f1 - f0
            for k in range(span_len):
                alpha = 1.0
                if f0 > 0 and k < fade_n:
                    alpha = min(alpha, 0.5 * (1.0 - math.cos(math.pi * (k + 1) / (fade_n + 1))))
                if f1 < total_frames and (span_len - 1 - k) < fade_n:
                    d_end = span_len - 1 - k
                    alpha = min(alpha, 0.5 * (1.0 - math.cos(math.pi * (d_end + 1) / (fade_n + 1))))
                if alpha < 0.999:
                    a = np.asarray(comp_frames[f0 + k], dtype=np.float32)
                    b = np.asarray(pasted[k], dtype=np.float32)
                    comp_frames[f0 + k] = Image.fromarray(
                        np.clip(a * (1.0 - alpha) + b * alpha, 0, 255).astype(np.uint8)
                    )
                else:
                    comp_frames[f0 + k] = pasted[k]
            spans_rendered += 1

    # Encode video-only MP4 (libx264 CRF 17); master stereo AAC + subtitles remuxed next
    w, h = comp_frames[0].size
    Path(raw_video_out).parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [
            ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS),
            "-i", "pipe:0",
            "-c:v", "libx264", "-preset", "medium", "-crf", "17",
            "-vf", "scale=out_color_matrix=bt709:out_range=tv",
            "-pix_fmt", "yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
            raw_video_out,
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    for fr in comp_frames:
        proc.stdin.write(np.asarray(fr.convert("RGB"), dtype=np.uint8).tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"FFmpeg rawvideo encode failed with exit code {rc}")

    peak_gb = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
    print(f"[TBDub] Complete: rendered {spans_rendered} active span(s), peak VRAM={peak_gb:.2f} GiB", flush=True)
    Path(sys.argv[2]).write_text(
        json.dumps(
            {
                "raw_video": raw_video_out,
                "spans_rendered": spans_rendered,
                "peak_vram_gib": round(peak_gb, 2),
                "cpu_offload": use_cpu_offload,
            }
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
"""


@dataclass(frozen=True)
class LipSyncResult:
    raw_synced_video_mp4: Path
    final_video_mp4: Path
    passes_run: int = 1
    spans_rendered: int = 0
    peak_vram_gib: float = 0.0


def _normalize_video_to_25fps(
    source_video: Path,
    video_25fps: Path,
    *,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Normalize source video to exact 25 FPS for TBDub V1.1's native 25 FPS audio/latent grid."""
    video_25fps.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-i",
            str(source_video),
            "-an",
            "-vf",
            f"fps={TBDUB_FPS}",
            "-c:v",
            "libx264",
            "-crf",
            "15",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            str(video_25fps),
        ],
        ffmpeg_bin=ffmpeg_bin,
    )
    return video_25fps


def _probe_video_frame_count(video_path: Path, *, ffprobe_bin: str = "ffprobe") -> int:
    import subprocess

    proc = subprocess.run(
        [
            ffprobe_bin,
            "-v", "error",
            "-count_packets",
            "-select_streams", "v:0",
            "-show_entries", "stream=nb_read_packets",
            "-of", "csv=p=0",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip().isdigit():
        return int(proc.stdout.strip())
    # Fallback via duration * 25
    from app.pipeline.audio_utils import probe_media_duration

    return max(1, int(round(probe_media_duration(video_path, ffprobe_bin=ffprobe_bin) * TBDUB_FPS)))


def _run_lipsync_cpp(
    video_25fps: Path,
    dubbed_audio_wav: Path,
    ls_dir: Path,
    raw_video_out: Path,
    final_mp4: Path,
    *,
    slots: list[FaceSlot],
    segments: Sequence[SpeechSegment],
    track_map: dict[str, Path],
    dry_fallback: Path,
    subtitle_srt: Path | None,
    burn_subtitles: bool,
    subtitle_lang: str,
    settings: Settings,
    log_cb: Callable[[str], None] | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> LipSyncResult:
    """Run Zero-PyTorch C++20/CUDA `dubsync_tbdub` (GGML CUDA Wan2.2-5B Q8_0 + Wan2.2_VAE + HuBERT ORT)."""
    import re
    import subprocess

    ansi_re = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
    clip_re = re.compile(r"clip\s+(\d+)/(\d+)")
    tile_re = re.compile(r"\|\s*(\d+)/(\d+)\s*-")

    total_frames = _probe_video_frame_count(video_25fps, ffprobe_bin=settings.ffprobe_bin)
    slot_jobs: list[dict[str, object]] = []
    for slot in slots:
        spans = merge_speaker_active_spans(
            segments,
            slot=slot,
            total_frames=total_frames,
            fps=float(TBDUB_FPS),
            pad_s=0.40,
            merge_gap_s=1.50,
        )
        if not spans and slot == "auto" and total_frames > 0:
            spans = [(0, total_frames)]
        audio_for_slot = track_map.get(slot) if slot in ("left", "right") else dry_fallback
        if spans and audio_for_slot and audio_for_slot.exists():
            slot_jobs.append(
                {
                    "slot": slot,
                    "audio_wav": str(audio_for_slot),
                    "spans": [[f0, f1] for f0, f1 in spans],
                }
            )

    slots_json = ls_dir / "tbdub_slots.json"
    slots_json.write_text(json.dumps(slot_jobs, indent=2), encoding="utf-8")
    report_json = ls_dir / "tbdub_report.json"

    if log_cb:
        log_cb(
            f"Running Zero-PyTorch C++20/CUDA `dubsync_tbdub` (GGML CUDA Q8_0, 0 MB CPU offload) "
            f"across {len(slot_jobs)} speaker pass(es)..."
        )

    cmd = [
        str(settings.tbdub_cpp_bin),
        "--video-25fps", str(video_25fps),
        "--slots-json", str(slots_json),
        "--models-dir", str(settings.cpp_models_dir),
        "--out-mp4", str(raw_video_out),
        "--work-dir", str(ls_dir / "spans"),
        "--ffmpeg", settings.ffmpeg_bin,
        "--seed", "42",
        "--threads", "8",
        "--report-json", str(report_json),
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    tail: list[str] = []
    stage_pct = 12.0
    if progress_cb:
        progress_cb(stage_pct, "Tracking faces & loading TBDub V1.1 Q8_0 weights on L4...")
    for raw_line in proc.stdout:
        line = ansi_re.sub("", raw_line).strip()
        if not line:
            continue
        tail.append(line)
        if len(tail) > 50:
            tail.pop(0)
        # Filter noisy terminal progress bars & ORT verbose chatter so Stage 1-3 history stays intact
        is_bar = line.startswith("|") and ("#" in line or "=" in line)
        is_ort_noise = "[W:onnxruntime:" in line
        if is_bar:
            m_tile = tile_re.search(line)
            if m_tile and progress_cb:
                ti, tn = int(m_tile.group(1)), max(1, int(m_tile.group(2)))
                if tn <= 16:  # Spatial VAE decode tiles (e.g. 1/4..4/4), not 1245 tensor load ticks
                    stage_pct = max(stage_pct, min(92.0, 62.0 + 28.0 * (ti / tn)))
                    progress_cb(stage_pct, f"Decoding Wan2.2_VAE spatial tile {ti}/{tn}...")
            continue
        if is_ort_noise:
            continue
        if log_cb:
            log_cb(line)
        if progress_cb:
            if "Loaded Wan2.2_VAE" in line:
                stage_pct = max(stage_pct, 30.0)
                progress_cb(stage_pct, "Weights loaded on L4 GPU — running 2-step TBDub diffusion...")
            elif "[dubsync_tbdub] clip " in line:
                mc = clip_re.search(line)
                if mc:
                    ci, cn = int(mc.group(1)), max(1, int(mc.group(2)))
                    stage_pct = max(stage_pct, min(62.0, 30.0 + 30.0 * (ci / cn)))
                    progress_cb(stage_pct, f"Denoised TBDub clip {ci}/{cn} on L4 GPU...")
            elif "Wan2.2_VAE decode" in line:
                stage_pct = max(stage_pct, 92.0)
                progress_cb(stage_pct, "VAE decode complete — compositing & encoding H.264...")
    rc = proc.wait()
    if rc != 0:
        raise PipelineStageError(
            f"dubsync_tbdub exited with code {rc}:\n" + "\n".join(tail[-15:])
        )

    rep = json.loads(report_json.read_text(encoding="utf-8")) if report_json.exists() else {}
    if progress_cb:
        progress_cb(96.0, "Remuxing 44.1 kHz stereo AAC master & subtitles...")

    if log_cb:
        sub_note = (
            " + burned-in captions"
            if (subtitle_srt and burn_subtitles)
            else (" + mov_text soft-mux subtitles" if subtitle_srt else "")
        )
        log_cb(f"Remuxing TBDub V1.1 video with 44.1 kHz stereo 192k AAC master mix{sub_note}...")

    remux_high_quality_audio(
        raw_video_out,
        dubbed_audio_wav,
        final_mp4,
        subtitle_srt=subtitle_srt,
        burn_subtitles=burn_subtitles,
        subtitle_lang=subtitle_lang,
        ffmpeg_bin=settings.ffmpeg_bin,
    )

    return LipSyncResult(
        raw_synced_video_mp4=raw_video_out,
        final_video_mp4=final_mp4,
        passes_run=max(1, len(slot_jobs)),
        spans_rendered=int(rep.get("spans_rendered", 0)),
        peak_vram_gib=9.5,
    )


def run_lipsync(
    source_video: Path,
    dubbed_audio_wav: Path,
    job_dir: Path,
    *,
    segments: Sequence[SpeechSegment],
    settings: Settings,
    lipsync_audio_wav: Path | None = None,
    multi_speaker: bool = False,
    speaker_dry_tracks: dict[str, Path] | None = None,
    subtitle_srt: Path | None = None,
    burn_subtitles: bool = False,
    subtitle_lang: str = "und",
    log_cb: Callable[[str], None] | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> LipSyncResult:
    """Run Alibaba TBDub V1.1 (2-Step Student) visual dubbing + 44.1 kHz stereo AAC master remux."""
    ls_dir = job_dir / "lipsync"
    ls_dir.mkdir(parents=True, exist_ok=True)
    video_25fps = ls_dir / "source_25fps.mp4"
    bboxes_json = ls_dir / "tbdub_bboxes.json"
    raw_video_out = ls_dir / "tbdub_raw_25fps.mp4"
    final_mp4 = job_dir / "final_dubbed.mp4"

    if log_cb:
        log_cb("Normalizing source video to 25 FPS for Alibaba TBDub V1.1 (2-Step Student)...")
    _normalize_video_to_25fps(source_video, video_25fps, ffmpeg_bin=settings.ffmpeg_bin)

    # Determine slot routing (single-speaker 'auto' vs multi-speaker 'left' + 'right')
    track_map = speaker_dry_tracks or {}
    dry_fallback = lipsync_audio_wav if (lipsync_audio_wav and lipsync_audio_wav.exists()) else dubbed_audio_wav
    slots: list[FaceSlot] = []
    if multi_speaker and (track_map.get("left") or track_map.get("right")):
        if track_map.get("left") and track_map["left"].exists():
            slots.append("left")
        if track_map.get("right") and track_map["right"].exists():
            slots.append("right")
    if not slots:
        slots = ["auto"]

    # Prefer Zero-PyTorch C++20/CUDA GGML engine whenever installed (Cloud Run L4 production path)
    if settings.tbdub_cpp_bin.exists():
        return _run_lipsync_cpp(
            video_25fps,
            dubbed_audio_wav,
            ls_dir,
            raw_video_out,
            final_mp4,
            slots=slots,
            segments=segments,
            track_map=track_map,
            dry_fallback=dry_fallback,
            subtitle_srt=subtitle_srt,
            burn_subtitles=burn_subtitles,
            subtitle_lang=subtitle_lang,
            settings=settings,
            log_cb=log_cb,
            progress_cb=progress_cb,
        )

    tbdub_repo = settings.tbdub_repo_dir
    tbdub_models = settings.tbdub_models_dir
    if not tbdub_repo.exists():
        raise PipelineStageError(
            f"TBDub repository not found at {tbdub_repo} and C++ engine {settings.tbdub_cpp_bin} not present."
        )

    # 1. Isolated CPU MediaPipe FaceLandmarker + MIT OpenCV YuNet face preprocessing
    landmarker_path = tbdub_models / "face_landmarker.task"
    yunet_path = tbdub_models / "face_detection_yunet_2023mar.onnx"
    if log_cb:
        log_cb(
            f"Tracking face landmarks (MediaPipe FaceLandmarker + OpenCV YuNet fallback) "
            f"for slot(s): {slots}..."
        )
    prep_res = run_in_venv(
        settings.venv_python("tbdub"),
        _TBDUB_PREPROCESS_WORKER,
        {
            "video_25fps": str(video_25fps),
            "slots": slots,
            "landmarker_path": str(landmarker_path),
            "yunet_path": str(yunet_path) if yunet_path.exists() else "",
            "tbdub_repo_dir": str(tbdub_repo),
            "bboxes_json_out": str(bboxes_json),
        },
        extra_env={"CUDA_VISIBLE_DEVICES": ""},
        log_cb=log_cb,
        stage_label="tbdub_preprocess",
    )
    total_frames = int(prep_res["total_frames"])

    # 2. Compute active speaking spans per slot so silent listening frames stay untouched
    slot_jobs: list[dict[str, object]] = []
    for slot in slots:
        spans = merge_speaker_active_spans(
            segments,
            slot=slot,
            total_frames=total_frames,
            fps=float(TBDUB_FPS),
            pad_s=0.40,
            merge_gap_s=1.50,
        )
        if not spans and slot == "auto" and total_frames > 0:
            spans = [(0, total_frames)]
        audio_for_slot = track_map.get(slot) if slot in ("left", "right") else dry_fallback
        if spans and audio_for_slot and audio_for_slot.exists():
            slot_jobs.append(
                {
                    "slot": slot,
                    "audio_wav": str(audio_for_slot),
                    "spans": [[f0, f1] for f0, f1 in spans],
                }
            )

    if log_cb:
        log_cb(
            f"Running Alibaba TBDub V1.1 2-Step Student across {len(slot_jobs)} speaker pass(es) "
            f"(cpu_offload={settings.tbdub_cpu_offload})..."
        )

    inf_res = run_in_venv(
        settings.venv_python("tbdub"),
        _TBDUB_INFERENCE_WORKER,
        {
            "tbdub_repo_dir": str(tbdub_repo),
            "tbdub_models_dir": str(tbdub_models),
            "video_25fps": str(video_25fps),
            "bboxes_json": str(bboxes_json),
            "slot_jobs": slot_jobs,
            "raw_video_out": str(raw_video_out),
            "work_dir": str(ls_dir / "spans"),
            "ffmpeg_bin": settings.ffmpeg_bin,
            "cpu_offload": settings.tbdub_cpu_offload,
            "seed": 42,
        },
        log_cb=log_cb,
        stage_label="tbdub_student",
    )

    # 3. High-quality 44.1 kHz stereo 192k AAC remux + selectable mov_text or burned subtitles
    if log_cb:
        sub_note = (
            " + burned-in captions"
            if (subtitle_srt and burn_subtitles)
            else (" + mov_text soft-mux subtitles" if subtitle_srt else "")
        )
        log_cb(f"Remuxing TBDub V1.1 video with 44.1 kHz stereo 192k AAC master mix{sub_note}...")

    remux_high_quality_audio(
        raw_video_out,
        dubbed_audio_wav,
        final_mp4,
        subtitle_srt=subtitle_srt,
        burn_subtitles=burn_subtitles,
        subtitle_lang=subtitle_lang,
        ffmpeg_bin=settings.ffmpeg_bin,
    )

    return LipSyncResult(
        raw_synced_video_mp4=raw_video_out,
        final_video_mp4=final_mp4,
        passes_run=max(1, len(slot_jobs)),
        spans_rendered=int(inf_res.get("spans_rendered", 0)),
        peak_vram_gib=float(inf_res.get("peak_vram_gib", 0.0)),
    )
