"""DubSync Studio — Unified Single-H100 Modal GPU Worker (Stage 1 Stems + Tracking + Stage 4 TBDub V1.1).

Engineered around ONE unified Modal GPU class (`DubSyncWorker` on NVIDIA H100 80 GB) that holds:
  - Stage 1 Audio Separation (BS-RoFormer + Mel-Band RoFormer Crowd, ~3 GB VRAM)
  - Zero-RAM Streaming Multi-Face Tracking (YuNet MIT + SFace Apache-2.0, 8 CPU cores)
  - Stage 4 Lip-Sync (Alibaba TBDub V1.1 2-Step FastDiT + Chunked Wan2.2 VAE + V3_CRISP, ~30 GB VRAM)

Key v5.1 fixes & simplifications:
  - Single H100 container runs Stems (GPU) + 25fps Normalize & YuNet/SFace Tracking (CPU) concurrently
    in `prepare_media_and_stems`, caching `source_25fps.mp4` on local NVMe SSD for 0ms Stage 4 reads.
  - Dark-studio (`L1 > 14.0`) + face-scale-jump (`>22%`) scene-cut detector catches dark-background zooms.
  - 5-frame (`200ms`) audio-driven pre-roll warm-up at mid-speech camera cuts eliminates cold-start lip lag.
  - Natural background stem mixing (no dynamic AGC pumping) + lossless FLAC/WAV Stage 4 audio slicing.

Deploy:
  modal deploy deploy/modal_worker.py
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import modal

APP_NAME = "dubsync-modal-engine"
VOLUME_NAME = "dubsync-tbdub-weights"
MODELS_MOUNT = "/models"
JOBS_VOLUME_NAME = "dubsync-jobs-tmp"
JOBS_MOUNT = "/jobs"

app = modal.App(APP_NAME)
models_vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
jobs_vol = modal.Volume.from_name(JOBS_VOLUME_NAME, create_if_missing=True)
SHARED_VOLUMES = {MODELS_MOUNT: models_vol, JOBS_MOUNT: jobs_vol}


gpu_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04",
        add_python="3.11",
    )
    .apt_install(
        "git",
        "ffmpeg",
        "libgl1",
        "libglib2.0-0",
        "libsm6",
        "libxext6",
        "libxrender1",
        "libsndfile1",
        "build-essential",
    )
    .pip_install(
        "torch==2.7.1",
        "torchvision==0.22.1",
        "torchaudio==2.7.1",
        extra_index_url="https://download.pytorch.org/whl/cu128",
    )
    .env({"CC": "gcc", "CXX": "g++"})
    .pip_install(
        "torchao>=0.11.0",
        "diffusers==0.36.0",
        "transformers>=4.50.0,<6.0.0",
        "safetensors==0.7.0",
        "sentencepiece==0.2.1",
        "protobuf>=4.25.8,<5",
        "modelscope==1.34.0",
        "huggingface_hub>=0.30.0",
        "hf_transfer",
        "einops==0.8.2",
        "numpy==1.26.4",
        "scipy==1.15.3",
        "pillow>=11.0.0",
        "tqdm>=4.67.0",
        "imageio==2.37.2",
        "imageio-ffmpeg==0.6.0",
        "ffmpeg-python==0.2.0",
        "opencv-python-headless==4.10.0.84",
        "scikit-image==0.25.2",
        "mediapipe==0.10.21",
        "ftfy==6.3.1",
        "regex>=2024.11.6",
        "soundfile",
        "audio-separator[gpu]",
        "onnxruntime-gpu",
    )
    .run_commands(
        "git clone --depth 1 https://github.com/TaoLiveAIGC/TBDub.git /opt/TBDub",
        "pip install --no-deps --force-reinstall numpy==1.26.4 torchao==0.11.0",
        "python -c 'import torch, torchao, transformers, mediapipe; print(\"OK\", torch.__version__, torchao.__version__)'",
    )
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "TORCHINDUCTOR_CACHE_DIR": "/models/inductor_cache",
            "OMP_NUM_THREADS": "8",
        }
    )
    .run_commands(
        "pip install --no-cache-dir ninja packaging wheel setuptools",
        "bash -lc 'git clone --depth 1 https://github.com/thu-ml/SageAttention.git /opt/SageAttention && "
        "cd /opt/SageAttention && "
        "TORCH_CUDA_ARCH_LIST=\"8.9;9.0;10.0;12.0\" EXT_PARALLEL=4 MAX_JOBS=8 "
        "NVCC_APPEND_FLAGS=\"--threads 4\" "
        "pip install --no-build-isolation --no-deps . || pip install --no-deps sageattention==1.0.6'",
        "python -c 'import sageattention; print(\"SageAttention OK:\", getattr(sageattention, \"__version__\", \"2.x\"), hasattr(sageattention, \"sageattn\"))'",
    )
)

# Modal official per-second rates (USD/s)
GPU_RATE_PER_S = {
    "L4": 0.000206,
    "L40S": 0.000553,
    "A100-40GB": 0.000608,
    "A100-80GB": 0.000747,
    "RTX-PRO-6000": 0.000942,
    "H100": 0.001192,
    "B200": 0.002081,
}
MODAL_CPU_PER_CORE_S = 0.0000131
MODAL_MEM_PER_GIB_S = 0.00000222


def _container_rate_per_s(gpu_key: str, cpu_cores: float = 8.0, mem_gib: float = 32.0) -> float:
    return GPU_RATE_PER_S[gpu_key] + cpu_cores * MODAL_CPU_PER_CORE_S + mem_gib * MODAL_MEM_PER_GIB_S


YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
SFACE_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_recognition_sface/face_recognition_sface_2021dec.onnx"
)


def _ensure_yunet_sface_weights(tbdub_dir: Path) -> tuple[Path, Path]:
    """Ensure commercial-safe OpenCV Zoo YuNet (MIT) + SFace (Apache-2.0) ONNX files exist."""
    import urllib.request

    tbdub_dir.mkdir(parents=True, exist_ok=True)
    yunet_path = tbdub_dir / "face_detection_yunet_2023mar.onnx"
    sface_path = tbdub_dir / "face_recognition_sface_2021dec.onnx"
    downloaded = False
    for url, dst in ((YUNET_URL, yunet_path), (SFACE_URL, sface_path)):
        if not dst.exists() or dst.stat().st_size < 10_000:
            tmp = dst.with_suffix(".onnx.tmp")
            urllib.request.urlretrieve(url, str(tmp))
            tmp.replace(dst)
            downloaded = True
    if downloaded:
        try:
            models_vol.commit()
        except Exception:
            pass
    return yunet_path, sface_path


@app.function(
    image=gpu_image,
    volumes={MODELS_MOUNT: models_vol},
    cpu=4.0,
    memory=16384,
    timeout=1800,
)
def ensure_weights() -> dict:
    """Download and persist all ungated MIT/Apache-2.0 weights in the Modal Volume."""
    from audio_separator.separator import Separator
    from huggingface_hub import hf_hub_download

    t0 = time.monotonic()
    stems_dir = Path(MODELS_MOUNT) / "audio_separator"
    tbdub_dir = Path(MODELS_MOUNT) / "tbdub_student"
    hubert_dir = tbdub_dir / "hubert-large-ll60k"
    stems_dir.mkdir(parents=True, exist_ok=True)
    hubert_dir.mkdir(parents=True, exist_ok=True)
    (Path(MODELS_MOUNT) / "inductor_cache").mkdir(parents=True, exist_ok=True)

    for ckpt in (
        "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        "mel_band_roformer_crowd_aufr33_viperx_sdr_8.7144.ckpt",
    ):
        if not (stems_dir / ckpt).exists():
            sep = Separator(model_file_dir=str(stems_dir))
            sep.download_model_files(ckpt)

    hf_files = [
        ("TaoLiveAIGC/TBDub", "config.json", tbdub_dir),
        ("TaoLiveAIGC/TBDub", "null_prompt_emb.pt", tbdub_dir),
        ("TaoLiveAIGC/TBDub", "tbdub_student.safetensors", tbdub_dir),
        ("Wan-AI/Wan2.2-TI2V-5B", "Wan2.2_VAE.pth", tbdub_dir),
        ("facebook/hubert-large-ll60k", "config.json", hubert_dir),
        ("facebook/hubert-large-ll60k", "preprocessor_config.json", hubert_dir),
        ("facebook/hubert-large-ll60k", "pytorch_model.bin", hubert_dir),
    ]
    for repo, fn, dst in hf_files:
        if not (dst / fn).exists():
            hf_hub_download(repo_id=repo, filename=fn, local_dir=str(dst))

    yunet_p, sface_p = _ensure_yunet_sface_weights(tbdub_dir)
    models_vol.commit()
    return {
        "elapsed_s": round(time.monotonic() - t0, 2),
        "yunet_bytes": yunet_p.stat().st_size,
        "sface_bytes": sface_p.stat().st_size,
    }


# ==============================================================================
# STAGE 1: Fast Batched 2-Pass RoFormer Audio Separation (batch_size=8, overlap=2)
# ==============================================================================
def _build_stems_separators(gpu_key: str, out_dir_p1: str, out_dir_p2: str):
    """Load BS-RoFormer ep_317 + Mel-Band RoFormer Crowd onto GPU with high-throughput batch_size."""
    from audio_separator.separator import Separator

    stems_model_dir = Path(MODELS_MOUNT) / "audio_separator"
    music_model = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
    crowd_model = "mel_band_roformer_crowd_aufr33_viperx_sdr_8.7144.ckpt"
    bs = 4 if gpu_key == "L4" else 8
    fast_mdxc = {
        "segment_size": 256,
        "override_model_segment_size": False,
        "batch_size": bs,
        "overlap": 2,
        "pitch_shift": 0,
    }
    sep1 = Separator(
        output_dir=out_dir_p1,
        output_format="WAV",
        model_file_dir=str(stems_model_dir),
        normalization_threshold=1.0,
        use_autocast=True,
        mdxc_params=fast_mdxc,
    )
    sep1.load_model(model_filename=music_model)

    sep2 = Separator(
        output_dir=out_dir_p2,
        output_format="WAV",
        model_file_dir=str(stems_model_dir),
        normalization_threshold=1.0,
        use_autocast=True,
        mdxc_params=fast_mdxc,
    )
    sep2.load_model(model_filename=crowd_model)
    return sep1, sep2


def _run_stems_impl(
    source_audio_bytes: bytes,
    gpu_key: str,
    *,
    preloaded_seps: tuple | None = None,
    stage_job_id: str | None = None,
    return_flac_bg_only: bool = False,
) -> tuple[bytes, bytes, dict]:
    """2-Pass Surgical Audio Separation (BS-RoFormer ep_317 -> Mel-Band RoFormer Crowd) on GPU.

    Accepts raw PCM WAV bytes, compact AAC/M4A/MP4 bytes, OR `stage_job_id` pointing to
    `/models/tmp_jobs/<stage_job_id>/source.mp4` on the Modal Volume (0 MB extra upload!).
    When `return_flac_bg_only=True`, returns `(b"", bg_flac_bytes, stats)` (~4 MB vs 50 MB WAVs!).
    """
    import numpy as np
    import soundfile as sf
    from audio_separator.separator import Separator
    from scipy.ndimage import uniform_filter1d

    t0 = time.monotonic()
    stems_model_dir = Path(MODELS_MOUNT) / "audio_separator"
    music_model = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
    crowd_model = "mel_band_roformer_crowd_aufr33_viperx_sdr_8.7144.ckpt"
    bs = 4 if gpu_key == "L4" else 8
    fast_mdxc = {
        "segment_size": 256,
        "override_model_segment_size": False,
        "batch_size": bs,
        "overlap": 2,
        "pitch_shift": 0,
    }

    def _read_stereo_44k(path: Path) -> tuple[np.ndarray, int]:
        audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
        if audio.shape[1] == 1:
            audio = np.repeat(audio, 2, axis=1)
        return audio, int(sr)

    def _rms_db(wav: np.ndarray) -> float:
        mono = wav.mean(axis=1)
        rms = float(np.sqrt(np.mean(mono**2)) + 1e-12)
        return float(20.0 * math.log10(rms))

    def _find_stem(files: list[str], work_dir: Path, tags: tuple[str, ...]) -> Path | None:
        for f in files:
            p = Path(f) if Path(f).is_absolute() else work_dir / f
            low = p.name.lower()
            if any(tag in low for tag in tags):
                return p
        return None

    def _set_sep_out_dir(sep, target_dir: Path) -> None:
        sep.output_dir = str(target_dir)
        mi = getattr(sep, "model_instance", None)
        if mi is not None and hasattr(mi, "output_dir"):
            mi.output_dir = str(target_dir)

    with tempfile.TemporaryDirectory(prefix="dubsync_stems_") as tmp:
        work = Path(tmp)
        in_wav = work / "source_audio.wav"
        if stage_job_id and not source_audio_bytes:
            jobs_vol.reload()
            staged_src = Path(JOBS_MOUNT) / stage_job_id / "source.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(staged_src), "-vn",
                    "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2",
                    str(in_wav),
                ],
                check=True,
            )
        elif len(source_audio_bytes) >= 12 and source_audio_bytes[:4] == b"RIFF" and source_audio_bytes[8:12] == b"WAVE":
            in_wav.write_bytes(source_audio_bytes)
        else:
            raw_in = work / "source_media.bin"
            raw_in.write_bytes(source_audio_bytes)
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(raw_in), "-vn",
                    "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2",
                    str(in_wav),
                ],
                check=True,
            )
        p1_dir = work / "p1"
        p2_dir = work / "p2"
        p1_dir.mkdir()
        p2_dir.mkdir()

        t1 = time.monotonic()
        if preloaded_seps is not None:
            sep1, sep2 = preloaded_seps
            _set_sep_out_dir(sep1, p1_dir)
            _set_sep_out_dir(sep2, p2_dir)
            t_p1_load = 0.0
        else:
            sep1 = Separator(
                output_dir=str(p1_dir),
                output_format="WAV",
                model_file_dir=str(stems_model_dir),
                normalization_threshold=1.0,
                use_autocast=True,
                mdxc_params=fast_mdxc,
            )
            sep1.load_model(model_filename=music_model)
            t_p1_load = time.monotonic() - t1

        t1s = time.monotonic()
        p1_files = sep1.separate(str(in_wav))
        t_p1_sep = time.monotonic() - t1s
        t_p1 = time.monotonic() - t1

        bs_vox = _find_stem(p1_files, p1_dir, ("(vocals)",))
        bs_bg = _find_stem(p1_files, p1_dir, ("(instrumental)", "(no_vocals)"))
        if bs_vox is None or bs_bg is None:
            for f in p1_files:
                p = Path(f) if Path(f).is_absolute() else p1_dir / f
                low = p.name.lower()
                if "vocal" in low and "instrumental" not in low and "no_vocals" not in low:
                    bs_vox = p
                else:
                    bs_bg = p
        assert bs_vox is not None and bs_bg is not None

        t2 = time.monotonic()
        if preloaded_seps is None:
            sep2 = Separator(
                output_dir=str(p2_dir),
                output_format="WAV",
                model_file_dir=str(stems_model_dir),
                normalization_threshold=1.0,
                use_autocast=True,
                mdxc_params=fast_mdxc,
            )
            sep2.load_model(model_filename=crowd_model)
        p2_files = sep2.separate(str(bs_vox))
        t_p2 = time.monotonic() - t2

        crowd_p = _find_stem(p2_files, p2_dir, ("(crowd)",))
        fg_vox_p = _find_stem(p2_files, p2_dir, ("(other)", "(no crowd)"))
        assert crowd_p is not None and fg_vox_p is not None

        music_wav, sr = _read_stereo_44k(bs_bg)
        crowd_wav, _ = _read_stereo_44k(crowd_p)
        n = min(len(music_wav), len(crowd_wav))
        music_wav, crowd_wav = music_wav[:n], crowd_wav[:n]
        music_db = _rms_db(music_wav)
        crowd_db = _rms_db(crowd_wav)
        # Keep natural recorded level (no dynamic AGC pumping that causes foreground speaker dimming).
        # On speech-only studio podcasts (music_db < -34 dB), gently seat crowd/off-mic stem -3 dB behind vocals.
        crowd_scale = 0.70 if music_db < -34.0 else 1.0
        combined_bg = np.clip(music_wav + crowd_scale * crowd_wav, -0.98, 0.98).astype(np.float32)
        leveler_applied = False

        if return_flac_bg_only:
            bg_out = work / "bg_stem.flac"
            sf.write(str(bg_out), combined_bg, sr, format="FLAC", subtype="PCM_16")
            vox_bytes = b""
            bg_bytes = bg_out.read_bytes()
        else:
            bg_out = work / "bg_stem.wav"
            sf.write(str(bg_out), combined_bg, sr, subtype="PCM_16")
            vox_bytes = fg_vox_p.read_bytes()
            bg_bytes = bg_out.read_bytes()

    total_s = round(time.monotonic() - t0, 2)
    return (
        vox_bytes,
        bg_bytes,
        {
            "gpu_key": gpu_key,
            "warm": preloaded_seps is not None,
            "batch_size": bs,
            "bg_format": "flac" if return_flac_bg_only else "wav",
            "bg_kb": round(len(bg_bytes) / 1024.0, 1),
            "pass1_load_s": round(t_p1_load, 2),
            "pass1_sep_s": round(t_p1_sep, 2),
            "pass1_s": round(t_p1, 2),
            "pass2_s": round(t_p2, 2),
            "total_s": total_s,
            "music_rms_db": round(music_db, 2),
            "crowd_rms_db": round(crowd_db, 2),
            "ambience_leveler_applied": leveler_applied,
            "usd": round(total_s * _container_rate_per_s(gpu_key, cpu_cores=4.0, mem_gib=16.0), 5),
        },
    )


# ==============================================================================
# STAGE 4 HELPERS: Parallel Multi-Face Tracking + Active-Speaker Visual Router
# ==============================================================================
def _stream_scan_worker(args: tuple) -> dict:
    """Single-pass streaming worker: computes exact 96x54 scene cuts AND YuNet face tracks with <20 MB RAM."""
    video_path, start_f, end_f, yunet_path, det_max_width, frame_stride, score_thresh = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import cv2
    import numpy as np

    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(video_path)
    if start_f > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

    ok, first_bgr = cap.read()
    if not ok:
        cap.release()
        return {"start_f": start_f, "end_f": start_f, "cuts": [], "faces": [], "first_thumb": None, "last_thumb": None}

    height, width = first_bgr.shape[:2]
    min_face_px = max(38, int(round(height * 0.055)))

    scale = min(1.0, float(det_max_width) / max(1.0, float(width)))
    det_w = max(64, int(round(width * scale)))
    det_h = max(64, int(round(height * scale)))
    inv_sx = float(width) / float(det_w)
    inv_sy = float(height) / float(det_h)

    yunet = cv2.FaceDetectorYN.create(yunet_path, "", (det_w, det_h), float(score_thresh), 0.30, 12)

    local_cuts: list[int] = []
    cand_diffs: list[tuple[int, float]] = []
    face_results: list[tuple[int, list[tuple]]] = []
    first_thumb = None
    prev_thumb = None
    actual_end = start_f

    for f_idx in range(start_f, end_f):
        if f_idx == start_f:
            bgr = first_bgr
        else:
            ok, bgr = cap.read()
            if not ok:
                break
        actual_end = f_idx + 1

        # Scene-cut thumbnail (96x54 BGR L1 mean == RGB L1 mean).
        # Threshold 14.0 (down from 18.0) catches dark-studio zoom cuts (e.g. dark shirt on dark wall),
        # while recording candidate diffs > 7.5 so `_merge_scene_cuts` can pinpoint subtle face-scale jumps.
        cur_thumb = cv2.resize(bgr, (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)
        if first_thumb is None:
            first_thumb = cur_thumb
        else:
            diff_val = float(np.mean(np.abs(cur_thumb - prev_thumb)))
            if diff_val > 14.0:
                local_cuts.append(f_idx)
            if diff_val > 7.5:
                cand_diffs.append((f_idx, diff_val))
        prev_thumb = cur_thumb

        # Strided YuNet face detection
        if (f_idx - start_f) % frame_stride != 0 and f_idx != end_f - 1:
            continue

        det_img = (
            cv2.resize(bgr, (det_w, det_h), interpolation=cv2.INTER_AREA)
            if (det_w != width or det_h != height)
            else bgr
        )
        _, yfaces = yunet.detect(det_img)

        frame_faces: list[tuple] = []
        if yfaces is not None and len(yfaces) > 0:
            cands: list[tuple[float, tuple]] = []
            for raw_f in yfaces:
                row = raw_f.astype(np.float32).copy()
                if det_w != width or det_h != height:
                    row[0:14:2] *= inv_sx
                    row[1:14:2] *= inv_sy
                x1, y1, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                score = float(row[14])
                if bw < min_face_px or bh < min_face_px or score < score_thresh:
                    continue
                x2, y2 = x1 + bw, y1 + bh
                cx = 0.5 * (x1 + x2)
                cy = 0.5 * (y1 + y2)
                cands.append((bw * bh * score, (cx, cy, x1, y1, x2, y2, score, row.tolist())))
            cands.sort(key=lambda c: c[0], reverse=True)
            frame_faces = [item[1] for item in cands[:8]]
        face_results.append((f_idx, frame_faces))

    cap.release()
    return {
        "start_f": start_f,
        "end_f": actual_end,
        "width": width,
        "height": height,
        "cuts": local_cuts,
        "cand_diffs": cand_diffs,
        "faces": face_results,
        "first_thumb": first_thumb,
        "last_thumb": prev_thumb,
    }


def _merge_scene_cuts(
    raw_cuts: list[int],
    cand_diffs: list[tuple[int, float]],
    all_frame_faces: list[list[tuple]],
    n_frames: int,
    full_w: int,
    *,
    frame_stride: int = 3,
    min_cut_gap: int = 8,
) -> list[int]:
    """Merge pixel L1 scene cuts with face-scale/position jump cuts (catches dark-studio zoom cuts)."""
    merged = list(raw_cuts)
    diff_by_f: dict[int, float] = {int(f): float(d) for f, d in cand_diffs}

    # Scan consecutive sampled frames with a single primary face for sudden camera-zoom or jump cuts
    prev_f: int | None = None
    prev_face: tuple | None = None
    for f_idx, faces in enumerate(all_frame_faces):
        if not faces:
            continue
        if len(faces) == 1:
            cur_face = faces[0]
            if prev_f is not None and prev_face is not None and 1 <= (f_idx - prev_f) <= (frame_stride + 2):
                w_prev = max(1.0, float(prev_face[4]) - float(prev_face[2]))
                w_cur = max(1.0, float(cur_face[4]) - float(cur_face[2]))
                scale_ratio = max(w_prev, w_cur) / min(w_prev, w_cur)
                cx_shift = abs(float(cur_face[0]) - float(prev_face[0])) / max(1.0, float(full_w))
                if scale_ratio >= 1.22 or cx_shift >= 0.14:
                    best_f = None
                    best_d = 0.0
                    for cf in range(prev_f + 1, f_idx + 1):
                        dv = diff_by_f.get(cf, 0.0)
                        if dv > best_d:
                            best_d = dv
                            best_f = cf
                    if best_f is not None and best_d >= 8.5:
                        merged.append(best_f)
                    elif scale_ratio >= 1.32:
                        merged.append(f_idx)
            prev_f = f_idx
            prev_face = cur_face
        else:
            prev_f = None
            prev_face = None

    cuts = [0]
    for c in sorted(merged):
        if 0 < c < n_frames and c - cuts[-1] >= min_cut_gap:
            cuts.append(c)
    return cuts


def _min_cost_assign_small(cost_matrix: list[list[float]]) -> list[tuple[int, int]]:
    """Exact minimum-cost bipartite assignment (Hungarian algorithm, pure Python, O(n^3))."""
    n_rows = len(cost_matrix)
    n_cols = len(cost_matrix[0]) if n_rows else 0
    if n_rows == 0 or n_cols == 0:
        return []
    transposed = n_rows > n_cols
    mat = (
        [[cost_matrix[r][c] for r in range(n_rows)] for c in range(n_cols)]
        if transposed
        else cost_matrix
    )
    nr, nc = len(mat), len(mat[0])
    u = [0.0] * (nr + 1)
    v = [0.0] * (nc + 1)
    p = [0] * (nc + 1)
    way = [0] * (nc + 1)
    for i in range(1, nr + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (nc + 1)
        used = [False] * (nc + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            row_i0 = mat[i0 - 1]
            for j in range(1, nc + 1):
                if not used[j]:
                    cur = row_i0[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(nc + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    pairs: list[tuple[int, int]] = []
    for j in range(1, nc + 1):
        if p[j] > 0:
            r_idx, c_idx = (j - 1, p[j] - 1) if transposed else (p[j] - 1, j - 1)
            pairs.append((r_idx, c_idx))
    return pairs


def _associate_shot_face_tracks(
    all_frame_faces: list[list[tuple]],
    s0: int,
    s1: int,
    full_w: int,
    *,
    frame_stride: int = 3,
) -> list[dict]:
    """Associate per-frame YuNet faces into identity-consistent tracks within shot `[s0, s1)`.

    Uses last-observed position + damped velocity prediction + face-scale consistency + exact
    minimum-cost Hungarian assignment so walking/crossing actors never swap tracks with
    stationary bystanders (fixing the running-average anchor drift bug).
    """
    slen = max(0, int(s1) - int(s0))
    sampled_frames = max(1, (slen + max(1, int(frame_stride)) - 1) // max(1, int(frame_stride)))
    tracks: list[dict] = []
    unmatched_cost = float(max(full_w, 640)) * 2.0
    max_vel = float(max(full_w, 640)) * 0.04

    for rel_i, f_idx in enumerate(range(s0, s1)):
        faces = all_frame_faces[f_idx]
        if not faces:
            continue
        face_sizes = [
            math.sqrt(max(8.0, float(fc[4]) - float(fc[2])) * max(8.0, float(fc[5]) - float(fc[3])))
            for fc in faces
        ]
        matched_faces: set[int] = set()
        if tracks:
            cost_mat: list[list[float]] = []
            for tr in tracks:
                dt = max(1, rel_i - tr["last_rel"])
                eff_dt = min(dt, 8)
                pred_cx = tr["last_cx"] + tr["vx"] * eff_dt * 0.75
                pred_cy = tr["last_cy"] + tr["vy"] * eff_dt * 0.75
                max_gate = min(
                    full_w * 0.28,
                    max(90.0, full_w * 0.12, tr["last_size"] * 1.4) + min(dt, 18) * (full_w * 0.012),
                )
                row: list[float] = []
                for fi, fc in enumerate(faces):
                    d_pos = math.hypot(float(fc[0]) - pred_cx, float(fc[1]) - pred_cy)
                    if d_pos > max_gate:
                        row.append(unmatched_cost)
                    else:
                        scale_pen = abs(math.log(max(face_sizes[fi], 8.0) / max(tr["last_size"], 8.0))) * (
                            full_w * 0.09
                        )
                        age_pen = max(0, dt - 3) * 1.5
                        row.append(d_pos + scale_pen + age_pen)
                cost_mat.append(row)

            for ti, fi in _min_cost_assign_small(cost_mat):
                if cost_mat[ti][fi] < unmatched_cost * 0.99:
                    tr = tracks[ti]
                    fc = faces[fi]
                    cx, cy = float(fc[0]), float(fc[1])
                    dt = max(1, rel_i - tr["last_rel"])
                    if dt <= 12:
                        ivx = max(-max_vel, min(max_vel, (cx - tr["last_cx"]) / dt))
                        ivy = max(-max_vel, min(max_vel, (cy - tr["last_cy"]) / dt))
                        tr["vx"] = 0.55 * tr["vx"] + 0.45 * ivx
                        tr["vy"] = 0.55 * tr["vy"] + 0.45 * ivy
                    else:
                        tr["vx"] *= 0.5
                        tr["vy"] *= 0.5
                    tr["last_rel"] = rel_i
                    tr["last_cx"] = cx
                    tr["last_cy"] = cy
                    tr["last_size"] = 0.6 * tr["last_size"] + 0.4 * face_sizes[fi]
                    tr["cx_sum"] += cx
                    tr["obs"][rel_i] = fc
                    matched_faces.add(fi)

        for fi, fc in enumerate(faces):
            if fi in matched_faces:
                continue
            cx, cy = float(fc[0]), float(fc[1])
            tracks.append(
                {
                    "last_rel": rel_i,
                    "last_cx": cx,
                    "last_cy": cy,
                    "last_size": face_sizes[fi],
                    "vx": 0.0,
                    "vy": 0.0,
                    "cx_sum": cx,
                    "cx": cx,
                    "obs": {rel_i: fc},
                }
            )

    min_obs = max(2, int(0.15 * sampled_frames))
    valid_tracks: list[dict] = []
    for tr in tracks:
        if len(tr["obs"]) >= min_obs:
            tr["cx"] = tr["cx_sum"] / float(len(tr["obs"]))
            valid_tracks.append(tr)
    valid_tracks.sort(key=lambda tr: tr["cx"])
    return valid_tracks


def _split_and_stitch_tracks_by_sface(
    track_items: list[dict],
    *,
    min_obs: int = 2,
    split_thresh: float = 0.35,
    merge_thresh: float = 0.38,
) -> tuple[list[dict], int, int]:
    """Split identity-hijacked tracks inside a multi-face shot and stitch matching SFace tracklets.

    Each entry in `track_items` must contain:
      - `obs`: dict[int, tuple] mapping `rel_i -> face_tuple`
      - `emb_samples`: list[tuple[int, list[float]]] sorted chronologically `(rel_i, l2_norm_emb)`
    Returns `(stitched_tracks, num_splits, num_merges)` where each track has `obs`, `emb_samples`,
    `embedding` (L2-normalized mean vector or None), and `cx` (mean x center).
    """

    def _dot(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    def _norm_mean(vecs: list[list[float]]) -> list[float] | None:
        if not vecs:
            return None
        dim = len(vecs[0])
        acc = [0.0] * dim
        for v in vecs:
            for k in range(dim):
                acc[k] += v[k]
        mag = math.sqrt(sum(x * x for x in acc))
        if mag <= 1e-6:
            return None
        return [x / mag for x in acc]

    def _find_exact_jump(obs: dict[int, tuple], r_lo: int, r_hi: int) -> int:
        """Find the exact observation `rel_i` in `(r_lo, r_hi]` with the largest position/size discontinuity."""
        keys = [k for k in sorted(obs.keys()) if r_lo <= k <= r_hi]
        if len(keys) < 2:
            return r_hi
        best_k = keys[-1]
        best_score = -1.0
        for idx in range(1, len(keys)):
            k0, k1 = keys[idx - 1], keys[idx]
            f0, f1 = obs[k0], obs[k1]
            w0 = max(8.0, float(f0[4]) - float(f0[2]))
            w1 = max(8.0, float(f1[4]) - float(f1[2]))
            jump = math.hypot(float(f1[0]) - float(f0[0]), float(f1[1]) - float(f0[1])) + 2.5 * abs(w1 - w0)
            if jump > best_score:
                best_score = jump
                best_k = k1
        return best_k

    # Pass 1: Split any track whose chronological SFace identity jumps to a different person
    tracklets: list[dict] = []
    num_splits = 0
    for item in track_items:
        obs: dict[int, tuple] = dict(item["obs"])
        embs: list[tuple[int, list[float]]] = sorted(item.get("emb_samples") or [], key=lambda kv: kv[0])
        if len(embs) < 2:
            tracklets.append({"obs": obs, "emb_samples": embs})
            continue

        split_points: list[int] = []
        seg_vecs: list[list[float]] = [embs[0][1]]
        prev_rel = embs[0][0]
        i = 1
        while i < len(embs):
            rel_i, vec = embs[i]
            proto = _norm_mean(seg_vecs) or seg_vecs[-1]
            sim = _dot(vec, proto)
            if sim < split_thresh:
                # Confirm with next sample when available so a single motion-blurred frame does not split
                confirmed = True
                if i + 1 < len(embs):
                    sim_next = _dot(embs[i + 1][1], proto)
                    if sim_next >= split_thresh + 0.05:
                        confirmed = False
                if confirmed:
                    cut_rel = _find_exact_jump(obs, prev_rel, rel_i)
                    split_points.append(cut_rel)
                    seg_vecs = [vec]
                    prev_rel = rel_i
                    i += 1
                    continue
            seg_vecs.append(vec)
            prev_rel = rel_i
            i += 1

        if not split_points:
            tracklets.append({"obs": obs, "emb_samples": embs})
            continue

        num_splits += len(split_points)
        bounds = [-10**9] + sorted(set(split_points)) + [10**9]
        for b0, b1 in zip(bounds[:-1], bounds[1:]):
            sub_obs = {k: v for k, v in obs.items() if b0 <= k < b1}
            sub_embs = [(k, v) for k, v in embs if b0 <= k < b1]
            if sub_obs:
                tracklets.append({"obs": sub_obs, "emb_samples": sub_embs})

    # Pass 2: Greedily stitch time-disjoint tracklets in the same shot with matching SFace identity
    num_merges = 0
    while len(tracklets) >= 2:
        protos = [_norm_mean([v for _, v in tl["emb_samples"]]) for tl in tracklets]
        spans = [(min(tl["obs"].keys()), max(tl["obs"].keys())) for tl in tracklets]
        best_pair: tuple[int, int] | None = None
        best_sim = merge_thresh
        for i in range(len(tracklets)):
            if protos[i] is None:
                continue
            for j in range(i + 1, len(tracklets)):
                if protos[j] is None:
                    continue
                # Must be strictly time-disjoint (no overlapping frames where both people appear together)
                if not (spans[i][1] < spans[j][0] or spans[j][1] < spans[i][0]):
                    continue
                sim = _dot(protos[i], protos[j])
                if sim >= best_sim:
                    best_sim = sim
                    best_pair = (i, j)
        if best_pair is None:
            break
        ia, ib = best_pair
        merged_obs = dict(tracklets[ia]["obs"])
        merged_obs.update(tracklets[ib]["obs"])
        merged_embs = sorted(tracklets[ia]["emb_samples"] + tracklets[ib]["emb_samples"], key=lambda kv: kv[0])
        tracklets[ia] = {"obs": merged_obs, "emb_samples": merged_embs}
        del tracklets[ib]
        num_merges += 1

    # Pass 3: Filter valid tracklets, compute mean cx & canonical L2-normalized embedding, sort left-to-right
    out: list[dict] = []
    for tl in tracklets:
        if len(tl["obs"]) < min_obs:
            continue
        cx = sum(float(fc[0]) for fc in tl["obs"].values()) / float(len(tl["obs"]))
        emb = _norm_mean([v for _, v in tl["emb_samples"]])
        out.append({"obs": tl["obs"], "emb_samples": tl["emb_samples"], "embedding": emb, "cx": cx})
    out.sort(key=lambda tr: tr["cx"])
    return out, num_splits, num_merges


def _pick_best_separated_keyframe(
    xyxy_by_track: list,
    obs_by_track: list[dict],
    candidate_rels: list[int],
    default_rel: int,
) -> int:
    """Pick the contact-sheet keyframe in a multi-face shot where all faces are visibly separated (no stacked boxes)."""
    if len(xyxy_by_track) < 2 or not candidate_rels:
        return default_rel

    def _box_iou(a, b) -> float:
        ix1, iy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
        ix2, iy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0.0:
            return 0.0
        ua = max(1.0, (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1])))
        ub = max(1.0, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
        return inter / max(1.0, ua + ub - inter)

    best_rel = default_rel
    best_score: tuple[int, float, float] = (-1, -1.0, -1.0)
    for rel in candidate_rels:
        # Count how many tracks have a real nearby YuNet observation (within +/-4 frames)
        obs_cnt = sum(1 for obs in obs_by_track if any(abs(k - rel) <= 4 for k in obs))
        max_iou = 0.0
        min_cdist = 1e9
        for i in range(len(xyxy_by_track)):
            bi = xyxy_by_track[i][rel]
            cxi, cyi = 0.5 * (float(bi[0]) + float(bi[2])), 0.5 * (float(bi[1]) + float(bi[3]))
            for j in range(i + 1, len(xyxy_by_track)):
                bj = xyxy_by_track[j][rel]
                cxj, cyj = 0.5 * (float(bj[0]) + float(bj[2])), 0.5 * (float(bj[1]) + float(bj[3]))
                iou = _box_iou(bi, bj)
                if iou > max_iou:
                    max_iou = iou
                d = math.hypot(cxi - cxj, cyi - cyj)
                if d < min_cdist:
                    min_cdist = d
        score = (obs_cnt, round(1.0 - max_iou, 3), round(min_cdist, 1))
        if score > best_score:
            best_score = score
            best_rel = rel
    return best_rel


def _extract_raw_tracks_fast(
    video_25fps_path: str,
    yunet_path: Path,
    sface_path: Path | None = None,
    *,
    det_max_width: int = 640,
    frame_stride: int = 3,
    score_thresh: float = 0.45,
    fps: float = 25.0,
) -> dict:
    """Zero-RAM single-pass streaming YuNet + keyframe-seek SFace + pre-boxed 320x180 shot thumbnails (~4-6s)."""
    import concurrent.futures
    import io
    import multiprocessing
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw

    t0 = time.monotonic()
    cap0 = cv2.VideoCapture(video_25fps_path)
    total_est = int(cap0.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    full_w = int(cap0.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    full_h = int(cap0.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    cap0.release()

    if total_est <= 0:
        # Rare container without frame count metadata: count via grab()
        cap_c = cv2.VideoCapture(video_25fps_path)
        total_est = 0
        while cap_c.grab():
            total_est += 1
        cap_c.release()

    n_workers = min(16, max(1, os.cpu_count() or 8), max(1, total_est // 80))
    chunk_sz = (total_est + n_workers - 1) // n_workers
    worker_args = []
    for wi in range(n_workers):
        sf = wi * chunk_sz
        ef = min(total_est, sf + chunk_sz)
        if sf < ef:
            worker_args.append((video_25fps_path, sf, ef, str(yunet_path), det_max_width, frame_stride, score_thresh))

    t_scan0 = time.monotonic()
    if len(worker_args) > 1:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=len(worker_args), mp_context=ctx) as ex:
            part_rows = list(ex.map(_stream_scan_worker, worker_args))
    else:
        part_rows = [_stream_scan_worker(worker_args[0])]
    t_scan = time.monotonic() - t_scan0

    part_rows.sort(key=lambda r: r["start_f"])
    n_frames = max((r["end_f"] for r in part_rows), default=total_est)
    if part_rows and part_rows[0].get("width"):
        full_w = int(part_rows[0]["width"])
        full_h = int(part_rows[0]["height"])

    # Stitch exact scene cuts + candidate diffs across chunk boundaries
    raw_cuts: list[int] = []
    all_cand_diffs: list[tuple[int, float]] = []
    prev_last_thumb = None
    for pr in part_rows:
        if prev_last_thumb is not None and pr["first_thumb"] is not None:
            bd = float(np.mean(np.abs(pr["first_thumb"] - prev_last_thumb)))
            if bd > 14.0:
                raw_cuts.append(int(pr["start_f"]))
            if bd > 7.5:
                all_cand_diffs.append((int(pr["start_f"]), bd))
        raw_cuts.extend(pr["cuts"])
        all_cand_diffs.extend(pr.get("cand_diffs") or [])
        if pr["last_thumb"] is not None:
            prev_last_thumb = pr["last_thumb"]

    all_frame_faces: list[list[tuple]] = [[] for _ in range(n_frames)]
    frames_with_faces = 0
    for pr in part_rows:
        for f_idx, faces in pr["faces"]:
            if 0 <= f_idx < n_frames:
                all_frame_faces[f_idx] = faces
                if faces:
                    frames_with_faces += 1

    cuts = _merge_scene_cuts(
        raw_cuts,
        all_cand_diffs,
        all_frame_faces,
        n_frames,
        full_w,
        frame_stride=frame_stride,
        min_cut_gap=8,
    )
    shot_bounds = [(cuts[i], cuts[i + 1] if i + 1 < len(cuts) else n_frames) for i in range(len(cuts))]

    def _frontal_quality(face_tuple: tuple) -> float:
        score = float(face_tuple[6])
        row = face_tuple[7]
        if len(row) >= 14:
            re_x, le_x, n_x = float(row[4]), float(row[6]), float(row[8])
            eye_mid = 0.5 * (re_x + le_x)
            eye_dist = max(4.0, abs(le_x - re_x))
            yaw_sym = max(0.0, 1.0 - min(1.0, abs(n_x - eye_mid) / (0.65 * eye_dist)))
            return score * (0.60 + 0.40 * yaw_sym)
        return score

    # Build per-shot tracks & collect the tiny set of keyframes needed for SFace + contact sheet!
    t_trk0 = time.monotonic()
    raw_shots: list[dict] = []
    needed_frames: set[int] = set()
    multiface_shots = 0

    for shot_id, (s0, s1) in enumerate(shot_bounds):
        slen = s1 - s0
        sampled_frames = max(1, (slen + frame_stride - 1) // frame_stride)
        face_frames = sum(1 for f in range(s0, s1) if all_frame_faces[f])
        if slen < 2 or face_frames < max(2, int(0.15 * sampled_frames)):
            raw_shots.append({"shot_id": shot_id, "s0": s0, "s1": s1, "keyframe_idx": (s0 + s1) // 2, "tracks": []})
            continue

        valid_tracks = _associate_shot_face_tracks(
            all_frame_faces,
            s0,
            s1,
            full_w,
            frame_stride=frame_stride,
        )
        if len(valid_tracks) >= 2:
            multiface_shots += 1

        built: list[dict] = []
        is_multi = len(valid_tracks) >= 2
        temporal_step = max(6, slen // 28) if is_multi else 6
        for tid, tr in enumerate(valid_tracks):
            ranked = sorted(tr["obs"].items(), key=lambda kv: _frontal_quality(kv[1]), reverse=True)
            best_rel = ranked[0][0]
            best_abs = s0 + best_rel
            chosen_map: dict[int, list[float]] = {}
            for rel_i, f_tup in ranked:
                if all(abs(rel_i - c_rel) >= 6 for c_rel in chosen_map):
                    chosen_map[rel_i] = f_tup[7]
                    needed_frames.add(s0 + rel_i)
                    if len(chosen_map) >= 3:
                        break
            if not chosen_map:
                chosen_map[best_rel] = ranked[0][1][7]
                needed_frames.add(best_abs)

            # In multi-face shots, also sample SFace uniformly over time (~every 0.24s) so
            # `_split_and_stitch_tracks_by_sface` catches & heals walking-actor occlusion hijacks!
            if is_multi and sface_path is not None:
                obs_keys = sorted(tr["obs"].keys())
                last_added = -10**9
                for idx_k, rk in enumerate(obs_keys):
                    if idx_k == 0 or idx_k == len(obs_keys) - 1 or (rk - last_added) >= temporal_step:
                        if rk not in chosen_map:
                            chosen_map[rk] = tr["obs"][rk][7]
                            needed_frames.add(s0 + rk)
                        last_added = rk

            chosen_sface = sorted(chosen_map.items(), key=lambda kv: kv[0])
            built.append(
                {
                    "track_id": tid,
                    "cx": float(tr["cx"]),
                    "obs": tr["obs"],
                    "best_frame_abs": best_abs,
                    "sface_samples": chosen_sface,
                }
            )

        if built:
            kf_idx = max(s0, min(s1 - 1, built[0]["best_frame_abs"] if len(built) == 1 else (s0 + s1) // 2))
            needed_frames.add(kf_idx)
        else:
            kf_idx = (s0 + s1) // 2

        raw_shots.append(
            {
                "shot_id": shot_id,
                "s0": s0,
                "s1": s1,
                "min_obs": max(2, int(0.15 * sampled_frames)),
                "keyframe_idx": kf_idx,
                "tracks": built,
            }
        )

    # Single-pass sorted keyframe seek for SFace embeddings + 320x180 pre-boxed shot thumbnails (~0.25s!)
    t_sf0 = time.monotonic()
    kf_bgr_cache: dict[int, np.ndarray] = {}
    if needed_frames:
        cap_k = cv2.VideoCapture(video_25fps_path)
        sorted_need = sorted(needed_frames)
        cur_pos = -1
        for f_target in sorted_need:
            if f_target < 0 or f_target >= n_frames:
                continue
            if cur_pos != f_target:
                if 0 <= cur_pos < f_target and (f_target - cur_pos) <= 12:
                    while cur_pos < f_target:
                        if not cap_k.grab():
                            break
                        cur_pos += 1
                else:
                    cap_k.set(cv2.CAP_PROP_POS_FRAMES, f_target)
                    cur_pos = f_target
            ok, bgr = cap_k.read()
            cur_pos += 1
            if ok and bgr is not None:
                kf_bgr_cache[f_target] = bgr
        cap_k.release()

    sface = None
    if sface_path is not None and os.path.isfile(str(sface_path)):
        try:
            sface = cv2.FaceRecognizerSF.create(str(sface_path), "")
        except Exception:
            sface = None

    palette = [(0, 230, 255), (80, 255, 110), (255, 165, 0), (255, 80, 220), (255, 235, 60)]
    cell_w, img_h = 320, 180
    sx_t = cell_w / float(max(1, full_w))
    sy_t = img_h / float(max(1, full_h))

    shots_out: list[dict] = []
    sface_splits_total = 0
    sface_merges_total = 0
    for sh in raw_shots:
        s0, s1 = sh["s0"], sh["s1"]
        slen = max(1, s1 - s0)
        kf_idx = sh["keyframe_idx"]
        rel_kf = max(0, min(slen - 1, kf_idx - s0))
        out_tracks: list[dict] = []

        # Extract per-observation SFace embeddings for every track in this shot
        enriched_tracks: list[dict] = []
        for tr in sh["tracks"]:
            emb_samples: list[tuple[int, list[float]]] = []
            if sface is not None:
                for rel_i, row_list in tr["sface_samples"]:
                    fr_bgr = kf_bgr_cache.get(s0 + rel_i)
                    if fr_bgr is None or len(row_list) < 15:
                        continue
                    row15 = np.array(row_list, dtype=np.float32)
                    try:
                        aligned = sface.alignCrop(fr_bgr, row15)
                        feat = sface.feature(aligned).reshape(-1).astype(np.float32)
                        norm = float(np.linalg.norm(feat))
                        if norm > 1e-6:
                            emb_samples.append((int(rel_i), (feat / norm).tolist()))
                    except Exception:
                        continue
            enriched_tracks.append({"obs": tr["obs"], "emb_samples": emb_samples, "cx": tr["cx"]})

        # In multi-face shots, split any identity-hijacked tracks & stitch matching SFace tracklets!
        if len(enriched_tracks) >= 2 and sface is not None:
            final_shot_tracks, n_sp, n_mg = _split_and_stitch_tracks_by_sface(
                enriched_tracks,
                min_obs=int(sh.get("min_obs", 2)),
            )
            sface_splits_total += n_sp
            sface_merges_total += n_mg
        else:
            final_shot_tracks = []
            for et in enriched_tracks:
                emb_vecs = [v for _, v in et["emb_samples"]]
                emb_mean = None
                if emb_vecs:
                    m_arr = np.mean(np.array(emb_vecs, dtype=np.float32), axis=0)
                    mn = float(np.linalg.norm(m_arr))
                    if mn > 1e-6:
                        emb_mean = (m_arr / mn).tolist()
                final_shot_tracks.append({"obs": et["obs"], "embedding": emb_mean, "cx": et["cx"]})

        xs = np.arange(slen, dtype=np.float32)
        built_xyxy: list[np.ndarray] = []
        built_bboxes: list[list[list[int]]] = []
        for tr in final_shot_tracks:
            obs_idx = np.array(sorted(tr["obs"].keys()), dtype=np.int32)
            xyxy_obs = np.array([tr["obs"][i][2:6] for i in obs_idx], dtype=np.float32)
            xyxy = np.empty((slen, 4), dtype=np.float32)
            for c in range(4):
                xyxy[:, c] = np.interp(xs, obs_idx, xyxy_obs[:, c])
            built_xyxy.append(xyxy)
            built_bboxes.append(_smooth_track_bboxes(xyxy, full_w, full_h, 0))

        # In multi-face shots, pick an already-cached keyframe where face boxes are cleanly separated
        # (never stacked on top of each other during a crossing/occlusion frame)!
        if len(final_shot_tracks) >= 2:
            cached_rels = sorted(f - s0 for f in kf_bgr_cache if s0 <= f < s1)
            rel_kf = _pick_best_separated_keyframe(
                built_xyxy,
                [tr["obs"] for tr in final_shot_tracks],
                cached_rels,
                rel_kf,
            )
            kf_idx = s0 + rel_kf

        for tid, tr in enumerate(final_shot_tracks):
            xyxy = built_xyxy[tid]
            emb_list = [round(float(v), 5) for v in tr["embedding"]] if tr.get("embedding") else None
            kf_box = [round(float(v), 1) for v in xyxy[rel_kf].tolist()]
            out_tracks.append(
                {
                    "track_id": tid,
                    "cx_norm": round(float(tr["cx"]) / max(1.0, float(full_w)), 4),
                    "area": round(float(np.mean((xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1]))), 1),
                    "embedding": emb_list,
                    "bboxes": built_bboxes[tid],
                    "keyframe_box": kf_box,
                }
            )

        # Render compact 320x180 JPEG thumbnail with T0/T1/T2 colored face boxes ALREADY drawn!
        kf_jpg_bytes = b""
        kf_bgr = kf_bgr_cache.get(kf_idx)
        if kf_bgr is not None and out_tracks:
            thumb_rgb = cv2.cvtColor(cv2.resize(kf_bgr, (cell_w, img_h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(thumb_rgb)
            draw = ImageDraw.Draw(pil_img)
            for tr in out_tracks:
                tid = int(tr["track_id"])
                col = palette[tid % len(palette)]
                bx1, by1, bx2, by2 = tr["keyframe_box"]
                rx1 = max(1, min(cell_w - 6, int(round(bx1 * sx_t))))
                ry1 = max(1, min(img_h - 6, int(round(by1 * sy_t))))
                rx2 = max(rx1 + 4, min(cell_w - 2, int(round(bx2 * sx_t))))
                ry2 = max(ry1 + 4, min(img_h - 2, int(round(by2 * sy_t))))
                draw.rectangle([rx1, ry1, rx2, ry2], outline=col, width=3)
                ly = max(2, ry1 - 14)
                draw.rectangle([rx1, ly, rx1 + 24, ly + 13], fill=(10, 12, 16))
                draw.text((rx1 + 3, ly + 1), f"T{tid}", fill=col)
            buf = io.BytesIO()
            pil_img.save(buf, format="JPEG", quality=82, optimize=True)
            kf_jpg_bytes = buf.getvalue()

        shots_out.append(
            {
                "shot_id": sh["shot_id"],
                "s0": s0,
                "s1": s1,
                "keyframe_idx": kf_idx,
                "keyframe_jpg": kf_jpg_bytes,
                "tracks": out_tracks,
            }
        )

    t_sface = time.monotonic() - t_sf0
    t_tot = time.monotonic() - t0
    return {
        "total_frames": n_frames,
        "width": full_w,
        "height": full_h,
        "fps": float(fps),
        "shot_bounds": [[a, b] for a, b in shot_bounds],
        "cut_indices": cuts,
        "shots": shots_out,
        "stats": {
            "tracker": f"stream_yunet_{det_max_width}p_s{frame_stride}_sface",
            "frames": n_frames,
            "sampled_face_frames": frames_with_faces,
            "scene_cuts": len(cuts) - 1,
            "multiface_shots": multiface_shots,
            "sface_track_splits": sface_splits_total,
            "sface_track_merges": sface_merges_total,
            "keyframes_decoded": len(kf_bgr_cache),
            "scan_s": round(t_scan, 2),
            "sface_kf_s": round(t_sface, 2),
            "track_total_s": round(t_tot, 2),
        },
    }


def _smooth_track_bboxes(
    raw_xyxy: "np.ndarray",
    slot_width: int,
    height: int,
    x_offset: int,
) -> list[list[int]]:
    """Virtual-padded adaptive shot-envelope framing (never clamps/squishes close-up faces).

    Computes a smooth, lag-guarded square crop `[x1, y1, x2, y2]` that is allowed to extend
    outside `[0, full_w] x [0, height]` (padded with `BORDER_REFLECT_101` during crop extraction).
    This keeps close-up faces, dropped jaws, hairlines, and beards identically framed to medium
    shots without colliding with `replace_border_latents` or edge tapers.
    """
    import numpy as np
    from scipy.signal import savgol_filter

    n = len(raw_xyxy)
    raw = raw_xyxy.astype(np.float32).copy()  # [N, 4] = [x1, y1, x2, y2]
    arr = raw.copy()

    # Responsive quadratic Savitzky-Golay + light 5-frame box filter (smooth, minimal lag on nods)
    if n >= 5:
        wl = min(15, n if n % 2 == 1 else n - 1)
        wl = max(5, wl)
        arr = savgol_filter(arr, window_length=wl, polyorder=2, axis=0, mode="mirror")
    if n >= 3:
        w = min(5, n)
        pad = w // 2
        padded = np.pad(arr, ((pad, pad), (0, 0)), mode="edge")
        csum = np.cumsum(np.vstack([np.zeros((1, 4), dtype=np.float32), padded]), axis=0)
        arr = (csum[w : w + n] - csum[:n]) / float(w)

    cx = 0.5 * (arr[:, 0] + arr[:, 2])
    bw = np.maximum(16.0, arr[:, 2] - arr[:, 0])
    bh = np.maximum(16.0, arr[:, 3] - arr[:, 1])
    # Subtle +1.5% y-shift matches TBDub's native 1.45-1.50x training framing while giving jaw drops room
    cy = 0.5 * (arr[:, 1] + arr[:, 3]) + 0.015 * bh

    # Native 1.50x virtual-padded square calibrated for YuNet forehead-to-chin boxes + raw containment guard
    base_side = np.maximum(bw, bh) * 1.50
    req_half = np.maximum.reduce(
        [
            (cx - raw[:, 0]) + 0.17 * bh,
            (raw[:, 2] - cx) + 0.17 * bh,
            (cy - raw[:, 1]) + 0.18 * bh,
            (raw[:, 3] - cy) + 0.25 * bh,
        ]
    )
    side_arr = np.maximum(base_side, 2.0 * req_half)

    # Stabilize square scale across the shot (lock when scale variation <= 15%, else smooth smoothly)
    p5 = float(np.percentile(side_arr, 5))
    p95 = float(np.percentile(side_arr, 95))
    if p95 / max(1.0, p5) <= 1.15:
        side_smooth = np.full(n, p95, dtype=np.float32)
    else:
        if n >= 5:
            wl_s = min(21, n if n % 2 == 1 else n - 1)
            side_smooth = savgol_filter(side_arr, window_length=max(5, wl_s), polyorder=2, mode="mirror")
        else:
            side_smooth = side_arr
        # Re-enforce containment envelope after scale smoothing
        side_smooth = np.maximum(side_smooth, 2.0 * req_half)

    out_boxes: list[list[int]] = []
    for k in range(n):
        side = max(32, int(round(float(side_smooth[k]))))
        if side % 2 == 1:
            side += 1
        ix1 = int(round(float(cx[k]) - side * 0.5)) + x_offset
        iy1 = int(round(float(cy[k]) - side * 0.5))
        out_boxes.append([ix1, iy1, ix1 + side, iy1 + side])
    return out_boxes


def _crop_virtual_padded(frame_rgb: "np.ndarray", bbox: list[int], out_size: int = 512) -> "np.ndarray":
    """Extract virtual square `[x1, y1, x2, y2]` extending outside frame via BORDER_REFLECT_101."""
    import cv2

    h, w = frame_rgb.shape[:2]
    x1, y1, x2, y2 = bbox
    side = max(2, x2 - x1)
    pl = max(0, -x1)
    pt = max(0, -y1)
    pr = max(0, x2 - w)
    pb = max(0, y2 - h)
    if pl or pt or pr or pb:
        sx1, sy1 = max(0, min(w - 1, x1)), max(0, min(h - 1, y1))
        sx2, sy2 = max(sx1 + 1, min(w, x2)), max(sy1 + 1, min(h, y2))
        sub = frame_rgb[sy1:sy2, sx1:sx2]
        # Recompute exact padding relative to clamped sub-slice in case bbox is wildly off-frame
        pl = sx1 - x1
        pt = sy1 - y1
        pr = x2 - sx2
        pb = y2 - sy2
        bmode = (
            cv2.BORDER_REFLECT_101
            if max(pl, pr) < sub.shape[1] and max(pt, pb) < sub.shape[0]
            else cv2.BORDER_REPLICATE
        )
        crop = cv2.copyMakeBorder(sub, pt, pb, pl, pr, bmode)
    else:
        crop = frame_rgb[y1:y2, x1:x2]
    interp = cv2.INTER_AREA if side > out_size else cv2.INTER_CUBIC
    return cv2.resize(crop, (out_size, out_size), interpolation=interp)


def _paste_virtual_padded(
    dst_frame: "np.ndarray",
    blended_crop: "np.ndarray",
    bbox: list[int],
    alpha: float = 1.0,
    mask_u8: "np.ndarray | None" = None,
) -> None:
    """Paste a blended virtual square back into `dst_frame` in-place, slicing strictly valid in-frame pixels.

    When `mask_u8` ([512, 512] uint8) is provided, blends strictly where `mask > 0` so untouched
    eyes/hair/mics/backgrounds remain 100% bit-exact original pixels AND simultaneous adjacent
    speakers can never overwrite each other's faces.
    """
    import cv2
    import numpy as np

    h, w = dst_frame.shape[:2]
    x1, y1, x2, y2 = bbox
    side = max(2, x2 - x1)
    vx1, vy1 = max(0, x1), max(0, y1)
    vx2, vy2 = min(w, x2), min(h, y2)
    if vx2 <= vx1 or vy2 <= vy1:
        return
    interp = cv2.INTER_AREA if blended_crop.shape[0] > side else cv2.INTER_CUBIC
    resized = cv2.resize(blended_crop, (side, side), interpolation=interp)
    ox1, oy1 = vx1 - x1, vy1 - y1
    vh, vw = vy2 - vy1, vx2 - vx1
    patch = resized[oy1 : oy1 + vh, ox1 : ox1 + vw]

    if mask_u8 is not None:
        m_interp = cv2.INTER_AREA if mask_u8.shape[0] > side else cv2.INTER_LINEAR
        m_resized = cv2.resize(mask_u8, (side, side), interpolation=m_interp)
        m_patch = (m_resized[oy1 : oy1 + vh, ox1 : ox1 + vw].astype(np.float32) / 255.0) * float(alpha)
        m_patch = m_patch[:, :, None]
        dst_slice = dst_frame[vy1:vy2, vx1:vx2].astype(np.float32)
        dst_frame[vy1:vy2, vx1:vx2] = np.clip(
            dst_slice * (1.0 - m_patch) + patch.astype(np.float32) * m_patch, 0.0, 255.0
        ).astype(np.uint8)
    elif alpha < 0.999:
        dst_slice = dst_frame[vy1:vy2, vx1:vx2].astype(np.float32)
        dst_frame[vy1:vy2, vx1:vx2] = np.clip(
            dst_slice * (1.0 - alpha) + patch.astype(np.float32) * alpha, 0.0, 255.0
        ).astype(np.uint8)
    else:
        dst_frame[vy1:vy2, vx1:vx2] = patch


# ==============================================================================
# STAGE 4 GPU POST-PROCESSING v3:
#   1. Confidence-Weighted Local OKLab Illumination Match (zero dark-wall halo)
#   2. Model-Driven Soft Residual Change-Map Gating (zero hardcoded anatomy, mic-safe)
#   3. Frame-Border-Aware Edge Taper (zero fade on video edges)
#   4. 4-Level GPU Laplacian Pyramid Multi-Band Blending
# ==============================================================================
def _gauss_blur_gpu(x, sigma: float):
    """Fast separable 1D Gaussian blur on [B, C, H, W] GPU tensor."""
    import torch
    import torch.nn.functional as F

    if sigma < 0.35:
        return x
    radius = max(1, int(math.ceil(3.0 * sigma)))
    xs = torch.arange(-radius, radius + 1, dtype=torch.float32, device=x.device)
    k1d = torch.exp(-0.5 * (xs / max(1e-4, sigma)) ** 2)
    k1d = k1d / k1d.sum()
    c = x.shape[1]
    kh = k1d.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    kv = k1d.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    x = F.pad(x, (radius, radius, 0, 0), mode="reflect")
    x = F.conv2d(x, kh, groups=c)
    x = F.pad(x, (0, 0, radius, radius), mode="reflect")
    return F.conv2d(x, kv, groups=c)


def _srgb_to_oklab_gpu(rgb):
    """Exact IEC 61966-2-1 sRGB [T, 3, H, W] in [0, 1] -> perceptual OKLab."""
    import torch

    rgb = rgb.clamp(0.0, 1.0)
    lin = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055).clamp(min=1e-7).pow(2.4))
    r, g, b = lin[:, 0:1], lin[:, 1:2], lin[:, 2:3]
    l_ = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).clamp(min=1e-7).pow(1.0 / 3.0)
    m_ = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).clamp(min=1e-7).pow(1.0 / 3.0)
    s_ = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).clamp(min=1e-7).pow(1.0 / 3.0)
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    A = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    B = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return torch.cat([L, A, B], dim=1)


def _oklab_to_srgb_gpu(lab):
    """Exact perceptual OKLab [T, 3, H, W] -> IEC 61966-2-1 sRGB in [0, 1]."""
    import torch

    L, A, B = lab[:, 0:1], lab[:, 1:2], lab[:, 2:3]
    l_ = (L + 0.3963377774 * A + 0.2158037573 * B).clamp(min=0.0)
    m_ = (L - 0.1055613458 * A - 0.0638541728 * B).clamp(min=0.0)
    s_ = (L - 0.0894841775 * A - 1.2914855480 * B).clamp(min=0.0)
    l, m, s = l_ * l_ * l_, m_ * m_ * m_, s_ * s_ * s_
    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    lin = torch.cat([r, g, b], dim=1).clamp(0.0, 1.0)
    return torch.where(
        lin <= 0.0031308, 12.92 * lin, 1.055 * lin.clamp(min=1e-7).pow(1.0 / 2.4) - 0.055
    ).clamp(0.0, 1.0)


def _build_edge_tapers_gpu(bboxes: list[list[int]], full_w: int, full_h: int, size: int = 512, device="cuda:0"):
    """Build per-frame [T, 1, S, S] cosine border taper (0 on interior tile edges, 1 on frame-clipped edges)."""
    import torch

    margin = max(16.0, size * 0.085)
    coord = torch.arange(size, dtype=torch.float32, device=device)
    d_l_base = coord.view(1, 1, 1, size)
    d_r_base = (size - 1.0 - coord).view(1, 1, 1, size)
    d_t_base = coord.view(1, 1, size, 1)
    d_b_base = (size - 1.0 - coord).view(1, 1, size, 1)

    t_l = torch.tensor([b[0] <= 0 for b in bboxes], dtype=torch.bool, device=device).view(-1, 1, 1, 1)
    t_t = torch.tensor([b[1] <= 0 for b in bboxes], dtype=torch.bool, device=device).view(-1, 1, 1, 1)
    t_r = torch.tensor([b[2] >= full_w for b in bboxes], dtype=torch.bool, device=device).view(-1, 1, 1, 1)
    t_b = torch.tensor([b[3] >= full_h for b in bboxes], dtype=torch.bool, device=device).view(-1, 1, 1, 1)

    m_t = torch.tensor(margin, dtype=torch.float32, device=device)
    dl = torch.where(t_l, m_t, d_l_base)
    dr = torch.where(t_r, m_t, d_r_base)
    dt = torch.where(t_t, m_t, d_t_base)
    db = torch.where(t_b, m_t, d_b_base)

    d_min = torch.minimum(torch.minimum(dl, dr), torch.minimum(dt, db)).clamp(0.0, margin)
    return 0.5 * (1.0 - torch.cos(math.pi * d_min / margin))


def _gpu_seamless_composite_batch(gen_tchw, ref_tchw, edge_taper):
    """V3_CRISP non-hardcoded GPU compositing -> (blended_u8 [T, H, W, 3], mask_u8 [T, H, W]):
      1. Gentle confidence-weighted OKLab illumination match (prevents dark-mic/beard glare leaks)
      2. Saturated solid-core residual change gate + 3-frame max+avg stabilizer (zero 50/50 beard ghosting)
      3. 2-band frequency split (smooth lighting + razor-crisp high-frequency edges)
      4. Returns outer mask so untouched pixels stay 100% bit-exact original (simultaneous-speaker safe)
    """
    import torch
    import torch.nn.functional as F

    T, _, S, _ = gen_tchw.shape
    gen_lab = _srgb_to_oklab_gpu(gen_tchw)
    ref_lab = _srgb_to_oklab_gpu(ref_tchw)

    # 1. Gentle confidence-weighted local+global OKLab illumination match (no glare near dark mics/chin)
    sigma_lp = S / 96.0  # ~5.3px at 512
    g_lp = _gauss_blur_gpu(gen_lab, sigma_lp)
    r_lp = _gauss_blur_gpu(ref_lab, sigma_lp)
    d0 = g_lp - r_lp
    struct_d = torch.sqrt(d0[:, 0:1] ** 2 + (1.5 * d0[:, 1:2]) ** 2 + (1.5 * d0[:, 2:3]) ** 2 + 1e-8)

    w_static = torch.exp(-(struct_d / 0.030) ** 2)
    ds = max(32, S // 4)
    w_ds = F.interpolate(w_static, size=(ds, ds), mode="area")
    delta_ds = F.interpolate(w_static * (ref_lab - gen_lab), size=(ds, ds), mode="area")
    sig_color_ds = ds / 5.5
    num = _gauss_blur_gpu(delta_ds, sig_color_ds)
    den = _gauss_blur_gpu(w_ds, sig_color_ds).clamp(min=1e-4)
    color_shift = F.interpolate(num / den, size=(S, S), mode="bilinear", align_corners=False)
    color_shift[:, 0:1].clamp_(-0.055, 0.055)
    color_shift[:, 1:3].clamp_(-0.040, 0.040)

    matched_lab = gen_lab + color_shift
    matched_rgb = _oklab_to_srgb_gpu(matched_lab)

    # 2. Saturated solid-core residual change gate (solid 1.0 over moving mouth/mustache/beard/chin)
    gm_lp = _gauss_blur_gpu(matched_lab, sigma_lp)
    d2 = gm_lp - r_lp
    change = torch.sqrt(d2[:, 0:1] ** 2 + (1.5 * d2[:, 1:2]) ** 2 + (1.5 * d2[:, 2:3]) ** 2 + 1e-8)
    lo, hi = 0.020, 0.044
    raw_gate = ((change - lo) / (hi - lo)).clamp(0.0, 1.0)
    raw_gate = raw_gate * raw_gate * (3.0 - 2.0 * raw_gate)

    g_ds = F.interpolate(raw_gate, size=(ds, ds), mode="bilinear", align_corners=False)
    g_ds = _gauss_blur_gpu(g_ds, sigma=max(0.7, ds / 140.0))
    g_ds = ((g_ds - 0.12) / 0.88).clamp(0.0, 1.0)
    dil_r = max(3, int(round(ds * 0.068)))
    g_dil = F.max_pool2d(g_ds, kernel_size=2 * dil_r + 1, stride=1, padding=dil_r)

    # Light 3-frame max+avg stabilizer: eliminates flicker WITHOUT shrinking peak syllables or smearing beard
    if T >= 3:
        gf = g_dil.view(T, 1, ds * ds).permute(2, 1, 0)
        gf_pad = F.pad(gf, (1, 1), mode="replicate")
        gf_max = F.max_pool1d(gf_pad, kernel_size=3, stride=1)
        gf_avg = F.avg_pool1d(gf_pad, kernel_size=3, stride=1)
        g_stab = (0.5 * gf_max + 0.5 * gf_avg).permute(2, 1, 0).view(T, 1, ds, ds)
    else:
        g_stab = g_dil

    m_hi = (
        F.interpolate(
            (_gauss_blur_gpu(g_stab, sigma=max(1.4, ds * 0.024)) * 1.35).clamp(0.0, 1.0),
            size=(S, S),
            mode="bilinear",
            align_corners=False,
        )
        * edge_taper
    )
    m_lo = (
        F.interpolate(
            (_gauss_blur_gpu(g_stab, sigma=max(2.8, ds * 0.052)) * 1.20).clamp(0.0, 1.0),
            size=(S, S),
            mode="bilinear",
            align_corners=False,
        )
        * edge_taper
    )

    # 3. 2-Band Frequency Split (smooth illumination blend + crisp high-frequency beard/skin/mic detail)
    sig_split = S / 42.0  # ~12.2px at 512
    g_lo_rgb = _gauss_blur_gpu(matched_rgb, sig_split)
    r_lo_rgb = _gauss_blur_gpu(ref_tchw, sig_split)
    cur = (m_lo * g_lo_rgb + (1.0 - m_lo) * r_lo_rgb) + (
        m_hi * (matched_rgb - g_lo_rgb) + (1.0 - m_hi) * (ref_tchw - r_lo_rgb)
    )

    blended_u8 = (cur.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous()
    outer_mask = torch.maximum(m_lo, m_hi)[:, 0]
    mask_u8 = (outer_mask.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).contiguous()
    return blended_u8, mask_u8


def _gpu_seamless_composite_span(
    gen_u8_list: list,
    ref_u8_list: list,
    span_bboxes: list[list[int]],
    full_w: int,
    full_h: int,
    *,
    batch_size: int = 64,
    overlap: int = 2,
) -> tuple[list, list]:
    """Apply V3_CRISP GPU compositing across a full span with overlapped batches -> (blended_list, mask_list)."""
    import numpy as np
    import torch

    n = min(len(gen_u8_list), len(ref_u8_list), len(span_bboxes))
    if n == 0:
        return [], []
    out: list[np.ndarray] = []
    out_masks: list[np.ndarray] = []
    pos = 0
    with torch.no_grad():
        while pos < n:
            end = min(n, pos + batch_size)
            pad_s = max(0, pos - overlap)
            pad_e = min(n, end + overlap)
            g_arr = np.stack(gen_u8_list[pad_s:pad_e], axis=0)
            r_arr = np.stack(ref_u8_list[pad_s:pad_e], axis=0)
            g_t = torch.from_numpy(g_arr).to(device="cuda:0", dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
            r_t = torch.from_numpy(r_arr).to(device="cuda:0", dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
            edge_t = _build_edge_tapers_gpu(span_bboxes[pad_s:pad_e], full_w, full_h, size=int(g_t.shape[2]))
            blended_t, mask_t = _gpu_seamless_composite_batch(g_t, r_t, edge_t)
            blended_u8 = blended_t.cpu().numpy()
            mask_u8 = mask_t.cpu().numpy()
            keep_l = pos - pad_s
            keep_r = keep_l + (end - pos)
            for j in range(keep_l, keep_r):
                out.append(blended_u8[j])
                out_masks.append(mask_u8[j])
            del g_t, r_t, edge_t, blended_t, mask_t
            pos = end
    return out, out_masks


# ==============================================================================
# STAGE 4 ENGINE CORE: FastDiT + Chunked Causal Streaming Wan2.2_VAE
# ==============================================================================
def _build_fast_dit_engine(pipeline, prompt_embedding, *, use_sage: bool = False, use_fp8: bool = False, use_compile: bool = False):
    """Construct our bit-exact FastDiT engine sharing TBDubDiT's GPU weights (0 MB duplication)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    dit = pipeline.dit
    device = torch.device("cuda:0")
    dtype = torch.bfloat16

    sage_fn = None
    if use_sage:
        try:
            from sageattention import sageattn

            @torch._dynamo.disable
            def _sage_call(qt, kt, vt):
                return sageattn(qt, kt, vt)

            sage_fn = _sage_call
            print("[fast_dit] SageAttention enabled for DiT SelfAttention", flush=True)
        except Exception as exc:
            print(f"[fast_dit] Warning: SageAttention unavailable ({exc}), using cuDNN SDPA", flush=True)

    # Precompute constant text embedding & per-block text cross-attention (K, V) ONCE
    with torch.no_grad():
        text_emb = dit.text_embedding(prompt_embedding.to(device=device, dtype=dtype))  # [1, 512, 3072]

    # Precompute FP32 real cos/sin 3D RoPE tables for fixed TBDub shape (f=20, h=16, w=16 -> 10240 tokens)
    f, h, w = 20, 16, 16
    ref_freqs = torch.cat(
        [
            dit.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            dit.freqs[1][h : 2 * h].view(1, h, 1, -1).expand(f, h, w, -1),
            dit.freqs[2][w : 2 * w].view(1, 1, w, -1).expand(f, h, w, -1),
        ],
        dim=-1,
    )
    tgt_freqs = torch.cat(
        [
            dit.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            dit.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            dit.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ],
        dim=-1,
    )
    freqs_c = torch.cat([ref_freqs, tgt_freqs], dim=0).reshape(1, 2 * f * h * w, 1, -1)
    freqs_cos = freqs_c.real.to(device=device, dtype=torch.float32).contiguous()
    freqs_sin = freqs_c.imag.to(device=device, dtype=torch.float32).contiguous()

    # Optional FP8 quantization on heavy DiTBlock Linear layers (Blackwell sm_120 & Hopper sm_90 Tensor Cores)
    if use_fp8:
        from torchao.quantization import float8_dynamic_activation_float8_weight, quantize_

        def _fp8_filter(mod: nn.Module, fqn: str) -> bool:
            return isinstance(mod, nn.Linear) and mod.in_features >= 1024 and mod.out_features >= 1024

        for blk in dit.blocks:
            quantize_(blk, float8_dynamic_activation_float8_weight(), filter_fn=_fp8_filter)
        print("[fast_dit] Applied torchao FP8 dynamic quantization to 30 DiTBlocks", flush=True)

    class FastDiTBlock(nn.Module):
        def __init__(self, orig_block: nn.Module, txt_emb: torch.Tensor):
            super().__init__()
            self.dim = orig_block.dim
            self.num_heads = orig_block.num_heads
            self.head_dim = self.dim // self.num_heads
            self.norm1 = orig_block.norm1
            self.norm2 = orig_block.norm2
            self.norm3 = orig_block.norm3
            self.norm4 = orig_block.norm4
            self.self_attn = orig_block.self_attn
            self.cross_attn = orig_block.cross_attn
            self.audio_attn = orig_block.audio_attn
            self.ffn = orig_block.ffn
            self.modulation = orig_block.modulation
            # Precompute constant text cross-attention K & V
            with torch.no_grad():
                k_ctx = self.cross_attn.norm_k(self.cross_attn.k(txt_emb))
                v_ctx = self.cross_attn.v(txt_emb)
                self.register_buffer(
                    "k_ctx",
                    k_ctx.view(1, -1, self.num_heads, self.head_dim).transpose(1, 2).contiguous(),
                    persistent=False,
                )
                self.register_buffer(
                    "v_ctx",
                    v_ctx.view(1, -1, self.num_heads, self.head_dim).transpose(1, 2).contiguous(),
                    persistent=False,
                )

        def forward(
            self,
            x: torch.Tensor,
            audio_embeds: torch.Tensor,
            t_mod_2: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            split_idx: int,
        ) -> torch.Tensor:
            # t_mod_2: [2, 6, C] (index 0 = t=0 for ref+motion, index 1 = active timestep for target)
            B, S, C = x.shape
            H, D = self.num_heads, self.head_dim
            m = self.modulation.to(dtype=t_mod_2.dtype) + t_mod_2  # [2, 6, C]

            # 1. Self-Attention with FP32 real RoPE + 2-scalar modulation (0 MB 377MB broadcast!)
            xn = self.norm1(x)
            in_0 = xn[:, :split_idx] * (1.0 + m[0, 1]) + m[0, 0]
            in_1 = xn[:, split_idx:] * (1.0 + m[1, 1]) + m[1, 0]
            inp = torch.cat([in_0, in_1], dim=1)

            q = self.self_attn.norm_q(self.self_attn.q(inp)).view(B, S, H, D)
            k = self.self_attn.norm_k(self.self_attn.k(inp)).view(B, S, H, D)
            v = self.self_attn.v(inp).view(B, S, H, D)

            qf = q.float().view(B, S, H, D // 2, 2)
            q_rot = torch.stack(
                (qf[..., 0] * cos - qf[..., 1] * sin, qf[..., 0] * sin + qf[..., 1] * cos), dim=-1
            ).view(B, S, H, D).to(q.dtype)
            kf = k.float().view(B, S, H, D // 2, 2)
            k_rot = torch.stack(
                (kf[..., 0] * cos - kf[..., 1] * sin, kf[..., 0] * sin + kf[..., 1] * cos), dim=-1
            ).view(B, S, H, D).to(k.dtype)

            qt, kt, vt = q_rot.transpose(1, 2), k_rot.transpose(1, 2), v.transpose(1, 2)
            if sage_fn is not None:
                sa = sage_fn(qt, kt, vt)
            else:
                sa = F.scaled_dot_product_attention(qt, kt, vt)
            sa = self.self_attn.o(sa.transpose(1, 2).reshape(B, S, C))

            x = torch.cat(
                [x[:, :split_idx] + m[0, 2] * sa[:, :split_idx], x[:, split_idx:] + m[1, 2] * sa[:, split_idx:]],
                dim=1,
            )

            # 2. Target-only Text Cross-Attention (cached K, V) + Audio Cross-Attention (single split/cat!)
            half_s = S // 2
            x_ref, x_tgt = x[:, :half_s], x[:, half_s:]

            qc = self.cross_attn.norm_q(self.cross_attn.q(self.norm3(x_tgt)))
            qc = qc.view(B, half_s, H, D).transpose(1, 2)
            xc = F.scaled_dot_product_attention(qc, self.k_ctx, self.v_ctx).transpose(1, 2).reshape(B, half_s, C)
            x_tgt = x_tgt + self.cross_attn.o(xc)

            if self.audio_attn is not None and audio_embeds is not None:
                # audio_embeds: [B, F_lat=20, P=8, C] -> [(B*F), P, C]
                f_lat = audio_embeds.shape[1]
                hw = half_s // f_lat
                xt_f = x_tgt.view(B * f_lat, hw, C)
                ae_f = audio_embeds.view(B * f_lat, audio_embeds.shape[2], C)
                qa = self.audio_attn.norm_q(self.audio_attn.q(self.norm4(xt_f))).view(B * f_lat, hw, H, D).transpose(1, 2)
                ka = self.audio_attn.norm_k(self.audio_attn.k(ae_f)).view(B * f_lat, -1, H, D).transpose(1, 2)
                va = self.audio_attn.v(ae_f).view(B * f_lat, -1, H, D).transpose(1, 2)
                xa = F.scaled_dot_product_attention(qa, ka, va).transpose(1, 2).reshape(B * f_lat, hw, C)
                x_tgt = (xt_f + self.audio_attn.o(xa)).view(B, half_s, C)

            x = torch.cat([x_ref, x_tgt], dim=1)

            # 3. FFN with 2-scalar modulation
            xn2 = self.norm2(x)
            ff_in = torch.cat(
                [xn2[:, :split_idx] * (1.0 + m[0, 4]) + m[0, 3], xn2[:, split_idx:] * (1.0 + m[1, 4]) + m[1, 3]],
                dim=1,
            )
            ff_out = self.ffn(ff_in)
            x = torch.cat(
                [x[:, :split_idx] + m[0, 5] * ff_out[:, :split_idx], x[:, split_idx:] + m[1, 5] * ff_out[:, split_idx:]],
                dim=1,
            )
            return x

    fast_blocks = nn.ModuleList([FastDiTBlock(blk, text_emb) for blk in dit.blocks]).to(device=device)
    if use_compile:
        t_c0 = time.monotonic()
        for idx in range(len(fast_blocks)):
            fast_blocks[idx] = torch.compile(fast_blocks[idx], mode="default", fullgraph=False)
        print(f"[fast_dit] Wrapped 30 FastDiTBlocks with torch.compile in {time.monotonic() - t_c0:.2f}s", flush=True)

    sys.path.insert(0, "/opt/TBDub")
    from diffsynth.models.tbdub_dit import sinusoidal_embedding_1d

    def fast_model_fn(
        dit_model,
        latents: torch.Tensor,
        timestep: torch.Tensor,
        ref_latents: torch.Tensor,
        audio_feats: torch.Tensor,
        use_motion_latents: bool = True,
        motion_latents_num_frames: int = 2,
        **kwargs,
    ) -> torch.Tensor:
        # 2-scalar timestep embedding & projection (5,120x less compute than 10,240-token broadcast!)
        t_val = timestep.to(dtype=latents.dtype, device=latents.device).reshape(1)
        t_pair = torch.cat([torch.zeros_like(t_val), t_val], dim=0)  # [2]
        t_emb_2 = dit_model.time_embedding(
            sinusoidal_embedding_1d(dit_model.freq_dim, t_pair).to(latents.dtype)
        )  # [2, 3072]
        t_mod_2 = dit_model.time_projection(t_emb_2).unflatten(1, (6, dit_model.dim))  # [2, 6, 3072]

        audio_embeds = dit_model.audio_embedding(audio_feats)  # [1, 20, 8, 3072]

        x = torch.cat([ref_latents, latents], dim=2)  # [1, 48, 40, 32, 32]
        x = dit_model.patchify(x)  # [1, 3072, 40, 16, 16]
        f_tot, hh, ww = x.shape[2:]
        f_half = f_tot // 2
        half_tokens = f_half * hh * ww  # 5120
        split_idx = half_tokens + (motion_latents_num_frames * hh * ww if use_motion_latents else 0)  # 5632
        x = x.permute(0, 2, 3, 4, 1).reshape(1, f_tot * hh * ww, dit_model.dim).contiguous()

        for blk in fast_blocks:
            x = blk(x, audio_embeds, t_mod_2, freqs_cos, freqs_sin, split_idx)

        # Head projection on target half only (split between t=0 motion tokens and t=active tokens)
        x_tgt = x[:, half_tokens:, :]
        m_tokens = split_idx - half_tokens  # 512
        head = dit_model.head
        xn = head.norm(x_tgt)
        hmod = head.modulation.to(dtype=t_emb_2.dtype)  # [1, 2, C]
        s0_shift, s0_scale = hmod[0, 0] + t_emb_2[0], hmod[0, 1] + t_emb_2[0]
        s1_shift, s1_scale = hmod[0, 0] + t_emb_2[1], hmod[0, 1] + t_emb_2[1]
        if m_tokens > 0:
            xh = torch.cat(
                [xn[:, :m_tokens] * (1.0 + s0_scale) + s0_shift, xn[:, m_tokens:] * (1.0 + s1_scale) + s1_shift],
                dim=1,
            )
        else:
            xh = xn * (1.0 + s1_scale) + s1_shift
        x_out = head.head(xh)
        return dit_model.unpatchify(x_out, (f_half, hh, ww))

    return fast_model_fn


def _fast_vae_encode_gpu(vae, video_bcthw, *, chunk_frames: int = 32):
    """Bit-exact chunked GPU-only Wan2.2_VAE encode (0 CPU copies, 0 O(N^2) cat, 0 PIL overhead)."""
    import torch

    sys.path.insert(0, "/opt/TBDub")
    from diffsynth.models.wan_video_vae import patchify

    m = vae.model
    m.clear_cache()
    x = patchify(video_bcthw, patch_size=2)
    t = int(x.shape[2])
    outs = []
    m._enc_conv_idx = [0]
    out0, m._enc_feat_map, m._enc_conv_idx = m.encoder(
        x[:, :, :1], feat_cache=m._enc_feat_map, feat_idx=m._enc_conv_idx
    )
    outs.append(out0)
    pos = 1
    while pos < t:
        end = min(t, pos + chunk_frames)
        # Ensure chunk length is a multiple of 4 (except possible final remainder, though TBDub always has 4k+1)
        m._enc_conv_idx = [0]
        out_c, m._enc_feat_map, m._enc_conv_idx = m.encoder(
            x[:, :, pos:end], feat_cache=m._enc_feat_map, feat_idx=m._enc_conv_idx
        )
        outs.append(out_c)
        pos = end
    out = torch.cat(outs, dim=2)
    mu, _ = m.conv1(out).chunk(2, dim=1)
    mean = vae.scale[0].to(dtype=mu.dtype, device=mu.device).view(1, m.z_dim, 1, 1, 1)
    inv_std = vae.scale[1].to(dtype=mu.dtype, device=mu.device).view(1, m.z_dim, 1, 1, 1)
    mu = (mu - mean) * inv_std
    m.clear_cache()
    return mu


def _fast_vae_decode_streaming_gpu(
    vae,
    latents_bcthw,
    span_ref_np: list,
    span_bboxes: list[list[int]],
    full_w: int,
    full_h: int,
    *,
    motion_drop_frames: int = 5,
    chunk_t: int = 12,
    apply_post: bool = True,
) -> tuple[list, float, float]:
    """Bit-exact continuous `feat_cache` streaming Wan2.2_VAE decode + v3 seamless GPU compositing.

    Returns (rgb_u8_frames_list, vae_s, post_s).
    """
    import numpy as np
    import torch

    sys.path.insert(0, "/opt/TBDub")
    from diffsynth.models.wan_video_vae import unpatchify

    m = vae.model
    m.clear_cache()
    z = latents_bcthw
    mean = vae.scale[0].to(dtype=z.dtype, device=z.device).view(1, m.z_dim, 1, 1, 1)
    inv_std = vae.scale[1].to(dtype=z.dtype, device=z.device).view(1, m.z_dim, 1, 1, 1)

    t_vae = 0.0
    t_post = 0.0
    raw_gen_frames: list[np.ndarray] = []
    span_len = len(span_ref_np)
    frames_seen = 0

    with torch.no_grad():
        torch.cuda.synchronize()
        tv0 = time.monotonic()
        z_denorm = z / inv_std + mean
        x = m.conv2(z_denorm)
        t_lat = int(x.shape[2])

        # Frame 0 (first_chunk=True -> 1 output frame, always dropped if motion_drop_frames >= 1)
        m._conv_idx = [0]
        dec0, m._feat_map, m._conv_idx = m.decoder(
            x[:, :, 0:1], feat_cache=m._feat_map, feat_idx=m._conv_idx, first_chunk=True
        )
        pix0 = unpatchify(dec0, patch_size=2).clamp_(-1.0, 1.0)
        torch.cuda.synchronize()
        t_vae += time.monotonic() - tv0

        if motion_drop_frames == 0 and span_len > 0:
            gen_01 = ((pix0[0].float() + 1.0) * 0.5).permute(1, 0, 2, 3)  # [1, 3, 512, 512]
            u8 = (gen_01 * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
            raw_gen_frames.append(u8[0])
        frames_seen += 1
        del dec0, pix0

        # Stream remaining latent frames in `chunk_t` batches carrying causal `feat_cache`
        pos = 1
        while pos < t_lat and len(raw_gen_frames) < span_len:
            end = min(t_lat, pos + chunk_t)
            torch.cuda.synchronize()
            tv0 = time.monotonic()
            m._conv_idx = [0]
            dec_c, m._feat_map, m._conv_idx = m.decoder(
                x[:, :, pos:end], feat_cache=m._feat_map, feat_idx=m._conv_idx, first_chunk=False
            )
            pix_c = unpatchify(dec_c, patch_size=2).clamp_(-1.0, 1.0)  # [1, 3, 4*chunk, 512, 512]
            torch.cuda.synchronize()
            t_vae += time.monotonic() - tv0

            n_c = int(pix_c.shape[2])
            skip = max(0, motion_drop_frames - frames_seen)
            frames_seen += n_c
            if skip < n_c:
                keep_start = skip
                rem_need = span_len - len(raw_gen_frames)
                keep_end = min(n_c, keep_start + rem_need)
                gen_01 = ((pix_c[0, :, keep_start:keep_end].float() + 1.0) * 0.5).permute(1, 0, 2, 3)
                u8_batch = (gen_01 * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
                for j in range(u8_batch.shape[0]):
                    raw_gen_frames.append(u8_batch[j])
            del dec_c, pix_c
            pos = end

    m.clear_cache()
    while len(raw_gen_frames) < span_len:
        raw_gen_frames.append(span_ref_np[len(raw_gen_frames)])

    if apply_post:
        torch.cuda.synchronize()
        tp0 = time.monotonic()
        out_frames, out_masks = _gpu_seamless_composite_span(
            raw_gen_frames, span_ref_np, span_bboxes, full_w, full_h
        )
        torch.cuda.synchronize()
        t_post = time.monotonic() - tp0
    else:
        out_frames = raw_gen_frames
        out_masks = None
    return out_frames, out_masks, t_vae, t_post


def _compute_span_preroll(
    f0: int,
    f1: int,
    *,
    max_preroll: int = 5,
    audio_offset_frames: int = 0,
    fps: float = 25.0,
) -> tuple[int, float, float]:
    """Compute audio-driven warm-up pre-roll frames and exact WAV slice window `[start_s, dur_s)`.

    When a lip-sync span starts at a mid-speech camera cut (`f0 > 0`), feeding `preroll_frames` (5 frames = 200ms)
    of real preceding dubbed audio lets TBDub transition away from its frozen `ref[0]` motion_latents BEFORE frame
    `f0` and gives HuBERT 200ms of true left co-articulation context at the cut boundary.
    """
    audio_f0 = max(0, int(f0) + int(audio_offset_frames))
    preroll = min(max(0, int(max_preroll)), audio_f0)
    wav_start_s = (audio_f0 - preroll) / float(fps)
    wav_dur_s = (max(0, int(f1) - int(f0)) + preroll) / float(fps)
    return preroll, wav_start_s, wav_dur_s


def _run_fast_tbdub_span(
    pipeline,
    fast_model_fn,
    prompt_embedding,
    span_rgb: list,
    span_bboxes: list[list[int]],
    span_wav: str,
    *,
    mode: str,
    seed: int = 42,
    apply_post: bool = True,
    preroll_frames: int = 0,
) -> tuple[list, list[float], float, float]:
    """Run one shot-clean lip-sync span using FastDiT + Chunked GPU VAE + v3 Virtual-Padded Compositing."""
    import numpy as np
    import torch
    from PIL import Image

    sys.path.insert(0, "/opt/TBDub")
    from diffsynth.pipelines.tbdub import replace_latent_borders
    from video_utils import get_audio_length, get_total_length, make_pingpong_indices

    CLIP_NUM_FRAMES = 77
    MOTION_NUM_FRAMES = 5
    MOTION_LATENT_NUM_FRAMES = 2
    stride = CLIP_NUM_FRAMES - MOTION_NUM_FRAMES  # 72

    span_len = len(span_rgb)
    preroll = max(0, int(preroll_frames))
    full_h, full_w = span_rgb[0].shape[:2]
    span_ref_np = [
        _crop_virtual_padded(fr, b, out_size=512)
        for fr, b in zip(span_rgb, span_bboxes)
    ]
    work_ref_np = ([span_ref_np[0]] * preroll + span_ref_np) if preroll > 0 else span_ref_np
    work_len = len(work_ref_np)

    total_length = get_total_length(
        span_wav, clip_num_frames=CLIP_NUM_FRAMES, motion_num_frames=MOTION_NUM_FRAMES
    )
    audio_length = get_audio_length(span_wav)
    real_length = min(work_len, audio_length, total_length)
    num_clips = max(1, (real_length + stride - 1) // stride)
    required_video_length = num_clips * stride

    indices = make_pingpong_indices(len(work_ref_np), required_video_length)
    ref_padded_np = [work_ref_np[i] for i in indices]
    model_ref_np = [ref_padded_np[0]] * MOTION_NUM_FRAMES + ref_padded_np

    clip_times: list[float] = []
    latent_segments = []

    if mode == "bf16_eager":
        # Exact unpatched upstream baseline (used as PSNR ground-truth reference in benchmarks)
        model_ref_pil = [Image.fromarray(a) for a in model_ref_np]
        motion_video = model_ref_pil[:MOTION_NUM_FRAMES]
        motion_latents = None
        hubert_features = None
        clip_start = 0
        for clip_idx in range(num_clips):
            torch.cuda.synchronize()
            tc0 = time.monotonic()
            audio_start = clip_start - MOTION_NUM_FRAMES
            ref_clip = model_ref_pil[clip_start : clip_start + CLIP_NUM_FRAMES]
            with torch.no_grad():
                _, outputs = pipeline(
                    ref_video=ref_clip,
                    start_idx=audio_start,
                    audio_npy_path=None,
                    audio_wav_path=span_wav,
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
            torch.cuda.synchronize()
            clip_times.append(round(time.monotonic() - tc0, 3))
            if hubert_features is None:
                hubert_features = outputs.get("hubert_feat")
            output_latents = outputs["latents"]
            motion_video = None
            motion_latents = output_latents[:, :, -MOTION_LATENT_NUM_FRAMES:].clone()
            latent_segments.append(
                output_latents if clip_idx == 0 else output_latents[:, :, MOTION_LATENT_NUM_FRAMES:]
            )
            clip_start += stride

        full_latents = torch.cat(latent_segments, dim=2)
        out_frames, out_masks, vae_s, post_s = _fast_vae_decode_streaming_gpu(
            pipeline.vae,
            full_latents,
            span_ref_np,
            span_bboxes,
            full_w,
            full_h,
            motion_drop_frames=MOTION_NUM_FRAMES + preroll,
            chunk_t=12,
            apply_post=apply_post,
        )
        return out_frames, out_masks, clip_times, vae_s, post_s

    # ---- ULTRA-FAST GPU-NATIVE PATH (Zero PIL, Direct GPU VAE Encode, FastDiT, Streaming VAE Decode) ----
    # Pre-extract HuBERT audio features ONCE per span
    with torch.no_grad():
        hubert_full = pipeline.hubert_processor.audio2feat(span_wav, use_cache=True)
        pipeline.scheduler.set_timesteps(2, denoising_strength=1.0, shift=1.0)
        timesteps = pipeline.scheduler.timesteps

        # Encode initial 5-frame motion video directly on GPU
        m_arr = np.stack(model_ref_np[:MOTION_NUM_FRAMES], axis=0)  # [5, 512, 512, 3]
        m_ten = (
            torch.from_numpy(m_arr)
            .to(device="cuda:0", dtype=torch.bfloat16)
            .permute(3, 0, 1, 2)
            .unsqueeze(0)
            / 127.5
            - 1.0
        )
        motion_latents = _fast_vae_encode_gpu(pipeline.vae, m_ten, chunk_frames=32)  # [1, 48, 2, 32, 32]
        del m_ten

        clip_start = 0
        for clip_idx in range(num_clips):
            torch.cuda.synchronize()
            tc0 = time.monotonic()
            audio_start = clip_start - MOTION_NUM_FRAMES

            # Direct numpy -> GPU BF16 tensor -> Fast GPU VAE encode (zero PIL, zero CPU roundtrip!)
            ref_arr = np.stack(model_ref_np[clip_start : clip_start + CLIP_NUM_FRAMES], axis=0)
            ref_ten = (
                torch.from_numpy(ref_arr)
                .to(device="cuda:0", dtype=torch.bfloat16)
                .permute(3, 0, 1, 2)
                .unsqueeze(0)
                / 127.5
                - 1.0
            )
            ref_latents = _fast_vae_encode_gpu(pipeline.vae, ref_ten, chunk_frames=32)  # [1, 48, 20, 32, 32]
            del ref_ten

            # Deterministic noise matching upstream TBDubPipeline
            noise = pipeline.generate_noise((1, 48, 20, 32, 32), seed=seed + clip_idx, rand_device="cpu")
            latents = noise.clone()
            latents[:, :, :MOTION_LATENT_NUM_FRAMES] = motion_latents

            audio_feats = (
                pipeline.hubert_processor.crop_overlap_audio_window(hubert_full, int(audio_start))
                .unsqueeze(0)
                .to(device="cuda:0", dtype=torch.bfloat16)
            )

            # 2-Step Distilled FlowMatch Denoising (cfg_merge=False)
            for step_i, ts in enumerate(timesteps):
                ts_gpu = ts.unsqueeze(0).to(device="cuda:0", dtype=torch.bfloat16)
                noise_pred = fast_model_fn(
                    pipeline.dit,
                    latents=latents,
                    timestep=ts_gpu,
                    ref_latents=ref_latents,
                    audio_feats=audio_feats,
                    use_motion_latents=True,
                    motion_latents_num_frames=MOTION_LATENT_NUM_FRAMES,
                )
                latents = pipeline.scheduler.step(noise_pred, timesteps[step_i], latents)
                latents[:, :, :MOTION_LATENT_NUM_FRAMES] = motion_latents

            latents = replace_latent_borders(
                latents,
                ref_latents,
                start_frame=MOTION_LATENT_NUM_FRAMES,
                border_width=1,
            )
            latents[:, :, :MOTION_LATENT_NUM_FRAMES] = motion_latents

            torch.cuda.synchronize()
            dt_c = time.monotonic() - tc0
            clip_times.append(round(dt_c, 3))
            if clip_idx == 0 or (clip_idx + 1) % 10 == 0 or (clip_idx + 1) == num_clips:
                print(f"  [modal_tbdub/{mode}] clip {clip_idx + 1}/{num_clips} in {dt_c:.2f}s", flush=True)

            motion_latents = latents[:, :, -MOTION_LATENT_NUM_FRAMES:].clone()
            latent_segments.append(latents if clip_idx == 0 else latents[:, :, MOTION_LATENT_NUM_FRAMES:])
            clip_start += stride

    full_latents = torch.cat(latent_segments, dim=2)
    # CRITICAL: chunk_t MUST stay <= 12 (48 frames @ 256x256x256 BF16 = 1.61 GB < 2 GiB INT32
    # cuDNN tensor stride limit). At chunk_t=16 (2.15 GB), cuDNN 9 drops out of TensorCore Conv3d
    # into a 40x slower 64-bit fallback kernel (37s/clip vs 0.916s/clip on H100)!
    out_frames, out_masks, vae_s, post_s = _fast_vae_decode_streaming_gpu(
        pipeline.vae,
        full_latents,
        span_ref_np,
        span_bboxes,
        full_w,
        full_h,
        motion_drop_frames=MOTION_NUM_FRAMES + preroll,
        chunk_t=12,
        apply_post=apply_post,
    )
    print(
        f"  [modal_tbdub/{mode}] Streaming Wan2.2_VAE decode ({int(full_latents.shape[2])} latents): "
        f"vae={vae_s:.2f}s, gpu_post={post_s:.2f}s",
        flush=True,
    )
    return out_frames, out_masks, clip_times, vae_s, post_s


def _encode_rgb_frames_mp4(
    comp_frames_rgb: list,
    out_path: Path,
    fps: int = 25,
    *,
    concat_safe: bool = False,
    prefer_nvenc: bool = True,
    crf: int = 17,
) -> tuple[str, float]:
    """Encode RGB24 frames to BT.709 MP4 using hardware `h264_nvenc` with `libx264` fallback.

    When `concat_safe=True`, enforces identical H.264 profile/level/GOP/timescale across slices
    so `ffmpeg -f concat -c copy` produces a 100% seamless, frame-exact MP4 in ~0.1s.
    """
    t0 = time.monotonic()
    h, w = comp_frames_rgb[0].shape[:2]
    bt709_args = [
        "-vf", "scale=out_color_matrix=bt709:out_range=tv",
        "-pix_fmt", "yuv420p",
        "-colorspace", "bt709",
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-color_range", "tv",
    ]
    concat_nvenc = ["-profile:v", "high", "-level", "4.1", "-g", str(fps), "-video_track_timescale", "12800"] if concat_safe else []
    concat_x264 = [
        "-profile:v", "high", "-level", "4.1", "-g", str(fps), "-keyint_min", str(fps),
        "-sc_threshold", "0", "-video_track_timescale", "12800",
    ] if concat_safe else []
    nvenc_cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
        "-i", "pipe:0",
        "-c:v", "h264_nvenc", "-preset", "p4", "-tune", "hq", "-rc", "vbr", "-cq", str(crf), "-b:v", "0",
        *concat_nvenc,
        *bt709_args,
        str(out_path),
    ]
    x264_cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
        "-i", "pipe:0",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
        *concat_x264,
        *bt709_args,
        str(out_path),
    ]
    encoders = (("h264_nvenc", nvenc_cmd), ("libx264", x264_cmd)) if prefer_nvenc else (("libx264", x264_cmd),)
    for encoder_name, cmd in encoders:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for fr in comp_frames_rgb:
                proc.stdin.write(fr.tobytes())
            proc.stdin.close()
        except BrokenPipeError:
            pass
        stderr_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        rc = proc.wait()
        if rc == 0 and out_path.exists() and out_path.stat().st_size > 1000:
            return encoder_name, time.monotonic() - t0
        if encoder_name == "h264_nvenc":
            print(f"[encode] h264_nvenc fallback (rc={rc}): {stderr_out.strip()[:200]}", flush=True)
    raise RuntimeError("Both h264_nvenc and libx264 encoding failed.")


def _load_tbdub_pipeline():
    """Load TBDub V1.1 2-step student BF16 weights 100% GPU-resident from Modal Volume (zero AutoWrapped overhead)."""
    import argparse
    import torch

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    # Disable cudnn.benchmark so variable-length Wan2.2 3D VAE tail chunks never stall 10-15s autotuning Conv3D!
    torch.backends.cudnn.benchmark = False

    models_dir = Path(MODELS_MOUNT) / "tbdub_student"
    hubert_dir = models_dir / "hubert-large-ll60k"
    sys.path.insert(0, "/opt/TBDub")
    from diffsynth.core import ModelConfig
    from diffsynth.models import tbdub_dit as _tbdub_dit_mod
    from diffsynth.pipelines.tbdub import TBDubPipeline

    # Ensure upstream bf16_eager uses exact BF16 SDPA (never INT8 SageAttn on 8-token audio cross-attn!)
    _tbdub_dit_mod.SAGE_ATTN_AVAILABLE = False

    t0 = time.monotonic()
    # offload_dtype=None disables DiffSynth AutoWrappedModule wrappers -> direct PyTorch C++ modules on GPU!
    vram_cfg = {
        "offload_dtype": None,
        "offload_device": None,
        "onload_dtype": torch.bfloat16,
        "onload_device": "cuda:0",
        "preparing_dtype": torch.bfloat16,
        "preparing_device": "cuda:0",
        "computation_dtype": torch.bfloat16,
        "computation_device": "cuda:0",
    }
    dummy_args = argparse.Namespace(audio_feat_window_size=0, num_frames=77)
    pipeline = TBDubPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cuda:0",
        model_configs=[
            ModelConfig(path=str(models_dir / "tbdub_student.safetensors"), **vram_cfg),
            ModelConfig(path=str(models_dir / "Wan2.2_VAE.pth"), **vram_cfg),
        ],
        args=dummy_args,
        hubert_ckpt_path=str(hubert_dir),
    )
    pipeline.dit.to(device="cuda:0", dtype=torch.bfloat16).eval()
    pipeline.vae.to(device="cuda:0", dtype=torch.bfloat16).eval()
    pipeline.hubert_processor.to(dtype=torch.float32)
    prompt_embedding = torch.load(
        str(models_dir / "null_prompt_emb.pt"), map_location="cuda:0", weights_only=True
    )
    return pipeline, prompt_embedding, time.monotonic() - t0


def _parse_mode_flags(mode: str) -> tuple[bool, bool, bool]:
    """Return (use_sage, use_fp8, use_compile) for a given engine mode string."""
    use_sage = "sage" in mode
    use_fp8 = "fp8" in mode
    use_compile = "compile" in mode
    return use_sage, use_fp8, use_compile


def _warmup_fast_dit_engine(pipeline, fast_model_fn) -> float:
    """Trigger torch.compile cache load + Wan2.2 3D VAE cuDNN Conv3D autotuning during prewarm."""
    import torch

    t0 = time.monotonic()
    with torch.no_grad():
        if fast_model_fn is not None:
            lat = torch.zeros((1, 48, 20, 32, 32), device="cuda:0", dtype=torch.bfloat16)
            ref = torch.zeros((1, 48, 20, 32, 32), device="cuda:0", dtype=torch.bfloat16)
            af = torch.zeros((1, 20, 8, 4096), device="cuda:0", dtype=torch.bfloat16)
            ts = torch.tensor([1000.0], device="cuda:0", dtype=torch.bfloat16)
            _ = fast_model_fn(
                pipeline.dit,
                latents=lat,
                timestep=ts,
                ref_latents=ref,
                audio_feats=af,
                use_motion_latents=True,
                motion_latents_num_frames=2,
            )
            del lat, ref, af, ts

        # Warm Wan2.2 3D VAE encoder (chunk=32) + decoder (chunk_t=12 <= 12 limit!) so
        # cuDNN Conv3D benchmark finishes during prewarm instead of adding ~12s to Wave 1!
        dummy_vid = torch.zeros((1, 3, 33, 512, 512), device="cuda:0", dtype=torch.bfloat16)
        _ = _fast_vae_encode_gpu(pipeline.vae, dummy_vid, chunk_frames=32)
        del dummy_vid

        m = pipeline.vae.model
        m.clear_cache()
        dummy_z = torch.zeros((1, m.z_dim, 13, 32, 32), device="cuda:0", dtype=torch.bfloat16)
        x = m.conv2(dummy_z)
        m._conv_idx = [0]
        _, m._feat_map, m._conv_idx = m.decoder(
            x[:, :, 0:1], feat_cache=m._feat_map, feat_idx=m._conv_idx, first_chunk=True
        )
        m._conv_idx = [0]
        _, m._feat_map, m._conv_idx = m.decoder(
            x[:, :, 1:13], feat_cache=m._feat_map, feat_idx=m._conv_idx, first_chunk=False
        )
        m.clear_cache()
        del dummy_z, x
        torch.cuda.synchronize()
    return round(time.monotonic() - t0, 2)


def _run_tbdub_slice_impl(
    video_slice_bytes: bytes,
    local_render_jobs: list[dict],
    audio_slice_bytes_map: dict[str, bytes],
    *,
    mode: str = "fast_fp8_sage_compile",
    gpu_key: str = "H100",
    seed: int = 42,
    already_25fps: bool = True,
    chunk_index: int = 0,
    stage_job_id: str | None = None,
    frame_range: tuple[int, int] | None = None,
    preloaded: tuple | None = None,
    local_v25_path: str | None = None,
    audio_offset_frames: int = 0,
) -> tuple[bytes, dict]:
    """Render ONE shot-aligned `[c0, c1)` slice (or full video when `K=1`) on a warm GPU container.

    Checks `local_v25_path` (instant local NVMe SSD hit on single-GPU H100!) before falling back
    to `/jobs/<stage_job_id>/source_25fps.mp4` on the Modal Volume or `video_slice_bytes`.
    """
    import cv2
    import numpy as np
    import torch

    t_total0 = time.monotonic()
    t_start_epoch = round(time.time(), 3)
    FPS = 25
    gpu_name = torch.cuda.get_device_name(0)

    if preloaded is not None:
        pipeline, prompt_embedding, fast_model_fn = preloaded[:3]
        load_s = 0.0
    else:
        pipeline, prompt_embedding, load_s = _load_tbdub_pipeline()
        use_sage, use_fp8, use_compile = _parse_mode_flags(mode)
        fast_model_fn = (
            None
            if mode == "bf16_eager"
            else _build_fast_dit_engine(
                pipeline, prompt_embedding, use_sage=use_sage, use_fp8=use_fp8, use_compile=use_compile
            )
        )

    with tempfile.TemporaryDirectory(prefix=f"modal_slice_{chunk_index}_") as tmp:
        work = Path(tmp)
        norm_s = 0.0
        t_dec0 = time.monotonic()
        frames_rgb: list[np.ndarray] = []

        if stage_job_id and frame_range is not None and not video_slice_bytes:
            staged_v25: Path | None = None
            if local_v25_path and Path(local_v25_path).exists():
                staged_v25 = Path(local_v25_path)
            else:
                jobs_vol.reload()
                staged_v25 = Path(JOBS_MOUNT) / stage_job_id / "source_25fps.mp4"
            c0, c1 = int(frame_range[0]), int(frame_range[1])
            cap = cv2.VideoCapture(str(staged_v25))
            if c0 > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, c0)
            for _ in range(max(0, c1 - c0)):
                ok, bgr = cap.read()
                if not ok:
                    break
                frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            cap.release()
        else:
            in_mp4 = work / "slice_in.mp4"
            in_mp4.write_bytes(video_slice_bytes)
            if already_25fps:
                video_25fps = in_mp4
            else:
                t_norm0 = time.monotonic()
                video_25fps = work / "slice_25fps.mp4"
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                        "-i", str(in_mp4), "-an",
                        "-vf", f"fps={FPS},scale=out_color_matrix=bt709:out_range=tv",
                        "-c:v", "libx264", "-crf", "15", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                        str(video_25fps),
                    ],
                    check=True,
                )
                norm_s = time.monotonic() - t_norm0
            cap = cv2.VideoCapture(str(video_25fps))
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            cap.release()

        decode_s = time.monotonic() - t_dec0
        total_frames = len(frames_rgb)
        if total_frames == 0:
            raise RuntimeError(f"Chunk {chunk_index}: decoded 0 frames")

        audio_paths: dict[str, str] = {}
        for key, b in audio_slice_bytes_map.items():
            # Accept compact Opus/Ogg, AAC/M4A, FLAC, or WAV audio slices transparently!
            if len(b) >= 4 and b[:4] == b"OggS":
                ap = work / f"{key}.ogg"
            elif len(b) >= 4 and b[:4] == b"fLaC":
                ap = work / f"{key}.flac"
            elif len(b) >= 8 and b[4:8] == b"ftyp":
                ap = work / f"{key}.m4a"
            else:
                ap = work / key
            ap.write_bytes(b)
            audio_paths[key] = str(ap)

        comp_frames_rgb = [fr.copy() for fr in frames_rgb]
        clip_times: list[float] = []
        vae_total_s = 0.0
        post_total_s = 0.0
        spans_rendered = 0

        for si, rj in enumerate(local_render_jobs):
            f0 = max(0, min(total_frames, int(rj["f0"])))
            f1 = max(f0, min(total_frames, int(rj["f1"])))
            span_bboxes = rj["bboxes"][: max(0, f1 - f0)]
            if f1 - f0 < 2 or len(span_bboxes) < (f1 - f0):
                continue
            fade_start, fade_end = bool(rj.get("fade_start", False)), bool(rj.get("fade_end", False))
            audio_wav = audio_paths[rj["audio_key"]]
            span_wav = str(work / f"span_{si}.wav")
            preroll_f, wav_start_s, wav_dur_s = _compute_span_preroll(
                f0, f1, max_preroll=5, audio_offset_frames=audio_offset_frames, fps=float(FPS)
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", audio_wav,
                    "-ss", f"{wav_start_s:.4f}",
                    "-t", f"{wav_dur_s:.4f}",
                    "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                    span_wav,
                ],
                check=True,
            )
            blended, masks, ctimes, vs, ps = _run_fast_tbdub_span(
                pipeline,
                fast_model_fn,
                prompt_embedding,
                frames_rgb[f0:f1],
                span_bboxes,
                span_wav,
                mode=mode,
                seed=seed,
                preroll_frames=preroll_f,
            )
            clip_times.extend(ctimes)
            vae_total_s += vs
            post_total_s += ps

            fade_n = 6
            span_len = f1 - f0
            for k in range(span_len):
                alpha = 1.0
                if fade_start and k < fade_n:
                    alpha = min(alpha, 0.5 * (1.0 - math.cos(math.pi * (k + 1) / (fade_n + 1))))
                if fade_end and (span_len - 1 - k) < fade_n:
                    d_end = span_len - 1 - k
                    alpha = min(alpha, 0.5 * (1.0 - math.cos(math.pi * (d_end + 1) / (fade_n + 1))))
                _paste_virtual_padded(
                    comp_frames_rgb[f0 + k],
                    blended[k],
                    span_bboxes[k],
                    alpha=alpha,
                    mask_u8=masks[k] if masks is not None else None,
                )
            spans_rendered += 1

        raw_out = work / f"slice_{chunk_index:02d}.mp4"
        # Use uniform libx264 when concat_safe=True so heterogeneous GPU slices (B200 + H100 + RTX6000)
        # share bit-identical H.264 SPS/PPS headers for seamless `-f concat -c copy`!
        enc_name, enc_s = _encode_rgb_frames_mp4(
            comp_frames_rgb,
            raw_out,
            fps=FPS,
            concat_safe=True,
            prefer_nvenc=False,
            crf=18,
        )
        out_bytes = raw_out.read_bytes()

    total_s = time.monotonic() - t_total0
    rate_s = _container_rate_per_s(gpu_key, cpu_cores=8.0, mem_gib=32.0)
    steady = clip_times[1:] if len(clip_times) > 1 else clip_times
    avg_clip_s = sum(steady) / max(1, len(steady)) if steady else 0.0
    stats = {
        "chunk_index": chunk_index,
        "task_id": os.environ.get("MODAL_TASK_ID", ""),
        "start_epoch": t_start_epoch,
        "gpu_key": gpu_key,
        "gpu_name": gpu_name,
        "mode": mode,
        "encoder": enc_name,
        "frames": total_frames,
        "spans_rendered": spans_rendered,
        "num_clips": len(clip_times),
        "load_s": round(load_s, 2),
        "norm_s": round(norm_s, 2),
        "decode_s": round(decode_s, 2),
        "first_clip_s": round(clip_times[0], 3) if clip_times else 0.0,
        "steady_dit_s_per_clip": round(avg_clip_s, 3),
        "vae_total_s": round(vae_total_s, 3),
        "post_total_s": round(post_total_s, 2),
        "encode_s": round(enc_s, 2),
        "wall_total_s": round(total_s, 2),
        "actual_run_usd": round(total_s * rate_s, 5),
    }
    print(
        f"[slice:{chunk_index}/{gpu_key}/{mode}] {total_frames}f, {spans_rendered} spans, {len(clip_times)} clips "
        f"in {total_s:.2f}s (1st={stats['first_clip_s']}s, dit={stats['steady_dit_s_per_clip']}s, "
        f"vae={stats['vae_total_s']}s, post={stats['post_total_s']}s, enc={stats['encode_s']}s, ${stats['actual_run_usd']:.4f})",
        flush=True,
    )
    return out_bytes, stats


# ==============================================================================
# PURE-PYTHON TRACKING & CLEANUP HELPERS (Shared by Unified DubSyncWorker & Colab)
# ==============================================================================
def extract_raw_tracks_cpu(
    video_bytes: bytes,
    det_max_width: int = 640,
    frame_stride: int = 3,
    score_thresh: float = 0.45,
    already_25fps: bool = False,
    stage_job_id: str | None = None,
    local_stage_dir: Path | None = None,
    stage_to_volume: bool = True,
) -> dict:
    """Zero-RAM streaming YuNet (MIT) + SFace (Apache-2.0) tracker + 25fps BT.709 normalization.

    Runs locally inside `DubSyncWorker` (using its 8 CPU cores in parallel with GPU Stems!)
    or inside `deploy/colab_dev_worker.py` on Colab Pro.
    """
    import shutil as _sh

    t0 = time.monotonic()
    FPS = 25
    models_dir = Path(MODELS_MOUNT) / "tbdub_student"
    yunet_path, sface_path = _ensure_yunet_sface_weights(models_dir)

    with tempfile.TemporaryDirectory(prefix="dubsync_raw_track_") as tmp:
        work = Path(tmp)
        if local_stage_dir is not None and stage_job_id:
            job_dir = local_stage_dir / stage_job_id
            job_dir.mkdir(parents=True, exist_ok=True)
            in_mp4 = job_dir / "source.mp4"
            if video_bytes:
                in_mp4.write_bytes(video_bytes)
            video_25fps = job_dir / "source_25fps.mp4"
        elif stage_job_id and stage_to_volume:
            jobs_vol.reload()
            stage_dir = Path(JOBS_MOUNT) / stage_job_id
            stage_dir.mkdir(parents=True, exist_ok=True)
            in_mp4 = stage_dir / "source.mp4"
            if video_bytes:
                in_mp4.write_bytes(video_bytes)
            video_25fps = stage_dir / "source_25fps.mp4"
        else:
            in_mp4 = work / "source.mp4"
            in_mp4.write_bytes(video_bytes)
            video_25fps = work / "source_25fps.mp4"

        t_norm0 = time.monotonic()
        if already_25fps:
            if in_mp4 != video_25fps:
                _sh.copy2(in_mp4, video_25fps)
            norm_s = 0.0
        else:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(in_mp4), "-an",
                    "-vf", f"fps={FPS},scale=out_color_matrix=bt709:out_range=tv",
                    "-c:v", "libx264", "-crf", "17", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-g", str(FPS), "-keyint_min", str(FPS), "-sc_threshold", "0",
                    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                    str(video_25fps),
                ],
                check=True,
            )
            norm_s = time.monotonic() - t_norm0

        t_commit0 = time.monotonic()
        if stage_job_id and stage_to_volume:
            vol_dir = Path(JOBS_MOUNT) / stage_job_id
            vol_v25 = vol_dir / "source_25fps.mp4"
            if vol_v25 != video_25fps:
                vol_dir.mkdir(parents=True, exist_ok=True)
                _sh.copy2(video_25fps, vol_v25)
            jobs_vol.commit()
        commit_s = time.monotonic() - t_commit0

        raw_tracks = _extract_raw_tracks_fast(
            str(video_25fps),
            yunet_path,
            sface_path,
            det_max_width=det_max_width,
            frame_stride=frame_stride,
            score_thresh=score_thresh,
            fps=float(FPS),
        )

    wall_s = round(time.monotonic() - t0, 2)
    raw_tracks["stats"]["norm_s"] = round(norm_s, 2)
    raw_tracks["stats"]["commit_s"] = round(commit_s, 2)
    raw_tracks["stats"]["wall_s"] = wall_s
    raw_tracks["stats"]["cpu_usd"] = 0.0
    print(
        f"[raw_track] {raw_tracks['total_frames']}f tracked in {wall_s:.2f}s "
        f"(norm={norm_s:.2f}s, commit={commit_s:.2f}s, scan={raw_tracks['stats']['scan_s']}s, "
        f"sface_kf={raw_tracks['stats']['sface_kf_s']}s, shots={len(raw_tracks['shots'])}, "
        f"cuts={raw_tracks['stats']['scene_cuts']})",
        flush=True,
    )
    return raw_tracks


def cleanup_staged_job_cpu(stage_job_id: str, local_stage_dir: Path | None = None) -> bool:
    """Remove temporary staged job files from local NVMe cache and `/jobs` Modal Volume."""
    import shutil as _sh

    if not stage_job_id or "/" in stage_job_id or ".." in stage_job_id:
        return False
    removed = False
    if local_stage_dir is not None:
        loc = local_stage_dir / stage_job_id
        if loc.exists():
            _sh.rmtree(loc, ignore_errors=True)
            removed = True
    try:
        jobs_vol.reload()
        target = Path(JOBS_MOUNT) / stage_job_id
        if target.exists():
            _sh.rmtree(target, ignore_errors=True)
            jobs_vol.commit()
            removed = True
    except Exception:
        pass
    return removed


# ==============================================================================
# UNIFIED SINGLE-H100 MODAL WORKER (Stems + Tracking + TBDub Lip-Sync in 1 Class)
# ==============================================================================
@app.cls(
    image=gpu_image,
    volumes=SHARED_VOLUMES,
    gpu="H100",
    cpu=8.0,
    memory=32768,
    timeout=3600,
    scaledown_window=75,
)
class DubSyncWorker:
    """Single unified H100 worker holding BS-RoFormer Stems (~3 GB) + TBDub V1.1 (~30 GB) together.

    Replaces the legacy 6-class multi-GPU pool with one clean, self-contained H100 container:
      - `prepare_media_and_stems`: runs Stage 1 GPU Stems + CPU 25fps normalize & YuNet/SFace tracking
        concurrently inside the same container and caches `source_25fps.mp4` on local NVMe SSD.
      - `run_lipsync_slice`: renders the full video (K=1) or a shot-aligned slice (K>1) directly from
        the local NVMe cache using `fast_fp8_sage_compile` (53.35 dB PSNR) with 5-frame camera-cut pre-roll.
    """

    @modal.enter()
    def startup(self):
        t0 = time.monotonic()
        self._base_tmp = Path(tempfile.mkdtemp(prefix="dubsync_h100_"))
        self._local_jobs_dir = self._base_tmp / "jobs"
        self._local_jobs_dir.mkdir(parents=True, exist_ok=True)
        self._recent_job_ids: list[str] = []

        self.sep1, self.sep2 = _build_stems_separators(
            "H100", str(self._base_tmp / "stems_p1"), str(self._base_tmp / "stems_p2")
        )
        self.pipeline, self.prompt_embedding, self.load_s = _load_tbdub_pipeline()
        self._active_mode: str | None = None
        self._fast_model_fn = None
        print(
            f"[DubSyncWorker/H100] Loaded Stems + TBDub V1.1 in {time.monotonic() - t0:.2f}s "
            f"(80 GB VRAM, single unified class)",
            flush=True,
        )

    def _ensure_mode(self, mode: str) -> None:
        if self._active_mode != mode:
            use_sage, use_fp8, use_compile = _parse_mode_flags(mode)
            self._fast_model_fn = (
                None
                if mode == "bf16_eager"
                else _build_fast_dit_engine(
                    self.pipeline,
                    self.prompt_embedding,
                    use_sage=use_sage,
                    use_fp8=use_fp8,
                    use_compile=use_compile,
                )
            )
            self._active_mode = mode

    def _prune_local_jobs(self, keep: int = 3) -> None:
        import shutil as _sh

        while len(self._recent_job_ids) > keep:
            old_id = self._recent_job_ids.pop(0)
            _sh.rmtree(self._local_jobs_dir / old_id, ignore_errors=True)

    @modal.method()
    def warmup(self, mode: str = "fast_fp8_sage_compile", hold_s: float = 0.0) -> dict:
        self._ensure_mode(mode)
        ws = _warmup_fast_dit_engine(self.pipeline, self._fast_model_fn)
        if hold_s > 0.0:
            time.sleep(min(15.0, float(hold_s)))
        return {"gpu": "H100", "mode": mode, "warmup_s": ws, "task_id": os.environ.get("MODAL_TASK_ID", "")}

    @modal.method()
    def run_stems(
        self,
        source_audio_bytes: bytes = b"",
        stage_job_id: str | None = None,
        return_flac_bg_only: bool = True,
    ) -> tuple[bytes, bytes, dict]:
        return _run_stems_impl(
            source_audio_bytes,
            "H100",
            preloaded_seps=(self.sep1, self.sep2),
            stage_job_id=stage_job_id,
            return_flac_bg_only=return_flac_bg_only,
        )

    @modal.method()
    def prepare_media_and_stems(
        self,
        video_bytes: bytes,
        *,
        det_max_width: int = 640,
        frame_stride: int = 3,
        score_thresh: float = 0.45,
        already_25fps: bool = False,
        stage_job_id: str | None = None,
        stage_to_volume: bool = True,
    ) -> tuple[bytes, dict, dict]:
        """Run GPU Stage 1 Stems + CPU 25fps normalize & YuNet/SFace tracking concurrently in 1 RPC."""
        import concurrent.futures

        t0 = time.monotonic()
        if stage_job_id:
            if stage_job_id not in self._recent_job_ids:
                self._recent_job_ids.append(stage_job_id)
            self._prune_local_jobs(keep=3)

        def _do_stems() -> tuple[bytes, dict]:
            _, bg_flac, st_stats = _run_stems_impl(
                video_bytes,
                "H100",
                preloaded_seps=(self.sep1, self.sep2),
                return_flac_bg_only=True,
            )
            return bg_flac, st_stats

        def _do_track() -> dict:
            return extract_raw_tracks_cpu(
                video_bytes,
                det_max_width=det_max_width,
                frame_stride=frame_stride,
                score_thresh=score_thresh,
                already_25fps=already_25fps,
                stage_job_id=stage_job_id,
                local_stage_dir=self._local_jobs_dir,
                stage_to_volume=stage_to_volume,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f_stems = pool.submit(_do_stems)
            f_track = pool.submit(_do_track)
            bg_flac, stems_stats = f_stems.result()
            raw_tracks = f_track.result()

        wall_s = round(time.monotonic() - t0, 2)
        rate_s = _container_rate_per_s("H100", cpu_cores=8.0, mem_gib=32.0)
        stems_stats["combined_prepare_s"] = wall_s
        stems_stats["usd"] = round(wall_s * rate_s, 5)
        stems_stats["task_id"] = os.environ.get("MODAL_TASK_ID", "")
        return bg_flac, stems_stats, raw_tracks

    @modal.method()
    def run_lipsync_slice(
        self,
        video_slice_bytes: bytes,
        local_render_jobs: list[dict],
        audio_slice_bytes_map: dict[str, bytes],
        mode: str = "fast_fp8_sage_compile",
        already_25fps: bool = True,
        chunk_index: int = 0,
        stage_job_id: str | None = None,
        frame_range: tuple[int, int] | None = None,
        audio_offset_frames: int = 0,
    ) -> tuple[bytes, dict]:
        self._ensure_mode(mode)
        local_v25 = (
            str(self._local_jobs_dir / stage_job_id / "source_25fps.mp4")
            if stage_job_id
            else None
        )
        return _run_tbdub_slice_impl(
            video_slice_bytes,
            local_render_jobs,
            audio_slice_bytes_map,
            mode=mode,
            gpu_key="H100",
            already_25fps=already_25fps,
            chunk_index=chunk_index,
            stage_job_id=stage_job_id,
            frame_range=frame_range,
            preloaded=(self.pipeline, self.prompt_embedding, self._fast_model_fn),
            local_v25_path=local_v25,
            audio_offset_frames=audio_offset_frames,
        )

    @modal.method()
    def cleanup_job(self, stage_job_id: str) -> bool:
        return cleanup_staged_job_cpu(stage_job_id, local_stage_dir=self._local_jobs_dir)
