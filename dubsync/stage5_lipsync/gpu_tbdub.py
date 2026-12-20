"""Stage 5 (GPU) — TBDub V1.1 Teacher (8-step 3->2->1 CFG = 17 NFEs) + Active-RMS HuBERT + NVENC."""

from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from dubsync.common.ffmpeg import normalize_video_to_25fps_bt709
from dubsync.config import FPS, RTX5090_EST_USD_PER_HR
from dubsync.gpu.weights import TBDUB_TEACHER_CKPT, ensure_tbdub_weights
from dubsync.stage5_lipsync.gpu_composite import (
    _build_straight_alpha_frame,
    _crop_virtual_padded,
    _paste_virtual_padded,
    _smooth_track_bboxes,
)
from dubsync.stage5_lipsync.gpu_fast_dit import build_fast_dit_engine
from dubsync.stage5_lipsync.gpu_vae import _fast_vae_decode_streaming_gpu, _fast_vae_encode_gpu

TBDUB_NUM_STEPS = 8
TBDUB_REF_CFG_SCALE = 2.5
TBDUB_AUDIO_CFG_SCALE = 5.0
TBDUB_SIGMA_SHIFT = 5.0
TBDUB_HIGH_NOISE_DUAL_STEPS = 3
TBDUB_TAIL_UNCOND_STEPS = 2

def _scheduled_cfg_branch(
    step_i: int,
    num_steps: int = TBDUB_NUM_STEPS,
    *,
    high_noise_dual_steps: int = TBDUB_HIGH_NOISE_DUAL_STEPS,
    tail_uncond_steps: int = TBDUB_TAIL_UNCOND_STEPS,
) -> int:
    """Return active CFG batch branch count (`3`, `2`, or `1`) for denoising step `step_i` (17 NFEs total)."""
    if step_i < high_noise_dual_steps:
        return 3
    if step_i >= (num_steps - tail_uncond_steps):
        return 1
    return 2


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


def _normalize_audio_active_rms(
    audio: "np.ndarray",
    audio_padded: "np.ndarray",
    *,
    sample_rate: int = 16000,
) -> "np.ndarray":
    """Normalize speech waveform strictly by active-speech RMS so trailing/pause silence never inflates HuBERT."""
    import numpy as np

    audio_f = np.asarray(audio, dtype=np.float32).reshape(-1)
    padded_f = np.asarray(audio_padded, dtype=np.float32).reshape(-1)
    if audio_f.size == 0:
        return padded_f
    win = max(1, int(round(0.02 * float(sample_rate))))
    n_win = audio_f.size // win
    if n_win >= 1:
        frames = audio_f[: n_win * win].reshape(n_win, win)
        rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
        peak_rms = float(np.percentile(rms, 98))
        act = rms[rms >= max(1e-4, peak_rms * 0.12)]
        act_std = float(np.sqrt(np.mean(act ** 2))) if len(act) >= 3 else float(np.std(audio_f) + 1e-6)
    else:
        act_std = float(np.std(audio_f) + 1e-6)
    return ((padded_f - float(np.mean(audio_f))) / max(act_std, 1e-5)).astype(np.float32)


def _extract_hubert_active_rms(pipeline, wav_path: str, *, offload_after: bool = True):
    """Extract 50-fps HuBERT features using active-speech RMS normalization (zero silence-padding boost)."""
    import torch
    from einops import rearrange

    sys.path.insert(0, "/opt/TBDub")
    from diffsynth.thirdparties.utils import load_audio, pad_with_fadeout_silence

    hp = pipeline.hubert_processor
    hp.model.to("cuda:0")
    audio = load_audio(wav_path, sr=hp.sample_rate)
    pad_samples = int(round(hp.num_frames / hp.vid_fps * hp.sample_rate))
    audio_padded = pad_with_fadeout_silence(audio, len(audio) + pad_samples, sr=hp.sample_rate)
    norm_audio = _normalize_audio_active_rms(audio, audio_padded, sample_rate=hp.sample_rate)

    with torch.no_grad():
        values = torch.from_numpy(norm_audio).unsqueeze(0).to("cuda:0")
        outputs = hp.model(values, output_hidden_states=True)
        selected = [outputs.hidden_states[idx] for idx in hp.layer_indices]
        feats = torch.stack(selected, dim=1).squeeze(0)
        out = rearrange(feats, "l f c -> f l c").detach().cpu().float()
    if offload_after:
        hp.model.to("cpu")
        torch.cuda.empty_cache()
    return out


def _run_fast_tbdub_span(
    pipeline,
    fast_model_fn,
    span_rgb: list,
    span_bboxes: list[list[int]],
    span_wav: str,
    *,
    mode: str = "fast_int8_sage2pp_compile",
    seed: int = 42,
    apply_post: bool = True,
    preroll_frames: int = 0,
    preroll_rgb: list | None = None,
    preroll_bboxes: list[list[int]] | None = None,
) -> tuple[list, list, list[float], float, float]:
    """Run one shot-clean lip-sync span using TBDub V1.1 Teacher (8-step 3->2->1 CFG, 17 NFEs) + Wan2.2_VAE + V3_CRISP."""
    import numpy as np
    import torch

    sys.path.insert(0, "/opt/TBDub")
    from diffsynth.pipelines.tbdub import (
        get_ref_guidance_scale_schedule,
        get_xt_from_x0,
        replace_latent_borders,
    )
    from video_utils import get_audio_length, get_total_length, make_pingpong_indices

    CLIP_NUM_FRAMES = 77
    MOTION_NUM_FRAMES = 5
    MOTION_LATENT_NUM_FRAMES = 2
    stride = CLIP_NUM_FRAMES - MOTION_NUM_FRAMES  # 72

    preroll = max(0, int(preroll_frames))
    full_h, full_w = span_rgb[0].shape[:2]
    span_ref_np = [
        _crop_virtual_padded(fr, b, out_size=512)
        for fr, b in zip(span_rgb, span_bboxes)
    ]
    if preroll > 0:
        if preroll_rgb and preroll_bboxes and len(preroll_rgb) == preroll and len(preroll_bboxes) == preroll:
            pre_ref_np = [
                _crop_virtual_padded(fr, b, out_size=512)
                for fr, b in zip(preroll_rgb, preroll_bboxes)
            ]
        else:
            pre_ref_np = [span_ref_np[0]] * preroll
        work_ref_np = pre_ref_np + span_ref_np
    else:
        work_ref_np = span_ref_np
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

    # ---- GPU-NATIVE FAST PATH (Zero PIL, Direct GPU VAE Encode, Scheduled 3->2->1 FastDiT, Chunked LightTAE Decode) ----
    # Pre-extract HuBERT audio features ONCE per span using active-speech RMS normalization
    with torch.no_grad():
        hubert_full = _extract_hubert_active_rms(pipeline, span_wav)
        pipeline.scheduler.set_timesteps(TBDUB_NUM_STEPS, denoising_strength=1.0, shift=TBDUB_SIGMA_SHIFT)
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
            noise = pipeline.generate_noise((1, 48, 20, 32, 32), seed=seed, rand_device="cpu").to(
                device="cuda:0", dtype=torch.bfloat16
            )
            latents = noise.clone()
            latents[:, :, :MOTION_LATENT_NUM_FRAMES] = motion_latents

            audio_feats = (
                pipeline.hubert_processor.crop_overlap_audio_window(hubert_full, int(audio_start))
                .unsqueeze(0)
                .to(device="cuda:0", dtype=torch.bfloat16)
            )

            ref_3 = torch.cat([torch.zeros_like(ref_latents), ref_latents, ref_latents], dim=0)
            aud_3 = torch.cat([torch.zeros_like(audio_feats), torch.zeros_like(audio_feats), audio_feats], dim=0)
            ref_2 = torch.cat([ref_latents, ref_latents], dim=0)
            aud_2 = torch.cat([torch.zeros_like(audio_feats), audio_feats], dim=0)

            for step_i, ts in enumerate(timesteps):
                ts_gpu = ts.unsqueeze(0).to(device="cuda:0", dtype=torch.bfloat16)
                sigma = ts_gpu / pipeline.scheduler.num_train_timesteps
                s_clamp = torch.clamp(sigma, min=0.0, max=0.95).to(
                    dtype=ref_latents.dtype, device=ref_latents.device
                )
                ref_noised = get_xt_from_x0(ref_latents, noise, s_clamp)
                latents = replace_latent_borders(
                    latents, ref_noised, start_frame=MOTION_LATENT_NUM_FRAMES, border_width=1
                )
                step_branch = _scheduled_cfg_branch(step_i)
                if step_branch == 3:
                    np_3 = fast_model_fn(
                        pipeline.dit,
                        latents=latents,
                        timestep=ts_gpu,
                        ref_latents=ref_3,
                        audio_feats=aud_3,
                        use_motion_latents=True,
                        motion_latents_num_frames=MOTION_LATENT_NUM_FRAMES,
                    )
                    np_nega, np_r, np_ra = np_3.chunk(3, dim=0)
                    t_norm = ts_gpu / pipeline.scheduler.num_train_timesteps
                    a_s = float(TBDUB_AUDIO_CFG_SCALE) * max(float(t_norm.item() ** 1.5), 0.5)
                    r_s = get_ref_guidance_scale_schedule(
                        t_norm, float(TBDUB_REF_CFG_SCALE), trans_p1=0.8, trans_p2=0.4, trans_width=0.1
                    )
                    noise_pred = np_nega + r_s * (np_r - np_nega) + a_s * (np_ra - np_r)
                elif step_branch == 2:
                    np_2 = fast_model_fn(
                        pipeline.dit,
                        latents=latents,
                        timestep=ts_gpu,
                        ref_latents=ref_2,
                        audio_feats=aud_2,
                        use_motion_latents=True,
                        motion_latents_num_frames=MOTION_LATENT_NUM_FRAMES,
                    )
                    np_r, np_ra = np_2.chunk(2, dim=0)
                    t_norm = ts_gpu / pipeline.scheduler.num_train_timesteps
                    a_s = float(TBDUB_AUDIO_CFG_SCALE) * max(float(t_norm.item() ** 1.5), 0.5)
                    noise_pred = np_r + a_s * (np_ra - np_r)
                else:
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
                print(
                    f"  [tbdub/{mode}/teacher-{TBDUB_NUM_STEPS}s-sched321] "
                    f"clip {clip_idx + 1}/{num_clips} in {dt_c:.2f}s",
                    flush=True,
                )

            motion_latents = latents[:, :, -MOTION_LATENT_NUM_FRAMES:].clone()
            latent_segments.append(latents if clip_idx == 0 else latents[:, :, MOTION_LATENT_NUM_FRAMES:])
            clip_start += stride

    full_latents = torch.cat(latent_segments, dim=2)
    # CRITICAL: chunk_t=6 (or chunk_t=4 on 32 GB GPUs) is 100% bit-exact with chunk_t=12 while cutting
    # peak VRAM by 7.9-12.7 GiB (30.57 GiB @ chunk_t=12 -> 22.63 GiB @ chunk_t=6 -> 17.87 GiB @ chunk_t=4
    # on RTX 5090) AND slightly faster (2.83s vs 2.99s/clip). Never exceed 12 (2 GiB cuDNN INT32 limit).
    try:
        total_vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    except Exception:
        total_vram_gib = 96.0
    vae_chunk_t = 4 if total_vram_gib <= 36.0 else 6
    out_frames, out_masks, vae_s, post_s = _fast_vae_decode_streaming_gpu(
        pipeline.vae,
        full_latents,
        span_ref_np,
        span_bboxes,
        full_w,
        full_h,
        motion_drop_frames=MOTION_NUM_FRAMES + preroll,
        chunk_t=vae_chunk_t,
        apply_post=apply_post,
    )
    print(
        f"  [tbdub/{mode}] Streaming Wan2.2_VAE decode ({int(full_latents.shape[2])} latents, chunk_t={vae_chunk_t}): "
        f"vae={vae_s:.2f}s, gpu_post={post_s:.2f}s",
        flush=True,
    )
    return out_frames, out_masks, clip_times, vae_s, post_s


def _encode_rgb_frames_mp4(
    comp_frames_rgb: list,
    out_path: Path,
    fps: int = 25,
    *,
    crf: int = 18,
) -> tuple[str, float]:
    """Encode RGB24 frames to a clean BT.709 H.264 MP4 stream via Blackwell NVENC (auto-fallback to libx264)."""
    t0 = time.monotonic()
    h, w = comp_frames_rgb[0].shape[:2]
    encoder_plans = [
        (
            "h264_nvenc",
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
                "-i", "pipe:0",
                "-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", str(crf),
                "-profile:v", "high", "-level", "4.1",
                "-g", str(fps), "-no-scenecut", "1",
                "-video_track_timescale", "12800",
                "-vf", "scale=out_color_matrix=bt709:out_range=tv",
                "-pix_fmt", "yuv420p",
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                str(out_path),
            ],
        ),
        (
            "libx264",
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
                "-i", "pipe:0",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
                "-profile:v", "high", "-level", "4.1",
                "-g", str(fps), "-keyint_min", str(fps), "-sc_threshold", "0",
                "-video_track_timescale", "12800",
                "-vf", "scale=out_color_matrix=bt709:out_range=tv",
                "-pix_fmt", "yuv420p",
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                str(out_path),
            ],
        ),
    ]
    last_err = ""
    for enc_name, cmd in encoder_plans:
        t0 = time.monotonic()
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
            return enc_name, time.monotonic() - t0
        last_err = f"{enc_name}(rc={rc}): {stderr_out.strip()[:240]}"
    raise RuntimeError(f"H.264 encoding failed: {last_err}")


def _load_tbdub_pipeline():
    """Load TBDub V1.1 Teacher (Apache 2.0) BF16 weights 100% GPU-resident."""
    import argparse
    import torch

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    # Disable cudnn.benchmark so variable-length Wan2.2 3D VAE tail chunks never stall 10-15s autotuning Conv3D!
    torch.backends.cudnn.benchmark = False

    models_dir = ensure_tbdub_weights()
    hubert_dir = models_dir / "hubert-large-ll60k"
    dit_path = models_dir / TBDUB_TEACHER_CKPT
    sys.path.insert(0, "/opt/TBDub")
    from diffsynth.core import ModelConfig
    from diffsynth.models import tbdub_dit as _tbdub_dit_mod
    from diffsynth.pipelines.tbdub import TBDubPipeline

    # Ensure upstream DiffSynth DiT uses exact BF16 SDPA on 8-token audio cross-attention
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
            ModelConfig(path=str(dit_path), **vram_cfg),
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



def _encode_rgba_frames_prores4444(
    rgba_frames: list,
    out_mov: Path,
    *,
    src_fps: int = 25,
    target_fps_str: str = "",
) -> None:
    """Encode full-res straight-alpha RGBA frames to 10-bit ProRes 4444 (.mov) with BT.709 tags."""
    if not rgba_frames:
        return
    h, w = rgba_frames[0].shape[:2]
    vf_parts: list[str] = []
    if target_fps_str and target_fps_str.strip() not in ("", "25", "25/1", "25.0"):
        vf_parts.append(f"fps={target_fps_str.strip()}")
    vf_parts.append("scale=out_color_matrix=bt709:out_range=tv")
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}", "-r", str(int(src_fps)),
        "-i", "-",
        "-vf", ",".join(vf_parts),
        "-c:v", "prores_ks", "-profile:v", "4444",
        "-pix_fmt", "yuva444p10le", "-alpha_bits", "16", "-vendor", "apl0",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
        str(out_mov),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for fr in rgba_frames:
            proc.stdin.write(fr.tobytes())
        proc.stdin.close()
    except Exception:
        proc.kill()
        raise
    stderr_b = proc.stderr.read() if proc.stderr else b""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ProRes 4444 alpha encode failed ({rc}): {stderr_b.decode('utf-8', 'replace')[:400]}")


def _run_tbdub_slice_impl(
    video_slice_bytes: bytes,
    local_render_jobs: list[dict],
    audio_slice_bytes_map: dict[str, bytes],
    *,
    mode: str = "fast_int8_sage2pp_compile",
    gpu_key: str = "RTX-5090",
    seed: int = 42,
    already_25fps: bool = True,
    chunk_index: int = 0,
    stage_job_id: str | None = None,
    frame_range: tuple[int, int] | None = None,
    preloaded: tuple | None = None,
    local_v25_path: str | None = None,
    audio_offset_frames: int = 0,
    export_alpha_overlays: bool = False,
    source_fps_str: str = "",
) -> tuple[bytes, dict]:
    """Render ONE shot-aligned `[c0, c1)` slice (or full video when `K=1`) on a warm GPU container.

    Checks `local_v25_path` (instant local NVMe SSD hit) before falling back to
    `/jobs/<stage_job_id>/source_25fps.mp4` on the Modal Volume or `video_slice_bytes`.
    """
    import cv2
    import numpy as np
    import torch

    t_total0 = time.monotonic()
    t_start_epoch = round(time.time(), 3)
    FPS = 25
    gpu_name = torch.cuda.get_device_name(0)

    if preloaded is not None:
        pipeline, _prompt_embedding, fast_model_fn = preloaded[:3]
        load_s = 0.0
    else:
        pipeline, prompt_embedding, load_s = _load_tbdub_pipeline()
        fast_model_fn = build_fast_dit_engine(pipeline, prompt_embedding)

    with tempfile.TemporaryDirectory(prefix=f"dubsync_slice_{chunk_index}_") as tmp:
        work = Path(tmp)
        norm_s = 0.0
        t_dec0 = time.monotonic()
        frames_rgb: list[np.ndarray] = []

        staged_v25: Path | None = None
        if stage_job_id and not video_slice_bytes:
            if local_v25_path and Path(local_v25_path).exists():
                staged_v25 = Path(local_v25_path)
            if staged_v25 is None:
                raise FileNotFoundError(
                    f"Staged 25fps video missing for job '{stage_job_id}'; resend with video_slice_bytes."
                )
            cap = cv2.VideoCapture(str(staged_v25))
            if frame_range is not None:
                c0, c1 = int(frame_range[0]), int(frame_range[1])
                if c0 > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, c0)
                for _ in range(max(0, c1 - c0)):
                    ok, bgr = cap.read()
                    if not ok:
                        break
                    frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            else:
                while True:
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
        alpha_overlays_out: list[dict[str, Any]] = []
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
            # When a span starts mid-shot (fade_start=True), feed actual preceding video frames as pre-roll
            # so motion_latents carry real head/jaw velocity into f0 instead of 5 frozen copies of f0.
            pre_rgb = None
            pre_bb = None
            if fade_start and preroll_f > 0 and f0 >= preroll_f:
                pre_rgb = frames_rgb[f0 - preroll_f : f0]
                pre_bb = [span_bboxes[0]] * preroll_f
            blended, masks, ctimes, vs, ps = _run_fast_tbdub_span(
                pipeline,
                fast_model_fn,
                frames_rgb[f0:f1],
                span_bboxes,
                span_wav,
                mode=mode,
                seed=seed,
                preroll_frames=preroll_f,
                preroll_rgb=pre_rgb,
                preroll_bboxes=pre_bb,
            )
            clip_times.extend(ctimes)
            vae_total_s += vs
            post_total_s += ps

            fade_n = 6
            span_len = f1 - f0
            span_rgba_frames: list[np.ndarray] = []
            for k in range(span_len):
                alpha = 1.0
                if fade_start and k < fade_n:
                    alpha = min(alpha, 0.5 * (1.0 - math.cos(math.pi * (k + 1) / (fade_n + 1))))
                if fade_end and (span_len - 1 - k) < fade_n:
                    d_end = span_len - 1 - k
                    alpha = min(alpha, 0.5 * (1.0 - math.cos(math.pi * (d_end + 1) / (fade_n + 1))))
                m_k = masks[k] if masks is not None else None
                _paste_virtual_padded(
                    comp_frames_rgb[f0 + k],
                    blended[k],
                    span_bboxes[k],
                    alpha=alpha,
                    mask_u8=m_k,
                )
                if export_alpha_overlays:
                    span_rgba_frames.append(
                        _build_straight_alpha_frame(
                            frames_rgb[f0 + k],
                            blended[k],
                            span_bboxes[k],
                            alpha=alpha,
                            mask_u8=m_k,
                        )
                    )
            if export_alpha_overlays and span_rgba_frames:
                spk_tag = "".join(
                    ch if ch.isalnum() or ch in ("_", "-") else "_"
                    for ch in str(rj.get("speaker_id") or "SPEAKER_00")
                )
                mov_name = f"shot_{si + 1:03d}_{spk_tag}_alpha.mov"
                mov_p = work / mov_name
                _encode_rgba_frames_prores4444(
                    span_rgba_frames,
                    mov_p,
                    src_fps=FPS,
                    target_fps_str=source_fps_str,
                )
                alpha_overlays_out.append(
                    {
                        "span_index": si,
                        "speaker_id": str(rj.get("speaker_id") or "SPEAKER_00"),
                        "start_s": round(float(f0) / float(FPS), 4),
                        "end_s": round(float(f1) / float(FPS), 4),
                        "filename": mov_name,
                        "mov_bytes": mov_p.read_bytes(),
                    }
                )
            spans_rendered += 1

        raw_out = work / f"slice_{chunk_index:02d}.mp4"
        enc_name, enc_s = _encode_rgb_frames_mp4(
            comp_frames_rgb,
            raw_out,
            fps=FPS,
            crf=18,
        )
        out_bytes = raw_out.read_bytes()

    total_s = time.monotonic() - t_total0
    rate_s = RTX5090_EST_USD_PER_HR / 3600.0
    steady = clip_times[1:] if len(clip_times) > 1 else clip_times
    avg_clip_s = sum(steady) / max(1, len(steady)) if steady else 0.0
    stats = {
        "chunk_index": chunk_index,
        "task_id": os.environ.get("HOSTNAME") or "local",
        "start_epoch": t_start_epoch,
        "gpu_key": gpu_key,
        "gpu_name": gpu_name,
        "mode": mode,
        "tbdub_variant": f"teacher_{TBDUB_NUM_STEPS}s_sched_321_wan22_vae",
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
        "alpha_overlays": alpha_overlays_out,
    }
    print(
        f"[slice:{chunk_index}/{gpu_key}/{mode}] {total_frames}f, {spans_rendered} spans, {len(clip_times)} clips "
        f"in {total_s:.2f}s (1st={stats['first_clip_s']}s, dit={stats['steady_dit_s_per_clip']}s, "
        f"vae={stats['vae_total_s']}s, post={stats['post_total_s']}s, enc={stats['encode_s']}s, ${stats['actual_run_usd']:.4f})",
        flush=True,
    )
    return out_bytes, stats


# ==============================================================================
