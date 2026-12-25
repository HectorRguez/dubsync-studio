"""Stage 4 (GPU) — TBDub V1.1 Teacher (8-step 3->2->1 CFG = 17 NFEs) + Active-RMS HuBERT + NVENC."""

from __future__ import annotations

import concurrent.futures
import math
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from libredub.common.ffmpeg import BT709_FILTER, BT709_FLAGS
from libredub.config import FPS, gpu_cost_usd
from libredub.gpu.profile import GPUProfile, detect_gpu_profile
from libredub.gpu.weights import TBDUB_TEACHER_CKPT, ensure_tbdub_weights
from libredub.stage4_lipsync.gpu_composite import (
    _build_straight_alpha_frame,
    _crop_virtual_padded,
    _paste_virtual_padded,
)
from libredub.stage4_lipsync.gpu_vae import (
    _fast_vae_decode_streaming_gpu,
    _fast_vae_encode_gpu,
    _patch_wan_vae_for_rtx5090,
)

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
    fps: float = 25.0,
) -> tuple[int, float, float]:
    """Compute audio-driven warm-up pre-roll frames and exact WAV slice window `[start_s, dur_s)`.

    When a lip-sync span starts at a mid-speech camera cut (`f0 > 0`), feeding `preroll_frames` (5 frames = 200ms)
    of real preceding dubbed audio lets TBDub transition away from its frozen `ref[0]` motion_latents BEFORE frame
    `f0` and gives HuBERT 200ms of true left co-articulation context at the cut boundary.
    """
    audio_f0 = max(0, int(f0))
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


def _extract_hubert_from_audio_16k(pipeline, audio_16k, *, offload_after: bool = True):
    """Extract 50-fps HuBERT features directly from a 16 kHz mono float32 waveform (zero temp WAV I/O)."""
    import numpy as np
    import torch
    from einops import rearrange

    sys.path.insert(0, "/opt/TBDub")
    from diffsynth.thirdparties.utils import pad_with_fadeout_silence

    hp = pipeline.hubert_processor
    audio = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    if next(hp.model.parameters()).device.type != "cuda":
        hp.model.to("cuda:0")
    pad_samples = int(round(hp.num_frames / hp.vid_fps * hp.sample_rate))
    audio_padded = pad_with_fadeout_silence(audio, len(audio) + pad_samples, sr=hp.sample_rate)
    norm_audio = _normalize_audio_active_rms(audio, audio_padded, sample_rate=hp.sample_rate)

    with torch.inference_mode():
        values = torch.from_numpy(norm_audio).unsqueeze(0).to("cuda:0", non_blocking=True)
        outputs = hp.model(values, output_hidden_states=True)
        selected = [outputs.hidden_states[idx] for idx in hp.layer_indices]
        feats = torch.stack(selected, dim=1).squeeze(0)
        out = rearrange(feats, "l f c -> f l c").detach().cpu().float()
    if offload_after:
        hp.model.to("cpu")
        torch.cuda.empty_cache()
    return out


def _decode_audio_to_16k_mono_f32(audio_path: str):
    """Decode an audio file (FLAC/Opus/M4A/WAV) once to 16 kHz mono float32 NumPy array via FFmpeg pipe."""
    import numpy as np

    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", audio_path,
            "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _run_fast_tbdub_span(
    pipeline,
    fast_model_fn,
    span_rgb: list,
    span_bboxes: list[list[int]],
    *,
    hubert_feats,
    audio_num_samples_16k: int,
    span_landmarks: list | None = None,
    seed: int = 42,
    preroll_frames: int = 0,
    preroll_rgb: list | None = None,
    preroll_bboxes: list[list[int]] | None = None,
    cpu_pool: concurrent.futures.ThreadPoolExecutor | None = None,
    gpu_profile: GPUProfile | None = None,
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
    from video_utils import make_pingpong_indices

    CLIP_NUM_FRAMES = 77
    MOTION_NUM_FRAMES = 5
    MOTION_LATENT_NUM_FRAMES = 2
    stride = CLIP_NUM_FRAMES - MOTION_NUM_FRAMES  # 72

    preroll = max(0, int(preroll_frames))
    full_h, full_w = span_rgb[0].shape[:2]
    if cpu_pool is not None and len(span_rgb) >= 16:
        span_ref_np = list(
            cpu_pool.map(lambda pair: _crop_virtual_padded(pair[0], pair[1], out_size=512), zip(span_rgb, span_bboxes))
        )
    else:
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

    audio_length = max(1, int(audio_num_samples_16k * 25.0 / 16000.0))
    total_length = max(1, (audio_length + stride - 1) // stride) * stride
    real_length = min(work_len, audio_length, total_length)
    num_clips = max(1, (real_length + stride - 1) // stride)
    required_video_length = num_clips * stride

    indices = make_pingpong_indices(len(work_ref_np), required_video_length)
    ref_padded_np = [work_ref_np[i] for i in indices]
    model_ref_np = [ref_padded_np[0]] * MOTION_NUM_FRAMES + ref_padded_np

    clip_times: list[float] = []
    latent_segments = []
    prepare_audio_kv = getattr(fast_model_fn, "prepare_clip_audio_kv", None)

    profile = gpu_profile or detect_gpu_profile()
    onload_dit = getattr(fast_model_fn, "onload_to_gpu", None)
    offload_dit = getattr(fast_model_fn, "offload_to_cpu", None)
    should_offload_dit = bool(
        getattr(fast_model_fn, "offload_dit_for_vae", profile.offload_dit_for_vae)
        and callable(offload_dit)
    )
    should_offload_vae = bool(profile.offload_vae_for_dit)
    sequential_cfg = bool(profile.dit_sequential_cfg)

    def _ensure_vae_on(target_dev: str) -> None:
        cur_dev = next(pipeline.vae.parameters()).device.type
        want_cuda = target_dev.startswith("cuda")
        if want_cuda and cur_dev != "cuda":
            pipeline.vae.to(device="cuda:0", dtype=torch.bfloat16)
        elif not want_cuda and cur_dev != "cpu":
            pipeline.vae.to(device="cpu")
            torch.cuda.empty_cache()

    # ---- GPU-NATIVE FAST PATH ----
    with torch.inference_mode():
        pipeline.scheduler.set_timesteps(TBDUB_NUM_STEPS, denoising_strength=1.0, shift=TBDUB_SIGMA_SHIFT)
        timesteps = pipeline.scheduler.timesteps
        num_train_ts = float(pipeline.scheduler.num_train_timesteps)
        # Precompute CPU scalars + GPU 1-element tensors once (eliminates 8 CPU-GPU .item() sync stalls per clip!)
        step_schedules: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, int]] = []
        for step_i, ts in enumerate(timesteps):
            ts_val = float(ts.item())
            t_norm_f = ts_val / num_train_ts
            s_clamp_f = max(0.0, min(0.95, t_norm_f))
            a_s = float(TBDUB_AUDIO_CFG_SCALE) * max(t_norm_f ** 1.5, 0.5)
            ts_gpu = ts.unsqueeze(0).to(device="cuda:0", dtype=torch.bfloat16)
            t_norm_t = torch.tensor([t_norm_f], device="cuda:0", dtype=torch.bfloat16)
            s_clamp_t = torch.tensor([s_clamp_f], device="cuda:0", dtype=torch.bfloat16)
            step_schedules.append((ts_gpu, t_norm_t, s_clamp_t, a_s, _scheduled_cfg_branch(step_i)))

        # Ensure VAE is on GPU for encoding. When `should_offload_vae` is True (<=18 GiB GPUs),
        # keep DiT offloaded while VAE pre-encodes motion_latents + all clip ref_latents (~1.9 MB each)
        # in ONE pass, then offload VAE to CPU BEFORE onloading/running DiT (zero DiT+VAE overlap!).
        if should_offload_vae and should_offload_dit and callable(offload_dit):
            offload_dit()
        _ensure_vae_on("cuda:0")
        m_arr = np.stack(model_ref_np[:MOTION_NUM_FRAMES], axis=0)  # [5, 512, 512, 3]
        m_ten = (
            torch.from_numpy(m_arr)
            .to(device="cuda:0", dtype=torch.bfloat16, non_blocking=True)
            .permute(3, 0, 1, 2)
            .unsqueeze(0)
            * (1.0 / 127.5)
            - 1.0
        )
        vae_enc_chunk = 8 if profile.is_ultra_low_vram else 32
        motion_latents = _fast_vae_encode_gpu(pipeline.vae, m_ten, chunk_frames=vae_enc_chunk)  # [1, 48, 2, 32, 32]
        del m_ten

        preencoded_refs: list[torch.Tensor] | None = None
        if should_offload_vae:
            preencoded_refs = []
            for c_i in range(num_clips):
                c_st = c_i * stride
                r_arr = np.stack(model_ref_np[c_st : c_st + CLIP_NUM_FRAMES], axis=0)
                r_ten = (
                    torch.from_numpy(r_arr)
                    .to(device="cuda:0", dtype=torch.bfloat16, non_blocking=True)
                    .permute(3, 0, 1, 2)
                    .unsqueeze(0)
                    * (1.0 / 127.5)
                    - 1.0
                )
                preencoded_refs.append(_fast_vae_encode_gpu(pipeline.vae, r_ten, chunk_frames=vae_enc_chunk))
                del r_ten
            _ensure_vae_on("cpu")

        if callable(onload_dit):
            onload_dit()

        clip_start = 0
        for clip_idx in range(num_clips):
            torch.cuda.synchronize()
            tc0 = time.monotonic()
            audio_start = clip_start - MOTION_NUM_FRAMES

            if preencoded_refs is not None:
                ref_latents = preencoded_refs[clip_idx]
            else:
                ref_arr = np.stack(model_ref_np[clip_start : clip_start + CLIP_NUM_FRAMES], axis=0)
                ref_ten = (
                    torch.from_numpy(ref_arr)
                    .to(device="cuda:0", dtype=torch.bfloat16, non_blocking=True)
                    .permute(3, 0, 1, 2)
                    .unsqueeze(0)
                    * (1.0 / 127.5)
                    - 1.0
                )
                ref_latents = _fast_vae_encode_gpu(pipeline.vae, ref_ten, chunk_frames=32)  # [1, 48, 20, 32, 32]
                del ref_ten

            noise = pipeline.generate_noise((1, 48, 20, 32, 32), seed=seed, rand_device="cpu").to(
                device="cuda:0", dtype=torch.bfloat16, non_blocking=True
            )
            latents = noise.clone()
            latents[:, :, :MOTION_LATENT_NUM_FRAMES] = motion_latents

            audio_feats = (
                pipeline.hubert_processor.crop_overlap_audio_window(hubert_feats, int(audio_start))
                .unsqueeze(0)
                .to(device="cuda:0", dtype=torch.bfloat16, non_blocking=True)
            )

            audio_kv_cache = (
                prepare_audio_kv(pipeline.dit, audio_feats, sequential_cfg=sequential_cfg)
                if prepare_audio_kv is not None
                else None
            )

            if sequential_cfg:
                zero_ref = torch.zeros_like(ref_latents)
                zero_aud = torch.zeros_like(audio_feats)
                ref_3 = ref_2 = aud_3 = aud_2 = None
            else:
                zero_ref = zero_aud = None
                ref_3 = torch.cat([torch.zeros_like(ref_latents), ref_latents, ref_latents], dim=0)
                ref_2 = torch.cat([ref_latents, ref_latents], dim=0)
                if audio_kv_cache is None:
                    aud_3 = torch.cat([torch.zeros_like(audio_feats), torch.zeros_like(audio_feats), audio_feats], dim=0)
                    aud_2 = torch.cat([torch.zeros_like(audio_feats), audio_feats], dim=0)
                else:
                    aud_3 = audio_feats
                    aud_2 = audio_feats

            for step_i, (ts_gpu, t_norm_t, s_clamp_t, a_s, step_branch) in enumerate(step_schedules):
                ref_noised = get_xt_from_x0(ref_latents, noise, s_clamp_t)
                latents = replace_latent_borders(
                    latents, ref_noised, start_frame=MOTION_LATENT_NUM_FRAMES, border_width=1
                )
                if step_branch == 3:
                    r_s = get_ref_guidance_scale_schedule(
                        t_norm_t, float(TBDUB_REF_CFG_SCALE), trans_p1=0.8, trans_p2=0.4, trans_width=0.1
                    )
                    if sequential_cfg:
                        np_nega = fast_model_fn(
                            pipeline.dit,
                            latents=latents,
                            timestep=ts_gpu,
                            ref_latents=zero_ref,
                            audio_feats=zero_aud,
                            use_motion_latents=True,
                            motion_latents_num_frames=MOTION_LATENT_NUM_FRAMES,
                            audio_kv_cache=audio_kv_cache,
                            audio_kv_key=0,
                        )
                        np_r = fast_model_fn(
                            pipeline.dit,
                            latents=latents,
                            timestep=ts_gpu,
                            ref_latents=ref_latents,
                            audio_feats=zero_aud,
                            use_motion_latents=True,
                            motion_latents_num_frames=MOTION_LATENT_NUM_FRAMES,
                            audio_kv_cache=audio_kv_cache,
                            audio_kv_key=0,
                        )
                        np_ra = fast_model_fn(
                            pipeline.dit,
                            latents=latents,
                            timestep=ts_gpu,
                            ref_latents=ref_latents,
                            audio_feats=audio_feats,
                            use_motion_latents=True,
                            motion_latents_num_frames=MOTION_LATENT_NUM_FRAMES,
                            audio_kv_cache=audio_kv_cache,
                            audio_kv_key=1,
                        )
                        noise_pred = np_nega + r_s * (np_r - np_nega) + a_s * (np_ra - np_r)
                        del np_nega, np_r, np_ra
                    else:
                        np_3 = fast_model_fn(
                            pipeline.dit,
                            latents=latents,
                            timestep=ts_gpu,
                            ref_latents=ref_3,
                            audio_feats=aud_3,
                            use_motion_latents=True,
                            motion_latents_num_frames=MOTION_LATENT_NUM_FRAMES,
                            audio_kv_cache=audio_kv_cache,
                        )
                        np_nega, np_r, np_ra = np_3.chunk(3, dim=0)
                        noise_pred = np_nega + r_s * (np_r - np_nega) + a_s * (np_ra - np_r)
                elif step_branch == 2:
                    if sequential_cfg:
                        np_r = fast_model_fn(
                            pipeline.dit,
                            latents=latents,
                            timestep=ts_gpu,
                            ref_latents=ref_latents,
                            audio_feats=zero_aud,
                            use_motion_latents=True,
                            motion_latents_num_frames=MOTION_LATENT_NUM_FRAMES,
                            audio_kv_cache=audio_kv_cache,
                            audio_kv_key=0,
                        )
                        np_ra = fast_model_fn(
                            pipeline.dit,
                            latents=latents,
                            timestep=ts_gpu,
                            ref_latents=ref_latents,
                            audio_feats=audio_feats,
                            use_motion_latents=True,
                            motion_latents_num_frames=MOTION_LATENT_NUM_FRAMES,
                            audio_kv_cache=audio_kv_cache,
                            audio_kv_key=1,
                        )
                        noise_pred = np_r + a_s * (np_ra - np_r)
                        del np_r, np_ra
                    else:
                        np_2 = fast_model_fn(
                            pipeline.dit,
                            latents=latents,
                            timestep=ts_gpu,
                            ref_latents=ref_2,
                            audio_feats=aud_2,
                            use_motion_latents=True,
                            motion_latents_num_frames=MOTION_LATENT_NUM_FRAMES,
                            audio_kv_cache=audio_kv_cache,
                        )
                        np_r, np_ra = np_2.chunk(2, dim=0)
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
                        audio_kv_cache=audio_kv_cache,
                        audio_kv_key=1 if sequential_cfg else None,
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
                    f"  [tbdub/teacher-{TBDUB_NUM_STEPS}s-sched321{'-seq' if sequential_cfg else ''}] "
                    f"clip {clip_idx + 1}/{num_clips} in {dt_c:.2f}s",
                    flush=True,
                )

            motion_latents = latents[:, :, -MOTION_LATENT_NUM_FRAMES:].clone()
            latent_segments.append(latents if clip_idx == 0 else latents[:, :, MOTION_LATENT_NUM_FRAMES:])
            del ref_latents, ref_3, ref_2, aud_3, aud_2, zero_ref, zero_aud, audio_feats, audio_kv_cache, noise, latents
            clip_start += stride

        del motion_latents, preencoded_refs

    full_latents = torch.cat(latent_segments, dim=2)
    del latent_segments

    # Bit-exact causal streaming decode: chunk_t=1 (<=18 GiB), chunk_t=2 (<=26 GiB), chunk_t=4 (<=36 GiB), chunk_t=6 (>36 GiB).
    # Never exceed 12 (2 GiB cuDNN INT32 limit).
    vae_chunk_t = int(profile.vae_chunk_t)
    if should_offload_dit and callable(offload_dit):
        offload_dit()
    elif profile.empty_cache_before_vae:
        torch.cuda.empty_cache()

    if should_offload_vae:
        _ensure_vae_on("cuda:0")

    out_frames, out_masks, vae_s, post_s = _fast_vae_decode_streaming_gpu(
        pipeline.vae,
        full_latents,
        span_ref_np,
        span_bboxes,
        full_w,
        full_h,
        span_landmarks=span_landmarks,
        motion_drop_frames=MOTION_NUM_FRAMES + preroll,
        chunk_t=vae_chunk_t,
        composite_batch_size=int(profile.composite_batch_size),
        empty_cache_before_composite=bool(profile.empty_cache_before_vae),
    )
    del full_latents
    if profile.empty_cache_before_vae:
        torch.cuda.empty_cache()
    print(
        f"  [tbdub] Streaming Wan2.2_VAE decode ({vae_chunk_t=}, offload_dit={should_offload_dit}, "
        f"offload_vae={should_offload_vae}, seq_cfg={sequential_cfg}): vae={vae_s:.2f}s, gpu_post={post_s:.2f}s",
        flush=True,
    )
    return out_frames, out_masks, clip_times, vae_s, post_s


_NVENC_AVAILABLE: bool | None = None


def _probe_nvenc_available() -> bool:
    """Probe once per process whether hardware `h264_nvenc` is usable."""
    global _NVENC_AVAILABLE
    if _NVENC_AVAILABLE is not None:
        return _NVENC_AVAILABLE
    try:
        res = subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=black:s=64x64:d=0.04:r=25",
                "-c:v", "h264_nvenc", "-f", "null", "-",
            ],
            capture_output=True,
            timeout=10,
        )
        _NVENC_AVAILABLE = res.returncode == 0
    except Exception:
        _NVENC_AVAILABLE = False
    return _NVENC_AVAILABLE


def _build_h264_encode_cmd(enc_name: str, w: int, h: int, fps: int, crf: int, out_path: Path) -> list[str]:
    if enc_name == "h264_nvenc":
        return [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
            "-i", "pipe:0",
            "-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", str(crf),
            "-profile:v", "high", "-level", "4.1",
            "-g", str(fps), "-no-scenecut", "1",
            "-video_track_timescale", "12800",
            "-vf", BT709_FILTER,
            "-pix_fmt", "yuv420p",
            *BT709_FLAGS,
            str(out_path),
        ]
    return [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
        "-i", "pipe:0",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
        "-profile:v", "high", "-level", "4.1",
        "-g", str(fps), "-keyint_min", str(fps), "-sc_threshold", "0",
        "-video_track_timescale", "12800",
        "-vf", BT709_FILTER,
        "-pix_fmt", "yuv420p",
        *BT709_FLAGS,
        str(out_path),
    ]


class _StreamingVideoEncoder:
    """Asynchronous background H.264 encoder (Blackwell NVENC or libx264) overlapped with DiT/VAE.

    Streams completed RGB24 frames via zero-copy `memoryview` into FFmpeg on a dedicated writer
    thread so NVENC hardware encoding runs in true parallel with GPU diffusion and completed frames
    can be freed from host RAM immediately.
    """

    def __init__(self, out_path: Path, width: int, height: int, fps: int = 25, *, crf: int = 18) -> None:
        self.out_path = out_path
        self.enc_name = "h264_nvenc" if _probe_nvenc_available() else "libx264"
        cmd = _build_h264_encode_cmd(self.enc_name, width, height, fps, crf, out_path)
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        self._q: queue.Queue = queue.Queue(maxsize=64)
        self._err: list[BaseException] = []
        self._write_s: float = 0.0
        self._closed = False
        self._stderr = b""
        self._stderr_thread = threading.Thread(target=self._stderr_loop, daemon=True)
        self._stderr_thread.start()
        self._thread = threading.Thread(target=self._writer_loop, daemon=True)
        self._thread.start()

    def _stderr_loop(self) -> None:
        assert self._proc.stderr is not None
        self._stderr = self._proc.stderr.read()

    def _wait_ffmpeg(self) -> tuple[int, str]:
        self._stderr_thread.join()
        return self._proc.wait(), self._stderr.decode("utf-8", errors="ignore")

    def _writer_loop(self) -> None:
        assert self._proc.stdin is not None
        try:
            while True:
                fr = self._q.get()
                if fr is None:
                    break
                tw0 = time.monotonic()
                self._proc.stdin.write(memoryview(fr))
                self._write_s += time.monotonic() - tw0
            self._proc.stdin.close()
        except BaseException as exc:
            try:
                self._proc.stdin.close()
            except Exception:
                pass
            _rc, stderr_out = self._wait_ffmpeg()
            self._err.append(RuntimeError(f"Streaming {self.enc_name} writer failed: {exc} ({stderr_out[:200]})"))
            # Keep draining until the sentinel so producers never stay blocked on a full queue
            while fr is not None:
                fr = self._q.get()

    def write(self, frame_rgb) -> None:
        if self._err:
            raise self._err[0]
        self._q.put(frame_rgb)

    def finish(self) -> tuple[str, float]:
        if self._closed:
            return self.enc_name, self._write_s
        self._closed = True
        t_wait0 = time.monotonic()
        self._q.put(None)
        self._thread.join()
        rc, stderr_out = self._wait_ffmpeg()
        exposed_s = time.monotonic() - t_wait0
        if self._err:
            raise self._err[0]
        if rc != 0 or not self.out_path.exists() or self.out_path.stat().st_size <= 1000:
            raise RuntimeError(f"Streaming {self.enc_name} failed (rc={rc}): {stderr_out.strip()[:240]}")
        return self.enc_name, exposed_s

    def abort(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._proc.kill()
        except Exception:
            pass
        try:
            self._q.put(None, timeout=2.0)
        except queue.Full:
            pass
        self._thread.join(timeout=2.0)


def _decode_video_frames_rgb(
    video_path: Path,
    *,
    frame_range: tuple[int, int] | None = None,
) -> list:
    """Fast RGB24 video decode using FFmpeg (NVDEC `-hwaccel cuda` -> multithreaded CPU -> OpenCV fallback).

    Eliminates single-threaded OpenCV decode and per-frame `cv2.cvtColor(BGR2RGB)` overhead.
    """
    import numpy as np

    w, h = 0, 0
    try:
        probe = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        dims = probe.stdout.strip().splitlines()[0].split("x")
        w, h = int(dims[0]), int(dims[1])
    except Exception:
        w, h = 0, 0

    if w > 0 and h > 0:
        frame_bytes = w * h * 3
        c0 = max(0, int(frame_range[0])) if frame_range is not None else 0
        c1 = max(c0, int(frame_range[1])) if frame_range is not None else None
        decode_plans = []
        if _probe_nvenc_available():
            decode_plans.append(["ffmpeg", "-hide_banner", "-loglevel", "error", "-hwaccel", "cuda", "-i", str(video_path)])
        decode_plans.append(["ffmpeg", "-hide_banner", "-loglevel", "error", "-threads", "0", "-i", str(video_path)])

        for base_cmd in decode_plans:
            cmd = [*base_cmd, "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=frame_bytes * 4)
            assert proc.stdout is not None
            frames: list[np.ndarray] = []
            idx = 0
            try:
                while True:
                    raw = proc.stdout.read(frame_bytes)
                    if len(raw) < frame_bytes:
                        break
                    if idx >= c0 and (c1 is None or idx < c1):
                        frames.append(np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3).copy())
                    idx += 1
                    if c1 is not None and idx >= c1:
                        break
                proc.stdout.close()
                if c1 is not None and idx >= c1:
                    proc.terminate()
                rc = proc.wait(timeout=10)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
                frames = []
                rc = -1
            if frames and (rc == 0 or (c1 is not None and len(frames) == (c1 - c0))):
                return frames

    # Safe fallback to OpenCV
    import cv2

    frames_cv: list[np.ndarray] = []
    cap = cv2.VideoCapture(str(video_path))
    try:
        if frame_range is not None:
            c0, c1 = int(frame_range[0]), int(frame_range[1])
            if c0 > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, c0)
            for _ in range(max(0, c1 - c0)):
                ok, bgr = cap.read()
                if not ok:
                    break
                frames_cv.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        else:
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                frames_cv.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    return frames_cv


def _load_tbdub_pipeline(*, gpu_profile: GPUProfile | None = None):
    """Load TBDub V1.1 Teacher (Apache 2.0) BF16 weights (staggered via CPU on <=26 GB GPUs)."""
    import argparse
    import torch

    profile = gpu_profile or detect_gpu_profile()
    stagger = bool(profile.stagger_tbdub_load)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    # Disable cudnn.benchmark so variable-length Wan2.2 3D VAE tail chunks never stall 10-15s autotuning Conv3D!
    torch.backends.cudnn.benchmark = False

    models_dir, hubert_dir = ensure_tbdub_weights()
    dit_path = models_dir / TBDUB_TEACHER_CKPT
    sys.path.insert(0, "/opt/TBDub")
    from diffsynth.core import ModelConfig
    from diffsynth.models import tbdub_dit as _tbdub_dit_mod
    from diffsynth.pipelines.tbdub import TBDubPipeline

    # Ensure upstream DiffSynth DiT uses exact BF16 SDPA on 8-token audio cross-attention
    _tbdub_dit_mod.SAGE_ATTN_AVAILABLE = False

    # offload_dtype=None disables DiffSynth AutoWrappedModule wrappers -> direct PyTorch C++ modules!
    # On <=26 GiB GPUs, stage onto CPU first so `build_fast_dit_engine` quantizes DiT block-by-block
    # (~6.3 GiB) before moving Wan2.2_VAE (+2.8 GiB) onto GPU, keeping load peak <10 GiB.
    init_dev = "cpu" if stagger else "cuda:0"
    vram_cfg = {
        "offload_dtype": None,
        "offload_device": None,
        "onload_dtype": torch.bfloat16,
        "onload_device": init_dev,
        "preparing_dtype": torch.bfloat16,
        "preparing_device": init_dev,
        "computation_dtype": torch.bfloat16,
        "computation_device": init_dev,
    }
    dummy_args = argparse.Namespace(audio_feat_window_size=0, num_frames=77)
    pipeline = TBDubPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=init_dev,
        model_configs=[
            ModelConfig(path=str(dit_path), **vram_cfg),
            ModelConfig(path=str(models_dir / "Wan2.2_VAE.pth"), **vram_cfg),
        ],
        args=dummy_args,
        hubert_ckpt_path=str(hubert_dir),
    )
    if stagger:
        pipeline.dit.to(device="cpu", dtype=torch.bfloat16).eval()
        pipeline.vae.to(device="cpu", dtype=torch.bfloat16).eval()
    else:
        pipeline.dit.to(device="cuda:0", dtype=torch.bfloat16).eval()
        pipeline.vae.to(device="cuda:0", dtype=torch.bfloat16).eval()
    _patch_wan_vae_for_rtx5090(pipeline.vae)
    pipeline.hubert_processor.to(dtype=torch.float32)
    prompt_embedding = torch.load(
        str(models_dir / "null_prompt_emb.pt"), map_location="cuda:0", weights_only=True
    )
    return pipeline, prompt_embedding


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
    vf_parts.append(BT709_FILTER)
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}", "-r", str(int(src_fps)),
        "-i", "-",
        "-vf", ",".join(vf_parts),
        "-c:v", "prores_ks", "-profile:v", "4444",
        "-pix_fmt", "yuva444p10le", "-alpha_bits", "16", "-vendor", "apl0",
        *BT709_FLAGS,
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
    frames_rgb: list,
    render_jobs: list[dict],
    audio_bytes_map: dict[str, bytes],
    *,
    pipeline,
    fast_model_fn,
    seed: int = 42,
    export_alpha_overlays: bool = False,
    source_fps_str: str = "",
    gpu_profile: GPUProfile | None = None,
) -> tuple[bytes, dict]:
    """Lip-sync every render job into the decoded 25 fps clip and return `(mp4_bytes, stats)`.

    Overlaps span CPU paste + ProRes 4444 alpha export + streaming NVENC encoding behind GPU DiT/VAE.
    Consumes `frames_rgb`: entries are set to `None` once encoded, which frees host RAM as it goes.
    """
    import numpy as np

    t_total0 = time.monotonic()
    total_frames = len(frames_rgb)
    if total_frames == 0:
        raise RuntimeError("Stage 4 decoded 0 frames from the 25 fps clip.")
    frame_h, frame_w = frames_rgb[0].shape[:2]

    with tempfile.TemporaryDirectory(prefix="libredub_slice_") as tmp:
        work = Path(tmp)
        audio_pcm_16k: dict[str, np.ndarray] = {}
        for key, b in audio_bytes_map.items():
            ap = work / Path(key).name  # FFmpeg detects WAV/FLAC from the content
            ap.write_bytes(b)
            # Decode each unique audio track ONCE to 16 kHz mono float32 in memory (zero per-span ffmpeg!)
            audio_pcm_16k[key] = _decode_audio_to_16k_mono_f32(str(ap))

        # Pre-filter valid spans and track exact last-read / last-write span indices per frame
        valid_spans: list[tuple[int, dict, int, int, list[list[int]], list | None, int, np.ndarray]] = []
        frame_last_read: dict[int, int] = {}
        frame_last_write: dict[int, int] = {}
        for si, rj in enumerate(render_jobs):
            f0 = max(0, min(total_frames, int(rj["f0"])))
            f1 = max(f0, min(total_frames, int(rj["f1"])))
            span_bboxes = rj["bboxes"][: max(0, f1 - f0)]
            if f1 - f0 < 2 or len(span_bboxes) < (f1 - f0):
                continue
            raw_lm = rj.get("landmarks")
            span_landmarks = raw_lm[: f1 - f0] if isinstance(raw_lm, list) and len(raw_lm) >= (f1 - f0) else None
            preroll_f, wav_start_s, wav_dur_s = _compute_span_preroll(f0, f1, max_preroll=5, fps=float(FPS))
            pcm_full = audio_pcm_16k[rj["audio_key"]]
            s0 = max(0, int(round(wav_start_s * 16000.0)))
            s_len = max(1, int(round(wav_dur_s * 16000.0)))
            pcm_slice = pcm_full[s0 : s0 + s_len]
            if len(pcm_slice) < s_len:
                pcm_slice = np.pad(pcm_slice, (0, s_len - len(pcm_slice)), mode="constant")
            valid_spans.append((si, rj, f0, f1, span_bboxes, span_landmarks, preroll_f, pcm_slice))
            r_start = max(0, f0 - preroll_f) if bool(rj.get("fade_start", False)) else f0
            for f_idx in range(r_start, f1):
                frame_last_read[f_idx] = si
            for f_idx in range(f0, f1):
                frame_last_write[f_idx] = si

        hubert_by_si: dict[int, Any] = {}
        if valid_spans:
            for idx_v, (si, _rj, _f0, _f1, _bb, _lm, _pre, pcm_slice) in enumerate(valid_spans):
                is_last = idx_v == len(valid_spans) - 1
                hubert_by_si[si] = _extract_hubert_from_audio_16k(
                    pipeline, pcm_slice, offload_after=is_last
                )

        # Avoid copying all video frames in RAM: only copy frames read by a later span or alpha export!
        comp_frames_rgb: list[np.ndarray | None] = list(frames_rgb)
        copied_frame_indices: set[int] = set()
        alpha_overlays_out: list[dict[str, Any]] = []
        clip_times: list[float] = []
        vae_total_s = 0.0
        post_total_s = 0.0
        spans_rendered = 0
        cpu_workers = min(8, max(2, os.cpu_count() or 4))

        raw_out = work / "lipsync.mp4"
        streamer = _StreamingVideoEncoder(raw_out, frame_w, frame_h, fps=FPS, crf=18)
        streamed_up_to = 0

        def _flush_completed_frames(completed_si: int) -> None:
            nonlocal streamed_up_to
            while streamed_up_to < total_frames and frame_last_write.get(streamed_up_to, -1) <= completed_si:
                fr_out = comp_frames_rgb[streamed_up_to]
                assert fr_out is not None
                streamer.write(fr_out)
                comp_frames_rgb[streamed_up_to] = None
                if frame_last_read.get(streamed_up_to, -1) <= completed_si:
                    frames_rgb[streamed_up_to] = None
                streamed_up_to += 1

        try:
            with (
                concurrent.futures.ThreadPoolExecutor(max_workers=cpu_workers) as cpu_pool,
                concurrent.futures.ThreadPoolExecutor(max_workers=1) as post_pool,
            ):
                pending_post: list[concurrent.futures.Future] = []
                # Stream any leading untouched frames immediately while span 0 diffuses on GPU!
                _flush_completed_frames(-1)

                for si, rj, f0, f1, span_bboxes, span_landmarks, preroll_f, pcm_slice in valid_spans:
                    fade_start, fade_end = bool(rj.get("fade_start", False)), bool(rj.get("fade_end", False))
                    pre_rgb = None
                    pre_bb = None
                    if fade_start and preroll_f > 0 and f0 >= preroll_f:
                        pre_rgb = frames_rgb[f0 - preroll_f : f0]
                        pre_bb = [span_bboxes[0]] * preroll_f

                    # Pre-copy target slots on main thread before async paste can mutate comp_frames_rgb,
                    # guaranteeing frames_rgb remains 100% immutable for any subsequent span's crop reads!
                    span_len = f1 - f0
                    for k in range(span_len):
                        f_idx = f0 + k
                        if f_idx not in copied_frame_indices and (
                            export_alpha_overlays or frame_last_read.get(f_idx, -1) > si
                        ):
                            src_fr = frames_rgb[f_idx]
                            assert src_fr is not None
                            comp_frames_rgb[f_idx] = src_fr.copy()
                            copied_frame_indices.add(f_idx)

                    blended, masks, ctimes, vs, ps = _run_fast_tbdub_span(
                        pipeline,
                        fast_model_fn,
                        frames_rgb[f0:f1],
                        span_bboxes,
                        hubert_feats=hubert_by_si.pop(si),
                        audio_num_samples_16k=int(len(pcm_slice)),
                        span_landmarks=span_landmarks,
                        seed=seed,
                        preroll_frames=preroll_f,
                        preroll_rgb=pre_rgb,
                        preroll_bboxes=pre_bb,
                        cpu_pool=cpu_pool,
                        gpu_profile=gpu_profile,
                    )
                    clip_times.extend(ctimes)
                    vae_total_s += vs
                    post_total_s += ps

                    # Snapshot source frame refs needed if alpha export is requested
                    alpha_src_refs = [frames_rgb[f0 + k] for k in range(span_len)] if export_alpha_overlays else None

                    def _finish_span_async(
                        _si=si,
                        _rj=rj,
                        _f0=f0,
                        _span_len=span_len,
                        _fade_start=fade_start,
                        _fade_end=fade_end,
                        _span_bboxes=span_bboxes,
                        _blended=blended,
                        _masks=masks,
                        _alpha_src_refs=alpha_src_refs,
                    ) -> None:
                        fade_n = 6

                        def _paste_one(k: int):
                            alpha = 1.0
                            if _fade_start and k < fade_n:
                                alpha = min(alpha, 0.5 * (1.0 - math.cos(math.pi * (k + 1) / (fade_n + 1))))
                            if _fade_end and (_span_len - 1 - k) < fade_n:
                                d_end = _span_len - 1 - k
                                alpha = min(alpha, 0.5 * (1.0 - math.cos(math.pi * (d_end + 1) / (fade_n + 1))))
                            m_k = _masks[k] if _masks is not None else None
                            _paste_virtual_padded(
                                comp_frames_rgb[_f0 + k],
                                _blended[k],
                                _span_bboxes[k],
                                alpha=alpha,
                                mask_u8=m_k,
                            )
                            if export_alpha_overlays and _alpha_src_refs is not None:
                                return _build_straight_alpha_frame(
                                    _alpha_src_refs[k],
                                    _blended[k],
                                    _span_bboxes[k],
                                    alpha=alpha,
                                    mask_u8=m_k,
                                )
                            return None

                        if _span_len >= 16:
                            paste_res = list(cpu_pool.map(_paste_one, range(_span_len)))
                        else:
                            paste_res = [_paste_one(k) for k in range(_span_len)]

                        if export_alpha_overlays:
                            span_rgba_frames = [r for r in paste_res if r is not None]
                            if span_rgba_frames:
                                spk_tag = "".join(
                                    ch if ch.isalnum() or ch in ("_", "-") else "_"
                                    for ch in str(_rj.get("speaker_id") or "SPEAKER_00")
                                )
                                mov_name = f"shot_{_si + 1:03d}_{spk_tag}_alpha.mov"
                                mov_p = work / mov_name
                                _encode_rgba_frames_prores4444(
                                    span_rgba_frames,
                                    mov_p,
                                    src_fps=FPS,
                                    target_fps_str=source_fps_str,
                                )
                                alpha_overlays_out.append(
                                    {
                                        "span_index": _si,
                                        "speaker_id": str(_rj.get("speaker_id") or "SPEAKER_00"),
                                        "start_s": round(float(_f0) / float(FPS), 4),
                                        "end_s": round(float(_f0 + _span_len) / float(FPS), 4),
                                        "filename": mov_name,
                                        "mov_bytes": mov_p.read_bytes(),
                                    }
                                )
                        _flush_completed_frames(_si)

                    # Submit paste + ProRes + streaming NVENC to single-worker post_pool (preserves exact span order!)
                    pending_post.append(post_pool.submit(_finish_span_async))
                    spans_rendered += 1

                for fut in pending_post:
                    fut.result()

            # Flush any remaining trailing untouched frames
            _flush_completed_frames(10**9)
            enc_name, enc_s = streamer.finish()
        except Exception:
            streamer.abort()
            raise

        out_bytes = raw_out.read_bytes()

    total_s = time.monotonic() - t_total0
    steady = clip_times[1:] or clip_times
    stats = {
        "tbdub_variant": f"teacher_{TBDUB_NUM_STEPS}s_sched_321_wan22_vae",
        "encoder": enc_name,
        "frames": total_frames,
        "spans_rendered": spans_rendered,
        "num_clips": len(clip_times),
        "first_clip_s": round(clip_times[0], 3) if clip_times else 0.0,
        "steady_dit_s_per_clip": round(sum(steady) / max(1, len(steady)), 3),
        "vae_total_s": round(vae_total_s, 3),
        "post_total_s": round(post_total_s, 2),
        "encode_s": round(enc_s, 2),
        "wall_total_s": round(total_s, 2),
        "actual_run_usd": gpu_cost_usd(total_s),
        "alpha_overlays": alpha_overlays_out,
    }
    print(
        f"[tbdub] {total_frames}f, {spans_rendered} spans, {len(clip_times)} clips "
        f"in {total_s:.2f}s (1st={stats['first_clip_s']}s, dit={stats['steady_dit_s_per_clip']}s, "
        f"vae={stats['vae_total_s']}s, post={stats['post_total_s']}s, enc={stats['encode_s']}s, ${stats['actual_run_usd']:.4f})",
        flush=True,
    )
    return out_bytes, stats
