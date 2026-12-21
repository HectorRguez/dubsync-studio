"""Stage 1 (GPU) — 3-pass RoFormer + BF16 Resemble-Enhance stems + 50 ms +6 dB SNR reference gate."""

from __future__ import annotations

import math
import os
import subprocess
import tempfile
import time
from pathlib import Path

from dubsync.config import RTX5090_EST_USD_PER_HR
from dubsync.gpu.weights import (
    CROWD_STEM_CKPT,
    MUSIC_STEM_CKPT,
    ensure_vision_asd_weights,
    models_root,
)

JOBS_MOUNT = os.environ.get("DUBSYNC_JOBS_DIR", "/tmp/dubsync_jobs")

class _ResembleDenoiser:
    """Native 44.1 kHz pure-PyTorch speech denoiser (MIT `ResembleAI/resemble-enhance`, 21 MB).

    Predicts a complex STFT speech mask (`mag_mask` in `[0, 1]`):
      - Clean dry speech: `istft(mag * mag_mask, sep_cos, sep_sin)` (for Light-ASD & clean voice cloning)
      - Real room/cabin/fan noise: `istft(mag * (1 - mag_mask), cos, sin)` (folded directly into `bg_stem`)
    """

    def __init__(self, weights_path: Path, *, device: str = "cuda:0") -> None:
        import torch
        import torch.nn.functional as F
        from torch import nn

        class _PreactResBlock(nn.Sequential):
            def __init__(self, dim: int):
                super().__init__(
                    nn.GroupNorm(dim // 16, dim),
                    nn.GELU(),
                    nn.Conv2d(dim, dim, 3, padding=1),
                    nn.GroupNorm(dim // 16, dim),
                    nn.GELU(),
                    nn.Conv2d(dim, dim, 3, padding=1),
                )

            def forward(self, x):
                return x + super().forward(x)

        class _UNetBlock(nn.Module):
            def __init__(self, input_dim: int, output_dim: int | None = None, scale_factor: float = 1.0):
                super().__init__()
                if output_dim is None:
                    output_dim = input_dim
                self.pre_conv = nn.Conv2d(input_dim, output_dim, 3, padding=1)
                self.res_block1 = _PreactResBlock(output_dim)
                self.res_block2 = _PreactResBlock(output_dim)
                self.downsample = self.upsample = nn.Identity()
                if scale_factor > 1:
                    self.upsample = nn.Upsample(scale_factor=scale_factor)
                elif scale_factor < 1:
                    self.downsample = nn.Upsample(scale_factor=scale_factor)

            def forward(self, x, h=None):
                x = self.upsample(x)
                if h is not None:
                    x = x + h
                x = self.pre_conv(x)
                x = self.res_block1(x)
                x = self.res_block2(x)
                return self.downsample(x), x

        class _UNet(nn.Module):
            def __init__(self, input_dim: int = 3, output_dim: int = 3, hidden_dim: int = 16):
                super().__init__()
                self.input_proj = nn.Conv2d(input_dim, hidden_dim, 3, padding=1)
                self.encoder_blocks = nn.ModuleList(
                    [_UNetBlock(hidden_dim * 2**i, hidden_dim * 2 ** (i + 1), scale_factor=0.5) for i in range(4)]
                )
                self.middle_blocks = nn.ModuleList([_UNetBlock(hidden_dim * 16) for _ in range(2)])
                self.decoder_blocks = nn.ModuleList(
                    [_UNetBlock(hidden_dim * 2 ** (i + 1), hidden_dim * 2**i, scale_factor=2) for i in reversed(range(4))]
                )
                self.head = nn.Sequential(
                    nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
                    nn.GELU(),
                    nn.Conv2d(hidden_dim, output_dim, 1),
                )

            def forward(self, x):
                shape = x.shape
                hpad = (16 - shape[2] % 16) % 16
                wpad = (16 - shape[3] % 16) % 16
                x = F.pad(x, (0, wpad, 0, hpad))
                x = self.input_proj(x)
                skips = []
                for blk in self.encoder_blocks:
                    x, s = blk(x)
                    skips.append(s)
                for blk in self.middle_blocks:
                    x, _ = blk(x)
                for blk, s in zip(self.decoder_blocks, reversed(skips)):
                    x, _ = blk(x, s)
                x = self.head(x)
                return x[..., : shape[2], : shape[3]]

        self.device = device if torch.cuda.is_available() else "cpu"
        self.net = _UNet(3, 3).to(self.device).eval()
        sd = torch.load(str(weights_path), map_location=self.device, weights_only=True)
        self.net.load_state_dict(sd, strict=True)
        self.window = torch.hann_window(420 * 4, device=self.device)

    def denoise_stereo(self, wav_stereo: "np.ndarray", sr: int = 44100) -> tuple["np.ndarray", "np.ndarray"]:
        """Separate 44.1 kHz stereo vocal stem `[T, 2]` -> `(dry_speech [T, 2], room_noise [T, 2])`."""
        import numpy as np
        import torch
        import torch.nn.functional as F

        n_samp = int(wav_stereo.shape[0])
        if n_samp < 2048:
            return wav_stereo.copy(), np.zeros_like(wav_stereo, dtype=np.float32)

        hop_length = 420
        n_fft = hop_length * 4
        win_length = hop_length * 4
        chunk_len = sr * 10
        overlap = sr * 1
        step = chunk_len - overlap

        dry_acc = np.zeros_like(wav_stereo, dtype=np.float32)
        noise_acc = np.zeros_like(wav_stereo, dtype=np.float32)
        w_acc = np.zeros((n_samp, 1), dtype=np.float32)

        starts = list(range(0, n_samp, step)) or [0]
        full_indices: list[tuple[int, int, int]] = []
        tail_indices: list[tuple[int, int, int]] = []
        for ci, st_i in enumerate(starts):
            ed_i = min(n_samp, st_i + chunk_len)
            L = ed_i - st_i
            if L < n_fft:
                dry_acc[st_i:ed_i] += wav_stereo[st_i:ed_i]
                w_acc[st_i:ed_i] += 1.0
            elif L == chunk_len:
                full_indices.append((ci, st_i, ed_i))
            else:
                tail_indices.append((ci, st_i, ed_i))

        def _run_chunk_batch(batch_items: list[tuple[int, int, int]]) -> None:
            if not batch_items:
                return
            L = batch_items[0][2] - batch_items[0][1]
            # Stack stereo chunks -> [2 * B_chunks, L]
            segs = [np.ascontiguousarray(wav_stereo[st_i:ed_i].T) for _, st_i, ed_i in batch_items]
            batch_np = np.concatenate(segs, axis=0)
            t_in = torch.from_numpy(batch_np).to(self.device, dtype=torch.float32, non_blocking=True)
            abs_max = t_in.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-7)
            t_norm = F.pad(t_in / abs_max, (0, 441))

            S = torch.stft(
                t_norm,
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
                window=self.window,
                return_complex=True,
            )[..., :-1]
            mag = S.abs()
            phi = S.angle()
            cos, sin = phi.cos(), phi.sin()
            x = torch.stack([mag, cos, sin], dim=1)
            if str(self.device).startswith("cuda"):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    net_out = self.net(x)
                mag_mask, real_r, imag_r = net_out.float().unbind(1)
            else:
                mag_mask, real_r, imag_r = self.net(x).unbind(1)
            mag_mask = mag_mask.sigmoid()
            real_r = real_r.tanh()
            imag_r = imag_r.tanh()
            rmag = (real_r.pow(2) + imag_r.pow(2) + 1e-7).sqrt()
            sin_res = real_r / rmag
            cos_res = imag_r / rmag

            sep_mag = F.relu(mag * mag_mask)
            sep_cos = cos * cos_res - sin * sin_res
            sep_sin = sin * cos_res + cos * sin_res

            s_dry = F.pad(torch.complex(sep_mag * sep_cos, sep_mag * sep_sin), (0, 1), "replicate")
            dry_c = torch.istft(s_dry, n_fft=n_fft, hop_length=hop_length, win_length=win_length, window=self.window)
            dry_c = F.pad(dry_c, (0, max(0, L - dry_c.shape[-1])))[:, :L] * abs_max

            noise_mag = F.relu(mag * (1.0 - mag_mask))
            s_noi = F.pad(torch.complex(noise_mag * cos, noise_mag * sin), (0, 1), "replicate")
            noi_c = torch.istft(s_noi, n_fft=n_fft, hop_length=hop_length, win_length=win_length, window=self.window)
            noi_c = F.pad(noi_c, (0, max(0, L - noi_c.shape[-1])))[:, :L] * abs_max

            dry_cpu = dry_c.cpu().numpy()
            noi_cpu = noi_c.cpu().numpy()
            for bi, (ci, st_i, ed_i) in enumerate(batch_items):
                win_w = np.ones((L, 1), dtype=np.float32)
                if ci > 0 and L > overlap:
                    win_w[:overlap, 0] = np.linspace(0.0, 1.0, overlap, dtype=np.float32)
                if ed_i < n_samp and L > overlap:
                    win_w[-overlap:, 0] = np.linspace(1.0, 0.0, overlap, dtype=np.float32)
                dry_acc[st_i:ed_i] += dry_cpu[2 * bi : 2 * bi + 2].T * win_w
                noise_acc[st_i:ed_i] += noi_cpu[2 * bi : 2 * bi + 2].T * win_w
                w_acc[st_i:ed_i] += win_w

        batch_chunks = 4 if str(self.device).startswith("cuda") else 1
        with torch.inference_mode():
            for b0 in range(0, len(full_indices), batch_chunks):
                _run_chunk_batch(full_indices[b0 : b0 + batch_chunks])
            for item in tail_indices:
                _run_chunk_batch([item])

        w_acc = np.maximum(w_acc, 1e-6)
        return (dry_acc / w_acc).astype(np.float32), (noise_acc / w_acc).astype(np.float32)


def _build_stems_separators(
    gpu_key: str,
    out_dir_p1: str,
    out_dir_p2: str,
    out_dir_p3: str | None = None,
):
    """Load BS-RoFormer Music + Mel-Band RoFormer Crowd + MIT Resemble-Enhance 44.1 kHz Denoiser onto GPU."""
    from audio_separator.separator import Separator

    del out_dir_p3
    stems_model_dir = models_root() / "audio_separator"
    bs = 16
    fast_mdxc = {
        "segment_size": 256,
        "override_model_segment_size": False,
        "batch_size": bs,
        "overlap": 2,
        "pitch_shift": 0,
    }
    Path(out_dir_p1).mkdir(parents=True, exist_ok=True)
    Path(out_dir_p2).mkdir(parents=True, exist_ok=True)

    sep1 = Separator(
        output_dir=out_dir_p1,
        output_format="WAV",
        model_file_dir=str(stems_model_dir),
        normalization_threshold=1.0,
        use_autocast=True,
        mdxc_params=fast_mdxc,
    )
    sep1.load_model(model_filename=MUSIC_STEM_CKPT)

    sep2 = Separator(
        output_dir=out_dir_p2,
        output_format="WAV",
        model_file_dir=str(stems_model_dir),
        normalization_threshold=1.0,
        use_autocast=True,
        mdxc_params=fast_mdxc,
    )
    sep2.load_model(model_filename=CROWD_STEM_CKPT)

    _, _, den_p = ensure_vision_asd_weights(models_root() / "tbdub_student")
    denoiser = _ResembleDenoiser(den_p, device="cuda:0")
    return sep1, sep2, denoiser


def _apply_vocal_snr_reference_gate(
    dry_vox_wav,
    combined_bg,
    sr: int,
    *,
    frame_ms: float = 50.0,
    min_snr_db: float = 6.0,
    min_vocal_db: float = -52.0,
    fade_ms: float = 15.0,
):
    """Apply a click-free 50 ms vocal-vs-BG SNR gate to the reference vocal stem.

    Keeps frames where `vocal_db - bg_db >= +6 dB` (and `vocal_db >= -52 dBFS`) so residual
    camera shutters, crowd bursts, or music bleed never pollute OpenVoice v2 / Fish Audio
    reference clips or the 10 Hz loudness envelope. Never touches `combined_bg` or the final mix.
    Falls back cleanly (+3 dB, then ungated) if a scene is continuously below threshold so a
    speaker's only reference is never wiped out.
    """
    import numpy as np

    vox = np.asarray(dry_vox_wav, dtype=np.float32)
    bg = np.asarray(combined_bg, dtype=np.float32)
    n = min(len(vox), len(bg))
    if n == 0 or sr <= 0:
        return vox, {"applied": False, "threshold_db": min_snr_db, "kept_active_pct": 100.0, "gated_active_frames": 0}

    vox_m = vox[:n].mean(axis=1) if vox.ndim > 1 else vox[:n]
    bg_m = bg[:n].mean(axis=1) if bg.ndim > 1 else bg[:n]

    hop = max(1, int(round(sr * (frame_ms / 1000.0))))
    n_frames = (n + hop - 1) // hop
    n_full = n // hop
    vox_db = np.empty(n_frames, dtype=np.float32)
    bg_db = np.empty(n_frames, dtype=np.float32)
    if n_full > 0:
        v_mat = vox_m[: n_full * hop].reshape(n_full, hop)
        b_mat = bg_m[: n_full * hop].reshape(n_full, hop)
        v_rms = np.sqrt(np.mean(v_mat * v_mat, axis=1, dtype=np.float64)) + 1e-12
        b_rms = np.sqrt(np.mean(b_mat * b_mat, axis=1, dtype=np.float64)) + 1e-12
        vox_db[:n_full] = np.maximum(-80.0, 20.0 * np.log10(v_rms)).astype(np.float32)
        bg_db[:n_full] = np.maximum(-80.0, 20.0 * np.log10(b_rms)).astype(np.float32)
    if n_full < n_frames:
        a = n_full * hop
        vr = float(np.sqrt(np.mean(vox_m[a:n].astype(np.float64) ** 2)) + 1e-12)
        br = float(np.sqrt(np.mean(bg_m[a:n].astype(np.float64) ** 2)) + 1e-12)
        vox_db[n_full] = max(-80.0, float(20.0 * math.log10(vr)))
        bg_db[n_full] = max(-80.0, float(20.0 * math.log10(br)))

    snr_db = vox_db - bg_db
    active = vox_db >= float(min_vocal_db)
    n_active = int(np.sum(active))
    if n_active == 0:
        return vox, {"applied": False, "threshold_db": min_snr_db, "kept_active_pct": 0.0, "gated_active_frames": 0}

    used_thresh = float(min_snr_db)
    keep = active & (snr_db >= used_thresh)
    if int(np.sum(keep)) < max(1, int(0.15 * n_active)):
        used_thresh = 3.0
        keep = active & (snr_db >= used_thresh)
        if int(np.sum(keep)) < max(1, int(0.15 * n_active)):
            return vox, {
                "applied": False,
                "reason": "low_snr_fallback_ungated",
                "threshold_db": used_thresh,
                "kept_active_pct": 100.0,
                "gated_active_frames": 0,
            }

    # Expand per-frame mask to samples and smooth with a click-free fade kernel
    sample_mask = np.repeat(keep.astype(np.float32), hop)[:n]
    fade_n = max(1, int(round(sr * (fade_ms / 1000.0))))
    if fade_n > 1 and n > fade_n:
        kernel = np.ones(fade_n, dtype=np.float32) / float(fade_n)
        sample_mask = np.convolve(sample_mask, kernel, mode="same").astype(np.float32)
        sample_mask = np.clip(sample_mask, 0.0, 1.0)

    out = vox.copy()
    if out.ndim > 1:
        out[:n] *= sample_mask[:, None]
    else:
        out[:n] *= sample_mask

    kept_active = int(np.sum(keep))
    gated_active = max(0, n_active - kept_active)
    mean_snr = float(np.mean(snr_db[keep])) if kept_active > 0 else 0.0
    return out, {
        "applied": True,
        "frame_ms": float(frame_ms),
        "threshold_db": round(used_thresh, 1),
        "active_frames": n_active,
        "kept_active_frames": kept_active,
        "gated_active_frames": gated_active,
        "kept_active_pct": round(100.0 * kept_active / float(n_active), 1),
        "mean_kept_snr_db": round(mean_snr, 1),
    }


def _run_stems_impl(
    source_audio_bytes: bytes,
    gpu_key: str = "RTX-5090",
    *,
    preloaded_seps: tuple | None = None,
    stage_job_id: str | None = None,
    return_flac_bg_only: bool = False,
    save_clean_vocals_16k_path: Path | None = None,
    save_clean_vocals_44k_path: Path | None = None,
) -> tuple[bytes, bytes, dict]:
    """3-Pass Surgical Audio Separation (BS-RoFormer Music -> RoFormer Crowd -> RoFormer Denoise) on GPU.

    Pass 3 separates continuous room/mic/cabin noise from foreground speech (`SDR 27.99 dB`),
    folding the real room ambience into `bg_stem` (eliminating pause noise-gate dropouts!) while
    preserving studio-clean dry vocals for Light-ASD and zero-hiss voice cloning.
    """
    import numpy as np
    import soundfile as sf
    from audio_separator.separator import Separator

    t0 = time.monotonic()
    stems_model_dir = models_root() / "audio_separator"
    bs = 16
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
        paths = [Path(f) if Path(f).is_absolute() else work_dir / f for f in files]
        for tag in tags:
            for p in paths:
                if tag in p.name.lower():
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
        denoiser: _ResembleDenoiser | None = None
        if preloaded_seps is not None:
            if len(preloaded_seps) >= 3:
                sep1, sep2, denoiser = preloaded_seps[0], preloaded_seps[1], preloaded_seps[2]
            else:
                sep1, sep2 = preloaded_seps[0], preloaded_seps[1]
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
            sep1.load_model(model_filename=MUSIC_STEM_CKPT)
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
            sep2.load_model(model_filename=CROWD_STEM_CKPT)
        # Use a clean neutral input filename for Pass 2 so Pass 1 "(Vocals)" tags never leak into Pass 2 filenames.
        p2_in = work / "pass2_in.wav"
        os.link(bs_vox, p2_in) if not p2_in.exists() else None
        p2_files = sep2.separate(str(p2_in))
        t_p2 = time.monotonic() - t2

        crowd_p = _find_stem(p2_files, p2_dir, ("(crowd)",))
        fg_vox_noisy_p = _find_stem(p2_files, p2_dir, ("(other)", "(no crowd)"))
        assert crowd_p is not None and fg_vox_noisy_p is not None

        # Pass 3: MIT Resemble-Enhance 44.1 kHz pure-PyTorch Speech Denoiser ->
        # complementary STFT mask cleanly separates studio dry speech from real cabin/room/fan noise!
        t3 = time.monotonic()
        if denoiser is None:
            _, _, den_p = ensure_vision_asd_weights(models_root() / "tbdub_student")
            denoiser = _ResembleDenoiser(den_p, device="cuda:0")
        music_wav, sr = _read_stereo_44k(bs_bg)
        crowd_wav, _ = _read_stereo_44k(crowd_p)
        noisy_vox_wav, _ = _read_stereo_44k(fg_vox_noisy_p)
        dry_vox_wav, room_noise_wav = denoiser.denoise_stereo(noisy_vox_wav, sr=sr)
        t_p3 = time.monotonic() - t3

        n = min(len(music_wav), len(crowd_wav), len(room_noise_wav), len(dry_vox_wav))
        music_wav = music_wav[:n]
        crowd_wav = crowd_wav[:n]
        room_noise_wav = room_noise_wav[:n]
        dry_vox_wav = dry_vox_wav[:n]

        music_db = _rms_db(music_wav)
        crowd_db = _rms_db(crowd_wav)
        room_noise_db = _rms_db(room_noise_wav)
        clean_vox_db = _rms_db(dry_vox_wav)

        # Keep natural recorded level (no dynamic AGC pumping); fold real extracted room/mic ambience
        # straight into `combined_bg` so speech pauses preserve real background ambience cleanly!
        crowd_scale = 0.70 if music_db < -34.0 else 1.0
        combined_bg = np.clip(music_wav + crowd_scale * crowd_wav + room_noise_wav, -0.98, 0.98).astype(np.float32)

        # 50 ms vocal-vs-BG SNR gate (+6 dB) on the reference/analysis vocal stem ONLY (never on `combined_bg`
        # or the final mix!) so residual shutters/music/crowd bleed never pollute voice-cloning references
        # or spike the 10 Hz original-vocal loudness envelope.
        ref_vox_wav, ref_snr_stats = _apply_vocal_snr_reference_gate(
            dry_vox_wav,
            combined_bg,
            sr,
            frame_ms=50.0,
            min_snr_db=6.0,
        )

        # 10 Hz (100 ms) RMS envelope in dBFS over SNR-gated clean vocals
        # so Stage 3 preserves exact original speaker loudness dynamics & vocal-to-BG balance.
        hop_10hz = max(1, int(round(sr * 0.1)))
        n_full_10 = len(ref_vox_wav) // hop_10hz
        vocals_rms_10hz_db: list[float] = []
        if n_full_10 > 0:
            r_mat = ref_vox_wav[: n_full_10 * hop_10hz].reshape(n_full_10, -1)
            r_rms = np.sqrt(np.mean(r_mat * r_mat, axis=1, dtype=np.float64)) + 1e-12
            vocals_rms_10hz_db.extend(
                [round(v, 1) for v in np.maximum(-80.0, 20.0 * np.log10(r_rms)).tolist()]
            )
        rem_start = n_full_10 * hop_10hz
        if rem_start < len(ref_vox_wav):
            seg_b = ref_vox_wav[rem_start:]
            b_rms = float(np.sqrt(np.mean(seg_b.astype(np.float64) ** 2)) + 1e-12)
            vocals_rms_10hz_db.append(round(max(-80.0, float(20.0 * math.log10(b_rms))), 1))
        if not vocals_rms_10hz_db:
            vocals_rms_10hz_db = [-80.0]

        dry_vox_p = work / "dry_vocals_44k.wav"
        sf.write(str(dry_vox_p), np.clip(dry_vox_wav, -0.99, 0.99), sr, subtype="PCM_16")
        if save_clean_vocals_44k_path is not None:
            save_clean_vocals_44k_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(save_clean_vocals_44k_path), np.clip(ref_vox_wav, -0.99, 0.99), sr, subtype="PCM_16")

        if save_clean_vocals_16k_path is not None:
            save_clean_vocals_16k_path.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(dry_vox_p),
                    "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                    str(save_clean_vocals_16k_path),
                ],
                check=True,
            )

        if return_flac_bg_only:
            bg_out = work / "bg_stem.flac"
            sf.write(str(bg_out), combined_bg, sr, format="FLAC", subtype="PCM_16")
            vox_bytes = b""
            bg_bytes = bg_out.read_bytes()
        else:
            bg_out = work / "bg_stem.wav"
            sf.write(str(bg_out), combined_bg, sr, subtype="PCM_16")
            vox_bytes = dry_vox_p.read_bytes()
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
            "pass3_denoise_s": round(t_p3, 2),
            "total_s": total_s,
            "music_rms_db": round(music_db, 2),
            "crowd_rms_db": round(crowd_db, 2),
            "room_noise_rms_db": round(room_noise_db, 2),
            "clean_vocals_rms_db": round(clean_vox_db, 2),
            "vocals_rms_10hz_db": vocals_rms_10hz_db,
            "ref_snr_gate": ref_snr_stats,
            "usd": round(total_s * (RTX5090_EST_USD_PER_HR / 3600.0), 5),
        },
    )
