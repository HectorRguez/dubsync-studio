"""Stage 1 (GPU) — 3-pass RoFormer + BF16 Resemble-Enhance stems."""

from __future__ import annotations

import math
import os
import subprocess
import tempfile
import time
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from libredub.gpu.weights import (
    CROWD_STEM_CKPT,
    MUSIC_STEM_CKPT,
    crowd_sep_mode,
    ensure_vision_asd_weights,
    models_root,
)

if TYPE_CHECKING:
    import numpy as np

# Pass 2 is skipped only when the vocal stem's pauses are both near-silent and far below its speech.
_CROWD_GATE_MAX_P20_DB = -52.0
_CROWD_GATE_MIN_SPREAD_DB = 28.0
_CROWD_GATE_MIN_CLIP_S = 3.0
_CROWD_GATE_EDGE_SILENCE_DB = -70.0


def _rms_envelope_db(wav_stereo: "np.ndarray", sr: int, fps: float = 25.0) -> list[float]:
    """Per-frame mono RMS (dBFS, floored at -120) of a float `[samples, channels]` signal."""
    import numpy as np

    win = max(1, int(round(sr / float(fps))))
    n_wins = len(wav_stereo) // win
    if n_wins <= 0:
        return []
    mono = wav_stereo[: n_wins * win].mean(axis=1, dtype=np.float32).reshape(n_wins, win)
    rms = np.sqrt(np.mean(mono * mono, axis=1, dtype=np.float64))
    return (20.0 * np.log10(np.maximum(rms, 1e-6))).tolist()


def _write_mono_16k_wav(wav_stereo: "np.ndarray", sr: int, out_path: Path) -> None:
    """Downmix a float `[samples, channels]` signal to a 16 kHz mono PCM16 WAV."""
    import numpy as np

    out_path.parent.mkdir(parents=True, exist_ok=True)
    mono = wav_stereo.mean(axis=1, dtype=np.float32)
    if sr != 44100:
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0",
                "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                str(out_path),
            ],
            input=mono.astype("<f4").tobytes(),
            check=True,
        )
        return

    import soundfile as sf
    from scipy.signal import resample_poly

    mono_16k = resample_poly(mono, 160, 441) if len(mono) else mono
    sf.write(str(out_path), np.clip(mono_16k, -1.0, 1.0), 16000, subtype="PCM_16")


def _should_run_crowd_pass(bs_vox_wav: "np.ndarray", sr: int) -> tuple[bool, dict]:
    """Decide whether the Pass-1 vocal stem needs Pass-2 crowd separation (`LIBREDUB_CROWD_SEP=auto|on|off`).

    `auto` skips Pass 2 only for recordings whose pauses drop to near-silence, judged on 200 ms RMS frames.
    Silent lead-in and lead-out are ignored, so padding around a noisy clip cannot pass for clean pauses.
    """
    import numpy as np

    mode = crowd_sep_mode()
    # Louder channel per frame, since a wide stereo crowd partly cancels in a mono downmix.
    env = np.max([_rms_envelope_db(bs_vox_wav[:, c : c + 1], sr, fps=5.0) for c in range(bs_vox_wav.shape[1])], axis=0)
    audible = np.flatnonzero(env > _CROWD_GATE_EDGE_SILENCE_DB)
    if len(audible):
        env = env[audible[0] : audible[-1] + 1]
    p20, p90 = (float(v) for v in np.percentile(env, (20, 90))) if len(env) else (-120.0, -120.0)

    if mode == "auto":
        clean = (
            len(env) / 5.0 >= _CROWD_GATE_MIN_CLIP_S
            and p20 < _CROWD_GATE_MAX_P20_DB
            and p90 - p20 >= _CROWD_GATE_MIN_SPREAD_DB
        )
        run = not clean
    else:
        run = mode == "on"
    return run, {
        "crowd_sep_mode": mode,
        "crowd_pass_skipped": not run,
        "bs_vox_p20_db": round(p20, 1),
        "bs_vox_p90_db": round(p90, 1),
    }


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


def _build_stems_separators() -> tuple:
    """Load BS-RoFormer Music + Mel-Band RoFormer Crowd + MIT Resemble-Enhance 44.1 kHz Denoiser onto GPU.

    The crowd entry depends on `LIBREDUB_CROWD_SEP`: a loaded separator (`on`), `None` (`off`), or a cached
    zero-argument loader (`auto`) so clean clips never download or load that checkpoint.
    """
    from audio_separator.separator import Separator

    def _load(ckpt: str):
        sep = Separator(
            output_dir=tempfile.gettempdir(),  # each job points it at its own work dir
            output_format="WAV",
            model_file_dir=str(models_root() / "audio_separator"),
            normalization_threshold=1.0,
            use_autocast=True,
            mdxc_params={
                "segment_size": 256,
                "override_model_segment_size": False,
                "batch_size": 16,
                "overlap": 2,
                "pitch_shift": 0,
            },
        )
        sep.load_model(model_filename=ckpt)
        return sep

    _, _, denoiser_ckpt = ensure_vision_asd_weights()
    mode = crowd_sep_mode()
    if mode == "off":
        crowd = None
    elif mode == "on":
        crowd = _load(CROWD_STEM_CKPT)
    else:
        crowd = lru_cache(maxsize=1)(lambda: _load(CROWD_STEM_CKPT))
    return _load(MUSIC_STEM_CKPT), crowd, _ResembleDenoiser(denoiser_ckpt, device="cuda:0")


def _run_stems_impl(
    source_media: Path,
    separators: tuple,
    *,
    clean_vocals_44k_path: Path,
    clean_vocals_16k_path: Path | None = None,
    asr_vocals_16k_path: Path | None = None,
    bg_wav_out_path: Path | None = None,
) -> tuple[bytes, dict]:
    """3-Pass Surgical Audio Separation (BS-RoFormer Music -> RoFormer Crowd -> RoFormer Denoise) on GPU.

    Pass 3 separates continuous room/mic/cabin noise from foreground speech (`SDR 27.99 dB`),
    folding the real room ambience into `bg_stem` (eliminating pause noise-gate dropouts!) while
    preserving studio-clean dry vocals for Light-ASD (16 kHz) and zero-hiss voice cloning (44.1 kHz).

    `separators` is `(music, crowd, denoiser)`, where `crowd` may be a separator, a zero-argument loader,
    or `None`. Pass 2 is skipped when `_should_run_crowd_pass` finds no crowd bed in the vocal stem.

    Returns `(bg_stem_flac, stats)`; `stats` carries the two loudness envelopes later stages need.
    With `bg_wav_out_path`, the background goes straight to that PCM16 WAV and the returned bytes are empty.
    """
    import numpy as np
    import soundfile as sf

    t0 = time.monotonic()
    sep1, sep2, denoiser = separators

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

    with tempfile.TemporaryDirectory(prefix="libredub_stems_") as tmp:
        work = Path(tmp)
        in_wav = work / "source_audio.wav"
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(source_media), "-vn",
                "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2",
                str(in_wav),
            ],
            check=True,
        )
        p1_dir = work / "p1"
        p2_dir = work / "p2"
        p1_dir.mkdir()
        p2_dir.mkdir()

        _set_sep_out_dir(sep1, p1_dir)

        t1 = time.monotonic()
        p1_files = sep1.separate(str(in_wav))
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
        bs_vox_wav, vox_sr = _read_stereo_44k(bs_vox)
        if asr_vocals_16k_path is not None:
            _write_mono_16k_wav(bs_vox_wav, vox_sr, asr_vocals_16k_path)

        run_crowd, crowd_stats = _should_run_crowd_pass(bs_vox_wav, vox_sr)
        if sep2 is None and run_crowd:
            # Built with LIBREDUB_CROWD_SEP=off: there is no crowd model to run.
            run_crowd = False
            crowd_stats.update(crowd_sep_mode="off", crowd_pass_skipped=True)

        t_p2 = 0.0
        if run_crowd:
            if not hasattr(sep2, "separate"):
                sep2 = sep2()
            _set_sep_out_dir(sep2, p2_dir)
            t2 = time.monotonic()
            # Use a clean neutral input filename for Pass 2 so Pass 1 "(Vocals)" tags never leak into Pass 2 filenames.
            p2_in = work / "pass2_in.wav"
            os.link(bs_vox, p2_in)
            p2_files = sep2.separate(str(p2_in))
            t_p2 = time.monotonic() - t2

            crowd_p = _find_stem(p2_files, p2_dir, ("(crowd)",))
            fg_vox_noisy_p = _find_stem(p2_files, p2_dir, ("(other)", "(no crowd)"))
            assert crowd_p is not None and fg_vox_noisy_p is not None
            crowd_wav, _ = _read_stereo_44k(crowd_p)
            noisy_vox_wav, _ = _read_stereo_44k(fg_vox_noisy_p)
        else:
            crowd_wav = np.zeros_like(bs_vox_wav)
            noisy_vox_wav = bs_vox_wav

        # Pass 3: MIT Resemble-Enhance 44.1 kHz pure-PyTorch Speech Denoiser ->
        # complementary STFT mask cleanly separates studio dry speech from real cabin/room/fan noise!
        t3 = time.monotonic()
        music_wav, sr = _read_stereo_44k(bs_bg)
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

        # 10 Hz (100 ms) RMS envelope in dBFS over Pass-3 denoised dry vocals
        # so Stage 3 preserves true speaker loudness dynamics even over loud cinema scores.
        hop_10hz = max(1, int(round(sr * 0.1)))
        n_full_10 = len(dry_vox_wav) // hop_10hz
        vocals_rms_10hz_db: list[float] = []
        if n_full_10 > 0:
            r_mat = dry_vox_wav[: n_full_10 * hop_10hz].reshape(n_full_10, -1)
            r_rms = np.sqrt(np.mean(r_mat * r_mat, axis=1, dtype=np.float64)) + 1e-12
            vocals_rms_10hz_db.extend(
                [round(v, 1) for v in np.maximum(-80.0, 20.0 * np.log10(r_rms)).tolist()]
            )
        rem_start = n_full_10 * hop_10hz
        if rem_start < len(dry_vox_wav):
            seg_b = dry_vox_wav[rem_start:]
            b_rms = float(np.sqrt(np.mean(seg_b.astype(np.float64) ** 2)) + 1e-12)
            vocals_rms_10hz_db.append(round(max(-80.0, float(20.0 * math.log10(b_rms))), 1))
        if not vocals_rms_10hz_db:
            vocals_rms_10hz_db = [-80.0]

        # Dry vocals alone, not `source - bg`: `combined_bg` may hold an attenuated crowd, whose remainder
        # would otherwise count as speech.
        vocal_env_25hz_db = _rms_envelope_db(dry_vox_wav, sr)

        clean_vocals_44k_path.parent.mkdir(parents=True, exist_ok=True)
        clean_vox_out = np.clip(dry_vox_wav, -0.99, 0.99)
        sf.write(str(clean_vocals_44k_path), clean_vox_out, sr, subtype="PCM_16")
        if clean_vocals_16k_path is not None:
            _write_mono_16k_wav(clean_vox_out, sr, clean_vocals_16k_path)

        if bg_wav_out_path is not None:
            bg_wav_out_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(bg_wav_out_path), combined_bg, sr, format="WAV", subtype="PCM_16")
            bg_bytes = b""
            bg_size = bg_wav_out_path.stat().st_size
        else:
            bg_out = work / "bg_stem.flac"
            sf.write(str(bg_out), combined_bg, sr, format="FLAC", subtype="PCM_16")
            bg_bytes = bg_out.read_bytes()
            bg_size = len(bg_bytes)

    return bg_bytes, {
        "bg_kb": round(bg_size / 1024.0, 1),
        **crowd_stats,
        "pass1_s": round(t_p1, 2),
        "pass2_s": round(t_p2, 2),
        "pass3_denoise_s": round(t_p3, 2),
        "total_s": round(time.monotonic() - t0, 2),
        "music_rms_db": round(music_db, 2),
        "crowd_rms_db": round(crowd_db, 2),
        "room_noise_rms_db": round(room_noise_db, 2),
        "clean_vocals_rms_db": round(clean_vox_db, 2),
        "vocals_rms_10hz_db": vocals_rms_10hz_db,
        "vocal_env_25hz_db": vocal_env_25hz_db,
    }
