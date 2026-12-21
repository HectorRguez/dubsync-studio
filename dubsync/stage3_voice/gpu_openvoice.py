"""Stage 3a (GPU) — MIT OpenVoice v2 native anchor timbre adaptation."""

from __future__ import annotations

import gc
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from dubsync.config import RTX5090_EST_USD_PER_HR
from dubsync.gpu.weights import ensure_openvoice_v2_weights, models_root

class _OpenVoiceV2Converter:
    """MIT-licensed OpenVoice v2 ToneColorConverter hosted directly inside DubSyncWorker (~131 MB VRAM).

    Used in Setup B ("Hector's Hybrid") to convert ONE clean native target-language Gemini TTS
    anchor line per speaker into the original actor's vocal timbre (zero accent bleed!), which is
    then fed into Fish Audio Drama 3 for studio-quality same-language (target -> target) voice cloning.
    """

    def __init__(self, repo_dir: Path, cfg_path: Path, ckpt_path: Path, *, device: str = "cuda:0") -> None:
        import json as _json
        import torch

        if str(repo_dir) not in sys.path:
            sys.path.insert(0, str(repo_dir))
        from openvoice.models import SynthesizerTrn

        self.device = device if torch.cuda.is_available() else "cpu"
        raw_cfg = _json.loads(cfg_path.read_text(encoding="utf-8"))
        data_cfg = raw_cfg["data"]
        model_cfg = raw_cfg["model"]
        self.sr = int(data_cfg["sampling_rate"])  # 22050
        self.filter_length = int(data_cfg["filter_length"])  # 1024
        self.hop_length = int(data_cfg["hop_length"])  # 256
        self.win_length = int(data_cfg["win_length"])  # 1024
        n_speakers = int(data_cfg.get("n_speakers", 0))
        symbols = raw_cfg.get("symbols") or []

        self.model = SynthesizerTrn(
            len(symbols),
            self.filter_length // 2 + 1,
            n_speakers=n_speakers,
            **model_cfg,
        ).to(self.device)
        self.model.eval()
        ckpt = torch.load(str(ckpt_path), map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model"], strict=False)
        self._hann_win = torch.hann_window(self.win_length, device=self.device, dtype=torch.float32)
        print(f"[OpenVoiceV2] Loaded MIT ToneColorConverter on {self.device} (sr={self.sr})", flush=True)

    def _spectrogram(self, y: "torch.Tensor") -> "torch.Tensor":
        import torch
        import torch.nn.functional as F

        pad = (self.filter_length - self.hop_length) // 2
        if y.shape[-1] <= pad:
            y = F.pad(y, (0, pad - y.shape[-1] + 2))
        y_p = F.pad(y.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
        spec_c = torch.stft(
            y_p,
            self.filter_length,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self._hann_win,
            center=False,
            pad_mode="reflect",
            normalized=False,
            onesided=True,
            return_complex=True,
        )
        return torch.sqrt(spec_c.real.pow(2) + spec_c.imag.pow(2) + 1e-6)

    def _resample_1d(self, wav_np: "np.ndarray", orig_sr: int, target_sr: int) -> "torch.Tensor":
        import torch
        import torchaudio

        t = torch.from_numpy(wav_np.astype("float32", copy=False)).to(self.device)
        if orig_sr == target_sr:
            return t
        return torchaudio.functional.resample(t, orig_sr, target_sr, resampling_method="sinc_interp_kaiser")

    def _extract_se(self, wav_22k: "torch.Tensor") -> "torch.Tensor":
        import torch

        peak = float(wav_22k.abs().max().item())
        normed = (wav_22k / max(peak, 1e-5) * 0.90).unsqueeze(0)
        spec = self._spectrogram(normed)
        with torch.inference_mode():
            return self.model.ref_enc(spec.transpose(1, 2)).unsqueeze(-1).detach()

    def convert_speaker_clips(
        self,
        clean_vocals_wav: Path,
        speaker_ref_windows: dict[str, list[list[float]]],
        clips_by_speaker: dict[str, list[tuple[str, bytes]]],
        *,
        tau: float = 0.3,
        min_ref_s: float = 0.8,
        max_ref_s: float = 20.0,
    ) -> tuple[dict[str, bytes], dict]:
        """Adapt timbre of target-language anchor/TTS clips per speaker using clean denoised Stage 1 vocals."""
        import io as _io
        import numpy as np
        import soundfile as sf
        import torch

        t0 = time.monotonic()
        ref_arr, ref_sr = sf.read(str(clean_vocals_wav), dtype="float32", always_2d=True)
        ref_mono = ref_arr.mean(axis=1)
        ref_len = len(ref_mono)

        converted_clips: dict[str, bytes] = {}
        speakers_cloned: list[str] = []
        speakers_skipped: dict[str, str] = {}
        clips_converted = 0

        for spk_id, clip_entries in clips_by_speaker.items():
            if not clip_entries:
                continue

            # 1. Slice speaker's clean non-overlapping denoised reference speech (up to max_ref_s)
            win_list = speaker_ref_windows.get(spk_id) or []
            ref_parts: list[np.ndarray] = []
            acc_s = 0.0
            for w in win_list:
                if len(w) < 2:
                    continue
                s0 = max(0, int(round(float(w[0]) * ref_sr)))
                s1 = min(ref_len, int(round(float(w[1]) * ref_sr)))
                if s1 - s0 < int(0.15 * ref_sr):
                    continue
                need = int(round((max_ref_s - acc_s) * ref_sr))
                if need <= 0:
                    break
                piece = ref_mono[s0 : min(s1, s0 + need)].copy()
                fn = min(int(0.015 * ref_sr), len(piece) // 4)
                if fn >= 4:
                    ramp_r = np.linspace(0.0, 1.0, fn, dtype=np.float32)
                    piece[:fn] *= ramp_r
                    piece[-fn:] *= ramp_r[::-1]
                ref_parts.append(piece)
                acc_s += len(piece) / float(ref_sr)

            if not ref_parts or acc_s < min_ref_s:
                speakers_skipped[spk_id] = f"ref_too_short_{acc_s:.2f}s"
                continue

            ref_concat = np.concatenate(ref_parts, axis=0)
            ref_rms = float(np.sqrt(np.mean(ref_concat**2)) + 1e-12)
            ref_rms_db = float(20.0 * math.log10(ref_rms))
            if ref_rms_db < -58.0:
                speakers_skipped[spk_id] = f"ref_too_quiet_{ref_rms_db:.1f}dB"
                continue

            tgt_22k = self._resample_1d(ref_concat, ref_sr, self.sr)
            tgt_se = self._extract_se(tgt_22k)

            # 2. Decode source TTS clips & compute shared src_se over active speech
            decoded_clips: list[tuple[str, np.ndarray, int, float]] = []
            src_22k_parts: list[torch.Tensor] = []
            src_acc_s = 0.0
            for clip_key, raw_b in clip_entries:
                arr, c_sr = sf.read(_io.BytesIO(raw_b), dtype="float32", always_2d=True)
                mono = arr.mean(axis=1)
                orig_rms = float(np.sqrt(np.mean(mono**2)) + 1e-12)
                decoded_clips.append((clip_key, mono, int(c_sr), orig_rms))
                if src_acc_s < max_ref_s and len(mono) >= int(0.15 * c_sr):
                    t22 = self._resample_1d(mono, int(c_sr), self.sr)
                    keep_n = min(t22.shape[0], int(round((max_ref_s - src_acc_s) * self.sr)))
                    if keep_n > 0:
                        src_22k_parts.append(t22[:keep_n])
                        src_acc_s += keep_n / float(self.sr)

            if not src_22k_parts or src_acc_s < 0.3:
                speakers_skipped[spk_id] = "src_tts_too_short"
                continue

            src_se = self._extract_se(torch.cat(src_22k_parts, dim=0))

            # 3. Convert each clip preserving exact length, natural loudness, and clean fades
            with torch.inference_mode():
                for clip_key, mono, c_sr, orig_rms in decoded_clips:
                    if len(mono) < int(0.08 * c_sr):
                        continue
                    t22 = self._resample_1d(mono, c_sr, self.sr)
                    peak = float(t22.abs().max().item())
                    if peak < 1e-5:
                        continue
                    t22_norm = (t22 / peak * 0.90).unsqueeze(0)
                    spec = self._spectrogram(t22_norm)
                    spec_len = torch.LongTensor([spec.size(-1)]).to(self.device)
                    out_22k = self.model.voice_conversion(
                        spec,
                        spec_len,
                        sid_src=src_se,
                        sid_tgt=tgt_se,
                        tau=float(tau),
                    )[0][0, 0]

                    import torchaudio

                    out_44k = (
                        torchaudio.functional.resample(
                            out_22k.float(), self.sr, 44100, resampling_method="sinc_interp_kaiser"
                        )
                        .cpu()
                        .numpy()
                    )

                    target_len_44k = int(round(len(mono) * 44100.0 / float(c_sr)))
                    if len(out_44k) > target_len_44k:
                        out_44k = out_44k[:target_len_44k]
                    elif len(out_44k) < target_len_44k:
                        out_44k = np.pad(out_44k, (0, target_len_44k - len(out_44k)), mode="constant")

                    out_rms = float(np.sqrt(np.mean(out_44k**2)) + 1e-12)
                    gain = max(0.5, min(2.0, orig_rms / out_rms))
                    out_44k = out_44k * gain
                    out_pk = float(np.abs(out_44k).max())
                    if out_pk > 0.88:
                        out_44k = out_44k * (0.88 / out_pk)
                    out_44k = out_44k.astype(np.float32)

                    fade_n = min(352, len(out_44k) // 6)
                    if fade_n >= 4:
                        ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
                        out_44k[:fade_n] *= ramp
                        out_44k[-fade_n:] *= ramp[::-1]

                    buf = _io.BytesIO()
                    sf.write(buf, out_44k, 44100, format="FLAC", subtype="PCM_16")
                    converted_clips[clip_key] = buf.getvalue()
                    clips_converted += 1

            speakers_cloned.append(spk_id)

        wall_s = round(time.monotonic() - t0, 2)
        stats = {
            "engine": "openvoice_v2_mit",
            "convert_s": wall_s,
            "tau": float(tau),
            "speakers_cloned": speakers_cloned,
            "speakers_skipped": speakers_skipped,
            "clips_converted": clips_converted,
            "usd": round(wall_s * (RTX5090_EST_USD_PER_HR / 3600.0), 5),
        }
        return converted_clips, stats
_DRAMA3_INLINE_CUE_MAP: dict[str, str] = {
    "laugh": "[laugh]",
    "chuckle": "[chuckle]",
    "sigh": "[sigh]",
    "gasp": "[gasp]",
    "breath": "[breath]",
    "short pause": "[short pause]",
}
_DRAMA3_SCOPED_TAGS: frozenset[str] = frozenset({"whisper", "emphasis"})

