"""Stage 3a (GPU) — MIT OpenVoice v2 native anchor timbre adaptation."""

from __future__ import annotations

import math
import sys
from pathlib import Path

OPENVOICE_TAU = 0.3


class _OpenVoiceV2Converter:
    """MIT-licensed OpenVoice v2 ToneColorConverter hosted directly inside LibreDubWorker (~131 MB VRAM).

    Gives each speaker's bundled native-language anchor the original actor's timbre; Drama 3 then clones
    from that anchor in the target language, so no source accent leaks in.
    """

    def __init__(self, repo_dir: Path, cfg_path: Path, ckpt_path: Path, *, device: str = "cuda:0") -> None:
        import json as _json
        import torch

        if str(repo_dir) not in sys.path:
            sys.path.insert(0, str(repo_dir))
        from openvoice.models import SynthesizerTrn

        self.device = device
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

    def _resample_1d(self, wav, orig_sr: int, target_sr: int) -> "torch.Tensor":
        import torch
        import torchaudio

        t = torch.as_tensor(wav, dtype=torch.float32, device=self.device)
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
    ) -> tuple[dict[str, bytes], dict]:
        """Adapt timbre of target-language anchor/TTS clips per speaker using clean denoised Stage 1 vocals."""
        import io as _io
        import numpy as np
        import soundfile as sf
        import torch

        ref_arr, ref_sr = sf.read(str(clean_vocals_wav), dtype="float32", always_2d=True)
        ref_mono = ref_arr.mean(axis=1)
        ref_len = len(ref_mono)

        converted_clips: dict[str, bytes] = {}
        speakers_skipped: dict[str, str] = {}

        for spk_id, clip_entries in clips_by_speaker.items():
            if not clip_entries:
                continue

            # 1. Slice speaker's clean non-overlapping denoised reference speech (up to 20 s)
            win_list = speaker_ref_windows.get(spk_id) or []
            ref_parts: list[np.ndarray] = []
            acc_s = 0.0
            for w in win_list:
                s0 = max(0, int(round(float(w[0]) * ref_sr)))
                s1 = min(ref_len, int(round(float(w[1]) * ref_sr)))
                if s1 - s0 < int(0.15 * ref_sr):
                    continue
                need = int(round((20.0 - acc_s) * ref_sr))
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

            if acc_s < 0.8:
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
                if src_acc_s < 20.0 and len(mono) >= int(0.15 * c_sr):
                    t22 = self._resample_1d(mono, int(c_sr), self.sr)
                    keep_n = min(t22.shape[0], int(round((20.0 - src_acc_s) * self.sr)))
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
                        tau=OPENVOICE_TAU,
                    )[0][0, 0]

                    out_44k = self._resample_1d(out_22k, self.sr, 44100).cpu().numpy()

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

                    ramp = np.linspace(0.0, 1.0, 352, dtype=np.float32)
                    out_44k[:352] *= ramp
                    out_44k[-352:] *= ramp[::-1]

                    buf = _io.BytesIO()
                    sf.write(buf, out_44k, 44100, format="FLAC", subtype="PCM_16")
                    converted_clips[clip_key] = buf.getvalue()

        return converted_clips, {"speakers_skipped": speakers_skipped}
