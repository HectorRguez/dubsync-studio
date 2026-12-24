"""Stage 1 (GPU) — Light-ASD active speaker scorer and pipelined 25 fps decode || RetinaFace + OC-SORT."""

from __future__ import annotations

import math
import time
from pathlib import Path

from libredub.stage4_lipsync.gpu_composite import _smooth_track_bboxes

from libredub.stage1_prepare.gpu_faces import _RetinaFaceGPU
from libredub.stage1_prepare.gpu_tracking import (
    _interpolate_track_landmarks,
    _merge_scene_cuts,
    _track_shot_ocsort,
)

def _compute_mfcc_13(wav_16k_int16: "np.ndarray", sample_rate: int = 16000) -> "np.ndarray":
    """Pure NumPy/SciPy 13-dim MFCC matching `python_speech_features.mfcc(wav, 16000, numcep=13)`."""
    import numpy as np
    from scipy.fftpack import dct

    sig = np.asarray(wav_16k_int16, dtype=np.float64).reshape(-1)
    if sig.size < 400:
        sig = np.pad(sig, (0, 400 - sig.size))
    # Pre-emphasis (0.97)
    sig = np.append(sig[0], sig[1:] - 0.97 * sig[:-1])

    frame_len = int(round(0.025 * sample_rate))  # 400
    frame_step = int(round(0.010 * sample_rate))  # 160
    slen = sig.size
    num_frames = 1 if slen <= frame_len else 1 + int(math.ceil((slen - frame_len) / float(frame_step)))
    pad_len = int((num_frames - 1) * frame_step + frame_len)
    if pad_len > slen:
        sig = np.concatenate([sig, np.zeros(pad_len - slen, dtype=np.float64)])

    idx = (
        np.tile(np.arange(0, frame_len), (num_frames, 1))
        + np.tile(np.arange(0, num_frames * frame_step, frame_step), (frame_len, 1)).T
    )
    frames = sig[idx.astype(np.int32)]

    nfft = 512
    powspec = (1.0 / float(nfft)) * np.square(np.abs(np.fft.rfft(frames, nfft)))
    energy = np.sum(powspec, axis=1)
    energy = np.where(energy == 0.0, np.finfo(float).eps, energy)

    # 26 triangular Mel filterbanks [0..8000 Hz]
    nfilt = 26
    lowmel = 0.0
    highmel = 2595.0 * np.log10(1.0 + (sample_rate / 2.0) / 700.0)
    melpts = np.linspace(lowmel, highmel, nfilt + 2)
    hzpts = 700.0 * (10.0 ** (melpts / 2595.0) - 1.0)
    bins = np.floor((nfft + 1) * hzpts / float(sample_rate)).astype(np.int32)
    fbank = np.zeros((nfilt, nfft // 2 + 1), dtype=np.float64)
    for j in range(nfilt):
        for i in range(int(bins[j]), int(bins[j + 1])):
            fbank[j, i] = (i - bins[j]) / float(max(1, bins[j + 1] - bins[j]))
        for i in range(int(bins[j + 1]), int(bins[j + 2])):
            fbank[j, i] = (bins[j + 2] - i) / float(max(1, bins[j + 2] - bins[j + 1]))

    feat = np.dot(powspec, fbank.T)
    feat = np.where(feat == 0.0, np.finfo(float).eps, feat)
    feat = np.log(feat)
    feat = dct(feat, type=2, axis=1, norm="ortho")[:, :13]
    # Cepstral liftering (L=22) + replace c0 with log energy
    n_idx = np.arange(13, dtype=np.float64)
    lift = 1.0 + (22.0 / 2.0) * np.sin(np.pi * n_idx / 22.0)
    feat *= lift
    feat[:, 0] = np.log(energy)
    return feat.astype(np.float32)


class _LightASDScorer:
    """Pure-PyTorch Light-ASD (CVPR 2023, MIT `Junhua-Liao/Light-ASD`, 4.17 MB) on GPU.

    Directly measures frame-by-frame lip-audio synchrony between every face track and the denoised
    foreground vocals stem (~0.2s on H100), returning positive logits for speaking faces and
    negative logits for silent listeners, bystanders, and cutaways.
    """

    def __init__(self, weights_path: Path, device: str = "cuda:0") -> None:
        import torch
        import torch.nn as nn

        class _AudioBlock(nn.Module):
            def __init__(self, ic: int, oc: int):
                super().__init__()
                self.relu = nn.ReLU()
                self.m_3 = nn.Conv2d(ic, oc, (3, 1), padding=(1, 0), bias=False)
                self.bn_m_3 = nn.BatchNorm2d(oc, momentum=0.01, eps=0.001)
                self.t_3 = nn.Conv2d(oc, oc, (1, 3), padding=(0, 1), bias=False)
                self.bn_t_3 = nn.BatchNorm2d(oc, momentum=0.01, eps=0.001)
                self.m_5 = nn.Conv2d(ic, oc, (5, 1), padding=(2, 0), bias=False)
                self.bn_m_5 = nn.BatchNorm2d(oc, momentum=0.01, eps=0.001)
                self.t_5 = nn.Conv2d(oc, oc, (1, 5), padding=(0, 2), bias=False)
                self.bn_t_5 = nn.BatchNorm2d(oc, momentum=0.01, eps=0.001)
                self.last = nn.Conv2d(oc, oc, (1, 1), padding=(0, 0), bias=False)
                self.bn_last = nn.BatchNorm2d(oc, momentum=0.01, eps=0.001)

            def forward(self, x):
                x3 = self.relu(self.bn_t_3(self.t_3(self.relu(self.bn_m_3(self.m_3(x))))))
                x5 = self.relu(self.bn_t_5(self.t_5(self.relu(self.bn_m_5(self.m_5(x))))))
                return self.relu(self.bn_last(self.last(x3 + x5)))

        class _VisualBlock(nn.Module):
            def __init__(self, ic: int, oc: int, is_down: bool = False):
                super().__init__()
                self.relu = nn.ReLU()
                st = (1, 2, 2) if is_down else (1, 1, 1)
                self.s_3 = nn.Conv3d(ic, oc, (1, 3, 3), stride=st, padding=(0, 1, 1), bias=False)
                self.bn_s_3 = nn.BatchNorm3d(oc, momentum=0.01, eps=0.001)
                self.t_3 = nn.Conv3d(oc, oc, (3, 1, 1), padding=(1, 0, 0), bias=False)
                self.bn_t_3 = nn.BatchNorm3d(oc, momentum=0.01, eps=0.001)
                self.s_5 = nn.Conv3d(ic, oc, (1, 5, 5), stride=st, padding=(0, 2, 2), bias=False)
                self.bn_s_5 = nn.BatchNorm3d(oc, momentum=0.01, eps=0.001)
                self.t_5 = nn.Conv3d(oc, oc, (5, 1, 1), padding=(2, 0, 0), bias=False)
                self.bn_t_5 = nn.BatchNorm3d(oc, momentum=0.01, eps=0.001)
                self.last = nn.Conv3d(oc, oc, (1, 1, 1), padding=(0, 0, 0), bias=False)
                self.bn_last = nn.BatchNorm3d(oc, momentum=0.01, eps=0.001)

            def forward(self, x):
                x3 = self.relu(self.bn_t_3(self.t_3(self.relu(self.bn_s_3(self.s_3(x))))))
                x5 = self.relu(self.bn_t_5(self.t_5(self.relu(self.bn_s_5(self.s_5(x))))))
                return self.relu(self.bn_last(self.last(x3 + x5)))

        class _VisualEncoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.block1 = _VisualBlock(1, 32, is_down=True)
                self.pool1 = nn.MaxPool3d((1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
                self.block2 = _VisualBlock(32, 64)
                self.pool2 = nn.MaxPool3d((1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
                self.block3 = _VisualBlock(64, 128)
                self.maxpool = nn.AdaptiveMaxPool2d((1, 1))

            def forward(self, x):
                x = self.block3(self.pool2(self.block2(self.pool1(self.block1(x)))))
                x = x.transpose(1, 2)
                b, t, c, w, h = x.shape
                return self.maxpool(x.reshape(b * t, c, w, h)).view(b, t, c)

        class _AudioEncoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.block1 = _AudioBlock(1, 32)
                self.pool1 = nn.MaxPool3d((1, 1, 3), stride=(1, 1, 2), padding=(0, 0, 1))
                self.block2 = _AudioBlock(32, 64)
                self.pool2 = nn.MaxPool3d((1, 1, 3), stride=(1, 1, 2), padding=(0, 0, 1))
                self.block3 = _AudioBlock(64, 128)

            def forward(self, x):
                x = self.block3(self.pool2(self.block2(self.pool1(self.block1(x)))))
                return torch.mean(x, dim=2, keepdim=True).squeeze(2).transpose(1, 2)

        class _BGRU(nn.Module):
            def __init__(self, channel: int = 128):
                super().__init__()
                self.gru_forward = nn.GRU(channel, channel, num_layers=1, bidirectional=False, bias=True, batch_first=True)
                self.gru_backward = nn.GRU(channel, channel, num_layers=1, bidirectional=False, bias=True, batch_first=True)
                self.gelu = nn.GELU()

            def forward(self, x):
                x, _ = self.gru_forward(x)
                x = self.gelu(x)
                x = torch.flip(x, dims=[1])
                x, _ = self.gru_backward(x)
                x = torch.flip(x, dims=[1])
                return self.gelu(x)

        class _ASDModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.visualEncoder = _VisualEncoder()
                self.audioEncoder = _AudioEncoder()
                self.GRU = _BGRU(128)

            def forward_av(self, a_feat, v_feat):
                x_a = self.audioEncoder(a_feat.unsqueeze(1).transpose(2, 3))
                b, t, h, w = v_feat.shape
                x_v = (v_feat.view(b, 1, t, h, w) / 255.0 - 0.4161) / 0.1688
                x_v = self.visualEncoder(x_v)
                t_min = min(x_a.shape[1], x_v.shape[1])
                x = self.GRU(x_a[:, :t_min] + x_v[:, :t_min])
                return x.reshape(-1, 128)

        class _LossAV(nn.Module):
            def __init__(self):
                super().__init__()
                self.FC = nn.Linear(128, 2)

            def forward(self, x):
                return self.FC(x)[:, 1]

        class _ASDWrap(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = _ASDModel()
                self.lossAV = _LossAV()

        self.device = device if torch.cuda.is_available() else "cpu"
        self.net = _ASDWrap().to(self.device)
        sd = torch.load(str(weights_path), map_location=self.device, weights_only=False)
        own = self.net.state_dict()
        loaded = 0
        for name, param in sd.items():
            if name in own and own[name].shape == param.shape:
                own[name].copy_(param)
                loaded += 1
        if loaded < 40:
            raise RuntimeError(f"Light-ASD checkpoint mismatch: loaded only {loaded} tensors from {weights_path}")
        self.net.eval()

    def score_track(self, audio_mfcc_shot: "np.ndarray", video_gray_112: "np.ndarray") -> list[float]:
        """Score one track `[T, 112, 112]` uint8 against aligned MFCC `[4*T, 13]` -> per-frame logits."""
        import numpy as np
        import torch

        t_vid = int(video_gray_112.shape[0])
        t_aud = int(audio_mfcc_shot.shape[0]) // 4
        t_len = min(t_vid, t_aud)
        if t_len < 2:
            return [0.0] * t_vid

        aud = audio_mfcc_shot[: t_len * 4]
        vid = video_gray_112[:t_len]
        dur_scores: list[np.ndarray] = []

        with torch.inference_mode():
            use_cuda = str(self.device).startswith("cuda")
            for dur_s in (1, 2, 4):
                step_v = dur_s * 25
                step_a = dur_s * 100
                n_chunks = int(math.ceil(t_len / float(step_v)))
                full_v: list[np.ndarray] = []
                full_a: list[np.ndarray] = []
                tail_v: np.ndarray | None = None
                tail_a: np.ndarray | None = None
                for ci in range(n_chunks):
                    v_sl = vid[ci * step_v : (ci + 1) * step_v]
                    a_sl = aud[ci * step_a : (ci + 1) * step_a]
                    if v_sl.shape[0] < 1 or a_sl.shape[0] < 4:
                        continue
                    if v_sl.shape[0] == step_v and a_sl.shape[0] == step_a:
                        full_v.append(v_sl)
                        full_a.append(a_sl)
                    else:
                        tail_v, tail_a = v_sl, a_sl

                chunk_out: list[np.ndarray] = []
                if full_v:
                    t_a = torch.from_numpy(np.stack(full_a, axis=0)).float().to(self.device, non_blocking=True)
                    t_v = torch.from_numpy(np.stack(full_v, axis=0)).float().to(self.device, non_blocking=True)
                    if use_cuda:
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            feat = self.net.model.forward_av(t_a, t_v)
                            sc = self.net.lossAV(feat).float()
                    else:
                        feat = self.net.model.forward_av(t_a, t_v)
                        sc = self.net.lossAV(feat)
                    chunk_out.append(sc.cpu().numpy().reshape(-1))
                if tail_v is not None and tail_a is not None:
                    t_a = torch.from_numpy(tail_a).float().unsqueeze(0).to(self.device, non_blocking=True)
                    t_v = torch.from_numpy(tail_v).float().unsqueeze(0).to(self.device, non_blocking=True)
                    if use_cuda:
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            feat = self.net.model.forward_av(t_a, t_v)
                            sc = self.net.lossAV(feat).float()
                    else:
                        feat = self.net.model.forward_av(t_a, t_v)
                        sc = self.net.lossAV(feat)
                    chunk_out.append(sc.cpu().numpy().reshape(-1))
                if chunk_out:
                    cat = np.concatenate(chunk_out)[:t_len]
                    if len(cat) < t_len:
                        cat = np.pad(cat, (0, t_len - len(cat)), mode="edge")
                    dur_scores.append(cat)

        if not dur_scores:
            return [0.0] * t_vid
        mean_sc = np.mean(np.stack(dur_scores, axis=0), axis=0)
        # Light 5-frame smoothing matches Columbia_test.py visualization
        if len(mean_sc) >= 5:
            ker = np.ones(5, dtype=np.float32) / 5.0
            mean_sc = np.convolve(np.pad(mean_sc, 2, mode="edge"), ker, mode="valid")
        if len(mean_sc) < t_vid:
            mean_sc = np.pad(mean_sc, (0, t_vid - len(mean_sc)), mode="edge")
        return [round(float(v), 3) for v in mean_sc[:t_vid].tolist()]


def _extract_tracks_and_asd_gpu(
    video_25fps_path: str,
    retinaface: _RetinaFaceGPU,
    light_asd: _LightASDScorer | None = None,
    clean_vocals_16k_path: Path | None = None,
    *,
    batch_size: int = 64,
    fps: float = 25.0,
    wait_clean_vocals_fn=None,
) -> dict:
    """Single-model 25 fps GPU RetinaFace-R34 (pipelined decode||GPU bs=64) + OC-SORT + Light-ASD."""
    import io
    import queue
    import threading
    import wave
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw
    from scipy.signal import medfilt

    t0 = time.monotonic()
    cap0 = cv2.VideoCapture(video_25fps_path)
    full_w = int(cap0.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    full_h = int(cap0.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    cap0.release()

    # Pass 1: Pipelined background CPU decode + det resize + 96x54 cut thumbnails || GPU RetinaFace-R34 (bs=64)
    t_det0 = time.monotonic()
    raw_cuts: list[int] = []
    cand_diffs: list[tuple[int, float]] = []
    all_frame_faces: list[list[tuple]] = []
    frame_q: queue.Queue = queue.Queue(maxsize=4)
    reader_err: list[BaseException] = []
    det_w, det_h = retinaface.detect_dims(full_w, full_h)
    need_resize = (det_w != full_w or det_h != full_h)

    def _decode_worker() -> None:
        cap = cv2.VideoCapture(video_25fps_path)
        prev_thumb = None
        buf: list[np.ndarray] = []
        f_idx = 0
        try:
            while True:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                det_fr = cv2.resize(bgr, (det_w, det_h), interpolation=cv2.INTER_AREA) if need_resize else bgr
                cur_thumb = cv2.resize(det_fr, (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)
                if prev_thumb is not None:
                    dv = float(np.mean(np.abs(cur_thumb - prev_thumb)))
                    if dv > 14.0:
                        raw_cuts.append(f_idx)
                    if dv > 7.5:
                        cand_diffs.append((f_idx, dv))
                prev_thumb = cur_thumb
                buf.append(det_fr)
                if len(buf) >= batch_size:
                    frame_q.put(buf)
                    buf = []
                f_idx += 1
            if buf:
                frame_q.put(buf)
        except BaseException as exc:
            reader_err.append(exc)
        finally:
            cap.release()
            frame_q.put(None)

    dec_thread = threading.Thread(target=_decode_worker, daemon=True)
    dec_thread.start()
    while True:
        chunk = frame_q.get()
        if chunk is None:
            break
        all_frame_faces.extend(retinaface.detect_batch(chunk, full_w=full_w, full_h=full_h))
    dec_thread.join()
    if reader_err:
        raise reader_err[0]
    n_frames = len(all_frame_faces)
    t_det = time.monotonic() - t_det0

    cuts = _merge_scene_cuts(raw_cuts, cand_diffs, all_frame_faces, n_frames, full_w, frame_stride=1, min_cut_gap=8)
    shot_bounds = [(cuts[i], cuts[i + 1] if i + 1 < len(cuts) else n_frames) for i in range(len(cuts))]

    # Pass 2: Standard 25 fps OC-SORT tracking inside each shot
    t_trk0 = time.monotonic()
    shot_tracks_raw: list[dict] = []
    multiface_shots = 0
    for shot_id, (s0, s1) in enumerate(shot_bounds):
        slen = s1 - s0
        if slen < 4:
            shot_tracks_raw.append({"shot_id": shot_id, "s0": s0, "s1": s1, "tracks": []})
            continue
        valid_tracks = _track_shot_ocsort(all_frame_faces, s0, s1, full_w)
        if len(valid_tracks) >= 2:
            multiface_shots += 1
        shot_tracks_raw.append({"shot_id": shot_id, "s0": s0, "s1": s1, "tracks": valid_tracks})
    t_trk = time.monotonic() - t_trk0

    # Precompute 13-dim MFCC over the full denoised 16 kHz vocals track ONCE (~0.05s)
    if wait_clean_vocals_fn is not None:
        clean_vocals_16k_path = wait_clean_vocals_fn()
    full_mfcc = None
    if light_asd is not None and clean_vocals_16k_path is not None and clean_vocals_16k_path.exists():
        with wave.open(str(clean_vocals_16k_path), "rb") as wf:
            sr_v = wf.getframerate()
            pcm_i16 = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
            if wf.getnchannels() > 1:
                pcm_i16 = pcm_i16.reshape(-1, wf.getnchannels()).mean(axis=1).astype(np.int16)
        full_mfcc = _compute_mfcc_13(pcm_i16, sample_rate=sr_v)

    # Pass 3: Single sequential decode for Light-ASD 112x112 grayscale crops + 320x180 fallback thumbnails
    t_asd0 = time.monotonic()
    palette = [(0, 230, 255), (80, 255, 110), (255, 165, 0), (255, 80, 220), (255, 235, 60)]
    cell_w, img_h = 320, 180
    sx_t = cell_w / float(max(1, full_w))
    sy_t = img_h / float(max(1, full_h))
    crop_scale = 0.40

    shots_out: list[dict] = []
    asd_tracks_scored = 0

    # Prefetch face-bearing shot frames in a background decoder thread overlapped with GPU Light-ASD!
    shot_q: queue.Queue = queue.Queue(maxsize=2)
    shot_err: list[BaseException] = []

    def _shot_decode_worker() -> None:
        cap2 = cv2.VideoCapture(video_25fps_path)
        cur_f = 0
        try:
            for sh in shot_tracks_raw:
                if not sh["tracks"]:
                    shot_q.put((sh, None))
                    continue
                s0, s1 = int(sh["s0"]), int(sh["s1"])
                while cur_f < s0:
                    if not cap2.grab():
                        break
                    cur_f += 1
                shot_bgrs: list[np.ndarray] = []
                while cur_f < s1:
                    ok, fr = cap2.read()
                    if not ok or fr is None:
                        break
                    shot_bgrs.append(fr)
                    cur_f += 1
                shot_q.put((sh, shot_bgrs))
        except BaseException as exc:
            shot_err.append(exc)
        finally:
            cap2.release()
            shot_q.put(None)

    shot_thread = threading.Thread(target=_shot_decode_worker, daemon=True)
    shot_thread.start()

    while True:
        item = shot_q.get()
        if item is None:
            break
        sh, shot_bgrs = item
        s0, s1 = int(sh["s0"]), int(sh["s1"])
        slen = max(1, s1 - s0)
        trs = sh["tracks"]
        if not trs:
            shots_out.append(
                {
                    "shot_id": sh["shot_id"],
                    "s0": s0,
                    "s1": s1,
                    "keyframe_idx": (s0 + s1) // 2,
                    "keyframe_jpg": b"",
                    "tracks": [],
                }
            )
            continue
        if not shot_bgrs:
            continue
        actual_slen = len(shot_bgrs)
        xs = np.arange(actual_slen, dtype=np.float32)

        built_xyxy: list[np.ndarray] = []
        built_bboxes: list[list[list[int]]] = []
        built_landmarks: list[list[list[list[float]]] | None] = []
        obs_ranges: list[list[int]] = []
        for tr in trs:
            obs_idx = np.array(sorted(k for k in tr["obs"].keys() if 0 <= k < actual_slen), dtype=np.int32)
            if len(obs_idx) == 0:
                obs_idx = np.array([0], dtype=np.int32)
                xyxy_obs = np.array([[0.0, 0.0, 64.0, 64.0]], dtype=np.float32)
            else:
                xyxy_obs = np.array([tr["obs"][int(i)][2:6] for i in obs_idx], dtype=np.float32)
            xyxy = np.empty((actual_slen, 4), dtype=np.float32)
            for c in range(4):
                xyxy[:, c] = np.interp(xs, obs_idx, xyxy_obs[:, c])
            built_xyxy.append(xyxy)
            built_bboxes.append(_smooth_track_bboxes(xyxy, full_w, full_h, 0))
            built_landmarks.append(_interpolate_track_landmarks(tr["obs"], actual_slen))
            obs_ranges.append([int(obs_idx[0]), int(obs_idx[-1])])

        # Score every track in this shot with Light-ASD (ROI crop first -> pad only border pixels, ~50x less RAM traffic!)
        shot_grays: list[np.ndarray | None] = [None] * actual_slen
        asd_by_track: list[list[float]] = []
        for tid, xyxy in enumerate(built_xyxy):
            if light_asd is None or full_mfcc is None:
                asd_by_track.append([])
                continue
            r0, r1 = obs_ranges[tid][0], obs_ranges[tid][1]
            span_n = max(1, r1 - r0 + 1)
            sub_xy = xyxy[r0 : r1 + 1]
            cx_arr = 0.5 * (sub_xy[:, 0] + sub_xy[:, 2])
            cy_arr = 0.5 * (sub_xy[:, 1] + sub_xy[:, 3])
            s_arr = 0.5 * np.maximum(sub_xy[:, 2] - sub_xy[:, 0], sub_xy[:, 3] - sub_xy[:, 1])
            k_med = min(13, span_n if span_n % 2 == 1 else max(1, span_n - 1))
            if k_med >= 3:
                cx_arr = medfilt(cx_arr, kernel_size=k_med)
                cy_arr = medfilt(cy_arr, kernel_size=k_med)
                s_arr = medfilt(s_arr, kernel_size=k_med)

            crops_112 = np.empty((span_n, 112, 112), dtype=np.uint8)
            for k in range(span_n):
                fi_rel = r0 + k
                fr_gray = shot_grays[fi_rel]
                if fr_gray is None:
                    fr_gray = cv2.cvtColor(shot_bgrs[fi_rel], cv2.COLOR_BGR2GRAY)
                    shot_grays[fi_rel] = fr_gray
                fh, fw = fr_gray.shape
                bs = max(8.0, float(s_arr[k]))
                cy_k = float(cy_arr[k])
                cx_k = float(cx_arr[k])
                y1c = int(round(cy_k - bs))
                y2c = max(y1c + 2, int(round(cy_k + bs * (1.0 + 2.0 * crop_scale))))
                x1c = int(round(cx_k - bs * (1.0 + crop_scale)))
                x2c = max(x1c + 2, int(round(cx_k + bs * (1.0 + crop_scale))))
                sy1, sy2 = max(0, y1c), min(fh, y2c)
                sx1, sx2 = max(0, x1c), min(fw, x2c)
                if sy1 == y1c and sy2 == y2c and sx1 == x1c and sx2 == x2c:
                    roi = fr_gray[sy1:sy2, sx1:sx2]
                elif sy2 > sy1 and sx2 > sx1:
                    roi = cv2.copyMakeBorder(
                        fr_gray[sy1:sy2, sx1:sx2],
                        sy1 - y1c,
                        y2c - sy2,
                        sx1 - x1c,
                        x2c - sx2,
                        cv2.BORDER_CONSTANT,
                        value=110,
                    )
                else:
                    roi = np.full((max(2, y2c - y1c), max(2, x2c - x1c)), 110, dtype=np.uint8)
                face224 = cv2.resize(roi, (224, 224), interpolation=cv2.INTER_LINEAR)
                crops_112[k] = face224[56:168, 56:168]

            mfcc_start = (s0 + r0) * 4
            mfcc_end = mfcc_start + span_n * 4
            if mfcc_end <= len(full_mfcc):
                aud_slice = full_mfcc[mfcc_start:mfcc_end]
            else:
                avail_sl = full_mfcc[min(len(full_mfcc), mfcc_start) :]
                pad_n = max(0, span_n * 4 - len(avail_sl))
                aud_slice = np.vstack([avail_sl, np.zeros((pad_n, 13), dtype=np.float32)]) if len(avail_sl) else np.zeros((span_n * 4, 13), dtype=np.float32)

            sub_scores = light_asd.score_track(aud_slice, crops_112)
            # Expand to full shot length [0..actual_slen-1] with -4.0 outside observed frames
            full_sc = [-4.0] * actual_slen
            for k, val in enumerate(sub_scores):
                if r0 + k < actual_slen:
                    full_sc[r0 + k] = val
            asd_by_track.append(full_sc)
            asd_tracks_scored += 1

        # Pick clean keyframe (frame where max tracks are observed, preferring middle) for fallback Vision sheet
        best_rel = actual_slen // 2
        best_cnt = -1
        for cand_r in range(0, actual_slen, max(1, actual_slen // 20)):
            cnt = sum(1 for r0, r1 in obs_ranges if r0 <= cand_r <= r1)
            if cnt > best_cnt:
                best_cnt = cnt
                best_rel = cand_r
        kf_idx = s0 + best_rel

        out_tracks: list[dict] = []
        for tid, tr in enumerate(trs):
            xyxy = built_xyxy[tid]
            sc_list = asd_by_track[tid]
            r0, r1 = obs_ranges[tid]
            obs_sc = sc_list[r0 : r1 + 1] if sc_list else []
            asd_mean = round(float(np.mean(obs_sc)), 3) if obs_sc else None
            asd_p75 = round(float(np.percentile(obs_sc, 75)), 3) if obs_sc else None
            track_entry = {
                "track_id": tid,
                "cx_norm": round(float(tr["cx"]) / max(1.0, float(full_w)), 4),
                "area": round(float(np.mean((xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1]))), 1),
                "bboxes": built_bboxes[tid],
                "keyframe_box": [round(float(v), 1) for v in xyxy[best_rel].tolist()],
                "obs_range": [r0, r1],
                "asd_scores": sc_list,
                "asd_mean": asd_mean,
                "asd_p75": asd_p75,
            }
            if built_landmarks[tid] is not None:
                track_entry["landmarks"] = built_landmarks[tid]
            out_tracks.append(track_entry)

        # Render compact 320x180 JPEG fallback thumbnail with T0/T1/T2 colored boxes
        thumb_rgb = cv2.cvtColor(cv2.resize(shot_bgrs[best_rel], (cell_w, img_h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(thumb_rgb)
        draw = ImageDraw.Draw(pil_img)
        for tr_d in out_tracks:
            tid = int(tr_d["track_id"])
            col = palette[tid % len(palette)]
            bx1, by1, bx2, by2 = tr_d["keyframe_box"]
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

        shots_out.append(
            {
                "shot_id": sh["shot_id"],
                "s0": s0,
                "s1": s0 + actual_slen,
                "keyframe_idx": kf_idx,
                "keyframe_jpg": buf.getvalue(),
                "tracks": out_tracks,
            }
        )

    shot_thread.join()
    if shot_err:
        raise shot_err[0]
    t_asd = time.monotonic() - t_asd0
    t_tot = time.monotonic() - t0
    frames_with_faces = sum(1 for f in all_frame_faces if any(float(x[6]) >= 0.55 for x in f))
    return {
        "total_frames": n_frames,
        "width": full_w,
        "height": full_h,
        "fps": float(fps),
        "shot_bounds": [[a, b] for a, b in shot_bounds],
        "cut_indices": cuts,
        "shots": shots_out,
        "stats": {
            "tracker": "retinaface_r34_25fps_ocsort_lightasd",
            "detector_provider": retinaface.provider,
            "frames": n_frames,
            "sampled_face_frames": frames_with_faces,
            "scene_cuts": len(cuts) - 1,
            "multiface_shots": multiface_shots,
            "asd_tracks_scored": asd_tracks_scored,
            "det_s": round(t_det, 2),
            "ocsort_s": round(t_trk, 3),
            "asd_s": round(t_asd, 2),
            "track_total_s": round(t_tot, 2),
        },
    }

