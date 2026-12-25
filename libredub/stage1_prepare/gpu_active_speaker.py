"""Stage 1 (GPU) — Light-ASD active speaker scorer and pipelined 25 fps decode || RetinaFace + OC-SORT."""

from __future__ import annotations

import math
import time
from pathlib import Path

from libredub.stage4_lipsync.gpu_composite import _smooth_track_bboxes

from libredub.stage1_prepare.gpu_faces import _landmarks_plausible, _RetinaFaceGPU
from libredub.stage1_prepare.gpu_tracking import (
    _interpolate_track_landmarks,
    _merge_scene_cuts,
    _track_shot_ocsort,
)

# Longest video (3 min at 25 fps) whose detector-size grayscale frames stay in RAM: ~1 GB at 640x352.
_MAX_RAM_GRAY_FRAMES = 4500
_TRACK_PALETTE = (
    (0, 230, 255),
    (80, 255, 110),
    (255, 165, 0),
    (255, 80, 220),
    (255, 235, 60),
    (150, 160, 255),
    (255, 110, 100),
    (240, 240, 240),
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


def _asd_crop_box(cx: float, cy: float, half: float, *, crop_scale: float = 0.40) -> tuple[int, int, int, int]:
    """Light-ASD face crop `(x1, y1, x2, y2)` in full-frame pixels; may extend past the frame."""
    half = max(8.0, float(half))
    y1 = int(round(cy - half))
    y2 = max(y1 + 2, int(round(cy + half * (1.0 + 2.0 * crop_scale))))
    x1 = int(round(cx - half * (1.0 + crop_scale)))
    x2 = max(x1 + 2, int(round(cx + half * (1.0 + crop_scale))))
    return x1, y1, x2, y2


def _asd_warp_matrix(box: tuple[int, int, int, int], sx: float, sy: float) -> "np.ndarray":
    """Affine map from a 112x112 Light-ASD input pixel to the pixel of a frame scaled by `(sx, sy)`.

    Same sampling as resizing `box` to 224x224 and taking the central 112x112, but `box` stays in full-frame
    pixels, so a half-size frame is sampled at the exact same place instead of at re-rounded coordinates.
    """
    import numpy as np

    x1, y1, x2, y2 = box
    ax, ay = (x2 - x1) / 224.0, (y2 - y1) / 224.0
    return np.array(
        [
            [ax * sx, 0.0, (x1 + 56.5 * ax) * sx - 0.5],
            [0.0, ay * sy, (y1 + 56.5 * ay) * sy - 0.5],
        ],
        dtype=np.float64,
    )


def _asd_crop_112(gray: "np.ndarray", box: tuple[int, int, int, int], full_w: int, full_h: int) -> "np.ndarray":
    """Sample one 112x112 Light-ASD input from a grayscale frame of any size (off-frame pixels become 110)."""
    import cv2

    fh, fw = gray.shape
    return cv2.warpAffine(
        gray,
        _asd_warp_matrix(box, fw / float(full_w), fh / float(full_h)),
        (112, 112),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=110,
    )


def _downscaled_gray(bgr: "np.ndarray") -> "np.ndarray":
    """Grayscale of a downscaled frame, sharpened back to about full-resolution contrast for Light-ASD.

    Downscaling softens faces, which raises Light-ASD logits by 0.3-1.3 (most on small faces): enough to push silent
    listeners over the fixed speaking threshold in `classify_shots_by_asd`. This unsharp mask cuts that to ~0.3.
    """
    import cv2

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.addWeighted(gray, 2.0, cv2.GaussianBlur(gray, (0, 0), 1.0), -1.0, 0.0)


def _pick_keyframe_rel(tracks_obs: list[dict[int, tuple]], obs_ranges: list[list[int]], slen: int) -> int:
    """Pick the shot-relative frame that best shows every tracked face.

    Most active tracks wins. Among ties inside the middle half of the shot: most faces really detected with plausible
    landmarks, then visible face area (within 10% counts as equal), then closest to the midpoint. When every tie is
    outside the middle half, the closest one to the midpoint wins.
    """
    mid = slen // 2
    active = [sum(1 for r0, r1 in obs_ranges if r0 <= k <= r1) for k in range(slen)]
    best = max(active, default=0)
    ties = [k for k in range(slen) if active[k] == best]
    if not ties:
        return mid
    central = [k for k in ties if 0.25 * slen <= k <= 0.75 * slen]
    if not central:
        return min(ties, key=lambda k: abs(k - mid))

    def _visible(k: int) -> tuple[int, float]:
        faces = [obs[k] for obs in tracks_obs if k in obs]
        valid = sum(1 for fc in faces if len(fc) < 8 or fc[7] is None or _landmarks_plausible(fc[2:6], fc[7]))
        area = sum((float(fc[4]) - float(fc[2])) * (float(fc[5]) - float(fc[3])) for fc in faces)
        return valid, area

    seen = {k: _visible(k) for k in central}
    most_valid = max(valid for valid, _ in seen.values())
    central = [k for k in central if seen[k][0] == most_valid]
    max_area = max(seen[k][1] for k in central)
    return min((k for k in central if seen[k][1] >= 0.90 * max_area), key=lambda k: abs(k - mid))


def _keyframe_dims(num_tracks: int) -> tuple[int, int]:
    """Keyframe JPEG size: the contact-sheet tile size, or larger when many faces share the shot."""
    return (640, 360) if num_tracks >= 4 else (512, 288)


def _layout_track_labels(
    face_boxes: list[tuple[int, int, int, int]],
    label_sizes: list[tuple[int, int]],
    img_w: int,
    img_h: int,
) -> list[tuple[int, int, int, int]]:
    """Place one label per face box, inside the image, off other labels and (when possible) off every face."""

    def _overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
        return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))

    placed: list[tuple[int, int, int, int]] = []
    for (x1, y1, x2, y2), (lw, lh) in zip(face_boxes, label_sizes):
        spots = [(x1, y1 - lh - 1), (x2 - lw, y1 - lh - 1), (x1, y2 + 2), (x2 - lw, y2 + 2), (x2 + 2, y1), (x1 - lw - 2, y1)]
        # Crowded faces: step further out above and below the box.
        for step in range(1, 5):
            spots += [(x1, y1 - (step + 1) * (lh + 1)), (x1, y2 + 2 + step * (lh + 1))]
        rects = []
        for lx, ly in spots:
            lx = max(0, min(img_w - lw, lx))
            ly = max(0, min(img_h - lh, ly))
            rects.append((lx, ly, lx + lw, ly + lh))
        # `min` keeps the first (closest) spot among equals; covering another label is worse than covering a face.
        placed.append(
            min(
                rects,
                key=lambda r: (sum(_overlap(r, p) for p in placed), sum(_overlap(r, f) for f in face_boxes)),
            )
        )
    return placed


def _render_keyframe_jpg(bgr: "np.ndarray", keyframe_boxes: list[list[float]], full_w: int, full_h: int) -> bytes:
    """Render a frame with `T0..Tn` face boxes as a JPEG sized by `_keyframe_dims`."""
    import io

    import cv2
    from PIL import Image, ImageDraw, ImageFont

    img_w, img_h = _keyframe_dims(len(keyframe_boxes))
    interp = cv2.INTER_AREA if bgr.shape[1] >= img_w else cv2.INTER_CUBIC
    pil_img = Image.fromarray(cv2.cvtColor(cv2.resize(bgr, (img_w, img_h), interpolation=interp), cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    font = ImageFont.load_default(size=16 if img_w >= 640 else 14)

    sx, sy = img_w / float(max(1, full_w)), img_h / float(max(1, full_h))
    face_boxes: list[tuple[int, int, int, int]] = []
    label_sizes: list[tuple[int, int]] = []
    for tid, (bx1, by1, bx2, by2) in enumerate(keyframe_boxes):
        x1 = max(1, min(img_w - 6, int(round(bx1 * sx))))
        y1 = max(1, min(img_h - 6, int(round(by1 * sy))))
        x2 = max(x1 + 4, min(img_w - 2, int(round(bx2 * sx))))
        y2 = max(y1 + 4, min(img_h - 2, int(round(by2 * sy))))
        face_boxes.append((x1, y1, x2, y2))
        _, _, tw, th = draw.textbbox((0, 0), f"T{tid}", font=font)
        label_sizes.append((int(math.ceil(tw)) + 6, int(math.ceil(th)) + 4))

    for tid, rect in enumerate(face_boxes):
        draw.rectangle(rect, outline=_TRACK_PALETTE[tid % len(_TRACK_PALETTE)], width=2)
    # Labels go last so that no neighbouring face box is drawn across one.
    for tid, (lx1, ly1, lx2, ly2) in enumerate(_layout_track_labels(face_boxes, label_sizes, img_w, img_h)):
        draw.rectangle((lx1, ly1, lx2 - 1, ly2 - 1), fill=(10, 12, 16))
        draw.text((lx1 + 3, ly1 + 1), f"T{tid}", fill=_TRACK_PALETTE[tid % len(_TRACK_PALETTE)], font=font)

    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=85, optimize=True)
    return buf.getvalue()


def _plan_shot(shot: dict, full_w: int, full_h: int) -> dict:
    """Interpolate a shot's tracks and choose its keyframe and Light-ASD crop boxes (no pixels needed)."""
    import numpy as np
    from scipy.signal import medfilt

    s0, slen = int(shot["s0"]), int(shot["s1"]) - int(shot["s0"])
    xs = np.arange(slen, dtype=np.float32)
    xyxys: list[np.ndarray] = []
    obs_ranges: list[list[int]] = []
    crop_boxes: list[list[tuple[int, int, int, int]]] = []
    for tr in shot["tracks"]:
        obs_idx = np.array(sorted(tr["obs"]), dtype=np.int32)
        xyxy_obs = np.array([tr["obs"][int(i)][2:6] for i in obs_idx], dtype=np.float32)
        xyxy = np.empty((slen, 4), dtype=np.float32)
        for c in range(4):
            xyxy[:, c] = np.interp(xs, obs_idx, xyxy_obs[:, c])
        r0, r1 = int(obs_idx[0]), int(obs_idx[-1])
        xyxys.append(xyxy)
        obs_ranges.append([r0, r1])

        sub = xyxy[r0 : r1 + 1]
        span_n = len(sub)
        cx_arr = 0.5 * (sub[:, 0] + sub[:, 2])
        cy_arr = 0.5 * (sub[:, 1] + sub[:, 3])
        half_arr = 0.5 * np.maximum(sub[:, 2] - sub[:, 0], sub[:, 3] - sub[:, 1])
        k_med = min(13, span_n if span_n % 2 == 1 else max(1, span_n - 1))
        if k_med >= 3:
            cx_arr = medfilt(cx_arr, kernel_size=k_med)
            cy_arr = medfilt(cy_arr, kernel_size=k_med)
            half_arr = medfilt(half_arr, kernel_size=k_med)
        crop_boxes.append(
            [_asd_crop_box(float(cx), float(cy), float(h)) for cx, cy, h in zip(cx_arr, cy_arr, half_arr)]
        )

    kf_rel = _pick_keyframe_rel([tr["obs"] for tr in shot["tracks"]], obs_ranges, slen)
    return {
        "xyxys": xyxys,
        "bboxes": [_smooth_track_bboxes(xyxy, full_w, full_h, 0) for xyxy in xyxys],
        "landmarks": [_interpolate_track_landmarks(tr["obs"], slen) for tr in shot["tracks"]],
        "obs_ranges": obs_ranges,
        "crop_boxes": crop_boxes,
        "kf_rel": kf_rel,
        "kf_idx": s0 + kf_rel,
    }


def _extract_tracks_and_asd_gpu(
    video_25fps_path: str,
    retinaface: _RetinaFaceGPU,
    light_asd: _LightASDScorer | None = None,
    clean_vocals_16k_path: Path | None = None,
    *,
    batch_size: int = 64,
    fps: float = 25.0,
    wait_clean_vocals_fn=None,
    max_ram_gray_frames: int = _MAX_RAM_GRAY_FRAMES,
) -> dict:
    """Single-model 25 fps GPU RetinaFace-R34 (pipelined decode||GPU bs=64) + OC-SORT + Light-ASD.

    Up to `max_ram_gray_frames` frames, the detection pass keeps detector-size grayscale frames in RAM, so Light-ASD
    needs no second decode and only one keyframe per shot is read back. Longer videos are streamed a second time.
    """
    import queue
    import threading
    import wave
    import cv2
    import numpy as np

    t0 = time.monotonic()
    cap0 = cv2.VideoCapture(video_25fps_path)
    full_w = int(cap0.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    full_h = int(cap0.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    n_frames_hint = int(cap0.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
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

    # None once the video proves too long (or when there is no Light-ASD to feed).
    ram_grays: list[np.ndarray] | None = (
        [] if light_asd is not None and n_frames_hint <= max_ram_gray_frames else None
    )

    def _decode_worker() -> None:
        nonlocal ram_grays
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
                if ram_grays is not None:
                    if f_idx < max_ram_gray_frames:
                        ram_grays.append(
                            _downscaled_gray(det_fr) if need_resize else cv2.cvtColor(det_fr, cv2.COLOR_BGR2GRAY)
                        )
                    else:
                        ram_grays = None  # the container under-reported its length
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
        valid_tracks = _track_shot_ocsort(all_frame_faces, s0, s1, full_w, full_h)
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

    # Pass 3: Light-ASD 112x112 crops (from RAM, or streamed for long videos) + one full-res keyframe per shot
    t_asd0 = time.monotonic()
    need_crops = light_asd is not None and full_mfcc is not None
    stream_crops = need_crops and ram_grays is None

    shots_out: list[dict] = []
    asd_tracks_scored = 0

    # Prepare each shot's pixels in a background thread overlapped with GPU Light-ASD. Only 112x112 crops and one
    # keyframe per shot are queued, so memory stays bounded even for a very long single shot.
    shot_q: queue.Queue = queue.Queue(maxsize=2)
    shot_err: list[BaseException] = []

    def _shot_pixels_worker() -> None:
        cap2 = cv2.VideoCapture(video_25fps_path)
        cur_f = 0
        try:
            for sh in shot_tracks_raw:
                if not sh["tracks"]:
                    shot_q.put((sh, None, [], None))
                    continue
                s0, s1 = int(sh["s0"]), int(sh["s1"])
                plan = _plan_shot(sh, full_w, full_h)
                crops: list[np.ndarray] = []
                if need_crops:
                    crops = [np.full((len(boxes), 112, 112), 110, dtype=np.uint8) for boxes in plan["crop_boxes"]]

                def _fill_crops(gray: np.ndarray, rel: int) -> None:
                    for tid, boxes in enumerate(plan["crop_boxes"]):
                        k = rel - plan["obs_ranges"][tid][0]
                        if 0 <= k < len(boxes):
                            crops[tid][k] = _asd_crop_112(gray, boxes[k], full_w, full_h)

                kf_bgr = None
                if stream_crops:
                    while cur_f < s0 and cap2.grab():
                        cur_f += 1
                    while cur_f < s1:
                        ok, fr = cap2.read()
                        if not ok or fr is None:
                            break
                        _fill_crops(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), cur_f - s0)
                        if cur_f == plan["kf_idx"]:
                            kf_bgr = fr
                        cur_f += 1
                else:
                    if need_crops:
                        for rel in range(s1 - s0):
                            _fill_crops(ram_grays[s0 + rel], rel)
                    cap2.set(cv2.CAP_PROP_POS_FRAMES, plan["kf_idx"])
                    ok, fr = cap2.read()
                    if ok and fr is not None:
                        kf_bgr = fr
                    elif ram_grays is not None:  # unseekable file: a soft gray keyframe beats none
                        kf_bgr = cv2.cvtColor(ram_grays[plan["kf_idx"]], cv2.COLOR_GRAY2BGR)
                shot_q.put((sh, plan, crops, kf_bgr))
        except BaseException as exc:
            shot_err.append(exc)
        finally:
            cap2.release()
            shot_q.put(None)

    shot_thread = threading.Thread(target=_shot_pixels_worker, daemon=True)
    shot_thread.start()

    while True:
        item = shot_q.get()
        if item is None:
            break
        sh, plan, crops, kf_bgr = item
        s0, s1 = int(sh["s0"]), int(sh["s1"])
        slen = s1 - s0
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
        # Score every track in this shot with Light-ASD
        asd_by_track: list[list[float]] = []
        for tid, (r0, r1) in enumerate(plan["obs_ranges"]):
            if not need_crops:
                asd_by_track.append([])
                continue
            span_n = r1 - r0 + 1
            mfcc_start = (s0 + r0) * 4
            mfcc_end = mfcc_start + span_n * 4
            if mfcc_end <= len(full_mfcc):
                aud_slice = full_mfcc[mfcc_start:mfcc_end]
            else:
                avail_sl = full_mfcc[min(len(full_mfcc), mfcc_start) :]
                pad_n = max(0, span_n * 4 - len(avail_sl))
                aud_slice = np.vstack([avail_sl, np.zeros((pad_n, 13), dtype=np.float32)]) if len(avail_sl) else np.zeros((span_n * 4, 13), dtype=np.float32)

            sub_scores = light_asd.score_track(aud_slice, crops[tid])
            # Expand to full shot length [0..slen-1] with -4.0 outside observed frames
            full_sc = [-4.0] * slen
            for k, val in enumerate(sub_scores):
                if r0 + k < slen:
                    full_sc[r0 + k] = val
            asd_by_track.append(full_sc)
            asd_tracks_scored += 1

        out_tracks: list[dict] = []
        for tid, tr in enumerate(trs):
            xyxy = plan["xyxys"][tid]
            sc_list = asd_by_track[tid]
            r0, r1 = plan["obs_ranges"][tid]
            obs_sc = sc_list[r0 : r1 + 1] if sc_list else []
            asd_mean = round(float(np.mean(obs_sc)), 3) if obs_sc else None
            asd_p75 = round(float(np.percentile(obs_sc, 75)), 3) if obs_sc else None
            track_entry = {
                "track_id": tid,
                "cx_norm": round(float(tr["cx"]) / max(1.0, float(full_w)), 4),
                "area": round(float(np.mean((xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1]))), 1),
                "bboxes": plan["bboxes"][tid],
                "keyframe_box": [round(float(v), 1) for v in xyxy[plan["kf_rel"]].tolist()],
                "obs_range": [r0, r1],
                "asd_scores": sc_list,
                "asd_mean": asd_mean,
                "asd_p75": asd_p75,
            }
            if plan["landmarks"][tid] is not None:
                track_entry["landmarks"] = plan["landmarks"][tid]
            out_tracks.append(track_entry)

        kf_jpg = b""
        if kf_bgr is not None:
            kf_jpg = _render_keyframe_jpg(kf_bgr, [t["keyframe_box"] for t in out_tracks], full_w, full_h)
        shots_out.append(
            {
                "shot_id": sh["shot_id"],
                "s0": s0,
                "s1": s1,
                "keyframe_idx": plan["kf_idx"],
                "keyframe_jpg": kf_jpg,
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
            "asd_frames_from": "stream" if stream_crops else "ram" if need_crops else "none",
            "det_s": round(t_det, 2),
            "ocsort_s": round(t_trk, 3),
            "asd_s": round(t_asd, 2),
            "track_total_s": round(t_tot, 2),
        },
    }

