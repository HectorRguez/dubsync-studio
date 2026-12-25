"""Stage 1 (GPU) — Pure-PyTorch FP16 RetinaFace-R34 face detector."""

from __future__ import annotations

import math
from pathlib import Path


def _landmarks_plausible(xyxy, landmarks) -> bool:
    """Return True when 5-point landmarks are laid out like an upright face inside `xyxy`.

    Only vertical order and rough containment are checked. Horizontal eye/mouth spacing is ignored on purpose:
    both eyes collapse onto one x in a 90-degree profile. Rejects inverted, collapsed, scattered or non-finite points.
    `landmarks` is `(left eye, right eye, nose, left mouth, right mouth)` as 5 `(x, y)` pairs or 10 flat values.
    """
    import numpy as np

    pts = np.asarray(landmarks, dtype=np.float64).reshape(-1)
    if pts.size != 10 or not np.all(np.isfinite(pts)):
        return False
    pts = pts.reshape(5, 2)
    x1, y1, x2, y2 = (float(v) for v in xyxy[:4])
    w, h = x2 - x1, y2 - y1
    if w <= 0.0 or h <= 0.0:
        return False

    # Boxes are clipped to the frame while landmarks may sit slightly outside it, so allow generous slack.
    if np.any(pts[:, 0] < x1 - 0.35 * w) or np.any(pts[:, 0] > x2 + 0.35 * w):
        return False
    if np.any(pts[:, 1] < y1 - 0.35 * h) or np.any(pts[:, 1] > y2 + 0.35 * h):
        return False

    eye_y = float(pts[:2, 1].mean())
    nose_y = float(pts[2, 1])
    mouth_y = float(pts[3:, 1].mean())
    # Averaging each pair tolerates head roll; the nose gets slack for heads tipped far up or down.
    return mouth_y - eye_y >= 0.12 * h and eye_y - 0.08 * h <= nose_y <= mouth_y + 0.08 * h


class _RetinaFaceGPU:
    """Single robust pure-PyTorch FP16 CUDA face detector (RetinaFace ResNet-34, MIT `yakhyo/retinaface-pytorch`).

    Runs at every frame (25 fps, stride=1) in native PyTorch CUDA FP16 (`~13.2s` for 3,500 frames on RTX 5090,
    ZERO ONNX Runtime CUDA/cuDNN dependency), returning both high-confidence and low-confidence detections
    for standard 2-stage BYTE/OC-SORT tracking across 90-degree side profiles, pans, dark cinema, and crossings.
    """

    def __init__(self, weights_path: Path, *, max_width: int = 640, device: str = "cuda:0") -> None:
        import torch
        import torch.nn.functional as F
        import torchvision
        import torchvision.models._utils as tv_utils
        from torch import nn

        class _ConvBN(nn.Sequential):
            def __init__(self, ic: int, oc: int, k: int = 3, act: bool = True):
                layers: list[nn.Module] = [
                    nn.Conv2d(ic, oc, k, stride=1, padding=(k - 1) // 2, bias=False),
                    nn.BatchNorm2d(oc),
                ]
                if act:
                    layers.append(nn.LeakyReLU(negative_slope=0.0, inplace=True))
                super().__init__(*layers)

        class _FPN(nn.Module):
            def __init__(self, in_chs: list[int], out_ch: int = 128):
                super().__init__()
                self.output1 = _ConvBN(in_chs[0], out_ch, k=1)
                self.output2 = _ConvBN(in_chs[1], out_ch, k=1)
                self.output3 = _ConvBN(in_chs[2], out_ch, k=1)
                self.merge1 = _ConvBN(out_ch, out_ch, k=3)
                self.merge2 = _ConvBN(out_ch, out_ch, k=3)

            def forward(self, inputs):
                vals = list(inputs.values())
                o1, o2, o3 = self.output1(vals[0]), self.output2(vals[1]), self.output3(vals[2])
                o2 = self.merge2(o2 + F.interpolate(o3, size=o2.shape[2:], mode="nearest"))
                o1 = self.merge1(o1 + F.interpolate(o2, size=o1.shape[2:], mode="nearest"))
                return [o1, o2, o3]

        class _SSH(nn.Module):
            def __init__(self, ic: int = 128, oc: int = 128):
                super().__init__()
                self.conv3X3 = _ConvBN(ic, oc // 2, k=3, act=False)
                self.conv5X5_1 = _ConvBN(ic, oc // 4, k=3, act=True)
                self.conv5X5_2 = _ConvBN(oc // 4, oc // 4, k=3, act=False)
                self.conv7X7_2 = _ConvBN(oc // 4, oc // 4, k=3, act=True)
                self.conv7x7_3 = _ConvBN(oc // 4, oc // 4, k=3, act=False)

            def forward(self, x):
                c3 = self.conv3X3(x)
                c51 = self.conv5X5_1(x)
                c5 = self.conv5X5_2(c51)
                c7 = self.conv7x7_3(self.conv7X7_2(c51))
                return F.relu(torch.cat([c3, c5, c7], dim=1), inplace=True)

        class _Head(nn.Module):
            def __init__(self, oc_per_anchor: int, attr_name: str):
                super().__init__()
                setattr(self, attr_name, nn.ModuleList([nn.Conv2d(128, 2 * oc_per_anchor, 1) for _ in range(3)]))
                self._attr = attr_name
                self._k = oc_per_anchor

            def forward(self, xs):
                outs = [layer(f).permute(0, 2, 3, 1).contiguous() for f, layer in zip(xs, getattr(self, self._attr))]
                return torch.cat([o.view(o.shape[0], -1, self._k) for o in outs], dim=1)

        class _RetinaR34(nn.Module):
            def __init__(self):
                super().__init__()
                bb = torchvision.models.resnet34(weights=None)
                self.fx = tv_utils.IntermediateLayerGetter(bb, {"layer2": 1, "layer3": 2, "layer4": 3})
                self.fpn = _FPN([128, 256, 512], 128)
                self.ssh1, self.ssh2, self.ssh3 = _SSH(), _SSH(), _SSH()
                self.class_head = _Head(2, "class_head")
                self.bbox_head = _Head(4, "bbox_head")
                self.landmark_head = _Head(10, "landmark_head")

            def forward(self, x):
                fpn = self.fpn(self.fx(x))
                feats = [self.ssh1(fpn[0]), self.ssh2(fpn[1]), self.ssh3(fpn[2])]
                return (
                    self.bbox_head(feats),
                    F.softmax(self.class_head(feats), dim=-1),
                    self.landmark_head(feats),
                )

        self.device = device if torch.cuda.is_available() else "cpu"
        self.provider = "PyTorchCUDA_FP16" if self.device.startswith("cuda") else "PyTorchCPU"
        self.net = _RetinaR34().to(self.device).eval()
        sd = torch.load(str(weights_path), map_location=self.device, weights_only=False)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        missing, unexpected = self.net.load_state_dict(sd, strict=False)
        if missing:
            raise RuntimeError(f"RetinaFace-R34 checkpoint mismatch: {len(missing)} missing keys")
        self.max_width = int(max_width)
        self._priors_cache: dict[tuple[int, int], "np.ndarray"] = {}
        self._mean_t = torch.tensor([104.0, 117.0, 123.0], device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        print(f"[RetinaFaceGPU] Loaded pure-PyTorch ResNet-34 on {self.provider} (unexpected={len(unexpected)})", flush=True)

    def _get_priors(self, det_h: int, det_w: int):
        import numpy as np

        key = (det_h, det_w)
        if key in self._priors_cache:
            return self._priors_cache[key]
        min_sizes = ((16, 32), (64, 128), (256, 512))
        steps = (8, 16, 32)
        anchors: list[list[float]] = []
        for k, step in enumerate(steps):
            fh = math.ceil(det_h / float(step))
            fw = math.ceil(det_w / float(step))
            for i in range(fh):
                cy = (i + 0.5) * step / float(det_h)
                for j in range(fw):
                    cx = (j + 0.5) * step / float(det_w)
                    for ms in min_sizes[k]:
                        anchors.append([cx, cy, ms / float(det_w), ms / float(det_h)])
        priors = np.asarray(anchors, dtype=np.float32)
        self._priors_cache[key] = priors
        return priors

    @staticmethod
    def _nms(boxes, scores, iou_thresh: float = 0.40):
        import numpy as np

        if len(scores) == 0:
            return []
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = np.maximum(0.0, x2 - x1 + 1.0) * np.maximum(0.0, y2 - y1 + 1.0)
        order = scores.argsort()[::-1]
        keep: list[int] = []
        while order.size > 0:
            i = int(order[0])
            keep.append(i)
            if order.size == 1:
                break
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            inter = np.maximum(0.0, xx2 - xx1 + 1.0) * np.maximum(0.0, yy2 - yy1 + 1.0)
            ovr = inter / np.maximum(1e-6, areas[i] + areas[order[1:]] - inter)
            order = order[np.where(ovr <= iou_thresh)[0] + 1]
        return keep

    def detect_dims(self, full_w: int, full_h: int) -> tuple[int, int]:
        scale = min(1.0, float(self.max_width) / float(max(1, full_w, full_h)))
        det_w = max(64, int(round((full_w * scale) / 32.0)) * 32)
        det_h = max(64, int(round((full_h * scale) / 32.0)) * 32)
        return det_w, det_h

    def detect_batch(
        self,
        bgr_frames: list,
        *,
        full_w: int,
        full_h: int,
        low_thresh: float = 0.25,
        nms_thresh: float = 0.40,
        max_faces: int = 8,
    ) -> list[list[tuple]]:
        """Run GPU RetinaFace on BGR frames already sized to `detect_dims()`.

        Returns per-frame detections `[(cx, cy, x1, y1, x2, y2, score, landmarks_5x2), ...]`
        where `landmarks_5x2` is `((lx0, ly0), ..., (lx4, ly4))` in full-frame pixel coordinates
        (left eye, right eye, nose tip, left mouth corner, right mouth corner).
        """
        import numpy as np
        import torch

        if not bgr_frames:
            return []

        det_w, det_h = self.detect_dims(full_w, full_h)
        priors = self._get_priors(det_h, det_w)
        min_face_px = max(32.0, float(min(full_w, full_h)) * 0.045)

        batch_u8 = np.stack(bgr_frames, axis=0)  # [B, H, W, 3] BGR

        with torch.inference_mode():
            t_in = torch.from_numpy(batch_u8).to(self.device, non_blocking=True).permute(0, 3, 1, 2).float()
            t_in -= self._mean_t
            if self.device.startswith("cuda"):
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    locs_t, confs_t, landms_t = self.net(t_in)
            else:
                locs_t, confs_t, landms_t = self.net(t_in)
            scores_t = confs_t[:, :, 1].float()
            # Filter candidates on GPU before copying to CPU (transfers ~1% of anchors instead of 100%!)
            keep_mask = scores_t >= low_thresh
            nonzero_idx = torch.nonzero(keep_mask, as_tuple=False)
            if nonzero_idx.numel() == 0:
                return [[] for _ in range(len(bgr_frames))]
            b_idx_cpu = nonzero_idx[:, 0].cpu().numpy()
            a_idx_cpu = nonzero_idx[:, 1].cpu().numpy()
            locs_sel = locs_t[nonzero_idx[:, 0], nonzero_idx[:, 1]].float().cpu().numpy()
            landms_sel = landms_t[nonzero_idx[:, 0], nonzero_idx[:, 1]].float().cpu().numpy()
            sc_sel = scores_t[nonzero_idx[:, 0], nonzero_idx[:, 1]].cpu().numpy()

        # Group selected candidates by batch index
        results: list[list[tuple]] = [[] for _ in range(len(bgr_frames))]
        boundaries = np.flatnonzero(np.diff(b_idx_cpu)) + 1
        starts = np.concatenate([[0], boundaries])
        ends = np.concatenate([boundaries, [len(b_idx_cpu)]])

        for s_i, e_i in zip(starts.tolist(), ends.tolist()):
            bi = int(b_idx_cpu[s_i])
            loc_m = locs_sel[s_i:e_i]
            landm_m = landms_sel[s_i:e_i]
            pri_m = priors[a_idx_cpu[s_i:e_i]]
            sc_m = sc_sel[s_i:e_i]

            boxes, landmarks = _decode_retinaface_detections(
                loc_m, landm_m, pri_m, det_w=det_w, det_h=det_h, full_w=full_w, full_h=full_h
            )

            if len(sc_m) > 400:
                top_idx = np.argpartition(sc_m, -400)[-400:]
                boxes, landmarks, sc_m = boxes[top_idx], landmarks[top_idx], sc_m[top_idx]

            keep = self._nms(boxes, sc_m, iou_thresh=nms_thresh)
            cands: list[tuple[float, tuple]] = []
            for ki in keep:
                bx1, by1, bx2, by2 = (
                    float(boxes[ki, 0]),
                    float(boxes[ki, 1]),
                    float(boxes[ki, 2]),
                    float(boxes[ki, 3]),
                )
                bw, bh = bx2 - bx1, by2 - by1
                sc = float(sc_m[ki])
                if bw < min_face_px or bh < min_face_px:
                    continue
                bx1 = max(0.0, min(float(full_w - 1), bx1))
                by1 = max(0.0, min(float(full_h - 1), by1))
                bx2 = max(bx1 + 4.0, min(float(full_w), bx2))
                by2 = max(by1 + 4.0, min(float(full_h), by2))
                bw_c, bh_c = bx2 - bx1, by2 - by1
                cx = 0.5 * (bx1 + bx2)
                cy = 0.5 * (by1 + by2)
                lm_raw = landmarks[ki]
                # Tether decoded landmarks safely around the face box (allows slight off-frame coords)
                lx_lo, lx_hi = bx1 - 0.5 * bw_c, bx2 + 0.5 * bw_c
                ly_lo, ly_hi = by1 - 0.5 * bh_c, by2 + 0.5 * bh_c
                lm_pts = tuple(
                    (
                        max(lx_lo, min(lx_hi, float(lm_raw[p, 0]))),
                        max(ly_lo, min(ly_hi, float(lm_raw[p, 1]))),
                    )
                    for p in range(5)
                )
                cands.append((bw * bh * sc, (cx, cy, bx1, by1, bx2, by2, sc, lm_pts)))
            cands.sort(key=lambda item: item[0], reverse=True)
            results[bi] = [item[1] for item in cands[:max_faces]]
        return results


def _decode_retinaface_detections(
    locs,
    landms,
    priors,
    *,
    det_w: int,
    det_h: int,
    full_w: int,
    full_h: int,
):
    """Vectorized RetinaFace ResNet-34 box + 5-landmark decode into full-frame pixel coordinates.

    Uses standard RetinaFace prior variances `[0.1, 0.2]`:
      - box centers and all 5 `(x, y)` landmarks scale by `0.1 * prior_(w, h)`
      - box widths and heights scale by `exp(loc * 0.2)`
    Returns `(boxes [N, 4], landmarks [N, 5, 2])` as float32 arrays in full-frame coordinates.
    """
    import numpy as np

    locs_a = np.asarray(locs, dtype=np.float32)
    landms_a = np.asarray(landms, dtype=np.float32)
    pri_a = np.asarray(priors, dtype=np.float32)
    inv_sx = float(full_w) / float(max(1, det_w))
    inv_sy = float(full_h) / float(max(1, det_h))
    sx = float(det_w) * inv_sx
    sy = float(det_h) * inv_sy

    cx_n = pri_a[:, 0] + locs_a[:, 0] * 0.1 * pri_a[:, 2]
    cy_n = pri_a[:, 1] + locs_a[:, 1] * 0.1 * pri_a[:, 3]
    w_n = pri_a[:, 2] * np.exp(np.clip(locs_a[:, 2] * 0.2, -10.0, 10.0))
    h_n = pri_a[:, 3] * np.exp(np.clip(locs_a[:, 3] * 0.2, -10.0, 10.0))

    x1 = (cx_n - 0.5 * w_n) * sx
    y1 = (cy_n - 0.5 * h_n) * sy
    x2 = (cx_n + 0.5 * w_n) * sx
    y2 = (cy_n + 0.5 * h_n) * sy
    boxes = np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)

    lm_reshaped = landms_a.reshape(-1, 5, 2)
    lm_x = (pri_a[:, 0:1] + lm_reshaped[:, :, 0] * 0.1 * pri_a[:, 2:3]) * sx
    lm_y = (pri_a[:, 1:2] + lm_reshaped[:, :, 1] * 0.1 * pri_a[:, 3:4]) * sy
    landmarks = np.stack([lm_x, lm_y], axis=2).astype(np.float32)
    return boxes, landmarks

