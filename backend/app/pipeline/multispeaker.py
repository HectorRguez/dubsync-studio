"""Multi-speaker acoustic clustering (WavLM-SV, MIT) & MediaPipe FaceMesh (Apache 2.0) tracking.

Zero gated Hugging Face tokens and zero InsightFace dependencies:
  - Acoustic speaker clustering: `microsoft/wavlm-base-plus-sv` (MIT) cosine clustering on
    pause-split clauses inside the `asr` venv.
  - Visual multi-face tracking: Google `MediaPipe FaceMesh` (Apache 2.0) with 2x upscaled
    half-frame ROI support for wide two-speaker podcast shots.
  - Per-speaker solo reference selection & isolated dry vocal track generation (`speaker_left_dry.wav`,
    `speaker_right_dry.wav`) so 2-pass LatentSync moves each speaker's lips strictly with their
    own dubbed voice.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from app.config import Settings
from app.pipeline.audio_utils import AlignedClip, assemble_timeline_and_mix
from app.pipeline.subprocess_utils import run_in_venv
from app.schemas import FaceSlot, SpeechSegment

WAVLM_SV_MODEL_ID = "microsoft/wavlm-base-plus-sv"


@dataclass(frozen=True)
class DiarizationTurn:
    """A single speaker activity span produced by acoustic speaker clustering."""

    start_s: float
    end_s: float
    speaker_id: str

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_s - self.start_s)


@dataclass
class SpeakerProfile:
    """Per-speaker vocal metadata, slot assignment, and solo reference clip selection."""

    speaker_id: str
    speaker_slot: FaceSlot = "auto"
    segment_indices: list[int] = field(default_factory=list)
    total_speech_s: float = 0.0
    solo_reference_window: tuple[float, float] | None = None
    reference_wav: Path | None = None
    target_prompt_wav: Path | None = None
    casting_instruction: str | None = None


@dataclass(frozen=True)
class FaceTrack:
    """Tracked face window produced by MediaPipe FaceMesh (with half-frame ROI support)."""

    track_id: str
    slot: FaceSlot
    start_s: float
    end_s: float
    bbox_xyxy: tuple[float, float, float, float] | None = None
    scores_by_speaker: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class FaceTrackAssociation:
    """Binding between a tracked on-screen face and its active speaker for Stage 5 2-pass routing."""

    track_id: str
    slot: FaceSlot
    speaker_id: str
    start_s: float
    end_s: float
    bbox_xyxy: tuple[float, float, float, float] | None = None
    active_speaking_score: float = 0.0
    overlap_ratio: float = 0.0


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two embedding vectors."""
    if not vec_a or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(float(a) * float(b) for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(float(a) * float(a) for a in vec_a))
    norm_b = math.sqrt(sum(float(b) * float(b) for b in vec_b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


def _l2_normalize(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(float(x) * float(x) for x in vec))
    if norm <= 1e-12:
        return [0.0 for _ in vec]
    return [float(x) / norm for x in vec]


def cluster_speaker_embeddings_cosine(
    embeddings: Sequence[Sequence[float]],
    *,
    num_speakers: int = 2,
    min_separation_distance: float = 0.12,
    max_iters: int = 20,
) -> list[str]:
    """Deterministic cosine clustering on pause-split clause embeddings (zero gated tokens).

    - Initializes centroids with the farthest cosine pair (deterministic, order-invariant).
    - Collapses to a single speaker (`SPEAKER_00`) if the maximum pairwise cosine distance is
      below `min_separation_distance`, preventing false splits on solo monologues.
    - Renumbers clusters chronologically so the first clause is always `SPEAKER_00`.
    """
    n = len(embeddings)
    if n == 0:
        return []
    if n == 1 or num_speakers <= 1:
        return ["SPEAKER_00"] * n

    normed = [_l2_normalize(v) for v in embeddings]
    dim = len(normed[0])

    # Check if all clauses belong to a single speaker
    max_dist = -1.0
    seed_i, seed_j = 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            dist = 1.0 - cosine_similarity(normed[i], normed[j])
            if dist > max_dist:
                max_dist = dist
                seed_i, seed_j = i, j

    if max_dist < min_separation_distance:
        return ["SPEAKER_00"] * n

    k = min(num_speakers, n)
    centroids: list[list[float]] = [normed[seed_i], normed[seed_j]]
    while len(centroids) < k:
        # Farthest-first traversal for k > 2
        best_idx = max(
            range(n),
            key=lambda idx: min(1.0 - cosine_similarity(normed[idx], c) for c in centroids),
        )
        centroids.append(normed[best_idx])

    labels = [0] * n
    for _ in range(max_iters):
        new_labels = [
            max(range(len(centroids)), key=lambda c_idx: cosine_similarity(vec, centroids[c_idx]))
            for vec in normed
        ]
        if new_labels == labels:
            break
        labels = new_labels
        for c_idx in range(len(centroids)):
            members = [normed[i] for i, lbl in enumerate(labels) if lbl == c_idx]
            if not members:
                continue
            mean_vec = [sum(m[d] for m in members) / len(members) for d in range(dim)]
            centroids[c_idx] = _l2_normalize(mean_vec)

    # Relabel chronologically so earliest appearance is SPEAKER_00, next is SPEAKER_01, ...
    remap: dict[int, str] = {}
    out: list[str] = []
    for lbl in labels:
        if lbl not in remap:
            remap[lbl] = f"SPEAKER_{len(remap):02d}"
        out.append(remap[lbl])
    return out


def group_segments_by_speaker(
    segments: Sequence[SpeechSegment],
) -> dict[str, list[SpeechSegment]]:
    """Group speech segments by `speaker_id`, preserving chronological order within each speaker."""
    grouped: dict[str, list[SpeechSegment]] = {}
    for seg in sorted(segments, key=lambda s: (s.start, s.end, s.index)):
        spk = (seg.speaker_id or "SPEAKER_00").strip() or "SPEAKER_00"
        grouped.setdefault(spk, []).append(seg)
    return grouped


def _merge_intervals(intervals: Sequence[tuple[float, float]], eps: float = 1e-6) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted((min(a, b), max(a, b)) for a, b in intervals if b > a)
    if not ordered:
        return []
    merged: list[tuple[float, float]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end + eps:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _subtract_intervals(
    base: tuple[float, float],
    exclusions: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Subtract exclusion spans from `base`, returning remaining non-overlapping solo sub-spans."""
    b_start, b_end = base
    if b_end <= b_start:
        return []
    remaining: list[tuple[float, float]] = [(b_start, b_end)]
    for ex_start, ex_end in _merge_intervals(exclusions):
        next_remaining: list[tuple[float, float]] = []
        for r_start, r_end in remaining:
            if ex_end <= r_start or ex_start >= r_end:
                next_remaining.append((r_start, r_end))
            else:
                if ex_start > r_start:
                    next_remaining.append((r_start, ex_start))
                if ex_end < r_end:
                    next_remaining.append((ex_end, r_end))
        remaining = next_remaining
        if not remaining:
            break
    return remaining


def detect_overlapping_intervals(segments: Sequence[SpeechSegment]) -> list[tuple[float, float]]:
    """Return merged intervals where two or more distinct speakers speak simultaneously."""
    overlaps: list[tuple[float, float]] = []
    ordered = sorted(segments, key=lambda s: (s.start, s.end))
    for i, seg_a in enumerate(ordered):
        for seg_b in ordered[i + 1 :]:
            if seg_b.start >= seg_a.end:
                break
            if seg_a.speaker_id != seg_b.speaker_id:
                ov_start = max(seg_a.start, seg_b.start)
                ov_end = min(seg_a.end, seg_b.end)
                if ov_end > ov_start:
                    overlaps.append((round(ov_start, 3), round(ov_end, 3)))
    return _merge_intervals(overlaps)


def select_solo_reference_window(
    speaker_id: str,
    all_segments: Sequence[SpeechSegment],
    *,
    target_duration_s: float = 6.0,
    min_duration_s: float = 1.0,
) -> tuple[float, float] | None:
    """Select the cleanest non-overlapping (solo) reference window for timbre cloning."""
    spk_segments = [s for s in all_segments if s.speaker_id == speaker_id and s.end > s.start]
    if not spk_segments:
        return None

    other_spans = [
        (s.start, s.end) for s in all_segments if s.speaker_id != speaker_id and s.end > s.start
    ]

    solo_candidates: list[tuple[float, float]] = []
    for seg in spk_segments:
        for s_start, s_end in _subtract_intervals((seg.start, seg.end), other_spans):
            if s_end - s_start > 0.05:
                solo_candidates.append((s_start, s_end))

    if solo_candidates:
        qualifying = [c for c in solo_candidates if (c[1] - c[0]) >= min_duration_s]
        pool = qualifying if qualifying else solo_candidates
        best_start, best_end = max(
            pool,
            key=lambda span: (min(span[1] - span[0], target_duration_s), span[1] - span[0]),
        )
        chosen_end = min(best_end, best_start + target_duration_s)
        return (round(best_start, 3), round(chosen_end, 3))

    longest = max(spk_segments, key=lambda s: s.duration)
    return (round(longest.start, 3), round(min(longest.end, longest.start + target_duration_s), 3))


def resolve_speaker_slot(speaker_id: str, spk_segments: Sequence[SpeechSegment], fallback_index: int) -> FaceSlot:
    """Determine canonical face slot ('left', 'right', or 'auto') for a speaker."""
    votes: dict[str, int] = {}
    for seg in spk_segments:
        if seg.speaker_slot in ("left", "right"):
            votes[seg.speaker_slot] = votes.get(seg.speaker_slot, 0) + 1
    if votes:
        winner = max(votes.items(), key=lambda kv: kv[1])[0]
        return "left" if winner == "left" else "right"

    upper = speaker_id.upper()
    if "LEFT" in upper:
        return "left"
    if "RIGHT" in upper:
        return "right"
    if fallback_index == 0:
        return "left"
    if fallback_index == 1:
        return "right"
    return "auto"


def build_speaker_profiles(
    segments: Sequence[SpeechSegment],
    *,
    target_ref_duration_s: float = 6.0,
    multi_speaker: bool = False,
) -> dict[str, SpeakerProfile]:
    """Build per-speaker profiles with segment indices, face slots, total speech time, and solo refs."""
    grouped = group_segments_by_speaker(segments)
    profiles: dict[str, SpeakerProfile] = {}
    is_multi = multi_speaker or len(grouped) > 1
    for idx, (spk_id, spk_segs) in enumerate(grouped.items()):
        total_s = round(sum(s.duration for s in spk_segs), 3)
        solo_win = select_solo_reference_window(
            spk_id,
            segments,
            target_duration_s=target_ref_duration_s,
        )
        slot: FaceSlot = resolve_speaker_slot(spk_id, spk_segs, idx) if is_multi else "auto"
        profiles[spk_id] = SpeakerProfile(
            speaker_id=spk_id,
            speaker_slot=slot,
            segment_indices=[s.index for s in spk_segs],
            total_speech_s=total_s,
            solo_reference_window=solo_win,
        )
    return profiles


def assign_speakers_from_diarization(
    segments: Sequence[SpeechSegment],
    turns: Sequence[DiarizationTurn],
    *,
    default_speaker: str = "SPEAKER_00",
) -> list[SpeechSegment]:
    """Assign each speech segment to the speaker turn with maximum temporal overlap."""
    if not turns:
        return [seg.model_copy(update={"speaker_id": seg.speaker_id or default_speaker}) for seg in segments]

    assigned: list[SpeechSegment] = []
    for seg in segments:
        overlap_by_speaker: dict[str, float] = {}
        for turn in turns:
            ov = min(seg.end, turn.end_s) - max(seg.start, turn.start_s)
            if ov > 0.0:
                overlap_by_speaker[turn.speaker_id] = overlap_by_speaker.get(turn.speaker_id, 0.0) + ov
        if overlap_by_speaker:
            best_spk = max(overlap_by_speaker.items(), key=lambda kv: kv[1])[0]
        else:
            best_spk = seg.speaker_id or default_speaker
        assigned.append(seg.model_copy(update={"speaker_id": best_spk}))
    return assigned


def build_speaker_audio_mask_intervals(
    speaker_id: str,
    segments: Sequence[SpeechSegment],
    *,
    total_duration_s: float | None = None,
    pad_s: float = 0.04,
) -> list[tuple[float, float]]:
    """Build merged active speech intervals for one speaker so other speakers stay muted."""
    raw_spans: list[tuple[float, float]] = []
    for seg in segments:
        if seg.speaker_id != speaker_id:
            continue
        start = seg.placed_start if seg.placed_start is not None else seg.start
        end = seg.placed_end if seg.placed_end is not None else seg.end
        if end <= start:
            continue
        s = max(0.0, start - pad_s)
        e = end + pad_s
        if total_duration_s is not None:
            e = min(total_duration_s, e)
        if e > s:
            raw_spans.append((round(s, 3), round(e, 3)))
    return _merge_intervals(raw_spans)


def isolate_speaker_audio_track(
    speaker_id: str,
    aligned_clips: Sequence[AlignedClip],
    segments: Sequence[SpeechSegment],
    *,
    total_duration_s: float,
    output_wav: Path,
    target_lufs: float = -16.0,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Assemble a DRY dubbed vocal track containing ONLY `speaker_id`'s aligned clips."""
    allowed_indices = {seg.index for seg in segments if seg.speaker_id == speaker_id}
    speaker_clips = [clip for clip in aligned_clips if clip.index in allowed_indices]
    return assemble_timeline_and_mix(
        speaker_clips,
        total_duration_s=total_duration_s,
        output_wav=output_wav,
        bg_stem_wav=None,
        mix_room_tone=False,
        target_lufs=target_lufs,
        ffmpeg_bin=ffmpeg_bin,
    )


def associate_speakers_to_face_tracks(
    face_tracks: Sequence[FaceTrack],
    segments: Sequence[SpeechSegment],
    *,
    min_overlap_s: float = 0.1,
) -> list[FaceTrackAssociation]:
    """Associate MediaPipe tracked faces with their active speaker via slot & overlap scores."""
    associations: list[FaceTrackAssociation] = []
    for track in face_tracks:
        track_dur = max(1e-6, track.end_s - track.start_s)
        overlap_by_spk: dict[str, float] = {}
        slot_matches: dict[str, float] = {}
        for seg in segments:
            ov = min(track.end_s, seg.end) - max(track.start_s, seg.start)
            if ov > 0.0:
                overlap_by_spk[seg.speaker_id] = overlap_by_spk.get(seg.speaker_id, 0.0) + ov
                if track.slot in ("left", "right") and seg.speaker_slot == track.slot:
                    slot_matches[seg.speaker_id] = slot_matches.get(seg.speaker_id, 0.0) + ov

        candidate_speakers = (
            set(overlap_by_spk.keys()) | set(track.scores_by_speaker.keys()) | set(slot_matches.keys())
        )
        best_spk: str | None = None
        best_combined = -1.0
        best_score = 0.0
        best_overlap = 0.0

        for spk in candidate_speakers:
            ov_s = overlap_by_spk.get(spk, 0.0)
            explicit_score = float(track.scores_by_speaker.get(spk, 0.0))
            slot_bonus = 1.0 if slot_matches.get(spk, 0.0) > 0.0 else 0.0
            if ov_s < min_overlap_s and explicit_score <= 0.0 and slot_bonus <= 0.0:
                continue
            ov_ratio = min(1.0, ov_s / track_dur)
            if track.scores_by_speaker:
                combined = 0.7 * explicit_score + 0.3 * ov_ratio + 0.5 * slot_bonus
            else:
                combined = ov_ratio + 1.0 * slot_bonus
            if combined > best_combined:
                best_combined = combined
                best_spk = spk
                best_score = explicit_score if track.scores_by_speaker else slot_bonus
                best_overlap = ov_ratio

        if best_spk is not None:
            associations.append(
                FaceTrackAssociation(
                    track_id=track.track_id,
                    slot=track.slot,
                    speaker_id=best_spk,
                    start_s=round(track.start_s, 3),
                    end_s=round(track.end_s, 3),
                    bbox_xyxy=track.bbox_xyxy,
                    active_speaking_score=round(best_score, 4),
                    overlap_ratio=round(best_overlap, 4),
                )
            )
    return associations


_WAVLM_CLUSTERING_WORKER = r"""
import json
import sys
from pathlib import Path

import librosa
import numpy as np
import torch
from transformers import AutoFeatureExtractor, WavLMForXVector


def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    audio_wav = cfg["audio_wav"]
    model_id = cfg["model_id"]
    segments = cfg["segments"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {model_id} (MIT, zero HF token) on {device}...", flush=True)
    feature_extractor = AutoFeatureExtractor.from_pretrained(model_id)
    model = WavLMForXVector.from_pretrained(model_id).to(device)
    model.eval()

    wav, sr = librosa.load(audio_wav, sr=16000, mono=True)
    embeddings = []
    for seg in segments:
        s_idx = max(0, int(round(float(seg["start"]) * sr)))
        e_idx = min(len(wav), int(round(float(seg["end"]) * sr)))
        chunk = wav[s_idx:e_idx]
        if len(chunk) < int(0.25 * sr):
            pad = np.zeros(max(1, int(0.25 * sr) - len(chunk)), dtype=np.float32)
            chunk = np.concatenate([chunk, pad])
        inputs = feature_extractor(chunk, sampling_rate=sr, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode():
            emb = model(**inputs).embeddings[0].detach().cpu().float().numpy()
        embeddings.append(emb.tolist())

    Path(sys.argv[2]).write_text(json.dumps({"embeddings": embeddings}), encoding="utf-8")


if __name__ == "__main__":
    main()
"""

_MEDIAPIPE_TRACKING_WORKER = r"""
import importlib.util
import json
import sys
from pathlib import Path

import cv2


def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    video_path = cfg["video_path"]
    detector_path = Path(cfg["detector_path"])
    sample_times = cfg["sample_times"]

    spec = importlib.util.spec_from_file_location("dubsync_mp_detector", str(detector_path))
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    detector = mod.FaceDetector(device="cpu", max_num_faces=4)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_s = total_frames / fps if fps > 0 else 0.0

    left_boxes = []
    right_boxes = []
    for t in sample_times:
        frame_idx = min(max(0, int(round(float(t) * fps))), max(0, total_frames - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            continue
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        faces = detector.detect_all_faces(frame_rgb, use_half_frame_roi_fallback=True)
        for bbox, _lmk in faces:
            x1, y1, x2, y2 = [float(v) for v in bbox]
            cx = 0.5 * (x1 + x2)
            if width > 0 and cx < width * 0.5:
                left_boxes.append((x1, y1, x2, y2))
            else:
                right_boxes.append((x1, y1, x2, y2))

    cap.release()
    detector.close()

    def _avg_box(boxes):
        if not boxes:
            return None
        return [
            round(sum(b[i] for b in boxes) / len(boxes), 2)
            for i in range(4)
        ]

    tracks = []
    if left_boxes:
        tracks.append({
            "track_id": "face_left",
            "slot": "left",
            "start_s": 0.0,
            "end_s": round(duration_s, 3),
            "bbox_xyxy": _avg_box(left_boxes),
        })
    if right_boxes:
        tracks.append({
            "track_id": "face_right",
            "slot": "right",
            "start_s": 0.0,
            "end_s": round(duration_s, 3),
            "bbox_xyxy": _avg_box(right_boxes),
        })

    Path(sys.argv[2]).write_text(
        json.dumps({"tracks": tracks, "width": width, "height": height, "duration_s": duration_s}),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
"""


def run_wavlm_speaker_clustering(
    vocals_16k_wav: Path,
    segments: Sequence[SpeechSegment],
    *,
    settings: Settings,
    num_speakers: int = 2,
    log_cb: Callable[[str], None] | None = None,
) -> list[SpeechSegment]:
    """Cluster pause-split clauses via `microsoft/wavlm-base-plus-sv` (MIT) cosine clustering."""
    if len(segments) <= 1:
        return list(segments)

    asr_python = settings.venv_python("asr")
    if not asr_python.exists():
        if log_cb:
            log_cb("WavLM-SV clustering: `asr` venv not present; preserving existing speaker labels.")
        return list(segments)

    if log_cb:
        log_cb(
            f"Running acoustic speaker clustering via {WAVLM_SV_MODEL_ID} (MIT, zero HF token) "
            f"across {len(segments)} clauses..."
        )
    res = run_in_venv(
        asr_python,
        _WAVLM_CLUSTERING_WORKER,
        {
            "audio_wav": str(vocals_16k_wav),
            "model_id": WAVLM_SV_MODEL_ID,
            "segments": [{"index": s.index, "start": s.start, "end": s.end} for s in segments],
        },
        log_cb=log_cb,
        stage_label="wavlm_sv",
    )
    embeddings = res.get("embeddings", [])
    if len(embeddings) != len(segments):
        return list(segments)

    labels = cluster_speaker_embeddings_cosine(embeddings, num_speakers=num_speakers)
    clustered = [
        seg.model_copy(
            update={
                "speaker_id": lbl,
                "speaker_slot": "left" if lbl == "SPEAKER_00" else "right",
            }
        )
        for seg, lbl in zip(segments, labels)
    ]
    if log_cb:
        unique = sorted({s.speaker_id for s in clustered})
        log_cb(f"WavLM-SV cosine clustering identified {len(unique)} speaker(s): {', '.join(unique)}")
    return clustered


def run_mediapipe_multiface_tracking(
    video_path: Path,
    *,
    total_duration_s: float,
    settings: Settings,
    log_cb: Callable[[str], None] | None = None,
) -> list[FaceTrack]:
    """Track left/right faces via Apache-2.0 MediaPipe FaceMesh with half-frame upscaled ROI."""
    lipsync_python = settings.venv_python("lipsync")
    if not lipsync_python.exists():
        if log_cb:
            log_cb("MediaPipe FaceMesh tracking: `lipsync` venv not present; skipping visual pre-scan.")
        return []

    detector_path = Path(__file__).resolve().parent / "mediapipe_face_detector.py"
    sample_times = [round(max(0.05, total_duration_s * frac), 3) for frac in (0.15, 0.40, 0.65, 0.85)]

    if log_cb:
        log_cb("Scanning video with MediaPipe FaceMesh (Apache 2.0, half-frame ROI enabled)...")
    try:
        res = run_in_venv(
            lipsync_python,
            _MEDIAPIPE_TRACKING_WORKER,
            {
                "video_path": str(video_path),
                "detector_path": str(detector_path),
                "sample_times": sample_times,
            },
            log_cb=log_cb,
            stage_label="mediapipe_faces",
        )
        tracks = [
            FaceTrack(
                track_id=str(t["track_id"]),
                slot="left" if t.get("slot") == "left" else "right",
                start_s=float(t.get("start_s", 0.0)),
                end_s=float(t.get("end_s", total_duration_s)),
                bbox_xyxy=tuple(t["bbox_xyxy"]) if t.get("bbox_xyxy") else None,
            )
            for t in res.get("tracks", [])
        ]
        if log_cb:
            log_cb(f"MediaPipe FaceMesh detected {len(tracks)} face track(s): {[t.slot for t in tracks]}")
        return tracks
    except Exception as exc:
        if log_cb:
            log_cb(f"MediaPipe multi-face pre-scan skipped ({exc}); Gemma 4 will infer [LEFT]/[RIGHT] directly.")
        return []
