"""Multi-speaker dubbing architecture & core scaffold.

Provides clean data models, solo reference clip selection, per-speaker audio track isolation
(so each speaker's on-screen face receives ONLY that speaker's dubbed vocals during lip-sync),
and isolated-subprocess hooks for:
  - Speaker diarization: `pyannote/speaker-diarization-3.1` (MIT)
  - Active Speaker Detection (ASD): `TalkNet-ASD` / `Light-ASD` (MIT)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from app.config import Settings
from app.pipeline.audio_utils import AlignedClip, assemble_timeline_and_mix
from app.pipeline.subprocess_utils import run_in_venv
from app.schemas import SpeechSegment


@dataclass(frozen=True)
class DiarizationTurn:
    """A single speaker activity span produced by diarization (e.g. pyannote-3.1)."""

    start_s: float
    end_s: float
    speaker_id: str

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_s - self.start_s)


@dataclass
class SpeakerProfile:
    """Per-speaker vocal metadata and reference clip selection for multi-speaker dubbing."""

    speaker_id: str
    segment_indices: list[int] = field(default_factory=list)
    total_speech_s: float = 0.0
    solo_reference_window: tuple[float, float] | None = None
    reference_wav: Path | None = None
    target_prompt_wav: Path | None = None
    gender_hint: str = "auto"
    accent_override: str | None = None


@dataclass(frozen=True)
class FaceTrack:
    """Tracked face window produced by MediaPipe / Active Speaker Detection."""

    track_id: str
    start_s: float
    end_s: float
    bbox_xyxy: tuple[float, float, float, float] | None = None
    asd_scores_by_speaker: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class FaceTrackAssociation:
    """Binding between a tracked on-screen face and its active speaker for Stage 5 routing."""

    track_id: str
    speaker_id: str
    start_s: float
    end_s: float
    bbox_xyxy: tuple[float, float, float, float] | None = None
    active_speaking_score: float = 0.0
    overlap_ratio: float = 0.0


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
    """Select the cleanest non-overlapping (solo) reference window for timbre cloning.

    Excludes any temporal spans where other speakers overlap so voice conversion / ICL
    reference clips are never contaminated by crosstalk. Falls back to the longest raw
    segment for the speaker if every segment is fully overlapped.
    """
    spk_segments = [s for s in all_segments if s.speaker_id == speaker_id and s.end > s.start]
    if not spk_segments:
        return None

    other_spans = [(s.start, s.end) for s in all_segments if s.speaker_id != speaker_id and s.end > s.start]

    solo_candidates: list[tuple[float, float]] = []
    for seg in spk_segments:
        for s_start, s_end in _subtract_intervals((seg.start, seg.end), other_spans):
            if s_end - s_start > 0.05:
                solo_candidates.append((s_start, s_end))

    if solo_candidates:
        # Prefer solo spans >= min_duration_s closest to target_duration_s (capped at target_duration_s)
        qualifying = [c for c in solo_candidates if (c[1] - c[0]) >= min_duration_s]
        pool = qualifying if qualifying else solo_candidates
        best_start, best_end = max(
            pool,
            key=lambda span: (min(span[1] - span[0], target_duration_s), span[1] - span[0]),
        )
        chosen_end = min(best_end, best_start + target_duration_s)
        return (round(best_start, 3), round(chosen_end, 3))

    # Fallback: all segments fully overlapped — pick the longest segment capped at target_duration_s
    longest = max(spk_segments, key=lambda s: s.duration)
    return (round(longest.start, 3), round(min(longest.end, longest.start + target_duration_s), 3))


def build_speaker_profiles(
    segments: Sequence[SpeechSegment],
    *,
    target_ref_duration_s: float = 6.0,
) -> dict[str, SpeakerProfile]:
    """Build per-speaker profiles with segment indices, total speech time, and solo ref windows."""
    grouped = group_segments_by_speaker(segments)
    profiles: dict[str, SpeakerProfile] = {}
    for spk_id, spk_segs in grouped.items():
        total_s = round(sum(s.duration for s in spk_segs), 3)
        solo_win = select_solo_reference_window(
            spk_id,
            segments,
            target_duration_s=target_ref_duration_s,
        )
        profiles[spk_id] = SpeakerProfile(
            speaker_id=spk_id,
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
    """Assign each speech segment to the diarization speaker with maximum temporal overlap."""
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
    """Build merged active speech intervals for one speaker so other speakers stay muted.

    Used to mask/isolate per-speaker dubbed vocal tracks prior to Stage 5 per-face lip-sync,
    preventing Speaker B's dialogue from causing lip movement on Speaker A's face track.
    Uses `placed_start`/`placed_end` when Stage 4 placement timestamps are present.
    """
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
    """Assemble a DRY dubbed vocal track containing ONLY `speaker_id`'s aligned clips.

    All other speakers' segments are omitted (digital silence outside this speaker's active
    windows), ensuring Stage 5 lip-sync moves only the active speaker's face track.
    """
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
    """Associate tracked faces with their active speaker via ASD scores and temporal overlap."""
    associations: list[FaceTrackAssociation] = []
    for track in face_tracks:
        track_dur = max(1e-6, track.end_s - track.start_s)
        overlap_by_spk: dict[str, float] = {}
        for seg in segments:
            ov = min(track.end_s, seg.end) - max(track.start_s, seg.start)
            if ov > 0.0:
                overlap_by_spk[seg.speaker_id] = overlap_by_spk.get(seg.speaker_id, 0.0) + ov

        candidate_speakers = set(overlap_by_spk.keys()) | set(track.asd_scores_by_speaker.keys())
        best_spk: str | None = None
        best_combined = -1.0
        best_asd = 0.0
        best_overlap = 0.0

        for spk in candidate_speakers:
            ov_s = overlap_by_spk.get(spk, 0.0)
            asd_score = float(track.asd_scores_by_speaker.get(spk, 0.0))
            if ov_s < min_overlap_s and asd_score <= 0.0:
                continue
            ov_ratio = min(1.0, ov_s / track_dur)
            combined = (0.7 * asd_score + 0.3 * ov_ratio) if track.asd_scores_by_speaker else ov_ratio
            if combined > best_combined:
                best_combined = combined
                best_spk = spk
                best_asd = asd_score
                best_overlap = ov_ratio

        if best_spk is not None:
            associations.append(
                FaceTrackAssociation(
                    track_id=track.track_id,
                    speaker_id=best_spk,
                    start_s=round(track.start_s, 3),
                    end_s=round(track.end_s, 3),
                    bbox_xyxy=track.bbox_xyxy,
                    active_speaking_score=round(best_asd, 4),
                    overlap_ratio=round(best_overlap, 4),
                )
            )
    return associations


_PYANNOTE_DIARIZATION_WORKER = r"""
import json
import os
import sys
from pathlib import Path


def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    audio_wav = cfg["audio_wav"]
    model_id = cfg.get("model_id", "pyannote/speaker-diarization-3.1")
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")

    import torch
    from pyannote.audio import Pipeline

    print(f"Loading diarization pipeline: {model_id} (MIT)...", flush=True)
    pipeline = Pipeline.from_pretrained(model_id, use_auth_token=hf_token)
    if torch.cuda.is_available():
        pipeline.to(torch.device("cuda"))

    diarization = pipeline(audio_wav)
    turns = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        turns.append(
            {
                "start_s": round(float(turn.start), 3),
                "end_s": round(float(turn.end), 3),
                "speaker_id": str(speaker),
            }
        )
    Path(sys.argv[2]).write_text(json.dumps({"turns": turns}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
"""


def run_speaker_diarization_hook(
    vocals_wav: Path,
    segments: Sequence[SpeechSegment],
    *,
    settings: Settings,
    model_id: str = "pyannote/speaker-diarization-3.1",
    log_cb: Callable[[str], None] | None = None,
) -> list[SpeechSegment]:
    """Optional hook for `pyannote/speaker-diarization-3.1` (MIT) inside the isolated `asr` venv.

    Falls back gracefully to existing `speaker_id` tags if `pyannote.audio` is not installed
    or `HF_TOKEN` is absent, keeping single-speaker and mock pipelines zero-friction.
    """
    asr_python = settings.venv_python("asr")
    if not asr_python.exists():
        if log_cb:
            log_cb(
                "Multi-speaker diarization hook: `asr` venv not present; "
                "preserving existing speaker_id labels."
            )
        return list(segments)

    try:
        if log_cb:
            log_cb(f"Running speaker diarization hook ({model_id}, MIT)...")
        res = run_in_venv(
            asr_python,
            _PYANNOTE_DIARIZATION_WORKER,
            {"audio_wav": str(vocals_wav), "model_id": model_id},
            log_cb=log_cb,
            stage_label="diarization",
        )
        turns = [
            DiarizationTurn(
                start_s=float(t["start_s"]),
                end_s=float(t["end_s"]),
                speaker_id=str(t["speaker_id"]),
            )
            for t in res.get("turns", [])
        ]
        return assign_speakers_from_diarization(segments, turns)
    except Exception as exc:
        if log_cb:
            log_cb(
                f"Diarization hook ({model_id}) skipped ({exc}); "
                "falling back to existing speaker_id labels."
            )
        return list(segments)


def run_active_speaker_detection_hook(
    video_path: Path,
    segments: Sequence[SpeechSegment],
    *,
    asd_engine: str = "talknet_asd",
    face_tracks: Sequence[FaceTrack] | None = None,
    log_cb: Callable[[str], None] | None = None,
) -> list[FaceTrackAssociation]:
    """Optional hook for `TalkNet-ASD` / `Light-ASD` (MIT) active speaker-to-face routing.

    When external ASD face tracks are supplied (e.g. from TalkNet-ASD or Light-ASD + MediaPipe
    face tracking), associates each face track to its speaking `speaker_id` so Stage 5 lip-sync
    drives each face crop strictly with that speaker's isolated dry vocal track.
    """
    if log_cb:
        log_cb(
            f"Active Speaker Detection hook ({asd_engine}, MIT) inspecting "
            f"{video_path.name} ({len(face_tracks or [])} face tracks)..."
        )
    if not face_tracks:
        return []
    return associate_speakers_to_face_tracks(face_tracks, segments)
