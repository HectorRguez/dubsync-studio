"""Single-GPU Serverless Client for DubSync Studio (`deploy/modal_worker.py::DubSyncWorker`).

Tailored exclusively for ONE serverless GPU container (`gpu="RTX-PRO-6000"`, 96 GB VRAM,
`scaledown_window=60`, `max_containers=1`) paired with Gemini 4 Hydrogen (Vertex AI):
  - Stage 1 Prepare: parallel 3-pass Stems+Denoise (10Hz vocal envelope) || 25fps BT.709
    -> 25fps GPU RetinaFace-R34 + OC-SORT + Light-ASD -> VRAM released.
  - Stage 3a Anchor: OpenVoice v2 (MIT) timbre adaptation on local NVMe.
  - Stage 3c Voice: Native C++/CUDA `0xShug0/audio.cpp` (`Jmica/Drama-3-GGUF` V2 `Q4_K+F32R+BF16H`,
    `24.98 GiB` peak, `15.7s` cold / `1.4s` warm, stays HOT in VRAM across Hydrogen Pass-2!).
  - Stage 5 Lip-Sync: Unloads Drama 3 -> TBDub V1.1 `"fast"` preset (`T8_sh5_s321_ltae`) on Blackwell
    `fast_int8_sage2pp_autotune_compile` (INT8 W8A8 + `SageAttention 2++` + chunked `lighttaew2_2_v2`) + `V3_CRISP`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Protocol

from app.config import Settings


class GPUWorkerClient(Protocol):
    """Minimal contract for the single-GPU serverless DubSync worker."""

    backend_name: str
    default_mode: str

    def prepare(
        self,
        video_bytes: bytes,
        *,
        stage_job_id: str,
        det_max_width: int = 640,
        frame_stride: int = 3,
        score_thresh: float = 0.45,
        already_25fps: bool = False,
    ) -> tuple[bytes, dict[str, Any], dict[str, Any]]: ...

    def convert_voices(
        self,
        speaker_ref_windows: dict[str, list[list[float]]],
        clips_by_speaker: dict[str, list[tuple[str, bytes]]],
        *,
        stage_job_id: str,
        fallback_video_bytes: bytes = b"",
        tau: float = 0.3,
    ) -> tuple[dict[str, bytes], dict[str, Any]]: ...

    def synthesize_drama3(
        self,
        refs: dict[str, dict[str, Any]],
        jobs: list[dict[str, Any]],
        *,
        max_workers: int = 16,
    ) -> tuple[dict[str, bytes], dict[str, Any]]: ...

    def render(
        self,
        render_jobs: list[dict[str, Any]],
        audio_bytes_map: dict[str, bytes],
        *,
        stage_job_id: str,
        video_bytes: bytes = b"",
        mode: str | None = None,
        lipsync_preset: str = "fast",
    ) -> tuple[bytes, dict[str, Any]]: ...

    def reset_timeline(self) -> None: ...

    def get_timeline(self) -> list[dict[str, Any]]: ...

    def cleanup(self, stage_job_id: str) -> bool: ...


@dataclass
class GPUClient:
    """Serverless GPU client targeting Modal `dubsync-modal-engine::DubSyncWorker` (1x RTX PRO 6000)."""

    app_name: str = "dubsync-modal-engine"
    class_name: str = "DubSyncWorker"
    default_mode: str = "fast_int8_sage2pp_autotune_compile"
    backend_name: str = "modal_rtx_pro_6000"
    _worker: Any = None

    def _get_worker(self) -> Any:
        if self._worker is not None:
            return self._worker
        import modal

        return modal.Cls.from_name(self.app_name, self.class_name)()

    def reset_timeline(self) -> None:
        try:
            self._get_worker().reset_timeline.remote()
        except Exception:
            pass

    def get_timeline(self) -> list[dict[str, Any]]:
        try:
            ev = self._get_worker().get_timeline.remote()
            return list(ev) if isinstance(ev, list) else []
        except Exception:
            return []

    def prepare(
        self,
        video_bytes: bytes,
        *,
        stage_job_id: str,
        det_max_width: int = 640,
        frame_stride: int = 3,
        score_thresh: float = 0.45,
        already_25fps: bool = False,
    ) -> tuple[bytes, dict[str, Any], dict[str, Any]]:
        t0 = time.monotonic()
        bg_flac, stems_stats, raw_tracks = self._get_worker().prepare_media_and_stems.remote(
            video_bytes,
            det_max_width=det_max_width,
            frame_stride=frame_stride,
            score_thresh=score_thresh,
            already_25fps=already_25fps,
            stage_job_id=stage_job_id,
            stage_to_volume=False,
        )
        stems_stats = dict(stems_stats)
        stems_stats.setdefault("client_wall_s", round(time.monotonic() - t0, 2))
        return bytes(bg_flac), stems_stats, dict(raw_tracks)

    def convert_voices(
        self,
        speaker_ref_windows: dict[str, list[list[float]]],
        clips_by_speaker: dict[str, list[tuple[str, bytes]]],
        *,
        stage_job_id: str,
        fallback_video_bytes: bytes = b"",
        tau: float = 0.3,
    ) -> tuple[dict[str, bytes], dict[str, Any]]:
        converted, stats = self._get_worker().convert_speaker_voices.remote(
            speaker_ref_windows,
            clips_by_speaker,
            stage_job_id=stage_job_id,
            fallback_video_bytes=fallback_video_bytes,
            tau=tau,
        )
        return {str(k): bytes(v) for k, v in converted.items()}, dict(stats)

    def synthesize_drama3(
        self,
        refs: dict[str, dict[str, Any]],
        jobs: list[dict[str, Any]],
        *,
        max_workers: int = 16,
    ) -> tuple[dict[str, bytes], dict[str, Any]]:
        out_map, stats = self._get_worker().synthesize_drama3_batch.remote(
            refs,
            jobs,
            max_workers=max_workers,
        )
        return {str(k): bytes(v) for k, v in out_map.items()}, dict(stats)

    def render(
        self,
        render_jobs: list[dict[str, Any]],
        audio_bytes_map: dict[str, bytes],
        *,
        stage_job_id: str,
        video_bytes: bytes = b"",
        mode: str | None = None,
        lipsync_preset: str = "fast",
    ) -> tuple[bytes, dict[str, Any]]:
        use_mode = mode or self.default_mode
        worker = self._get_worker()
        try:
            mp4_bytes, stats = worker.run_lipsync_slice.remote(
                b"",
                render_jobs,
                audio_bytes_map,
                mode=use_mode,
                already_25fps=True,
                chunk_index=0,
                stage_job_id=stage_job_id,
                frame_range=None,
                audio_offset_frames=0,
                lipsync_preset=lipsync_preset,
            )
            return bytes(mp4_bytes), dict(stats)
        except FileNotFoundError:
            if not video_bytes:
                raise
            mp4_bytes, stats = worker.run_lipsync_slice.remote(
                video_bytes,
                render_jobs,
                audio_bytes_map,
                mode=use_mode,
                already_25fps=False,
                chunk_index=0,
                stage_job_id=None,
                frame_range=None,
                audio_offset_frames=0,
                lipsync_preset=lipsync_preset,
            )
            return bytes(mp4_bytes), dict(stats)

    def cleanup(self, stage_job_id: str) -> bool:
        try:
            return bool(self._get_worker().cleanup_job.remote(stage_job_id))
        except Exception:
            return False


def create_gpu_client(settings: Settings) -> GPUWorkerClient:
    """Instantiate the Modal serverless GPU client (`dubsync-modal-engine::DubSyncWorker`)."""
    app_name = getattr(settings, "modal_app_name", "dubsync-modal-engine") or "dubsync-modal-engine"
    return GPUClient(app_name=app_name)
