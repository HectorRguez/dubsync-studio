"""Unified GPU worker client for DubSync Studio (Modal 1x H100 `DubSyncWorker` or Colab HTTP)."""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from app.config import Settings


class GPUWorkerClient(Protocol):
    """Minimal GPU worker interface for Stage 1 Stems/ASD + Setup B Voice Cloning (OpenVoice v2 + Fish Drama 3) + TBDub Rendering."""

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
        run_asr: bool = True,
        source_lang: str | None = None,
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
        max_workers: int = 4,
    ) -> tuple[dict[str, bytes], dict[str, Any]]: ...

    def synthesize_drama3_stock_anchors(
        self,
        anchors: list[dict[str, Any]],
        *,
        max_workers: int = 4,
    ) -> tuple[dict[str, bytes], dict[str, Any]]: ...

    def spawn_drama3_warmup(self) -> None: ...

    def spawn_qwen4_warmup(self) -> None: ...

    def qwen4_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        reasoning_effort: str = "low",
        max_tokens: int = 16384,
        temperature: float | None = None,
        top_p: float | None = None,
    ) -> dict[str, Any]: ...

    def render(
        self,
        render_jobs: list[dict[str, Any]],
        audio_bytes_map: dict[str, bytes],
        *,
        stage_job_id: str,
        video_bytes: bytes = b"",
        mode: str | None = None,
    ) -> tuple[bytes, dict[str, Any]]: ...

    def cleanup(self, stage_job_id: str) -> bool: ...


@dataclass
class ModalH100Client:
    """Client talking to the Modal H100 `DubSyncWorker` + `FishDrama3Worker` + `Qwen4DirectorWorker` classes."""

    app_name: str = "dubsync-modal-engine"
    class_name: str = "DubSyncWorker"
    drama3_class_name: str = "FishDrama3Worker"
    qwen4_class_name: str = "Qwen4DirectorWorker"
    default_mode: str = "fast_fp8_sage_compile"
    backend_name: str = "modal_h100"
    _worker: Any = None
    _drama3_worker: Any = None
    _qwen4_worker: Any = None

    def _get_worker(self) -> Any:
        if self._worker is None:
            import modal

            self._worker = modal.Cls.from_name(self.app_name, self.class_name)()
        return self._worker

    def _get_drama3_worker(self) -> Any:
        if self._drama3_worker is None:
            import modal

            self._drama3_worker = modal.Cls.from_name(self.app_name, self.drama3_class_name)()
        return self._drama3_worker

    def _get_qwen4_worker(self) -> Any:
        if self._qwen4_worker is None:
            import modal

            self._qwen4_worker = modal.Cls.from_name(self.app_name, self.qwen4_class_name)()
        return self._qwen4_worker

    def warmup(self, mode: str | None = None) -> dict[str, Any]:
        return dict(self._get_worker().warmup.remote(mode=mode or self.default_mode))

    def spawn_drama3_warmup(self) -> None:
        """Fire-and-forget warmup so Fish Audio Drama 3 boots in parallel with Stage 1 & Stage 2."""
        try:
            self._get_drama3_worker().warmup.spawn()
        except Exception:
            pass

    def spawn_qwen4_warmup(self) -> None:
        """Fire-and-forget warmup so Qwen4-35B-A3B boots in parallel with Stage 1 Prepare."""
        try:
            self._get_qwen4_worker().warmup.spawn()
        except Exception:
            pass

    def qwen4_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        reasoning_effort: str = "low",
        max_tokens: int = 16384,
        temperature: float | None = None,
        top_p: float | None = None,
    ) -> dict[str, Any]:
        return dict(
            self._get_qwen4_worker().chat_completion.remote(
                messages,
                reasoning_effort=reasoning_effort,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
            )
        )

    def synthesize_drama3_stock_anchors(
        self,
        anchors: list[dict[str, Any]],
        *,
        max_workers: int = 4,
    ) -> tuple[dict[str, bytes], dict[str, Any]]:
        out_map, stats = self._get_drama3_worker().synthesize_stock_anchors.remote(
            anchors,
            max_workers=max_workers,
        )
        return {str(k): bytes(v) for k, v in out_map.items()}, dict(stats)

    def synthesize_drama3(
        self,
        refs: dict[str, dict[str, Any]],
        jobs: list[dict[str, Any]],
        *,
        max_workers: int = 4,
    ) -> tuple[dict[str, bytes], dict[str, Any]]:
        out_map, stats = self._get_drama3_worker().synthesize_batch.remote(
            refs,
            jobs,
            max_workers=max_workers,
        )
        return {str(k): bytes(v) for k, v in out_map.items()}, dict(stats)

    def prepare(
        self,
        video_bytes: bytes,
        *,
        stage_job_id: str,
        det_max_width: int = 640,
        frame_stride: int = 3,
        score_thresh: float = 0.45,
        already_25fps: bool = False,
        run_asr: bool = True,
        source_lang: str | None = None,
    ) -> tuple[bytes, dict[str, Any], dict[str, Any]]:
        bg_flac, stems_stats, raw_tracks = self._get_worker().prepare_media_and_stems.remote(
            video_bytes,
            det_max_width=det_max_width,
            frame_stride=frame_stride,
            score_thresh=score_thresh,
            already_25fps=already_25fps,
            stage_job_id=stage_job_id,
            stage_to_volume=False,
            run_asr=run_asr,
            source_lang=source_lang,
        )
        return bytes(bg_flac), dict(stems_stats), dict(raw_tracks)

    def convert_voices(
        self,
        speaker_ref_windows: dict[str, list[list[float]]],
        clips_by_speaker: dict[str, list[tuple[str, bytes]]],
        *,
        stage_job_id: str,
        fallback_video_bytes: bytes = b"",
        tau: float = 0.3,
    ) -> tuple[dict[str, bytes], dict[str, Any]]:
        worker = self._get_worker()
        try:
            converted, stats = worker.convert_speaker_voices.remote(
                speaker_ref_windows,
                clips_by_speaker,
                stage_job_id=stage_job_id,
                fallback_video_bytes=b"",
                tau=tau,
            )
            return {str(k): bytes(v) for k, v in converted.items()}, dict(stats)
        except Exception as exc:
            if fallback_video_bytes and ("FileNotFoundError" in repr(exc) or "clean_vocals_44k.wav missing" in str(exc)):
                converted, stats = worker.convert_speaker_voices.remote(
                    speaker_ref_windows,
                    clips_by_speaker,
                    stage_job_id=None,
                    fallback_video_bytes=fallback_video_bytes,
                    tau=tau,
                )
                return {str(k): bytes(v) for k, v in converted.items()}, dict(stats)
            raise

    def render(
        self,
        render_jobs: list[dict[str, Any]],
        audio_bytes_map: dict[str, bytes],
        *,
        stage_job_id: str,
        video_bytes: bytes = b"",
        mode: str | None = None,
    ) -> tuple[bytes, dict[str, Any]]:
        worker = self._get_worker()
        use_mode = mode or self.default_mode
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
            )
            return bytes(mp4_bytes), dict(stats)
        except Exception as exc:
            # If the container scaled down between prepare() and render() (e.g. after a UI pause),
            # transparently resend source video_bytes once so render always succeeds without Modal Volume writes.
            if video_bytes and ("FileNotFoundError" in repr(exc) or "Staged 25fps video missing" in str(exc)):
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
                )
                return bytes(mp4_bytes), dict(stats)
            raise

    def cleanup(self, stage_job_id: str) -> bool:
        try:
            return bool(self._get_worker().cleanup_job.remote(stage_job_id))
        except Exception:
            return False


class ColabHTTPClient:
    """Client talking to `deploy/colab_dev_worker.py` (Single-GPU HTTP Worker: local GPU, VM, or Colab Pro — $0 Modal)."""

    backend_name: str = "single_gpu_http"

    def __init__(self, base_url: str, *, timeout_s: float = 900.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.default_mode = "fast_bf16_compile"
        try:
            with httpx.Client(timeout=20.0) as client:
                resp = client.get(f"{self.base_url}/health")
                resp.raise_for_status()
                info = resp.json()
                self.default_mode = str(info.get("recommended_mode") or self.default_mode)
        except Exception:
            pass

    def spawn_drama3_warmup(self) -> None:
        """No-op on a single-GPU worker (stages swap VRAM cleanly on demand)."""
        return None

    def spawn_qwen4_warmup(self) -> None:
        """No-op on a single-GPU worker (stages swap VRAM cleanly on demand)."""
        return None

    def prepare(
        self,
        video_bytes: bytes,
        *,
        stage_job_id: str,
        det_max_width: int = 640,
        frame_stride: int = 3,
        score_thresh: float = 0.45,
        already_25fps: bool = False,
        run_asr: bool = True,
        source_lang: str | None = None,
    ) -> tuple[bytes, dict[str, Any], dict[str, Any]]:
        with httpx.Client(timeout=self.timeout_s) as client:
            # Prefer unified `/prepare` (includes Whisper-large-v3-turbo + ECAPA + Light-ASD + 10Hz envelope)
            params: dict[str, Any] = {
                "det_max_width": det_max_width,
                "frame_stride": frame_stride,
                "score_thresh": score_thresh,
                "already_25fps": str(already_25fps).lower(),
                "stage_job_id": stage_job_id,
                "run_asr": str(bool(run_asr)).lower(),
            }
            if source_lang:
                params["source_lang"] = source_lang
            r_prep = client.post(
                f"{self.base_url}/prepare",
                params=params,
                content=video_bytes,
            )
            if r_prep.status_code != 404:
                r_prep.raise_for_status()
                data = r_prep.json()
                bg_flac = base64.b64decode(data["bg_flac_b64"])
                stems_stats = dict(data.get("stems_stats") or {})
                raw_tracks = dict(data.get("raw_tracks") or {})
            else:
                r_stems = client.post(
                    f"{self.base_url}/stems",
                    params={"return_flac_bg_only": "true", "stage_job_id": stage_job_id},
                    content=video_bytes,
                )
                r_stems.raise_for_status()
                bg_flac = r_stems.content
                stems_stats = json.loads(r_stems.headers.get("X-Stems-Stats", "{}"))

                r_track = client.post(
                    f"{self.base_url}/track",
                    params={
                        "det_max_width": det_max_width,
                        "frame_stride": frame_stride,
                        "score_thresh": score_thresh,
                        "already_25fps": str(already_25fps).lower(),
                        "stage_job_id": stage_job_id,
                    },
                    content=video_bytes,
                )
                r_track.raise_for_status()
                raw_tracks = r_track.json()

        for shot in raw_tracks.get("shots", []):
            if "keyframe_jpg_b64" in shot:
                shot["keyframe_jpg"] = base64.b64decode(shot.pop("keyframe_jpg_b64"))
        return bg_flac, stems_stats, raw_tracks

    def qwen4_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        reasoning_effort: str = "low",
        max_tokens: int = 16384,
        temperature: float | None = None,
        top_p: float | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "messages": messages,
            "reasoning_effort": reasoning_effort,
            "max_tokens": int(max_tokens),
            "temperature": temperature,
            "top_p": top_p,
        }
        with httpx.Client(timeout=self.timeout_s) as client:
            resp = client.post(f"{self.base_url}/qwen4/chat", json=payload)
            resp.raise_for_status()
            return dict(resp.json())

    def synthesize_drama3_stock_anchors(
        self,
        anchors: list[dict[str, Any]],
        *,
        max_workers: int = 8,
    ) -> tuple[dict[str, bytes], dict[str, Any]]:
        payload = {"anchors": anchors, "max_workers": int(max_workers)}
        with httpx.Client(timeout=self.timeout_s) as client:
            resp = client.post(f"{self.base_url}/drama3/stock_anchors", json=payload)
            resp.raise_for_status()
            data = resp.json()
        out_map = {str(k): base64.b64decode(v) for k, v in (data.get("audio_b64") or {}).items()}
        return out_map, dict(data.get("stats") or {})

    def synthesize_drama3(
        self,
        refs: dict[str, dict[str, Any]],
        jobs: list[dict[str, Any]],
        *,
        max_workers: int = 16,
    ) -> tuple[dict[str, bytes], dict[str, Any]]:
        refs_b64 = {
            spk: {
                "wav_b64": base64.b64encode(bytes(entry["wav_bytes"])).decode("ascii"),
                "ref_text": str(entry.get("ref_text") or ""),
            }
            for spk, entry in refs.items()
        }
        payload = {"refs": refs_b64, "jobs": jobs, "max_workers": int(max_workers)}
        with httpx.Client(timeout=self.timeout_s) as client:
            resp = client.post(f"{self.base_url}/drama3/synthesize", json=payload)
            resp.raise_for_status()
            data = resp.json()
        out_map = {str(k): base64.b64decode(v) for k, v in (data.get("audio_b64") or {}).items()}
        return out_map, dict(data.get("stats") or {})

    def convert_voices(
        self,
        speaker_ref_windows: dict[str, list[list[float]]],
        clips_by_speaker: dict[str, list[tuple[str, bytes]]],
        *,
        stage_job_id: str,
        fallback_video_bytes: bytes = b"",
        tau: float = 0.3,
    ) -> tuple[dict[str, bytes], dict[str, Any]]:
        del fallback_video_bytes
        payload = {
            "stage_job_id": stage_job_id,
            "tau": tau,
            "speaker_ref_windows": speaker_ref_windows,
            "clips_by_speaker_b64": {
                spk: [[k, base64.b64encode(v).decode("ascii")] for k, v in entries]
                for spk, entries in clips_by_speaker.items()
            },
        }
        with httpx.Client(timeout=self.timeout_s) as client:
            resp = client.post(f"{self.base_url}/convert_voices", json=payload)
            resp.raise_for_status()
            data = resp.json()
        converted = {k: base64.b64decode(v) for k, v in (data.get("converted_b64") or {}).items()}
        return converted, dict(data.get("stats") or {})

    def render(
        self,
        render_jobs: list[dict[str, Any]],
        audio_bytes_map: dict[str, bytes],
        *,
        stage_job_id: str,
        video_bytes: bytes = b"",
        mode: str | None = None,
    ) -> tuple[bytes, dict[str, Any]]:
        use_mode = mode or self.default_mode
        audio_b64 = {k: base64.b64encode(v).decode("ascii") for k, v in audio_bytes_map.items()}
        payload = {
            "video_slice_b64": "",
            "local_render_jobs": render_jobs,
            "audio_slice_b64_map": audio_b64,
            "mode": use_mode,
            "already_25fps": True,
            "chunk_index": 0,
            "stage_job_id": stage_job_id,
            "frame_range": None,
            "audio_offset_frames": 0,
        }
        with httpx.Client(timeout=self.timeout_s) as client:
            resp = client.post(f"{self.base_url}/lipsync_slice", json=payload)
            if resp.status_code >= 500 and video_bytes:
                payload["video_slice_b64"] = base64.b64encode(video_bytes).decode("ascii")
                payload["already_25fps"] = False
                payload["stage_job_id"] = None
                resp = client.post(f"{self.base_url}/lipsync_slice", json=payload)
            resp.raise_for_status()
            stats = json.loads(resp.headers.get("X-Slice-Stats", "{}"))
            return resp.content, stats

    def cleanup(self, stage_job_id: str) -> bool:
        try:
            with httpx.Client(timeout=30.0) as client:
                r = client.post(f"{self.base_url}/cleanup/{stage_job_id}")
                return r.status_code == 200
        except Exception:
            return False

    def reset_timeline(self) -> None:
        try:
            with httpx.Client(timeout=15.0) as client:
                client.post(f"{self.base_url}/timeline/reset")
        except Exception:
            pass

    def get_timeline(self) -> list[dict[str, Any]]:
        try:
            with httpx.Client(timeout=15.0) as client:
                r = client.get(f"{self.base_url}/timeline")
                if r.status_code == 200:
                    return list(r.json().get("events") or [])
        except Exception:
            pass
        return []


SingleGPUHTTPClient = ColabHTTPClient


def create_gpu_client(settings: Settings) -> GPUWorkerClient:
    """Instantiate the configured GPU client (Single-GPU/Colab HTTP if set, else Modal H100)."""
    worker_url = (
        getattr(settings, "gpu_worker_url", "") or getattr(settings, "colab_worker_url", "") or ""
    ).strip()
    if worker_url:
        return SingleGPUHTTPClient(worker_url)
    app_name = getattr(settings, "modal_app_name", "dubsync-modal-engine") or "dubsync-modal-engine"
    return ModalH100Client(app_name=app_name)
