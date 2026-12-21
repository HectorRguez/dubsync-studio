"""Single-GPU RTX 5090 (32 GB Blackwell sm_120) worker lifecycle manager.

Orchestrates sequential VRAM handoffs across one GPU:
  1. Stage 1 Prepare: 3-pass RoFormer + BF16 Resemble || NVENC 25fps + RetinaFace/OC-SORT -> Light-ASD -> free VRAM.
  2. Stage 3a Anchor: OpenVoice v2 timbre adaptation -> free VRAM.
  3. Stage 3c Voice:  audio.cpp Drama 3 (24.98 GiB, stays HOT across Hydrogen Pass-2) -> unload.
  4. Stage 5 Render:  TBDub V1.1 Teacher (Native FP8 + Sage2++ + shared compile + Wan2.2_VAE chunk_t=4, <=16.1 GiB).
"""

from __future__ import annotations

import concurrent.futures
import gc
import json
import os
import shutil
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from dubsync.common.ffmpeg import normalize_video_to_25fps_bt709
from dubsync.gpu.weights import (
    AUDIOCPP_SERVER_BIN,
    drama3_gguf_path,
    ensure_drama3_weights,
    ensure_openvoice_v2_weights,
    ensure_stems_weights,
    ensure_vision_asd_weights,
    inductor_cache_dir,
    models_root,
)
from dubsync.stage1_prepare.gpu_active_speaker import _LightASDScorer, _extract_tracks_and_asd_gpu
from dubsync.stage1_prepare.gpu_faces import _RetinaFaceGPU
from dubsync.stage1_prepare.gpu_stems import _build_stems_separators, _run_stems_impl
from dubsync.stage3_voice.gpu_drama3 import AudioCppDrama3Engine, GanttRecorder, clean_text_for_drama3
from dubsync.stage3_voice.gpu_openvoice import _OpenVoiceV2Converter
from dubsync.stage5_lipsync.gpu_fast_dit import build_fast_dit_engine
from dubsync.stage5_lipsync.gpu_tbdub import _decode_video_frames_rgb, _load_tbdub_pipeline, _run_tbdub_slice_impl


def _hourly_rate_per_s() -> float:
    return float(os.environ.get("DUBSYNC_GPU_HOURLY_USD", "1.89")) / 3600.0


class DubSyncWorker:
    """Single-GPU RTX 5090 worker managing Stage 1, Stage 3, and Stage 5 sequentially."""

    def __init__(self) -> None:
        self._gpu_lock = threading.Lock()
        self._recorder = GanttRecorder()
        self._active_engine: str = "idle"
        self._stems_seps: Any = None
        self._tbdub_pipeline: Any = None
        self._tbdub_prompt_emb: Any = None
        self._tbdub_fast_fn: Any = None
        self._drama3_engine: AudioCppDrama3Engine | None = None
        self._base_tmp = Path(tempfile.mkdtemp(prefix="dubsync_worker_"))
        self._local_jobs_dir = self._base_tmp / "staged_jobs"
        self._local_jobs_dir.mkdir(parents=True, exist_ok=True)
        self._recent_job_ids: list[str] = []

    def startup(self) -> None:
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(inductor_cache_dir())
        os.environ["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "1"
        os.environ["TORCHINDUCTOR_AUTOGRAD_CACHE"] = "1"
        self._drama3_engine = AudioCppDrama3Engine(
            model_path=str(drama3_gguf_path()),
            server_bin=AUDIOCPP_SERVER_BIN,
            port=8012,
            voice_dir=self._base_tmp / "audiocpp_voices",
        )
        print(
            f"[DubSyncWorker] Ready on RTX 5090 (models={models_root()}, "
            f"audiocpp_threads={self._drama3_engine.threads})",
            flush=True,
        )

    def shutdown(self) -> None:
        if self._drama3_engine is not None:
            self._drama3_engine.unload(self._recorder)
        self._free_local_torch()
        shutil.rmtree(self._base_tmp, ignore_errors=True)

    def _free_local_torch(self) -> None:
        self._stems_seps = None
        self._tbdub_fast_fn = None
        self._tbdub_prompt_emb = None
        self._tbdub_pipeline = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass

    def _prepare_for_engine(self, target: str) -> None:
        if self._active_engine == target:
            return
        if self._active_engine == "drama3" and self._drama3_engine is not None:
            self._drama3_engine.unload(self._recorder)
        if self._active_engine in ("stems", "tbdub", "openvoice"):
            with self._recorder.span(
                stage="Swap",
                sub_stage=f"Release {self._active_engine} VRAM",
                engine=self._active_engine,
                phase="unload",
            ):
                self._free_local_torch()
        self._active_engine = target

    def _prune_local_jobs(self, keep: int = 3) -> None:
        while len(self._recent_job_ids) > keep:
            old_id = self._recent_job_ids.pop(0)
            shutil.rmtree(self._local_jobs_dir / old_id, ignore_errors=True)

    def reset_timeline(self) -> None:
        self._recorder.reset()

    def get_timeline(self) -> list[dict[str, Any]]:
        return self._recorder.snapshot()

    def preload_engine(self, target: str) -> bool:
        """Asynchronously warm the requested GPU engine (`drama3` or `tbdub`) in a background thread.

        Used by the pipeline orchestrator to hide model loading (e.g. Drama 3's ~9.6s cold boot
        behind Stage 2 Vertex AI Director, and TBDub + Wan2.2_VAE load behind Stage 4/FLAC prep).
        Serialized safely by `self._gpu_lock` so active GPU stages never collide.
        """
        tgt = str(target or "").strip().lower()
        if tgt not in ("drama3", "tbdub"):
            return False

        def _bg_load() -> None:
            try:
                with self._gpu_lock:
                    if tgt == "drama3":
                        if self._active_engine == "drama3" and self._drama3_engine and self._drama3_engine.state == "awake":
                            return
                        self._prepare_for_engine("drama3")
                        ensure_drama3_weights()
                        assert self._drama3_engine is not None
                        self._drama3_engine.ensure_awake(self._recorder)
                    elif tgt == "tbdub":
                        if self._active_engine == "tbdub" and self._tbdub_pipeline is not None and self._tbdub_fast_fn is not None:
                            return
                        self._prepare_for_engine("tbdub")
                        self._ensure_tbdub_loaded()
            except Exception as exc:
                print(f"[DubSyncWorker/preload] Background preload '{tgt}' skipped: {exc}", flush=True)

        threading.Thread(target=_bg_load, name=f"dubsync-preload-{tgt}", daemon=True).start()
        return True

    def cleanup_job(self, stage_job_id: str) -> bool:
        if not stage_job_id:
            return False
        job_dir = self._local_jobs_dir / stage_job_id
        existed = job_dir.exists()
        shutil.rmtree(job_dir, ignore_errors=True)
        if stage_job_id in self._recent_job_ids:
            self._recent_job_ids.remove(stage_job_id)
        return existed

    # ------------------------------------------------------------------
    # Stage 1: Stems + Denoise + SNR Gate || 25fps NVENC + RetinaFace + OC-SORT -> Light-ASD
    # ------------------------------------------------------------------
    def prepare_media_and_stems(
        self,
        video_bytes: bytes,
        *,
        det_max_width: int = 640,
        already_25fps: bool = False,
        stage_job_id: str | None = None,
    ) -> tuple[bytes, dict[str, Any], dict[str, Any]]:
        t0 = time.monotonic()
        if stage_job_id:
            if stage_job_id not in self._recent_job_ids:
                self._recent_job_ids.append(stage_job_id)
            self._prune_local_jobs(keep=3)

        with self._gpu_lock:
            self._prepare_for_engine("stems")

            with tempfile.TemporaryDirectory(prefix="dubsync_prep_") as tmp:
                work = Path(tmp)
                job_dir = (self._local_jobs_dir / stage_job_id) if stage_job_id else work
                job_dir.mkdir(parents=True, exist_ok=True)
                clean_vox_16k = job_dir / "clean_vocals_16k.wav"
                clean_vox_44k = job_dir / "clean_vocals_44k.wav"

                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                    # Start 25fps NVENC normalization IMMEDIATELY so it overlaps with RoFormer + Resemble loading!
                    f_norm = pool.submit(
                        normalize_video_to_25fps_bt709,
                        video_bytes,
                        already_25fps=already_25fps,
                        stage_job_id=stage_job_id,
                        local_stage_dir=self._local_jobs_dir,
                        fallback_work_dir=work,
                    )

                    ensure_stems_weights()
                    if self._stems_seps is None:
                        with self._recorder.span(
                            stage="Stage 1 Prepare",
                            sub_stage="Load RoFormer + Resemble",
                            engine="prepare",
                            phase="load",
                        ):
                            self._stems_seps = _build_stems_separators(
                                "RTX-5090",
                                str(self._base_tmp / "stems_p1"),
                                str(self._base_tmp / "stems_p2"),
                                str(self._base_tmp / "stems_p3"),
                            )

                    with self._recorder.span(
                        stage="Stage 1 Prepare",
                        sub_stage="3-pass Stems+Denoise || 25fps NVENC + RetinaFace/OC-SORT -> Light-ASD",
                        engine="prepare",
                        phase="compute",
                    ):
                        f_stems = pool.submit(
                            _run_stems_impl,
                            video_bytes,
                            "RTX-5090",
                            preloaded_seps=self._stems_seps,
                            return_flac_bg_only=True,
                            save_clean_vocals_16k_path=clean_vox_16k,
                            save_clean_vocals_44k_path=clean_vox_44k,
                        )
                        _in_mp4, video_25fps, norm_s = f_norm.result()
                        stems_box: dict[str, Any] = {}

                        def _wait_clean_vocals() -> Path | None:
                            if "res" not in stems_box:
                                stems_box["res"] = f_stems.result()
                            return clean_vox_16k if clean_vox_16k.exists() else None

                        retina_p, asd_p, _ = ensure_vision_asd_weights()
                        retinaface = _RetinaFaceGPU(retina_p, max_width=det_max_width)
                        light_asd = _LightASDScorer(asd_p, device="cuda:0")
                        try:
                            raw_tracks = _extract_tracks_and_asd_gpu(
                                str(video_25fps),
                                retinaface,
                                light_asd,
                                clean_vox_16k,
                                fps=25.0,
                                wait_clean_vocals_fn=_wait_clean_vocals,
                            )
                        finally:
                            del retinaface, light_asd
                        if "res" not in stems_box:
                            stems_box["res"] = f_stems.result()
                        _, bg_flac, stems_stats = stems_box["res"]

            with self._recorder.span(stage="Swap", sub_stage="Release Stage 1 VRAM", engine="prepare", phase="unload"):
                self._free_local_torch()
                self._active_engine = "idle"

            raw_tracks["stats"]["norm_s"] = round(norm_s, 2)

        wall_s = round(time.monotonic() - t0, 2)
        raw_tracks["stats"]["wall_s"] = wall_s
        stems_stats["combined_prepare_s"] = wall_s
        stems_stats["usd"] = round(wall_s * _hourly_rate_per_s(), 5)
        print(
            f"[DubSyncWorker/prepare] {raw_tracks['total_frames']}f in {wall_s:.2f}s "
            f"(stems={stems_stats['total_s']}s, norm={norm_s:.2f}s, shots={len(raw_tracks['shots'])})",
            flush=True,
        )
        return bg_flac, stems_stats, raw_tracks

    # ------------------------------------------------------------------
    # Stage 3a: OpenVoice v2 Native Anchor Timbre Adaptation
    # ------------------------------------------------------------------
    def convert_voices_batch(
        self,
        speaker_ref_windows: dict[str, list[list[float]]],
        clips_by_speaker: dict[str, list[tuple[str, bytes]]],
        *,
        stage_job_id: str | None = None,
        fallback_video_bytes: bytes = b"",
        tau: float = 0.3,
    ) -> tuple[dict[str, bytes], dict[str, Any]]:
        t0 = time.monotonic()
        with self._gpu_lock:
            # OpenVoice v2 uses only ~131 MB (~0.3 GiB peak). If Drama 3 was preloaded behind Stage 2
            # and >= 2.0 GiB VRAM is free on the 32 GB RTX 5090, keep Drama 3 HOT instead of unloading!
            keep_drama3_hot = False
            if self._active_engine == "drama3":
                try:
                    import torch

                    if torch.cuda.is_available():
                        free_b, _ = torch.cuda.mem_get_info(0)
                        if free_b >= 2 * (1024**3):
                            keep_drama3_hot = True
                except Exception:
                    keep_drama3_hot = False
            if not keep_drama3_hot:
                self._prepare_for_engine("openvoice")
            with tempfile.TemporaryDirectory(prefix="dubsync_ov2_") as tmp:
                work = Path(tmp)
                clean_44k = (self._local_jobs_dir / stage_job_id / "clean_vocals_44k.wav") if stage_job_id else None
                if clean_44k is None or not clean_44k.exists():
                    if not fallback_video_bytes:
                        raise FileNotFoundError(
                            f"Staged clean_vocals_44k.wav missing for job '{stage_job_id}' and no fallback video given."
                        )
                    if keep_drama3_hot:
                        self._prepare_for_engine("openvoice")
                        keep_drama3_hot = False
                    ensure_stems_weights()
                    clean_44k = work / "fallback_clean_44k.wav"
                    _run_stems_impl(
                        fallback_video_bytes,
                        "RTX-5090",
                        return_flac_bg_only=True,
                        save_clean_vocals_44k_path=clean_44k,
                    )
                    self._free_local_torch()

                with self._recorder.span(stage="Stage 3a Anchor", sub_stage="OpenVoice v2", engine="openvoice", phase="compute"):
                    ov_repo, ov_cfg, ov_ckpt = ensure_openvoice_v2_weights()
                    converter = _OpenVoiceV2Converter(ov_repo, ov_cfg, ov_ckpt, device="cuda:0")
                    try:
                        converted_map, stats = converter.convert_speaker_clips(
                            clean_44k,
                            speaker_ref_windows,
                            clips_by_speaker,
                            tau=tau,
                        )
                    finally:
                        del converter
                        self._free_local_torch()
                        if not keep_drama3_hot:
                            self._active_engine = "idle"

        wall_s = round(time.monotonic() - t0, 2)
        stats["wall_s"] = wall_s
        stats["usd"] = round(wall_s * _hourly_rate_per_s(), 5)
        return converted_map, stats

    # ------------------------------------------------------------------
    # Stage 3c: audio.cpp Drama 3 (stays HOT across Hydrogen Pass-2!)
    # ------------------------------------------------------------------
    def synthesize_drama3_batch(
        self,
        refs: dict[str, dict[str, Any]],
        jobs: list[dict[str, Any]],
    ) -> tuple[dict[str, bytes], dict[str, Any]]:
        t0 = time.monotonic()
        if not jobs:
            return {}, {"clips_synthesized": 0, "wall_s": 0.0, "usd": 0.0}

        with self._gpu_lock:
            self._prepare_for_engine("drama3")
            ensure_drama3_weights()
            assert self._drama3_engine is not None
            self._drama3_engine.ensure_awake(self._recorder)

            with tempfile.TemporaryDirectory(prefix="dubsync_d3_") as tmp:
                work = Path(tmp)
                ref_paths: dict[str, tuple[str, str]] = {}
                for spk_id, ref_info in refs.items():
                    wav_b = ref_info.get("wav_bytes") or b""
                    ref_txt = str(ref_info.get("text") or "").strip()
                    if not wav_b or not ref_txt:
                        continue
                    safe_k = "".join(c if c.isalnum() or c == "_" else "_" for c in str(spk_id))
                    rp = work / f"ref_{safe_k}.wav"
                    if len(wav_b) >= 4 and wav_b[:4] == b"fLaC":
                        import io as _io
                        import soundfile as sf

                        arr, sr = sf.read(_io.BytesIO(wav_b), dtype="float32")
                        sf.write(str(rp), arr, sr, subtype="PCM_16")
                    else:
                        rp.write_bytes(wav_b)
                    ref_paths[str(spk_id)] = (str(rp), ref_txt)

                synth_wavs: dict[str, bytes] = {}
                failed: dict[str, str] = {}

                with self._recorder.span(
                    stage="Stage 3c Voice",
                    sub_stage=f"audio.cpp Drama 3 ({len(jobs)} clips)",
                    engine="audiocpp_drama3",
                    phase="compute",
                    meta={"n_jobs": len(jobs)},
                ):
                    import httpx

                    with httpx.Client(
                        base_url=self._drama3_engine.base_url,
                        timeout=httpx.Timeout(180.0, connect=10.0),
                    ) as http_client:
                        for job in jobs:
                            key = str(job["key"])
                            spk_id = str(job["speaker_id"])
                            if spk_id not in ref_paths:
                                failed[key] = f"missing ref for {spk_id}"
                                continue
                            ref_path_str, ref_txt = ref_paths[spk_id]
                            raw_text = str(job.get("text") or "").strip()
                            style = str(job.get("delivery_style") or "").strip()
                            clean_txt = clean_text_for_drama3(raw_text, delivery_style=style)
                            if not clean_txt:
                                failed[key] = "empty text"
                                continue
                            payload = {
                                "model": self._drama3_engine.api_model_name,
                                "input": clean_txt,
                                "voice_ref": ref_path_str,
                                "reference_text": ref_txt,
                                "response_format": "wav",
                                "options": {
                                    "temperature": self._drama3_engine.temperature,
                                    "top_p": self._drama3_engine.top_p,
                                    "top_k": self._drama3_engine.top_k,
                                    "max_tokens": 1024,
                                },
                            }
                            last_err = ""
                            for attempt in range(2):
                                try:
                                    resp = http_client.post("/v1/audio/speech", json=payload)
                                    resp.raise_for_status()
                                    wav_out = resp.content
                                    if len(wav_out) < 200:
                                        raise RuntimeError(f"Short WAV response ({len(wav_out)} bytes)")
                                    synth_wavs[key] = wav_out
                                    last_err = ""
                                    break
                                except Exception as exc:
                                    last_err = str(exc)
                                    time.sleep(0.5 * (attempt + 1))
                            if last_err:
                                failed[key] = last_err[:200]

        wall_s = round(time.monotonic() - t0, 2)
        stats = {
            "engine": "audiocpp_drama3",
            "clips_synthesized": len(synth_wavs),
            "clips_failed": failed,
            "wall_s": wall_s,
            "usd": round(wall_s * _hourly_rate_per_s(), 5),
        }
        print(
            f"[DubSyncWorker/drama3] {len(synth_wavs)}/{len(jobs)} clips in {wall_s:.2f}s (failed={len(failed)})",
            flush=True,
        )
        return synth_wavs, stats

    # ------------------------------------------------------------------
    # Stage 5: TBDub V1.1 Lip-Sync (INT8 W8A8 + Sage2++ + default compile + Wan2.2_VAE)
    # ------------------------------------------------------------------
    def _ensure_tbdub_loaded(self) -> None:
        if self._tbdub_pipeline is not None and self._tbdub_fast_fn is not None:
            return
        with self._recorder.span(stage="Stage 5 Lip-Sync", sub_stage="Load TBDub V1.1 + Wan2.2_VAE", engine="tbdub", phase="load"):
            self._tbdub_pipeline, self._tbdub_prompt_emb, _ = _load_tbdub_pipeline()
            self._tbdub_fast_fn = build_fast_dit_engine(self._tbdub_pipeline, self._tbdub_prompt_emb)

    def run_lipsync_slice(
        self,
        video_bytes: bytes,
        render_jobs: list[dict[str, Any]],
        audio_bytes_map: dict[str, bytes],
        *,
        stage_job_id: str | None = None,
        already_25fps: bool = False,
        seed: int = 42,
        export_alpha_overlays: bool = False,
        source_fps_str: str = "",
    ) -> tuple[bytes, dict[str, Any]]:
        with self._gpu_lock:
            local_v25: str | None = None
            if stage_job_id:
                cand = self._local_jobs_dir / stage_job_id / "source_25fps.mp4"
                if cand.exists():
                    local_v25 = str(cand)

            # Overlap staged 25fps video decode with TBDub + Wan2.2_VAE model load when cold!
            predecoded_frames = None
            dec_fut: concurrent.futures.Future | None = None
            dec_pool: concurrent.futures.ThreadPoolExecutor | None = None
            if local_v25 is not None and (self._tbdub_pipeline is None or self._tbdub_fast_fn is None):
                dec_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
                dec_fut = dec_pool.submit(_decode_video_frames_rgb, Path(local_v25))
            try:
                self._prepare_for_engine("tbdub")
                self._ensure_tbdub_loaded()
                if dec_fut is not None:
                    predecoded_frames = dec_fut.result()
            finally:
                if dec_pool is not None:
                    dec_pool.shutdown(wait=False)

            with self._recorder.span(
                stage="Stage 5 Lip-Sync",
                sub_stage=f"TBDub FP8+Sage2++ ({len(render_jobs)} spans)",
                engine="tbdub",
                phase="compute",
                meta={"spans": len(render_jobs)},
            ):
                mp4_bytes, stats = _run_tbdub_slice_impl(
                    b"" if local_v25 is not None else video_bytes,
                    render_jobs,
                    audio_bytes_map,
                    gpu_key="RTX-5090",
                    mode="fast_fp8_sage2pp_compile",
                    already_25fps=already_25fps,
                    seed=seed,
                    stage_job_id=stage_job_id,
                    preloaded=(self._tbdub_pipeline, self._tbdub_prompt_emb, self._tbdub_fast_fn),
                    local_v25_path=local_v25,
                    export_alpha_overlays=export_alpha_overlays,
                    source_fps_str=source_fps_str,
                    predecoded_frames=predecoded_frames,
                )
        return mp4_bytes, stats
