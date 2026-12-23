"""Single-GPU worker lifecycle manager (24 GB+ CUDA GPUs: RTX 3090, RTX 4090, L4, RTX 5090).

Orchestrates sequential VRAM handoffs across one GPU using auto-detected `GPUProfile`:
  1. Stage 1 Prepare: 3-pass RoFormer + BF16 Resemble || NVENC 25fps + RetinaFace/OC-SORT -> Light-ASD -> free VRAM.
  2. Stage 3a Anchor: OpenVoice v2 timbre adaptation (runs on CPU when Drama 3 is hot on <=26 GB GPUs).
  3. Stage 3c Voice:  audio.cpp Drama 3 (auto-scales `moe_cpu_expert_layers` & `context_length` to VRAM) -> unload.
  4. Stage 4 Lip-Sync:  TBDub V1.1 Teacher (auto-selects FP8/INT8/BF16 + SageAttention/SDPA + Wan2.2_VAE chunk_t).
"""

from __future__ import annotations

import concurrent.futures
import gc
import os
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from libredub.common.ffmpeg import normalize_video_to_25fps_bt709
from libredub.config import gpu_cost_usd
from libredub.gpu.profile import GPUProfile, detect_gpu_profile
from libredub.gpu.timeline import GanttRecorder
from libredub.gpu.weights import (
    AUDIOCPP_SERVER_BIN,
    drama3_gguf_path,
    ensure_drama3_weights,
    ensure_openvoice_v2_weights,
    ensure_stems_weights,
    ensure_vision_asd_weights,
    inductor_cache_dir,
    models_root,
)
from libredub.stage1_prepare.gpu_active_speaker import _LightASDScorer, _extract_tracks_and_asd_gpu
from libredub.stage1_prepare.gpu_faces import _RetinaFaceGPU
from libredub.stage1_prepare.gpu_stems import _build_stems_separators, _run_stems_impl
from libredub.stage3_voice.gpu_drama3 import AudioCppDrama3Engine, clean_text_for_drama3
from libredub.stage3_voice.gpu_openvoice import _OpenVoiceV2Converter
from libredub.stage4_lipsync.gpu_fast_dit import build_fast_dit_engine
from libredub.stage4_lipsync.gpu_tbdub import _decode_video_frames_rgb, _load_tbdub_pipeline, _run_tbdub_slice_impl


class LibreDubWorker:
    """Single-GPU worker managing Stage 1, Stage 3, and Stage 4 sequentially across 24 GB+ CUDA GPUs."""

    def __init__(self, *, gpu_profile: GPUProfile | None = None) -> None:
        self._gpu_lock = threading.Lock()
        self._recorder = GanttRecorder()
        self._gpu_profile: GPUProfile | None = gpu_profile
        self._active_engine: str = "idle"
        self._stems_seps: Any = None
        self._tbdub_pipeline: Any = None
        self._tbdub_fast_fn: Any = None
        self._drama3_engine: AudioCppDrama3Engine | None = None
        self._base_tmp = Path(tempfile.mkdtemp(prefix="libredub_worker_"))
        self._local_jobs_dir = self._base_tmp / "staged_jobs"
        self._local_jobs_dir.mkdir(parents=True, exist_ok=True)
        self._recent_job_ids: list[str] = []

    def _get_profile(self) -> GPUProfile:
        if self._gpu_profile is None:
            self._gpu_profile = detect_gpu_profile()
        return self._gpu_profile

    def startup(self) -> None:
        profile = self._get_profile()
        if profile.is_low_vram:
            os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(inductor_cache_dir(profile))
        os.environ["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "1"
        os.environ["TORCHINDUCTOR_AUTOGRAD_CACHE"] = "1"
        self._drama3_engine = AudioCppDrama3Engine.from_gpu_profile(
            profile,
            model_path=str(drama3_gguf_path()),
            server_bin=AUDIOCPP_SERVER_BIN,
            port=8012,
            voice_dir=self._base_tmp / "audiocpp_voices",
        )
        print(
            f"[LibreDubWorker] Ready on {profile.name} ({profile.total_vram_gib:.1f} GiB, {profile.arch_tag}) "
            f"models={models_root()}, audiocpp_threads={self._drama3_engine.threads}, "
            f"drama3_cpu_moe={self._drama3_engine.moe_cpu_expert_layers}, "
            f"drama3_ctx={self._drama3_engine.context_length}, "
            f"dit={profile.dit_linear_precision}+{profile.dit_attention_backend}, "
            f"vae_chunk_t={profile.vae_chunk_t}, seq_cfg={profile.dit_sequential_cfg}, "
            f"swap_vae_dit={profile.offload_vae_for_dit}/{profile.offload_dit_for_vae}",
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
        behind Stage 2 directing, and TBDub + Wan2.2_VAE load behind subtitles and FLAC encoding).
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
                print(f"[LibreDubWorker/preload] Background preload '{tgt}' skipped: {exc}", flush=True)

        threading.Thread(target=_bg_load, name=f"libredub-preload-{tgt}", daemon=True).start()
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

    def _stage_job(self, stage_job_id: str, video_bytes: bytes = b"") -> tuple[Path, Path, Path, Path]:
        """Job files on local NVMe: `(source, 25 fps video, clean vocals 44.1 kHz, clean vocals 16 kHz)`."""
        job_dir = self._local_jobs_dir / stage_job_id
        source_mp4 = job_dir / "source.mp4"
        if video_bytes:
            job_dir.mkdir(parents=True, exist_ok=True)
            source_mp4.write_bytes(video_bytes)
        return (
            source_mp4,
            job_dir / "source_25fps.mp4",
            job_dir / "clean_vocals_44k.wav",
            job_dir / "clean_vocals_16k.wav",
        )

    # ------------------------------------------------------------------
    # Stage 1: Stems + Denoise || 25fps NVENC + RetinaFace + OC-SORT -> Light-ASD
    # ------------------------------------------------------------------
    def prepare_media_and_stems(
        self,
        video_bytes: bytes,
        *,
        stage_job_id: str,
        transcribe: bool = False,
        source_lang: str = "",
    ) -> tuple[bytes, dict[str, Any], dict[str, Any]]:
        t0 = time.monotonic()
        if stage_job_id not in self._recent_job_ids:
            self._recent_job_ids.append(stage_job_id)
        self._prune_local_jobs(keep=3)
        source_mp4, video_25fps, clean_vox_44k, clean_vox_16k = self._stage_job(stage_job_id, video_bytes)
        asr_vox_16k = clean_vox_16k.with_name("asr_vocals_16k.wav") if transcribe else None

        with self._gpu_lock:
            self._prepare_for_engine("stems")

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                # Start 25fps NVENC normalization IMMEDIATELY so it overlaps with RoFormer + Resemble loading!
                f_norm = pool.submit(normalize_video_to_25fps_bt709, source_mp4, video_25fps)

                ensure_stems_weights()
                if self._stems_seps is None:
                    with self._recorder.span(
                        stage="Stage 1 Prepare",
                        sub_stage="Load RoFormer + Resemble",
                        engine="prepare",
                        phase="load",
                    ):
                        self._stems_seps = _build_stems_separators()

                with self._recorder.span(
                    stage="Stage 1 Prepare",
                    sub_stage="3-pass Stems+Denoise || 25fps NVENC + RetinaFace/OC-SORT -> Light-ASD",
                    engine="prepare",
                    phase="compute",
                ):
                    stems_kwargs: dict[str, Any] = {
                        "clean_vocals_44k_path": clean_vox_44k,
                        "clean_vocals_16k_path": clean_vox_16k,
                    }
                    if asr_vox_16k is not None:
                        stems_kwargs["asr_vocals_16k_path"] = asr_vox_16k
                    f_stems = pool.submit(
                        _run_stems_impl,
                        source_mp4,
                        self._stems_seps,
                        **stems_kwargs,
                    )
                    norm_s = f_norm.result()

                    def _wait_clean_vocals() -> Path | None:
                        f_stems.result()
                        return clean_vox_16k if clean_vox_16k.exists() else None

                    retina_p, asd_p, _ = ensure_vision_asd_weights()
                    raw_tracks = _extract_tracks_and_asd_gpu(
                        str(video_25fps),
                        _RetinaFaceGPU(retina_p, max_width=640),
                        _LightASDScorer(asd_p, device="cuda:0"),
                        fps=25.0,
                        wait_clean_vocals_fn=_wait_clean_vocals,
                    )
                    bg_flac, stems_stats = f_stems.result()

            with self._recorder.span(stage="Swap", sub_stage="Release Stage 1 VRAM", engine="prepare", phase="unload"):
                self._free_local_torch()
                self._active_engine = "idle"

            if transcribe:
                from libredub.stage1_prepare.gpu_whisper import transcribe_whisper_turbo
                from libredub.stage1_prepare.windows import extract_vocal_windows_from_envelope

                asr_input = asr_vox_16k if (asr_vox_16k is not None and asr_vox_16k.exists()) else clean_vox_16k
                speech_wins = extract_vocal_windows_from_envelope(stems_stats.get("vocal_env_25hz_db") or [], fps=25.0)
                with self._recorder.span(
                    stage="Stage 1 Prepare",
                    sub_stage="Whisper large-v3-turbo ASR",
                    engine="whisper",
                    phase="compute",
                ):
                    stems_stats["transcript"] = transcribe_whisper_turbo(
                        asr_input,
                        vocal_windows=speech_wins,
                        source_lang=source_lang,
                        device="cuda:0",
                    )
                self._free_local_torch()

            raw_tracks["stats"]["norm_s"] = round(norm_s, 2)

        wall_s = round(time.monotonic() - t0, 2)
        raw_tracks["stats"]["wall_s"] = wall_s
        stems_stats["combined_prepare_s"] = wall_s
        stems_stats["usd"] = gpu_cost_usd(wall_s)
        print(
            f"[LibreDubWorker/prepare] {raw_tracks['total_frames']}f in {wall_s:.2f}s "
            f"(stems={stems_stats['total_s']}s, norm={norm_s:.2f}s, shots={len(raw_tracks['shots'])})",
            flush=True,
        )
        return bg_flac, stems_stats, raw_tracks

    # ------------------------------------------------------------------
    # Stage 3a (zero-API-key): Drama 3 default native voice anchor
    # ------------------------------------------------------------------
    def synthesize_anchor_local(
        self,
        text: str,
        *,
        target_lang: str,
        accent: str,
        casting: str = "",
        speaker_id: str = "SPEAKER_00",
    ) -> bytes:
        from libredub.stage3_voice.anchors import format_drama3_anchor_input

        prompt_text = format_drama3_anchor_input(
            text,
            target_lang=target_lang,
            accent=accent,
            casting=casting,
        )
        if not prompt_text:
            raise ValueError(f"Empty anchor text for {speaker_id}")

        with self._gpu_lock:
            self._prepare_for_engine("drama3")
            ensure_drama3_weights()
            assert self._drama3_engine is not None
            self._drama3_engine.ensure_awake(self._recorder)

            payload = {
                "model": self._drama3_engine.api_model_name,
                "input": prompt_text,
                "response_format": "wav",
                "options": {
                    "temperature": self._drama3_engine.temperature,
                    "top_p": self._drama3_engine.top_p,
                    "top_k": self._drama3_engine.top_k,
                    "max_tokens": 1024,
                },
            }
            with self._recorder.span(
                stage="Stage 3a Anchor",
                sub_stage=f"audio.cpp Drama 3 default voice ({speaker_id})",
                engine="audiocpp_drama3",
                phase="compute",
            ):
                import httpx

                with httpx.Client(
                    base_url=self._drama3_engine.base_url,
                    timeout=httpx.Timeout(180.0, connect=10.0),
                ) as http_client:
                    last_err = ""
                    for attempt in range(2):
                        try:
                            resp = http_client.post("/v1/audio/speech", json=payload)
                            if resp.status_code >= 400:
                                detail = resp.text.strip()[:800]
                                raise RuntimeError(f"HTTP {resp.status_code} from audiocpp_server: {detail}")
                            wav_out = resp.content
                            if len(wav_out) < 200:
                                raise RuntimeError(f"Short WAV response ({len(wav_out)} bytes)")
                            return wav_out
                        except Exception as exc:
                            last_err = str(exc)
                            time.sleep(0.5 * (attempt + 1))
                    raise RuntimeError(f"Drama 3 default-voice anchor failed for {speaker_id}: {last_err}")

    # ------------------------------------------------------------------
    # Stage 3a: OpenVoice v2 Native Anchor Timbre Adaptation
    # ------------------------------------------------------------------
    def convert_voices_batch(
        self,
        speaker_ref_windows: dict[str, list[list[float]]],
        clips_by_speaker: dict[str, list[tuple[str, bytes]]],
        *,
        stage_job_id: str,
        fallback_video_bytes: bytes = b"",
        tau: float = 0.3,
    ) -> tuple[dict[str, bytes], dict[str, Any]]:
        t0 = time.monotonic()
        profile = self._get_profile()
        with self._gpu_lock:
            # OpenVoice v2 is only ~131 MB. When Drama 3 was preloaded behind Stage 2:
            #   - On <=26 GiB GPUs (RTX 4090 / 3090 / L4): run OpenVoice v2 on CPU (~1s, 0 VRAM)
            #     so Drama 3 stays hot without risking OOM or a 10s unload/reload cycle!
            #   - On >26 GiB GPUs (RTX 5090 32 GB+): keep Drama 3 hot and run on cuda:0 if >=2 GiB free.
            keep_drama3_hot = False
            openvoice_device = "cuda:0"
            if self._active_engine == "drama3":
                if profile.openvoice_cpu_when_drama3_hot:
                    keep_drama3_hot = True
                    openvoice_device = "cpu"
                else:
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
            _, _, clean_44k, _ = self._stage_job(stage_job_id)
            if not clean_44k.exists():
                if not fallback_video_bytes:
                    raise FileNotFoundError(f"Staged clean_vocals_44k.wav missing for job '{stage_job_id}'.")
                # The worker restarted after Stage 1: separate the vocals again (unloads Drama 3 if needed).
                self._prepare_for_engine("openvoice")
                keep_drama3_hot = False
                openvoice_device = "cuda:0"
                ensure_stems_weights()
                source_mp4, *_ = self._stage_job(stage_job_id, fallback_video_bytes)
                _run_stems_impl(source_mp4, _build_stems_separators(), clean_vocals_44k_path=clean_44k)
                self._free_local_torch()

            with self._recorder.span(stage="Stage 3a Anchor", sub_stage="OpenVoice v2", engine="openvoice", phase="compute"):
                converter = _OpenVoiceV2Converter(*ensure_openvoice_v2_weights(), device=openvoice_device)
                try:
                    converted_map, stats = converter.convert_speaker_clips(
                        clean_44k, speaker_ref_windows, clips_by_speaker, tau=tau
                    )
                finally:
                    del converter
                    if openvoice_device.startswith("cuda"):
                        self._free_local_torch()
                    else:
                        gc.collect()
                    if not keep_drama3_hot:
                        self._active_engine = "idle"

        wall_s = round(time.monotonic() - t0, 2)
        stats["wall_s"] = wall_s
        stats["usd"] = gpu_cost_usd(wall_s)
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

            with tempfile.TemporaryDirectory(prefix="libredub_d3_") as tmp:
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
                                    if resp.status_code >= 400:
                                        detail = resp.text.strip()[:800]
                                        raise RuntimeError(f"HTTP {resp.status_code} from audiocpp_server: {detail}")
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
                                failed[key] = last_err[:800]

        wall_s = round(time.monotonic() - t0, 2)
        stats = {
            "engine": "audiocpp_drama3",
            "clips_synthesized": len(synth_wavs),
            "clips_failed": failed,
            "wall_s": wall_s,
            "usd": gpu_cost_usd(wall_s),
        }
        print(
            f"[LibreDubWorker/drama3] {len(synth_wavs)}/{len(jobs)} clips in {wall_s:.2f}s (failed={len(failed)})",
            flush=True,
        )
        return synth_wavs, stats

    # ------------------------------------------------------------------
    # Stage 4: TBDub V1.1 Lip-Sync (FP8 weights + Sage2++ + default compile + Wan2.2_VAE)
    # ------------------------------------------------------------------
    def _ensure_tbdub_loaded(self) -> None:
        if self._tbdub_pipeline is not None and self._tbdub_fast_fn is not None:
            return
        profile = self._get_profile()
        with self._recorder.span(stage="Stage 4 Lip-Sync", sub_stage="Load TBDub V1.1 + Wan2.2_VAE", engine="tbdub", phase="load"):
            self._tbdub_pipeline, prompt_emb = _load_tbdub_pipeline(gpu_profile=profile)
            self._tbdub_fast_fn = build_fast_dit_engine(self._tbdub_pipeline, prompt_emb, gpu_profile=profile)

    def run_lipsync_slice(
        self,
        video_bytes: bytes,
        render_jobs: list[dict[str, Any]],
        audio_bytes_map: dict[str, bytes],
        *,
        stage_job_id: str,
        export_alpha_overlays: bool = False,
        source_fps_str: str = "",
    ) -> tuple[bytes, dict[str, Any]]:
        t0 = time.monotonic()
        _, video_25fps, _, _ = self._stage_job(stage_job_id)
        if not video_25fps.exists():
            if not video_bytes:
                raise FileNotFoundError(f"Staged 25fps video missing for job '{stage_job_id}'.")
            source_mp4, *_ = self._stage_job(stage_job_id, video_bytes)
            normalize_video_to_25fps_bt709(source_mp4, video_25fps)

        # Decode before taking the GPU lock: it overlaps the background TBDub load that holds the lock.
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            decoding = pool.submit(_decode_video_frames_rgb, video_25fps)
            with self._gpu_lock:
                self._prepare_for_engine("tbdub")
                self._ensure_tbdub_loaded()
                frames_rgb = decoding.result()
                ready_s = round(time.monotonic() - t0, 2)
                lin_tag = getattr(self._tbdub_fast_fn, "linear_backend", "fp8_rowwise")
                attn_tag = getattr(self._tbdub_fast_fn, "attention_backend", "sage2pp")
                with self._recorder.span(
                    stage="Stage 4 Lip-Sync",
                    sub_stage=f"TBDub {lin_tag}+{attn_tag} ({len(render_jobs)} spans)",
                    engine="tbdub",
                    phase="compute",
                    meta={"spans": len(render_jobs), "linear": lin_tag, "attention": attn_tag},
                ):
                    mp4_bytes, stats = _run_tbdub_slice_impl(
                        frames_rgb,
                        render_jobs,
                        audio_bytes_map,
                        pipeline=self._tbdub_pipeline,
                        fast_model_fn=self._tbdub_fast_fn,
                        export_alpha_overlays=export_alpha_overlays,
                        source_fps_str=source_fps_str,
                        gpu_profile=self._get_profile(),
                    )
        wall_s = round(time.monotonic() - t0, 2)
        stats.update(load_and_decode_s=ready_s, wall_total_s=wall_s, actual_run_usd=gpu_cost_usd(wall_s))
        return mp4_bytes, stats
