"""Unit tests for GPU VRAM / compute-capability auto-configuration and Stage 3–4 kernel selection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import libredub.gpu.worker as worker_mod
import libredub.stage4_lipsync.gpu_fast_dit as fast_dit_mod
from libredub.gpu.profile import (
    build_gpu_profile,
    select_dit_attention_backend,
    select_dit_linear_precision,
    select_drama3_moe_cpu_expert_layers,
)
from libredub.gpu.worker import LibreDubWorker
from libredub.stage3_voice.gpu_drama3 import AudioCppDrama3Engine


def test_rtx5090_32gb_sm120_profile_preserves_full_blackwell_speed() -> None:
    p = build_gpu_profile(name="NVIDIA GeForce RTX 5090", total_vram_gib=31.84, cc_major=12, cc_minor=0)
    assert not p.is_low_vram
    assert p.arch_tag == "sm120"
    assert p.drama3_moe_cpu_expert_layers == 0
    assert p.drama3_context_length == 4096
    assert p.drama3_codec_window_frames == 0
    assert p.drama3_perf_mode == "cuda_perf"
    assert p.openvoice_cpu_when_drama3_hot is False
    assert p.dit_linear_precision == "fp8_rowwise"
    assert p.dit_attention_backend == "sage2pp_fp8_sm120"
    assert p.vae_chunk_t == 4
    assert p.composite_batch_size == 64
    assert p.offload_dit_for_vae is False
    assert p.offload_vae_for_dit is False
    assert p.dit_sequential_cfg is False
    assert p.stagger_tbdub_load is False
    assert p.inductor_cache_subdir("2.11.0+cu128") == "inductor_cache_sm120_pt211"


def test_rtx4090_24gb_sm89_profile_auto_config() -> None:
    p = build_gpu_profile(name="NVIDIA GeForce RTX 4090", total_vram_gib=23.64, cc_major=8, cc_minor=9)
    assert p.is_low_vram
    assert p.arch_tag == "sm89"
    assert p.supports_fp8 is True
    assert p.drama3_moe_cpu_expert_layers == 10
    assert p.drama3_context_length == 2048
    assert p.drama3_codec_window_frames == 32
    assert p.openvoice_cpu_when_drama3_hot is True
    assert p.dit_linear_precision == "fp8_rowwise"
    assert p.dit_attention_backend == "sage2pp_fp8_sm89"
    assert p.vae_chunk_t == 2
    assert p.composite_batch_size == 32
    assert p.empty_cache_before_vae is True
    assert p.stagger_tbdub_load is True
    assert p.offload_dit_for_vae is False
    assert p.offload_vae_for_dit is False
    assert p.dit_sequential_cfg is False
    assert p.inductor_cache_subdir("2.11.0+cu128") == "inductor_cache_sm89_pt211"


def test_l4_22gb_sm89_profile_gives_extra_drama3_headroom() -> None:
    p = build_gpu_profile(name="NVIDIA L4", total_vram_gib=22.25, cc_major=8, cc_minor=9)
    assert p.is_low_vram
    assert p.drama3_moe_cpu_expert_layers == 12
    assert p.drama3_context_length == 2048
    assert p.dit_linear_precision == "fp8_rowwise"
    assert p.dit_attention_backend == "sage2pp_fp8_sm89"
    assert p.vae_chunk_t == 2


def test_rtx3090_24gb_sm86_profile_uses_ampere_int8_and_triton_sage() -> None:
    p = build_gpu_profile(name="NVIDIA GeForce RTX 3090", total_vram_gib=23.68, cc_major=8, cc_minor=6)
    assert p.is_low_vram
    assert p.arch_tag == "sm86"
    assert p.supports_fp8 is False
    assert p.supports_int8_tc is True
    assert p.drama3_moe_cpu_expert_layers == 10
    assert p.dit_linear_precision == "int8_rowwise"
    assert p.dit_attention_backend == "sage2_fp16_triton"
    assert p.vae_chunk_t == 2
    assert p.offload_dit_for_vae is False
    assert p.inductor_cache_subdir("2.11.0+cu128") == "inductor_cache_sm86_pt211"


def test_high_vram_and_legacy_cc_profiles() -> None:
    h100 = build_gpu_profile(name="NVIDIA H100", total_vram_gib=79.6, cc_major=9, cc_minor=0)
    assert not h100.is_low_vram
    assert h100.drama3_moe_cpu_expert_layers == 0
    assert h100.dit_linear_precision == "fp8_rowwise"
    assert h100.dit_attention_backend == "sage2pp_fp8_sm90"
    assert h100.vae_chunk_t == 6

    a100 = build_gpu_profile(name="NVIDIA A100", total_vram_gib=79.1, cc_major=8, cc_minor=0)
    assert a100.dit_linear_precision == "int8_rowwise"
    assert a100.dit_attention_backend == "sage2_fp16_sm80"
    assert a100.vae_chunk_t == 6

    turing = build_gpu_profile(name="NVIDIA RTX Titan", total_vram_gib=24.0, cc_major=7, cc_minor=5)
    assert turing.dit_linear_precision == "bf16"
    assert turing.dit_attention_backend == "sdpa"
    assert turing.offload_dit_for_vae is True


def test_gpu_profile_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIBREDUB_DRAMA3_MOE_CPU_LAYERS", "10")
    monkeypatch.setenv("LIBREDUB_DRAMA3_CONTEXT_LENGTH", "3072")
    p = build_gpu_profile(name="RTX 4090", total_vram_gib=24.0, cc_major=8, cc_minor=9)
    assert p.drama3_moe_cpu_expert_layers == 10
    assert p.drama3_context_length == 3072


def test_drama3_engine_config_24gb_vs_32gb() -> None:
    p5090 = build_gpu_profile(name="RTX 5090", total_vram_gib=32.0, cc_major=12, cc_minor=0)
    cfg5090 = AudioCppDrama3Engine.from_gpu_profile(p5090, model_path="/models/d3.gguf").build_server_config()
    opts5090 = cfg5090["models"][0]["session_options"]
    assert opts5090["moe_cpu_expert_layers"] == 0
    assert opts5090["fish_drama3.context_length"] == 4096
    assert "moe_cpu_expert_mmap" not in opts5090
    assert "fish_drama3.codec_window_frames" not in opts5090

    p4090 = build_gpu_profile(name="RTX 4090", total_vram_gib=24.0, cc_major=8, cc_minor=9)
    cfg4090 = AudioCppDrama3Engine.from_gpu_profile(p4090, model_path="/models/d3.gguf").build_server_config()
    opts4090 = cfg4090["models"][0]["session_options"]
    assert opts4090["moe_cpu_expert_layers"] == 10
    assert opts4090["moe_cpu_expert_mmap"] is True
    assert opts4090["fish_drama3.context_length"] == 2048
    assert opts4090["fish_drama3.codec_window_frames"] == 32
    assert opts4090["fish_drama3.codec_overlap"] is True


def test_fast_dit_kernel_fallback_chains_and_probing(monkeypatch: pytest.MonkeyPatch) -> None:
    p4090 = build_gpu_profile(name="RTX 4090", total_vram_gib=24.0, cc_major=8, cc_minor=9)
    p3090 = build_gpu_profile(name="RTX 3090", total_vram_gib=24.0, cc_major=8, cc_minor=6)
    p5090 = build_gpu_profile(name="RTX 5090", total_vram_gib=32.0, cc_major=12, cc_minor=0)

    # sm_89: fused-bias FP8 fails -> cleanly falls back to unfused-bias FP8
    attempted: list[str] = []

    def _probe_lin(backend: str, _dev: Any) -> bool:
        attempted.append(backend)
        return backend == "fp8_rowwise_unfused_bias"

    monkeypatch.setattr(fast_dit_mod, "_probe_linear_backend", _probe_lin)
    assert fast_dit_mod.resolve_linear_backend(p4090, "cuda:0") == "fp8_rowwise_unfused_bias"
    assert attempted == ["fp8_rowwise", "fp8_rowwise_unfused_bias"]

    # sm_86: never probes FP8; tries int8_rowwise -> bf16
    attempted.clear()
    monkeypatch.setattr(fast_dit_mod, "_probe_linear_backend", lambda b, _d: (attempted.append(b), b == "int8_rowwise")[1])
    assert fast_dit_mod.resolve_linear_backend(p3090, "cuda:0") == "int8_rowwise"
    assert attempted == ["int8_rowwise"]

    # sm_86 when int8 fails -> falls back cleanly to bf16
    attempted.clear()
    monkeypatch.setattr(fast_dit_mod, "_probe_linear_backend", lambda b, _d: (attempted.append(b), b == "bf16")[1])
    assert fast_dit_mod.resolve_linear_backend(p3090, "cuda:0") == "bf16"
    assert attempted == ["int8_rowwise", "bf16"]

    # Attention probing: sm_120 prefers sage2pp_fp8_sm120; sm_86 falls back to sdpa if sage unavailable
    attn_tried: list[str] = []
    monkeypatch.setattr(
        fast_dit_mod,
        "_probe_attention_backend",
        lambda b, _d: (attn_tried.append(b), b == "sage2pp_fp8_sm120")[1],
    )
    assert fast_dit_mod.resolve_attention_backend(p5090, "cuda:0") == "sage2pp_fp8_sm120"
    assert attn_tried == ["sage2pp_fp8_sm120"]

    attn_tried.clear()
    monkeypatch.setattr(
        fast_dit_mod,
        "_probe_attention_backend",
        lambda b, _d: (attn_tried.append(b), b == "sdpa")[1],
    )
    assert fast_dit_mod.resolve_attention_backend(p3090, "cuda:0") == "sdpa"
    assert attn_tried == ["sage2_fp16_triton", "sdpa"]


def test_worker_24gb_runs_openvoice_on_cpu_when_drama3_is_hot(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    p4090 = build_gpu_profile(name="RTX 4090", total_vram_gib=23.6, cc_major=8, cc_minor=9)
    devices_used: list[str] = []
    unloaded: list[bool] = []

    class _FakeDrama3:
        def unload(self, _rec: Any) -> None:
            unloaded.append(True)

    class _Converter:
        def __init__(self, *_args: Any, device: str = "cuda:0") -> None:
            devices_used.append(device)

        def convert_speaker_clips(self, *_a: Any, **_k: Any):
            return {"a": b"wav"}, {}

    monkeypatch.setattr(worker_mod, "ensure_openvoice_v2_weights", lambda: (tmp_path, tmp_path, tmp_path))
    monkeypatch.setattr(worker_mod, "_OpenVoiceV2Converter", _Converter)

    w = LibreDubWorker(gpu_profile=p4090)
    try:
        # Stage a clean_vocals_44k.wav file
        _, _, clean_44k, _ = w._stage_job("j1", b"VID")
        clean_44k.write_bytes(b"RIFF")

        # Case 1: Drama 3 already preloaded/hot on 24 GB -> OpenVoice runs on CPU, Drama 3 stays HOT!
        w._active_engine = "drama3"
        w._drama3_engine = _FakeDrama3()  # type: ignore[assignment]
        w.convert_voices_batch({}, {}, stage_job_id="j1")
        assert devices_used[-1] == "cpu"
        assert unloaded == []
        assert w._active_engine == "drama3"

        # Case 2: GPU is idle -> OpenVoice uses cuda:0 normally
        w._active_engine = "idle"
        w.convert_voices_batch({}, {}, stage_job_id="j1")
        assert devices_used[-1] == "cuda:0"
    finally:
        w._drama3_engine = None
        w.shutdown()


def test_worker_startup_propagates_24gb_profile_to_drama3_and_inductor(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    p4090 = build_gpu_profile(name="RTX 4090", total_vram_gib=23.6, cc_major=8, cc_minor=9)
    monkeypatch.setenv("LIBREDUB_MODELS_DIR", str(tmp_path))
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    w = LibreDubWorker(gpu_profile=p4090)
    try:
        w.startup()
        assert w._drama3_engine is not None
        assert w._drama3_engine.moe_cpu_expert_layers == 10
        assert w._drama3_engine.context_length == 2048
        assert w._drama3_engine.codec_window_frames == 32
        assert "sm89" in worker_mod.os.environ["TORCHINDUCTOR_CACHE_DIR"]
        assert worker_mod.os.environ.get("PYTORCH_CUDA_ALLOC_CONF") == "expandable_segments:True"
    finally:
        w.shutdown()


def test_16gb_and_12gb_lossless_profiles() -> None:
    # 16 GB class (RTX 4080 / 4070 Ti Super / 4060 Ti 16 GB / RTX 5080): ~15.6–16.0 GiB usable
    rtx4080 = build_gpu_profile(name="NVIDIA GeForce RTX 4080", total_vram_gib=15.68, cc_major=8, cc_minor=9)
    assert rtx4080.is_low_vram is True
    assert rtx4080.is_ultra_low_vram is True
    assert rtx4080.drama3_moe_cpu_expert_layers == 26
    assert rtx4080.drama3_context_length == 2048
    assert rtx4080.drama3_codec_window_frames == 32
    assert rtx4080.openvoice_cpu_when_drama3_hot is True
    assert rtx4080.dit_linear_precision == "fp8_rowwise"
    assert rtx4080.dit_attention_backend == "sage2pp_fp8_sm89"
    assert rtx4080.vae_chunk_t == 1
    assert rtx4080.composite_batch_size == 16
    assert rtx4080.offload_dit_for_vae is True
    assert rtx4080.offload_vae_for_dit is True
    assert rtx4080.dit_sequential_cfg is True
    assert rtx4080.stagger_tbdub_load is True

    # 16 GB Blackwell (RTX 5080)
    rtx5080 = build_gpu_profile(name="NVIDIA GeForce RTX 5080", total_vram_gib=15.92, cc_major=12, cc_minor=0)
    assert rtx5080.is_ultra_low_vram is True
    assert rtx5080.drama3_moe_cpu_expert_layers == 26
    assert rtx5080.dit_linear_precision == "fp8_rowwise"
    assert rtx5080.dit_attention_backend == "sage2pp_fp8_sm120"
    assert rtx5080.dit_sequential_cfg is True
    assert rtx5080.offload_vae_for_dit is True
    assert rtx5080.offload_dit_for_vae is True

    # 12 GB class (RTX 4070 / 3060 12 GB): ~11.7 GiB usable
    rtx4070 = build_gpu_profile(name="NVIDIA GeForce RTX 4070", total_vram_gib=11.72, cc_major=8, cc_minor=9)
    assert rtx4070.is_ultra_low_vram is True
    assert rtx4070.drama3_moe_cpu_expert_layers == 32
    assert rtx4070.vae_chunk_t == 1
    assert rtx4070.dit_sequential_cfg is True


def test_helper_tables_sanity() -> None:
    assert select_drama3_moe_cpu_expert_layers(32.0) == 0
    assert select_drama3_moe_cpu_expert_layers(24.0) == 10
    assert select_drama3_moe_cpu_expert_layers(22.2) == 12
    assert select_drama3_moe_cpu_expert_layers(16.0) == 26
    assert select_drama3_moe_cpu_expert_layers(12.0) == 32
    assert select_dit_linear_precision(12, 0) == "fp8_rowwise"
    assert select_dit_linear_precision(8, 9) == "fp8_rowwise"
    assert select_dit_linear_precision(8, 6) == "int8_rowwise"
    assert select_dit_attention_backend(12, 0) == "sage2pp_fp8_sm120"
    assert select_dit_attention_backend(8, 9) == "sage2pp_fp8_sm89"
    assert select_dit_attention_backend(8, 6) == "sage2_fp16_triton"
