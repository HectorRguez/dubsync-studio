"""GPU hardware detection and automatic VRAM / compute-capability tuning.

Auto-detects the active CUDA GPU's VRAM and SM compute capability so 24 GB cards
(RTX 4090 sm_89, RTX 3090 sm_86, NVIDIA L4 sm_89) work out of the box with zero
manual flags, while 32 GB+ Blackwell cards (RTX 5090 sm_120) retain their exact
full-speed configuration (`moe_cpu_expert_layers=0`, native FP8 + SageAttention 2++).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

LOW_VRAM_THRESHOLD_GIB = 26.0
HIGH_VRAM_THRESHOLD_GIB = 36.0


@dataclass(frozen=True)
class GPUProfile:
    """Auto-tuned runtime profile for a single CUDA GPU."""

    name: str
    total_vram_gib: float
    cc_major: int
    cc_minor: int

    # Stage 3 (audio.cpp Drama 3 + OpenVoice v2)
    drama3_moe_cpu_expert_layers: int
    drama3_context_length: int
    drama3_codec_window_frames: int
    drama3_perf_mode: str
    openvoice_cpu_when_drama3_hot: bool

    # Stage 4 (TBDub V1.1 DiT + Wan2.2_VAE)
    dit_linear_precision: str  # "fp8_rowwise" | "int8_rowwise" | "bf16"
    dit_attention_backend: str  # "sage2pp_fp8_sm120" | "sage2pp_fp8_sm90" | "sage2pp_fp8_sm89" | "sage2_fp16_sm80" | "sage2_fp16_triton" | "sdpa"
    vae_chunk_t: int
    composite_batch_size: int
    offload_dit_for_vae: bool
    empty_cache_before_vae: bool
    stagger_tbdub_load: bool

    @property
    def cc(self) -> tuple[int, int]:
        return (self.cc_major, self.cc_minor)

    @property
    def arch_tag(self) -> str:
        if self.cc_major <= 0:
            return "cpu"
        return f"sm{self.cc_major}{self.cc_minor}"

    @property
    def is_low_vram(self) -> bool:
        return self.total_vram_gib <= LOW_VRAM_THRESHOLD_GIB

    @property
    def supports_fp8(self) -> bool:
        return self.cc >= (8, 9)

    @property
    def supports_int8_tc(self) -> bool:
        return self.cc >= (8, 0)

    def inductor_cache_subdir(self, torch_version: str = "") -> str:
        """Architecture- and PyTorch-version-scoped TorchInductor cache folder name.

        Preserves `inductor_cache_sm120_pt211` on RTX 5090 + PyTorch 2.11 so existing
        mounted caches remain valid without recompilation.
        """
        ver = torch_version.strip()
        if not ver:
            try:
                import torch

                ver = str(torch.__version__)
            except Exception:
                ver = "2.11"
        parts = ver.split("+")[0].split(".")
        pt_tag = f"pt{parts[0]}{parts[1]}" if len(parts) >= 2 else "pt211"
        arch = self.arch_tag if self.cc_major > 0 else "sm120"
        return f"inductor_cache_{arch}_{pt_tag}"


def select_dit_linear_precision(cc_major: int, cc_minor: int) -> str:
    """Pick the fastest supported DiT linear kernel family for compute capability `(cc_major, cc_minor)`."""
    cc = (int(cc_major), int(cc_minor))
    if cc >= (8, 9):
        return "fp8_rowwise"
    if cc >= (8, 0):
        return "int8_rowwise"
    return "bf16"


def select_dit_attention_backend(cc_major: int, cc_minor: int) -> str:
    """Pick the fastest supported self-attention backend for compute capability `(cc_major, cc_minor)`.

    Matches upstream SageAttention dispatch:
      - sm_120+ (Blackwell): FP8 PV + INT8 QK CUDA (`pv_accum_dtype="fp32+fp16"`)
      - sm_90   (Hopper):    FP8 PV + INT8 QK SM90 CUDA (`pv_accum_dtype="fp32+fp32"`)
      - sm_89   (Ada):       FP8 PV + INT8 QK CUDA (`pv_accum_dtype="fp32+fp16"`)
      - sm_80   (A100):      FP16 PV + INT8 QK SM80 CUDA (`pv_accum_dtype="fp32"`)
      - sm_86/87 (RTX 3090): FP16 PV + INT8 QK Triton (avoids sm_80 >99 KB shared-mem limit on GA102)
      - older / CPU:         PyTorch SDPA
    """
    cc = (int(cc_major), int(cc_minor))
    if cc >= (12, 0):
        return "sage2pp_fp8_sm120"
    if cc >= (9, 0):
        return "sage2pp_fp8_sm90"
    if cc >= (8, 9):
        return "sage2pp_fp8_sm89"
    if cc == (8, 0):
        return "sage2_fp16_sm80"
    if cc >= (8, 6):
        return "sage2_fp16_triton"
    return "sdpa"


def select_drama3_moe_cpu_expert_layers(total_vram_gib: float) -> int:
    """Select `moe_cpu_expert_layers` for Drama 3 Q4_K GGUF (~25.0 GiB full GPU footprint).

    Empirically verified on RTX 4090 (23.54 GiB): `moe_cpu_expert_layers=6` peaked at 22.74 GiB;
    each offloaded MoE layer frees ~0.50 GiB VRAM on `Jmica/Drama-3-GGUF` Q4_K_S:
      - > 26.0 GiB (RTX 5090 32 GB, A6000 48 GB, H100 80 GB): 0 CPU layers (100% GPU, ~25.0 GiB)
      - 23.0–26.0 GiB (RTX 4090 24 GB, RTX 3090 24 GB):       10 CPU layers (~20.7 GiB peak, ~3 GiB headroom)
      - 21.0–23.0 GiB (NVIDIA L4 ~22.3 GiB usable):           12 CPU layers (~19.7 GiB peak, ~2.6 GiB headroom)
      - 18.0–21.0 GiB (20 GB class):                          16 CPU layers (~17.5 GiB peak)
      - < 18.0 GiB (16 GB class):                             24 CPU layers (~13.5 GiB peak)
    """
    vram = float(total_vram_gib)
    if vram > LOW_VRAM_THRESHOLD_GIB:
        return 0
    if vram >= 23.0:
        return 10
    if vram >= 21.0:
        return 12
    if vram >= 18.0:
        return 16
    return 24


def build_gpu_profile(
    *,
    name: str,
    total_vram_gib: float,
    cc_major: int,
    cc_minor: int,
) -> GPUProfile:
    """Build a complete `GPUProfile` from raw GPU hardware properties (pure, deterministic, testable)."""
    vram = float(total_vram_gib)
    low_vram = vram <= LOW_VRAM_THRESHOLD_GIB

    moe_layers = select_drama3_moe_cpu_expert_layers(vram)
    env_moe = (os.environ.get("LIBREDUB_DRAMA3_MOE_CPU_LAYERS") or "").strip()
    if env_moe:
        moe_layers = max(0, min(40, int(env_moe)))

    ctx_len = 2048 if low_vram else 4096
    env_ctx = (os.environ.get("LIBREDUB_DRAMA3_CONTEXT_LENGTH") or "").strip()
    if env_ctx:
        ctx_len = max(512, int(env_ctx))

    codec_win = 32 if low_vram else 0
    dit_linear = select_dit_linear_precision(cc_major, cc_minor)
    dit_attn = select_dit_attention_backend(cc_major, cc_minor)

    if low_vram:
        vae_chunk_t = 2
    elif vram <= HIGH_VRAM_THRESHOLD_GIB:
        vae_chunk_t = 4
    else:
        vae_chunk_t = 6

    # BF16 DiT weights are ~12.6 GiB (vs ~6.3 GiB for FP8/INT8), so offload DiT during VAE decode on <=26 GiB cards.
    offload_dit = low_vram and (dit_linear == "bf16")

    return GPUProfile(
        name=str(name or "Unknown GPU"),
        total_vram_gib=round(vram, 2),
        cc_major=int(cc_major),
        cc_minor=int(cc_minor),
        drama3_moe_cpu_expert_layers=moe_layers,
        drama3_context_length=ctx_len,
        drama3_codec_window_frames=codec_win,
        drama3_perf_mode="cuda_perf",
        openvoice_cpu_when_drama3_hot=low_vram,
        dit_linear_precision=dit_linear,
        dit_attention_backend=dit_attn,
        vae_chunk_t=vae_chunk_t,
        composite_batch_size=32 if low_vram else 64,
        offload_dit_for_vae=offload_dit,
        empty_cache_before_vae=low_vram,
        stagger_tbdub_load=low_vram,
    )


def detect_gpu_profile(device_index: int = 0) -> GPUProfile:
    """Detect the active CUDA GPU's profile (falls back to a safe 32 GB sm_120 default if CUDA is unavailable)."""
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(device_index)
            major, minor = torch.cuda.get_device_capability(device_index)
            total_gib = float(props.total_memory) / float(1024**3)
            return build_gpu_profile(
                name=str(props.name),
                total_vram_gib=total_gib,
                cc_major=int(major),
                cc_minor=int(minor),
            )
    except Exception:
        pass
    # Fallback when called in CPU-only environments or unit tests without CUDA
    return build_gpu_profile(
        name="NVIDIA GeForce RTX 5090",
        total_vram_gib=32.0,
        cc_major=12,
        cc_minor=0,
    )
