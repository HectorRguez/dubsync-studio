"""GPU hardware detection and automatic VRAM / compute-capability tuning.

Auto-detects the active CUDA GPU's VRAM and SM compute capability so 24 GB cards
(RTX 4090 sm_89, RTX 3090 sm_86, NVIDIA L4 sm_89) work out of the box with zero
manual flags, while 32 GB+ Blackwell cards (RTX 5090 sm_120) retain their exact
full-speed configuration (`moe_cpu_expert_layers=0`, native FP8 + SageAttention 2++).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

ULTRA_LOW_VRAM_THRESHOLD_GIB = 18.0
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
    offload_vae_for_dit: bool
    dit_sequential_cfg: bool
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
    def is_ultra_low_vram(self) -> bool:
        return self.total_vram_gib <= ULTRA_LOW_VRAM_THRESHOLD_GIB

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

    Empirically verified on RTX 4090 (23.54 GiB, moe_cpu=6 -> 22.74 GiB) and RTX 3090
    (23.58 GiB, moe_cpu=10 -> 20.75 GiB); each offloaded MoE layer frees ~0.50 GiB VRAM
    on `Jmica/Drama-3-GGUF` Q4_K_S with zero quality loss:
      - > 26.0 GiB (RTX 5090 32 GB, A6000 48 GB, H100 80 GB): 0 CPU layers (100% GPU, ~25.0 GiB)
      - 23.0–26.0 GiB (RTX 4090 24 GB, RTX 3090 24 GB):       10 CPU layers (~20.75 GiB peak)
      - 21.0–23.0 GiB (NVIDIA L4 ~22.3 GiB usable):           12 CPU layers (~19.7 GiB peak)
      - 18.0–21.0 GiB (20 GB class):                          18 CPU layers (~16.7 GiB peak)
      - 14.5–18.0 GiB (16 GB class: RTX 5080/4080/4060Ti):    26 CPU layers (~12.8–13.3 GiB peak)
      - < 14.5 GiB (12 GB class: RTX 4070/3060 12 GB):        32 CPU layers (~9.8–10.3 GiB peak)
    """
    vram = float(total_vram_gib)
    if vram > LOW_VRAM_THRESHOLD_GIB:
        return 0
    if vram >= 23.0:
        return 10
    if vram >= 21.0:
        return 12
    if vram >= 18.0:
        return 18
    if vram >= 14.5:
        return 26
    return 32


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
    ultra_low_vram = vram <= ULTRA_LOW_VRAM_THRESHOLD_GIB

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

    if ultra_low_vram:
        vae_chunk_t = 1
        composite_batch = 16
    elif low_vram:
        vae_chunk_t = 2
        composite_batch = 32
    elif vram <= HIGH_VRAM_THRESHOLD_GIB:
        vae_chunk_t = 4
        composite_batch = 64
    else:
        vae_chunk_t = 6
        composite_batch = 64

    # On <=18 GiB (16 GB / 12 GB cards), swap Wan2.2_VAE <-> DiT on CPU and run mathematically identical
    # B=1 sequential CFG to keep Stage 4 peak VRAM around ~9–11 GiB with zero quality loss.
    # On 24 GB cards, also offload DiT during VAE decode if DiT falls back to unquantized BF16 (~12.6 GiB).
    offload_dit = ultra_low_vram or (low_vram and dit_linear == "bf16")
    offload_vae = ultra_low_vram
    sequential_cfg = ultra_low_vram

    env_seq = (os.environ.get("LIBREDUB_DIT_SEQUENTIAL_CFG") or "").strip().lower()
    if env_seq in ("1", "true", "yes"):
        sequential_cfg = True
    elif env_seq in ("0", "false", "no"):
        sequential_cfg = False

    env_offload = (os.environ.get("LIBREDUB_OFFLOAD_DIT_FOR_VAE") or "").strip().lower()
    if env_offload in ("1", "true", "yes"):
        offload_dit = True
    elif env_offload in ("0", "false", "no"):
        offload_dit = False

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
        composite_batch_size=composite_batch,
        offload_dit_for_vae=offload_dit,
        offload_vae_for_dit=offload_vae,
        dit_sequential_cfg=sequential_cfg,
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
