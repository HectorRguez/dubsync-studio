"""DubSync Studio — Single-GPU Serverless Engine (32 GB RTX 5090 / 96 GB RTX PRO 6000 Blackwell sm_120).

Tailored exclusively for a single-GPU serverless setup (scale-to-zero `scaledown_window=60`,
`max_containers=1`, global peak `<= 24.98 GiB` VRAM) paired with Gemini 4 Hydrogen (Vertex AI
native audio+video Director, Pass-2 feedback, & Stage 4 Vision Tiebreak):

  - Stage 1 Prepare: parallel 25 fps BT.709 normalize || 3-pass RoFormer + Resemble-Enhance stems
    (with 50 ms +6 dB SNR reference gate & 10 Hz vocal RMS envelope) -> 25 fps GPU RetinaFace-R34 +
    OC-SORT + Light-ASD -> explicit VRAM release (`4.4 GiB` -> `0.0 GiB`).
  - Stage 3 Voice (Setup B): OpenVoice v2 (MIT, 131 MB) timbre adaptation + native C++/CUDA
    `0xShug0/audio.cpp` (`audiocpp_server`, `sm_120`, `cuda_perf`) running `Jmica/Drama-3-GGUF` V2
    (`Q4_K` experts + `FP32` routers + `BF16` embed/head, `24.98 GiB` peak, `15.7s` cold / `1.4s` warm,
    `4.53x-4.76x RT`, FP8-parity prosody). Stays HOT in VRAM while Hydrogen runs Pass-2 in the cloud (~6s).
  - Stage 5 Lip-Sync: cleanly unloads Drama 3 -> TBDub V1.1 `"fast"` preset (`T8_sh5_s321_ltae`:
    8-step Teacher, Scheduled 3->2->1 CFG = 17 NFEs, chunked `lighttaew2_2_v2` decode) on Blackwell
    `fast_int8_sage2pp_autotune_compile` (`torchao 0.18` INT8 W8A8 + `SageAttention 2++` +
    `torch.compile(max-autotune-no-cudagraphs)`, persistent `/models/inductor_cache_sm120_pt211`)
    + `V3_CRISP` (`<= 18.9 GiB` VRAM).
  - Telemetry: millisecond `GanttRecorder` spans & VRAM trace via `get_timeline()` / `reset_timeline()`.

Deploy:
  modal deploy deploy/modal_worker.py
"""

from __future__ import annotations

import gc
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import modal

APP_NAME = "dubsync-modal-engine"
VOLUME_NAME = "dubsync-tbdub-weights"
MODELS_MOUNT = "/models"
JOBS_VOLUME_NAME = "dubsync-jobs-tmp"
JOBS_MOUNT = "/jobs"
DRAMA3_VOLUME_NAME = "dubsync-models"
LLM_MODELS_MOUNT = "/models_llm"
DRAMA3_DIR = f"{LLM_MODELS_MOUNT}/drama-3"
DRAMA3_VLLM_BIN = "/opt/venvs/drama3/bin/vllm"
AUDIOCPP_SERVER_BIN = "/opt/audio.cpp/build/bin/audiocpp_server"
DRAMA3_GGUF_REPO = "Jmica/Drama-3-GGUF"
DRAMA3_GGUF_FILENAME = "drama-3-backbone-8bit-F32-routers-BF16-embed-head-experts-Q4_K_S.gguf"
DRAMA3_GGUF_DIR = f"{LLM_MODELS_MOUNT}/jmica_gguf"
DRAMA3_GGUF_PATH = f"{DRAMA3_GGUF_DIR}/{DRAMA3_GGUF_FILENAME}"
TBDUB_DEFAULT_MODE = "fast_int8_sage2pp_autotune_compile"
INDUCTOR_CACHE_SUBDIR = "inductor_cache_sm120_pt211"

app = modal.App(APP_NAME)
models_vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
jobs_vol = modal.Volume.from_name(JOBS_VOLUME_NAME, create_if_missing=True)
drama3_vol = modal.Volume.from_name(DRAMA3_VOLUME_NAME, create_if_missing=True)
SHARED_VOLUMES = {MODELS_MOUNT: models_vol, LLM_MODELS_MOUNT: drama3_vol}


gpu_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04",
        add_python="3.12",
    )
    .apt_install(
        "git",
        "ffmpeg",
        "libgl1",
        "libglib2.0-0",
        "libsm6",
        "libxext6",
        "libxrender1",
        "libsndfile1",
        "build-essential",
        "cmake",
        "ninja-build",
    )
    .pip_install("uv")
    # Layer 1: Core Stage 1 (Stems + RetinaFace/Light-ASD) + OpenVoice v2 + Stage 5 (TBDub V1.1 INT8 + Sage2++)
    .pip_install(
        "torch==2.11.0",
        "torchvision==0.26.0",
        "torchaudio==2.11.0",
        extra_index_url="https://download.pytorch.org/whl/cu128",
    )
    .env({"CC": "gcc", "CXX": "g++"})
    .pip_install(
        "torchao==0.18.0",
        "diffusers==0.36.0",
        "transformers>=4.50.0,<6.0.0",
        "safetensors==0.7.0",
        "sentencepiece==0.2.1",
        "protobuf>=4.25.8,<5",
        "modelscope==1.34.0",
        "huggingface_hub>=0.30.0",
        "hf_transfer",
        "einops==0.8.2",
        "numpy>=1.26.4,<2.3",
        "scipy==1.15.3",
        "pillow>=11.0.0",
        "tqdm>=4.67.0",
        "imageio==2.37.2",
        "imageio-ffmpeg==0.6.0",
        "ffmpeg-python==0.2.0",
        "opencv-python-headless==4.10.0.84",
        "scikit-image==0.25.2",
        "ftfy==6.3.1",
        "regex>=2024.11.6",
        "soundfile",
        "librosa",
        "pydub",
        "audio-separator[gpu]",
        "onnxruntime-gpu",
        "ninja",
        "packaging",
        "wheel",
        "setuptools",
    )
    .run_commands(
        "git clone --depth 1 https://github.com/TaoLiveAIGC/TBDub.git /opt/TBDub",
        "git clone --depth 1 https://github.com/thu-ml/SageAttention.git /opt/SageAttention",
        "cd /opt/SageAttention && TORCH_CUDA_ARCH_LIST='12.0' EXT_PARALLEL=4 "
        "NVCC_APPEND_FLAGS='--threads 4' MAX_JOBS=8 pip install --no-build-isolation --no-deps .",
        "PYTHONPATH=/opt/TBDub python -c 'import torch, torchao, transformers, sageattention, onnxruntime; "
        "from audio_separator.separator import Separator; "
        "from diffsynth.pipelines.tbdub import TBDubPipeline; "
        "assert hasattr(sageattention, \"sageattn_qk_int8_pv_fp8_cuda\"); "
        "print(\"Core Blackwell sm_120 OK:\", torch.__version__, torchao.__version__)'",
    )
    # Layer 2: Native C++/CUDA `0xShug0/audio.cpp` (`audiocpp_server`, sm_120, fish_drama3 only — zero vLLM bloat!)
    .run_commands(
        "git clone --depth 1 https://github.com/0xShug0/audio.cpp.git /opt/audio.cpp",
        "cd /opt/audio.cpp && "
        "git -c submodule.external/audio.cpp-server-frontends.url="
        "https://github.com/0xShug0/audio.cpp-server-frontends.git "
        "submodule update --init --recursive --depth 1 || true",
        "cd /opt/audio.cpp && LIBRARY_PATH=/usr/local/cuda/lib64/stubs:${LIBRARY_PATH:-} "
        "bash scripts/build_linux.sh --build-dir /opt/audio.cpp/build --build-type Release "
        "--backend cuda --cuda-arch 120 --native-cpu OFF --model-set custom "
        "--models fish_drama3 --target audiocpp_server -j 8",
        "test -x /opt/audio.cpp/build/bin/audiocpp_server && "
        "LD_LIBRARY_PATH=/usr/local/cuda/lib64/stubs:${LD_LIBRARY_PATH:-} "
        "/opt/audio.cpp/build/bin/audiocpp_server --help | head -n 5",
    )
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "PYTHONUNBUFFERED": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "TORCHINDUCTOR_CACHE_DIR": f"/models/{INDUCTOR_CACHE_SUBDIR}",
            "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
            "OMP_NUM_THREADS": "8",
        }
    )
    .add_local_file(
        str(Path(__file__).resolve().parent / "drama3_engine.py"),
        remote_path="/root/drama3_engine.py",
    )
)

# Modal official per-second rates (USD/s) for 1x NVIDIA RTX PRO 6000 Blackwell (96 GB) serverless container
RTX_PRO_6000_RATE_PER_S = 0.000942
H100_RATE_PER_S = 0.001192
MODAL_CPU_PER_CORE_S = 0.0000131
MODAL_MEM_PER_GIB_S = 0.00000222


def _container_rate_per_s(cpu_cores: float = 8.0, mem_gib: float = 64.0) -> float:
    return RTX_PRO_6000_RATE_PER_S + cpu_cores * MODAL_CPU_PER_CORE_S + mem_gib * MODAL_MEM_PER_GIB_S


RETINAFACE_R34_URL = (
    "https://github.com/yakhyo/retinaface-pytorch/releases/download/v0.0.1/retinaface_r34.pth"
)
LIGHT_ASD_URL = (
    "https://raw.githubusercontent.com/Junhua-Liao/Light-ASD/main/weight/finetuning_TalkSet.model"
)
MUSIC_STEM_CKPT = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
CROWD_STEM_CKPT = "mel_band_roformer_crowd_aufr33_viperx_sdr_8.7144.ckpt"

# Verified Stage 4/5 TBDub V1.1 settings & Speed/Quality Pareto Presets (see reports/tbdub_fast_setups.md)
TBDUB_TEACHER_CKPT = "tbdub_teacher.safetensors"
TBDUB_STUDENT_CKPT = "tbdub_student.safetensors"
TBDUB_LIGHTTAE_REPO = "lightx2v/Autoencoders"
TBDUB_LIGHTTAE_CKPT = "lighttaew2_2_v2.safetensors"
TBDUB_TEACHER_NUM_STEPS = 12
TBDUB_TEACHER_REF_CFG_SCALE = 2.5
TBDUB_TEACHER_AUDIO_CFG_SCALE = 5.0
TBDUB_TEACHER_SIGMA_SHIFT = 5.0

TBDUB_PRESETS: dict[str, dict] = {
    "quality": {
        "variant": "teacher",
        "num_steps": TBDUB_TEACHER_NUM_STEPS,
        "sigma_shift": TBDUB_TEACHER_SIGMA_SHIFT,
        "cfg_mode": "dual_cfg",
        "ref_cfg_scale": TBDUB_TEACHER_REF_CFG_SCALE,
        "audio_cfg_scale": TBDUB_TEACHER_AUDIO_CFG_SCALE,
        "high_noise_dual_steps": 0,
        "tail_uncond_steps": 0,
        "vae_mode": "wan22",
    },
    "balanced": {
        # 1.38x speedup on RTX 5090, 44.3-48.1 dB PSNR / 0.993-0.997 SSIM (pixel-indistinguishable)
        "variant": "teacher",
        "num_steps": 8,
        "sigma_shift": 5.0,
        "cfg_mode": "dual_cfg",
        "ref_cfg_scale": TBDUB_TEACHER_REF_CFG_SCALE,
        "audio_cfg_scale": TBDUB_TEACHER_AUDIO_CFG_SCALE,
        "high_noise_dual_steps": 0,
        "tail_uncond_steps": 0,
        "vae_mode": "wan22",
    },
    "fast_crisp": {
        # 1.80x speedup (17 NFEs vs 36 NFEs), 38.6-43.8 dB PSNR / 0.985-0.995 SSIM, 0.99x sharpness, full Wan2.2_VAE
        "variant": "teacher",
        "num_steps": 8,
        "sigma_shift": 5.0,
        "cfg_mode": "sched_321",
        "ref_cfg_scale": TBDUB_TEACHER_REF_CFG_SCALE,
        "audio_cfg_scale": TBDUB_TEACHER_AUDIO_CFG_SCALE,
        "high_noise_dual_steps": 3,
        "tail_uncond_steps": 2,
        "vae_mode": "wan22",
    },
    "fast": {
        # 2.27x speedup (17 NFEs + LightTAE W2.2 v2 decode), 37.1-41.6 dB PSNR / 0.977-0.992 SSIM, <=16.5 GB VRAM
        "variant": "teacher",
        "num_steps": 8,
        "sigma_shift": 5.0,
        "cfg_mode": "sched_321",
        "ref_cfg_scale": TBDUB_TEACHER_REF_CFG_SCALE,
        "audio_cfg_scale": TBDUB_TEACHER_AUDIO_CFG_SCALE,
        "high_noise_dual_steps": 3,
        "tail_uncond_steps": 2,
        "vae_mode": "lighttae_dec",
    },
    "turbo": {
        # 11.0-11.4x speedup (faster than real time: ~2.1s/clip), V1.1 Student 2-step + LightTAE W2.2 v2, <=14.5 GB VRAM
        "variant": "student",
        "num_steps": 2,
        "sigma_shift": 1.0,
        "cfg_mode": "none",
        "ref_cfg_scale": 1.0,
        "audio_cfg_scale": 1.0,
        "high_noise_dual_steps": 0,
        "tail_uncond_steps": 0,
        "vae_mode": "lighttae_dec",
    },
}


TBDUB_DEFAULT_PRESET = "fast"


def _resolve_tbdub_preset(preset: str | None) -> tuple[str, dict]:
    """Resolve a lip-sync preset name into `(canonical_name, config_dict)`."""
    key = (preset or TBDUB_DEFAULT_PRESET).strip().lower()
    if key not in TBDUB_PRESETS:
        valid = ", ".join(sorted(TBDUB_PRESETS))
        raise ValueError(f"Unknown TBDub lipsync preset '{preset}'. Expected one of: {valid}")
    return key, dict(TBDUB_PRESETS[key])


def _scheduled_cfg_branch(
    step_i: int,
    num_steps: int,
    *,
    is_teacher: bool = True,
    cfg_mode: str = "dual_cfg",
    high_noise_dual_steps: int = 0,
    tail_uncond_steps: int = 0,
) -> int:
    """Return active CFG batch branch count (`3`, `2`, or `1`) for denoising step `step_i`."""
    if not is_teacher or cfg_mode == "none":
        return 1
    if tail_uncond_steps > 0 and step_i >= max(0, num_steps - tail_uncond_steps):
        return 1
    if cfg_mode == "sched_321":
        return 3 if step_i < high_noise_dual_steps else 2
    if cfg_mode == "audio_only":
        return 2
    return 3


def _ensure_vision_asd_weights(tbdub_dir: Path) -> tuple[Path, Path, Path]:
    """Ensure MIT RetinaFace-R34 PyTorch + MIT Light-ASD + MIT Resemble-Enhance Denoiser weights exist on volume."""
    import urllib.request

    tbdub_dir.mkdir(parents=True, exist_ok=True)
    retina_path = tbdub_dir / "retinaface_r34.pth"
    asd_path = tbdub_dir / "light_asd_talkset.model"
    den_path = tbdub_dir / "resemble_denoiser.pt"
    downloaded = False
    for url, dst, min_sz in (
        (RETINAFACE_R34_URL, retina_path, 50_000_000),
        (LIGHT_ASD_URL, asd_path, 2_000_000),
    ):
        if not dst.exists() or dst.stat().st_size < min_sz:
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            urllib.request.urlretrieve(url, str(tmp))
            tmp.replace(dst)
            downloaded = True
    if not den_path.exists() or den_path.stat().st_size < 10_000_000:
        import torch
        from huggingface_hub import hf_hub_download

        raw_ckpt = hf_hub_download(
            repo_id="ResembleAI/resemble-enhance",
            filename="enhancer_stage2/ds/G/default/mp_rank_00_model_states.pt",
        )
        full_sd = torch.load(raw_ckpt, map_location="cpu", weights_only=False)
        mod = full_sd.get("module", full_sd)
        den_sd = {k[len("denoiser.net."):]: v.cpu() for k, v in mod.items() if k.startswith("denoiser.net.")}
        tmp = den_path.with_suffix(".pt.tmp")
        torch.save(den_sd, str(tmp))
        tmp.replace(den_path)
        downloaded = True
    if downloaded:
        try:
            models_vol.commit()
        except Exception:
            pass
    return retina_path, asd_path, den_path


def _ensure_openvoice_v2_weights(models_root: Path) -> tuple[Path, Path, Path]:
    """Ensure MIT OpenVoice v2 repo + converter weights (~131 MB) exist on `/models`."""
    import shutil as _sh
    from huggingface_hub import hf_hub_download

    repo_dir = models_root / "openvoice_repo"
    ov_dir = models_root / "openvoice_v2"
    ov_dir.mkdir(parents=True, exist_ok=True)
    cfg_p = ov_dir / "config.json"
    ckpt_p = ov_dir / "checkpoint.pth"
    downloaded = False

    if not (repo_dir / "openvoice" / "models.py").exists():
        tmp_repo = models_root / f".openvoice_repo_tmp_{os.getpid()}"
        if tmp_repo.exists():
            _sh.rmtree(tmp_repo, ignore_errors=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/myshell-ai/OpenVoice.git", str(tmp_repo)],
            check=True,
        )
        if repo_dir.exists():
            _sh.rmtree(repo_dir, ignore_errors=True)
        tmp_repo.rename(repo_dir)
        downloaded = True

    if not cfg_p.exists() or cfg_p.stat().st_size < 100:
        dl_cfg = Path(hf_hub_download("myshell-ai/OpenVoiceV2", "converter/config.json", local_dir=str(ov_dir)))
        if dl_cfg.resolve() != cfg_p.resolve():
            _sh.copy2(dl_cfg, cfg_p)
        downloaded = True
    if not ckpt_p.exists() or ckpt_p.stat().st_size < 50_000_000:
        dl_ckpt = Path(hf_hub_download("myshell-ai/OpenVoiceV2", "converter/checkpoint.pth", local_dir=str(ov_dir)))
        if dl_ckpt.resolve() != ckpt_p.resolve():
            _sh.copy2(dl_ckpt, ckpt_p)
        downloaded = True

    if downloaded:
        try:
            models_vol.commit()
        except Exception:
            pass
    return repo_dir, cfg_p, ckpt_p


@app.function(
    image=gpu_image,
    volumes={MODELS_MOUNT: models_vol},
    cpu=4.0,
    memory=16384,
    timeout=1800,
)
def ensure_weights() -> dict:
    """Download and persist all ungated MIT/Apache-2.0 weights in the Modal Volume."""
    from audio_separator.separator import Separator
    from huggingface_hub import hf_hub_download

    t0 = time.monotonic()
    stems_dir = Path(MODELS_MOUNT) / "audio_separator"
    tbdub_dir = Path(MODELS_MOUNT) / "tbdub_student"
    hubert_dir = tbdub_dir / "hubert-large-ll60k"
    stems_dir.mkdir(parents=True, exist_ok=True)
    hubert_dir.mkdir(parents=True, exist_ok=True)
    (Path(MODELS_MOUNT) / INDUCTOR_CACHE_SUBDIR).mkdir(parents=True, exist_ok=True)

    for ckpt in (MUSIC_STEM_CKPT, CROWD_STEM_CKPT):
        if not (stems_dir / ckpt).exists():
            sep = Separator(model_file_dir=str(stems_dir))
            sep.download_model_files(ckpt)

    hf_files = [
        ("TaoLiveAIGC/TBDub", "config.json", tbdub_dir),
        ("TaoLiveAIGC/TBDub", "null_prompt_emb.pt", tbdub_dir),
        ("TaoLiveAIGC/TBDub", TBDUB_TEACHER_CKPT, tbdub_dir),
        ("TaoLiveAIGC/TBDub", TBDUB_STUDENT_CKPT, tbdub_dir),
        ("Wan-AI/Wan2.2-TI2V-5B", "Wan2.2_VAE.pth", tbdub_dir),
        (TBDUB_LIGHTTAE_REPO, TBDUB_LIGHTTAE_CKPT, tbdub_dir),
        ("facebook/hubert-large-ll60k", "config.json", hubert_dir),
        ("facebook/hubert-large-ll60k", "preprocessor_config.json", hubert_dir),
        ("facebook/hubert-large-ll60k", "pytorch_model.bin", hubert_dir),
    ]
    for repo, fn, dst in hf_files:
        if not (dst / fn).exists():
            hf_hub_download(repo_id=repo, filename=fn, local_dir=str(dst))

    retina_p, asd_p, den_p = _ensure_vision_asd_weights(tbdub_dir)
    _, _, ov_ckpt = _ensure_openvoice_v2_weights(Path(MODELS_MOUNT))
    models_vol.commit()
    return {
        "elapsed_s": round(time.monotonic() - t0, 2),
        "retinaface_bytes": retina_p.stat().st_size,
        "light_asd_bytes": asd_p.stat().st_size,
        "resemble_denoiser_bytes": den_p.stat().st_size,
        "openvoice_v2_bytes": ov_ckpt.stat().st_size,
    }


# ==============================================================================
# STAGE 1: Fast Batched 3-Pass Audio Separation (Music + Crowd + Resemble Speech Denoise)
# ==============================================================================
class _ResembleDenoiser:
    """Native 44.1 kHz pure-PyTorch speech denoiser (MIT `ResembleAI/resemble-enhance`, 21 MB).

    Predicts a complex STFT speech mask (`mag_mask` in `[0, 1]`):
      - Clean dry speech: `istft(mag * mag_mask, sep_cos, sep_sin)` (for Light-ASD & clean voice cloning)
      - Real room/cabin/fan noise: `istft(mag * (1 - mag_mask), cos, sin)` (folded directly into `bg_stem`)
    """

    def __init__(self, weights_path: Path, *, device: str = "cuda:0") -> None:
        import torch
        import torch.nn.functional as F
        from torch import nn

        class _PreactResBlock(nn.Sequential):
            def __init__(self, dim: int):
                super().__init__(
                    nn.GroupNorm(dim // 16, dim),
                    nn.GELU(),
                    nn.Conv2d(dim, dim, 3, padding=1),
                    nn.GroupNorm(dim // 16, dim),
                    nn.GELU(),
                    nn.Conv2d(dim, dim, 3, padding=1),
                )

            def forward(self, x):
                return x + super().forward(x)

        class _UNetBlock(nn.Module):
            def __init__(self, input_dim: int, output_dim: int | None = None, scale_factor: float = 1.0):
                super().__init__()
                if output_dim is None:
                    output_dim = input_dim
                self.pre_conv = nn.Conv2d(input_dim, output_dim, 3, padding=1)
                self.res_block1 = _PreactResBlock(output_dim)
                self.res_block2 = _PreactResBlock(output_dim)
                self.downsample = self.upsample = nn.Identity()
                if scale_factor > 1:
                    self.upsample = nn.Upsample(scale_factor=scale_factor)
                elif scale_factor < 1:
                    self.downsample = nn.Upsample(scale_factor=scale_factor)

            def forward(self, x, h=None):
                x = self.upsample(x)
                if h is not None:
                    x = x + h
                x = self.pre_conv(x)
                x = self.res_block1(x)
                x = self.res_block2(x)
                return self.downsample(x), x

        class _UNet(nn.Module):
            def __init__(self, input_dim: int = 3, output_dim: int = 3, hidden_dim: int = 16):
                super().__init__()
                self.input_proj = nn.Conv2d(input_dim, hidden_dim, 3, padding=1)
                self.encoder_blocks = nn.ModuleList(
                    [_UNetBlock(hidden_dim * 2**i, hidden_dim * 2 ** (i + 1), scale_factor=0.5) for i in range(4)]
                )
                self.middle_blocks = nn.ModuleList([_UNetBlock(hidden_dim * 16) for _ in range(2)])
                self.decoder_blocks = nn.ModuleList(
                    [_UNetBlock(hidden_dim * 2 ** (i + 1), hidden_dim * 2**i, scale_factor=2) for i in reversed(range(4))]
                )
                self.head = nn.Sequential(
                    nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
                    nn.GELU(),
                    nn.Conv2d(hidden_dim, output_dim, 1),
                )

            def forward(self, x):
                shape = x.shape
                hpad = (16 - shape[2] % 16) % 16
                wpad = (16 - shape[3] % 16) % 16
                x = F.pad(x, (0, wpad, 0, hpad))
                x = self.input_proj(x)
                skips = []
                for blk in self.encoder_blocks:
                    x, s = blk(x)
                    skips.append(s)
                for blk in self.middle_blocks:
                    x, _ = blk(x)
                for blk, s in zip(self.decoder_blocks, reversed(skips)):
                    x, _ = blk(x, s)
                x = self.head(x)
                return x[..., : shape[2], : shape[3]]

        self.device = device if torch.cuda.is_available() else "cpu"
        self.net = _UNet(3, 3).to(self.device).eval()
        sd = torch.load(str(weights_path), map_location=self.device, weights_only=True)
        self.net.load_state_dict(sd, strict=True)
        self.window = torch.hann_window(420 * 4, device=self.device)

    def denoise_stereo(self, wav_stereo: "np.ndarray", sr: int = 44100) -> tuple["np.ndarray", "np.ndarray"]:
        """Separate 44.1 kHz stereo vocal stem `[T, 2]` -> `(dry_speech [T, 2], room_noise [T, 2])`."""
        import numpy as np
        import torch
        import torch.nn.functional as F

        n_samp = int(wav_stereo.shape[0])
        if n_samp < 2048:
            return wav_stereo.copy(), np.zeros_like(wav_stereo, dtype=np.float32)

        hop_length = 420
        n_fft = hop_length * 4
        win_length = hop_length * 4
        chunk_len = sr * 10
        overlap = sr * 1
        step = chunk_len - overlap

        dry_acc = np.zeros_like(wav_stereo, dtype=np.float32)
        noise_acc = np.zeros_like(wav_stereo, dtype=np.float32)
        w_acc = np.zeros((n_samp, 1), dtype=np.float32)

        starts = list(range(0, n_samp, step)) or [0]
        with torch.inference_mode():
            for ci, st_i in enumerate(starts):
                ed_i = min(n_samp, st_i + chunk_len)
                seg = np.ascontiguousarray(wav_stereo[st_i:ed_i].T)  # [2, L]
                L = seg.shape[1]
                if L < n_fft:
                    dry_acc[st_i:ed_i] += wav_stereo[st_i:ed_i]
                    w_acc[st_i:ed_i] += 1.0
                    continue
                t_in = torch.from_numpy(seg).to(self.device, dtype=torch.float32)
                abs_max = t_in.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-7)
                t_norm = F.pad(t_in / abs_max, (0, 441))

                S = torch.stft(
                    t_norm,
                    n_fft=n_fft,
                    hop_length=hop_length,
                    win_length=win_length,
                    window=self.window,
                    return_complex=True,
                )[..., :-1]
                mag = S.abs()
                phi = S.angle()
                cos, sin = phi.cos(), phi.sin()
                x = torch.stack([mag, cos, sin], dim=1)
                mag_mask, real_r, imag_r = self.net(x).unbind(1)
                mag_mask = mag_mask.sigmoid()
                real_r = real_r.tanh()
                imag_r = imag_r.tanh()
                rmag = (real_r.pow(2) + imag_r.pow(2) + 1e-7).sqrt()
                sin_res = real_r / rmag
                cos_res = imag_r / rmag

                sep_mag = F.relu(mag * mag_mask)
                sep_cos = cos * cos_res - sin * sin_res
                sep_sin = sin * cos_res + cos * sin_res

                s_dry = F.pad(torch.complex(sep_mag * sep_cos, sep_mag * sep_sin), (0, 1), "replicate")
                dry_c = torch.istft(s_dry, n_fft=n_fft, hop_length=hop_length, win_length=win_length, window=self.window)
                dry_c = F.pad(dry_c, (0, max(0, L - dry_c.shape[-1])))[:, :L] * abs_max

                noise_mag = F.relu(mag * (1.0 - mag_mask))
                s_noi = F.pad(torch.complex(noise_mag * cos, noise_mag * sin), (0, 1), "replicate")
                noi_c = torch.istft(s_noi, n_fft=n_fft, hop_length=hop_length, win_length=win_length, window=self.window)
                noi_c = F.pad(noi_c, (0, max(0, L - noi_c.shape[-1])))[:, :L] * abs_max

                win_w = np.ones((L, 1), dtype=np.float32)
                if ci > 0 and L > overlap:
                    win_w[:overlap, 0] = np.linspace(0.0, 1.0, overlap, dtype=np.float32)
                if ed_i < n_samp and L > overlap:
                    win_w[-overlap:, 0] = np.linspace(1.0, 0.0, overlap, dtype=np.float32)

                dry_acc[st_i:ed_i] += dry_c.cpu().numpy().T * win_w
                noise_acc[st_i:ed_i] += noi_c.cpu().numpy().T * win_w
                w_acc[st_i:ed_i] += win_w

        w_acc = np.maximum(w_acc, 1e-6)
        return (dry_acc / w_acc).astype(np.float32), (noise_acc / w_acc).astype(np.float32)


def _build_stems_separators(
    gpu_key: str,
    out_dir_p1: str,
    out_dir_p2: str,
    out_dir_p3: str | None = None,
):
    """Load BS-RoFormer Music + Mel-Band RoFormer Crowd + MIT Resemble-Enhance 44.1 kHz Denoiser onto GPU."""
    from audio_separator.separator import Separator

    del out_dir_p3
    stems_model_dir = Path(MODELS_MOUNT) / "audio_separator"
    bs = 4 if gpu_key == "L4" else 8
    fast_mdxc = {
        "segment_size": 256,
        "override_model_segment_size": False,
        "batch_size": bs,
        "overlap": 2,
        "pitch_shift": 0,
    }
    Path(out_dir_p1).mkdir(parents=True, exist_ok=True)
    Path(out_dir_p2).mkdir(parents=True, exist_ok=True)

    sep1 = Separator(
        output_dir=out_dir_p1,
        output_format="WAV",
        model_file_dir=str(stems_model_dir),
        normalization_threshold=1.0,
        use_autocast=True,
        mdxc_params=fast_mdxc,
    )
    sep1.load_model(model_filename=MUSIC_STEM_CKPT)

    sep2 = Separator(
        output_dir=out_dir_p2,
        output_format="WAV",
        model_file_dir=str(stems_model_dir),
        normalization_threshold=1.0,
        use_autocast=True,
        mdxc_params=fast_mdxc,
    )
    sep2.load_model(model_filename=CROWD_STEM_CKPT)

    _, _, den_p = _ensure_vision_asd_weights(Path(MODELS_MOUNT) / "tbdub_student")
    denoiser = _ResembleDenoiser(den_p, device="cuda:0")
    return sep1, sep2, denoiser


def _apply_vocal_snr_reference_gate(
    dry_vox_wav,
    combined_bg,
    sr: int,
    *,
    frame_ms: float = 50.0,
    min_snr_db: float = 6.0,
    min_vocal_db: float = -52.0,
    fade_ms: float = 15.0,
):
    """Apply a click-free 50 ms vocal-vs-BG SNR gate to the reference vocal stem.

    Keeps frames where `vocal_db - bg_db >= +6 dB` (and `vocal_db >= -52 dBFS`) so residual
    camera shutters, crowd bursts, or music bleed never pollute OpenVoice v2 / Fish Audio
    reference clips or the 10 Hz loudness envelope. Never touches `combined_bg` or the final mix.
    Falls back cleanly (+3 dB, then ungated) if a scene is continuously below threshold so a
    speaker's only reference is never wiped out.
    """
    import numpy as np

    vox = np.asarray(dry_vox_wav, dtype=np.float32)
    bg = np.asarray(combined_bg, dtype=np.float32)
    n = min(len(vox), len(bg))
    if n == 0 or sr <= 0:
        return vox, {"applied": False, "threshold_db": min_snr_db, "kept_active_pct": 100.0, "gated_active_frames": 0}

    vox_m = vox[:n].mean(axis=1) if vox.ndim > 1 else vox[:n]
    bg_m = bg[:n].mean(axis=1) if bg.ndim > 1 else bg[:n]

    hop = max(1, int(round(sr * (frame_ms / 1000.0))))
    n_frames = (n + hop - 1) // hop
    vox_db = np.empty(n_frames, dtype=np.float32)
    bg_db = np.empty(n_frames, dtype=np.float32)
    for fi in range(n_frames):
        a = fi * hop
        b = min(n, a + hop)
        vr = float(np.sqrt(np.mean(vox_m[a:b].astype(np.float64) ** 2)) + 1e-12)
        br = float(np.sqrt(np.mean(bg_m[a:b].astype(np.float64) ** 2)) + 1e-12)
        vox_db[fi] = max(-80.0, float(20.0 * math.log10(vr)))
        bg_db[fi] = max(-80.0, float(20.0 * math.log10(br)))

    snr_db = vox_db - bg_db
    active = vox_db >= float(min_vocal_db)
    n_active = int(np.sum(active))
    if n_active == 0:
        return vox, {"applied": False, "threshold_db": min_snr_db, "kept_active_pct": 0.0, "gated_active_frames": 0}

    used_thresh = float(min_snr_db)
    keep = active & (snr_db >= used_thresh)
    if int(np.sum(keep)) < max(1, int(0.15 * n_active)):
        used_thresh = 3.0
        keep = active & (snr_db >= used_thresh)
        if int(np.sum(keep)) < max(1, int(0.15 * n_active)):
            return vox, {
                "applied": False,
                "reason": "low_snr_fallback_ungated",
                "threshold_db": used_thresh,
                "kept_active_pct": 100.0,
                "gated_active_frames": 0,
            }

    # Expand per-frame mask to samples and smooth with a click-free fade kernel
    sample_mask = np.repeat(keep.astype(np.float32), hop)[:n]
    fade_n = max(1, int(round(sr * (fade_ms / 1000.0))))
    if fade_n > 1 and n > fade_n:
        kernel = np.ones(fade_n, dtype=np.float32) / float(fade_n)
        sample_mask = np.convolve(sample_mask, kernel, mode="same").astype(np.float32)
        sample_mask = np.clip(sample_mask, 0.0, 1.0)

    out = vox.copy()
    if out.ndim > 1:
        out[:n] *= sample_mask[:, None]
    else:
        out[:n] *= sample_mask

    kept_active = int(np.sum(keep))
    gated_active = max(0, n_active - kept_active)
    mean_snr = float(np.mean(snr_db[keep])) if kept_active > 0 else 0.0
    return out, {
        "applied": True,
        "frame_ms": float(frame_ms),
        "threshold_db": round(used_thresh, 1),
        "active_frames": n_active,
        "kept_active_frames": kept_active,
        "gated_active_frames": gated_active,
        "kept_active_pct": round(100.0 * kept_active / float(n_active), 1),
        "mean_kept_snr_db": round(mean_snr, 1),
    }


def _run_stems_impl(
    source_audio_bytes: bytes,
    gpu_key: str,
    *,
    preloaded_seps: tuple | None = None,
    stage_job_id: str | None = None,
    return_flac_bg_only: bool = False,
    save_clean_vocals_16k_path: Path | None = None,
    save_clean_vocals_44k_path: Path | None = None,
) -> tuple[bytes, bytes, dict]:
    """3-Pass Surgical Audio Separation (BS-RoFormer Music -> RoFormer Crowd -> RoFormer Denoise) on GPU.

    Pass 3 separates continuous room/mic/cabin noise from foreground speech (`SDR 27.99 dB`),
    folding the real room ambience into `bg_stem` (eliminating pause noise-gate dropouts!) while
    preserving studio-clean dry vocals for Light-ASD and zero-hiss voice cloning.
    """
    import numpy as np
    import soundfile as sf
    from audio_separator.separator import Separator

    t0 = time.monotonic()
    stems_model_dir = Path(MODELS_MOUNT) / "audio_separator"
    bs = 4 if gpu_key == "L4" else 8
    fast_mdxc = {
        "segment_size": 256,
        "override_model_segment_size": False,
        "batch_size": bs,
        "overlap": 2,
        "pitch_shift": 0,
    }

    def _read_stereo_44k(path: Path) -> tuple[np.ndarray, int]:
        audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
        if audio.shape[1] == 1:
            audio = np.repeat(audio, 2, axis=1)
        return audio, int(sr)

    def _rms_db(wav: np.ndarray) -> float:
        mono = wav.mean(axis=1)
        rms = float(np.sqrt(np.mean(mono**2)) + 1e-12)
        return float(20.0 * math.log10(rms))

    def _find_stem(files: list[str], work_dir: Path, tags: tuple[str, ...]) -> Path | None:
        paths = [Path(f) if Path(f).is_absolute() else work_dir / f for f in files]
        for tag in tags:
            for p in paths:
                if tag in p.name.lower():
                    return p
        return None

    def _set_sep_out_dir(sep, target_dir: Path) -> None:
        sep.output_dir = str(target_dir)
        mi = getattr(sep, "model_instance", None)
        if mi is not None and hasattr(mi, "output_dir"):
            mi.output_dir = str(target_dir)

    with tempfile.TemporaryDirectory(prefix="dubsync_stems_") as tmp:
        work = Path(tmp)
        in_wav = work / "source_audio.wav"
        if stage_job_id and not source_audio_bytes:
            jobs_vol.reload()
            staged_src = Path(JOBS_MOUNT) / stage_job_id / "source.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(staged_src), "-vn",
                    "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2",
                    str(in_wav),
                ],
                check=True,
            )
        elif len(source_audio_bytes) >= 12 and source_audio_bytes[:4] == b"RIFF" and source_audio_bytes[8:12] == b"WAVE":
            in_wav.write_bytes(source_audio_bytes)
        else:
            raw_in = work / "source_media.bin"
            raw_in.write_bytes(source_audio_bytes)
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(raw_in), "-vn",
                    "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2",
                    str(in_wav),
                ],
                check=True,
            )
        p1_dir = work / "p1"
        p2_dir = work / "p2"
        p1_dir.mkdir()
        p2_dir.mkdir()

        t1 = time.monotonic()
        denoiser: _ResembleDenoiser | None = None
        if preloaded_seps is not None:
            if len(preloaded_seps) >= 3:
                sep1, sep2, denoiser = preloaded_seps[0], preloaded_seps[1], preloaded_seps[2]
            else:
                sep1, sep2 = preloaded_seps[0], preloaded_seps[1]
            _set_sep_out_dir(sep1, p1_dir)
            _set_sep_out_dir(sep2, p2_dir)
            t_p1_load = 0.0
        else:
            sep1 = Separator(
                output_dir=str(p1_dir),
                output_format="WAV",
                model_file_dir=str(stems_model_dir),
                normalization_threshold=1.0,
                use_autocast=True,
                mdxc_params=fast_mdxc,
            )
            sep1.load_model(model_filename=MUSIC_STEM_CKPT)
            t_p1_load = time.monotonic() - t1

        t1s = time.monotonic()
        p1_files = sep1.separate(str(in_wav))
        t_p1_sep = time.monotonic() - t1s
        t_p1 = time.monotonic() - t1

        bs_vox = _find_stem(p1_files, p1_dir, ("(vocals)",))
        bs_bg = _find_stem(p1_files, p1_dir, ("(instrumental)", "(no_vocals)"))
        if bs_vox is None or bs_bg is None:
            for f in p1_files:
                p = Path(f) if Path(f).is_absolute() else p1_dir / f
                low = p.name.lower()
                if "vocal" in low and "instrumental" not in low and "no_vocals" not in low:
                    bs_vox = p
                else:
                    bs_bg = p
        assert bs_vox is not None and bs_bg is not None

        t2 = time.monotonic()
        if preloaded_seps is None:
            sep2 = Separator(
                output_dir=str(p2_dir),
                output_format="WAV",
                model_file_dir=str(stems_model_dir),
                normalization_threshold=1.0,
                use_autocast=True,
                mdxc_params=fast_mdxc,
            )
            sep2.load_model(model_filename=CROWD_STEM_CKPT)
        # Use a clean neutral input filename for Pass 2 so Pass 1 "(Vocals)" tags never leak into Pass 2 filenames.
        p2_in = work / "pass2_in.wav"
        os.link(bs_vox, p2_in) if not p2_in.exists() else None
        p2_files = sep2.separate(str(p2_in))
        t_p2 = time.monotonic() - t2

        crowd_p = _find_stem(p2_files, p2_dir, ("(crowd)",))
        fg_vox_noisy_p = _find_stem(p2_files, p2_dir, ("(other)", "(no crowd)"))
        assert crowd_p is not None and fg_vox_noisy_p is not None

        # Pass 3: MIT Resemble-Enhance 44.1 kHz pure-PyTorch Speech Denoiser ->
        # complementary STFT mask cleanly separates studio dry speech from real cabin/room/fan noise!
        t3 = time.monotonic()
        if denoiser is None:
            _, _, den_p = _ensure_vision_asd_weights(Path(MODELS_MOUNT) / "tbdub_student")
            denoiser = _ResembleDenoiser(den_p, device="cuda:0")
        music_wav, sr = _read_stereo_44k(bs_bg)
        crowd_wav, _ = _read_stereo_44k(crowd_p)
        noisy_vox_wav, _ = _read_stereo_44k(fg_vox_noisy_p)
        dry_vox_wav, room_noise_wav = denoiser.denoise_stereo(noisy_vox_wav, sr=sr)
        t_p3 = time.monotonic() - t3

        n = min(len(music_wav), len(crowd_wav), len(room_noise_wav), len(dry_vox_wav))
        music_wav = music_wav[:n]
        crowd_wav = crowd_wav[:n]
        room_noise_wav = room_noise_wav[:n]
        dry_vox_wav = dry_vox_wav[:n]

        music_db = _rms_db(music_wav)
        crowd_db = _rms_db(crowd_wav)
        room_noise_db = _rms_db(room_noise_wav)
        clean_vox_db = _rms_db(dry_vox_wav)

        # Keep natural recorded level (no dynamic AGC pumping); fold real extracted room/mic ambience
        # straight into `combined_bg` so speech pauses preserve real background ambience cleanly!
        crowd_scale = 0.70 if music_db < -34.0 else 1.0
        combined_bg = np.clip(music_wav + crowd_scale * crowd_wav + room_noise_wav, -0.98, 0.98).astype(np.float32)

        # 50 ms vocal-vs-BG SNR gate (+6 dB) on the reference/analysis vocal stem ONLY (never on `combined_bg`
        # or the final mix!) so residual shutters/music/crowd bleed never pollute voice-cloning references
        # or spike the 10 Hz original-vocal loudness envelope.
        ref_vox_wav, ref_snr_stats = _apply_vocal_snr_reference_gate(
            dry_vox_wav,
            combined_bg,
            sr,
            frame_ms=50.0,
            min_snr_db=6.0,
        )

        # 10 Hz (100 ms) RMS envelope in dBFS over SNR-gated clean vocals
        # so Stage 3 preserves exact original speaker loudness dynamics & vocal-to-BG balance.
        hop_10hz = max(1, int(round(sr * 0.1)))
        n_bins_10hz = max(1, (len(ref_vox_wav) + hop_10hz - 1) // hop_10hz)
        vocals_rms_10hz_db: list[float] = []
        for bi in range(n_bins_10hz):
            seg_b = ref_vox_wav[bi * hop_10hz : (bi + 1) * hop_10hz]
            if len(seg_b) == 0:
                vocals_rms_10hz_db.append(-80.0)
            else:
                b_rms = float(np.sqrt(np.mean(seg_b.astype(np.float64) ** 2)) + 1e-12)
                vocals_rms_10hz_db.append(round(max(-80.0, float(20.0 * math.log10(b_rms))), 1))

        dry_vox_p = work / "dry_vocals_44k.wav"
        sf.write(str(dry_vox_p), np.clip(dry_vox_wav, -0.99, 0.99), sr, subtype="PCM_16")
        if save_clean_vocals_44k_path is not None:
            save_clean_vocals_44k_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(save_clean_vocals_44k_path), np.clip(ref_vox_wav, -0.99, 0.99), sr, subtype="PCM_16")

        if save_clean_vocals_16k_path is not None:
            save_clean_vocals_16k_path.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(dry_vox_p),
                    "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                    str(save_clean_vocals_16k_path),
                ],
                check=True,
            )

        if return_flac_bg_only:
            bg_out = work / "bg_stem.flac"
            sf.write(str(bg_out), combined_bg, sr, format="FLAC", subtype="PCM_16")
            vox_bytes = b""
            bg_bytes = bg_out.read_bytes()
        else:
            bg_out = work / "bg_stem.wav"
            sf.write(str(bg_out), combined_bg, sr, subtype="PCM_16")
            vox_bytes = dry_vox_p.read_bytes()
            bg_bytes = bg_out.read_bytes()

    total_s = round(time.monotonic() - t0, 2)
    return (
        vox_bytes,
        bg_bytes,
        {
            "gpu_key": gpu_key,
            "warm": preloaded_seps is not None,
            "batch_size": bs,
            "bg_format": "flac" if return_flac_bg_only else "wav",
            "bg_kb": round(len(bg_bytes) / 1024.0, 1),
            "pass1_load_s": round(t_p1_load, 2),
            "pass1_sep_s": round(t_p1_sep, 2),
            "pass1_s": round(t_p1, 2),
            "pass2_s": round(t_p2, 2),
            "pass3_denoise_s": round(t_p3, 2),
            "total_s": total_s,
            "music_rms_db": round(music_db, 2),
            "crowd_rms_db": round(crowd_db, 2),
            "room_noise_rms_db": round(room_noise_db, 2),
            "clean_vocals_rms_db": round(clean_vox_db, 2),
            "vocals_rms_10hz_db": vocals_rms_10hz_db,
            "ref_snr_gate": ref_snr_stats,
            "usd": round(total_s * _container_rate_per_s(cpu_cores=8.0, mem_gib=64.0), 5),
        },
    )


# ==============================================================================
# STAGE 1 VISION & ASD: 25 fps GPU RetinaFace-R34 + OC-SORT + Light-ASD (All MIT)
# ==============================================================================
class _RetinaFaceGPU:
    """Single robust pure-PyTorch FP16 CUDA face detector (RetinaFace ResNet-34, MIT `yakhyo/retinaface-pytorch`).

    Runs at every frame (25 fps, stride=1) in native PyTorch CUDA FP16 (`~2.9s` for 900 frames on H100,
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
                return self.bbox_head(feats), F.softmax(self.class_head(feats), dim=-1)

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
        """Run GPU RetinaFace on a batch of BGR frames -> list of `[(cx, cy, x1, y1, x2, y2, score), ...]`."""
        import cv2
        import numpy as np
        import torch

        if not bgr_frames:
            return []

        scale = min(1.0, float(self.max_width) / float(max(1, full_w)))
        det_w = max(64, int(round((full_w * scale) / 32.0)) * 32)
        det_h = max(64, int(round((full_h * scale) / 32.0)) * 32)
        inv_sx = float(full_w) / float(det_w)
        inv_sy = float(full_h) / float(det_h)

        priors = self._get_priors(det_h, det_w)
        min_face_px = max(32.0, float(full_h) * 0.045)

        resized = [
            cv2.resize(bgr, (det_w, det_h), interpolation=cv2.INTER_AREA)
            if (det_w != full_w or det_h != full_h)
            else bgr
            for bgr in bgr_frames
        ]
        batch_u8 = np.stack(resized, axis=0)  # [B, H, W, 3] BGR

        with torch.inference_mode():
            t_in = torch.from_numpy(batch_u8).to(self.device, non_blocking=True).permute(0, 3, 1, 2).float()
            t_in -= self._mean_t
            if self.device.startswith("cuda"):
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    locs_t, confs_t = self.net(t_in)
            else:
                locs_t, confs_t = self.net(t_in)
            locs = locs_t.float().cpu().numpy()
            confs = confs_t.float().cpu().numpy()

        results: list[list[tuple]] = []
        for bi in range(len(bgr_frames)):
            scores = confs[bi, :, 1]
            mask = scores >= low_thresh
            if not np.any(mask):
                results.append([])
                continue
            loc_m = locs[bi][mask]
            pri_m = priors[mask]
            sc_m = scores[mask]

            # Vectorized RetinaFace box decode: variances = [0.1, 0.2]
            cx_n = pri_m[:, 0] + loc_m[:, 0] * 0.1 * pri_m[:, 2]
            cy_n = pri_m[:, 1] + loc_m[:, 1] * 0.1 * pri_m[:, 3]
            w_n = pri_m[:, 2] * np.exp(np.clip(loc_m[:, 2] * 0.2, -10.0, 10.0))
            h_n = pri_m[:, 3] * np.exp(np.clip(loc_m[:, 3] * 0.2, -10.0, 10.0))

            x1 = (cx_n - 0.5 * w_n) * float(det_w) * inv_sx
            y1 = (cy_n - 0.5 * h_n) * float(det_h) * inv_sy
            x2 = (cx_n + 0.5 * w_n) * float(det_w) * inv_sx
            y2 = (cy_n + 0.5 * h_n) * float(det_h) * inv_sy
            boxes = np.stack([x1, y1, x2, y2], axis=1)

            if len(sc_m) > 400:
                top_idx = np.argpartition(sc_m, -400)[-400:]
                boxes, sc_m = boxes[top_idx], sc_m[top_idx]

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
                cx = 0.5 * (bx1 + bx2)
                cy = 0.5 * (by1 + by2)
                cands.append((bw * bh * sc, (cx, cy, bx1, by1, bx2, by2, sc)))
            cands.sort(key=lambda item: item[0], reverse=True)
            results.append([item[1] for item in cands[:max_faces]])
        return results


def _merge_scene_cuts(
    raw_cuts: list[int],
    cand_diffs: list[tuple[int, float]],
    all_frame_faces: list[list[tuple]],
    n_frames: int,
    full_w: int,
    *,
    frame_stride: int = 1,
    min_cut_gap: int = 8,
) -> list[int]:
    """Merge pixel L1 scene cuts with face-scale/position jump cuts (catches dark-studio zoom cuts)."""
    merged = list(raw_cuts)
    diff_by_f: dict[int, float] = {int(f): float(d) for f, d in cand_diffs}

    prev_f: int | None = None
    prev_face: tuple | None = None
    for f_idx, faces in enumerate(all_frame_faces):
        hi_faces = [fc for fc in faces if float(fc[6]) >= 0.55] if faces else []
        if not hi_faces:
            continue
        if len(hi_faces) == 1:
            cur_face = hi_faces[0]
            if prev_f is not None and prev_face is not None and 1 <= (f_idx - prev_f) <= max(3, frame_stride + 2):
                w_prev = max(1.0, float(prev_face[4]) - float(prev_face[2]))
                w_cur = max(1.0, float(cur_face[4]) - float(cur_face[2]))
                scale_ratio = max(w_prev, w_cur) / min(w_prev, w_cur)
                cx_shift = abs(float(cur_face[0]) - float(prev_face[0])) / max(1.0, float(full_w))
                if scale_ratio >= 1.22 or cx_shift >= 0.14:
                    best_f = None
                    best_d = 0.0
                    for cf in range(prev_f + 1, f_idx + 1):
                        dv = diff_by_f.get(cf, 0.0)
                        if dv > best_d:
                            best_d = dv
                            best_f = cf
                    if best_f is not None and best_d >= 8.5:
                        merged.append(best_f)
                    elif scale_ratio >= 1.32:
                        merged.append(f_idx)
            prev_f = f_idx
            prev_face = cur_face
        else:
            prev_f = None
            prev_face = None

    cuts = [0]
    for c in sorted(merged):
        if 0 < c < n_frames and c - cuts[-1] >= min_cut_gap:
            cuts.append(c)
    return cuts


class _KalmanBoxTracker:
    """Standard 7-state constant-velocity Kalman tracker `[u, v, s, r, du, dv, ds]` for OC-SORT (MIT)."""

    def __init__(self, xyxy: tuple[float, float, float, float], rel_idx: int) -> None:
        import numpy as np

        self.x = np.zeros((7, 1), dtype=np.float64)
        self.x[:4, 0] = self._xyxy_to_z(xyxy)
        self.F = np.eye(7, dtype=np.float64)
        self.F[0, 4] = self.F[1, 5] = self.F[2, 6] = 1.0
        self.H = np.zeros((4, 7), dtype=np.float64)
        self.H[0, 0] = self.H[1, 1] = self.H[2, 2] = self.H[3, 3] = 1.0
        self.P = np.eye(7, dtype=np.float64) * 10.0
        self.P[4:, 4:] *= 100.0
        self.Q = np.eye(7, dtype=np.float64)
        self.Q[4:, 4:] *= 0.01
        self.Q[6, 6] *= 0.01
        self.R = np.eye(4, dtype=np.float64)
        self.R[2:, 2:] *= 10.0

        self.time_since_update = 0
        self.last_obs_xyxy = tuple(float(v) for v in xyxy)
        self.last_obs_rel = int(rel_idx)
        self.prev_obs_xyxy: tuple[float, float, float, float] | None = None
        self.velocity: tuple[float, float] | None = None  # unit direction vector (vy, vx)
        self.obs: dict[int, tuple] = {}
        self.cx_sum = 0.0

    @staticmethod
    def _xyxy_to_z(xyxy: tuple[float, float, float, float]):
        import numpy as np

        w = max(4.0, float(xyxy[2]) - float(xyxy[0]))
        h = max(4.0, float(xyxy[3]) - float(xyxy[1]))
        return np.array(
            [float(xyxy[0]) + 0.5 * w, float(xyxy[1]) + 0.5 * h, w * h, w / h],
            dtype=np.float64,
        )

    def current_xyxy(self) -> tuple[float, float, float, float]:
        u, v, s, r = float(self.x[0, 0]), float(self.x[1, 0]), max(16.0, float(self.x[2, 0])), max(0.2, float(self.x[3, 0]))
        w = math.sqrt(s * r)
        h = s / max(1.0, w)
        return (u - 0.5 * w, v - 0.5 * h, u + 0.5 * w, v + 0.5 * h)

    def predict(self) -> tuple[float, float, float, float]:
        if float(self.x[6, 0] + self.x[2, 0]) <= 0.0:
            self.x[6, 0] = 0.0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.time_since_update += 1
        return self.current_xyxy()

    def update(self, fc: tuple, rel_idx: int) -> None:
        import numpy as np

        xyxy = (float(fc[2]), float(fc[3]), float(fc[4]), float(fc[5]))
        # Observation-centric velocity direction (OC-SORT)
        pcx = 0.5 * (self.last_obs_xyxy[0] + self.last_obs_xyxy[2])
        pcy = 0.5 * (self.last_obs_xyxy[1] + self.last_obs_xyxy[3])
        ccx = 0.5 * (xyxy[0] + xyxy[2])
        ccy = 0.5 * (xyxy[1] + xyxy[3])
        norm = math.hypot(ccx - pcx, ccy - pcy) + 1e-6
        self.velocity = ((ccy - pcy) / norm, (ccx - pcx) / norm)
        self.prev_obs_xyxy = self.last_obs_xyxy
        self.last_obs_xyxy = xyxy
        self.last_obs_rel = int(rel_idx)

        z = self._xyxy_to_z(xyxy).reshape(4, 1)
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(7) - K @ self.H) @ self.P
        self.time_since_update = 0
        self.obs[int(rel_idx)] = fc
        self.cx_sum += float(fc[0])


def _iou_matrix_xyxy(boxes_a, boxes_b):
    import numpy as np

    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    a = np.asarray(boxes_a, dtype=np.float32)
    b = np.asarray(boxes_b, dtype=np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.maximum(0.0, rb - lt)
    inter = wh[:, :, 0] * wh[:, :, 1]
    area_a = np.maximum(1.0, (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))
    area_b = np.maximum(1.0, (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))
    return inter / np.maximum(1.0, area_a[:, None] + area_b[None, :] - inter)


def _track_shot_ocsort(
    all_frame_faces: list[list[tuple]],
    s0: int,
    s1: int,
    full_w: int,
    *,
    high_thresh: float = 0.55,
    iou_thresh: float = 0.25,
    max_age: int = 25,
) -> list[dict]:
    """Standard 25 fps OC-SORT + BYTE two-stage face tracker within shot `[s0, s1)` (MIT, zero heuristics).

    At 25 fps, faces move only ~2-6 px between frames:
      1. High-conf detections (`>= high_thresh`) match active Kalman tracks via IoU + OC-SORT direction.
      2. Unmatched active tracks match low-conf detections (`0.25..high_thresh`, e.g. 90-deg side profiles) via IoU (BYTE).
      3. Remaining unmatched high-conf detections recover recently occluded tracks via last-observed IoU (OC-SORT).
    """
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    slen = max(0, int(s1) - int(s0))
    if slen == 0:
        return []

    trackers: list[_KalmanBoxTracker] = []
    finished: list[_KalmanBoxTracker] = []

    for rel_i, f_idx in enumerate(range(s0, s1)):
        faces = all_frame_faces[f_idx] if 0 <= f_idx < len(all_frame_faces) else []
        hi_dets = [fc for fc in faces if float(fc[6]) >= high_thresh]
        lo_dets = [fc for fc in faces if float(fc[6]) < high_thresh]

        pred_boxes = [tr.predict() for tr in trackers]
        matched_tr: set[int] = set()
        matched_hi: set[int] = set()

        # Stage 1: High-confidence detections <-> Kalman predicted boxes (+ OC-SORT direction bonus)
        if trackers and hi_dets:
            det_boxes = [(float(d[2]), float(d[3]), float(d[4]), float(d[5])) for d in hi_dets]
            iou_mat = _iou_matrix_xyxy(pred_boxes, det_boxes)
            dir_bonus = np.zeros_like(iou_mat)
            for ti, tr in enumerate(trackers):
                if tr.velocity is None:
                    continue
                vy, vx = tr.velocity
                lx = 0.5 * (tr.last_obs_xyxy[0] + tr.last_obs_xyxy[2])
                ly = 0.5 * (tr.last_obs_xyxy[1] + tr.last_obs_xyxy[3])
                for di, d in enumerate(hi_dets):
                    if iou_mat[ti, di] < 0.05:
                        continue
                    dx, dy = float(d[0]) - lx, float(d[1]) - ly
                    dn = math.hypot(dx, dy) + 1e-6
                    cos_sim = (dy / dn) * vy + (dx / dn) * vx
                    # Small inertia-consistent bonus breaks crossing ties without overriding IoU
                    dir_bonus[ti, di] = 0.12 * max(-1.0, min(1.0, cos_sim))
            cost = -(iou_mat + dir_bonus)
            row_ind, col_ind = linear_sum_assignment(cost)
            for ti, di in zip(row_ind.tolist(), col_ind.tolist()):
                if iou_mat[ti, di] >= iou_thresh:
                    trackers[ti].update(hi_dets[di], rel_i)
                    matched_tr.add(ti)
                    matched_hi.add(di)

        # Stage 2 (BYTE): Unmatched active tracks <-> low-conf detections (catches 90-deg profiles & blur!)
        unm_active = [ti for ti in range(len(trackers)) if ti not in matched_tr and trackers[ti].time_since_update <= 3]
        if unm_active and lo_dets:
            sub_preds = [pred_boxes[ti] for ti in unm_active]
            lo_boxes = [(float(d[2]), float(d[3]), float(d[4]), float(d[5])) for d in lo_dets]
            iou_lo = _iou_matrix_xyxy(sub_preds, lo_boxes)
            row_ind, col_ind = linear_sum_assignment(-iou_lo)
            for r_i, c_i in zip(row_ind.tolist(), col_ind.tolist()):
                if iou_lo[r_i, c_i] >= 0.20:
                    ti = unm_active[r_i]
                    trackers[ti].update(lo_dets[c_i], rel_i)
                    matched_tr.add(ti)

        # Stage 3 (OC-SORT Recovery): Still-unmatched high-conf dets <-> last-observed boxes of unmatched tracks
        unm_tr = [ti for ti in range(len(trackers)) if ti not in matched_tr]
        unm_hi = [di for di in range(len(hi_dets)) if di not in matched_hi]
        if unm_tr and unm_hi:
            last_boxes = [trackers[ti].last_obs_xyxy for ti in unm_tr]
            rem_boxes = [(float(hi_dets[di][2]), float(hi_dets[di][3]), float(hi_dets[di][4]), float(hi_dets[di][5])) for di in unm_hi]
            iou_rec = _iou_matrix_xyxy(last_boxes, rem_boxes)
            row_ind, col_ind = linear_sum_assignment(-iou_rec)
            for r_i, c_i in zip(row_ind.tolist(), col_ind.tolist()):
                if iou_rec[r_i, c_i] >= iou_thresh:
                    ti = unm_tr[r_i]
                    di = unm_hi[c_i]
                    trackers[ti].update(hi_dets[di], rel_i)
                    matched_tr.add(ti)
                    matched_hi.add(di)

        # Spawn new tracks only from unmatched high-confidence detections
        for di, fc in enumerate(hi_dets):
            if di in matched_hi:
                continue
            tr = _KalmanBoxTracker((float(fc[2]), float(fc[3]), float(fc[4]), float(fc[5])), rel_i)
            tr.obs[rel_i] = fc
            tr.cx_sum = float(fc[0])
            trackers.append(tr)

        # Retire stale tracks cleanly
        alive: list[_KalmanBoxTracker] = []
        for tr in trackers:
            if tr.time_since_update > max_age:
                finished.append(tr)
            else:
                alive.append(tr)
        trackers = alive

    all_trs = finished + trackers
    min_obs = max(4, min(15, int(0.10 * slen)))
    valid: list[dict] = []
    for tr in all_trs:
        if len(tr.obs) >= min_obs:
            valid.append({"obs": tr.obs, "cx": tr.cx_sum / float(len(tr.obs))})
    valid.sort(key=lambda d: d["cx"])
    return valid


def _compute_mfcc_13(wav_16k_int16: "np.ndarray", sample_rate: int = 16000) -> "np.ndarray":
    """Pure NumPy/SciPy 13-dim MFCC matching `python_speech_features.mfcc(wav, 16000, numcep=13)`."""
    import numpy as np
    from scipy.fftpack import dct

    sig = np.asarray(wav_16k_int16, dtype=np.float64).reshape(-1)
    if sig.size < 400:
        sig = np.pad(sig, (0, 400 - sig.size))
    # Pre-emphasis (0.97)
    sig = np.append(sig[0], sig[1:] - 0.97 * sig[:-1])

    frame_len = int(round(0.025 * sample_rate))  # 400
    frame_step = int(round(0.010 * sample_rate))  # 160
    slen = sig.size
    num_frames = 1 if slen <= frame_len else 1 + int(math.ceil((slen - frame_len) / float(frame_step)))
    pad_len = int((num_frames - 1) * frame_step + frame_len)
    if pad_len > slen:
        sig = np.concatenate([sig, np.zeros(pad_len - slen, dtype=np.float64)])

    idx = (
        np.tile(np.arange(0, frame_len), (num_frames, 1))
        + np.tile(np.arange(0, num_frames * frame_step, frame_step), (frame_len, 1)).T
    )
    frames = sig[idx.astype(np.int32)]

    nfft = 512
    powspec = (1.0 / float(nfft)) * np.square(np.abs(np.fft.rfft(frames, nfft)))
    energy = np.sum(powspec, axis=1)
    energy = np.where(energy == 0.0, np.finfo(float).eps, energy)

    # 26 triangular Mel filterbanks [0..8000 Hz]
    nfilt = 26
    lowmel = 0.0
    highmel = 2595.0 * np.log10(1.0 + (sample_rate / 2.0) / 700.0)
    melpts = np.linspace(lowmel, highmel, nfilt + 2)
    hzpts = 700.0 * (10.0 ** (melpts / 2595.0) - 1.0)
    bins = np.floor((nfft + 1) * hzpts / float(sample_rate)).astype(np.int32)
    fbank = np.zeros((nfilt, nfft // 2 + 1), dtype=np.float64)
    for j in range(nfilt):
        for i in range(int(bins[j]), int(bins[j + 1])):
            fbank[j, i] = (i - bins[j]) / float(max(1, bins[j + 1] - bins[j]))
        for i in range(int(bins[j + 1]), int(bins[j + 2])):
            fbank[j, i] = (bins[j + 2] - i) / float(max(1, bins[j + 2] - bins[j + 1]))

    feat = np.dot(powspec, fbank.T)
    feat = np.where(feat == 0.0, np.finfo(float).eps, feat)
    feat = np.log(feat)
    feat = dct(feat, type=2, axis=1, norm="ortho")[:, :13]
    # Cepstral liftering (L=22) + replace c0 with log energy
    n_idx = np.arange(13, dtype=np.float64)
    lift = 1.0 + (22.0 / 2.0) * np.sin(np.pi * n_idx / 22.0)
    feat *= lift
    feat[:, 0] = np.log(energy)
    return feat.astype(np.float32)


class _LightASDScorer:
    """Pure-PyTorch Light-ASD (CVPR 2023, MIT `Junhua-Liao/Light-ASD`, 4.17 MB) on GPU.

    Directly measures frame-by-frame lip-audio synchrony between every face track and the denoised
    foreground vocals stem (~0.2s on H100), returning positive logits for speaking faces and
    negative logits for silent listeners, bystanders, and cutaways.
    """

    def __init__(self, weights_path: Path, device: str = "cuda:0") -> None:
        import torch
        import torch.nn as nn

        class _AudioBlock(nn.Module):
            def __init__(self, ic: int, oc: int):
                super().__init__()
                self.relu = nn.ReLU()
                self.m_3 = nn.Conv2d(ic, oc, (3, 1), padding=(1, 0), bias=False)
                self.bn_m_3 = nn.BatchNorm2d(oc, momentum=0.01, eps=0.001)
                self.t_3 = nn.Conv2d(oc, oc, (1, 3), padding=(0, 1), bias=False)
                self.bn_t_3 = nn.BatchNorm2d(oc, momentum=0.01, eps=0.001)
                self.m_5 = nn.Conv2d(ic, oc, (5, 1), padding=(2, 0), bias=False)
                self.bn_m_5 = nn.BatchNorm2d(oc, momentum=0.01, eps=0.001)
                self.t_5 = nn.Conv2d(oc, oc, (1, 5), padding=(0, 2), bias=False)
                self.bn_t_5 = nn.BatchNorm2d(oc, momentum=0.01, eps=0.001)
                self.last = nn.Conv2d(oc, oc, (1, 1), padding=(0, 0), bias=False)
                self.bn_last = nn.BatchNorm2d(oc, momentum=0.01, eps=0.001)

            def forward(self, x):
                x3 = self.relu(self.bn_t_3(self.t_3(self.relu(self.bn_m_3(self.m_3(x))))))
                x5 = self.relu(self.bn_t_5(self.t_5(self.relu(self.bn_m_5(self.m_5(x))))))
                return self.relu(self.bn_last(self.last(x3 + x5)))

        class _VisualBlock(nn.Module):
            def __init__(self, ic: int, oc: int, is_down: bool = False):
                super().__init__()
                self.relu = nn.ReLU()
                st = (1, 2, 2) if is_down else (1, 1, 1)
                self.s_3 = nn.Conv3d(ic, oc, (1, 3, 3), stride=st, padding=(0, 1, 1), bias=False)
                self.bn_s_3 = nn.BatchNorm3d(oc, momentum=0.01, eps=0.001)
                self.t_3 = nn.Conv3d(oc, oc, (3, 1, 1), padding=(1, 0, 0), bias=False)
                self.bn_t_3 = nn.BatchNorm3d(oc, momentum=0.01, eps=0.001)
                self.s_5 = nn.Conv3d(ic, oc, (1, 5, 5), stride=st, padding=(0, 2, 2), bias=False)
                self.bn_s_5 = nn.BatchNorm3d(oc, momentum=0.01, eps=0.001)
                self.t_5 = nn.Conv3d(oc, oc, (5, 1, 1), padding=(2, 0, 0), bias=False)
                self.bn_t_5 = nn.BatchNorm3d(oc, momentum=0.01, eps=0.001)
                self.last = nn.Conv3d(oc, oc, (1, 1, 1), padding=(0, 0, 0), bias=False)
                self.bn_last = nn.BatchNorm3d(oc, momentum=0.01, eps=0.001)

            def forward(self, x):
                x3 = self.relu(self.bn_t_3(self.t_3(self.relu(self.bn_s_3(self.s_3(x))))))
                x5 = self.relu(self.bn_t_5(self.t_5(self.relu(self.bn_s_5(self.s_5(x))))))
                return self.relu(self.bn_last(self.last(x3 + x5)))

        class _VisualEncoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.block1 = _VisualBlock(1, 32, is_down=True)
                self.pool1 = nn.MaxPool3d((1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
                self.block2 = _VisualBlock(32, 64)
                self.pool2 = nn.MaxPool3d((1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
                self.block3 = _VisualBlock(64, 128)
                self.maxpool = nn.AdaptiveMaxPool2d((1, 1))

            def forward(self, x):
                x = self.block3(self.pool2(self.block2(self.pool1(self.block1(x)))))
                x = x.transpose(1, 2)
                b, t, c, w, h = x.shape
                return self.maxpool(x.reshape(b * t, c, w, h)).view(b, t, c)

        class _AudioEncoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.block1 = _AudioBlock(1, 32)
                self.pool1 = nn.MaxPool3d((1, 1, 3), stride=(1, 1, 2), padding=(0, 0, 1))
                self.block2 = _AudioBlock(32, 64)
                self.pool2 = nn.MaxPool3d((1, 1, 3), stride=(1, 1, 2), padding=(0, 0, 1))
                self.block3 = _AudioBlock(64, 128)

            def forward(self, x):
                x = self.block3(self.pool2(self.block2(self.pool1(self.block1(x)))))
                return torch.mean(x, dim=2, keepdim=True).squeeze(2).transpose(1, 2)

        class _BGRU(nn.Module):
            def __init__(self, channel: int = 128):
                super().__init__()
                self.gru_forward = nn.GRU(channel, channel, num_layers=1, bidirectional=False, bias=True, batch_first=True)
                self.gru_backward = nn.GRU(channel, channel, num_layers=1, bidirectional=False, bias=True, batch_first=True)
                self.gelu = nn.GELU()

            def forward(self, x):
                x, _ = self.gru_forward(x)
                x = self.gelu(x)
                x = torch.flip(x, dims=[1])
                x, _ = self.gru_backward(x)
                x = torch.flip(x, dims=[1])
                return self.gelu(x)

        class _ASDModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.visualEncoder = _VisualEncoder()
                self.audioEncoder = _AudioEncoder()
                self.GRU = _BGRU(128)

            def forward_av(self, a_feat, v_feat):
                x_a = self.audioEncoder(a_feat.unsqueeze(1).transpose(2, 3))
                b, t, h, w = v_feat.shape
                x_v = (v_feat.view(b, 1, t, h, w) / 255.0 - 0.4161) / 0.1688
                x_v = self.visualEncoder(x_v)
                t_min = min(x_a.shape[1], x_v.shape[1])
                x = self.GRU(x_a[:, :t_min] + x_v[:, :t_min])
                return x.reshape(-1, 128)

        class _LossAV(nn.Module):
            def __init__(self):
                super().__init__()
                self.FC = nn.Linear(128, 2)

            def forward(self, x):
                return self.FC(x)[:, 1]

        class _ASDWrap(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = _ASDModel()
                self.lossAV = _LossAV()

        self.device = device if torch.cuda.is_available() else "cpu"
        self.net = _ASDWrap().to(self.device)
        sd = torch.load(str(weights_path), map_location=self.device, weights_only=False)
        own = self.net.state_dict()
        loaded = 0
        for name, param in sd.items():
            if name in own and own[name].shape == param.shape:
                own[name].copy_(param)
                loaded += 1
        if loaded < 40:
            raise RuntimeError(f"Light-ASD checkpoint mismatch: loaded only {loaded} tensors from {weights_path}")
        self.net.eval()

    def score_track(self, audio_mfcc_shot: "np.ndarray", video_gray_112: "np.ndarray") -> list[float]:
        """Score one track `[T, 112, 112]` uint8 against aligned MFCC `[4*T, 13]` -> per-frame logits."""
        import numpy as np
        import torch

        t_vid = int(video_gray_112.shape[0])
        t_aud = int(audio_mfcc_shot.shape[0]) // 4
        t_len = min(t_vid, t_aud)
        if t_len < 2:
            return [0.0] * t_vid

        aud = audio_mfcc_shot[: t_len * 4]
        vid = video_gray_112[:t_len]
        dur_scores: list[np.ndarray] = []

        with torch.no_grad():
            for dur_s in (1, 2, 4):
                step_v = dur_s * 25
                step_a = dur_s * 100
                n_chunks = int(math.ceil(t_len / float(step_v)))
                chunk_out: list[np.ndarray] = []
                for ci in range(n_chunks):
                    v_sl = vid[ci * step_v : (ci + 1) * step_v]
                    a_sl = aud[ci * step_a : (ci + 1) * step_a]
                    if v_sl.shape[0] < 1 or a_sl.shape[0] < 4:
                        continue
                    t_a = torch.from_numpy(a_sl).float().unsqueeze(0).to(self.device)
                    t_v = torch.from_numpy(v_sl).float().unsqueeze(0).to(self.device)
                    feat = self.net.model.forward_av(t_a, t_v)
                    sc = self.net.lossAV(feat).detach().cpu().numpy().reshape(-1)
                    chunk_out.append(sc)
                if chunk_out:
                    cat = np.concatenate(chunk_out)[:t_len]
                    if len(cat) < t_len:
                        cat = np.pad(cat, (0, t_len - len(cat)), mode="edge")
                    dur_scores.append(cat)

        if not dur_scores:
            return [0.0] * t_vid
        mean_sc = np.mean(np.stack(dur_scores, axis=0), axis=0)
        # Light 5-frame smoothing matches Columbia_test.py visualization
        if len(mean_sc) >= 5:
            ker = np.ones(5, dtype=np.float32) / 5.0
            mean_sc = np.convolve(np.pad(mean_sc, 2, mode="edge"), ker, mode="valid")
        if len(mean_sc) < t_vid:
            mean_sc = np.pad(mean_sc, (0, t_vid - len(mean_sc)), mode="edge")
        return [round(float(v), 3) for v in mean_sc[:t_vid].tolist()]


def _extract_tracks_and_asd_gpu(
    video_25fps_path: str,
    retinaface: _RetinaFaceGPU,
    light_asd: _LightASDScorer | None = None,
    clean_vocals_16k_path: Path | None = None,
    *,
    batch_size: int = 32,
    fps: float = 25.0,
) -> dict:
    """Single-model 25 fps GPU RetinaFace-R34 + OC-SORT + Light-ASD active speaker tracking."""
    import io
    import wave
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw
    from scipy.signal import medfilt

    t0 = time.monotonic()
    cap = cv2.VideoCapture(video_25fps_path)
    full_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    full_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)

    # Pass 1: Stream every frame at 25 fps -> exact 96x54 scene cuts + batched GPU RetinaFace!
    t_det0 = time.monotonic()
    raw_cuts: list[int] = []
    cand_diffs: list[tuple[int, float]] = []
    all_frame_faces: list[list[tuple]] = []
    prev_thumb = None
    batch_bgr: list[np.ndarray] = []
    f_idx = 0

    while True:
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        cur_thumb = cv2.resize(bgr, (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)
        if prev_thumb is not None:
            dv = float(np.mean(np.abs(cur_thumb - prev_thumb)))
            if dv > 14.0:
                raw_cuts.append(f_idx)
            if dv > 7.5:
                cand_diffs.append((f_idx, dv))
        prev_thumb = cur_thumb

        batch_bgr.append(bgr)
        if len(batch_bgr) >= batch_size:
            all_frame_faces.extend(retinaface.detect_batch(batch_bgr, full_w=full_w, full_h=full_h))
            batch_bgr.clear()
        f_idx += 1

    if batch_bgr:
        all_frame_faces.extend(retinaface.detect_batch(batch_bgr, full_w=full_w, full_h=full_h))
        batch_bgr.clear()
    cap.release()
    n_frames = len(all_frame_faces)
    t_det = time.monotonic() - t_det0

    cuts = _merge_scene_cuts(raw_cuts, cand_diffs, all_frame_faces, n_frames, full_w, frame_stride=1, min_cut_gap=8)
    shot_bounds = [(cuts[i], cuts[i + 1] if i + 1 < len(cuts) else n_frames) for i in range(len(cuts))]

    # Pass 2: Standard 25 fps OC-SORT tracking inside each shot
    t_trk0 = time.monotonic()
    shot_tracks_raw: list[dict] = []
    multiface_shots = 0
    for shot_id, (s0, s1) in enumerate(shot_bounds):
        slen = s1 - s0
        if slen < 4:
            shot_tracks_raw.append({"shot_id": shot_id, "s0": s0, "s1": s1, "tracks": []})
            continue
        valid_tracks = _track_shot_ocsort(all_frame_faces, s0, s1, full_w)
        if len(valid_tracks) >= 2:
            multiface_shots += 1
        shot_tracks_raw.append({"shot_id": shot_id, "s0": s0, "s1": s1, "tracks": valid_tracks})
    t_trk = time.monotonic() - t_trk0

    # Precompute 13-dim MFCC over the full denoised 16 kHz vocals track ONCE (~0.05s)
    full_mfcc = None
    if light_asd is not None and clean_vocals_16k_path is not None and clean_vocals_16k_path.exists():
        with wave.open(str(clean_vocals_16k_path), "rb") as wf:
            sr_v = wf.getframerate()
            pcm_i16 = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
            if wf.getnchannels() > 1:
                pcm_i16 = pcm_i16.reshape(-1, wf.getnchannels()).mean(axis=1).astype(np.int16)
        full_mfcc = _compute_mfcc_13(pcm_i16, sample_rate=sr_v)

    # Pass 3: Single sequential decode for Light-ASD 112x112 grayscale crops + 320x180 fallback thumbnails
    t_asd0 = time.monotonic()
    palette = [(0, 230, 255), (80, 255, 110), (255, 165, 0), (255, 80, 220), (255, 235, 60)]
    cell_w, img_h = 320, 180
    sx_t = cell_w / float(max(1, full_w))
    sy_t = img_h / float(max(1, full_h))
    crop_scale = 0.40

    shots_out: list[dict] = []
    cap2 = cv2.VideoCapture(video_25fps_path)
    cur_f = 0
    asd_tracks_scored = 0

    for sh in shot_tracks_raw:
        s0, s1 = int(sh["s0"]), int(sh["s1"])
        slen = max(1, s1 - s0)
        trs = sh["tracks"]
        if not trs:
            shots_out.append(
                {
                    "shot_id": sh["shot_id"],
                    "s0": s0,
                    "s1": s1,
                    "keyframe_idx": (s0 + s1) // 2,
                    "keyframe_jpg": b"",
                    "tracks": [],
                }
            )
            continue

        # Advance sequential decoder cleanly to s0 and read [s0, s1)
        while cur_f < s0:
            if not cap2.grab():
                break
            cur_f += 1
        shot_bgrs: list[np.ndarray] = []
        while cur_f < s1:
            ok, fr = cap2.read()
            if not ok or fr is None:
                break
            shot_bgrs.append(fr)
            cur_f += 1
        if not shot_bgrs:
            continue
        actual_slen = len(shot_bgrs)
        xs = np.arange(actual_slen, dtype=np.float32)

        built_xyxy: list[np.ndarray] = []
        built_bboxes: list[list[list[int]]] = []
        obs_ranges: list[list[int]] = []
        for tr in trs:
            obs_idx = np.array(sorted(k for k in tr["obs"].keys() if 0 <= k < actual_slen), dtype=np.int32)
            if len(obs_idx) == 0:
                obs_idx = np.array([0], dtype=np.int32)
                xyxy_obs = np.array([[0.0, 0.0, 64.0, 64.0]], dtype=np.float32)
            else:
                xyxy_obs = np.array([tr["obs"][int(i)][2:6] for i in obs_idx], dtype=np.float32)
            xyxy = np.empty((actual_slen, 4), dtype=np.float32)
            for c in range(4):
                xyxy[:, c] = np.interp(xs, obs_idx, xyxy_obs[:, c])
            built_xyxy.append(xyxy)
            built_bboxes.append(_smooth_track_bboxes(xyxy, full_w, full_h, 0))
            obs_ranges.append([int(obs_idx[0]), int(obs_idx[-1])])

        # Score every track in this shot with Light-ASD (uses exact Columbia_test.py 224->112 center crop!)
        asd_by_track: list[list[float]] = []
        for tid, xyxy in enumerate(built_xyxy):
            if light_asd is None or full_mfcc is None:
                asd_by_track.append([])
                continue
            r0, r1 = obs_ranges[tid][0], obs_ranges[tid][1]
            span_n = max(1, r1 - r0 + 1)
            sub_xy = xyxy[r0 : r1 + 1]
            cx_arr = 0.5 * (sub_xy[:, 0] + sub_xy[:, 2])
            cy_arr = 0.5 * (sub_xy[:, 1] + sub_xy[:, 3])
            s_arr = 0.5 * np.maximum(sub_xy[:, 2] - sub_xy[:, 0], sub_xy[:, 3] - sub_xy[:, 1])
            k_med = min(13, span_n if span_n % 2 == 1 else max(1, span_n - 1))
            if k_med >= 3:
                cx_arr = medfilt(cx_arr, kernel_size=k_med)
                cy_arr = medfilt(cy_arr, kernel_size=k_med)
                s_arr = medfilt(s_arr, kernel_size=k_med)

            crops_112 = np.empty((span_n, 112, 112), dtype=np.uint8)
            for k in range(span_n):
                fr_gray = cv2.cvtColor(shot_bgrs[r0 + k], cv2.COLOR_BGR2GRAY)
                bs = max(8.0, float(s_arr[k]))
                bsi = int(round(bs * (1.0 + 2.0 * crop_scale)))
                padded = cv2.copyMakeBorder(fr_gray, bsi, bsi, bsi, bsi, cv2.BORDER_CONSTANT, value=110)
                my = float(cy_arr[k]) + bsi
                mx = float(cx_arr[k]) + bsi
                y1c = max(0, int(round(my - bs)))
                y2c = max(y1c + 2, int(round(my + bs * (1.0 + 2.0 * crop_scale))))
                x1c = max(0, int(round(mx - bs * (1.0 + crop_scale))))
                x2c = max(x1c + 2, int(round(mx + bs * (1.0 + crop_scale))))
                face224 = cv2.resize(padded[y1c:y2c, x1c:x2c], (224, 224), interpolation=cv2.INTER_LINEAR)
                crops_112[k] = face224[56:168, 56:168]

            mfcc_start = (s0 + r0) * 4
            mfcc_end = mfcc_start + span_n * 4
            if mfcc_end <= len(full_mfcc):
                aud_slice = full_mfcc[mfcc_start:mfcc_end]
            else:
                avail_sl = full_mfcc[min(len(full_mfcc), mfcc_start) :]
                pad_n = max(0, span_n * 4 - len(avail_sl))
                aud_slice = np.vstack([avail_sl, np.zeros((pad_n, 13), dtype=np.float32)]) if len(avail_sl) else np.zeros((span_n * 4, 13), dtype=np.float32)

            sub_scores = light_asd.score_track(aud_slice, crops_112)
            # Expand to full shot length [0..actual_slen-1] with -4.0 outside observed frames
            full_sc = [-4.0] * actual_slen
            for k, val in enumerate(sub_scores):
                if r0 + k < actual_slen:
                    full_sc[r0 + k] = val
            asd_by_track.append(full_sc)
            asd_tracks_scored += 1

        # Pick clean keyframe (frame where max tracks are observed, preferring middle) for fallback Vision sheet
        best_rel = actual_slen // 2
        best_cnt = -1
        for cand_r in range(0, actual_slen, max(1, actual_slen // 20)):
            cnt = sum(1 for r0, r1 in obs_ranges if r0 <= cand_r <= r1)
            if cnt > best_cnt:
                best_cnt = cnt
                best_rel = cand_r
        kf_idx = s0 + best_rel

        out_tracks: list[dict] = []
        for tid, tr in enumerate(trs):
            xyxy = built_xyxy[tid]
            sc_list = asd_by_track[tid]
            r0, r1 = obs_ranges[tid]
            obs_sc = sc_list[r0 : r1 + 1] if sc_list else []
            asd_mean = round(float(np.mean(obs_sc)), 3) if obs_sc else None
            asd_p75 = round(float(np.percentile(obs_sc, 75)), 3) if obs_sc else None
            out_tracks.append(
                {
                    "track_id": tid,
                    "cx_norm": round(float(tr["cx"]) / max(1.0, float(full_w)), 4),
                    "area": round(float(np.mean((xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1]))), 1),
                    "bboxes": built_bboxes[tid],
                    "keyframe_box": [round(float(v), 1) for v in xyxy[best_rel].tolist()],
                    "obs_range": [r0, r1],
                    "asd_scores": sc_list,
                    "asd_mean": asd_mean,
                    "asd_p75": asd_p75,
                }
            )

        # Render compact 320x180 JPEG fallback thumbnail with T0/T1/T2 colored boxes
        thumb_rgb = cv2.cvtColor(cv2.resize(shot_bgrs[best_rel], (cell_w, img_h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(thumb_rgb)
        draw = ImageDraw.Draw(pil_img)
        for tr_d in out_tracks:
            tid = int(tr_d["track_id"])
            col = palette[tid % len(palette)]
            bx1, by1, bx2, by2 = tr_d["keyframe_box"]
            rx1 = max(1, min(cell_w - 6, int(round(bx1 * sx_t))))
            ry1 = max(1, min(img_h - 6, int(round(by1 * sy_t))))
            rx2 = max(rx1 + 4, min(cell_w - 2, int(round(bx2 * sx_t))))
            ry2 = max(ry1 + 4, min(img_h - 2, int(round(by2 * sy_t))))
            draw.rectangle([rx1, ry1, rx2, ry2], outline=col, width=3)
            ly = max(2, ry1 - 14)
            draw.rectangle([rx1, ly, rx1 + 24, ly + 13], fill=(10, 12, 16))
            draw.text((rx1 + 3, ly + 1), f"T{tid}", fill=col)
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=82, optimize=True)

        shots_out.append(
            {
                "shot_id": sh["shot_id"],
                "s0": s0,
                "s1": s0 + actual_slen,
                "keyframe_idx": kf_idx,
                "keyframe_jpg": buf.getvalue(),
                "tracks": out_tracks,
            }
        )

    cap2.release()
    t_asd = time.monotonic() - t_asd0
    t_tot = time.monotonic() - t0
    frames_with_faces = sum(1 for f in all_frame_faces if any(float(x[6]) >= 0.55 for x in f))
    return {
        "total_frames": n_frames,
        "width": full_w,
        "height": full_h,
        "fps": float(fps),
        "shot_bounds": [[a, b] for a, b in shot_bounds],
        "cut_indices": cuts,
        "shots": shots_out,
        "stats": {
            "tracker": "retinaface_r34_25fps_ocsort_lightasd",
            "detector_provider": retinaface.provider,
            "frames": n_frames,
            "sampled_face_frames": frames_with_faces,
            "scene_cuts": len(cuts) - 1,
            "multiface_shots": multiface_shots,
            "asd_tracks_scored": asd_tracks_scored,
            "det_s": round(t_det, 2),
            "ocsort_s": round(t_trk, 3),
            "asd_s": round(t_asd, 2),
            "track_total_s": round(t_tot, 2),
        },
    }


def _smooth_track_bboxes(
    raw_xyxy: "np.ndarray",
    slot_width: int,
    height: int,
    x_offset: int,
) -> list[list[int]]:
    """Virtual-padded adaptive shot-envelope framing (never clamps/squishes close-up faces).

    Computes a smooth, lag-guarded square crop `[x1, y1, x2, y2]` that is allowed to extend
    outside `[0, full_w] x [0, height]` (padded with `BORDER_REFLECT_101` during crop extraction).
    This keeps close-up faces, dropped jaws, hairlines, and beards identically framed to medium
    shots without colliding with `replace_border_latents` or edge tapers.
    """
    import numpy as np
    from scipy.signal import savgol_filter

    n = len(raw_xyxy)
    raw = raw_xyxy.astype(np.float32).copy()  # [N, 4] = [x1, y1, x2, y2]
    arr = raw.copy()

    # Responsive quadratic Savitzky-Golay + light 5-frame box filter (smooth, minimal lag on nods)
    if n >= 5:
        wl = min(15, n if n % 2 == 1 else n - 1)
        wl = max(5, wl)
        arr = savgol_filter(arr, window_length=wl, polyorder=2, axis=0, mode="mirror")
    if n >= 3:
        w = min(5, n)
        pad = w // 2
        padded = np.pad(arr, ((pad, pad), (0, 0)), mode="edge")
        csum = np.cumsum(np.vstack([np.zeros((1, 4), dtype=np.float32), padded]), axis=0)
        arr = (csum[w : w + n] - csum[:n]) / float(w)

    cx = 0.5 * (arr[:, 0] + arr[:, 2])
    bw = np.maximum(16.0, arr[:, 2] - arr[:, 0])
    bh = np.maximum(16.0, arr[:, 3] - arr[:, 1])
    # Calibrated mouth-centered +6.0% y-shift and 1.26x virtual-padded square (0.84x of prior 1.50x)
    # gives teeth ~1.4-1.6x more Wan2.2 32x32 VAE latent cells for crisp individual tooth separation.
    cy = 0.5 * (arr[:, 1] + arr[:, 3]) + 0.060 * bh

    base_side = np.maximum(bw, bh) * 1.26
    req_half = np.maximum.reduce(
        [
            (cx - raw[:, 0]) + 0.14 * bh,
            (raw[:, 2] - cx) + 0.14 * bh,
            (cy - raw[:, 1]) + 0.14 * bh,
            (raw[:, 3] - cy) + 0.21 * bh,
        ]
    )
    side_arr = np.maximum(base_side, 2.0 * req_half)

    # Stabilize square scale across the shot (lock when scale variation <= 15%, else smooth smoothly)
    p5 = float(np.percentile(side_arr, 5))
    p95 = float(np.percentile(side_arr, 95))
    if p95 / max(1.0, p5) <= 1.15:
        side_smooth = np.full(n, p95, dtype=np.float32)
    else:
        if n >= 5:
            wl_s = min(21, n if n % 2 == 1 else n - 1)
            side_smooth = savgol_filter(side_arr, window_length=max(5, wl_s), polyorder=2, mode="mirror")
        else:
            side_smooth = side_arr
        # Re-enforce containment envelope after scale smoothing
        side_smooth = np.maximum(side_smooth, 2.0 * req_half)

    out_boxes: list[list[int]] = []
    for k in range(n):
        side = max(32, int(round(float(side_smooth[k]))))
        if side % 2 == 1:
            side += 1
        ix1 = int(round(float(cx[k]) - side * 0.5)) + x_offset
        iy1 = int(round(float(cy[k]) - side * 0.5))
        out_boxes.append([ix1, iy1, ix1 + side, iy1 + side])
    return out_boxes


def _crop_virtual_padded(frame_rgb: "np.ndarray", bbox: list[int], out_size: int = 512) -> "np.ndarray":
    """Extract virtual square `[x1, y1, x2, y2]` extending outside frame via BORDER_REFLECT_101."""
    import cv2

    h, w = frame_rgb.shape[:2]
    x1, y1, x2, y2 = bbox
    side = max(2, x2 - x1)
    pl = max(0, -x1)
    pt = max(0, -y1)
    pr = max(0, x2 - w)
    pb = max(0, y2 - h)
    if pl or pt or pr or pb:
        sx1, sy1 = max(0, min(w - 1, x1)), max(0, min(h - 1, y1))
        sx2, sy2 = max(sx1 + 1, min(w, x2)), max(sy1 + 1, min(h, y2))
        sub = frame_rgb[sy1:sy2, sx1:sx2]
        # Recompute exact padding relative to clamped sub-slice in case bbox is wildly off-frame
        pl = sx1 - x1
        pt = sy1 - y1
        pr = x2 - sx2
        pb = y2 - sy2
        bmode = (
            cv2.BORDER_REFLECT_101
            if max(pl, pr) < sub.shape[1] and max(pt, pb) < sub.shape[0]
            else cv2.BORDER_REPLICATE
        )
        crop = cv2.copyMakeBorder(sub, pt, pb, pl, pr, bmode)
    else:
        crop = frame_rgb[y1:y2, x1:x2]
    interp = cv2.INTER_AREA if side > out_size else cv2.INTER_CUBIC
    return cv2.resize(crop, (out_size, out_size), interpolation=interp)


def _paste_virtual_padded(
    dst_frame: "np.ndarray",
    blended_crop: "np.ndarray",
    bbox: list[int],
    alpha: float = 1.0,
    mask_u8: "np.ndarray | None" = None,
) -> None:
    """Paste a blended virtual square back into `dst_frame` in-place, slicing strictly valid in-frame pixels.

    When `mask_u8` ([512, 512] uint8) is provided, blends strictly where `mask > 0` so untouched
    eyes/hair/mics/backgrounds remain 100% bit-exact original pixels AND simultaneous adjacent
    speakers can never overwrite each other's faces.
    """
    import cv2
    import numpy as np

    h, w = dst_frame.shape[:2]
    x1, y1, x2, y2 = bbox
    side = max(2, x2 - x1)
    vx1, vy1 = max(0, x1), max(0, y1)
    vx2, vy2 = min(w, x2), min(h, y2)
    if vx2 <= vx1 or vy2 <= vy1:
        return
    interp = cv2.INTER_AREA if blended_crop.shape[0] > side else cv2.INTER_CUBIC
    resized = cv2.resize(blended_crop, (side, side), interpolation=interp)
    ox1, oy1 = vx1 - x1, vy1 - y1
    vh, vw = vy2 - vy1, vx2 - vx1
    patch = resized[oy1 : oy1 + vh, ox1 : ox1 + vw]

    if mask_u8 is not None:
        m_interp = cv2.INTER_AREA if mask_u8.shape[0] > side else cv2.INTER_LINEAR
        m_resized = cv2.resize(mask_u8, (side, side), interpolation=m_interp)
        m_patch = (m_resized[oy1 : oy1 + vh, ox1 : ox1 + vw].astype(np.float32) / 255.0) * float(alpha)
        m_patch = m_patch[:, :, None]
        dst_slice = dst_frame[vy1:vy2, vx1:vx2].astype(np.float32)
        dst_frame[vy1:vy2, vx1:vx2] = np.clip(
            dst_slice * (1.0 - m_patch) + patch.astype(np.float32) * m_patch, 0.0, 255.0
        ).astype(np.uint8)
    elif alpha < 0.999:
        dst_slice = dst_frame[vy1:vy2, vx1:vx2].astype(np.float32)
        dst_frame[vy1:vy2, vx1:vx2] = np.clip(
            dst_slice * (1.0 - alpha) + patch.astype(np.float32) * alpha, 0.0, 255.0
        ).astype(np.uint8)
    else:
        dst_frame[vy1:vy2, vx1:vx2] = patch


# ==============================================================================
# STAGE 4 GPU POST-PROCESSING v3:
#   1. Confidence-Weighted Local OKLab Illumination Match (zero dark-wall halo)
#   2. Model-Driven Soft Residual Change-Map Gating (zero hardcoded anatomy, mic-safe)
#   3. Frame-Border-Aware Edge Taper (zero fade on video edges)
#   4. 4-Level GPU Laplacian Pyramid Multi-Band Blending
# ==============================================================================
def _gauss_blur_gpu(x, sigma: float):
    """Fast separable 1D Gaussian blur on [B, C, H, W] GPU tensor."""
    import torch
    import torch.nn.functional as F

    if sigma < 0.35:
        return x
    radius = max(1, int(math.ceil(3.0 * sigma)))
    xs = torch.arange(-radius, radius + 1, dtype=torch.float32, device=x.device)
    k1d = torch.exp(-0.5 * (xs / max(1e-4, sigma)) ** 2)
    k1d = k1d / k1d.sum()
    c = x.shape[1]
    kh = k1d.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    kv = k1d.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    x = F.pad(x, (radius, radius, 0, 0), mode="reflect")
    x = F.conv2d(x, kh, groups=c)
    x = F.pad(x, (0, 0, radius, radius), mode="reflect")
    return F.conv2d(x, kv, groups=c)


def _srgb_to_oklab_gpu(rgb):
    """Exact IEC 61966-2-1 sRGB [T, 3, H, W] in [0, 1] -> perceptual OKLab."""
    import torch

    rgb = rgb.clamp(0.0, 1.0)
    lin = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055).clamp(min=1e-7).pow(2.4))
    r, g, b = lin[:, 0:1], lin[:, 1:2], lin[:, 2:3]
    l_ = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).clamp(min=1e-7).pow(1.0 / 3.0)
    m_ = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).clamp(min=1e-7).pow(1.0 / 3.0)
    s_ = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).clamp(min=1e-7).pow(1.0 / 3.0)
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    A = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    B = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return torch.cat([L, A, B], dim=1)


def _oklab_to_srgb_gpu(lab):
    """Exact perceptual OKLab [T, 3, H, W] -> IEC 61966-2-1 sRGB in [0, 1]."""
    import torch

    L, A, B = lab[:, 0:1], lab[:, 1:2], lab[:, 2:3]
    l_ = (L + 0.3963377774 * A + 0.2158037573 * B).clamp(min=0.0)
    m_ = (L - 0.1055613458 * A - 0.0638541728 * B).clamp(min=0.0)
    s_ = (L - 0.0894841775 * A - 1.2914855480 * B).clamp(min=0.0)
    l, m, s = l_ * l_ * l_, m_ * m_ * m_, s_ * s_ * s_
    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    lin = torch.cat([r, g, b], dim=1).clamp(0.0, 1.0)
    return torch.where(
        lin <= 0.0031308, 12.92 * lin, 1.055 * lin.clamp(min=1e-7).pow(1.0 / 2.4) - 0.055
    ).clamp(0.0, 1.0)


def _build_edge_tapers_gpu(bboxes: list[list[int]], full_w: int, full_h: int, size: int = 512, device="cuda:0"):
    """Build per-frame [T, 1, S, S] cosine border taper (0 on interior tile edges, 1 on frame-clipped edges)."""
    import torch

    margin = max(16.0, size * 0.085)
    coord = torch.arange(size, dtype=torch.float32, device=device)
    d_l_base = coord.view(1, 1, 1, size)
    d_r_base = (size - 1.0 - coord).view(1, 1, 1, size)
    d_t_base = coord.view(1, 1, size, 1)
    d_b_base = (size - 1.0 - coord).view(1, 1, size, 1)

    t_l = torch.tensor([b[0] <= 0 for b in bboxes], dtype=torch.bool, device=device).view(-1, 1, 1, 1)
    t_t = torch.tensor([b[1] <= 0 for b in bboxes], dtype=torch.bool, device=device).view(-1, 1, 1, 1)
    t_r = torch.tensor([b[2] >= full_w for b in bboxes], dtype=torch.bool, device=device).view(-1, 1, 1, 1)
    t_b = torch.tensor([b[3] >= full_h for b in bboxes], dtype=torch.bool, device=device).view(-1, 1, 1, 1)

    m_t = torch.tensor(margin, dtype=torch.float32, device=device)
    dl = torch.where(t_l, m_t, d_l_base)
    dr = torch.where(t_r, m_t, d_r_base)
    dt = torch.where(t_t, m_t, d_t_base)
    db = torch.where(t_b, m_t, d_b_base)

    d_min = torch.minimum(torch.minimum(dl, dr), torch.minimum(dt, db)).clamp(0.0, margin)
    return 0.5 * (1.0 - torch.cos(math.pi * d_min / margin))


def _gpu_seamless_composite_batch(gen_tchw, ref_tchw, edge_taper):
    """V3_CRISP non-hardcoded GPU compositing -> (blended_u8 [T, H, W, 3], mask_u8 [T, H, W]):
      1. Gentle confidence-weighted OKLab illumination match (prevents dark-mic/beard glare leaks)
      2. Saturated solid-core residual change gate + 3-frame max+avg stabilizer (zero 50/50 beard ghosting)
      3. 2-band frequency split (smooth lighting + razor-crisp high-frequency edges)
      4. Returns outer mask so untouched pixels stay 100% bit-exact original (simultaneous-speaker safe)
    """
    import torch
    import torch.nn.functional as F

    T, _, S, _ = gen_tchw.shape
    gen_lab = _srgb_to_oklab_gpu(gen_tchw)
    ref_lab = _srgb_to_oklab_gpu(ref_tchw)

    # 1. Gentle confidence-weighted local+global OKLab illumination match (no glare near dark mics/chin)
    sigma_lp = S / 96.0  # ~5.3px at 512
    g_lp = _gauss_blur_gpu(gen_lab, sigma_lp)
    r_lp = _gauss_blur_gpu(ref_lab, sigma_lp)
    d0 = g_lp - r_lp
    struct_d = torch.sqrt(d0[:, 0:1] ** 2 + (1.5 * d0[:, 1:2]) ** 2 + (1.5 * d0[:, 2:3]) ** 2 + 1e-8)

    w_static = torch.exp(-(struct_d / 0.030) ** 2)
    ds = max(32, S // 4)
    w_ds = F.interpolate(w_static, size=(ds, ds), mode="area")
    delta_ds = F.interpolate(w_static * (ref_lab - gen_lab), size=(ds, ds), mode="area")
    sig_color_ds = ds / 5.5
    num = _gauss_blur_gpu(delta_ds, sig_color_ds)
    den = _gauss_blur_gpu(w_ds, sig_color_ds).clamp(min=1e-4)
    color_shift = F.interpolate(num / den, size=(S, S), mode="bilinear", align_corners=False)
    color_shift[:, 0:1].clamp_(-0.055, 0.055)
    color_shift[:, 1:3].clamp_(-0.040, 0.040)

    matched_lab = gen_lab + color_shift
    matched_rgb = _oklab_to_srgb_gpu(matched_lab)

    # 2. Saturated solid-core residual change gate (solid 1.0 over moving mouth/mustache/beard/chin)
    gm_lp = _gauss_blur_gpu(matched_lab, sigma_lp)
    d2 = gm_lp - r_lp
    change = torch.sqrt(d2[:, 0:1] ** 2 + (1.5 * d2[:, 1:2]) ** 2 + (1.5 * d2[:, 2:3]) ** 2 + 1e-8)
    lo, hi = 0.020, 0.044
    raw_gate = ((change - lo) / (hi - lo)).clamp(0.0, 1.0)
    raw_gate = raw_gate * raw_gate * (3.0 - 2.0 * raw_gate)

    g_ds = F.interpolate(raw_gate, size=(ds, ds), mode="bilinear", align_corners=False)
    g_ds = _gauss_blur_gpu(g_ds, sigma=max(0.7, ds / 140.0))
    g_ds = ((g_ds - 0.12) / 0.88).clamp(0.0, 1.0)
    dil_r = max(3, int(round(ds * 0.068)))
    g_dil = F.max_pool2d(g_ds, kernel_size=2 * dil_r + 1, stride=1, padding=dil_r)

    # Light 3-frame max+avg stabilizer: eliminates flicker WITHOUT shrinking peak syllables or smearing beard
    if T >= 3:
        gf = g_dil.view(T, 1, ds * ds).permute(2, 1, 0)
        gf_pad = F.pad(gf, (1, 1), mode="replicate")
        gf_max = F.max_pool1d(gf_pad, kernel_size=3, stride=1)
        gf_avg = F.avg_pool1d(gf_pad, kernel_size=3, stride=1)
        g_stab = (0.5 * gf_max + 0.5 * gf_avg).permute(2, 1, 0).view(T, 1, ds, ds)
    else:
        g_stab = g_dil

    m_hi = (
        F.interpolate(
            (_gauss_blur_gpu(g_stab, sigma=max(1.4, ds * 0.024)) * 1.35).clamp(0.0, 1.0),
            size=(S, S),
            mode="bilinear",
            align_corners=False,
        )
        * edge_taper
    )
    m_lo = (
        F.interpolate(
            (_gauss_blur_gpu(g_stab, sigma=max(2.8, ds * 0.052)) * 1.20).clamp(0.0, 1.0),
            size=(S, S),
            mode="bilinear",
            align_corners=False,
        )
        * edge_taper
    )

    # 3. 2-Band Frequency Split (smooth illumination blend + crisp high-frequency beard/skin/mic detail)
    sig_split = S / 42.0  # ~12.2px at 512
    g_lo_rgb = _gauss_blur_gpu(matched_rgb, sig_split)
    r_lo_rgb = _gauss_blur_gpu(ref_tchw, sig_split)
    cur = (m_lo * g_lo_rgb + (1.0 - m_lo) * r_lo_rgb) + (
        m_hi * (matched_rgb - g_lo_rgb) + (1.0 - m_hi) * (ref_tchw - r_lo_rgb)
    )

    blended_u8 = (cur.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous()
    outer_mask = torch.maximum(m_lo, m_hi)[:, 0]
    mask_u8 = (outer_mask.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).contiguous()
    return blended_u8, mask_u8


def _gpu_seamless_composite_span(
    gen_u8_list: list,
    ref_u8_list: list,
    span_bboxes: list[list[int]],
    full_w: int,
    full_h: int,
    *,
    batch_size: int = 64,
    overlap: int = 2,
) -> tuple[list, list]:
    """Apply V3_CRISP GPU compositing across a full span with overlapped batches -> (blended_list, mask_list)."""
    import numpy as np
    import torch

    n = min(len(gen_u8_list), len(ref_u8_list), len(span_bboxes))
    if n == 0:
        return [], []
    out: list[np.ndarray] = []
    out_masks: list[np.ndarray] = []
    pos = 0
    with torch.no_grad():
        while pos < n:
            end = min(n, pos + batch_size)
            pad_s = max(0, pos - overlap)
            pad_e = min(n, end + overlap)
            g_arr = np.stack(gen_u8_list[pad_s:pad_e], axis=0)
            r_arr = np.stack(ref_u8_list[pad_s:pad_e], axis=0)
            g_t = torch.from_numpy(g_arr).to(device="cuda:0", dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
            r_t = torch.from_numpy(r_arr).to(device="cuda:0", dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
            edge_t = _build_edge_tapers_gpu(span_bboxes[pad_s:pad_e], full_w, full_h, size=int(g_t.shape[2]))
            blended_t, mask_t = _gpu_seamless_composite_batch(g_t, r_t, edge_t)
            blended_u8 = blended_t.cpu().numpy()
            mask_u8 = mask_t.cpu().numpy()
            keep_l = pos - pad_s
            keep_r = keep_l + (end - pos)
            for j in range(keep_l, keep_r):
                out.append(blended_u8[j])
                out_masks.append(mask_u8[j])
            del g_t, r_t, edge_t, blended_t, mask_t
            pos = end
    return out, out_masks


# ==============================================================================
# STAGE 4 ENGINE CORE: FastDiT + Chunked Causal Streaming Wan2.2_VAE
# ==============================================================================
def _build_fast_dit_engine(
    pipeline,
    prompt_embedding,
    *,
    use_sage: bool = False,
    use_fp8: bool = False,
    use_compile: bool = False,
    quant_mode: str | None = None,
    attn_backend: str | None = None,
    compile_mode: str = "default",
):
    """Construct our bit-exact FastDiT engine sharing TBDubDiT's GPU weights (0 MB duplication).

    Supports Blackwell `sm_120` (RTX 5090 32 GB) quantization & attention modes:
      - `quant_mode`: `None`/`"bf16"`, `"fp8"`, `"int8"` (RTX 5090 quality winner: 46.7 dB mouth PSNR, 11.77s/clip),
        `"nvfp4_mixed_int8"` (RTX 5090 speed winner: 10.24s/clip, 39.8 dB mouth PSNR), `"nvfp4"`.
      - `attn_backend`: `"sdpa"`, `"sage1"`, `"sage2_fp16"`, `"sage2pp"` (INT8 QK + FP8 PV `fp32+fp16`, sm_120 winner).
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    dit = pipeline.dit
    device = torch.device("cuda:0")
    dtype = torch.bfloat16

    eff_quant = quant_mode if quant_mode is not None else ("fp8" if use_fp8 else "bf16")
    eff_attn = attn_backend if attn_backend is not None else ("sage1" if use_sage else "sdpa")

    sage_fn = None
    if eff_attn != "sdpa":
        try:
            if eff_attn == "sage2pp":
                from sageattention import sageattn_qk_int8_pv_fp8_cuda

                @torch._dynamo.disable
                def _sage2pp_call(qt, kt, vt):
                    return sageattn_qk_int8_pv_fp8_cuda(qt, kt, vt, tensor_layout="HND", pv_accum_dtype="fp32+fp16")

                sage_fn = _sage2pp_call
                print("[fast_dit] SageAttention2++ FP8 (sm_120) enabled for DiT SelfAttention", flush=True)
            elif eff_attn == "sage2_fp16":
                from sageattention import sageattn_qk_int8_pv_fp16_cuda

                @torch._dynamo.disable
                def _sage2_call(qt, kt, vt):
                    return sageattn_qk_int8_pv_fp16_cuda(qt, kt, vt, tensor_layout="HND", pv_accum_dtype="fp32")

                sage_fn = _sage2_call
                print("[fast_dit] SageAttention2 FP16 enabled for DiT SelfAttention", flush=True)
            else:
                from sageattention import sageattn

                @torch._dynamo.disable
                def _sage_call(qt, kt, vt):
                    return sageattn(qt, kt, vt)

                sage_fn = _sage_call
                print("[fast_dit] SageAttention enabled for DiT SelfAttention", flush=True)
        except Exception as exc:
            try:
                from sageattention import sageattn

                @torch._dynamo.disable
                def _sage_fallback(qt, kt, vt):
                    return sageattn(qt, kt, vt)

                sage_fn = _sage_fallback
                print(f"[fast_dit] Warning: {eff_attn} unavailable ({exc}), falling back to sageattn", flush=True)
            except Exception as exc2:
                print(f"[fast_dit] Warning: SageAttention unavailable ({exc2}), using cuDNN SDPA", flush=True)

    # Precompute constant text embedding & per-block text cross-attention (K, V) ONCE
    with torch.no_grad():
        text_emb = dit.text_embedding(prompt_embedding.to(device=device, dtype=dtype))  # [1, 512, 3072]

    # Precompute FP32 real cos/sin 3D RoPE tables for fixed TBDub shape (f=20, h=16, w=16 -> 10240 tokens)
    f, h, w = 20, 16, 16
    ref_freqs = torch.cat(
        [
            dit.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            dit.freqs[1][h : 2 * h].view(1, h, 1, -1).expand(f, h, w, -1),
            dit.freqs[2][w : 2 * w].view(1, 1, w, -1).expand(f, h, w, -1),
        ],
        dim=-1,
    )
    tgt_freqs = torch.cat(
        [
            dit.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            dit.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            dit.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ],
        dim=-1,
    )
    freqs_c = torch.cat([ref_freqs, tgt_freqs], dim=0).reshape(1, 2 * f * h * w, 1, -1)
    freqs_cos = freqs_c.real.to(device=device, dtype=torch.float32).contiguous()
    freqs_sin = freqs_c.imag.to(device=device, dtype=torch.float32).contiguous()

    # Quantize heavy DiTBlock Linear layers (compatible with both torchao 0.11 and torchao >= 0.16/0.18 APIs)
    if eff_quant != "bf16":
        import torchao.quantization as _tq

        def _big_linear(mod: nn.Module, fqn: str) -> bool:
            return isinstance(mod, nn.Linear) and mod.in_features >= 1024 and mod.out_features >= 1024

        def _ffn_only(mod: nn.Module, fqn: str) -> bool:
            return isinstance(mod, nn.Linear) and "ffn" in fqn and mod.in_features >= 1024 and mod.out_features >= 1024

        def _non_ffn_big(mod: nn.Module, fqn: str) -> bool:
            return isinstance(mod, nn.Linear) and "ffn" not in fqn and mod.in_features >= 1024 and mod.out_features >= 1024

        def _make_fp8_cfg():
            if hasattr(_tq, "Float8DynamicActivationFloat8WeightConfig"):
                return _tq.Float8DynamicActivationFloat8WeightConfig()
            return _tq.float8_dynamic_activation_float8_weight()

        def _make_int8_cfg():
            if hasattr(_tq, "Int8DynamicActivationInt8WeightConfig"):
                return _tq.Int8DynamicActivationInt8WeightConfig()
            return _tq.int8_dynamic_activation_int8_weight()

        if eff_quant == "fp8":
            cfg = _make_fp8_cfg()
            for blk in dit.blocks:
                _tq.quantize_(blk, cfg, filter_fn=_big_linear)
            print("[fast_dit] Applied torchao FP8 dynamic quantization to 30 DiTBlocks", flush=True)
        elif eff_quant == "int8":
            cfg = _make_int8_cfg()
            for blk in dit.blocks:
                _tq.quantize_(blk, cfg, filter_fn=_big_linear)
            print("[fast_dit] Applied torchao INT8 W8A8 dynamic quantization to 30 DiTBlocks", flush=True)
        elif eff_quant == "nvfp4_mixed_int8":
            from torchao.prototype.mx_formats.inference_workflow import NVFP4DynamicActivationNVFP4WeightConfig

            nv_cfg = NVFP4DynamicActivationNVFP4WeightConfig(use_dynamic_per_tensor_scale=True, use_triton_kernel=True)
            i8_cfg = _make_int8_cfg()
            n_blk = len(dit.blocks)
            for bi, blk in enumerate(dit.blocks):
                if bi < 2 or bi >= n_blk - 2:
                    _tq.quantize_(blk, i8_cfg, filter_fn=_big_linear)
                else:
                    _tq.quantize_(blk, nv_cfg, filter_fn=_ffn_only)
                    _tq.quantize_(blk, i8_cfg, filter_fn=_non_ffn_big)
            print("[fast_dit] Applied Blackwell NVFP4-FFN + INT8-Edge/Attn hybrid quantization to 30 DiTBlocks", flush=True)
        elif eff_quant == "nvfp4":
            from torchao.prototype.mx_formats.inference_workflow import NVFP4DynamicActivationNVFP4WeightConfig

            nv_cfg = NVFP4DynamicActivationNVFP4WeightConfig(use_dynamic_per_tensor_scale=True, use_triton_kernel=True)
            for blk in dit.blocks:
                _tq.quantize_(blk, nv_cfg, filter_fn=_big_linear)
            print("[fast_dit] Applied Blackwell NVFP4 W4A4 dynamic quantization to 30 DiTBlocks", flush=True)
        gc.collect()
        torch.cuda.empty_cache()

    class FastDiTBlock(nn.Module):
        def __init__(self, orig_block: nn.Module, txt_emb: torch.Tensor):
            super().__init__()
            self.dim = orig_block.dim
            self.num_heads = orig_block.num_heads
            self.head_dim = self.dim // self.num_heads
            self.norm1 = orig_block.norm1
            self.norm2 = orig_block.norm2
            self.norm3 = orig_block.norm3
            self.norm4 = orig_block.norm4
            self.self_attn = orig_block.self_attn
            self.cross_attn = orig_block.cross_attn
            self.audio_attn = orig_block.audio_attn
            self.ffn = orig_block.ffn
            self.modulation = orig_block.modulation
            # Precompute constant text cross-attention K & V
            with torch.no_grad():
                k_ctx = self.cross_attn.norm_k(self.cross_attn.k(txt_emb))
                v_ctx = self.cross_attn.v(txt_emb)
                self.register_buffer(
                    "k_ctx",
                    k_ctx.view(1, -1, self.num_heads, self.head_dim).transpose(1, 2).contiguous(),
                    persistent=False,
                )
                self.register_buffer(
                    "v_ctx",
                    v_ctx.view(1, -1, self.num_heads, self.head_dim).transpose(1, 2).contiguous(),
                    persistent=False,
                )

        def forward(
            self,
            x: torch.Tensor,
            audio_embeds: torch.Tensor,
            t_mod_2: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            split_idx: int,
        ) -> torch.Tensor:
            # t_mod_2: [2, 6, C] (index 0 = t=0 for ref+motion, index 1 = active timestep for target)
            B, S, C = x.shape
            H, D = self.num_heads, self.head_dim
            m = self.modulation.to(dtype=t_mod_2.dtype) + t_mod_2  # [2, 6, C]

            # 1. Self-Attention with FP32 real RoPE + 2-scalar modulation (0 MB 377MB broadcast!)
            xn = self.norm1(x)
            in_0 = xn[:, :split_idx] * (1.0 + m[0, 1]) + m[0, 0]
            in_1 = xn[:, split_idx:] * (1.0 + m[1, 1]) + m[1, 0]
            inp = torch.cat([in_0, in_1], dim=1)

            q = self.self_attn.norm_q(self.self_attn.q(inp)).view(B, S, H, D)
            k = self.self_attn.norm_k(self.self_attn.k(inp)).view(B, S, H, D)
            v = self.self_attn.v(inp).view(B, S, H, D)

            qf = q.float().view(B, S, H, D // 2, 2)
            q_rot = torch.stack(
                (qf[..., 0] * cos - qf[..., 1] * sin, qf[..., 0] * sin + qf[..., 1] * cos), dim=-1
            ).view(B, S, H, D).to(q.dtype)
            kf = k.float().view(B, S, H, D // 2, 2)
            k_rot = torch.stack(
                (kf[..., 0] * cos - kf[..., 1] * sin, kf[..., 0] * sin + kf[..., 1] * cos), dim=-1
            ).view(B, S, H, D).to(k.dtype)

            qt, kt, vt = q_rot.transpose(1, 2), k_rot.transpose(1, 2), v.transpose(1, 2)
            if sage_fn is not None:
                sa = sage_fn(qt, kt, vt)
            else:
                sa = F.scaled_dot_product_attention(qt, kt, vt)
            sa = self.self_attn.o(sa.transpose(1, 2).reshape(B, S, C))

            x = torch.cat(
                [x[:, :split_idx] + m[0, 2] * sa[:, :split_idx], x[:, split_idx:] + m[1, 2] * sa[:, split_idx:]],
                dim=1,
            )

            # 2. Target-only Text Cross-Attention (cached K, V) + Audio Cross-Attention (single split/cat!)
            half_s = S // 2
            x_ref, x_tgt = x[:, :half_s], x[:, half_s:]

            qc = self.cross_attn.norm_q(self.cross_attn.q(self.norm3(x_tgt)))
            qc = qc.view(B, half_s, H, D).transpose(1, 2)
            kc = self.k_ctx.expand(B, -1, -1, -1) if B > 1 else self.k_ctx
            vc = self.v_ctx.expand(B, -1, -1, -1) if B > 1 else self.v_ctx
            xc = F.scaled_dot_product_attention(qc, kc, vc).transpose(1, 2).reshape(B, half_s, C)
            x_tgt = x_tgt + self.cross_attn.o(xc)

            if self.audio_attn is not None and audio_embeds is not None:
                # audio_embeds: [B, F_lat=20, P=8, C] -> [(B*F), P, C]
                f_lat = audio_embeds.shape[1]
                hw = half_s // f_lat
                xt_f = x_tgt.view(B * f_lat, hw, C)
                ae_f = audio_embeds.view(B * f_lat, audio_embeds.shape[2], C)
                qa = self.audio_attn.norm_q(self.audio_attn.q(self.norm4(xt_f))).view(B * f_lat, hw, H, D).transpose(1, 2)
                ka = self.audio_attn.norm_k(self.audio_attn.k(ae_f)).view(B * f_lat, -1, H, D).transpose(1, 2)
                va = self.audio_attn.v(ae_f).view(B * f_lat, -1, H, D).transpose(1, 2)
                xa = F.scaled_dot_product_attention(qa, ka, va).transpose(1, 2).reshape(B * f_lat, hw, C)
                x_tgt = (xt_f + self.audio_attn.o(xa)).view(B, half_s, C)

            x = torch.cat([x_ref, x_tgt], dim=1)

            # 3. FFN with 2-scalar modulation
            xn2 = self.norm2(x)
            ff_in = torch.cat(
                [xn2[:, :split_idx] * (1.0 + m[0, 4]) + m[0, 3], xn2[:, split_idx:] * (1.0 + m[1, 4]) + m[1, 3]],
                dim=1,
            )
            ff_out = self.ffn(ff_in)
            x = torch.cat(
                [x[:, :split_idx] + m[0, 5] * ff_out[:, :split_idx], x[:, split_idx:] + m[1, 5] * ff_out[:, split_idx:]],
                dim=1,
            )
            return x

    fast_blocks = nn.ModuleList([FastDiTBlock(blk, text_emb) for blk in dit.blocks]).to(device=device)
    if use_compile:
        t_c0 = time.monotonic()
        for idx in range(len(fast_blocks)):
            fast_blocks[idx] = torch.compile(fast_blocks[idx], mode=compile_mode, fullgraph=False)
        print(
            f"[fast_dit] Wrapped 30 FastDiTBlocks with torch.compile(mode={compile_mode}) in {time.monotonic() - t_c0:.2f}s",
            flush=True,
        )

    sys.path.insert(0, "/opt/TBDub")
    from diffsynth.models.tbdub_dit import sinusoidal_embedding_1d

    def fast_model_fn(
        dit_model,
        latents: torch.Tensor,
        timestep: torch.Tensor,
        ref_latents: torch.Tensor,
        audio_feats: torch.Tensor,
        use_motion_latents: bool = True,
        motion_latents_num_frames: int = 2,
        **kwargs,
    ) -> torch.Tensor:
        # 2-scalar timestep embedding & projection (5,120x less compute than 10,240-token broadcast!)
        t_val = timestep.to(dtype=latents.dtype, device=latents.device).reshape(1)
        t_pair = torch.cat([torch.zeros_like(t_val), t_val], dim=0)  # [2]
        t_emb_2 = dit_model.time_embedding(
            sinusoidal_embedding_1d(dit_model.freq_dim, t_pair).to(latents.dtype)
        )  # [2, 3072]
        t_mod_2 = dit_model.time_projection(t_emb_2).unflatten(1, (6, dit_model.dim))  # [2, 6, 3072]

        audio_embeds = dit_model.audio_embedding(audio_feats)  # [B, 20, 8, 3072]

        B_sz = int(ref_latents.shape[0])
        if latents.shape[0] != B_sz:
            latents = latents.expand(B_sz, -1, -1, -1, -1)
        x = torch.cat([ref_latents, latents], dim=2)  # [B, 48, 40, 32, 32]
        x = dit_model.patchify(x)  # [B, 3072, 40, 16, 16]
        f_tot, hh, ww = x.shape[2:]
        f_half = f_tot // 2
        half_tokens = f_half * hh * ww  # 5120
        split_idx = half_tokens + (motion_latents_num_frames * hh * ww if use_motion_latents else 0)  # 5632
        x = x.permute(0, 2, 3, 4, 1).reshape(B_sz, f_tot * hh * ww, dit_model.dim).contiguous()

        for blk in fast_blocks:
            x = blk(x, audio_embeds, t_mod_2, freqs_cos, freqs_sin, split_idx)

        # Head projection on target half only (split between t=0 motion tokens and t=active tokens)
        x_tgt = x[:, half_tokens:, :]
        m_tokens = split_idx - half_tokens  # 512
        head = dit_model.head
        xn = head.norm(x_tgt)
        hmod = head.modulation.to(dtype=t_emb_2.dtype)  # [1, 2, C]
        s0_shift, s0_scale = hmod[0, 0] + t_emb_2[0], hmod[0, 1] + t_emb_2[0]
        s1_shift, s1_scale = hmod[0, 0] + t_emb_2[1], hmod[0, 1] + t_emb_2[1]
        if m_tokens > 0:
            xh = torch.cat(
                [xn[:, :m_tokens] * (1.0 + s0_scale) + s0_shift, xn[:, m_tokens:] * (1.0 + s1_scale) + s1_shift],
                dim=1,
            )
        else:
            xh = xn * (1.0 + s1_scale) + s1_shift
        x_out = head.head(xh)
        return dit_model.unpatchify(x_out, (f_half, hh, ww))

    return fast_model_fn


def _fast_vae_encode_gpu(vae, video_bcthw, *, chunk_frames: int = 32):
    """Bit-exact chunked GPU-only Wan2.2_VAE encode (0 CPU copies, 0 O(N^2) cat, 0 PIL overhead)."""
    import torch

    sys.path.insert(0, "/opt/TBDub")
    from diffsynth.models.wan_video_vae import patchify

    m = vae.model
    m.clear_cache()
    x = patchify(video_bcthw, patch_size=2)
    t = int(x.shape[2])
    outs = []
    m._enc_conv_idx = [0]
    out0, m._enc_feat_map, m._enc_conv_idx = m.encoder(
        x[:, :, :1], feat_cache=m._enc_feat_map, feat_idx=m._enc_conv_idx
    )
    outs.append(out0)
    pos = 1
    while pos < t:
        end = min(t, pos + chunk_frames)
        # Ensure chunk length is a multiple of 4 (except possible final remainder, though TBDub always has 4k+1)
        m._enc_conv_idx = [0]
        out_c, m._enc_feat_map, m._enc_conv_idx = m.encoder(
            x[:, :, pos:end], feat_cache=m._enc_feat_map, feat_idx=m._enc_conv_idx
        )
        outs.append(out_c)
        pos = end
    out = torch.cat(outs, dim=2)
    mu, _ = m.conv1(out).chunk(2, dim=1)
    mean = vae.scale[0].to(dtype=mu.dtype, device=mu.device).view(1, m.z_dim, 1, 1, 1)
    inv_std = vae.scale[1].to(dtype=mu.dtype, device=mu.device).view(1, m.z_dim, 1, 1, 1)
    mu = (mu - mean) * inv_std
    m.clear_cache()
    return mu


def _load_lighttae_wan22_decoder(models_dir: Path | None = None, *, device: str = "cuda:0"):
    """Load Apache-2.0 `lighttaew2_2_v2.safetensors` Conv2D causal decoder (60x faster decode, <=16.5 GB VRAM)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors.torch import load_file

    mdir = models_dir if models_dir is not None else (Path(MODELS_MOUNT) / "tbdub_student")
    ckpt_path = mdir / TBDUB_LIGHTTAE_CKPT
    if not ckpt_path.exists():
        from huggingface_hub import hf_hub_download

        print(f"[TBDub/LightTAE] Downloading {TBDUB_LIGHTTAE_CKPT} into {mdir}...", flush=True)
        hf_hub_download(repo_id=TBDUB_LIGHTTAE_REPO, filename=TBDUB_LIGHTTAE_CKPT, local_dir=str(mdir))
        try:
            models_vol.commit()
        except Exception:
            pass

    def _conv(n_in: int, n_out: int, **kw):
        return nn.Conv2d(n_in, n_out, 3, padding=1, **kw)

    class _Clamp(nn.Module):
        def forward(self, x):
            return torch.tanh(x / 3.0) * 3.0

    class _MemBlock(nn.Module):
        def __init__(self, n_in: int, n_out: int, act):
            super().__init__()
            self.conv = nn.Sequential(_conv(n_in * 2, n_out), act, _conv(n_out, n_out), act, _conv(n_out, n_out))
            self.skip = nn.Conv2d(n_in, n_out, 1, bias=False) if n_in != n_out else nn.Identity()
            self.act = act

        def forward(self, x, past):
            return self.act(self.conv(torch.cat([x, past], 1)) + self.skip(x))

    class _TGrow(nn.Module):
        def __init__(self, n_f: int, stride: int):
            super().__init__()
            self.stride = stride
            self.conv = nn.Conv2d(n_f, n_f * stride, 1, bias=False)

        def forward(self, x):
            _nt, c, h, w = x.shape
            return self.conv(x).reshape(-1, c, h, w)

    class _LightTAEWan22Decoder(nn.Module):
        LATENTS_MEAN = [
            -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
            -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
            -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
            -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
            -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
            0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
        ]
        LATENTS_STD = [
            0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
            0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
            0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
            0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
            0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
            0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
        ]

        def __init__(self, weights_path: Path, dtype=torch.bfloat16):
            super().__init__()
            act = nn.ReLU(inplace=True)
            nf = [256, 128, 64, 64]
            self.decoder = nn.Sequential(
                _Clamp(),
                _conv(48, nf[0]), act,
                _MemBlock(nf[0], nf[0], act), _MemBlock(nf[0], nf[0], act), _MemBlock(nf[0], nf[0], act),
                nn.Upsample(scale_factor=2), _TGrow(nf[0], 1), _conv(nf[0], nf[1], bias=False),
                _MemBlock(nf[1], nf[1], act), _MemBlock(nf[1], nf[1], act), _MemBlock(nf[1], nf[1], act),
                nn.Upsample(scale_factor=2), _TGrow(nf[1], 2), _conv(nf[1], nf[2], bias=False),
                _MemBlock(nf[2], nf[2], act), _MemBlock(nf[2], nf[2], act), _MemBlock(nf[2], nf[2], act),
                nn.Upsample(scale_factor=2), _TGrow(nf[2], 2), _conv(nf[2], nf[3], bias=False),
                act, _conv(nf[3], 12),
            )
            full_sd = load_file(str(weights_path), device="cpu")
            dec_sd = {k[len("decoder."):]: v for k, v in full_sd.items() if k.startswith("decoder.")}
            cur_sd = self.decoder.state_dict()
            for i, layer in enumerate(self.decoder):
                if isinstance(layer, _TGrow):
                    k = f"{i}.conv.weight"
                    if k in dec_sd and dec_sd[k].shape[0] > cur_sd[k].shape[0]:
                        dec_sd[k] = dec_sd[k][-cur_sd[k].shape[0]:]
            self.decoder.load_state_dict(dec_sd, strict=True)
            self.register_buffer("_mean", torch.tensor(self.LATENTS_MEAN, dtype=dtype).view(1, 1, 48, 1, 1), persistent=False)
            self.register_buffer("_std", torch.tensor(self.LATENTS_STD, dtype=dtype).view(1, 1, 48, 1, 1), persistent=False)

        def _apply_parallel(self, x: torch.Tensor) -> torch.Tensor:
            n, t, c, h, w = x.shape
            x = x.reshape(n * t, c, h, w)
            for b in self.decoder:
                if isinstance(b, _MemBlock):
                    nt, bc, bh, bw = x.shape
                    bt = nt // n
                    _x = x.reshape(n, bt, bc, bh, bw)
                    mem = F.pad(_x, (0, 0, 0, 0, 0, 0, 1, 0), value=0)[:, :bt].reshape(x.shape)
                    x = b(x, mem)
                else:
                    x = b(x)
            nt, bc, bh, bw = x.shape
            bt = nt // n
            return x.view(n, bt, bc, bh, bw)

        @torch.no_grad()
        def decode_chunked_u8(
            self,
            z_bcthw: torch.Tensor,
            *,
            motion_drop_frames: int = 5,
            span_len: int = 0,
            chunk_latents: int = 24,
            overlap_latents: int = 2,
        ) -> list:
            """Chunked overlapping LightTAE decode keeping peak VRAM <= 16.5 GB on arbitrarily long shots."""
            t_lat = int(z_bcthw.shape[2])
            if t_lat == 0:
                return []
            x_all = z_bcthw.transpose(1, 2).to(dtype=self._mean.dtype) * self._std + self._mean
            out_u8: list = []
            frames_seen = 0
            pos = 0
            while pos < t_lat and (span_len <= 0 or len(out_u8) < span_len):
                ctx_l = min(pos, overlap_latents)
                end = min(t_lat, pos + chunk_latents)
                sub = self._apply_parallel(x_all[:, pos - ctx_l : end]).clamp_(0.0, 1.0)
                n, bt, c, h, w = sub.shape
                pix = F.pixel_shuffle(sub.reshape(n * bt, c, h, w), 2).reshape(n, bt, 3, h * 2, w * 2)
                # First chunk trims 3 warmup frames (yielding 4*T-3 frames); subsequent chunks drop 4*ctx_l overlap frames
                drop_prefix = 3 if pos == 0 else (4 * ctx_l)
                pix = pix[:, drop_prefix:]
                n_c = int(pix.shape[1])
                skip = max(0, motion_drop_frames - frames_seen)
                frames_seen += n_c
                if skip < n_c:
                    keep_end = n_c if span_len <= 0 else min(n_c, skip + (span_len - len(out_u8)))
                    u8_batch = (
                        (pix[0, skip:keep_end].float().permute(0, 2, 3, 1) * 255.0)
                        .round()
                        .to(torch.uint8)
                        .cpu()
                        .numpy()
                    )
                    for j in range(u8_batch.shape[0]):
                        out_u8.append(u8_batch[j])
                del sub, pix
                pos = end
            return out_u8

    return _LightTAEWan22Decoder(ckpt_path, dtype=torch.bfloat16).to(device=device, dtype=torch.bfloat16).eval()


def _fast_vae_decode_streaming_gpu(
    vae,
    latents_bcthw,
    span_ref_np: list,
    span_bboxes: list[list[int]],
    full_w: int,
    full_h: int,
    *,
    motion_drop_frames: int = 5,
    chunk_t: int = 12,
    apply_post: bool = True,
    lighttae_decoder=None,
) -> tuple[list, list | None, float, float]:
    """Bit-exact continuous `feat_cache` streaming Wan2.2_VAE (or chunked LightTAE W2.2 v2) decode + V3_CRISP.

    Returns (rgb_u8_frames_list, masks_list, vae_s, post_s).
    """
    import numpy as np
    import torch

    sys.path.insert(0, "/opt/TBDub")
    from diffsynth.models.wan_video_vae import unpatchify

    t_vae = 0.0
    t_post = 0.0
    raw_gen_frames: list[np.ndarray] = []
    span_len = len(span_ref_np)

    if lighttae_decoder is not None:
        with torch.no_grad():
            torch.cuda.synchronize()
            tv0 = time.monotonic()
            raw_gen_frames = lighttae_decoder.decode_chunked_u8(
                latents_bcthw,
                motion_drop_frames=motion_drop_frames,
                span_len=span_len,
                chunk_latents=24,
                overlap_latents=2,
            )
            torch.cuda.synchronize()
            t_vae = time.monotonic() - tv0
    else:
        m = vae.model
        m.clear_cache()
        z = latents_bcthw
        mean = vae.scale[0].to(dtype=z.dtype, device=z.device).view(1, m.z_dim, 1, 1, 1)
        inv_std = vae.scale[1].to(dtype=z.dtype, device=z.device).view(1, m.z_dim, 1, 1, 1)
        frames_seen = 0

        with torch.no_grad():
            torch.cuda.synchronize()
            tv0 = time.monotonic()
            z_denorm = z / inv_std + mean
            x = m.conv2(z_denorm)
            t_lat = int(x.shape[2])

            # Frame 0 (first_chunk=True -> 1 output frame, always dropped if motion_drop_frames >= 1)
            m._conv_idx = [0]
            dec0, m._feat_map, m._conv_idx = m.decoder(
                x[:, :, 0:1], feat_cache=m._feat_map, feat_idx=m._conv_idx, first_chunk=True
            )
            pix0 = unpatchify(dec0, patch_size=2).clamp_(-1.0, 1.0)
            torch.cuda.synchronize()
            t_vae += time.monotonic() - tv0

            if motion_drop_frames == 0 and span_len > 0:
                gen_01 = ((pix0[0].float() + 1.0) * 0.5).permute(1, 0, 2, 3)  # [1, 3, 512, 512]
                u8 = (gen_01 * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
                raw_gen_frames.append(u8[0])
            frames_seen += 1
            del dec0, pix0

            # Stream remaining latent frames in `chunk_t` batches carrying causal `feat_cache`
            pos = 1
            while pos < t_lat and len(raw_gen_frames) < span_len:
                end = min(t_lat, pos + chunk_t)
                torch.cuda.synchronize()
                tv0 = time.monotonic()
                m._conv_idx = [0]
                dec_c, m._feat_map, m._conv_idx = m.decoder(
                    x[:, :, pos:end], feat_cache=m._feat_map, feat_idx=m._conv_idx, first_chunk=False
                )
                pix_c = unpatchify(dec_c, patch_size=2).clamp_(-1.0, 1.0)  # [1, 3, 4*chunk, 512, 512]
                torch.cuda.synchronize()
                t_vae += time.monotonic() - tv0

                n_c = int(pix_c.shape[2])
                skip = max(0, motion_drop_frames - frames_seen)
                frames_seen += n_c
                if skip < n_c:
                    keep_start = skip
                    rem_need = span_len - len(raw_gen_frames)
                    keep_end = min(n_c, keep_start + rem_need)
                    gen_01 = ((pix_c[0, :, keep_start:keep_end].float() + 1.0) * 0.5).permute(1, 0, 2, 3)
                    u8_batch = (gen_01 * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
                    for j in range(u8_batch.shape[0]):
                        raw_gen_frames.append(u8_batch[j])
                del dec_c, pix_c
                pos = end

        m.clear_cache()
    while len(raw_gen_frames) < span_len:
        raw_gen_frames.append(span_ref_np[len(raw_gen_frames)])

    if apply_post:
        torch.cuda.synchronize()
        tp0 = time.monotonic()
        out_frames, out_masks = _gpu_seamless_composite_span(
            raw_gen_frames, span_ref_np, span_bboxes, full_w, full_h
        )
        torch.cuda.synchronize()
        t_post = time.monotonic() - tp0
    else:
        out_frames = raw_gen_frames
        out_masks = None
    return out_frames, out_masks, t_vae, t_post


def _compute_span_preroll(
    f0: int,
    f1: int,
    *,
    max_preroll: int = 5,
    audio_offset_frames: int = 0,
    fps: float = 25.0,
) -> tuple[int, float, float]:
    """Compute audio-driven warm-up pre-roll frames and exact WAV slice window `[start_s, dur_s)`.

    When a lip-sync span starts at a mid-speech camera cut (`f0 > 0`), feeding `preroll_frames` (5 frames = 200ms)
    of real preceding dubbed audio lets TBDub transition away from its frozen `ref[0]` motion_latents BEFORE frame
    `f0` and gives HuBERT 200ms of true left co-articulation context at the cut boundary.
    """
    audio_f0 = max(0, int(f0) + int(audio_offset_frames))
    preroll = min(max(0, int(max_preroll)), audio_f0)
    wav_start_s = (audio_f0 - preroll) / float(fps)
    wav_dur_s = (max(0, int(f1) - int(f0)) + preroll) / float(fps)
    return preroll, wav_start_s, wav_dur_s


def _normalize_audio_active_rms(
    audio: "np.ndarray",
    audio_padded: "np.ndarray",
    *,
    sample_rate: int = 16000,
) -> "np.ndarray":
    """Normalize speech waveform strictly by active-speech RMS so trailing/pause silence never inflates HuBERT."""
    import numpy as np

    audio_f = np.asarray(audio, dtype=np.float32).reshape(-1)
    padded_f = np.asarray(audio_padded, dtype=np.float32).reshape(-1)
    if audio_f.size == 0:
        return padded_f
    win = max(1, int(round(0.02 * float(sample_rate))))
    n_win = audio_f.size // win
    if n_win >= 1:
        frames = audio_f[: n_win * win].reshape(n_win, win)
        rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
        peak_rms = float(np.percentile(rms, 98))
        act = rms[rms >= max(1e-4, peak_rms * 0.12)]
        act_std = float(np.sqrt(np.mean(act ** 2))) if len(act) >= 3 else float(np.std(audio_f) + 1e-6)
    else:
        act_std = float(np.std(audio_f) + 1e-6)
    return ((padded_f - float(np.mean(audio_f))) / max(act_std, 1e-5)).astype(np.float32)


def _extract_hubert_active_rms(pipeline, wav_path: str, *, offload_after: bool = True):
    """Extract 50-fps HuBERT features using active-speech RMS normalization (zero silence-padding boost)."""
    import torch
    from einops import rearrange

    sys.path.insert(0, "/opt/TBDub")
    from diffsynth.thirdparties.utils import load_audio, pad_with_fadeout_silence

    hp = pipeline.hubert_processor
    hp.model.to("cuda:0")
    audio = load_audio(wav_path, sr=hp.sample_rate)
    pad_samples = int(round(hp.num_frames / hp.vid_fps * hp.sample_rate))
    audio_padded = pad_with_fadeout_silence(audio, len(audio) + pad_samples, sr=hp.sample_rate)
    norm_audio = _normalize_audio_active_rms(audio, audio_padded, sample_rate=hp.sample_rate)

    with torch.no_grad():
        values = torch.from_numpy(norm_audio).unsqueeze(0).to("cuda:0")
        outputs = hp.model(values, output_hidden_states=True)
        selected = [outputs.hidden_states[idx] for idx in hp.layer_indices]
        feats = torch.stack(selected, dim=1).squeeze(0)
        out = rearrange(feats, "l f c -> f l c").detach().cpu().float()
    if offload_after:
        hp.model.to("cpu")
        torch.cuda.empty_cache()
    return out


def _run_fast_tbdub_span(
    pipeline,
    fast_model_fn,
    span_rgb: list,
    span_bboxes: list[list[int]],
    span_wav: str,
    *,
    mode: str = TBDUB_DEFAULT_MODE,
    seed: int = 42,
    apply_post: bool = True,
    preroll_frames: int = 0,
    preroll_rgb: list | None = None,
    preroll_bboxes: list[list[int]] | None = None,
    is_teacher: bool = True,
    num_steps: int = TBDUB_TEACHER_NUM_STEPS,
    ref_cfg_scale: float = TBDUB_TEACHER_REF_CFG_SCALE,
    audio_cfg_scale: float = TBDUB_TEACHER_AUDIO_CFG_SCALE,
    sigma_shift: float = TBDUB_TEACHER_SIGMA_SHIFT,
    cfg_mode: str = "dual_cfg",
    high_noise_dual_steps: int = 0,
    tail_uncond_steps: int = 0,
    lighttae_decoder=None,
) -> tuple[list, list, list[float], float, float]:
    """Run one shot-clean lip-sync span using FastDiT (quality/balanced/fast_crisp/fast/turbo) + VAE + V3_CRISP."""
    import numpy as np
    import torch

    sys.path.insert(0, "/opt/TBDub")
    from diffsynth.pipelines.tbdub import (
        get_ref_guidance_scale_schedule,
        get_xt_from_x0,
        replace_latent_borders,
    )
    from video_utils import get_audio_length, get_total_length, make_pingpong_indices

    CLIP_NUM_FRAMES = 77
    MOTION_NUM_FRAMES = 5
    MOTION_LATENT_NUM_FRAMES = 2
    stride = CLIP_NUM_FRAMES - MOTION_NUM_FRAMES  # 72

    preroll = max(0, int(preroll_frames))
    full_h, full_w = span_rgb[0].shape[:2]
    span_ref_np = [
        _crop_virtual_padded(fr, b, out_size=512)
        for fr, b in zip(span_rgb, span_bboxes)
    ]
    if preroll > 0:
        if preroll_rgb and preroll_bboxes and len(preroll_rgb) == preroll and len(preroll_bboxes) == preroll:
            pre_ref_np = [
                _crop_virtual_padded(fr, b, out_size=512)
                for fr, b in zip(preroll_rgb, preroll_bboxes)
            ]
        else:
            pre_ref_np = [span_ref_np[0]] * preroll
        work_ref_np = pre_ref_np + span_ref_np
    else:
        work_ref_np = span_ref_np
    work_len = len(work_ref_np)

    total_length = get_total_length(
        span_wav, clip_num_frames=CLIP_NUM_FRAMES, motion_num_frames=MOTION_NUM_FRAMES
    )
    audio_length = get_audio_length(span_wav)
    real_length = min(work_len, audio_length, total_length)
    num_clips = max(1, (real_length + stride - 1) // stride)
    required_video_length = num_clips * stride

    indices = make_pingpong_indices(len(work_ref_np), required_video_length)
    ref_padded_np = [work_ref_np[i] for i in indices]
    model_ref_np = [ref_padded_np[0]] * MOTION_NUM_FRAMES + ref_padded_np

    clip_times: list[float] = []
    latent_segments = []

    # ---- GPU-NATIVE FAST PATH (Zero PIL, Direct GPU VAE Encode, Batch-3 FastDiT, Streaming VAE Decode) ----
    # Pre-extract HuBERT audio features ONCE per span using active-speech RMS normalization
    eff_steps = max(1, int(num_steps)) if is_teacher else 2
    eff_shift = float(sigma_shift) if is_teacher else 1.0
    with torch.no_grad():
        hubert_full = _extract_hubert_active_rms(pipeline, span_wav)
        pipeline.scheduler.set_timesteps(eff_steps, denoising_strength=1.0, shift=eff_shift)
        timesteps = pipeline.scheduler.timesteps

        # Encode initial 5-frame motion video directly on GPU
        m_arr = np.stack(model_ref_np[:MOTION_NUM_FRAMES], axis=0)  # [5, 512, 512, 3]
        m_ten = (
            torch.from_numpy(m_arr)
            .to(device="cuda:0", dtype=torch.bfloat16)
            .permute(3, 0, 1, 2)
            .unsqueeze(0)
            / 127.5
            - 1.0
        )
        motion_latents = _fast_vae_encode_gpu(pipeline.vae, m_ten, chunk_frames=32)  # [1, 48, 2, 32, 32]
        del m_ten

        clip_start = 0
        for clip_idx in range(num_clips):
            torch.cuda.synchronize()
            tc0 = time.monotonic()
            audio_start = clip_start - MOTION_NUM_FRAMES

            # Direct numpy -> GPU BF16 tensor -> Fast GPU VAE encode (zero PIL, zero CPU roundtrip!)
            ref_arr = np.stack(model_ref_np[clip_start : clip_start + CLIP_NUM_FRAMES], axis=0)
            ref_ten = (
                torch.from_numpy(ref_arr)
                .to(device="cuda:0", dtype=torch.bfloat16)
                .permute(3, 0, 1, 2)
                .unsqueeze(0)
                / 127.5
                - 1.0
            )
            ref_latents = _fast_vae_encode_gpu(pipeline.vae, ref_ten, chunk_frames=32)  # [1, 48, 20, 32, 32]
            del ref_ten

            # Deterministic noise matching upstream TBDubPipeline
            clip_seed = seed if is_teacher else (seed + clip_idx)
            noise = pipeline.generate_noise((1, 48, 20, 32, 32), seed=clip_seed, rand_device="cpu").to(
                device="cuda:0", dtype=torch.bfloat16
            )
            latents = noise.clone()
            latents[:, :, :MOTION_LATENT_NUM_FRAMES] = motion_latents

            audio_feats = (
                pipeline.hubert_processor.crop_overlap_audio_window(hubert_full, int(audio_start))
                .unsqueeze(0)
                .to(device="cuda:0", dtype=torch.bfloat16)
            )

            if is_teacher:
                ref_3 = torch.cat([torch.zeros_like(ref_latents), ref_latents, ref_latents], dim=0)
                aud_3 = torch.cat([torch.zeros_like(audio_feats), torch.zeros_like(audio_feats), audio_feats], dim=0)
                ref_2 = torch.cat([ref_latents, ref_latents], dim=0)
                aud_2 = torch.cat([torch.zeros_like(audio_feats), audio_feats], dim=0)

            for step_i, ts in enumerate(timesteps):
                ts_gpu = ts.unsqueeze(0).to(device="cuda:0", dtype=torch.bfloat16)
                if is_teacher:
                    sigma = ts_gpu / pipeline.scheduler.num_train_timesteps
                    s_clamp = torch.clamp(sigma, min=0.0, max=0.95).to(
                        dtype=ref_latents.dtype, device=ref_latents.device
                    )
                    ref_noised = get_xt_from_x0(ref_latents, noise, s_clamp)
                    latents = replace_latent_borders(
                        latents, ref_noised, start_frame=MOTION_LATENT_NUM_FRAMES, border_width=1
                    )
                    step_branch = _scheduled_cfg_branch(
                        step_i,
                        eff_steps,
                        is_teacher=True,
                        cfg_mode=cfg_mode,
                        high_noise_dual_steps=high_noise_dual_steps,
                        tail_uncond_steps=tail_uncond_steps,
                    )
                    if step_branch == 3:
                        np_3 = fast_model_fn(
                            pipeline.dit,
                            latents=latents,
                            timestep=ts_gpu,
                            ref_latents=ref_3,
                            audio_feats=aud_3,
                            use_motion_latents=True,
                            motion_latents_num_frames=MOTION_LATENT_NUM_FRAMES,
                        )
                        np_nega, np_r, np_ra = np_3.chunk(3, dim=0)
                        t_norm = ts_gpu / pipeline.scheduler.num_train_timesteps
                        a_s = float(audio_cfg_scale) * max(float(t_norm.item() ** 1.5), 0.5)
                        r_s = get_ref_guidance_scale_schedule(
                            t_norm, float(ref_cfg_scale), trans_p1=0.8, trans_p2=0.4, trans_width=0.1
                        )
                        noise_pred = np_nega + r_s * (np_r - np_nega) + a_s * (np_ra - np_r)
                    elif step_branch == 2:
                        np_2 = fast_model_fn(
                            pipeline.dit,
                            latents=latents,
                            timestep=ts_gpu,
                            ref_latents=ref_2,
                            audio_feats=aud_2,
                            use_motion_latents=True,
                            motion_latents_num_frames=MOTION_LATENT_NUM_FRAMES,
                        )
                        np_r, np_ra = np_2.chunk(2, dim=0)
                        t_norm = ts_gpu / pipeline.scheduler.num_train_timesteps
                        a_s = float(audio_cfg_scale) * max(float(t_norm.item() ** 1.5), 0.5)
                        noise_pred = np_r + a_s * (np_ra - np_r)
                    else:
                        noise_pred = fast_model_fn(
                            pipeline.dit,
                            latents=latents,
                            timestep=ts_gpu,
                            ref_latents=ref_latents,
                            audio_feats=audio_feats,
                            use_motion_latents=True,
                            motion_latents_num_frames=MOTION_LATENT_NUM_FRAMES,
                        )
                else:
                    noise_pred = fast_model_fn(
                        pipeline.dit,
                        latents=latents,
                        timestep=ts_gpu,
                        ref_latents=ref_latents,
                        audio_feats=audio_feats,
                        use_motion_latents=True,
                        motion_latents_num_frames=MOTION_LATENT_NUM_FRAMES,
                    )
                latents = pipeline.scheduler.step(noise_pred, timesteps[step_i], latents)
                latents[:, :, :MOTION_LATENT_NUM_FRAMES] = motion_latents

            latents = replace_latent_borders(
                latents,
                ref_latents,
                start_frame=MOTION_LATENT_NUM_FRAMES,
                border_width=1,
            )
            latents[:, :, :MOTION_LATENT_NUM_FRAMES] = motion_latents

            torch.cuda.synchronize()
            dt_c = time.monotonic() - tc0
            clip_times.append(round(dt_c, 3))
            if clip_idx == 0 or (clip_idx + 1) % 10 == 0 or (clip_idx + 1) == num_clips:
                print(
                    f"  [modal_tbdub/{mode}/{'teacher' if is_teacher else 'student'}-{eff_steps}s] "
                    f"clip {clip_idx + 1}/{num_clips} in {dt_c:.2f}s",
                    flush=True,
                )

            motion_latents = latents[:, :, -MOTION_LATENT_NUM_FRAMES:].clone()
            latent_segments.append(latents if clip_idx == 0 else latents[:, :, MOTION_LATENT_NUM_FRAMES:])
            clip_start += stride

    full_latents = torch.cat(latent_segments, dim=2)
    # CRITICAL: chunk_t=6 (or chunk_t=4 on 32 GB GPUs) is 100% bit-exact with chunk_t=12 while cutting
    # peak VRAM by 7.9-12.7 GiB (30.57 GiB @ chunk_t=12 -> 22.63 GiB @ chunk_t=6 -> 17.87 GiB @ chunk_t=4
    # on RTX 5090) AND slightly faster (2.83s vs 2.99s/clip). Never exceed 12 (2 GiB cuDNN INT32 limit).
    try:
        total_vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    except Exception:
        total_vram_gib = 96.0
    vae_chunk_t = 4 if total_vram_gib <= 36.0 else 6
    out_frames, out_masks, vae_s, post_s = _fast_vae_decode_streaming_gpu(
        pipeline.vae,
        full_latents,
        span_ref_np,
        span_bboxes,
        full_w,
        full_h,
        motion_drop_frames=MOTION_NUM_FRAMES + preroll,
        chunk_t=vae_chunk_t,
        apply_post=apply_post,
        lighttae_decoder=lighttae_decoder,
    )
    vae_tag = "LightTAE_W2.2_v2" if lighttae_decoder is not None else "Wan2.2_VAE"
    print(
        f"  [modal_tbdub/{mode}] Streaming {vae_tag} decode ({int(full_latents.shape[2])} latents): "
        f"vae={vae_s:.2f}s, gpu_post={post_s:.2f}s",
        flush=True,
    )
    return out_frames, out_masks, clip_times, vae_s, post_s


def _encode_rgb_frames_mp4(
    comp_frames_rgb: list,
    out_path: Path,
    fps: int = 25,
    *,
    crf: int = 18,
) -> tuple[str, float]:
    """Encode RGB24 frames to a single clean BT.709 H.264 MP4 stream via `libx264`."""
    t0 = time.monotonic()
    h, w = comp_frames_rgb[0].shape[:2]
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
        "-i", "pipe:0",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
        "-profile:v", "high", "-level", "4.1",
        "-g", str(fps), "-keyint_min", str(fps), "-sc_threshold", "0",
        "-video_track_timescale", "12800",
        "-vf", "scale=out_color_matrix=bt709:out_range=tv",
        "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for fr in comp_frames_rgb:
            proc.stdin.write(fr.tobytes())
        proc.stdin.close()
    except BrokenPipeError:
        pass
    stderr_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    rc = proc.wait()
    if rc == 0 and out_path.exists() and out_path.stat().st_size > 1000:
        return "libx264", time.monotonic() - t0
    raise RuntimeError(f"libx264 encoding failed (rc={rc}): {stderr_out.strip()[:300]}")


def _load_tbdub_pipeline(variant: str = "teacher"):
    """Load TBDub V1.1 Teacher (default, Apache 2.0) BF16 weights 100% GPU-resident from Modal Volume."""
    import argparse
    import torch

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    # Disable cudnn.benchmark so variable-length Wan2.2 3D VAE tail chunks never stall 10-15s autotuning Conv3D!
    torch.backends.cudnn.benchmark = False

    models_dir = Path(MODELS_MOUNT) / "tbdub_student"
    hubert_dir = models_dir / "hubert-large-ll60k"
    dit_fn = TBDUB_TEACHER_CKPT if variant == "teacher" else "tbdub_student.safetensors"
    dit_path = models_dir / dit_fn
    if not dit_path.exists():
        from huggingface_hub import hf_hub_download

        print(f"[TBDub] Downloading {dit_fn} into {models_dir}...", flush=True)
        hf_hub_download(repo_id="TaoLiveAIGC/TBDub", filename=dit_fn, local_dir=str(models_dir))
        try:
            models_vol.commit()
        except Exception:
            pass
    sys.path.insert(0, "/opt/TBDub")
    from diffsynth.core import ModelConfig
    from diffsynth.models import tbdub_dit as _tbdub_dit_mod
    from diffsynth.pipelines.tbdub import TBDubPipeline

    # Ensure upstream DiffSynth DiT uses exact BF16 SDPA on 8-token audio cross-attention
    _tbdub_dit_mod.SAGE_ATTN_AVAILABLE = False

    t0 = time.monotonic()
    # offload_dtype=None disables DiffSynth AutoWrappedModule wrappers -> direct PyTorch C++ modules on GPU!
    vram_cfg = {
        "offload_dtype": None,
        "offload_device": None,
        "onload_dtype": torch.bfloat16,
        "onload_device": "cuda:0",
        "preparing_dtype": torch.bfloat16,
        "preparing_device": "cuda:0",
        "computation_dtype": torch.bfloat16,
        "computation_device": "cuda:0",
    }
    dummy_args = argparse.Namespace(audio_feat_window_size=0, num_frames=77)
    pipeline = TBDubPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cuda:0",
        model_configs=[
            ModelConfig(path=str(dit_path), **vram_cfg),
            ModelConfig(path=str(models_dir / "Wan2.2_VAE.pth"), **vram_cfg),
        ],
        args=dummy_args,
        hubert_ckpt_path=str(hubert_dir),
    )
    pipeline.dit.to(device="cuda:0", dtype=torch.bfloat16).eval()
    pipeline.vae.to(device="cuda:0", dtype=torch.bfloat16).eval()
    pipeline.hubert_processor.to(dtype=torch.float32)
    prompt_embedding = torch.load(
        str(models_dir / "null_prompt_emb.pt"), map_location="cuda:0", weights_only=True
    )
    return pipeline, prompt_embedding, time.monotonic() - t0


def _parse_mode_flags(mode: str) -> tuple[bool, bool, bool]:
    """Return (use_sage, use_fp8, use_compile) for legacy callers."""
    use_sage = "sage" in mode
    use_fp8 = "fp8" in mode
    use_compile = "compile" in mode
    return use_sage, use_fp8, use_compile


def _parse_engine_mode(mode: str) -> dict[str, Any]:
    """Parse full Blackwell/Hopper engine mode string into quant, attention, and compile settings.

    Supported RTX 5090 (32 GB) verified modes:
      - `fast_int8_sage2pp_compile` (Quality winner: 46.7 dB mouth PSNR, 11.95s/clip DiT, 18.9 GiB VRAM)
      - `fast_int8_sage2pp_autotune_compile` (46.7 dB mouth PSNR, 11.77s/clip DiT, 18.9 GiB VRAM)
      - `fast_nvfp4_mixed_int8_sage2pp_compile` (Speed winner: 39.8 dB mouth PSNR, 10.24s/clip DiT, 17.8 GiB VRAM)
      - `fast_nvfp4_sage2pp_compile` (Max-speed: 35.5 dB mouth PSNR, 8.55s/clip DiT, 18.9 GiB VRAM)
      - `fast_fp8_sage_compile` (Legacy 96 GB RTX PRO 6000 / H100 default)
    """
    m = str(mode or "").lower()
    if "nvfp4_mixed_int8" in m:
        quant_mode = "nvfp4_mixed_int8"
    elif "nvfp4" in m:
        quant_mode = "nvfp4"
    elif "int8" in m:
        quant_mode = "int8"
    elif "fp8" in m:
        quant_mode = "fp8"
    else:
        quant_mode = "bf16"

    if "sage2pp" in m:
        attn_backend = "sage2pp"
    elif "sage2" in m:
        attn_backend = "sage2_fp16"
    elif "sage" in m:
        attn_backend = "sage1"
    else:
        attn_backend = "sdpa"

    use_compile = "compile" in m
    compile_mode = "max-autotune-no-cudagraphs" if "autotune" in m else "default"
    return {
        "quant_mode": quant_mode,
        "attn_backend": attn_backend,
        "use_compile": use_compile,
        "compile_mode": compile_mode,
    }


def _warmup_fast_dit_engine(pipeline, fast_model_fn, *, batch_size: int = 3) -> float:
    """Trigger torch.compile cache load + Wan2.2 3D VAE cuDNN Conv3D autotuning during prewarm."""
    import torch

    t0 = time.monotonic()
    with torch.no_grad():
        if fast_model_fn is not None:
            lat = torch.zeros((1, 48, 20, 32, 32), device="cuda:0", dtype=torch.bfloat16)
            ref = torch.zeros((batch_size, 48, 20, 32, 32), device="cuda:0", dtype=torch.bfloat16)
            af = torch.zeros((batch_size, 20, 8, 4096), device="cuda:0", dtype=torch.bfloat16)
            ts = torch.tensor([1000.0], device="cuda:0", dtype=torch.bfloat16)
            _ = fast_model_fn(
                pipeline.dit,
                latents=lat,
                timestep=ts,
                ref_latents=ref,
                audio_feats=af,
                use_motion_latents=True,
                motion_latents_num_frames=2,
            )
            del lat, ref, af, ts

        # Warm Wan2.2 3D VAE encoder (chunk=32) + decoder (chunk_t=4 for 32 GB VRAM safety)
        dummy_vid = torch.zeros((1, 3, 33, 512, 512), device="cuda:0", dtype=torch.bfloat16)
        _ = _fast_vae_encode_gpu(pipeline.vae, dummy_vid, chunk_frames=32)
        del dummy_vid

        m = pipeline.vae.model
        m.clear_cache()
        dummy_z = torch.zeros((1, m.z_dim, 5, 32, 32), device="cuda:0", dtype=torch.bfloat16)
        x = m.conv2(dummy_z)
        m._conv_idx = [0]
        _, m._feat_map, m._conv_idx = m.decoder(
            x[:, :, 0:1], feat_cache=m._feat_map, feat_idx=m._conv_idx, first_chunk=True
        )
        m._conv_idx = [0]
        _, m._feat_map, m._conv_idx = m.decoder(
            x[:, :, 1:5], feat_cache=m._feat_map, feat_idx=m._conv_idx, first_chunk=False
        )
        m.clear_cache()
        del dummy_z, x
        torch.cuda.synchronize()
    return round(time.monotonic() - t0, 2)


def _run_tbdub_slice_impl(
    video_slice_bytes: bytes,
    local_render_jobs: list[dict],
    audio_slice_bytes_map: dict[str, bytes],
    *,
    mode: str = TBDUB_DEFAULT_MODE,
    gpu_key: str = "H100",
    seed: int = 42,
    already_25fps: bool = True,
    chunk_index: int = 0,
    stage_job_id: str | None = None,
    frame_range: tuple[int, int] | None = None,
    preloaded: tuple | None = None,
    local_v25_path: str | None = None,
    audio_offset_frames: int = 0,
    lipsync_preset: str = TBDUB_DEFAULT_PRESET,
) -> tuple[bytes, dict]:
    """Render ONE shot-aligned `[c0, c1)` slice (or full video when `K=1`) on a warm GPU container.

    Checks `local_v25_path` (instant local NVMe SSD hit on single-GPU H100!) before falling back
    to `/jobs/<stage_job_id>/source_25fps.mp4` on the Modal Volume or `video_slice_bytes`.
    """
    import cv2
    import numpy as np
    import torch

    t_total0 = time.monotonic()
    t_start_epoch = round(time.time(), 3)
    FPS = 25
    gpu_name = torch.cuda.get_device_name(0)
    preset_name, pcfg = _resolve_tbdub_preset(lipsync_preset)
    is_teacher = pcfg["variant"] == "teacher"
    use_lighttae = pcfg["vae_mode"] == "lighttae_dec"

    lighttae_decoder = None
    if preloaded is not None:
        pipeline, _prompt_embedding, fast_model_fn = preloaded[:3]
        if len(preloaded) >= 4:
            lighttae_decoder = preloaded[3]
        load_s = 0.0
    else:
        pipeline, prompt_embedding, load_s = _load_tbdub_pipeline(variant=pcfg["variant"])
        cfg_m = _parse_engine_mode(mode)
        fast_model_fn = _build_fast_dit_engine(
            pipeline,
            prompt_embedding,
            quant_mode=cfg_m["quant_mode"],
            attn_backend=cfg_m["attn_backend"],
            use_compile=cfg_m["use_compile"],
            compile_mode=cfg_m["compile_mode"],
        )
    if use_lighttae and lighttae_decoder is None:
        lighttae_decoder = _load_lighttae_wan22_decoder()

    with tempfile.TemporaryDirectory(prefix=f"modal_slice_{chunk_index}_") as tmp:
        work = Path(tmp)
        norm_s = 0.0
        t_dec0 = time.monotonic()
        frames_rgb: list[np.ndarray] = []

        staged_v25: Path | None = None
        if stage_job_id and not video_slice_bytes:
            if local_v25_path and Path(local_v25_path).exists():
                staged_v25 = Path(local_v25_path)
            else:
                try:
                    jobs_vol.reload()
                except Exception:
                    pass
                vol_v25 = Path(JOBS_MOUNT) / stage_job_id / "source_25fps.mp4"
                if vol_v25.exists():
                    staged_v25 = vol_v25
            if staged_v25 is None:
                raise FileNotFoundError(
                    f"Staged 25fps video missing for job '{stage_job_id}'; resend with video_slice_bytes."
                )
            cap = cv2.VideoCapture(str(staged_v25))
            if frame_range is not None:
                c0, c1 = int(frame_range[0]), int(frame_range[1])
                if c0 > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, c0)
                for _ in range(max(0, c1 - c0)):
                    ok, bgr = cap.read()
                    if not ok:
                        break
                    frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            else:
                while True:
                    ok, bgr = cap.read()
                    if not ok:
                        break
                    frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            cap.release()
        else:
            in_mp4 = work / "slice_in.mp4"
            in_mp4.write_bytes(video_slice_bytes)
            if already_25fps:
                video_25fps = in_mp4
            else:
                t_norm0 = time.monotonic()
                video_25fps = work / "slice_25fps.mp4"
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                        "-i", str(in_mp4), "-an",
                        "-vf", f"fps={FPS},scale=out_color_matrix=bt709:out_range=tv",
                        "-c:v", "libx264", "-crf", "15", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                        str(video_25fps),
                    ],
                    check=True,
                )
                norm_s = time.monotonic() - t_norm0
            cap = cv2.VideoCapture(str(video_25fps))
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            cap.release()

        decode_s = time.monotonic() - t_dec0
        total_frames = len(frames_rgb)
        if total_frames == 0:
            raise RuntimeError(f"Chunk {chunk_index}: decoded 0 frames")

        audio_paths: dict[str, str] = {}
        for key, b in audio_slice_bytes_map.items():
            # Accept compact Opus/Ogg, AAC/M4A, FLAC, or WAV audio slices transparently!
            if len(b) >= 4 and b[:4] == b"OggS":
                ap = work / f"{key}.ogg"
            elif len(b) >= 4 and b[:4] == b"fLaC":
                ap = work / f"{key}.flac"
            elif len(b) >= 8 and b[4:8] == b"ftyp":
                ap = work / f"{key}.m4a"
            else:
                ap = work / key
            ap.write_bytes(b)
            audio_paths[key] = str(ap)

        comp_frames_rgb = [fr.copy() for fr in frames_rgb]
        clip_times: list[float] = []
        vae_total_s = 0.0
        post_total_s = 0.0
        spans_rendered = 0

        for si, rj in enumerate(local_render_jobs):
            f0 = max(0, min(total_frames, int(rj["f0"])))
            f1 = max(f0, min(total_frames, int(rj["f1"])))
            span_bboxes = rj["bboxes"][: max(0, f1 - f0)]
            if f1 - f0 < 2 or len(span_bboxes) < (f1 - f0):
                continue
            fade_start, fade_end = bool(rj.get("fade_start", False)), bool(rj.get("fade_end", False))
            audio_wav = audio_paths[rj["audio_key"]]
            span_wav = str(work / f"span_{si}.wav")
            preroll_f, wav_start_s, wav_dur_s = _compute_span_preroll(
                f0, f1, max_preroll=5, audio_offset_frames=audio_offset_frames, fps=float(FPS)
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", audio_wav,
                    "-ss", f"{wav_start_s:.4f}",
                    "-t", f"{wav_dur_s:.4f}",
                    "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                    span_wav,
                ],
                check=True,
            )
            # When a span starts mid-shot (fade_start=True), feed actual preceding video frames as pre-roll
            # so motion_latents carry real head/jaw velocity into f0 instead of 5 frozen copies of f0.
            pre_rgb = None
            pre_bb = None
            if fade_start and preroll_f > 0 and f0 >= preroll_f:
                pre_rgb = frames_rgb[f0 - preroll_f : f0]
                pre_bb = [span_bboxes[0]] * preroll_f
            blended, masks, ctimes, vs, ps = _run_fast_tbdub_span(
                pipeline,
                fast_model_fn,
                frames_rgb[f0:f1],
                span_bboxes,
                span_wav,
                mode=mode,
                seed=seed,
                preroll_frames=preroll_f,
                preroll_rgb=pre_rgb,
                preroll_bboxes=pre_bb,
                is_teacher=is_teacher,
                num_steps=int(pcfg["num_steps"]),
                ref_cfg_scale=float(pcfg["ref_cfg_scale"]),
                audio_cfg_scale=float(pcfg["audio_cfg_scale"]),
                sigma_shift=float(pcfg["sigma_shift"]),
                cfg_mode=str(pcfg["cfg_mode"]),
                high_noise_dual_steps=int(pcfg["high_noise_dual_steps"]),
                tail_uncond_steps=int(pcfg["tail_uncond_steps"]),
                lighttae_decoder=lighttae_decoder if use_lighttae else None,
            )
            clip_times.extend(ctimes)
            vae_total_s += vs
            post_total_s += ps

            fade_n = 6
            span_len = f1 - f0
            for k in range(span_len):
                alpha = 1.0
                if fade_start and k < fade_n:
                    alpha = min(alpha, 0.5 * (1.0 - math.cos(math.pi * (k + 1) / (fade_n + 1))))
                if fade_end and (span_len - 1 - k) < fade_n:
                    d_end = span_len - 1 - k
                    alpha = min(alpha, 0.5 * (1.0 - math.cos(math.pi * (d_end + 1) / (fade_n + 1))))
                _paste_virtual_padded(
                    comp_frames_rgb[f0 + k],
                    blended[k],
                    span_bboxes[k],
                    alpha=alpha,
                    mask_u8=masks[k] if masks is not None else None,
                )
            spans_rendered += 1

        raw_out = work / f"slice_{chunk_index:02d}.mp4"
        enc_name, enc_s = _encode_rgb_frames_mp4(
            comp_frames_rgb,
            raw_out,
            fps=FPS,
            crf=18,
        )
        out_bytes = raw_out.read_bytes()

    total_s = time.monotonic() - t_total0
    rate_s = _container_rate_per_s(cpu_cores=8.0, mem_gib=32.0)
    steady = clip_times[1:] if len(clip_times) > 1 else clip_times
    avg_clip_s = sum(steady) / max(1, len(steady)) if steady else 0.0
    stats = {
        "chunk_index": chunk_index,
        "task_id": os.environ.get("MODAL_TASK_ID", ""),
        "start_epoch": t_start_epoch,
        "gpu_key": gpu_key,
        "gpu_name": gpu_name,
        "mode": mode,
        "lipsync_preset": preset_name,
        "tbdub_variant": (
            f"{pcfg['variant']}_{pcfg['num_steps']}s_{pcfg['cfg_mode']}_{pcfg['vae_mode']}"
            if preset_name != "quality"
            else f"teacher_{TBDUB_TEACHER_NUM_STEPS}s_a{TBDUB_TEACHER_AUDIO_CFG_SCALE:g}_r{TBDUB_TEACHER_REF_CFG_SCALE:g}"
        ),
        "encoder": enc_name,
        "frames": total_frames,
        "spans_rendered": spans_rendered,
        "num_clips": len(clip_times),
        "load_s": round(load_s, 2),
        "norm_s": round(norm_s, 2),
        "decode_s": round(decode_s, 2),
        "first_clip_s": round(clip_times[0], 3) if clip_times else 0.0,
        "steady_dit_s_per_clip": round(avg_clip_s, 3),
        "vae_total_s": round(vae_total_s, 3),
        "post_total_s": round(post_total_s, 2),
        "encode_s": round(enc_s, 2),
        "wall_total_s": round(total_s, 2),
        "actual_run_usd": round(total_s * rate_s, 5),
    }
    print(
        f"[slice:{chunk_index}/{gpu_key}/{mode}] {total_frames}f, {spans_rendered} spans, {len(clip_times)} clips "
        f"in {total_s:.2f}s (1st={stats['first_clip_s']}s, dit={stats['steady_dit_s_per_clip']}s, "
        f"vae={stats['vae_total_s']}s, post={stats['post_total_s']}s, enc={stats['encode_s']}s, ${stats['actual_run_usd']:.4f})",
        flush=True,
    )
    return out_bytes, stats


# ==============================================================================
# PURE-PYTHON TRACKING & CLEANUP HELPERS (Shared by Unified DubSyncWorker & Colab)
# ==============================================================================
def _normalize_video_to_25fps_bt709(
    video_bytes: bytes,
    *,
    already_25fps: bool = False,
    stage_job_id: str | None = None,
    local_stage_dir: Path | None = None,
    stage_to_volume: bool = False,
    fallback_work_dir: Path,
) -> tuple[Path, Path, float, float]:
    """Write source video & normalize to 25 fps BT.709 H.264 on NVMe (or `/jobs` volume).

    Returns `(in_mp4, video_25fps, norm_s, commit_s)`.
    """
    import shutil as _sh

    FPS = 25
    if local_stage_dir is not None and stage_job_id:
        job_dir = local_stage_dir / stage_job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        in_mp4 = job_dir / "source.mp4"
        if video_bytes:
            in_mp4.write_bytes(video_bytes)
        video_25fps = job_dir / "source_25fps.mp4"
    elif stage_job_id and stage_to_volume:
        jobs_vol.reload()
        stage_dir = Path(JOBS_MOUNT) / stage_job_id
        stage_dir.mkdir(parents=True, exist_ok=True)
        in_mp4 = stage_dir / "source.mp4"
        if video_bytes:
            in_mp4.write_bytes(video_bytes)
        video_25fps = stage_dir / "source_25fps.mp4"
    else:
        in_mp4 = fallback_work_dir / "source.mp4"
        in_mp4.write_bytes(video_bytes)
        video_25fps = fallback_work_dir / "source_25fps.mp4"

    t_norm0 = time.monotonic()
    if already_25fps:
        if in_mp4 != video_25fps:
            _sh.copy2(in_mp4, video_25fps)
        norm_s = 0.0
    else:
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(in_mp4), "-an",
                "-vf", f"fps={FPS},scale=out_color_matrix=bt709:out_range=tv",
                "-c:v", "libx264", "-crf", "17", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-g", str(FPS), "-keyint_min", str(FPS), "-sc_threshold", "0",
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                str(video_25fps),
            ],
            check=True,
        )
        norm_s = time.monotonic() - t_norm0

    t_commit0 = time.monotonic()
    if stage_job_id and stage_to_volume:
        vol_dir = Path(JOBS_MOUNT) / stage_job_id
        vol_v25 = vol_dir / "source_25fps.mp4"
        if vol_v25 != video_25fps:
            vol_dir.mkdir(parents=True, exist_ok=True)
            _sh.copy2(video_25fps, vol_v25)
        jobs_vol.commit()
    commit_s = time.monotonic() - t_commit0
    return in_mp4, video_25fps, norm_s, commit_s


def extract_raw_tracks_cpu(
    video_bytes: bytes,
    det_max_width: int = 640,
    frame_stride: int = 1,
    score_thresh: float = 0.45,
    already_25fps: bool = False,
    stage_job_id: str | None = None,
    local_stage_dir: Path | None = None,
    stage_to_volume: bool = False,
    *,
    retinaface: _RetinaFaceGPU | None = None,
    light_asd: _LightASDScorer | None = None,
    clean_vocals_16k_path: Path | None = None,
) -> dict:
    """25 fps GPU RetinaFace-R34 (MIT) + OC-SORT (MIT) + Light-ASD (MIT) tracker + 25fps BT.709 normalization.

    Kept named `extract_raw_tracks_cpu` for drop-in compatibility with `deploy/colab_dev_worker.py`.
    Automatically uses CUDA when available (falling back cleanly to CPU on hostless machines).
    """
    del frame_stride, score_thresh  # 25 fps stride=1 + 2-stage BYTE/OC-SORT uses fixed principled thresholds

    t0 = time.monotonic()
    FPS = 25
    models_dir = Path(MODELS_MOUNT) / "tbdub_student"
    if retinaface is None or light_asd is None:
        retina_p, asd_p, _ = _ensure_vision_asd_weights(models_dir)
        if retinaface is None:
            retinaface = _RetinaFaceGPU(retina_p, max_width=det_max_width)
        if light_asd is None:
            light_asd = _LightASDScorer(asd_p, device="cuda:0")

    with tempfile.TemporaryDirectory(prefix="dubsync_raw_track_") as tmp:
        work = Path(tmp)
        in_mp4, video_25fps, norm_s, commit_s = _normalize_video_to_25fps_bt709(
            video_bytes,
            already_25fps=already_25fps,
            stage_job_id=stage_job_id,
            local_stage_dir=local_stage_dir,
            stage_to_volume=stage_to_volume,
            fallback_work_dir=work,
        )

        # If caller didn't supply denoised 16k vocals (e.g., standalone Colab `/track`), extract mono 16k PCM
        asd_wav = clean_vocals_16k_path
        if asd_wav is None or not asd_wav.exists():
            fallback_wav = work / "source_16k.wav"
            try:
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                        "-i", str(in_mp4),
                        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                        str(fallback_wav),
                    ],
                    check=True,
                )
                asd_wav = fallback_wav
            except Exception:
                asd_wav = None

        raw_tracks = _extract_tracks_and_asd_gpu(
            str(video_25fps),
            retinaface,
            light_asd,
            asd_wav,
            fps=float(FPS),
        )

    wall_s = round(time.monotonic() - t0, 2)
    raw_tracks["stats"]["norm_s"] = round(norm_s, 2)
    raw_tracks["stats"]["commit_s"] = round(commit_s, 2)
    raw_tracks["stats"]["wall_s"] = wall_s
    raw_tracks["stats"]["cpu_usd"] = 0.0
    print(
        f"[raw_track/gpu] {raw_tracks['total_frames']}f tracked in {wall_s:.2f}s "
        f"(provider={raw_tracks['stats'].get('detector_provider')}, norm={norm_s:.2f}s, "
        f"det={raw_tracks['stats'].get('det_s')}s, ocsort={raw_tracks['stats'].get('ocsort_s')}s, "
        f"asd={raw_tracks['stats'].get('asd_s')}s, shots={len(raw_tracks['shots'])}, "
        f"cuts={raw_tracks['stats']['scene_cuts']})",
        flush=True,
    )
    return raw_tracks


def cleanup_staged_job_cpu(stage_job_id: str, local_stage_dir: Path | None = None) -> bool:
    """Remove temporary staged job files from local NVMe cache and `/jobs` Modal Volume."""
    import shutil as _sh

    if not stage_job_id or "/" in stage_job_id or ".." in stage_job_id:
        return False
    removed = False
    if local_stage_dir is not None:
        loc = local_stage_dir / stage_job_id
        if loc.exists():
            _sh.rmtree(loc, ignore_errors=True)
            removed = True
    try:
        jobs_vol.reload()
        target = Path(JOBS_MOUNT) / stage_job_id
        if target.exists():
            _sh.rmtree(target, ignore_errors=True)
            jobs_vol.commit()
            removed = True
    except Exception:
        pass
    return removed


# ==============================================================================
# STAGE 3a VOICE TIMBRE ANCHOR: OpenVoice v2 ToneColorConverter (MIT, 131 MB)
# ==============================================================================
class _OpenVoiceV2Converter:
    """MIT-licensed OpenVoice v2 ToneColorConverter hosted directly inside DubSyncWorker (~131 MB VRAM).

    Used in Setup B ("Hector's Hybrid") to convert ONE clean native target-language Gemini TTS
    anchor line per speaker into the original actor's vocal timbre (zero accent bleed!), which is
    then fed into Fish Audio Drama 3 for studio-quality same-language (target -> target) voice cloning.
    """

    def __init__(self, repo_dir: Path, cfg_path: Path, ckpt_path: Path, *, device: str = "cuda:0") -> None:
        import json as _json
        import torch

        if str(repo_dir) not in sys.path:
            sys.path.insert(0, str(repo_dir))
        from openvoice.models import SynthesizerTrn

        self.device = device if torch.cuda.is_available() else "cpu"
        raw_cfg = _json.loads(cfg_path.read_text(encoding="utf-8"))
        data_cfg = raw_cfg["data"]
        model_cfg = raw_cfg["model"]
        self.sr = int(data_cfg["sampling_rate"])  # 22050
        self.filter_length = int(data_cfg["filter_length"])  # 1024
        self.hop_length = int(data_cfg["hop_length"])  # 256
        self.win_length = int(data_cfg["win_length"])  # 1024
        n_speakers = int(data_cfg.get("n_speakers", 0))
        symbols = raw_cfg.get("symbols") or []

        self.model = SynthesizerTrn(
            len(symbols),
            self.filter_length // 2 + 1,
            n_speakers=n_speakers,
            **model_cfg,
        ).to(self.device)
        self.model.eval()
        ckpt = torch.load(str(ckpt_path), map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model"], strict=False)
        self._hann_win = torch.hann_window(self.win_length, device=self.device, dtype=torch.float32)
        print(f"[OpenVoiceV2] Loaded MIT ToneColorConverter on {self.device} (sr={self.sr})", flush=True)

    def _spectrogram(self, y: "torch.Tensor") -> "torch.Tensor":
        import torch
        import torch.nn.functional as F

        pad = (self.filter_length - self.hop_length) // 2
        if y.shape[-1] <= pad:
            y = F.pad(y, (0, pad - y.shape[-1] + 2))
        y_p = F.pad(y.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
        spec_c = torch.stft(
            y_p,
            self.filter_length,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self._hann_win,
            center=False,
            pad_mode="reflect",
            normalized=False,
            onesided=True,
            return_complex=True,
        )
        return torch.sqrt(spec_c.real.pow(2) + spec_c.imag.pow(2) + 1e-6)

    def _resample_1d(self, wav_np: "np.ndarray", orig_sr: int, target_sr: int) -> "torch.Tensor":
        import torch
        import torchaudio

        t = torch.from_numpy(wav_np.astype("float32", copy=False)).to(self.device)
        if orig_sr == target_sr:
            return t
        return torchaudio.functional.resample(t, orig_sr, target_sr, resampling_method="sinc_interp_kaiser")

    def _extract_se(self, wav_22k: "torch.Tensor") -> "torch.Tensor":
        import torch

        peak = float(wav_22k.abs().max().item())
        normed = (wav_22k / max(peak, 1e-5) * 0.90).unsqueeze(0)
        spec = self._spectrogram(normed)
        with torch.inference_mode():
            return self.model.ref_enc(spec.transpose(1, 2)).unsqueeze(-1).detach()

    def convert_speaker_clips(
        self,
        clean_vocals_wav: Path,
        speaker_ref_windows: dict[str, list[list[float]]],
        clips_by_speaker: dict[str, list[tuple[str, bytes]]],
        *,
        tau: float = 0.3,
        min_ref_s: float = 0.8,
        max_ref_s: float = 20.0,
    ) -> tuple[dict[str, bytes], dict]:
        """Adapt timbre of target-language anchor/TTS clips per speaker using clean denoised Stage 1 vocals."""
        import io as _io
        import numpy as np
        import soundfile as sf
        import torch

        t0 = time.monotonic()
        ref_arr, ref_sr = sf.read(str(clean_vocals_wav), dtype="float32", always_2d=True)
        ref_mono = ref_arr.mean(axis=1)
        ref_len = len(ref_mono)

        converted_clips: dict[str, bytes] = {}
        speakers_cloned: list[str] = []
        speakers_skipped: dict[str, str] = {}
        clips_converted = 0

        for spk_id, clip_entries in clips_by_speaker.items():
            if not clip_entries:
                continue

            # 1. Slice speaker's clean non-overlapping denoised reference speech (up to max_ref_s)
            win_list = speaker_ref_windows.get(spk_id) or []
            ref_parts: list[np.ndarray] = []
            acc_s = 0.0
            for w in win_list:
                if len(w) < 2:
                    continue
                s0 = max(0, int(round(float(w[0]) * ref_sr)))
                s1 = min(ref_len, int(round(float(w[1]) * ref_sr)))
                if s1 - s0 < int(0.15 * ref_sr):
                    continue
                need = int(round((max_ref_s - acc_s) * ref_sr))
                if need <= 0:
                    break
                piece = ref_mono[s0 : min(s1, s0 + need)].copy()
                fn = min(int(0.015 * ref_sr), len(piece) // 4)
                if fn >= 4:
                    ramp_r = np.linspace(0.0, 1.0, fn, dtype=np.float32)
                    piece[:fn] *= ramp_r
                    piece[-fn:] *= ramp_r[::-1]
                ref_parts.append(piece)
                acc_s += len(piece) / float(ref_sr)

            if not ref_parts or acc_s < min_ref_s:
                speakers_skipped[spk_id] = f"ref_too_short_{acc_s:.2f}s"
                continue

            ref_concat = np.concatenate(ref_parts, axis=0)
            ref_rms = float(np.sqrt(np.mean(ref_concat**2)) + 1e-12)
            ref_rms_db = float(20.0 * math.log10(ref_rms))
            if ref_rms_db < -58.0:
                speakers_skipped[spk_id] = f"ref_too_quiet_{ref_rms_db:.1f}dB"
                continue

            tgt_22k = self._resample_1d(ref_concat, ref_sr, self.sr)
            tgt_se = self._extract_se(tgt_22k)

            # 2. Decode source TTS clips & compute shared src_se over active speech
            decoded_clips: list[tuple[str, np.ndarray, int, float]] = []
            src_22k_parts: list[torch.Tensor] = []
            src_acc_s = 0.0
            for clip_key, raw_b in clip_entries:
                arr, c_sr = sf.read(_io.BytesIO(raw_b), dtype="float32", always_2d=True)
                mono = arr.mean(axis=1)
                orig_rms = float(np.sqrt(np.mean(mono**2)) + 1e-12)
                decoded_clips.append((clip_key, mono, int(c_sr), orig_rms))
                if src_acc_s < max_ref_s and len(mono) >= int(0.15 * c_sr):
                    t22 = self._resample_1d(mono, int(c_sr), self.sr)
                    keep_n = min(t22.shape[0], int(round((max_ref_s - src_acc_s) * self.sr)))
                    if keep_n > 0:
                        src_22k_parts.append(t22[:keep_n])
                        src_acc_s += keep_n / float(self.sr)

            if not src_22k_parts or src_acc_s < 0.3:
                speakers_skipped[spk_id] = "src_tts_too_short"
                continue

            src_se = self._extract_se(torch.cat(src_22k_parts, dim=0))

            # 3. Convert each clip preserving exact length, natural loudness, and clean fades
            with torch.inference_mode():
                for clip_key, mono, c_sr, orig_rms in decoded_clips:
                    if len(mono) < int(0.08 * c_sr):
                        continue
                    t22 = self._resample_1d(mono, c_sr, self.sr)
                    peak = float(t22.abs().max().item())
                    if peak < 1e-5:
                        continue
                    t22_norm = (t22 / peak * 0.90).unsqueeze(0)
                    spec = self._spectrogram(t22_norm)
                    spec_len = torch.LongTensor([spec.size(-1)]).to(self.device)
                    out_22k = self.model.voice_conversion(
                        spec,
                        spec_len,
                        sid_src=src_se,
                        sid_tgt=tgt_se,
                        tau=float(tau),
                    )[0][0, 0]

                    out_44k = self._resample_1d(out_22k.float().cpu().numpy(), self.sr, 44100).float().cpu().numpy()

                    target_len_44k = int(round(len(mono) * 44100.0 / float(c_sr)))
                    if len(out_44k) > target_len_44k:
                        out_44k = out_44k[:target_len_44k]
                    elif len(out_44k) < target_len_44k:
                        out_44k = np.pad(out_44k, (0, target_len_44k - len(out_44k)), mode="constant")

                    out_rms = float(np.sqrt(np.mean(out_44k**2)) + 1e-12)
                    gain = max(0.5, min(2.0, orig_rms / out_rms))
                    out_44k = out_44k * gain
                    out_pk = float(np.abs(out_44k).max())
                    if out_pk > 0.88:
                        out_44k = out_44k * (0.88 / out_pk)
                    out_44k = out_44k.astype(np.float32)

                    fade_n = min(352, len(out_44k) // 6)
                    if fade_n >= 4:
                        ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
                        out_44k[:fade_n] *= ramp
                        out_44k[-fade_n:] *= ramp[::-1]

                    buf = _io.BytesIO()
                    sf.write(buf, out_44k, 44100, format="FLAC", subtype="PCM_16")
                    converted_clips[clip_key] = buf.getvalue()
                    clips_converted += 1

            speakers_cloned.append(spk_id)

        wall_s = round(time.monotonic() - t0, 2)
        stats = {
            "engine": "openvoice_v2_mit",
            "convert_s": wall_s,
            "tau": float(tau),
            "speakers_cloned": speakers_cloned,
            "speakers_skipped": speakers_skipped,
            "clips_converted": clips_converted,
            "usd": round(wall_s * _container_rate_per_s(cpu_cores=8.0, mem_gib=32.0), 5),
        }
        return converted_clips, stats


# ==============================================================================
# STAGE 3b SETUP B VOICE CLONING: Fish Audio Drama 3 (`vllm-omni`, 44.1 kHz H100)
# ==============================================================================
_DRAMA3_INLINE_CUE_MAP: dict[str, str] = {
    "laugh": "[laugh]",
    "chuckle": "[chuckle]",
    "sigh": "[sigh]",
    "gasp": "[gasp]",
    "breath": "[breath]",
    "short pause": "[short pause]",
}
_DRAMA3_SCOPED_TAGS: frozenset[str] = frozenset({"whisper", "emphasis"})


def _clean_text_for_drama3(
    text: str,
    delivery_style: str = "",
    *,
    is_ref_text: bool = False,
) -> str:
    """Format Hydrogen-directed text for Fish Audio Drama 3.

    - When `is_ref_text=True` (speaker anchor transcript): strips all inline tags and brackets
      so `ref_text` matches the verbatim spoken words in the anchor WAV.
    - When `is_ref_text=False` (synthesis input):
      1. Maps Hydrogen's `<laugh>`, `<chuckle>`, `<sigh>`, `<gasp>`, `<breath>`, `<short pause>`
         to Fish Audio Drama 3's native `[bracket]` paralinguistic cues.
      2. Preserves paired word-level Drama 3 tags (`<whisper>...</whisper>`, `<emphasis>...</emphasis>`).
      3. Prepends Hydrogen's plain-language `delivery_style` as a `[stage direction]` cue so Drama 3
         acts out emotion, shouting, warmth, and intensity directly from Stage 2 multimodal direction.
    """
    import re as _re

    raw = str(text or "")
    if is_ref_text:
        t = _re.sub(r"\[[^\]]*\]", " ", raw)
        t = _re.sub(r"<[^>]+>", " ", t)
        t = _re.sub(r"\s+([,.;:!?])", r"\1", t)
        t = _re.sub(r"([¡¿])\s+", r"\1", t)
        return _re.sub(r"\s+", " ", t).strip()

    # Track balanced scoped tags (`<whisper>...</whisper>`, `<emphasis>...</emphasis>`)
    balanced_scoped: set[str] = set()
    for tag in _DRAMA3_SCOPED_TAGS:
        opens = len(_re.findall(rf"<{tag}>", raw, flags=_re.IGNORECASE))
        closes = len(_re.findall(rf"</{tag}>", raw, flags=_re.IGNORECASE))
        if opens > 0 and opens == closes:
            balanced_scoped.add(tag)

    def _replace_angle_tag(m: "_re.Match[str]") -> str:
        inner = _re.sub(r"\s+", " ", m.group(1)).strip().lower()
        if inner in _DRAMA3_INLINE_CUE_MAP:
            return f" {_DRAMA3_INLINE_CUE_MAP[inner]} "
        is_close = inner.startswith("/")
        tag_name = inner[1:].strip() if is_close else inner
        if tag_name in balanced_scoped:
            return f"</{tag_name}>" if is_close else f"<{tag_name}>"
        return " "

    t = _re.sub(r"<([^<>]{1,32})>", _replace_angle_tag, raw)
    t = _re.sub(r"\s+([,.;:!?])", r"\1", t)
    t = _re.sub(r"([¡¿])\s+", r"\1", t)
    t = _re.sub(r"\s+", " ", t).strip()

    style = _re.sub(r"[\[\]]+", "", str(delivery_style or ""))
    style = _re.sub(r"\s+", " ", style).strip().strip(".,;:")
    if style and t and not t.lower().startswith(f"[{style.lower()}]"):
        return f"[{style}] {t}"
    return t


def _patch_fish_omni_fastboot_yaml(orig_yaml: str) -> str:
    """Trim datacenter 128-stream CUDA graph capture while keeping high-batch throughput (up to 32 concurrent seqs) on 80-96 GB GPUs."""
    import re as _re

    fast = orig_yaml.replace("fish_speech_dac_cuda_graphs: true", "fish_speech_dac_cuda_graphs: false")
    fast = fast.replace("fish_speech_dac_stateful: true", "fish_speech_dac_stateful: false")
    fast = fast.replace("max_num_seqs: 128", "max_num_seqs: 32")
    fast = fast.replace("gpu_memory_utilization: 0.78", "gpu_memory_utilization: 0.80")
    fast = fast.replace("max_cudagraph_capture_size: 4096", "max_cudagraph_capture_size: 32")
    fast = _re.sub(
        r"cudagraph_capture_sizes:\s*\[[^\]]+\]",
        "cudagraph_capture_sizes: [1, 2, 4, 8, 16, 24, 32]",
        fast,
        count=1,
    )
    return fast


MODAL_MAX_CONTAINERS = max(1, int(os.environ.get("DUBSYNC_MODAL_MAX_CONTAINERS", "1")))
MODAL_SCALEDOWN_S = max(30, int(os.environ.get("DUBSYNC_MODAL_SCALEDOWN_S", "60")))


@app.cls(
    image=gpu_image,
    volumes=SHARED_VOLUMES,
    gpu="RTX-PRO-6000",
    cpu=8.0,
    memory=65536,
    timeout=3600,
    max_containers=MODAL_MAX_CONTAINERS,
    scaledown_window=MODAL_SCALEDOWN_S,
)
class DubSyncWorker:
    """THE single-GPU serverless DubSync worker on 1x NVIDIA RTX PRO 6000 Blackwell (96 GB).

    Pairs with Gemini 4 Hydrogen (Vertex AI native audio+video Director, Pass-2 feedback, & Vision Tiebreak)
    and scales cleanly to zero (`scaledown_window=60`, `max_containers=1`):
      - Stage 1 (`prepare_media_and_stems`): parallel 3-pass Stems+Denoise (10Hz envelope) || 25fps BT.709
        -> 25fps GPU RetinaFace-R34 + OC-SORT + Light-ASD -> immediate CUDA release.
      - Stage 3a (`convert_speaker_voices`): OpenVoice v2 (MIT, 131 MB) timbre adaptation on CUDA/CPU.
      - Stage 3c (`synthesize_drama3_batch`): isolated `/opt/venvs/drama3` (`vllm-omni`, `fishaudio/drama-3`,
        high-batch `max_num_seqs=32`, `max_workers=16`, persistent `/models_llm/vllm_cache`). Stays HOT in VRAM
        while Gemini 4 Hydrogen runs Pass-2 feedback in the cloud (~6s) — zero second reboot!
      - Stage 5 (`run_lipsync_slice`): unloads Drama 3 -> loads TBDub V1.1 Teacher (`fast_fp8_sage_compile`,
        persistent `/models/inductor_cache_sm120`) -> renders all spans + commits persistent `sm_120` caches once.
      - Telemetry: `get_timeline()` / `reset_timeline()` expose exact millisecond Gantt spans & VRAM trace.
    """

    @modal.enter()
    def startup(self):
        t0 = time.monotonic()
        self._gpu_lock = threading.Lock()
        self._base_tmp = Path(tempfile.mkdtemp(prefix="dubsync_rtx6000_"))
        self._local_jobs_dir = self._base_tmp / "jobs"
        self._local_jobs_dir.mkdir(parents=True, exist_ok=True)
        self._recent_job_ids: list[str] = []
        self._active_engine = "idle"
        self._caches_committed = False

        # Lazy heavy stage handles (never pre-allocate 70 GB on cold start — load strictly on demand!)
        self._stems_seps = None
        self._retinaface = None
        self._light_asd = None
        self._voice_converter = None
        self.pipeline = None
        self.prompt_embedding = None
        self._active_mode: str | None = None
        self._active_variant: str | None = None
        self._fast_model_fn = None
        self._lighttae_decoder = None

        # Import modular single-GPU engine manager bundled in image
        for cand in ("/root", str(Path(__file__).resolve().parent)):
            if cand not in sys.path:
                sys.path.insert(0, cand)
        from drama3_engine import AudioCppDrama3Engine, GanttRecorder

        self._recorder = GanttRecorder()

        # Ensure persistent sm_120 cache directories exist on the mounted Modal volumes
        inductor_dir = Path(MODELS_MOUNT) / INDUCTOR_CACHE_SUBDIR
        inductor_dir.mkdir(parents=True, exist_ok=True)
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(inductor_dir)
        os.environ["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "1"

        self._drama3_engine = AudioCppDrama3Engine(
            model_path=DRAMA3_GGUF_PATH,
            server_bin=AUDIOCPP_SERVER_BIN,
            port=8012,
            served_model_name="fishaudio/drama-3",
            perf_mode="cuda_perf",
            moe_cpu_expert_layers=0,
            context_length=4096,
            threads=8,
            temperature=0.75,
            top_p=0.85,
            top_k=4097,
        )
        print(
            f"[DubSyncWorker/sm_120] Serverless single-GPU container ready in {time.monotonic() - t0:.2f}s "
            f"(audiocpp_gguf={Path(DRAMA3_GGUF_PATH).exists()}, default_mode={TBDUB_DEFAULT_MODE}, "
            f"default_preset={TBDUB_DEFAULT_PRESET})",
            flush=True,
        )

    @modal.exit()
    def shutdown(self):
        try:
            self._drama3_engine.unload(self._recorder)
        except Exception:
            pass
        self._free_local_torch()

    def _free_local_torch(self) -> None:
        self._stems_seps = None
        self._retinaface = None
        self._light_asd = None
        self._voice_converter = None
        self.pipeline = None
        self.prompt_embedding = None
        self._active_mode = None
        self._active_variant = None
        self._fast_model_fn = None
        self._lighttae_decoder = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _prepare_for_engine(self, target: str) -> None:
        if self._active_engine == target:
            return
        if target != "drama3":
            self._drama3_engine.unload(self._recorder)
        if target not in ("stems", "tbdub"):
            self._free_local_torch()
        elif self._active_engine in ("stems", "tbdub") and self._active_engine != target:
            self._free_local_torch()
        self._active_engine = target

    def _ensure_tbdub_mode(
        self,
        mode: str = TBDUB_DEFAULT_MODE,
        *,
        variant: str = "teacher",
        need_lighttae: bool = False,
    ) -> None:
        if self.pipeline is not None and self._active_variant != variant:
            self._free_local_torch()
        if self.pipeline is None:
            with self._recorder.span(
                stage="Stage 5 Render",
                sub_stage=f"Load TBDub V1.1 {variant.capitalize()} + Wan2.2 VAE + HuBERT",
                engine=f"tbdub_{variant}",
                phase="load",
            ):
                self.pipeline, self.prompt_embedding, self.load_s = _load_tbdub_pipeline(variant=variant)
                self._active_variant = variant
                self._active_mode = None
        if self._active_mode != mode:
            with self._recorder.span(
                stage="Stage 5 Render",
                sub_stage=f"Build FastDiT ({mode})",
                engine=f"tbdub_{variant}",
                phase="load",
            ):
                cfg_m = _parse_engine_mode(mode)
                self._fast_model_fn = _build_fast_dit_engine(
                    self.pipeline,
                    self.prompt_embedding,
                    quant_mode=cfg_m["quant_mode"],
                    attn_backend=cfg_m["attn_backend"],
                    use_compile=cfg_m["use_compile"],
                    compile_mode=cfg_m["compile_mode"],
                )
                self._active_mode = mode
        if need_lighttae and self._lighttae_decoder is None:
            with self._recorder.span(
                stage="Stage 5 Render",
                sub_stage="Load LightTAE Wan2.2 v2 Decoder",
                engine="lighttae_w22",
                phase="load",
            ):
                self._lighttae_decoder = _load_lighttae_wan22_decoder()

    def _commit_persistent_caches_once(self) -> None:
        if self._caches_committed:
            return
        self._caches_committed = True
        for name, vol in (("models_vol", models_vol), ("drama3_vol", drama3_vol)):
            try:
                vol.commit()
                print(f"[DubSyncWorker/RTX-PRO-6000] Committed {name} persistent sm_120 cache.", flush=True)
            except Exception:
                pass

    def _prune_local_jobs(self, keep: int = 3) -> None:
        import shutil as _sh

        while len(self._recent_job_ids) > keep:
            old_id = self._recent_job_ids.pop(0)
            _sh.rmtree(self._local_jobs_dir / old_id, ignore_errors=True)

    @modal.method()
    def reset_timeline(self) -> dict:
        self._recorder.reset()
        return {"ok": True}

    @modal.method()
    def get_timeline(self) -> list[dict]:
        return self._recorder.snapshot()

    @modal.method()
    def prepare_media_and_stems(
        self,
        video_bytes: bytes,
        *,
        det_max_width: int = 640,
        frame_stride: int = 1,
        score_thresh: float = 0.45,
        already_25fps: bool = False,
        stage_job_id: str | None = None,
        stage_to_volume: bool = False,
    ) -> tuple[bytes, dict, dict]:
        """Stage 1 Prepare: parallel 3-pass Stems+Denoise (10Hz env) || 25fps BT.709 -> GPU RetinaFace+ASD -> free VRAM."""
        import concurrent.futures

        del frame_stride, score_thresh
        t0 = time.monotonic()
        if stage_job_id:
            if stage_job_id not in self._recent_job_ids:
                self._recent_job_ids.append(stage_job_id)
            self._prune_local_jobs(keep=3)

        with self._gpu_lock:
            self._prepare_for_engine("stems")
            if self._stems_seps is None:
                with self._recorder.span(stage="Stage 1 Prepare", sub_stage="Load RoFormer + Resemble", engine="prepare", phase="load"):
                    self._stems_seps = _build_stems_separators(
                        "RTX-PRO-6000",
                        str(self._base_tmp / "stems_p1"),
                        str(self._base_tmp / "stems_p2"),
                        str(self._base_tmp / "stems_p3"),
                    )

            with tempfile.TemporaryDirectory(prefix="dubsync_prep_") as tmp:
                work = Path(tmp)
                job_dir = (self._local_jobs_dir / stage_job_id) if stage_job_id else work
                job_dir.mkdir(parents=True, exist_ok=True)
                clean_vox_16k = job_dir / "clean_vocals_16k.wav"
                clean_vox_44k = job_dir / "clean_vocals_44k.wav"

                with self._recorder.span(stage="Stage 1 Prepare", sub_stage="3-pass Stems+Denoise || 25fps BT.709", engine="prepare", phase="compute"):
                    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                        f_stems = pool.submit(
                            _run_stems_impl,
                            video_bytes,
                            "RTX-PRO-6000",
                            preloaded_seps=self._stems_seps,
                            return_flac_bg_only=True,
                            save_clean_vocals_16k_path=clean_vox_16k,
                            save_clean_vocals_44k_path=clean_vox_44k,
                        )
                        f_norm = pool.submit(
                            _normalize_video_to_25fps_bt709,
                            video_bytes,
                            already_25fps=already_25fps,
                            stage_job_id=stage_job_id,
                            local_stage_dir=self._local_jobs_dir,
                            stage_to_volume=stage_to_volume,
                            fallback_work_dir=work,
                        )
                        _, bg_flac, stems_stats = f_stems.result()
                        _in_mp4, video_25fps, norm_s, commit_s = f_norm.result()

                with self._recorder.span(stage="Stage 1 Prepare", sub_stage="25fps GPU RetinaFace + OC-SORT + Light-ASD", engine="prepare", phase="compute"):
                    retina_p, asd_p, _ = _ensure_vision_asd_weights(Path(MODELS_MOUNT) / "tbdub_student")
                    retinaface = _RetinaFaceGPU(retina_p, max_width=det_max_width)
                    light_asd = _LightASDScorer(asd_p, device="cuda:0")
                    try:
                        raw_tracks = _extract_tracks_and_asd_gpu(
                            str(video_25fps),
                            retinaface,
                            light_asd,
                            clean_vox_16k if clean_vox_16k.exists() else None,
                            fps=25.0,
                        )
                    finally:
                        del retinaface, light_asd

            # Release Stage 1 VRAM immediately so 100% of 96 GB is free for Stage 3 Fish Audio Drama 3!
            with self._recorder.span(stage="Swap", sub_stage="Release Stage 1 models", engine="prepare", phase="unload"):
                self._free_local_torch()
                self._active_engine = "idle"

            raw_tracks["stats"]["norm_s"] = round(norm_s, 2)
            raw_tracks["stats"]["commit_s"] = round(commit_s, 2)
            raw_tracks["stats"]["cpu_usd"] = 0.0

        wall_s = round(time.monotonic() - t0, 2)
        rate_s = _container_rate_per_s(cpu_cores=8.0, mem_gib=64.0)
        raw_tracks["stats"]["wall_s"] = wall_s
        stems_stats["combined_prepare_s"] = wall_s
        stems_stats["usd"] = round(wall_s * rate_s, 5)
        stems_stats["task_id"] = os.environ.get("MODAL_TASK_ID", "")
        print(
            f"[DubSyncWorker/prepare] {raw_tracks['total_frames']}f in {wall_s:.2f}s "
            f"(stems={stems_stats['total_s']}s, norm={norm_s:.2f}s, shots={len(raw_tracks['shots'])}, ${stems_stats['usd']:.4f})",
            flush=True,
        )
        return bg_flac, stems_stats, raw_tracks

    @modal.method()
    def convert_speaker_voices(
        self,
        speaker_ref_windows: dict[str, list[list[float]]],
        clips_by_speaker: dict[str, list[tuple[str, bytes]]],
        *,
        stage_job_id: str | None = None,
        fallback_video_bytes: bytes = b"",
        tau: float = 0.3,
    ) -> tuple[dict[str, bytes], dict]:
        """Stage 3a: Adapt 1-line native target-language anchors via OpenVoice v2 (MIT) without unloading Drama 3."""
        t0 = time.monotonic()
        clean_vox_44k = (
            (self._local_jobs_dir / stage_job_id / "clean_vocals_44k.wav")
            if stage_job_id
            else None
        )
        with self._gpu_lock:
            with tempfile.TemporaryDirectory(prefix="dubsync_ov2_") as tmp:
                work = Path(tmp)
                ref_path = clean_vox_44k
                rebuilt_ref = False
                if ref_path is None or not ref_path.exists():
                    if not fallback_video_bytes:
                        raise FileNotFoundError(
                            f"Staged clean_vocals_44k.wav missing for job={stage_job_id} and no fallback_video_bytes provided"
                        )
                    ref_path = work / "clean_vocals_44k.wav"
                    seps = _build_stems_separators(
                        "RTX-PRO-6000",
                        str(work / "p1"),
                        str(work / "p2"),
                        str(work / "p3"),
                    )
                    _run_stems_impl(
                        fallback_video_bytes,
                        "RTX-PRO-6000",
                        preloaded_seps=seps,
                        return_flac_bg_only=True,
                        save_clean_vocals_44k_path=ref_path,
                    )
                    del seps
                    rebuilt_ref = True

                ov_repo, ov_cfg, ov_ckpt = _ensure_openvoice_v2_weights(Path(MODELS_MOUNT))
                ov_device = "cpu" if self._active_engine == "drama3" else "cuda:0"
                with self._recorder.span(stage="Stage 3 Voice", sub_stage=f"OpenVoice v2 timbre adapt ({ov_device})", engine="openvoice_v2", phase="compute"):
                    conv = _OpenVoiceV2Converter(ov_repo, ov_cfg, ov_ckpt, device=ov_device)
                    converted_clips, stats = conv.convert_speaker_clips(
                        ref_path,
                        speaker_ref_windows,
                        clips_by_speaker,
                        tau=tau,
                    )
                    del conv
                    if ov_device != "cpu":
                        gc.collect()
                        try:
                            import torch

                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                        except Exception:
                            pass

        wall_s = round(time.monotonic() - t0, 2)
        stats["wall_s"] = wall_s
        stats["rebuilt_ref"] = rebuilt_ref
        stats["usd"] = round(wall_s * _container_rate_per_s(cpu_cores=8.0, mem_gib=64.0), 5)
        stats["task_id"] = os.environ.get("MODAL_TASK_ID", "")
        print(
            f"[DubSyncWorker/voice_clone] {stats['clips_converted']} clip(s) across "
            f"{len(stats['speakers_cloned'])} speaker(s) in {wall_s:.2f}s (${stats['usd']:.4f})",
            flush=True,
        )
        return converted_clips, stats

    @modal.method()
    def synthesize_drama3_batch(
        self,
        refs: dict[str, dict],
        jobs: list[dict],
        *,
        max_workers: int = 1,
    ) -> tuple[dict[str, bytes], dict]:
        """Stage 3c: Native CUDA `audio.cpp` Fish Drama 3 synthesis (44.1 kHz, stays HOT across Hydrogen Pass-2!)."""
        import shutil as _sh
        from drama3_engine import _http_post

        t0 = time.monotonic()
        with self._gpu_lock:
            self._prepare_for_engine("drama3")
            # Download Jmica/Drama-3-GGUF V2 Q4_K+F32R+BF16H once onto drama3_vol if absent
            gguf_path = Path(DRAMA3_GGUF_PATH)
            if not gguf_path.exists() or gguf_path.stat().st_size < 10_000_000_000:
                from huggingface_hub import hf_hub_download

                gguf_path.parent.mkdir(parents=True, exist_ok=True)
                print(
                    f"[DubSyncWorker/drama3] Downloading {DRAMA3_GGUF_REPO}::{DRAMA3_GGUF_FILENAME} -> {gguf_path} ...",
                    flush=True,
                )
                hf_hub_download(
                    repo_id=DRAMA3_GGUF_REPO,
                    filename=DRAMA3_GGUF_FILENAME,
                    local_dir=str(gguf_path.parent),
                )
                drama3_vol.commit()

            self._drama3_engine.ensure_awake(self._recorder, stage="Stage 3 Voice")
            base = self._drama3_engine.base_url

            ref_tmp = Path(tempfile.mkdtemp(prefix="dubsync_d3_refs_"))
            ref_paths: dict[str, Path] = {}
            for spk, entry in (refs or {}).items():
                wb = entry.get("wav_bytes")
                if wb:
                    dst = (ref_tmp / f"ref_{spk}.wav").resolve()
                    dst.write_bytes(wb)
                    ref_paths[spk] = dst

            def _synth_one(idx: int, job: dict) -> tuple[str, bytes]:
                key = str(job["key"])
                spk = str(job["speaker_id"])
                ref = (refs or {}).get(spk) or {}
                formatted = _clean_text_for_drama3(str(job["text"]), str(job.get("delivery_style") or ""))
                base_seed = 42 + idx
                body: dict = {
                    "model": self._drama3_engine.api_model_name,
                    "input": formatted,
                    "seed": base_seed,
                    "options": {
                        "temperature": self._drama3_engine.temperature,
                        "top_p": self._drama3_engine.top_p,
                        "top_k": self._drama3_engine.top_k,
                        "max_tokens": 1024,
                    },
                }
                if spk in ref_paths:
                    body["voice_ref"] = str(ref_paths[spk])
                    body["reference_text"] = _clean_text_for_drama3(
                        str(ref.get("ref_text") or ""), is_ref_text=True
                    )
                last_exc: Exception | None = None
                for attempt in range(3):
                    try:
                        req_body = dict(body)
                        req_body["seed"] = base_seed + attempt * 17
                        req_opts = dict(body["options"])
                        if attempt > 0:
                            req_opts["temperature"] = min(0.95, float(req_opts["temperature"]) + 0.08 * attempt)
                        req_body["options"] = req_opts
                        wav_b = _http_post(f"{base}/v1/audio/speech", req_body, timeout_s=240.0)
                        if len(wav_b) < 1024:
                            raise RuntimeError(f"Tiny audio.cpp WAV response ({len(wav_b)} B)")
                        return key, wav_b
                    except Exception as exc:
                        last_exc = exc
                        if attempt < 2:
                            time.sleep(0.25)
                assert last_exc is not None
                raise last_exc

            out_map: dict[str, bytes] = {}
            try:
                with self._recorder.span(
                    stage="Stage 3 Voice",
                    sub_stage=f"Fish Drama 3 audio.cpp ({len(jobs)} clauses)",
                    engine=self._drama3_engine.name,
                    phase="compute",
                ):
                    for idx, job in enumerate(jobs):
                        k, wb = _synth_one(idx, job)
                        out_map[k] = wb
            finally:
                _sh.rmtree(ref_tmp, ignore_errors=True)

        wall_s = round(time.monotonic() - t0, 2)
        usd = round(wall_s * _container_rate_per_s(cpu_cores=8.0, mem_gib=64.0), 5)
        stats = {
            "clips_synthesized": len(out_map),
            "wall_s": wall_s,
            "usd": usd,
            "engine": self._drama3_engine.name,
            "gpu_key": "RTX-PRO-6000",
            "task_id": os.environ.get("MODAL_TASK_ID", ""),
        }
        print(
            f"[DubSyncWorker/drama3] Synthesized {len(out_map)} batch(es) via audio.cpp in {wall_s:.2f}s (${usd:.4f})",
            flush=True,
        )
        return out_map, stats

    @modal.method()
    def run_lipsync_slice(
        self,
        video_slice_bytes: bytes,
        local_render_jobs: list[dict],
        audio_slice_bytes_map: dict[str, bytes],
        mode: str = TBDUB_DEFAULT_MODE,
        already_25fps: bool = True,
        chunk_index: int = 0,
        stage_job_id: str | None = None,
        frame_range: tuple[int, int] | None = None,
        audio_offset_frames: int = 0,
        lipsync_preset: str = TBDUB_DEFAULT_PRESET,
    ) -> tuple[bytes, dict]:
        """Stage 5 Render: unloads Drama 3 -> loads TBDub V1.1 preset -> renders & commits persistent sm_120 caches."""
        preset_name, pcfg = _resolve_tbdub_preset(lipsync_preset)
        with self._gpu_lock:
            self._prepare_for_engine("tbdub")
            self._ensure_tbdub_mode(
                mode,
                variant=str(pcfg["variant"]),
                need_lighttae=(pcfg["vae_mode"] == "lighttae_dec"),
            )
            local_v25 = (
                str(self._local_jobs_dir / stage_job_id / "source_25fps.mp4")
                if stage_job_id
                else None
            )
            with self._recorder.span(
                stage="Stage 5 Render",
                sub_stage=f"TBDub V1.1 [{preset_name}] {pcfg['num_steps']}-step render ({len(local_render_jobs)} spans)",
                engine=f"tbdub_{pcfg['variant']}",
                phase="compute",
            ):
                mp4_bytes, stats = _run_tbdub_slice_impl(
                    video_slice_bytes,
                    local_render_jobs,
                    audio_slice_bytes_map,
                    mode=mode,
                    gpu_key="RTX-PRO-6000",
                    already_25fps=already_25fps,
                    chunk_index=chunk_index,
                    stage_job_id=stage_job_id,
                    frame_range=frame_range,
                    preloaded=(
                        self.pipeline,
                        self.prompt_embedding,
                        self._fast_model_fn,
                        self._lighttae_decoder,
                    ),
                    local_v25_path=local_v25,
                    audio_offset_frames=audio_offset_frames,
                    lipsync_preset=preset_name,
                )
            self._commit_persistent_caches_once()
        return mp4_bytes, stats

    @modal.method()
    def cleanup_job(self, stage_job_id: str) -> bool:
        return cleanup_staged_job_cpu(stage_job_id, local_stage_dir=self._local_jobs_dir)
