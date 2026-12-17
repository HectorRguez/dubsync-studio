#!/usr/bin/env bash
# DubSync Studio — Single-GPU "Fast" Stack Initialization Script
#
# Reproducibly configures DubSync Studio for:
#   - Modal serverless (1x Blackwell GPU, scale-to-zero)
#   - RunPod (single 24-32 GB+ GPU pod, e.g., RTX 4090 / RTX 5090 / RTX PRO 6000)
#   - Local Linux NVIDIA GPU workstation (single 24-32 GB+ GPU)
#
# Usage examples:
#   ./scripts/init.sh --target modal
#   ./scripts/init.sh --target runpod --vram 32 --cuda-arch 120 --weights-dir /workspace/models
#   ./scripts/init.sh --target local --vram 24 --cuda-arch 89 --weights-dir ./models
#   ./scripts/init.sh --target local --skip-weights

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="local"
VRAM_PROFILE="auto"      # auto | 24 | 32
CUDA_ARCH="auto"         # auto | 86 | 89 | 120
WEIGHTS_DIR="${DUBSYNC_MODELS_DIR:-/models}"
SKIP_WEIGHTS=0
SKIP_NATIVE_BUILD=0
DEPLOY_MODAL=0

usage() {
  cat <<'EOF'
DubSync Studio — Fast Stack Initializer

Options:
  --target <modal|runpod|local>   Deployment target (default: local)
  --vram <auto|24|32>             GPU VRAM profile for Drama 3 GGUF (default: auto)
                                    24 -> moe_cpu_expert_layers=5, context_length=2048
                                    32 -> moe_cpu_expert_layers=0, context_length=4096
  --cuda-arch <auto|86|89|120>    CUDA SM arch for audio.cpp & SageAttention 2++ (default: auto)
                                    86  = RTX 3090 / A10G (Ampere)
                                    89  = RTX 4090 / L40S (Ada)
                                    120 = RTX 5090 / RTX PRO 6000 (Blackwell)
  --weights-dir <path>            Directory for downloaded model weights (default: /models or $DUBSYNC_MODELS_DIR)
  --skip-weights                  Skip downloading model weights (~36 GB total incl. Drama 3 GGUF)
  --skip-native-build             Skip building SageAttention 2++ and 0xShug0/audio.cpp
  --deploy                        With --target modal: also run `modal deploy` and `ensure_weights`
  -h, --help                      Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target) TARGET="$2"; shift 2 ;;
    --vram) VRAM_PROFILE="$2"; shift 2 ;;
    --cuda-arch) CUDA_ARCH="$2"; shift 2 ;;
    --weights-dir) WEIGHTS_DIR="$2"; shift 2 ;;
    --skip-weights) SKIP_WEIGHTS=1; shift ;;
    --skip-native-build) SKIP_NATIVE_BUILD=1; shift ;;
    --deploy) DEPLOY_MODAL=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[init] Unknown argument: $1" >&2; usage; exit 1 ;;
  esac
done

log() { printf "\n[dubsync-init] %s\n" "$*"; }

# ---------------------------------------------------------------------------
# 1. Detect GPU VRAM and CUDA architecture when set to auto
# ---------------------------------------------------------------------------
detect_gpu() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    return 1
  fi
  local vram_mib compute_cap
  vram_mib="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d '[:space:]')"
  compute_cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '[:space:]')"

  if [[ "${VRAM_PROFILE}" == "auto" && -n "${vram_mib}" ]]; then
    if (( vram_mib >= 28000 )); then
      VRAM_PROFILE="32"
    else
      VRAM_PROFILE="24"
    fi
  fi

  if [[ "${CUDA_ARCH}" == "auto" && -n "${compute_cap}" ]]; then
    CUDA_ARCH="${compute_cap//./}"
  fi
  return 0
}

if [[ "${TARGET}" != "modal" ]]; then
  if detect_gpu; then
    log "Detected GPU profile: VRAM=${VRAM_PROFILE}GB, CUDA_ARCH=sm_${CUDA_ARCH}"
  else
    [[ "${VRAM_PROFILE}" == "auto" ]] && VRAM_PROFILE="32"
    [[ "${CUDA_ARCH}" == "auto" ]] && CUDA_ARCH="120"
    log "nvidia-smi unavailable — using defaults: VRAM=${VRAM_PROFILE}GB, CUDA_ARCH=sm_${CUDA_ARCH}"
  fi
else
  [[ "${VRAM_PROFILE}" == "auto" ]] && VRAM_PROFILE="32"
  [[ "${CUDA_ARCH}" == "auto" ]] && CUDA_ARCH="120"
fi

case "${CUDA_ARCH}" in
  86)  TORCH_CUDA_ARCH_LIST="8.6" ;;
  89)  TORCH_CUDA_ARCH_LIST="8.9" ;;
  90)  TORCH_CUDA_ARCH_LIST="9.0" ;;
  120) TORCH_CUDA_ARCH_LIST="12.0" ;;
  *)   TORCH_CUDA_ARCH_LIST="${CUDA_ARCH:0:$((${#CUDA_ARCH}-1))}.${CUDA_ARCH: -1}" ;;
esac

if [[ "${VRAM_PROFILE}" == "24" ]]; then
  DRAMA3_CONFIG="${REPO_ROOT}/deploy/configs/drama3_audiocpp_24gb.json"
else
  DRAMA3_CONFIG="${REPO_ROOT}/deploy/configs/drama3_audiocpp_rtx5090_32gb.json"
fi

# ---------------------------------------------------------------------------
# 2. Ensure backend/.env exists & create Python venv
# ---------------------------------------------------------------------------
if [[ ! -f "${REPO_ROOT}/backend/.env" ]]; then
  cp "${REPO_ROOT}/backend/.env.example" "${REPO_ROOT}/backend/.env"
  log "Created backend/.env from backend/.env.example (fill in GOOGLE_CLOUD_PROJECT before live runs)."
fi

VENV_DIR="${REPO_ROOT}/backend/.venv"
if [[ -x "/opt/venv/bin/python" && "${TARGET}" != "modal" ]]; then
  PYTHON_BIN="/opt/venv/bin/python"
  PIP_BIN="/opt/venv/bin/pip"
  log "Using prebuilt container virtualenv at /opt/venv"
else
  if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    log "Creating Python virtualenv at ${VENV_DIR}"
    python3 -m venv "${VENV_DIR}"
  fi
  PYTHON_BIN="${VENV_DIR}/bin/python"
  PIP_BIN="${VENV_DIR}/bin/pip"
  "${PIP_BIN}" install --upgrade pip wheel setuptools
  "${PIP_BIN}" install -e "${REPO_ROOT}/backend[dev]" modal
fi

# ---------------------------------------------------------------------------
# 3. Modal target path (serverless single-GPU Blackwell deployment)
# ---------------------------------------------------------------------------
if [[ "${TARGET}" == "modal" ]]; then
  log "Modal target selected."
  if ! "${PYTHON_BIN}" -m modal token show >/dev/null 2>&1; then
    echo "[dubsync-init] Modal is not authenticated yet. Run: ${VENV_DIR}/bin/modal token new"
  fi
  if [[ "${DEPLOY_MODAL}" == "1" ]]; then
    log "Deploying single-GPU fast worker (deploy/modal_worker.py)..."
    "${PYTHON_BIN}" -m modal deploy "${REPO_ROOT}/deploy/modal_worker.py"
    if [[ "${SKIP_WEIGHTS}" == "0" ]]; then
      log "Pre-downloading all ungated model weights on CPU (ensure_weights)..."
      "${PYTHON_BIN}" -m modal run "${REPO_ROOT}/deploy/modal_worker.py::ensure_weights"
    fi
  else
    cat <<EOF

[dubsync-init] Ready for Modal! Next commands:
  1. Authenticate Modal (once):  ${VENV_DIR}/bin/modal token new
  2. Deploy the fast worker:     ${VENV_DIR}/bin/modal deploy deploy/modal_worker.py
  3. Cache weights on CPU:       ${VENV_DIR}/bin/modal run deploy/modal_worker.py::ensure_weights
  4. Dub a video clip:
       GOOGLE_CLOUD_PROJECT=<your-gcp-project> \\
       ${PYTHON_BIN} deploy/run_dubsync.py \\
         --input /path/to/clip.mp4 --src en --tgt es --accent "Spain (Castilian Madrid)" --multi --stop-after
EOF
  fi
  exit 0
fi

# ---------------------------------------------------------------------------
# 4. RunPod / Local single-GPU installation (PyTorch 2.11+cu128 + Sage2++ + audio.cpp)
# ---------------------------------------------------------------------------
if [[ "${SKIP_NATIVE_BUILD}" == "0" ]]; then
  if ! "${PYTHON_BIN}" -c "import torch, torchao, sageattention" >/dev/null 2>&1; then
    log "Installing PyTorch 2.11+cu128, torchao 0.18, and Stage 1/3/5 GPU dependencies..."
    "${PIP_BIN}" install \
      torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 \
      --extra-index-url https://download.pytorch.org/whl/cu128
    "${PIP_BIN}" install \
      torchao==0.18.0 diffusers==0.36.0 "transformers>=4.50.0,<6.0.0" \
      safetensors==0.7.0 sentencepiece==0.2.1 "protobuf>=4.25.8,<5" \
      modelscope==1.34.0 "huggingface_hub>=0.30.0" hf_transfer einops==0.8.2 \
      "numpy>=1.26.4,<2.3" scipy==1.15.3 "pillow>=11.0.0" "tqdm>=4.67.0" \
      imageio==2.37.2 imageio-ffmpeg==0.6.0 ffmpeg-python==0.2.0 \
      opencv-python-headless==4.10.0.84 scikit-image==0.25.2 ftfy==6.3.1 \
      "regex>=2024.11.6" soundfile librosa audioread pydub \
      "audio-separator[gpu]" onnxruntime-gpu ninja packaging

    if [[ ! -d /opt/TBDub ]]; then
      git clone --depth 1 https://github.com/TaoLiveAIGC/TBDub.git /opt/TBDub
    fi
    if [[ ! -d /opt/SageAttention ]]; then
      git clone --depth 1 https://github.com/thu-ml/SageAttention.git /opt/SageAttention
    fi
    log "Compiling SageAttention 2++ for TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}..."
    (
      cd /opt/SageAttention
      TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}" \
      EXT_PARALLEL=4 \
      NVCC_APPEND_FLAGS="--threads 4" \
      MAX_JOBS=8 \
      "${PIP_BIN}" install --no-build-isolation --no-deps .
    )
  else
    log "PyTorch + torchao + SageAttention already installed — skipping Python GPU build."
  fi

  if [[ ! -x /opt/audio.cpp/build/bin/audiocpp_server ]]; then
    log "Building 0xShug0/audio.cpp (audiocpp_server, fish_drama3, --cuda-arch ${CUDA_ARCH})..."
    if [[ ! -d /opt/audio.cpp ]]; then
      git clone --depth 1 https://github.com/0xShug0/audio.cpp.git /opt/audio.cpp
    fi
    (
      cd /opt/audio.cpp
      git -c submodule.external/audio.cpp-server-frontends.url=https://github.com/0xShug0/audio.cpp-server-frontends.git \
        submodule update --init --recursive --depth 1 || true
      LIBRARY_PATH="/usr/local/cuda/lib64/stubs:${LIBRARY_PATH:-}" \
      bash scripts/build_linux.sh \
        --build-dir /opt/audio.cpp/build \
        --build-type Release \
        --backend cuda \
        --cuda-arch "${CUDA_ARCH}" \
        --native-cpu OFF \
        --model-set custom \
        --models fish_drama3 \
        --target audiocpp_server \
        -j 8
    )
  else
    log "audiocpp_server already present at /opt/audio.cpp/build/bin/audiocpp_server"
  fi
fi

# ---------------------------------------------------------------------------
# 5. Download all ungated model weights (~36 GB incl. Drama 3 GGUF V2)
# ---------------------------------------------------------------------------
if [[ "${SKIP_WEIGHTS}" == "0" ]]; then
  log "Downloading ungated DubSync Studio fast-stack weights into ${WEIGHTS_DIR}..."
  mkdir -p "${WEIGHTS_DIR}"
  HF_HUB_ENABLE_HF_TRANSFER=1 WEIGHTS_DIR="${WEIGHTS_DIR}" "${PYTHON_BIN}" - <<'PYEOF'
import os, shutil, subprocess, urllib.request
from pathlib import Path
import torch
from huggingface_hub import hf_hub_download
from audio_separator.separator import Separator

root = Path(os.environ["WEIGHTS_DIR"])
stems_dir = root / "audio_separator"
tbdub_dir = root / "tbdub_student"
hubert_dir = tbdub_dir / "hubert-large-ll60k"
gguf_dir = root / "jmica_gguf"
ov_dir = root / "openvoice_v2"
ov_repo = root / "openvoice_repo"
for d in (stems_dir, tbdub_dir, hubert_dir, gguf_dir, ov_dir):
    d.mkdir(parents=True, exist_ok=True)

for ckpt in (
    "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
    "mel_band_roformer_crowd_aufr33_viperx_sdr_8.7144.ckpt",
):
    if not (stems_dir / ckpt).exists():
        print(f"Downloading audio-separator checkpoint: {ckpt}")
        Separator(model_file_dir=str(stems_dir)).download_model_files(ckpt)

hf_files = [
    ("TaoLiveAIGC/TBDub", "config.json", tbdub_dir),
    ("TaoLiveAIGC/TBDub", "null_prompt_emb.pt", tbdub_dir),
    ("TaoLiveAIGC/TBDub", "tbdub_teacher.safetensors", tbdub_dir),
    ("Wan-AI/Wan2.2-TI2V-5B", "Wan2.2_VAE.pth", tbdub_dir),
    ("lightx2v/Autoencoders", "lighttaew2_2_v2.safetensors", tbdub_dir),
    ("facebook/hubert-large-ll60k", "config.json", hubert_dir),
    ("facebook/hubert-large-ll60k", "preprocessor_config.json", hubert_dir),
    ("facebook/hubert-large-ll60k", "pytorch_model.bin", hubert_dir),
    ("Jmica/Drama-3-GGUF", "drama-3-backbone-8bit-F32-routers-BF16-embed-head-experts-Q4_K_S.gguf", gguf_dir),
]
for repo, fn, dst in hf_files:
    if not (dst / fn).exists():
        print(f"Downloading {repo}/{fn} -> {dst}")
        hf_hub_download(repo_id=repo, filename=fn, local_dir=str(dst))

for url, dst, min_sz in (
    ("https://github.com/yakhyo/retinaface-pytorch/releases/download/v0.0.1/retinaface_r34.pth", tbdub_dir / "retinaface_r34.pth", 50_000_000),
    ("https://raw.githubusercontent.com/Junhua-Liao/Light-ASD/main/weight/finetuning_TalkSet.model", tbdub_dir / "light_asd_talkset.model", 2_000_000),
):
    if not dst.exists() or dst.stat().st_size < min_sz:
        print(f"Downloading {url} -> {dst}")
        urllib.request.urlretrieve(url, str(dst))

den_path = tbdub_dir / "resemble_denoiser.pt"
if not den_path.exists() or den_path.stat().st_size < 10_000_000:
    print("Extracting Resemble-Enhance speech denoiser weights...")
    raw_ckpt = hf_hub_download("ResembleAI/resemble-enhance", "enhancer_stage2/ds/G/default/mp_rank_00_model_states.pt")
    full_sd = torch.load(raw_ckpt, map_location="cpu", weights_only=False)
    mod = full_sd.get("module", full_sd)
    torch.save({k[len("denoiser.net."):]: v.cpu() for k, v in mod.items() if k.startswith("denoiser.net.")}, str(den_path))

if not (ov_repo / "openvoice" / "models.py").exists():
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/myshell-ai/OpenVoice.git", str(ov_repo)], check=True)
for fn, dst in (("converter/config.json", ov_dir / "config.json"), ("converter/checkpoint.pth", ov_dir / "checkpoint.pth")):
    if not dst.exists():
        dl = Path(hf_hub_download("myshell-ai/OpenVoiceV2", fn, local_dir=str(ov_dir)))
        if dl.resolve() != dst.resolve():
            shutil.copy2(dl, dst)

print("All weights ready in:", root)
PYEOF
fi

cat <<EOF

[dubsync-init] Initialization complete!
  - Target:          ${TARGET}
  - GPU profile:     ${VRAM_PROFILE} GB VRAM (CUDA sm_${CUDA_ARCH})
  - Drama 3 config:  ${DRAMA3_CONFIG}
  - Weights dir:     ${WEIGHTS_DIR}
  - audiocpp_server: /opt/audio.cpp/build/bin/audiocpp_server

To test Drama 3 audio.cpp server locally:
  /opt/audio.cpp/build/bin/audiocpp_server --config "${DRAMA3_CONFIG}"
EOF
