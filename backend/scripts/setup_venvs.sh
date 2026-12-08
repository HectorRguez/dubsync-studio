#!/usr/bin/env bash
# DubSync Studio v3 — Commercial-Safe Isolated Python 3.11 uv Virtual Environments Installer
#
# Creates ONLY 2 lean, collision-free Python 3.11 environments under VENV_ROOT
# (sized cleanly for a single Google Cloud L4 GPU — g2-standard-12, 24 GB VRAM):
#   - stems : audio-separator[gpu] (BS-RoFormer ep_317 + Mel-Band RoFormer Crowd, MIT)
#   - tbdub : Alibaba TBDub V1.1 2-Step Student (Wan2.2-5B + Wan2.2_VAE + HuBERT + MediaPipe + OpenCV YuNet)
#
# Stage 2 (Gemini 4 Hydrogen) and Stage 3 (Gemini 3.8 Flash-Lite TTS) run on Google Cloud
# Vertex AI with 0 MB local GPU VRAM.
#
# Usage:
#   VENV_ROOT=/opt/dubsync/venvs REPOS_DIR=/opt/dubsync/repos MODELS_DIR=/opt/dubsync/models \
#     bash backend/scripts/setup_venvs.sh

set -euo pipefail

VENV_ROOT="${VENV_ROOT:-/opt/dubsync/venvs}"
REPOS_DIR="${REPOS_DIR:-/opt/dubsync/repos}"
MODELS_DIR="${MODELS_DIR:-/opt/dubsync/models}"
PYTHON_VERSION="${PYTHON_VERSION:-3.11}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}"
TORCH_VERSION="${TORCH_VERSION:-2.6.0+cu124}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.21.0+cu124}"
TORCHAUDIO_VERSION="${TORCHAUDIO_VERSION:-2.6.0+cu124}"

log() {
  echo -e "\n\033[1;36m[DubSync setup]\033[0m $*"
}

if ! command -v uv >/dev/null 2>&1; then
  log "Installing uv package manager..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

mkdir -p "$VENV_ROOT" "$REPOS_DIR" "$MODELS_DIR/audio_separator" "$MODELS_DIR/tbdub_student/hubert-large-ll60k"

create_venv() {
  local name="$1"
  local env_dir="$VENV_ROOT/$name"
  if [[ ! -x "$env_dir/bin/python" ]]; then
    log "Creating isolated Python ${PYTHON_VERSION} venv: $env_dir"
    uv venv --python "$PYTHON_VERSION" "$env_dir"
  else
    log "Reusing existing venv: $env_dir"
  fi
}

install_torch() {
  local name="$1"
  local py="$VENV_ROOT/$name/bin/python"
  log "Installing torch==${TORCH_VERSION} + torchvision==${TORCHVISION_VERSION} (CUDA 12.4) into '$name'..."
  uv pip install --python "$py" \
    --index-url "$TORCH_INDEX_URL" \
    --extra-index-url https://pypi.org/simple \
    "torch==${TORCH_VERSION}" \
    "torchvision==${TORCHVISION_VERSION}" \
    "torchaudio==${TORCHAUDIO_VERSION}"
}

# 1. Stage 1: 2-Pass Surgical Audio Separation (BS-RoFormer ep_317 + Mel-Band RoFormer Crowd, MIT)
create_venv "stems"
install_torch "stems"
log "Installing audio-separator[gpu] + scipy + soundfile into 'stems'..."
uv pip install --python "$VENV_ROOT/stems/bin/python" \
  "audio-separator[gpu]" \
  "onnxruntime-gpu" \
  "soundfile" \
  "scipy"

log "Pre-downloading MIT Stage 1 RoFormer checkpoints (BS-RoFormer ep_317 + Mel-Band RoFormer Crowd)..."
"$VENV_ROOT/stems/bin/python" - "$MODELS_DIR/audio_separator" <<'PY'
import sys
from pathlib import Path
from audio_separator.separator import Separator

model_dir = Path(sys.argv[1])
model_dir.mkdir(parents=True, exist_ok=True)
for ckpt in (
    "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
    "mel_band_roformer_crowd_aufr33_viperx_sdr_8.7144.ckpt",
):
    sep = Separator(model_file_dir=str(model_dir))
    sep.download_model_files(ckpt)
    print(f"Cached {ckpt} -> {model_dir}", flush=True)
PY

# 2. Stage 4: Alibaba TBDub V1.1 (2-Step Student, Apache 2.0) + MediaPipe 0.10.21 + OpenCV YuNet
create_venv "tbdub"
install_torch "tbdub"
if [[ ! -d "$REPOS_DIR/TBDub/.git" ]]; then
  log "Cloning Alibaba TBDub V1.1 into $REPOS_DIR/TBDub..."
  git clone --depth 1 https://github.com/TaoLiveAIGC/TBDub.git "$REPOS_DIR/TBDub"
fi

log "Installing Alibaba TBDub V1.1 + MediaPipe 0.10.21 dependencies into 'tbdub'..."
uv pip install --python "$VENV_ROOT/tbdub/bin/python" \
  "diffusers==0.36.0" \
  "transformers==5.1.0" \
  "safetensors==0.7.0" \
  "sentencepiece==0.2.1" \
  "protobuf>=4.25.8" \
  "modelscope==1.34.0" \
  "huggingface_hub>=0.30.0" \
  "hf_transfer" \
  "einops==0.8.2" \
  "numpy==1.26.4" \
  "scipy==1.15.3" \
  "pillow>=11.0.0" \
  "tqdm>=4.67.0" \
  "imageio==2.37.2" \
  "imageio-ffmpeg==0.6.0" \
  "ffmpeg-python==0.2.0" \
  "opencv-python-headless==4.10.0.84" \
  "scikit-image==0.25.2" \
  "mediapipe==0.10.21" \
  "ftfy==6.3.1" \
  "regex>=2024.11.6"

log "Downloading ungated 15.27 GB Alibaba TBDub V1.1 Student weights + MediaPipe/YuNet assets..."
HF_HUB_ENABLE_HF_TRANSFER=1 "$VENV_ROOT/tbdub/bin/python" - "$MODELS_DIR/tbdub_student" <<'PY'
import sys
import urllib.request
from pathlib import Path
from huggingface_hub import hf_hub_download

ckpt_dir = Path(sys.argv[1])
hubert_dir = ckpt_dir / "hubert-large-ll60k"
ckpt_dir.mkdir(parents=True, exist_ok=True)
hubert_dir.mkdir(parents=True, exist_ok=True)

for repo, fn, dst in [
    ("TaoLiveAIGC/TBDub", "config.json", ckpt_dir),
    ("TaoLiveAIGC/TBDub", "null_prompt_emb.pt", ckpt_dir),
    ("TaoLiveAIGC/TBDub", "tbdub_student.safetensors", ckpt_dir),
    ("Wan-AI/Wan2.2-TI2V-5B", "Wan2.2_VAE.pth", ckpt_dir),
    ("facebook/hubert-large-ll60k", "config.json", hubert_dir),
    ("facebook/hubert-large-ll60k", "preprocessor_config.json", hubert_dir),
    ("facebook/hubert-large-ll60k", "pytorch_model.bin", hubert_dir),
]:
    if not (dst / fn).exists():
        print(f"Downloading {repo}/{fn}...", flush=True)
        hf_hub_download(repo_id=repo, filename=fn, local_dir=str(dst))

assets = [
    (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        ckpt_dir / "face_landmarker.task",
    ),
    (
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        ckpt_dir / "face_detection_yunet_2023mar.onnx",
    ),
]
for url, dst in assets:
    if not dst.exists():
        print(f"Downloading {dst.name}...", flush=True)
        urllib.request.urlretrieve(url, str(dst))
print(f"All TBDub V1.1 weights & face-tracking assets ready under {ckpt_dir}", flush=True)
PY

log "All 2 DubSync Studio v3 Python 3.11 venvs (stems, tbdub) are ready under $VENV_ROOT!"
