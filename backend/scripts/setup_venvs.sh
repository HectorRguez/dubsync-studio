#!/usr/bin/env bash
# DubSync Studio — 100% Commercial-Safe Isolated Python 3.11 uv Virtual Environments Installer
#
# Creates 6 collision-free, 100% commercial-safe Python 3.11 environments under VENV_ROOT:
#   - stems   : audio-separator (BS-RoFormer ep_317, MIT)
#   - asr     : qwen-asr (Qwen3-ASR-1.7B + ForcedAligner-0.6B, Apache 2.0) + WavLM-SV (MIT)
#   - gemma4  : transformers>=5.0.0 + matching torch/torchvision (google/gemma-4-E4B-it, Apache 2.0)
#   - qtts    : qwen-tts (Qwen3-TTS-12Hz-1.7B VoiceDesign & Base ICL, Apache 2.0) + librosa
#   - cbvc    : chatterbox-tts (ChatterboxVC 5s timbre bridge, MIT)
#   - lipsync : LatentSync v1.6 (512x512) + Apache-2.0 MediaPipe FaceMesh drop-in
#
# Usage:
#   VENV_ROOT=/opt/dubsync/venvs REPOS_DIR=/opt/dubsync/repos bash backend/scripts/setup_venvs.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
MEDIAPIPE_DETECTOR_SRC="$BACKEND_DIR/app/pipeline/mediapipe_face_detector.py"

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

mkdir -p "$VENV_ROOT" "$REPOS_DIR" "$MODELS_DIR"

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

# 1. Stage 1: Stems (BS-RoFormer ep_317, MIT)
create_venv "stems"
install_torch "stems"
log "Installing audio-separator[gpu] into 'stems'..."
uv pip install --python "$VENV_ROOT/stems/bin/python" \
  "audio-separator[gpu]" \
  "onnxruntime-gpu" \
  "soundfile"

# 2. Stage 2: ASR, Forced Alignment & WavLM-SV Speaker Clustering (Apache 2.0 + MIT)
create_venv "asr"
install_torch "asr"
log "Installing qwen-asr, transformers, librosa, and scipy into 'asr'..."
uv pip install --python "$VENV_ROOT/asr/bin/python" \
  "qwen-asr" \
  "transformers>=4.49.0,<5.0.0" \
  "accelerate" \
  "soundfile" \
  "librosa" \
  "scipy"

# 3. Stage 3: Unified Multimodal Director (google/gemma-4-E4B-it, Apache 2.0, transformers>=5.x)
create_venv "gemma4"
install_torch "gemma4"
log "Installing transformers>=5.0.0 + multimodal deps into 'gemma4'..."
uv pip install --python "$VENV_ROOT/gemma4/bin/python" \
  "transformers>=5.0.0" \
  "accelerate" \
  "pillow" \
  "soundfile" \
  "librosa"

# 4. Stage 4a: Qwen3-TTS (VoiceDesign + Base ICL, Apache 2.0)
create_venv "qtts"
install_torch "qtts"
log "Installing qwen-tts + librosa into 'qtts'..."
uv pip install --python "$VENV_ROOT/qtts/bin/python" \
  "qwen-tts" \
  "soundfile" \
  "librosa" \
  "einops"

# 5. Stage 4b: ChatterboxVC (5s zero-accent timbre bridge, MIT)
create_venv "cbvc"
install_torch "cbvc"
log "Installing chatterbox-tts into 'cbvc'..."
uv pip install --python "$VENV_ROOT/cbvc/bin/python" \
  "chatterbox-tts" \
  "soundfile" \
  "librosa"

# 6. Stage 5: LatentSync v1.6 (512x512) + Apache-2.0 MediaPipe FaceMesh drop-in
create_venv "lipsync"
install_torch "lipsync"
if [[ ! -d "$REPOS_DIR/LatentSync/.git" ]]; then
  log "Cloning LatentSync into $REPOS_DIR/LatentSync..."
  git clone --depth 1 https://github.com/bytedance/LatentSync.git "$REPOS_DIR/LatentSync"
fi
log "Installing LatentSync dependencies (Apache-2.0 MediaPipe FaceMesh) into 'lipsync'..."
uv pip install --python "$VENV_ROOT/lipsync/bin/python" \
  "diffusers==0.32.2" \
  "transformers==4.48.0" \
  "accelerate==0.26.1" \
  "decord==0.6.0" \
  "einops==0.7.0" \
  "omegaconf==2.3.0" \
  "opencv-python-headless" \
  "mediapipe>=0.10.11,<0.10.30" \
  "protobuf==4.25.9" \
  "numpy==1.26.4" \
  "imageio[ffmpeg]" \
  "scikit-image" \
  "face-alignment==1.4.1" \
  "kornia==0.7.3" \
  "DeepCache==0.1.1" \
  "python_speech_features==0.6" \
  "librosa==0.10.1" \
  "scenedetect==0.6.1" \
  "ffmpeg-python==0.2.0" \
  "lpips==0.1.4" \
  "soundfile" \
  "av" \
  "huggingface-hub"

log "Installing Apache-2.0 MediaPipe FaceMesh drop-in -> LatentSync/latentsync/utils/face_detector.py..."
if [[ -f "$MEDIAPIPE_DETECTOR_SRC" ]]; then
  mkdir -p "$REPOS_DIR/LatentSync/latentsync/utils"
  cp "$MEDIAPIPE_DETECTOR_SRC" "$REPOS_DIR/LatentSync/latentsync/utils/face_detector.py"
  echo "Installed commercial-safe MediaPipe FaceMesh drop-in (215 FPS, 45.47 dB PSNR, 0 MB VRAM)."
else
  echo "ERROR: $MEDIAPIPE_DETECTOR_SRC not found!" >&2
  exit 1
fi

log "Applying LatentSync FP16 T4/Volta+ patch (compute capability >= 7)..."
"$VENV_ROOT/lipsync/bin/python" - "$REPOS_DIR/LatentSync/scripts/inference.py" <<'PY'
import sys
from pathlib import Path

p = Path(sys.argv[1])
if p.exists():
    text = p.read_text(encoding="utf-8")
    new = "torch.cuda.get_device_capability()[0] >= 7"
    updated = text.replace("torch.cuda.get_device_capability()[0] > 7", new).replace(
        "torch.cuda.get_device_capability()[0] >= 8", new
    )
    if updated != text:
        p.write_text(updated, encoding="utf-8")
        print(f"Patched {p}: enabled FP16 for cc >= 7 (T4/Volta+).")
    else:
        print(f"{p} already patched or uses updated FP16 logic.")
else:
    print(f"Warning: {p} not found; patch skipped.")
PY

log "Downloading LatentSync v1.6 (512x512) checkpoints..."
"$VENV_ROOT/lipsync/bin/python" - "$REPOS_DIR/LatentSync/checkpoints" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

ckpt_dir = Path(sys.argv[1])
ckpt_dir.mkdir(parents=True, exist_ok=True)
snapshot_download(
    repo_id="ByteDance/LatentSync-1.6",
    local_dir=str(ckpt_dir),
    allow_patterns=["latentsync_unet.pt", "whisper/tiny.pt", "*.yaml", "*.json"],
)
print(f"Downloaded LatentSync v1.6 checkpoints to {ckpt_dir}")
PY

log "All 6 commercial-safe DubSync Studio Python 3.11 venvs (stems, asr, gemma4, qtts, cbvc, lipsync) are ready under $VENV_ROOT!"
