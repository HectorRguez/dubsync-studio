# DubSync Studio — Single-GPU RTX 5090 (32 GB Blackwell sm_120) Worker Image
#
# Supports both RunPod Serverless (default) and direct HTTP (Vast.ai / local Docker):
#   docker build -t ghcr.io/hectorrguez/dubsync-studio:sm120 .
#   docker run --gpus all -p 8080:8080 -v dubsync_models:/models \
#     -e DUBSYNC_WORKER_MODE=http -e DUBSYNC_WORKER_TOKEN=secret \
#     ghcr.io/hectorrguez/dubsync-studio:sm120

FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:/usr/local/cuda/bin:${PATH}" \
    TORCH_CUDA_ARCH_LIST="12.0" \
    CUDA_HOME=/usr/local/cuda \
    DUBSYNC_WORKER_MODE=runpod \
    DUBSYNC_WORKER_PORT=8080 \
    AUDIOCPP_SERVER_BIN=/opt/audio.cpp/build/bin/audiocpp_server \
    TORCHINDUCTOR_FX_GRAPH_CACHE=1 \
    TORCHINDUCTOR_AUTOGRAD_CACHE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 python3.12-venv python3.12-dev python3-pip \
    git git-lfs ffmpeg libsndfile1 libsox-dev libgl1 libglib2.0-0 \
    build-essential cmake ninja-build curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && python3.12 -m venv /opt/venv \
    && ln -sf /opt/venv/bin/python /usr/local/bin/python \
    && pip install --upgrade pip setuptools wheel

# PyTorch 2.11 + CUDA 12.8 (sm_120 Blackwell)
RUN pip install --index-url https://download.pytorch.org/whl/cu128 \
    torch==2.11.0 torchvision torchaudio

# Python runtime dependencies for Stages 1, 3, and 5
RUN pip install \
    "audio-separator[gpu]>=0.30.0" \
    "torchao>=0.18.0" \
    "runpod>=1.7.0" \
    "huggingface_hub>=0.28.0" \
    "safetensors>=0.4.5" \
    "transformers>=4.48.0" \
    "einops>=0.8.0" \
    "opencv-python-headless>=4.10.0" \
    "scipy>=1.14.0" \
    "soundfile>=0.12.1" \
    "librosa>=0.10.2" \
    "pydub>=0.25.1" \
    "Pillow>=10.4.0" \
    "httpx>=0.27.0" \
    "google-auth>=2.35.0" \
    "requests>=2.32.0" \
    "triton"

# TBDub V1.1 upstream (Apache 2.0)
RUN git clone --depth 1 https://github.com/TaoLiveAIGC/TBDub.git /opt/TBDub \
    && pip install --no-deps -e /opt/TBDub || true

# SageAttention 2++ compiled for Blackwell sm_120
RUN git clone --depth 1 https://github.com/thu-ml/SageAttention.git /opt/SageAttention \
    && cd /opt/SageAttention \
    && EXT_PARALLEL=4 NVCC_APPEND_FLAGS="--threads 4" MAX_JOBS=8 \
       pip install --no-build-isolation --no-deps .

# 0xShug0/audio.cpp compiled for Blackwell sm_120 (Fish Audio Drama 3 GGUF engine)
RUN git clone --depth 1 https://github.com/0xShug0/audio.cpp.git /opt/audio.cpp \
    && cmake -S /opt/audio.cpp -B /opt/audio.cpp/build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES=120 \
        -DAUDIOCPP_BUILD_SERVER=ON \
    && cmake --build /opt/audio.cpp/build --target audiocpp_server -j8 \
    && test -x /opt/audio.cpp/build/bin/audiocpp_server

WORKDIR /app
COPY pyproject.toml LICENSE README.md /app/
COPY dubsync/ /app/dubsync/
RUN pip install --no-deps -e /app

EXPOSE 8080
CMD ["/opt/venv/bin/python", "-m", "dubsync.gpu.server"]
