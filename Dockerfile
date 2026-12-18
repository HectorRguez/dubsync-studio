# DubSync Studio — Single-GPU Reproducible Worker Image (24–32 GB+ NVIDIA GPUs)
#
# Stack ("fast" setup only):
#   - Stage 1: 3-pass RoFormer + Resemble-Enhance denoiser (50 ms +6 dB SNR gate) +
#              25 fps GPU RetinaFace-R34 + OC-SORT + Light-ASD
#   - Stage 3: OpenVoice v2 (MIT) + native C++/CUDA 0xShug0/audio.cpp (audiocpp_server, fish_drama3)
#              running Jmica/Drama-3-GGUF V2 (Q4_K experts + FP32 routers + BF16 embed/head)
#   - Stage 5: TBDub V1.1 Teacher (8-step, Scheduled 3->2->1 CFG = 17 NFEs) +
#              chunked Wan2.2_VAE decode + INT8 W8A8 (torchao 0.18) + SageAttention 2++
#
# Build examples:
#   # RTX 5090 (32 GB) / RTX PRO 6000 (96 GB) — Blackwell sm_120 (default)
#   docker build -t dubsync-studio:sm120 .
#
#   # RTX 4090 (24 GB) / L40S (48 GB) — Ada sm_89
#   docker build --build-arg CUDA_ARCH=89 --build-arg TORCH_CUDA_ARCH_LIST=8.9 -t dubsync-studio:sm89 .
#
#   # RTX 3090 (24 GB) / A10G (24 GB) — Ampere sm_86
#   docker build --build-arg CUDA_ARCH=86 --build-arg TORCH_CUDA_ARCH_LIST=8.6 -t dubsync-studio:sm86 .
#
# Run example (local Docker / RunPod with persistent /models volume):
#   docker run --gpus all --rm -it \
#     -v dubsync_models:/models \
#     -v "$(pwd)/outputs:/app/outputs" \
#     -e GOOGLE_CLOUD_PROJECT=your-gcp-project \
#     dubsync-studio:sm120

FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04

ARG CUDA_ARCH=120
ARG TORCH_CUDA_ARCH_LIST=12.0
ARG BUILD_JOBS=8

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    CC=gcc \
    CXX=g++ \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    TORCHINDUCTOR_CACHE_DIR=/models/inductor_cache_sm${CUDA_ARCH}_pt211 \
    TORCHINDUCTOR_FX_GRAPH_CACHE=1 \
    OMP_NUM_THREADS=8 \
    DUBSYNC_MODELS_DIR=/models \
    AUDIOCPP_SERVER_BIN=/opt/audio.cpp/build/bin/audiocpp_server \
    PYTHONPATH=/app/backend:/app/deploy:/opt/TBDub

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 \
        python3.12-dev \
        python3.12-venv \
        python3-pip \
        git \
        curl \
        ffmpeg \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        libsndfile1 \
        build-essential \
        cmake \
        ninja-build \
    && ln -sf /usr/bin/python3.12 /usr/local/bin/python \
    && ln -sf /usr/bin/python3.12 /usr/local/bin/python3 \
    && rm -rf /var/lib/apt/lists/*

# Isolated virtual environment so system Python packages stay untouched
RUN python3.12 -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

# Layer 1: PyTorch 2.11+cu128 + torchao 0.18 + Stage 1/3/5 core Python dependencies
RUN pip install --no-cache-dir --upgrade pip wheel setuptools uv && \
    pip install --no-cache-dir \
        torch==2.11.0 \
        torchvision==0.26.0 \
        torchaudio==2.11.0 \
        --extra-index-url https://download.pytorch.org/whl/cu128 && \
    pip install --no-cache-dir \
        torchao==0.18.0 \
        diffusers==0.36.0 \
        "transformers>=4.50.0,<6.0.0" \
        safetensors==0.7.0 \
        sentencepiece==0.2.1 \
        "protobuf>=4.25.8,<5" \
        modelscope==1.34.0 \
        "huggingface_hub>=0.30.0" \
        hf_transfer \
        einops==0.8.2 \
        "numpy>=1.26.4,<2.3" \
        scipy==1.15.3 \
        "pillow>=11.0.0" \
        "tqdm>=4.67.0" \
        imageio==2.37.2 \
        imageio-ffmpeg==0.6.0 \
        ffmpeg-python==0.2.0 \
        opencv-python-headless==4.10.0.84 \
        scikit-image==0.25.2 \
        ftfy==6.3.1 \
        "regex>=2024.11.6" \
        soundfile \
        librosa \
        audioread \
        pydub \
        "audio-separator[gpu]" \
        onnxruntime-gpu \
        ninja \
        packaging

# Layer 2: TBDub V1.1 + SageAttention 2++ compiled for target CUDA_ARCH (works on CPU builders)
RUN git clone --depth 1 https://github.com/TaoLiveAIGC/TBDub.git /opt/TBDub && \
    git clone --depth 1 https://github.com/thu-ml/SageAttention.git /opt/SageAttention && \
    cd /opt/SageAttention && \
    TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}" \
    EXT_PARALLEL=4 \
    NVCC_APPEND_FLAGS="--threads 4" \
    MAX_JOBS="${BUILD_JOBS}" \
    pip install --no-cache-dir --no-build-isolation --no-deps . && \
    python -c "import torch, torchao, sageattention, onnxruntime; from diffsynth.pipelines.tbdub import TBDubPipeline; print('Core GPU stack OK:', torch.__version__, torchao.__version__)"

# Layer 3: Native C++/CUDA 0xShug0/audio.cpp (audiocpp_server, fish_drama3 only — zero vLLM bloat)
RUN git clone --depth 1 https://github.com/0xShug0/audio.cpp.git /opt/audio.cpp && \
    cd /opt/audio.cpp && \
    git -c submodule.external/audio.cpp-server-frontends.url=https://github.com/0xShug0/audio.cpp-server-frontends.git \
        submodule update --init --recursive --depth 1 || true && \
    LIBRARY_PATH=/usr/local/cuda/lib64/stubs:${LIBRARY_PATH:-} \
    bash scripts/build_linux.sh \
        --build-dir /opt/audio.cpp/build \
        --build-type Release \
        --backend cuda \
        --cuda-arch "${CUDA_ARCH}" \
        --native-cpu OFF \
        --model-set custom \
        --models fish_drama3 \
        --target audiocpp_server \
        -j "${BUILD_JOBS}" && \
    test -x /opt/audio.cpp/build/bin/audiocpp_server

WORKDIR /app
COPY backend/ /app/backend/
COPY deploy/ /app/deploy/
COPY scripts/ /app/scripts/

RUN pip install --no-cache-dir --no-deps -e /app/backend && \
    pip install --no-cache-dir fastapi "uvicorn[standard]" pydantic pydantic-settings python-multipart httpx runpod && \
    chmod +x /app/scripts/init.sh

VOLUME ["/models", "/app/outputs"]
EXPOSE 8000 8012 8080

# Default: Production RunPod Serverless RTX 5090 scale-to-zero handler.
# Dev (Vast.ai RTX 5090 / local Docker): set DUBSYNC_WORKER_MODE=http (serves /rpc on :8080).
CMD ["python", "/app/deploy/gpu_worker.py"]
