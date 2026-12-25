# LibreDub — Local Single-GPU Image (16 GB+ CUDA: RTX 3090 sm_86, RTX 4090 / L4 sm_89, RTX 5060 Ti / 5090 sm_120)
#
# Start the GPU worker (see AGENTS.md):
#   docker run --rm --gpus all -p 127.0.0.1:8080:8080 -v "$HOME/.cache/libredub/models:/models" \
#     ghcr.io/hectorrguez/libredub:latest
#
# Override target architectures for a single-GPU build (e.g. Blackwell only):
#   docker build --build-arg CUDA_ARCH=120 --build-arg TORCH_CUDA_ARCH_LIST=12.0 .

FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04

ARG CUDA_ARCH="86;89;120"
ARG TORCH_CUDA_ARCH_LIST="8.6;8.9;12.0"

# The NVIDIA toolkit mounts the NVENC library only when `video` is listed.
ENV DEBIAN_FRONTEND=noninteractive \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,video \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:/usr/local/cuda/bin:${PATH}" \
    TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}" \
    CUDA_HOME=/usr/local/cuda \
    LIBREDUB_MODELS_DIR=/models \
    LIBREDUB_WORKER_PORT=8080 \
    TORCHINDUCTOR_FX_GRAPH_CACHE=1 \
    TORCHINDUCTOR_AUTOGRAD_CACHE=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 python3.12-venv python3.12-dev \
    git ffmpeg libsndfile1 libgl1 libglib2.0-0 \
    build-essential cmake ninja-build curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && python3.12 -m venv /opt/venv \
    && ln -sf /opt/venv/bin/python /usr/local/bin/python \
    && ln -sf /opt/venv/bin/libredub /usr/local/bin/libredub \
    && pip install --upgrade pip setuptools wheel

# PyTorch 2.11 + CUDA 12.8 (supports Ampere sm_86, Ada sm_89, Hopper sm_90, Blackwell sm_120)
RUN pip install --index-url https://download.pytorch.org/whl/cu128 \
    torch==2.11.0 torchvision torchaudio

# Python runtime dependencies for Stages 1, 3, and 4 (including audio-separator, OpenVoice v2, and TBDub/DiffSynth)
RUN pip install \
    "audio-separator[gpu]>=0.30.0" \
    "onnxruntime-gpu" \
    "audioread>=3.0.1" \
    "torchao>=0.18.0" \
    "diffusers>=0.32.0" \
    "accelerate>=1.0.0" \
    "huggingface_hub>=0.28.0" \
    "hf_transfer" \
    "safetensors>=0.4.5" \
    "transformers>=4.48.0,<6.0.0" \
    "sentencepiece>=0.2.0" \
    "protobuf>=4.25.8,<6" \
    "modelscope>=1.20.0" \
    "einops>=0.8.0" \
    "opencv-python-headless>=4.10.0" \
    "scikit-image>=0.24.0" \
    "imageio>=2.35.0" \
    "imageio-ffmpeg>=0.5.0" \
    "ffmpeg-python>=0.2.0" \
    "ftfy>=6.2.0" \
    "regex>=2024.11.6" \
    "tqdm>=4.66.0" \
    "packaging" \
    "scipy>=1.14.0" \
    "soundfile>=0.12.1" \
    "librosa>=0.10.2" \
    "pydub>=0.25.1" \
    "Pillow>=10.4.0" \
    "httpx>=0.27.0" \
    "triton"

# TBDub V1.1 upstream (Apache 2.0)
RUN git clone --depth 1 https://github.com/TaoLiveAIGC/TBDub.git /opt/TBDub \
    && rm -rf /opt/TBDub/.git \
    && { pip install --no-deps -e /opt/TBDub || true; }

# SageAttention 2++ compiled for target CUDA architectures (TORCH_CUDA_ARCH_LIST)
RUN git clone --depth 1 https://github.com/thu-ml/SageAttention.git /tmp/SageAttention \
    && cd /tmp/SageAttention \
    && EXT_PARALLEL=1 NVCC_APPEND_FLAGS="--threads 1" MAX_JOBS=2 \
       pip install --no-build-isolation --no-deps . \
    && rm -rf /tmp/SageAttention

# 0xShug0/audio.cpp compiled for target CUDA architectures (Fish Audio Drama 3 GGUF engine, portable AVX2 CPU)
# Pin commit and explicitly disable ENGINE_ENABLE_NATIVE_CPU + AVX-512/AVX-VNNI so Zen 2/3 EPYC hosts never SIGILL.
ARG AUDIOCPP_COMMIT="d7d8dd26f5e9edd43098678ed2e7f88524ee58e5"
RUN mkdir -p /tmp/audio.cpp \
    && git -C /tmp/audio.cpp init \
    && git -C /tmp/audio.cpp remote add origin https://github.com/0xShug0/audio.cpp.git \
    && git -C /tmp/audio.cpp fetch --depth 1 origin "${AUDIOCPP_COMMIT}" \
    && git -C /tmp/audio.cpp checkout FETCH_HEAD \
    && cmake -S /tmp/audio.cpp -B /tmp/audio.cpp/build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DENGINE_ENABLE_CUDA=ON \
        -DENGINE_ENABLE_NATIVE_CPU=OFF \
        -DENGINE_ENABLE_CPU_ALL_VARIANTS=OFF \
        -DGGML_CUDA=ON \
        -DGGML_NATIVE=OFF \
        -DGGML_AVX2=ON \
        -DGGML_AVX512=OFF \
        -DGGML_AVX512_VBMI=OFF \
        -DGGML_AVX512_VNNI=OFF \
        -DGGML_AVX512_BF16=OFF \
        -DGGML_AVX_VNNI=OFF \
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
        -DAUDIOCPP_BUILD_SERVER=ON \
    && cmake --build /tmp/audio.cpp/build --target audiocpp_server -j4 \
    && install -m 0755 /tmp/audio.cpp/build/bin/audiocpp_server /usr/local/bin/audiocpp_server \
    && objdump -d \
        /tmp/audio.cpp/build/ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/ggml-cpu.c.o \
        /tmp/audio.cpp/build/ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/arch/x86/quants.c.o \
        /tmp/audio.cpp/build/CMakeFiles/audiocpp_server.dir/app/server/main.cpp.o \
        > /tmp/audio.cpp/cpu.asm \
    && ! grep -qE '\bzmm[0-9]|vpdpbusd' /tmp/audio.cpp/cpu.asm \
    && rm -rf /tmp/audio.cpp

WORKDIR /app
COPY pyproject.toml LICENSE README.md /app/
COPY libredub/ /app/libredub/
RUN pip install --no-deps -e /app

EXPOSE 8080
CMD ["/opt/venv/bin/python", "-m", "libredub.gpu.server", "--host", "0.0.0.0", "--allow-insecure-no-auth"]
