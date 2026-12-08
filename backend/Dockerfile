FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    DUBSYNC_VENV_ROOT=/opt/dubsync/venvs \
    DUBSYNC_REPOS_DIR=/opt/dubsync/repos \
    DUBSYNC_MODELS_DIR=/opt/dubsync/models \
    DUBSYNC_DATA_DIR=/data/jobs \
    DUBSYNC_CACHE_DIR=/data/cache \
    TBDUB_REPO_DIR=/opt/dubsync/repos/TBDub \
    TBDUB_MODELS_DIR=/opt/dubsync/models/tbdub_student \
    TBDUB_CPU_OFFLOAD=auto

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    git \
    curl \
    libsndfile1 \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install uv for isolated Python 3.11 ML virtual environments (stems + tbdub)
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

WORKDIR /app

COPY pyproject.toml ./
COPY app ./app
COPY scripts ./scripts
COPY .env.example ./.env.example

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir .

RUN mkdir -p /data/jobs /data/cache /opt/dubsync/venvs /opt/dubsync/repos /opt/dubsync/models

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
