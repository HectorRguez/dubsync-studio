#!/usr/bin/env bash
# DubSync Studio — Production RunPod Serverless RTX 5090 (32 GB, Scale-to-Zero) Deployment Helper
#
# Creates a true scale-to-zero RunPod Serverless endpoint on NVIDIA GeForce RTX 5090
# (workers-min=0, workers-max=1, idle-timeout=60s, flash-boot=true — $0 idle GPU spend).
#
# Usage:
#   # 1. Build & push the sm_120 RTX 5090 Docker image:
#   docker build --build-arg CUDA_ARCH=120 --build-arg TORCH_CUDA_ARCH_LIST=12.0 -t <registry>/dubsync-studio:sm120 .
#   docker push <registry>/dubsync-studio:sm120
#
#   # 2. Deploy production scale-to-zero RunPod Serverless RTX 5090 endpoint:
#   ./scripts/deploy_runpod_5090.sh --image <registry>/dubsync-studio:sm120 --name dubsync-rtx5090

set -euo pipefail

IMAGE=""
NAME="dubsync-rtx5090"
GPU_ID="NVIDIA GeForce RTX 5090"
NETWORK_VOLUME_ID=""
CONTAINER_DISK_GB=50
IDLE_TIMEOUT_S=60
MAX_WORKERS=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --image) IMAGE="$2"; shift 2 ;;
    --name) NAME="$2"; shift 2 ;;
    --gpu-id) GPU_ID="$2"; shift 2 ;;
    --network-volume-id) NETWORK_VOLUME_ID="$2"; shift 2 ;;
    --idle-timeout) IDLE_TIMEOUT_S="$2"; shift 2 ;;
    --max-workers) MAX_WORKERS="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,15p' "$0"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "${IMAGE}" ]]; then
  echo "Error: --image <registry>/dubsync-studio:sm120 is required." >&2
  exit 1
fi

export RUNPOD_NO_UPDATE_CHECK=1

echo "[runpod-prod] Creating scale-to-zero RunPod Serverless template for ${IMAGE}..."
TPL_JSON="$(runpodctl template create \
  --name "${NAME}-tpl" \
  --image "${IMAGE}" \
  --container-disk-in-gb "${CONTAINER_DISK_GB}" \
  --is-serverless \
  --env DUBSYNC_WORKER_MODE=serverless \
  --env DUBSYNC_GPU_HOURLY_USD=0.69)"
TPL_ID="$(python3 -c 'import json,sys; d=json.loads(sys.stdin.read()); print(d.get("id",""))' <<<"${TPL_JSON}")"
echo "[runpod-prod] Created template: ${TPL_ID}"

EXTRA_ARGS=()
if [[ -n "${NETWORK_VOLUME_ID}" ]]; then
  EXTRA_ARGS+=(--network-volume-id "${NETWORK_VOLUME_ID}")
fi

echo "[runpod-prod] Creating scale-to-zero RunPod Serverless RTX 5090 endpoint (${NAME})..."
EP_JSON="$(runpodctl serverless create \
  --name "${NAME}" \
  --template-id "${TPL_ID}" \
  --gpu-id "${GPU_ID}" \
  --gpu-count 1 \
  --workers-min 0 \
  --workers-max "${MAX_WORKERS}" \
  --idle-timeout "${IDLE_TIMEOUT_S}" \
  --execution-timeout 1800 \
  --flash-boot \
  "${EXTRA_ARGS[@]}")"
echo "${EP_JSON}"
EP_ID="$(python3 -c 'import json,sys; d=json.loads(sys.stdin.read()); print(d.get("id",""))' <<<"${EP_JSON}")"
echo ""
echo "[runpod-prod] Deployed! Add to backend/.env (0 active workers when idle):"
echo "  RUNPOD_ENDPOINT_ID=${EP_ID}"
