#!/usr/bin/env bash
# Deploy DubSync Studio to RunPod Serverless RTX 5090 (scale-to-zero, $0 idle).
#
# Usage:
#   ./scripts/deploy_runpod.sh --network-volume-id <vol-id> [--image ghcr.io/hectorrguez/dubsync-studio:sm120]
set -euo pipefail

IMAGE="${DUBSYNC_IMAGE:-ghcr.io/hectorrguez/dubsync-studio:sm120}"
NAME="dubsync-rtx5090"
WORKERS_MAX="2"
IDLE_TIMEOUT="60"
VOLUME_ID=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --image) IMAGE="$2"; shift 2 ;;
    --name) NAME="$2"; shift 2 ;;
    --workers-max) WORKERS_MAX="$2"; shift 2 ;;
    --idle-timeout) IDLE_TIMEOUT="$2"; shift 2 ;;
    --network-volume-id) VOLUME_ID="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,6p' "$0"
      exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "${VOLUME_ID}" ]]; then
  echo "Error: --network-volume-id is required (>=60 GB RunPod Network Volume for weights + Inductor cache, mounted at /runpod-volume)." >&2
  exit 2
fi

if ! command -v runpodctl >/dev/null 2>&1; then
  echo "Error: runpodctl not found. Install from https://docs.runpod.io/cli/install-runpodctl" >&2
  exit 1
fi

echo "==> Creating RunPod Serverless template (${NAME}-tpl) with ${IMAGE}..."
TPL_JSON="$(runpodctl template create \
  --name "${NAME}-tpl" \
  --image "${IMAGE}" \
  --serverless \
  --container-disk-in-gb 30 \
  --env "DUBSYNC_WORKER_MODE=runpod" \
  --env "DUBSYNC_MODELS_DIR=/runpod-volume/models" \
  --env "TORCHINDUCTOR_FX_GRAPH_CACHE=1" \
  --env "TORCHINDUCTOR_AUTOGRAD_CACHE=1" \
  -o json)"

TPL_ID="$(python3 -c 'import json,sys; d=json.loads(sys.stdin.read()); print(d.get("id") or d.get("templateId") or "")' <<<"${TPL_JSON}")"
if [[ -z "${TPL_ID}" ]]; then
  echo "Failed to parse template ID from: ${TPL_JSON}" >&2
  exit 1
fi

echo "==> Creating scale-to-zero RTX 5090 Serverless endpoint (${NAME})..."
EP_JSON="$(runpodctl serverless create \
  --name "${NAME}" \
  --template-id "${TPL_ID}" \
  --gpu-id "NVIDIA GeForce RTX 5090" \
  --workers-min 0 \
  --workers-max "${WORKERS_MAX}" \
  --idle-timeout "${IDLE_TIMEOUT}" \
  --network-volume-id "${VOLUME_ID}" \
  -o json)"

EP_ID="$(python3 -c 'import json,sys; d=json.loads(sys.stdin.read()); print(d.get("id") or d.get("endpointId") or "")' <<<"${EP_JSON}")"

cat <<EOF

RunPod Serverless RTX 5090 endpoint ready:
  Template ID: ${TPL_ID}
  Endpoint ID: ${EP_ID}

Next:
  export GOOGLE_CLOUD_PROJECT=<your-gcp-project>
  export RUNPOD_ENDPOINT_ID=${EP_ID}
  export RUNPOD_API_KEY=<your-runpod-api-key>
  dubsync clip.mp4 --src en --tgt es
EOF
