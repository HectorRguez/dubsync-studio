#!/usr/bin/env bash
# Launch an on-demand Vast.ai RTX 5090 (32 GB) dev instance (~$0.50/hr) running the HTTP worker.
#
# Usage:
#   ./scripts/deploy_vast.sh [--image ghcr.io/hectorrguez/dubsync-studio:sm120] [--max-dph 0.75]
set -euo pipefail

IMAGE="${DUBSYNC_IMAGE:-ghcr.io/hectorrguez/dubsync-studio:sm120}"
MAX_DPH="0.75"
DISK_GB="110"
TOKEN="${DUBSYNC_WORKER_TOKEN:-$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --image) IMAGE="$2"; shift 2 ;;
    --max-dph) MAX_DPH="$2"; shift 2 ;;
    --disk) DISK_GB="$2"; shift 2 ;;
    --token) TOKEN="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,6p' "$0"
      exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

VAST_BIN="$(command -v vastai || true)"
if [[ -z "${VAST_BIN}" ]]; then
  echo "Error: vastai CLI not found. Install with: pip install '.[cli]'" >&2
  exit 1
fi

echo "==> Searching Vast.ai for 1x RTX 5090 (<= \$${MAX_DPH}/hr, >= ${DISK_GB} GB disk, non-CN)..."
OFFER_JSON="$("${VAST_BIN}" search offers \
  "gpu_name=RTX_5090 num_gpus=1 rentable=true verified=true disk_space>=${DISK_GB} dph<=${MAX_DPH} reliability>=0.97 inet_down>=250 geolocation!=CN" \
  -o 'dph+' --raw)"

OFFER_ID="$(python3 -c '
import json, sys
offers = json.loads(sys.stdin.read())
if not offers:
    sys.exit(1)
o = offers[0]
print(o["id"])
print(f"Selected offer {o[\"id\"]}: {o.get(\"gpu_name\")} ${o.get(\"dph_total\",0):.3f}/hr ({o.get(\"geolocation\")})", file=sys.stderr)
' <<<"${OFFER_JSON}")"

if [[ -z "${OFFER_ID}" ]]; then
  echo "No matching Vast.ai RTX 5090 offers found under \$${MAX_DPH}/hr." >&2
  exit 1
fi

CREATE_JSON="$("${VAST_BIN}" create instance "${OFFER_ID}" \
  --image "${IMAGE}" \
  --disk "${DISK_GB}" \
  --ssh --direct \
  --env "-e DUBSYNC_WORKER_MODE=http -e DUBSYNC_WORKER_HOST=127.0.0.1 -e DUBSYNC_WORKER_PORT=8080 -e DUBSYNC_WORKER_TOKEN=${TOKEN} -e DUBSYNC_MODELS_DIR=/workspace/models" \
  --onstart-cmd "/opt/venv/bin/python -m dubsync.gpu.server --mode http --host 127.0.0.1 --port 8080" \
  --raw)"

INST_ID="$(python3 -c 'import json,sys; d=json.loads(sys.stdin.read()); print(d.get("new_contract") or d.get("id") or "")' <<<"${CREATE_JSON}")"

cat <<EOF

Vast.ai RTX 5090 dev instance started:
  Instance ID: ${INST_ID}

1. Wait ~60s for boot, then check SSH port with:
   vastai ssh-url ${INST_ID}
2. Forward port 8080 locally:
   ssh -N -L 8080:127.0.0.1:8080 -p <ssh-port> root@<ssh-host>
3. Run DubSync (auto-destroys the instance on exit):
   export GOOGLE_CLOUD_PROJECT=<your-gcp-project>
   export DUBSYNC_WORKER_URL=http://127.0.0.1:8080
   export DUBSYNC_WORKER_TOKEN=${TOKEN}
   dubsync clip.mp4 --src en --tgt es --destroy-vast ${INST_ID}
EOF
