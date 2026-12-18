#!/usr/bin/env bash
# DubSync Studio — Development Vast.ai RTX 5090 Launcher (~$0.47-$0.55/hr on-demand)
#
# Launches a cheap verified RTX 5090 (32 GB, CUDA >= 12.8) dev instance on Vast.ai running
# `deploy/gpu_worker.py --serve-http --port 8080` so you can iterate cheaply before pushing to
# production RunPod Serverless.
#
# Usage:
#   ./scripts/deploy_vast_5090.sh --image <registry>/dubsync-studio:sm120
#   ./scripts/deploy_vast_5090.sh --image <registry>/dubsync-studio:sm120 --max-dph 0.55 --disk 100
#   ./scripts/deploy_vast_5090.sh --dry-run

set -euo pipefail

VAST_BIN="${VAST_BIN:-$(command -v vastai || echo /home/hector/hector-mini/dubsync-studio/backend/.venv/bin/vastai)}"
IMAGE=""
DISK_GB=100
MAX_DPH="0.60"
MIN_RAM_GB=30
MIN_DOWN_MBPS=300
DRY_RUN=0
WORKER_TOKEN="${DUBSYNC_WORKER_TOKEN:-$(python3 -c 'import secrets; print(secrets.token_hex(16))')}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --image) IMAGE="$2"; shift 2 ;;
    --disk) DISK_GB="$2"; shift 2 ;;
    --max-dph) MAX_DPH="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

QUERY="gpu_name=RTX_5090 num_gpus=1 verified=true rentable=true cuda_vers>=12.8 cpu_ram>=${MIN_RAM_GB} disk_space>=${DISK_GB} inet_down>=${MIN_DOWN_MBPS} reliability>=0.97 dph_total<=${MAX_DPH}"
echo "[vast-dev] Searching cheapest verified RTX 5090 offers (${QUERY})..."
OFFER_JSON="$("${VAST_BIN}" search offers "${QUERY}" -o 'dph+' --raw)"
OFFER_LINE="$(python3 -c '
import json, sys
rows = json.loads(sys.stdin.read())
if not rows:
    sys.exit(1)
o = rows[0]
dph = float(o.get("dph_total") or 0.0)
down = float(o.get("inet_down") or 0.0)
oid = o["id"]
loc = o.get("geolocation", "?")
print(f"{oid} {dph:.3f} {loc} {down:.0f}Mbps")
' <<<"${OFFER_JSON}")" || {
  echo "[vast-dev] No verified RTX 5090 offers found under \$${MAX_DPH}/hr. Try raising --max-dph." >&2
  exit 1
}

OFFER_ID="$(awk '{print $1}' <<<"${OFFER_LINE}")"
OFFER_DPH="$(awk '{print $2}' <<<"${OFFER_LINE}")"
echo "[vast-dev] Selected offer ${OFFER_ID} (\$${OFFER_DPH}/hr — ${OFFER_LINE})"

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[vast-dev] --dry-run set; not creating instance."
  exit 0
fi

if [[ -z "${IMAGE}" ]]; then
  echo "Error: --image <registry>/dubsync-studio:sm120 is required (or pass --dry-run)." >&2
  exit 1
fi

echo "[vast-dev] Creating Vast.ai RTX 5090 dev instance..."
CREATE_OUT="$("${VAST_BIN}" create instance "${OFFER_ID}" \
  --image "${IMAGE}" \
  --disk "${DISK_GB}" \
  --ssh --direct \
  --env "-p 8080:8080 -e DUBSYNC_WORKER_MODE=http -e DUBSYNC_MODELS_DIR=/workspace/models -e DUBSYNC_GPU_HOURLY_USD=${OFFER_DPH} -e DUBSYNC_WORKER_TOKEN=${WORKER_TOKEN}" \
  --onstart-cmd "python /app/deploy/gpu_worker.py --serve-http --port 8080" \
  --raw)"
echo "${CREATE_OUT}"
INST_ID="$(python3 -c 'import json,sys; d=json.loads(sys.stdin.read()); print(d.get("new_contract",""))' <<<"${CREATE_OUT}")"

cat <<EOF

[vast-dev] Instance ${INST_ID} requested (\$${OFFER_DPH}/hr)!
  1. Check boot & SSH port:   vastai show instances
  2. Open SSH tunnel:         ssh -L 8080:127.0.0.1:8080 -p <ssh_port> root@<ssh_host>
  3. Run DubSync CLI against it (and auto-stop when finished!):
       DUBSYNC_WORKER_URL=http://127.0.0.1:8080 \\
       DUBSYNC_WORKER_TOKEN=${WORKER_TOKEN} \\
       GOOGLE_CLOUD_PROJECT=<your-gcp-project> \\
       backend/.venv/bin/python deploy/run_dubsync.py \\
         --input /path/to/clip.mp4 --src es --tgt en --accent "American (Natural US)" --multi --stop-vast ${INST_ID}
  4. Always destroy when done: vastai destroy instance ${INST_ID}
EOF
