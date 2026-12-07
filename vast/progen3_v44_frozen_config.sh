# vast/progen3_v44_frozen_config.sh — tunables for 1x 80GB+ H100/H200 (or A100 fallback)
# ProGen3-3B v4.4 Frozen Multi-Layer Selection (8-layer greedy) + 5-Fold Fold-Local Export + Gen Eval.

VAST_NUM_GPUS="${VAST_NUM_GPUS:-1}"
VAST_MAX_DPH="${VAST_MAX_DPH:-3.60}"
VAST_MIN_RELIABILITY="0.97"
VAST_MIN_INET_DOWN="500"
VAST_MIN_GPU_RAM="${VAST_MIN_GPU_RAM:-75}"
VAST_MIN_CPU_RAM="${VAST_MIN_CPU_RAM:-150}"   # ~78 GB host RAM for 8-layer Stage-1 @ k_basis=72
VAST_GPU_NAME_FILTER="${VAST_GPU_NAME_FILTER:-H100}"
VAST_IMAGE="pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel"
VAST_DISK_GB="120"
VAST_LABEL="plm-progen3-v44-frozen"

VAST_DEADLINE_MIN="${VAST_DEADLINE_MIN:-420}"  # 7-hr cap (~2.5-3.2 hrs expected on 1x H100/H200)
VAST_SSH_WAIT_MIN="12"

PROJECT_DIR="/home/iodide/projects/pangram-bio"
V4_SPLIT_DIR="${V4_SPLIT_DIR:-${PROJECT_DIR}/round2/v4_split}"
LOCAL_OUT_ROOT="${LOCAL_OUT_ROOT:-${PROJECT_DIR}/round2/progen3_3b_v44_frozen}"
SSH_KEY="${HOME}/.ssh/id_ed25519"
REMOTE_ROOT="/root/plm_gen_progen3"
REMOTE_OUT_ROOT="${REMOTE_ROOT}/round2/progen3_3b_v44_frozen"

vastai_json() {
  local out
  out="$(vastai "$@" --raw 2>&1)" || true
  if ! printf '%s' "$out" | python3 -I -c '
import json, sys
raw = sys.stdin.read().strip()
if not raw: sys.exit(1)
try: d = json.loads(raw)
except Exception: sys.exit(1)
if isinstance(d, dict) and (d.get("error") or d.get("success") is False): sys.exit(1)
' 2>/dev/null; then
    echo "vastai error on: $*" >&2
    printf '%s\n' "$out" >&2
    return 1
  fi
  printf '%s' "$out"
}
