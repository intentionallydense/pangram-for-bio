# vast/lockbox_v44_unseen_config.sh — tunables for 1x 80GB H100 (or A100 fallback)
# Option-1 Frontier Unseen-Generator Lockbox (8 unseen generators + dual RAW/CLEAN 5-Way SOTA eval).

VAST_NUM_GPUS="${VAST_NUM_GPUS:-1}"
VAST_MAX_DPH="${VAST_MAX_DPH:-3.20}"
VAST_MIN_RELIABILITY="0.97"
VAST_MIN_INET_DOWN="500"
VAST_MIN_GPU_RAM="${VAST_MIN_GPU_RAM:-75}"
VAST_MIN_CPU_RAM="${VAST_MIN_CPU_RAM:-64}"
VAST_GPU_NAME_FILTER="${VAST_GPU_NAME_FILTER:-H100}"
VAST_IMAGE="pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel"
VAST_DISK_GB="150"
VAST_LABEL="plm-lockbox-v44-unseen"

VAST_DEADLINE_MIN="${VAST_DEADLINE_MIN:-360}"  # 6-hr hard cap (~1.5-2.5 hrs expected on 1x H100)
VAST_SSH_WAIT_MIN="12"

LOCKBOX_TARGET_N="${LOCKBOX_TARGET_N:-300}"
LOCKBOX_CELLS="${LOCKBOX_CELLS:-all}"

PROJECT_DIR="/home/iodide/projects/pangram-bio"
V4_SPLIT_DIR="${V4_SPLIT_DIR:-${PROJECT_DIR}/round2/v4_split}"
LOCAL_REGIMES_DIR="${LOCAL_REGIMES_DIR:-${PROJECT_DIR}/round2/lockbox_v44_regimes}"
LOCAL_UNSEEN_DIR="${LOCAL_UNSEEN_DIR:-${PROJECT_DIR}/round2/lockbox_v44_unseen_gen}"
SSH_KEY="${HOME}/.ssh/id_ed25519"
REMOTE_ROOT="/root/plm_unseen"
REMOTE_REGIMES_DIR="${REMOTE_ROOT}/round2/lockbox_v44_regimes"
REMOTE_UNSEEN_DIR="${REMOTE_ROOT}/round2/lockbox_v44_unseen_gen"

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
