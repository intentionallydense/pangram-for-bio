# vast/wetlab_llm_v44_config.sh — tunables for 1x 80GB H100 (or A100 fallback)
# Inference-only ProteinLens v4.4 5-Way SOTA eval on 5,718 Anthropic + Proteinbase sequences.

VAST_NUM_GPUS="${VAST_NUM_GPUS:-1}"
VAST_MAX_DPH="${VAST_MAX_DPH:-3.20}"
VAST_MIN_RELIABILITY="0.97"
VAST_MIN_INET_DOWN="500"
VAST_MIN_GPU_RAM="${VAST_MIN_GPU_RAM:-75}"
VAST_MIN_CPU_RAM="${VAST_MIN_CPU_RAM:-48}"
VAST_GPU_NAME_FILTER="${VAST_GPU_NAME_FILTER:-H100}"
VAST_IMAGE="pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel"
VAST_DISK_GB="100"
VAST_LABEL="plm-wetlab-llm-v44"

VAST_DEADLINE_MIN="${VAST_DEADLINE_MIN:-90}"  # 90-min hard cap (~15 min expected on 1x H100)
VAST_SSH_WAIT_MIN="12"

PROJECT_DIR="/home/iodide/projects/pangram-bio"
LOCAL_WORK_DIR="${LOCAL_WORK_DIR:-${PROJECT_DIR}/round2/eval_wetlab_llm_v44}"
LOCAL_NAT_NPZ="${PROJECT_DIR}/round2/lockbox_v44_unseen_gen/nat_inrange_sota_5fold.npz"
SSH_KEY="${HOME}/.ssh/id_ed25519"
REMOTE_ROOT="/root/plm_wetlab"
REMOTE_WORK_DIR="${REMOTE_ROOT}/round2/eval_wetlab_llm_v44"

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
