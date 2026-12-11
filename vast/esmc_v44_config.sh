# vast/esmc_v44_config.sh — tunables for ESMC-600M (`biohub/ESMC-600M`) v4.4 Frozen + LoRA runner.
# Defaults to Fold-0 pilot running BOTH Frozen Multi-Layer (greedy + strict fold-local pc64__logit2)
# and All-Layer (`L1..36`) Attention-Only rsLoRA (`r=8`) on 1x 80GB H100/H200 (~2-3 hrs, ~$6-$9).
#
# Mode & expansion overrides (via env vars):
#   ESMC_MODE=both|frozen|lora        (default: both)
#   ESMC_FOLDS=0                      (shared default; override per-arm via ESMC_FROZEN_FOLDS / ESMC_LORA_FOLDS)
#   ESMC_GEN_PROTOCOLS=""             (shared default; override per-arm via ESMC_FROZEN_GEN_PROTOCOLS / ESMC_LORA_GEN_PROTOCOLS)
#   ESMC_FIXED_LAYERS=""              (e.g. "6,35,36" to skip Stage-1 greedy when scaling to Folds 1..4)
#   ESMC_LORA_RANKS="8"               (e.g. "4,8,16,32" for rank sweep)
#   ESMC_FROZEN_MAX_PARALLEL_FOLDS=0  (0 = auto RAM-safe limit across GPUs)

VAST_NUM_GPUS="${VAST_NUM_GPUS:-1}"
VAST_MAX_DPH="${VAST_MAX_DPH:-3.60}"
VAST_MIN_RELIABILITY="0.97"
VAST_MIN_INET_DOWN="500"
VAST_MIN_GPU_RAM="${VAST_MIN_GPU_RAM:-75}"
VAST_MIN_CPU_RAM="${VAST_MIN_CPU_RAM:-180}"
VAST_MIN_AVAIL_RAM_GIB="${VAST_MIN_AVAIL_RAM_GIB:-140}"
VAST_MIN_AVAIL_RAM_GIB_STAGE2="${VAST_MIN_AVAIL_RAM_GIB_STAGE2:-95}"
VAST_GPU_NAME_FILTER="${VAST_GPU_NAME_FILTER:-H100}"
VAST_IMAGE="pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel"
VAST_DISK_GB="120"
VAST_LABEL="plm-esmc-v44"

VAST_DEADLINE_MIN="${VAST_DEADLINE_MIN:-480}"  # 8-hr hard dead-man cap
VAST_SSH_WAIT_MIN="12"

ESMC_MODEL_ID="${ESMC_MODEL_ID:-biohub/ESMC-600M}"
ESMC_MODE="${ESMC_MODE:-both}"
ESMC_FOLDS="${ESMC_FOLDS:-0}"
ESMC_GEN_PROTOCOLS="${ESMC_GEN_PROTOCOLS:-}"
ESMC_FROZEN_FOLDS="${ESMC_FROZEN_FOLDS:-${ESMC_FOLDS}}"
ESMC_FROZEN_GEN_PROTOCOLS="${ESMC_FROZEN_GEN_PROTOCOLS:-${ESMC_GEN_PROTOCOLS}}"
ESMC_FROZEN_MAX_PARALLEL_FOLDS="${ESMC_FROZEN_MAX_PARALLEL_FOLDS:-0}"
ESMC_LORA_FOLDS="${ESMC_LORA_FOLDS:-${ESMC_FOLDS}}"
ESMC_LORA_GEN_PROTOCOLS="${ESMC_LORA_GEN_PROTOCOLS:-${ESMC_GEN_PROTOCOLS}}"
ESMC_FIXED_LAYERS="${ESMC_FIXED_LAYERS:-}"
ESMC_LORA_RANKS="${ESMC_LORA_RANKS:-8}"
ESMC_EXTRACT_BS="${ESMC_EXTRACT_BS:-128}"
ESMC_LORA_MICRO_BS="${ESMC_LORA_MICRO_BS:-16}"
ESMC_LORA_CKPT_EVERY_N="${ESMC_LORA_CKPT_EVERY_N:-0}"

PROJECT_DIR="/home/iodide/projects/pangram-bio"
V4_SPLIT_DIR="${V4_SPLIT_DIR:-${PROJECT_DIR}/round2/v4_split}"
LOCAL_FROZEN_ROOT="${LOCAL_FROZEN_ROOT:-${PROJECT_DIR}/round2/esmc_600m_v44_frozen}"
LOCAL_LORA_ROOT="${LOCAL_LORA_ROOT:-${PROJECT_DIR}/round2/esmc_600m_v44_lora}"
SSH_KEY="${HOME}/.ssh/id_ed25519"
REMOTE_ROOT="/root/plm_gen_esmc_v44"
REMOTE_FROZEN_ROOT="${REMOTE_ROOT}/round2/esmc_600m_v44_frozen"
REMOTE_LORA_ROOT="${REMOTE_ROOT}/round2/esmc_600m_v44_lora"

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
