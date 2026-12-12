# vast/esm2_3b_v44_config.sh — tunables for ESM-2 3B (`esm2_t36_3B_UR50D`) v4.4 Frozen + LoRA runner.
# Defaults to Fold-0 pilot on 4x 80GB A100/H100 running BOTH:
#   - Frozen Multi-Layer (Stage-1 greedy over 8 fractional depths + Stage-2 Fold-0 pc64__logit2 + 2 LOAO)
#   - All-Layer (`L1..36`) Attention-Only rsLoRA (`r=4` [2.95M] & `r=8` [5.90M], Fold-0 main + 2 LOAO)
#
# Mode & expansion overrides (via env vars):
#   ESM2_3B_MODE=both|frozen|lora        (default: both)
#   ESM2_3B_FOLDS=0                      (shared default; override via ESM2_3B_FROZEN_FOLDS / ESM2_3B_LORA_FOLDS)
#   ESM2_3B_GEN_PROTOCOLS="loao_Dayhoff,loao_EvoDiff"
#   ESM2_3B_FIXED_LAYERS=""              (e.g. "6,35,36" to skip Stage-1 greedy when scaling to Folds 1..4)
#   ESM2_3B_LORA_RANKS="4,8"

VAST_NUM_GPUS="${VAST_NUM_GPUS:-4}"
VAST_MAX_DPH="${VAST_MAX_DPH:-12.00}"
VAST_MIN_RELIABILITY="0.97"
VAST_MIN_INET_DOWN="500"
VAST_MIN_GPU_RAM="${VAST_MIN_GPU_RAM:-75}"
VAST_MIN_CPU_RAM="${VAST_MIN_CPU_RAM:-260}"
VAST_MIN_AVAIL_RAM_GIB="${VAST_MIN_AVAIL_RAM_GIB:-220}"
VAST_MIN_AVAIL_RAM_GIB_STAGE2="${VAST_MIN_AVAIL_RAM_GIB_STAGE2:-120}"
VAST_GPU_NAME_FILTER="${VAST_GPU_NAME_FILTER:-H100}"
VAST_IMAGE="pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel"
VAST_DISK_GB="120"
VAST_LABEL="plm-esm2-3b-v44"

VAST_DEADLINE_MIN="${VAST_DEADLINE_MIN:-900}"  # 15-hr hard cap (~5.0-5.5h H100 / ~9-10h A100 for 1-wave both; ~1.6h H100 / ~2.5h A100 frozen-only)
VAST_SSH_WAIT_MIN="12"

ESM2_3B_MODEL_ID="${ESM2_3B_MODEL_ID:-esm2_t36_3B_UR50D}"
ESM2_3B_MODE="${ESM2_3B_MODE:-both}"
ESM2_3B_FOLDS="${ESM2_3B_FOLDS:-0}"
ESM2_3B_GEN_PROTOCOLS="${ESM2_3B_GEN_PROTOCOLS:-loao_Dayhoff,loao_EvoDiff}"
ESM2_3B_FROZEN_FOLDS="${ESM2_3B_FROZEN_FOLDS:-${ESM2_3B_FOLDS}}"
ESM2_3B_FROZEN_GEN_PROTOCOLS="${ESM2_3B_FROZEN_GEN_PROTOCOLS:-${ESM2_3B_GEN_PROTOCOLS}}"
ESM2_3B_FROZEN_MAX_PARALLEL_FOLDS="${ESM2_3B_FROZEN_MAX_PARALLEL_FOLDS:-0}"
ESM2_3B_LORA_FOLDS="${ESM2_3B_LORA_FOLDS:-${ESM2_3B_FOLDS}}"
ESM2_3B_LORA_GEN_PROTOCOLS="${ESM2_3B_LORA_GEN_PROTOCOLS:-${ESM2_3B_GEN_PROTOCOLS}}"
ESM2_3B_FIXED_LAYERS="${ESM2_3B_FIXED_LAYERS:-}"
ESM2_3B_LORA_RANKS="${ESM2_3B_LORA_RANKS:-4,8}"
ESM2_3B_LORA_GEN_RANKS="${ESM2_3B_LORA_GEN_RANKS:-8}"
ESM2_3B_EXTRACT_BS="${ESM2_3B_EXTRACT_BS:-64}"
ESM2_3B_LORA_MICRO_BS="${ESM2_3B_LORA_MICRO_BS:-16}"
ESM2_3B_LORA_EVAL_BS="${ESM2_3B_LORA_EVAL_BS:-32}"
ESM2_3B_LORA_CKPT_EVERY_N="${ESM2_3B_LORA_CKPT_EVERY_N:-4}"

PROJECT_DIR="/home/iodide/projects/pangram-bio"
V4_SPLIT_DIR="${V4_SPLIT_DIR:-${PROJECT_DIR}/round2/v4_split}"
LOCAL_FROZEN_ROOT="${LOCAL_FROZEN_ROOT:-${PROJECT_DIR}/round2/esm2_3b_v44_frozen}"
LOCAL_LORA_ROOT="${LOCAL_LORA_ROOT:-${PROJECT_DIR}/round2/esm2_3b_v44_lora}"
SSH_KEY="${HOME}/.ssh/id_ed25519"
REMOTE_ROOT="/root/plm_gen_esm2_3b_v44"
REMOTE_FROZEN_ROOT="${REMOTE_ROOT}/round2/esm2_3b_v44_frozen"
REMOTE_LORA_ROOT="${REMOTE_ROOT}/round2/esm2_3b_v44_lora"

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
