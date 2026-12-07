# vast/esm2_v44_lora_all33_config.sh — tunables for 4x 80GB H100/H200 (or A100 fallback)
# Pure Pangram-style All-Layer (`L1..33`) Attention-LoRA (`r=2, 4, 8`, `rslora`, `lr=2.8e-4`,
# `4` ep main / `3` ep gen, reusing saved `lp_inits/` from Phase 1).

VAST_NUM_GPUS="${VAST_NUM_GPUS:-4}"
VAST_MAX_DPH="${VAST_MAX_DPH:-10.50}"
VAST_MIN_RELIABILITY="0.97"
VAST_MIN_INET_DOWN="500"
VAST_MIN_GPU_RAM="${VAST_MIN_GPU_RAM:-75}"
VAST_MIN_CPU_RAM="${VAST_MIN_CPU_RAM:-150}"
VAST_GPU_NAME_FILTER="${VAST_GPU_NAME_FILTER:-H100}"
VAST_IMAGE="pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel"
VAST_DISK_GB="120"
VAST_LABEL="plm-esm2-v44-lora-all33"

VAST_DEADLINE_MIN="${VAST_DEADLINE_MIN:-450}" # 7.5-hr cap (2.6 hrs on 4xH100; ~5.3 hrs on 4xA100)
VAST_SSH_WAIT_MIN="12"

PROJECT_DIR="/home/iodide/projects/pangram-bio"
V4_SPLIT_DIR="${V4_SPLIT_DIR:-${PROJECT_DIR}/round2/v4_split}"
PHASE1_SRC_ROOT="${PROJECT_DIR}/round2/esm2_v44_sweep"
LOCAL_OUT_ROOT="${LOCAL_OUT_ROOT:-${PROJECT_DIR}/round2/esm2_v44_lora_all33}"
SSH_KEY="${HOME}/.ssh/id_ed25519"
REMOTE_ROOT="/root/plm_gen_lora33"
REMOTE_OUT_ROOT="${REMOTE_ROOT}/round2/esm2_v44_lora_all33"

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
