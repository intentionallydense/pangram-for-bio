# vast/esm2_v44_layer_ablation_config.sh — tunables for 1x 80GB H100/H200 (or A100 fallback)
# ESM-2 650M v4.4 8-Layer Greedy Depth Search (32 PCs/layer) & Calculated-Stats Ablation.
# Uses a UNIQUE VAST_LABEL so teardown NEVER interferes with `plm-esm2-v44-sweep` (Phase-2 LoRA).

VAST_NUM_GPUS="${VAST_NUM_GPUS:-1}"           # 1x H100/H200 80GB (~2.5-3 hrs, ~$5-7 total)
VAST_MAX_DPH="${VAST_MAX_DPH:-3.50}"          # $/hr ceiling for 1x 80GB H100/H200/A100
VAST_MIN_RELIABILITY="0.97"
VAST_MIN_INET_DOWN="500"                      # Mbps
VAST_MIN_GPU_RAM="${VAST_MIN_GPU_RAM:-75}"    # GB VRAM (holds ~44 GB unified 8-layer fp16 tensor + >30 GB headroom)
VAST_MIN_CPU_RAM="${VAST_MIN_CPU_RAM:-150}"   # GB host RAM (~95 GB peak for 8-layer k_basis=72 cache; zero extra fold CPU copy)
VAST_GPU_NAME_FILTER="${VAST_GPU_NAME_FILTER:-H100}"
VAST_IMAGE="pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel"
VAST_DISK_GB="100"
VAST_LABEL="plm-esm2-v44-layer-ablation"

VAST_DEADLINE_MIN="${VAST_DEADLINE_MIN:-360}" # 6-hr hard dead-man cap (plenty even on A100 fallback)
VAST_SSH_WAIT_MIN="12"

PROJECT_DIR="/home/iodide/projects/pangram-bio"
V4_SPLIT_DIR="${V4_SPLIT_DIR:-${PROJECT_DIR}/round2/v4_split}"
LOCAL_OUT_ROOT="${LOCAL_OUT_ROOT:-${PROJECT_DIR}/round2/esm2_v44_layer_ablation}"
SSH_KEY="${HOME}/.ssh/id_ed25519"
REMOTE_ROOT="/root/plm_gen_ablation"
REMOTE_OUT_ROOT="${REMOTE_ROOT}/round2/esm2_v44_layer_ablation"

vastai_json() {
  local out
  out="$(vastai "$@" --raw 2>&1)" || true
  if ! printf '%s' "$out" | python3 -I -c '
import json, sys
raw = sys.stdin.read().strip()
if not raw:
    sys.exit(1)
try:
    d = json.loads(raw)
except Exception:
    sys.exit(1)
if isinstance(d, dict) and (d.get("error") or d.get("success") is False):
    sys.exit(1)
' 2>/dev/null; then
    echo "vastai error on: $*" >&2
    printf '%s\n' "$out" >&2
    return 1
  fi
  printf '%s' "$out"
}
