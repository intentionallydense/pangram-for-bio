# vast/pangram_lora_config.sh — tunables for 2-GPU Pangram Attention-Only LoRA Shootout:
#   - GPU 0: ESM-2 650M (L12..33 q,k,v,out LoRA r=16, 0 FFN + 3.8k UniversalPangramReadout on H_last)
#   - GPU 1: Tranception_Large (L13..36 c_attn[q,k,v]+c_proj[o] LoRA r=16, 0 FFN + 3.8k UniversalPangramReadout on H_last)
#   - Exact v3 + add_bg Fold-0 split, OOB-anchored tau_nat, Clean W5.5 (<25%-ID), and unseen-arch Mini-LOAO
# Sourced by pangram_lora_run.sh and pangram_lora_teardown.sh. No secrets here.

VAST_MAX_DPH="${VAST_MAX_DPH:-1.95}"          # $/hr ceiling (2x >=40GB A100 / L40S / RTX 6000 Ada / A40)
VAST_MIN_RELIABILITY="0.97"
VAST_MIN_INET_DOWN="500"                      # Mbps
VAST_MIN_GPU_RAM="${VAST_MIN_GPU_RAM:-38}"    # GB per-GPU VRAM
VAST_MIN_CPU_RAM="${VAST_MIN_CPU_RAM:-120}"   # GB host RAM (~14 GB/worker FrozenHLastCache -> ~30 GB peak total)
VAST_GPU_NAME_FILTER="${VAST_GPU_NAME_FILTER:-A100}"
VAST_IMAGE="pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel"
VAST_DISK_GB="180"
VAST_LABEL="plm-pangram-lora"

VAST_DEADLINE_MIN="${VAST_DEADLINE_MIN:-210}" # 3.5-hr hard wall-clock cap
VAST_SSH_WAIT_MIN="12"

PROJECT_DIR="/home/iodide/projects/pangram-bio"
LOCAL_OUT_ROOT="${PROJECT_DIR}/round2/pangram_lora_v3"
SSH_KEY="${HOME}/.ssh/id_ed25519"
REMOTE_ROOT="/root/plm_gen"
REMOTE_OUT_ROOT="${REMOTE_ROOT}/round2/pangram_lora_v3"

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
