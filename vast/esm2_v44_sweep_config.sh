# vast/esm2_v44_sweep_config.sh — tunables for 2-GPU ESM-2 650M v4.4 Architecture & Rank Sweep:
#   - Phase 1: Frozen 188d (L12+L24+L33+logit2) V27CleanPerTokenDetector heads (d_model=128 & 256,
#              individual seeds + 3-seed ensembles) across ALL 5 folds + 9 Fold-0 generalization protocols
#              + UniversalPangramReadout H_last Stage-A LP baseline & LoRA inits
#   - Phase 2: Pangram Attention-Only LoRA (q,k,v,o, 0 FFN, L12..33, alpha=r -> scaling=1.0)
#              r=2, 4, 8 across Folds 0,1 + Fold-0 4-arch LOAO + lofo_esm_lineage_strict
# Sourced by esm2_v44_sweep_run.sh and esm2_v44_sweep_teardown.sh. No secrets here.

VAST_NUM_GPUS="${VAST_NUM_GPUS:-4}"           # 4x H100 80GB (~1.3-1.6 hr wall-clock)
VAST_MAX_DPH="${VAST_MAX_DPH:-10.50}"         # $/hr ceiling for 4x H100/H200 (typical ~$6.50-$9.50/hr -> ~$10-14 total)
VAST_MIN_RELIABILITY="0.97"
VAST_MIN_INET_DOWN="500"                      # Mbps
VAST_MIN_GPU_RAM="${VAST_MIN_GPU_RAM:-75}"    # GB per-GPU VRAM (H100/H200 80GB+)
VAST_MIN_CPU_RAM="${VAST_MIN_CPU_RAM:-200}"   # GB host RAM (~105-115 GB peak during Phase 1; ~15 GB in Phase 2)
VAST_GPU_NAME_FILTER="${VAST_GPU_NAME_FILTER:-H100}"
VAST_IMAGE="pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel"
VAST_DISK_GB="120"
VAST_LABEL="plm-esm2-v44-sweep"

VAST_DEADLINE_MIN="${VAST_DEADLINE_MIN:-240}" # 4-hr hard dead-man cap (Pass 1 ~1.3-1.6 hrs on 4x H100)
VAST_SSH_WAIT_MIN="12"

PROJECT_DIR="/home/iodide/projects/pangram-bio"
V4_SPLIT_DIR="${V4_SPLIT_DIR:-${PROJECT_DIR}/round2/v4_split}"
LOCAL_OUT_ROOT="${LOCAL_OUT_ROOT:-${PROJECT_DIR}/round2/esm2_v44_sweep}"
SSH_KEY="${HOME}/.ssh/id_ed25519"
REMOTE_ROOT="/root/plm_gen"
REMOTE_OUT_ROOT="${REMOTE_ROOT}/round2/esm2_v44_sweep"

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
