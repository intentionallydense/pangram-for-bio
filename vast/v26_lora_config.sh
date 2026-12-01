# vast/v26_lora_config.sh — tunables for PerTokenDetector v2.6:
#   - 4-stratum <25%-ID aux naturals (~25.5k pool -> 13,600 mined on Fold-0 + 3,500 disjoint OOB val -> 23.2k nat)
#   - Option 5A 50:50 Nat:Syn difficulty-tiered caps across Part-B + W5.5 + optional --wave6-dir (~22.7k syn)
#   - Single-wave 2-GPU r=32 LoRA (`lora_r32_qkv` on GPU 0 || `lora_r32_qkv_ffn` on GPU 1, q=0.985 locked)
#   - Per-epoch OOB `bestep` + Epoch 1..5 Trajectory + Fine-Grained WiSE-FT (`0.35, 0.50, 0.65, 0.80, 1.0`)
# Sourced by v26_lora_run.sh and v26_lora_teardown.sh. No secrets here.

VAST_MAX_DPH="${VAST_MAX_DPH:-1.85}"       # $/hr ceiling (>=2x 24GB/40GB RTX 4090 / L40S / A100 runs both arms in 1 parallel wave!)
VAST_MIN_RELIABILITY="0.97"
VAST_MIN_INET_DOWN="500"                   # Mbps
VAST_MIN_CPU_RAM="${VAST_MIN_CPU_RAM:-160}" # GB host RAM (ample headroom for ~65 GB k=256 RawTokenCache + 2x worker union_tok)
VAST_GPU_NAME_FILTER="${VAST_GPU_NAME_FILTER:-A100}" # Prefer 2x A100 40GB first; empty string disables filter
VAST_IMAGE="pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel"
VAST_DISK_GB="145"                         # Covers image + ESM-2 + ~65 GB k=256 RawTokenCache + v2.6 checkpoints
VAST_LABEL="plm-v26-lora"

# Default run mode: Fold-0 + Unseen Wave-5.5 2-Arm Parallel Ablation (`lora_r32_qkv` || `lora_r32_qkv_ffn`)
# verified side-by-side against `v24_lora_r8_qkv` and `v25_r32_ffn_wise`.
VAST_DEFAULT_TRAIN_ARGS="--folds 0 --skip-loao --skip-final-prod"

# --- Safety deadlines --------------------------------------------------------
VAST_DEADLINE_MIN="${VAST_DEADLINE_MIN:-300}"  # 5-hr hard wall-clock cap for pilot (auto-bumped to 480m for --all-folds)
VAST_SSH_WAIT_MIN="12"

# --- Paths -------------------------------------------------------------------
PROJECT_DIR="/home/iodide/projects/pangram-bio"
SSH_KEY="${HOME}/.ssh/id_ed25519"
REMOTE_ROOT="/root/plm_gen"

# --- vastai call wrapper -----------------------------------------------------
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
  printf '%s\n' "$out"
}
