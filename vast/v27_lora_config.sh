# vast/v27_lora_config.sh — tunables for PerTokenDetector v2.7:
#   - Clean 152d (L24+L33) / 186d (L12+L24+L33) vector head (0 x_global, 136.7k/141.1k params)
#   - OOB-anchored StratumNatQuantileTracker (eliminates Stage-B tau_nat collapse)
#   - Deduplicated <25%-ID OOB validation + smooth cb_pAUC@2% selection + all-epoch WiSE-FT
#   - Rebalanced hard-cell budgets (EvoDiff/PoET-2/PG2/Dayhoff restored) + bidirectional W5.5 hygiene
#   - 3-seed Stage-A ensemble + leak-free Stage-A+LoRA ensemble + Section 3b synthetic-homolog FP audit
# Sourced by v27_lora_run.sh and v27_lora_teardown.sh. No secrets here.

VAST_MAX_DPH="${VAST_MAX_DPH:-1.95}"       # $/hr ceiling (>=2x 40GB+ A100 / L40S / A6000 Ada)
VAST_MIN_RELIABILITY="0.97"
VAST_MIN_INET_DOWN="500"                   # Mbps
VAST_MIN_GPU_RAM="${VAST_MIN_GPU_RAM:-38}" # GB per-GPU VRAM (prevents 24GB fallback OOM on L12-32 186d LoRA)
VAST_MIN_CPU_RAM="${VAST_MIN_CPU_RAM:-240}" # GB host RAM (safe headroom for L24/L33 k=220 + L12 k=112 + 2 concurrent workers)
VAST_GPU_NAME_FILTER="${VAST_GPU_NAME_FILTER:-A100}" # Prefer 2x A100 40GB first; empty string disables filter
VAST_IMAGE="pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel"
VAST_DISK_GB="165"                         # Covers image + ESM-2 + L24/L33/L12 caches + v2.7 checkpoints
VAST_LABEL="plm-v27-lora"

# Default run mode: 2-Fold (4,800 eval naturals) + 186d (L12+L24+L33) + r=16 L12-32 2-Arm Parallel LoRA (3 ep)
# For fast ~1 hr Stage-A + 152d vs 186d L12 ablation + 4-Arch Mini-LOAO validation, pass `--stage-a-pilot`!
VAST_DEFAULT_TRAIN_ARGS="--use-l12 --lora-r 16 --lora-start-layer 12 --proj-adapter-r 8 --proj-adapter-lr 1.2e-4 --folds 0,1 --skip-loao --skip-final-prod"

# --- Safety deadlines --------------------------------------------------------
VAST_DEADLINE_MIN="${VAST_DEADLINE_MIN:-300}"  # 5-hr hard wall-clock cap (auto-bumped to 480m for --all-folds)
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
  printf '%s' "$out"
}
