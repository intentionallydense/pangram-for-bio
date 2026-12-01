# vast/v24_lora_config.sh — tunables for PerTokenDetector v2.4 (158d Uncapped Head + 1% FPR Tail Loss + ESM-2 L16-32 q,k,v LoRA).
# Sourced by v24_lora_run.sh and v24_lora_teardown.sh. No secrets here.

VAST_MAX_DPH="${VAST_MAX_DPH:-1.30}"      # $/hr ceiling (prefers >=2x Ada/Ampere >=24GB GPUs: 2x RTX 4090 / 2x 5880 Ada / 2x L40S)
VAST_MIN_RELIABILITY="0.97"
VAST_MIN_INET_DOWN="500"                  # Mbps
VAST_MIN_CPU_RAM="64"                     # GB host RAM
VAST_IMAGE="pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel"
VAST_DISK_GB="110"                        # Zero 77 GB disk memmap needed in v2.4; 110 GB easily covers image + ESM-2 + RawTokenCache + ckpts
VAST_LABEL="plm-v24-lora"

# Default run mode: Fast Fold-0 + Unseen Wave-5.5 Stress-Test Pilot (~22-25 min on 2 GPUs, running frzhead || joint concurrently).
# Pass `--all-folds` (or explicit train flags) to `v24_lora_run.sh` to run full 5-fold CV + Mini-LOAO + FinalProd.
VAST_DEFAULT_TRAIN_ARGS="--folds 0 --skip-loao --skip-final-prod"

# --- Safety deadlines --------------------------------------------------------
VAST_DEADLINE_MIN="${VAST_DEADLINE_MIN:-180}"  # 3.0-hr hard wall-clock cap for pilot (auto-bumped to 420m when --all-folds is passed)
VAST_SSH_WAIT_MIN="12"

# --- Paths -------------------------------------------------------------------
PROJECT_DIR="/home/iodide/projects/pangram-bio"
SSH_KEY="${HOME}/.ssh/id_ed25519"
REMOTE_ROOT="/root/plm_gen"

# --- vastai call wrapper -----------------------------------------------------
vastai_json() {
  local out
  out="$(vastai "$@" --raw 2>&1)" || true
  if printf '%s' "$out" | grep -qiE '"error"|Invalid|failed|Traceback|denied|No API key'; then
    echo "vastai error on: $*" >&2
    printf '%s\n' "$out" >&2
    return 1
  fi
  printf '%s\n' "$out"
}
