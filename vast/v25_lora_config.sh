# vast/v25_lora_config.sh — tunables for PerTokenDetector v2.5 (r=32 Attention + FFN `fc1,fc2` LoRA 3-Arm Ablation).
# Sourced by v25_lora_run.sh and v25_lora_teardown.sh. No secrets here.

VAST_MAX_DPH="${VAST_MAX_DPH:-1.90}"      # $/hr ceiling (prefers >=3-4x RTX 4090 / L40S / 5880 Ada so all 3 arms run in 1 parallel wave!)
VAST_MIN_RELIABILITY="0.97"
VAST_MIN_INET_DOWN="500"                  # Mbps
VAST_MIN_CPU_RAM="64"                     # GB host RAM
VAST_IMAGE="pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel"
VAST_DISK_GB="115"                        # Covers image + ESM-2 + k=256 RawTokenCache + r=32 checkpoints
VAST_LABEL="plm-v25-lora"

# Default run mode: Fold-0 + Unseen Wave-5.5 3-Arm Ablation (`lora_r32_qkv` || `lora_r32_qkv_ffn` || `lora_r32_ffn_plus`)
# directly verified side-by-side against `v24_lora_r8_qkv` (`oof_predictions_v2_4.tsv`).
VAST_DEFAULT_TRAIN_ARGS="--folds 0 --skip-loao --skip-final-prod"

# --- Safety deadlines --------------------------------------------------------
VAST_DEADLINE_MIN="${VAST_DEADLINE_MIN:-210}"  # 3.5-hr hard wall-clock cap for pilot (auto-bumped to 480m for --all-folds)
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
