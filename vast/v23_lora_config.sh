# vast/v23_lora_config.sh — tunables for PerTokenDetector v2.3 (Full-1280d Frozen Control + ESM-2 L16-33 LoRA).
# Sourced by v23_lora_run.sh and v23_lora_teardown.sh. No secrets here.

VAST_MAX_DPH="${VAST_MAX_DPH:-1.40}"      # $/hr ceiling (prefers 4x RTX 4090 / 4x RTX 3090 / multi-GPU Ampere-Ada)
VAST_MIN_RELIABILITY="0.97"
VAST_MIN_INET_DOWN="500"                  # Mbps
VAST_MIN_CPU_RAM="64"                     # GB host RAM
VAST_IMAGE="pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel"
VAST_DISK_GB="210"                        # 210 GB covers container + ~77 GB Full1280TokenStore + ~31 GB RawTokenCache on NVMe + checkpoints
VAST_LABEL="plm-v23-lora"

# --- Safety deadlines --------------------------------------------------------
VAST_DEADLINE_MIN="420"                   # 7.0-hr hard wall-clock cap (10 LoRA+Full1280 splits across 2x 48GB GPUs ~4.5-5.5h)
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
