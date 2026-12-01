# vast/wave5_config.sh — tunables for Wave 5 hard-tier synthetic generation + PerTokenDetector v2 training.
# Sourced by wave5_run.sh and wave5_teardown.sh. No secrets here.

VAST_MAX_DPH="${VAST_MAX_DPH:-0.80}"      # $/hr ceiling (prefers 2x >=32GB Ada @$0.44-$0.72/hr or 1x >=46GB Ada @$0.45-$0.62/hr)
VAST_MIN_RELIABILITY="0.97"
VAST_MIN_INET_DOWN="300"                  # Mbps
VAST_MIN_CPU_RAM="48"                     # GB host RAM (RawTokenCache for ~31k views uses ~16GB + nvcc workers)
VAST_IMAGE="pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel"
VAST_DISK_GB="110"
VAST_LABEL="plm-wave5"

# --- Safety deadlines --------------------------------------------------------
VAST_DEADLINE_MIN="270"                   # 4.5-hr hard wall-clock cap (on-host shutdown + local watchdog)
VAST_SSH_WAIT_MIN="12"                    # max wait for sshd readiness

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
