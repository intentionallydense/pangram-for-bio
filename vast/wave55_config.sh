# vast/wave55_config.sh — tunables for Wave 5.5 hard-evader oversampling + PerTokenDetector v2.2 training.
# Sourced by wave55_run.sh and wave55_teardown.sh. No secrets here.

VAST_MAX_DPH="${VAST_MAX_DPH:-1.40}"      # $/hr ceiling (prefers 4x RTX 4090 or 2x >=48GB Ada/Ampere rigs)
VAST_MIN_RELIABILITY="0.97"
VAST_MIN_INET_DOWN="400"                  # Mbps
VAST_MIN_CPU_RAM="64"                     # GB host RAM (~59k views in RawTokenCache uses ~24GB + OS/workers)
VAST_IMAGE="pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel"
VAST_DISK_GB="130"
VAST_LABEL="plm-wave55"

# --- Safety deadlines --------------------------------------------------------
VAST_DEADLINE_MIN="480"                   # 8.0-hr hard wall-clock cap (on-host shutdown + local watchdog)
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
