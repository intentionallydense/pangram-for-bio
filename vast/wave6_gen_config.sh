# vast/wave6_gen_config.sh — tunables for Wave 6 (<25%-ID conditioning + <0.90 synthetic identity filtering).
# Sourced by wave6_gen_run.sh and wave6_gen_teardown.sh. No secrets here.

VAST_MAX_DPH="${VAST_MAX_DPH:-1.90}"      # $/hr ceiling (prefers 4x RTX 4090 / Ada or 2x >=48GB L40S/6000 Ada/A6000 -> >=4 workers)
VAST_MIN_RELIABILITY="0.97"
VAST_MIN_INET_DOWN="500"                  # Mbps (stages progen2-xlarge, Dayhoff-3B, dplm_650m, poet-2, oaar-640M/38M)
VAST_MIN_CPU_RAM="64"                     # GB host RAM
VAST_IMAGE="pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel"
VAST_DISK_GB="145"                        # Covers image + 3 isolated envs + HF/Zenodo checkpoints + MMseqs2 scratch
VAST_LABEL="plm-wave6-gen"

# --- Safety deadlines --------------------------------------------------------
VAST_DEADLINE_MIN="${VAST_DEADLINE_MIN:-420}"  # 7.0-hr hard wall-clock cap (on-host shutdown + local watchdog)
VAST_SSH_WAIT_MIN="12"                         # max wait for sshd readiness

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
