# vast/slim_head_config.sh — tunables for the Stage-A Slim Detector Head Shootout on exact v2.6 data.
# Sourced by slim_head_run.sh and slim_head_teardown.sh. No secrets here.

VAST_MAX_DPH="${VAST_MAX_DPH:-1.85}"          # $/hr ceiling (job runs ~15-20 min -> ~$0.30-$0.50 total)
VAST_MIN_RELIABILITY="0.97"
VAST_MIN_INET_DOWN="500"                      # Mbps
VAST_MIN_CPU_RAM="${VAST_MIN_CPU_RAM:-140}"   # GB host RAM for ~65 GB RawTokenCache + 18 GB union_tok_cpu
VAST_GPU_NAME_FILTER="${VAST_GPU_NAME_FILTER:-}"
VAST_IMAGE="pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel"
VAST_DISK_GB="110"
VAST_LABEL="plm-v26-slim"

VAST_DEFAULT_TRAIN_ARGS=""

# --- Safety deadlines --------------------------------------------------------
VAST_DEADLINE_MIN="${VAST_DEADLINE_MIN:-120}" # 2-hr hard dead-man cap (expected runtime ~15-20m)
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
