# vast/wave71_config.sh — tunables for Wave 7.1 Backfill (ESMFold+AFDB struct de-bias,
# long n_ctx>=2 ProtMamba, and 10 starved/hard non-W7 cells across 17 canonical cells).
# Sourced by wave71_run.sh and wave71_teardown.sh. No secrets here.

VAST_MAX_DPH="${VAST_MAX_DPH:-2.25}"          # $/hr ceiling for 4x RTX 4090 (~$1.55-$2.20/hr)
VAST_MIN_RELIABILITY="0.97"
VAST_MIN_INET_DOWN="500"                      # Mbps (stages ESMFold + ProGen2-xlarge + RITA + ZymCTRL + ProGen3 + Dayhoff + DPLM-2 + ESM-3 + PoET-2)
VAST_MIN_CPU_RAM="64"                         # GB host RAM
VAST_IMAGE="pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel"
VAST_DISK_GB="180"                            # Covers image + 5 isolated envs + all checkpoints + ESMFold PDBs + MMseqs2 scratch
VAST_LABEL="plm-wave71"

# --- Safety deadlines --------------------------------------------------------
VAST_DEADLINE_MIN="${VAST_DEADLINE_MIN:-600}" # 10.0-hr hard wall-clock cap
VAST_SSH_WAIT_MIN="12"                        # max wait for sshd readiness

# --- Paths -------------------------------------------------------------------
PROJECT_DIR="/home/iodide/projects/pangram-bio"
SSH_KEY="${HOME}/.ssh/id_ed25519"
REMOTE_ROOT="/root/plm_gen"
if [ -f /etc/ssl/certs/ca-bundle.crt ]; then
  export SSL_CERT_FILE="${SSL_CERT_FILE:-/etc/ssl/certs/ca-bundle.crt}"
  export REQUESTS_CA_BUNDLE="${REQUESTS_CA_BUNDLE:-/etc/ssl/certs/ca-bundle.crt}"
fi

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
