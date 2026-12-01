# vast/wave4_config.sh — tunables for the Wave 4 generation + evaluation run on Vast.
# Sourced by wave4_run.sh and wave4_teardown.sh. No secrets here.

# --- GPU selection (Ampere/Ada/Hopper >=40GB VRAM for parallel streams + 3B Dayhoff) ---
VAST_MAX_DPH="0.55"          # hard ceiling $/hr
VAST_MIN_GPU_RAM="40"        # GB (40GB+ for A100-40GB / A40 / RTX A6000 / 4090-48GB)
VAST_MIN_RELIABILITY="0.97"
VAST_MIN_INET_DOWN="200"     # Mbps
VAST_IMAGE="pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel"
VAST_DISK_GB="80"
VAST_LABEL="plm-wave4"       # separate from plm-round3

# --- Safety deadlines --------------------------------------------------------
VAST_DEADLINE_MIN="180"      # hard 3-hr wall-clock cap (onstart dead-man + local watchdog)
VAST_SSH_WAIT_MIN="12"       # wait for sshd before giving up

# --- Paths -------------------------------------------------------------------
PROJECT_DIR="/home/iodide/projects/pangram-bio"
SSH_KEY="${HOME}/.ssh/id_ed25519"
REMOTE_ROOT="/root/plm_gen"
WAVE4_N="${WAVE4_N:-200}"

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
