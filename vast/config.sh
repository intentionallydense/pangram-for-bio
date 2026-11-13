# vast/config.sh — tunables for the round-3 embedding run on a rented GPU.
# Sourced by the other scripts. No secrets here. Edit then review.

# --- GPU selection (cheaper card, per sylvestris 2026-11-12) -----------------
# ESM2-650M embedding is light: ~3 GB model + batch, so 16 GB VRAM is plenty.
# We pick on price, not on A100 specifically.
VAST_MAX_DPH="0.50"          # hard ceiling, $/hr. provision.sh refuses anything above.
VAST_MIN_GPU_RAM="16"        # GB
VAST_MIN_RELIABILITY="0.95"
VAST_MIN_INET_DOWN="200"     # Mbps, so the ESM2 weights + images pull fast
VAST_IMAGE="pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime"
VAST_DISK_GB="40"
VAST_LABEL="plm-round3"      # every instance we make carries this; teardown keys off it

# --- Safety deadlines --------------------------------------------------------
VAST_DEADLINE_MIN="120"      # hard wall-clock cap; watchdog + on-instance dead-man both use it
VAST_SSH_WAIT_MIN="10"       # how long to wait for sshd on the new instance before giving up

# --- Paths -------------------------------------------------------------------
PROJECT_DIR="/home/iodide/projects/pangram-bio"
SSH_KEY="${HOME}/.ssh/id_ed25519"
REMOTE_ROOT="/root/plm_gen"              # working dir on the instance
# Local dirs whose .emb_cache we want populated + pulled back:
#   sequences_round2  -> round2 baseline raw embeddings (the fit-#3 gap)
#   natural ref + wave3 already cached locally, re-derived on-box as a check
LOCAL_SYNTH_DIR="${PROJECT_DIR}/sequences_round2"
LOCAL_EVAL_DIR="${PROJECT_DIR}/sequences_wave3"
LOCAL_NATURAL="${PROJECT_DIR}/round2/natural_strata_combined.fasta"

# --- vastai call wrapper -----------------------------------------------------
# vastai exits 0 even on API errors (upstream quirk), so callers must check the
# OUTPUT, never $?. Helper: run a vastai subcommand, fail if output looks like an
# error. The key comes from the environment (VAST_API_KEY), injected ONCE by the
# top-level `with-secret vastai_api_key -- bash vast/run.sh`, so individual calls
# do not each re-invoke with-secret.
vastai_json() {  # usage: vastai_json show instances  -> prints JSON, returns 1 on error
  local out
  out="$(vastai "$@" --raw 2>&1)" || true
  if printf '%s' "$out" | grep -qiE '"error"|Invalid|failed|Traceback|denied|No API key'; then
    echo "vastai error on: $*" >&2
    printf '%s\n' "$out" >&2
    return 1
  fi
  printf '%s\n' "$out"
}
