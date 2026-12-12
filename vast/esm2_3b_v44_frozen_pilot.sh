#!/usr/bin/env bash
# vast/esm2_3b_v44_frozen_pilot.sh — Lean Frozen-Only Fold-0 pilot for ESM-2 3B (`esm2_t36_3B_UR50D`):
#   Stage-1 greedy over 8 fractional depths + Stage-2 Fold-0 pc64__logit2 + loao_Dayhoff & loao_EvoDiff
#   on 4x 80GB A100/H100 (~1.6h H100 / ~2.5h A100, ~$10-$15).
#
# Launch via:
#   with-secret vastai_api_key -- /home/iodide/projects/pangram-bio/vast/esm2_3b_v44_frozen_pilot.sh
set -euo pipefail

if [ "$#" -gt 0 ]; then
  echo "[esm2-3b-frozen-pilot] ERROR: unexpected positional CLI args ($*); configure via env overrides." >&2
  exit 2
fi

export ESM2_3B_MODE="frozen"
export VAST_DEADLINE_MIN="${VAST_DEADLINE_MIN:-360}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
exec "${SCRIPT_DIR}/esm2_3b_v44_run.sh"
