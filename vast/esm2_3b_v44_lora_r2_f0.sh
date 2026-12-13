#!/usr/bin/env bash
# vast/esm2_3b_v44_lora_r2_f0.sh — Ultra-lean 1x H100 Fold-0 rank-2 probe for ESM-2 3B v4.4 LoRA:
#   Resumes all existing LP + Fold-0/1-4 artifacts from disk, skips Stage-A LP and gen protocols,
#   trains ONLY main_r2_fold0 (1.47M params, ~2.5h on 1x H100, ~$4.50-$5.50), then runs local
#   Phase-3 aggregation (preserving full 5-fold r=4 summary + Fold-0 r=2 vs r=4 vs r=8 comparison).
#
# Launch via:
#   with-secret vastai_api_key -- /home/iodide/projects/pangram-bio/vast/esm2_3b_v44_lora_r2_f0.sh
set -euo pipefail

if [ "$#" -gt 0 ]; then
  echo "[esm2-3b-lora-r2-f0] ERROR: unexpected positional CLI args ($*); configure via env overrides." >&2
  exit 2
fi

export VAST_NUM_GPUS="${VAST_NUM_GPUS:-1}"
export VAST_MAX_DPH="${VAST_MAX_DPH:-3.50}"
export VAST_MIN_CPU_RAM="${VAST_MIN_CPU_RAM:-60}"
export VAST_MIN_AVAIL_RAM_GIB_LORA="${VAST_MIN_AVAIL_RAM_GIB_LORA:-48}"
export VAST_DEADLINE_MIN="${VAST_DEADLINE_MIN:-360}"  # 6h hard cap (~2.6h H100, ~4.8h A100 fallback)

export ESM2_3B_MODE="lora"
export ESM2_3B_LORA_FOLDS="0"
export ESM2_3B_LORA_RANKS="2"
# Keep already-completed Fold-0 r=8 gen artifacts in resume spec so Stage-B skips them cleanly.
export ESM2_3B_LORA_GEN_PROTOCOLS="loao_Dayhoff,loao_EvoDiff"
export ESM2_3B_LORA_GEN_RANKS="8"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
exec "${SCRIPT_DIR}/esm2_3b_v44_run.sh"
