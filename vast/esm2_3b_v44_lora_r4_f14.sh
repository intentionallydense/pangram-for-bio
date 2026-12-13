#!/usr/bin/env bash
# vast/esm2_3b_v44_lora_r4_f14.sh — Lean 1-wave 4x H100 run for ESM-2 3B v4.4 LoRA r=4 Folds 1..4:
#   Resumes Fold 0 (main_r4 + gen_r8 Dayhoff/EvoDiff) from disk, runs Stage-A LP + Stage-B LoRA
#   for main_r4_fold1..4 in parallel across 4 GPUs (~2.7h, ~$17), then runs local Phase-3 full
#   5-fold aggregation (5-Way SOTA vs 5Way_Replace_Both_ESM2 / 6-Way / 7-Way).
#
# Launch via:
#   with-secret vastai_api_key -- /home/iodide/projects/pangram-bio/vast/esm2_3b_v44_lora_r4_f14.sh
set -euo pipefail

if [ "$#" -gt 0 ]; then
  echo "[esm2-3b-lora-r4-f14] ERROR: unexpected positional CLI args ($*); configure via env overrides." >&2
  exit 2
fi

export ESM2_3B_MODE="lora"
export ESM2_3B_LORA_FOLDS="0,1,2,3,4"
export ESM2_3B_LORA_RANKS="4"
# Keep the two already-completed Fold-0 r=8 gen artifacts in the resume spec so Stage-B skips them
# and runs ONLY the 4 main r=4 folds (1, 2, 3, 4) in one clean 4-GPU wave.
export ESM2_3B_LORA_GEN_PROTOCOLS="loao_Dayhoff,loao_EvoDiff"
export ESM2_3B_LORA_GEN_RANKS="8"

export VAST_DEADLINE_MIN="${VAST_DEADLINE_MIN:-360}"  # 6h hard cap (~2.7h expected on 4x H100)

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
exec "${SCRIPT_DIR}/esm2_3b_v44_run.sh"
