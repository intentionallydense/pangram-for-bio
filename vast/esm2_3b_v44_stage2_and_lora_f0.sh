#!/usr/bin/env bash
# vast/esm2_3b_v44_stage2_and_lora_f0.sh — Combined warm 4x H100 run for ESM-2 3B v4.4:
#   1. Finish ESM-2 3B Frozen full 5-fold CV (Folds 1..4 + remaining 5 Fold-0 gen protocols,
#      resuming Fold 0 main + loao_Dayhoff + loao_EvoDiff with fixed winning layers 13,35,36).
#   2. Run Fold-0 All-Layer (L1..36) Attention-LoRA 1-wave pilot (main r=4, main r=8,
#      loao_Dayhoff r=8, loao_EvoDiff r=8 across 4 GPUs) + local Phase-3 5/6/7-way aggregation.
#
# Launch via:
#   with-secret vastai_api_key -- /home/iodide/projects/pangram-bio/vast/esm2_3b_v44_stage2_and_lora_f0.sh
set -euo pipefail

if [ "$#" -gt 0 ]; then
  echo "[esm2-3b-stage2-lora-f0] ERROR: unexpected positional CLI args ($*); configure via env overrides." >&2
  exit 2
fi

export ESM2_3B_MODE="both"
export ESM2_3B_FIXED_LAYERS="13,35,36"
export ESM2_3B_FROZEN_FOLDS="0,1,2,3,4"
export ESM2_3B_FROZEN_GEN_PROTOCOLS="loao_Dayhoff,loao_EvoDiff,loao_PoET-2,loao_ProtMamba,lofo_esm_lineage_strict,lofo_progen_lineage_strict,loco_homolog_strict"
# Run 1 fold at a time using all 4 GPUs for Pass-2 (~8.3m/fold, ~90 GiB peak RAM instead of 360 GiB).
export ESM2_3B_FROZEN_MAX_PARALLEL_FOLDS="${ESM2_3B_FROZEN_MAX_PARALLEL_FOLDS:-1}"

export ESM2_3B_LORA_FOLDS="0"
export ESM2_3B_LORA_GEN_PROTOCOLS="loao_Dayhoff,loao_EvoDiff"
export ESM2_3B_LORA_RANKS="4,8"
export ESM2_3B_LORA_GEN_RANKS="8"

export VAST_DEADLINE_MIN="${VAST_DEADLINE_MIN:-600}"  # 10h hard cap (~3.3-3.8h expected on 4x H100)

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
exec "${SCRIPT_DIR}/esm2_3b_v44_run.sh"
