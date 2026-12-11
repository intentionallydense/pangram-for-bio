#!/usr/bin/env bash
# vast/esmc_v44_opt1_run1.sh — Option 1, Run 1 preset launcher for ESMC-600M v4.4 on 4x H100/H200:
#   1. Finishes ESMC-600M Frozen Multi-Layer (L6+L35+L36_pc64__logit2):
#      Folds 1,2,3,4 main (Fold 0 resumed) + all 7 Fold-0 gen protocols
#      (loao_Dayhoff, loao_EvoDiff, loao_PoET-2, loao_ProtMamba,
#       lofo_esm_lineage_strict, lofo_progen_lineage_strict, loco_homolog_strict).
#   2. Runs ESMC-600M All-Layer (L1..36) Attention-Only rsLoRA Fold-0 Rank Sweep:
#      r = 4, 8 (resumed), 16, 32 on Fold 0 main + 2 LOAO anti-overfit gates
#      (loao_Dayhoff, loao_EvoDiff).
#
# Launch via:
#   with-secret vastai_api_key -- /home/iodide/projects/pangram-bio/vast/esmc_v44_opt1_run1.sh
set -euo pipefail

if [ "$#" -gt 0 ]; then
  echo "[esmc-v44-opt1-run1] ERROR: unexpected positional CLI args ($*); configure via env overrides." >&2
  exit 2
fi

export VAST_NUM_GPUS="${VAST_NUM_GPUS:-4}"
export VAST_MAX_DPH="${VAST_MAX_DPH:-12.00}"
export VAST_MIN_GPU_RAM="${VAST_MIN_GPU_RAM:-75}"
export VAST_MIN_CPU_RAM="${VAST_MIN_CPU_RAM:-260}"
export VAST_MIN_AVAIL_RAM_GIB_STAGE2="${VAST_MIN_AVAIL_RAM_GIB_STAGE2:-240}"
export VAST_DEADLINE_MIN="${VAST_DEADLINE_MIN:-540}"

export ESMC_MODE="both"
export ESMC_FIXED_LAYERS="${ESMC_FIXED_LAYERS:-6,35,36}"
export ESMC_FROZEN_FOLDS="${ESMC_FROZEN_FOLDS:-0,1,2,3,4}"
export ESMC_FROZEN_GEN_PROTOCOLS="${ESMC_FROZEN_GEN_PROTOCOLS:-loao_Dayhoff,loao_EvoDiff,loao_PoET-2,loao_ProtMamba,lofo_esm_lineage_strict,lofo_progen_lineage_strict,loco_homolog_strict}"
export ESMC_FROZEN_MAX_PARALLEL_FOLDS="${ESMC_FROZEN_MAX_PARALLEL_FOLDS:-0}"

export ESMC_LORA_FOLDS="${ESMC_LORA_FOLDS:-0}"
export ESMC_LORA_RANKS="${ESMC_LORA_RANKS:-4,8,16,32}"
export ESMC_LORA_GEN_PROTOCOLS="${ESMC_LORA_GEN_PROTOCOLS:-loao_Dayhoff,loao_EvoDiff}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
exec "${SCRIPT_DIR}/esmc_v44_run.sh"
