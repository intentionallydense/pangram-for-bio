#!/usr/bin/env bash
# vast/esmc_v44_opt1_run2.sh — Option 1, Run 2 preset launcher for ESMC-600M v4.4 on 4x A100/H100:
#   Scales BOTH top ESMC-600M All-Layer (L1..36) Attention-Only rsLoRA ranks (r=8 and r=16)
#   to full 5-fold CV (Folds 1,2,3,4; Fold 0 resumed) + all 6 Fold-0 generalization protocols
#   (loao_Dayhoff & loao_EvoDiff resumed; adds loao_PoET-2, loao_ProtMamba,
#    lofo_esm_lineage_strict, lofo_progen_lineage_strict).
#   Total new LoRA jobs: 16 (8 main + 8 gen) across 4 GPUs (~2.5h H100 / ~5h A100, ~$22-$25).
#
# Launch via:
#   with-secret vastai_api_key -- /home/iodide/projects/pangram-bio/vast/esmc_v44_opt1_run2.sh
set -euo pipefail

if [ "$#" -gt 0 ]; then
  echo "[esmc-v44-opt1-run2] ERROR: unexpected positional CLI args ($*); configure via env overrides." >&2
  exit 2
fi

export VAST_NUM_GPUS="${VAST_NUM_GPUS:-4}"
export VAST_MAX_DPH="${VAST_MAX_DPH:-12.00}"
export VAST_MIN_GPU_RAM="${VAST_MIN_GPU_RAM:-75}"
export VAST_MIN_CPU_RAM="${VAST_MIN_CPU_RAM:-120}"
export VAST_DEADLINE_MIN="${VAST_DEADLINE_MIN:-540}"

export ESMC_MODE="lora"
export ESMC_LORA_FOLDS="${ESMC_LORA_FOLDS:-0,1,2,3,4}"
export ESMC_LORA_RANKS="${ESMC_LORA_RANKS:-8,16}"
export ESMC_LORA_GEN_PROTOCOLS="${ESMC_LORA_GEN_PROTOCOLS:-loao_Dayhoff,loao_EvoDiff,loao_PoET-2,loao_ProtMamba,lofo_esm_lineage_strict,lofo_progen_lineage_strict}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
exec "${SCRIPT_DIR}/esmc_v44_run.sh"
