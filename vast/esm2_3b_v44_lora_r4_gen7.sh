#!/usr/bin/env bash
# vast/esm2_3b_v44_lora_r4_gen7.sh — 2-wave 4x H100 run for ESM-2 3B v4.4 LoRA r=4 ALL 7 Fold-0 gen protocols:
#   Resumes all 5 completed main_r4_fold0..4 artifacts from disk, runs Stage-A LP for the 5 missing
#   gen protocols (resuming loao_Dayhoff & loao_EvoDiff LP), and runs all 7 Fold-0 r=4 gen LoRA jobs
#   (LOAO-4 + Strict-LOFO-2 + loco_homolog_strict) in ~2.9h (~$19 on 4x H100), followed by local
#   Phase-3 aggregation.
#
# Launch via:
#   with-secret vastai_api_key -- /home/iodide/projects/pangram-bio/vast/esm2_3b_v44_lora_r4_gen7.sh
set -euo pipefail

if [ "$#" -gt 0 ]; then
  echo "[esm2-3b-lora-r4-gen7] ERROR: unexpected positional CLI args ($*); configure via env overrides." >&2
  exit 2
fi

export ESM2_3B_MODE="lora"
export ESM2_3B_LORA_FOLDS="0,1,2,3,4"
export ESM2_3B_LORA_RANKS="4"
export ESM2_3B_LORA_GEN_PROTOCOLS="loao_Dayhoff,loao_EvoDiff,loao_PoET-2,loao_ProtMamba,lofo_esm_lineage_strict,lofo_progen_lineage_strict,loco_homolog_strict"
export ESM2_3B_LORA_GEN_RANKS="4"

export VAST_DEADLINE_MIN="${VAST_DEADLINE_MIN:-420}"  # 7h hard cap (~3.1h expected on 4x H100)

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
exec "${SCRIPT_DIR}/esm2_3b_v44_run.sh"
