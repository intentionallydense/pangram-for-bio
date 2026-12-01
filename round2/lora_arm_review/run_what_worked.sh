#!/usr/bin/env bash
# "What has actually been working?" (2026-11-24): paired step-by-step ladder from v2.1 to v2.7 on the saved prediction TSVs.
# Writes one report per step group into this directory. CPU only. Run AFTER run_review.sh (which makes the per-run reports).
#
#   bash round2/lora_arm_review/run_what_worked.sh [BOOT_REPS]     (default 2000)
#
# Every pair is A:B = newer:older on identical eval sequences. Cross-run pairs give the older run with --oof-b; rows are
# matched on sequence id. All cross-run pairs here use single fold-0 models on both sides, except the pilot-vs-main-recipe
# pair, which is Part-B only (the pilot's hold-out logits are a 2-fold ensemble).
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R2="$(dirname "$HERE")"
PY="$R2/../.venv/bin/python"
BOOT="${1:-2000}"
CMP="$R2/compare_modes_paired.py"
ABL="$R2/ablation_v2_7_fullhead"
O="$HERE/what_worked"

run() { "$PY" "$CMP" --boot "$BOOT" "$@"; }
mkdir -p "$O"

# v2.1, five folds, no hold-out file: linear L33 probe -> per-token head -> + L33 global vector; fold-mined hard examples
run --oof "$R2/oof_predictions_v2_1.tsv" --report "$O/v2_1_steps.txt" \
  --table trim --table pertoken --table fused --table hm_scr_hard100 --table hm_scr_mix30_70 --table hm_wrm_hard100 --table hm_wrm_mix30_70 \
  --pairs pertoken:trim --pairs fused:pertoken \
  --pairs hm_scr_hard100:fused --pairs hm_scr_mix30_70:fused --pairs hm_wrm_hard100:fused --pairs hm_wrm_mix30_70:fused

# v2.2, five folds, no hold-out file: Wave-5.5 mined hard synthetics, with and without mined hard naturals
run --oof "$R2/oof_predictions_v2_2.tsv" --report "$O/v2_2_steps.txt" \
  --table trim --table pertoken --table fused --table v22_mined_scr --table v22_mined_wrm --table v22_posneg_scr --table v22_posneg_wrm \
  --pairs v22_mined_scr:fused --pairs v22_mined_wrm:fused --pairs v22_posneg_scr:fused --pairs v22_posneg_wrm:fused \
  --pairs v22_posneg_scr:v22_mined_scr --pairs v22_posneg_wrm:v22_posneg_scr

# v2.3 file (five folds, first with a Wave-5.5 hold-out): the v2.2 mined head vs the v2.1 head, hold-out included
run --ver v2_3 --report "$O/v2_2_vs_v2_1_with_holdout.txt" --table trim --table v21_fused --table v22_posneg_scr \
  --pairs v21_fused:trim --pairs v22_posneg_scr:v21_fused

# v2.4, fold 0: mined-evader training data + tail loss + uncapped 158d head (frozen), then the r8 QKV LoRA
run --ver v2_4 --report "$O/v2_4_steps.txt" \
  --table trim --table v21_fused --table v22_posneg_scr --table v24_head16_frozen --table v24_head5_init --table lora_158d_frzhead --table lora_158d_joint \
  --pairs v22_posneg_scr:v21_fused --pairs v24_head5_init:v22_posneg_scr --pairs v24_head16_frozen:v22_posneg_scr \
  --pairs lora_158d_frzhead:v24_head16_frozen --pairs lora_158d_joint:v24_head5_init --pairs lora_158d_joint:v22_posneg_scr

# WiSE-FT and OOB best-epoch selection as damage control for over-fitted arms
run --ver v2_5 --report "$O/v2_5_rescues.txt" --table lora_r32_qkv_ffn --table lora_r32_qkv_ffn_wise --table lora_r32_ffn_plus --table lora_r32_ffn_plus_wise --table lora_r32_qkv \
  --pairs lora_r32_qkv_ffn_wise:lora_r32_qkv_ffn --pairs lora_r32_ffn_plus_wise:lora_r32_ffn_plus \
  --pairs lora_r32_qkv_ffn_wise:lora_r32_qkv --pairs lora_r32_ffn_plus_wise:lora_r32_qkv
run --ver v2_6 --report "$O/v2_6_rescues.txt" --table lora_r32_qkv --table lora_r32_qkv_ffn --table lora_r32_qkv_ffn_bestep --table lora_r32_qkv_wise \
  --pairs lora_r32_qkv_ffn_bestep:lora_r32_qkv_ffn --pairs lora_r32_qkv_ffn_bestep:lora_r32_qkv \
  --pairs lora_r32_qkv_ffn_bestep:v25_r32_ffn_wise --pairs lora_r32_qkv_ffn_bestep:v24_lora_r8_qkv

# v2.4 -> v2.6 data change (4-stratum aux naturals, Wave-6) on frozen heads and on the LoRA winners; cross-run
run --ver v2_6 --oof-b "$R2/oof_predictions_v2_4.tsv" --report "$O/v2_4_to_v2_6_data.txt" \
  --table v26_head16_frozen --table v26_head5_init --table lora_r32_qkv_ffn_bestep \
  --pairs v26_head16_frozen:v24_head16_frozen --pairs v26_head16_frozen:v24_head5_init --pairs lora_r32_qkv_ffn_bestep:lora_158d_joint

# whole ladder on one file, fold 0, single models, one metric (the 192d ablation file imports every earlier winner)
run --oof "$ABL/scalars_192d/oof_predictions_scalars192.tsv" --report "$O/ladder_fold0.txt" \
  --table trim --table v21_fused --table v22_posneg_scr --table v24_lora_r8_qkv --table v25_r32_ffn_wise --table v26_r32_ffn_bestep \
  --table v27_head16_ens --table v27_ens_head_lora \
  --pairs v21_fused:trim --pairs v22_posneg_scr:v21_fused --pairs v24_lora_r8_qkv:v22_posneg_scr --pairs v25_r32_ffn_wise:v24_lora_r8_qkv \
  --pairs v26_r32_ffn_bestep:v25_r32_ffn_wise --pairs v26_r32_ffn_bestep:v24_lora_r8_qkv --pairs v27_head16_ens:v22_posneg_scr \
  --pairs v27_head16_ens:v24_lora_r8_qkv --pairs v27_head16_ens:v26_r32_ffn_bestep

# the six scalar features v2.7 dropped: 192d vs 186d frozen head; cross-run
run --oof "$ABL/scalars_192d/oof_predictions_scalars192.tsv" --oof-b "$ABL/clean_186d/oof_predictions_clean186.tsv" --report "$O/scalars6_192d_vs_186d.txt" \
  --table v27_head16_ens --table v27_ens_head_lora --table v27_lora_r16_qkv_ffn \
  --pairs v27_head16_ens:v27_head16_ens --pairs v27_ens_head_lora:v27_ens_head_lora --pairs v27_lora_r16_qkv_ffn:v27_lora_r16_qkv_ffn

# the L12 feature tap (Stage-A pilot, 2 folds): 186d vs 152d
run --oof "$R2/pilot_stage_a_v2_7/oof_predictions_v2_7.tsv" --report "$O/l12_tap_pilot.txt" \
  --table v27_head16_152d_ens --table v27_head16_186d_ens --table v27_head16_152d_best --table v27_head16_186d_best \
  --pairs v27_head16_186d_ens:v27_head16_152d_ens --pairs v27_head16_186d_best:v27_head16_152d_best

# pilot -> main recipe (LayerNorm restored, un-starved Part-B extras, per-cell weights, uncapped pools): Part-B only
run --oof "$R2/pilot_stage_a_v2_7/oof_predictions_v2_7.tsv" --folds 0 --no-w55 --oof-b "$ABL/clean_186d/oof_predictions_clean186.tsv" --report "$O/pilot_to_main_recipe_pb.txt" \
  --table v27_head16_152d_ens --table v27_head16_186d_ens \
  --pairs v27_head16_ens:v27_head16_186d_ens
run --oof "$R2/pilot_stage_a_v2_7/oof_predictions_v2_7.tsv" --folds 0 --no-w55 --oof-b "$ABL/scalars_192d/oof_predictions_scalars192.tsv" --report "$O/pilot_to_192d_pb.txt" \
  --table v27_head16_152d_ens --table v27_head16_186d_ens \
  --pairs v27_head16_ens:v27_head16_186d_ens

echo "done: $(ls "$O"/*.txt | wc -l) reports in $O"
