#!/usr/bin/env bash
# Paired LoRA-arm review (2026-11-24): FFN-vs-QKV, LoRA-vs-frozen-head, across v2.4-v2.7 and the two v2.7 full-head ablations.
# Writes one report per run into this directory. CPU only; ~1-2 min per run at 2000 bootstrap reps.
#
#   bash round2/lora_arm_review/run_review.sh [BOOT_REPS]     (default 2000)
#
# Question each pair answers (A:B, delta = A - B on identical eval sequences):
#   ffn:qkv                marginal effect of adding out_proj+fc1+fc2 LoRA on top of q,k,v LoRA
#   lora:head<..>_ens      marginal effect of the LoRA stage over the best frozen-backbone head on the same data
#   lora:head5_init        marginal effect of the LoRA stage over the head it was initialised from
#   head16_ens:head16_best value of averaging 3 frozen seeds (the cheap alternative to a LoRA stage)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R2="$(dirname "$HERE")"
PY="$R2/../.venv/bin/python"
BOOT="${1:-2000}"
CMP="$R2/compare_modes_paired.py"
ABL="$R2/ablation_v2_7_fullhead"

# ---- v2.7 main run: folds 0,1; r=16 L12-32; 3 seeds Stage A; LoRA from the 5-epoch head
"$PY" "$CMP" --ver v2_7 --boot "$BOOT" --report "$HERE/v2_7_main.txt" \
  --table v27_head16_best --table v27_head16_ens --table v27_head5_init --table v27_ens_head_lora \
  --table v27_lora_r16_qkv_bestep --table v27_lora_r16_qkv_ffn_bestep --table v27_lora_r16_qkv_wise --table v27_lora_r16_qkv_ffn_wise \
  --pairs v27_lora_r16_qkv_ffn:v27_lora_r16_qkv \
  --pairs v27_lora_r16_qkv:v27_head16_ens \
  --pairs v27_lora_r16_qkv_ffn:v27_head16_ens \
  --pairs v27_lora_r16_qkv:v27_head5_init \
  --pairs v27_lora_r16_qkv_ffn:v27_head5_init \
  --pairs v27_head16_ens:v27_head16_best \
  --pairs v27_ens_head_lora:v27_head16_ens \
  --pairs v27_lora_r16_qkv_bestep:v27_lora_r16_qkv \
  --pairs v27_lora_r16_qkv_ffn_bestep:v27_lora_r16_qkv_ffn \
  --pairs v27_lora_r16_qkv_wise:v27_lora_r16_qkv \
  --pairs "avg(v27_head16_ens,v27_lora_r16_qkv,v27_lora_r16_qkv_ffn):v27_ens_head_lora" \
  --pairs "avg(v27_lora_r16_qkv,v27_lora_r16_qkv_ffn):v27_head16_ens"

# ---- v2.7 full-head ablations (fold 0, 16-epoch Stage A, LoRA initialised from the converged head = head16_best = head5_init)
for arm in scalars_192d:scal192:scalars192 clean_186d:clean186:clean186; do
  IFS=: read -r dir tag suf <<<"$arm"
  "$PY" "$CMP" --oof "$ABL/$dir/oof_predictions_$suf.tsv" --w55 "$ABL/$dir/wave55_stress_predictions_$suf.tsv" \
    --boot "$BOOT" --report "$HERE/v2_7_ablation_$tag.txt" \
    --table v27_head16_best --table v27_ens_head_lora --table v27_lora_r16_qkv_ffn_wise --table v26_r32_ffn_bestep \
    --pairs v27_lora_r16_qkv_ffn:v27_lora_r16_qkv \
    --pairs v27_lora_r16_qkv:v27_head16_ens \
    --pairs v27_lora_r16_qkv_ffn:v27_head16_ens \
    --pairs v27_lora_r16_qkv:v27_head5_init \
    --pairs v27_lora_r16_qkv_ffn:v27_head5_init \
    --pairs v27_ens_head_lora:v27_head16_ens \
    --pairs "avg(v27_lora_r16_qkv,v27_lora_r16_qkv_ffn):v27_head16_ens"
done

# ---- v2.6 (fold 0): r=32 L16-32, 5 epochs; FFN arm only usable at its OOB-selected epoch 2
"$PY" "$CMP" --ver v2_6 --boot "$BOOT" --report "$HERE/v2_6.txt" \
  --table v26_head16_frozen --table v26_head5_init --table lora_r32_qkv_wise --table lora_r32_qkv_ffn_wise --table v24_lora_r8_qkv --table v25_r32_ffn_wise \
  --pairs lora_r32_qkv_ffn_bestep:lora_r32_qkv \
  --pairs lora_r32_qkv_ffn:lora_r32_qkv \
  --pairs lora_r32_qkv:v26_head16_frozen \
  --pairs lora_r32_qkv_ffn_bestep:v26_head16_frozen \
  --pairs lora_r32_qkv_wise:v26_head16_frozen \
  --pairs lora_r32_qkv_ffn_wise:v26_head16_frozen \
  --pairs lora_r32_qkv:v26_head5_init \
  --pairs lora_r32_qkv_ffn_bestep:v26_head5_init \
  --pairs v26_head16_frozen:v26_head5_init

# ---- v2.5 (fold 0): r=32 L16-32, 5 epochs; ffn_plus = L14-32 + re-weighted tail loss (logit scale blew up)
"$PY" "$CMP" --ver v2_5 --boot "$BOOT" --report "$HERE/v2_5.txt" \
  --table v24_head16_frozen --table v24_head5_init --table v25_head5_init --table v24_lora_r8_qkv \
  --table lora_r32_qkv_ffn_wise --table lora_r32_ffn_plus --table lora_r32_ffn_plus_wise \
  --pairs lora_r32_qkv_ffn:lora_r32_qkv \
  --pairs lora_r32_qkv_ffn_wise:lora_r32_qkv \
  --pairs lora_r32_ffn_plus:lora_r32_qkv \
  --pairs lora_r32_qkv:v24_head5_init \
  --pairs lora_r32_qkv_ffn_wise:v24_head5_init \
  --pairs lora_r32_qkv_ffn_wise:v24_head16_frozen \
  --pairs lora_r32_qkv:v24_head16_frozen \
  --pairs v24_head5_init:v24_head16_frozen \
  --pairs v25_head5_init:v24_head5_init

# ---- v2.4 (fold 0): r=8 L16-32, 5 epochs; frzhead = LoRA trained with the Stage-A head frozen
"$PY" "$CMP" --ver v2_4 --boot "$BOOT" --report "$HERE/v2_4.txt" \
  --table v24_head16_frozen --table v24_head5_init \
  --pairs lora_158d_frzhead:v24_head16_frozen \
  --pairs lora_158d_joint:v24_head5_init \
  --pairs lora_158d_wise:v24_head5_init \
  --pairs lora_158d_joint:v24_head16_frozen \
  --pairs lora_158d_joint:lora_158d_frzhead \
  --pairs v24_head5_init:v24_head16_frozen

echo "done: $(ls "$HERE"/*.txt | wc -l) reports in $HERE"
