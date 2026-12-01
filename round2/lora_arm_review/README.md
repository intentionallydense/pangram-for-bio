# LoRA-arm review (v2.4-v2.7), 2026-11-24

Paired comparison of the saved detector modes on the eval sequences they share, to answer:
does the FFN LoRA help, does the QKV LoRA help, and against what.

* Script: `round2/compare_modes_paired.py` (CPU only; reads the run's two prediction TSVs, nothing else).
* Runner: `round2/lora_arm_review/run_review.sh [BOOT_REPS]` (default 2000) regenerates the six per-run reports.
  The two version comparisons and the `diagnose_run` output are separate:

      A=round2/ablation_v2_7_fullhead; C="round2/compare_modes_paired.py --boot 2000"
      T="--table v24_lora_r8_qkv --table v25_r32_ffn_wise --table v26_r32_ffn_bestep --table v27_head16_ens"
      .venv/bin/python $C --oof $A/clean_186d/oof_predictions_clean186.tsv --w55 $A/clean_186d/wave55_stress_predictions_clean186.tsv \
          --report round2/lora_arm_review/v2_7recipe_vs_earlier_fold0.txt $T \
          --pairs v27_head16_ens:v26_r32_ffn_bestep --pairs v27_head16_ens:v25_r32_ffn_wise --pairs v27_head16_ens:v24_lora_r8_qkv \
          --pairs v27_ens_head_lora:v26_r32_ffn_bestep --pairs v27_lora_r16_qkv:v24_lora_r8_qkv
      .venv/bin/python $C --oof $A/scalars_192d/oof_predictions_scalars192.tsv --w55 $A/scalars_192d/wave55_stress_predictions_scalars192.tsv \
          --report round2/lora_arm_review/v2_7_192d_vs_earlier_fold0.txt $T \
          --pairs v27_head16_ens:v26_r32_ffn_bestep --pairs v27_head16_ens:v25_r32_ffn_wise --pairs v27_head16_ens:v24_lora_r8_qkv \
          --pairs v27_ens_head_lora:v26_r32_ffn_bestep

  On a loaded box set `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`; the whole review is ~10 min single-threaded.

## Reports

| file | run | folds |
| :-- | :-- | :-- |
| `v2_7_main.txt` | v2.7 main (186d head, r16 L12-32, LoRA from the 5-epoch head) | 0, 1 |
| `v2_7_ablation_scal192.txt` | `ablation_v2_7_fullhead/scalars_192d` (LoRA from the converged head) | 0 |
| `v2_7_ablation_clean186.txt` | `ablation_v2_7_fullhead/clean_186d` (LoRA from the converged head) | 0 |
| `v2_6.txt`, `v2_5.txt`, `v2_4.txt` | the earlier LoRA runs | 0 |
| `v2_7recipe_vs_earlier_fold0.txt` | v2.7's fold-0 frozen head and LoRA vs the v2.4/v2.5/v2.6 winners (all single fold-0 models, one metric) | 0 |
| `v2_7_192d_vs_earlier_fold0.txt` | same for the 192d frozen head | 0 |
| `diagnose_run_v2_7_output__pooled-fold-caution.txt` | `diagnose_run.py` output for v2.7; see the caveat in its banner | 0+1 pooled |

## How to read a report

* Section 1 reproduces the run's headline metrics from the TSVs (check before trusting the rest).
* Section 3 is the paired bootstrap: same eval sequences and the same resamples for both modes, so the delta is A - B.
  `[..]` is each mode's bootstrap mean (it should sit on the point estimate), the CI is on the difference, and `point`
  is the un-resampled difference.
* Metrics as in the trainers' reports: per Part-B cell and fold, pAUC@2% (sklearn) of the cell's eval synthetics against
  that fold's eval naturals and TPR at that fold's pooled 99th-percentile natural logit, unweighted mean over cells;
  clean (<25%-ID) Wave-5.5 hold-out likewise, per hold-out cell.
* The bootstrap covers eval sampling noise for the trained models on disk. It does not cover retraining (seed) variance,
  which for these heads is of the same order (two frozen heads differing only in seed/epochs: v2.4 +0.013 / +0.010,
  v2.5 -0.036 / -0.030 in Part-B / clean-hold-out pAUC@2%).

## Gotchas found while doing this

* `pAUC@2%` changed definition between the v2.6 and v2.7 reports (scikit-learn version on the GPU host). The same v2.6
  logits score 0.7229 in `train_lora_detector_v2_6_report.txt` and 0.7319 in the v2.7 report and here. Compare pAUC only
  within one report or within the two `*_vs_earlier_fold0.txt` files.
* `diagnose_run.py` pools folds under one threshold; for multi-fold runs use `compare_modes_paired.py`.
* The "FFN" arm is `out_proj + fc1 + fc2` on top of `q,k,v`; there has never been an FFN-only arm.
* The Wave-5.5 hold-out logits in a prediction TSV are averaged over all folds' models in that run, so the v2.7 main file
  holds a 2-model ensemble where the v2.4-v2.6 files hold one model. Comparing hold-out numbers across those files inflates
  v2.7 by ~+0.03 pAUC / +7 TPR points for free. The two fold-0 ablation runs re-run v2.7's fold-0 Stage A with one model, so
  the version comparisons above use them.
* The cross-fit ablation (`ablation_v2_7_crossfit/`) died on the host (`FAILED:REMOTE_PID_DEAD`, 2026-11-24 12:27Z)
  before Stage B produced checkpoints or a report; its question is still open.
