# v2.6 run diagnosis (`diagnose_run.py` -> `diagnose_v2_6_report.txt`)

Post-mortem of the v2.6 Vast run of 2026-11-21 (`vast_v26_runner.log`: `--folds 0 --skip-loao --skip-final-prod`,
`lora_r32_qkv` on cuda:0 || `lora_r32_qkv_ffn` on cuda:1, 6342 s). Written 2026-11-23.

## The script

`round2/diagnose_run.py` reads only what a run leaves in the repo and needs no GPU, network or extra packages:

```bash
.venv/bin/python round2/diagnose_run.py            # v2.6 defaults; ~90 s; writes round2/diagnose_v2_6_report.txt
.venv/bin/python round2/diagnose_run.py --report "" # stdout only
```

* **Inputs:** `round2/oof_predictions_<ver>.tsv`, `round2/wave55_stress_predictions_<ver>.tsv`, the aux-natural pools
  (`natural_aux_hardmine_v26.fasta`, `natural_aux_hardmine_pool.fasta`), `sequences_wave{5,55,6}_filtered/*.fasta`,
  and (section 7 only) the trainer module `train_lora_detector_v2_6.py`.
* **Output:** one text report (10 numbered sections). MMseqs2 scratch goes to a `/tmp/pangram_diag_*` dir.
* **For a later run:** `--ver v2_7 --cur <winner> --prev <this run's winner> --frozen <head> --init <head> --aux-pool NAME=PATH ... --budgets-module <trainer>`.
  Mode names must exist as `logit_<mode>` columns in both TSVs.

| section | question |
| :-- | :-- |
| 1 | do the report's headlines reproduce from the TSVs? |
| 2 | how large is one "point" on one fold? (paired bootstrap over eval sequences) |
| 3 | per-cell paired change vs the previous winner, Part-B and W5.5 hold-out; which cells carry it |
| 4 | do eval synthetics have natural relatives in the training aux-natural pools, and does the change sit in those? |
| 5 | is the W5.5 hold-out really <25 %-ID to the synthetic training pools? |
| 6 | do Part-B eval sequences have relatives in Wave-6? |
| 7 | fold-0 synthetic budget per cell as configured (anchors + W5.5 + Wave-6 caps) vs available |
| 8 | LoRA winner vs the frozen head trained on the same data |
| 9 | length profile of natural FPR / TPR, natural-pool length distributions |
| 10 | logit ensembles of saved modes |

## What it found (fold 0 only; numbers are cell-balanced TPR @ 1 % pooled FPR unless stated)

1. **The Part-B "all-time high" is two 40-sequence cells.** `46.81% -> 49.04%` comes from `dplm_650m_base`
   (`22.5 -> 52.5`) and `dplm_150m_base` (`40.0 -> 75.0`), the two cells that received ~1,000-1,400 Wave-6 sequences.
   Without them `47.89% -> 48.02%`. Real same-generator learning, not evidence of generalisation.
2. **The W5.5 hold-out drop is real** (`35.12% -> 32.69%`, paired bootstrap `[-3.77, -1.09]`) and has two causes.
   * *Homolog cells, `-4.6` (p = 0.002).* The v2.6 aux-natural pool deliberately contains family members of the
     generator conditioning templates (0 % of homolog eval synthetics had a >=50 %-ID relative in the v2.2-v2.5 pool,
     9-10 % do now, and 22-30 % have a >=30 %-ID one). Hold-out homolog evaders **with** a 20-50 %-ID relative in the v2.6
     pool fell `44.7% -> 26.3%` (p = 0.001); those with no relative `17.9% -> 16.7%` (n.s.). So v2.5's homolog numbers
     were inflated by a family shortcut; ~18 % is the honest figure.
   * *EvoDiff, `-5.1` (p = 0.0005).* The run trained on 230 W5.5 + 230 Wave-6 EvoDiff evaders; v2.5 could use up to 800.
3. **"Uncapped" was capped.** The tiered budgets (`DEFAULT_V26_SYN_CELL_TOTAL_CAPS_FULL`) were on: 6,061 of 15,201 W5.5
   and 8,330 of 16,373 Wave-6 hard evaders were used (matches the log's `w55_syn=6061`, `w6_syn=8330`); 17,183 were left unused.
4. **LoRA no longer earns its stage.** Against `v26_head16_frozen` (same v2.6 data): Part-B pooled `46.8% = 46.8%`
   (162 vs 162 discordant); W5.5 pooled `32.0% vs 34.1%` (112 vs 170, p = 0.0007). Two frozen heads that differ only in
   epochs/seed (`head5_init`, `head16_frozen`) differ by 1.6 / 2.4 points - the same size as any LoRA effect here.
   The FFN arm's natural-tail overfit is unchanged from v2.5 (train `tau_nat +1.17` vs OOB `q99 +5.63` at epoch 5).
5. **Hold-out hygiene.** 160 of 2,682 hold-out evaders (6.0 %) have a >=25 %-ID relative among the training synthetics
   and score `~60%` vs `~31%`; without them W5.5 is `33.21%` (v2.5) / `30.87%` (v2.6). Equal in both versions, so the
   report header's "<25%-ID TO TRAIN SYN" overstates the hold-out's cleanliness by ~1.8-1.9 points.
6. **A logit average beats every single model:** `mean(v2.5-wise, v2.6-bestep, head16)` = Part-B `51.49%` (AUROC 0.940),
   W5.5 `36.55%` (AUROC 0.907). Chosen after seeing fold 0 - confirm on another fold/seed before relying on it.
7. **Checked and fine:** aux-pool lengths match the 12k (median 235 aa both), natural FPR shows no length trend
   (0-2.7 % per bin, i.e. 1-8 sequences), the DarkMatter tail is fixed (`CB@1%Dark 38.7% -> 47.7%`).

**Not done:** no retraining, one fold and one seed, no GPU ablations (learning rate / epochs / uncapped budgets).

## Provenance

* Run diagnosed: `round2/train_lora_detector_v2_6_report.txt`, `train_lora_v2_6_gpu.log`, `vast_v26_runner.log`.
* Identity searches: `round2/.natural_build/bin_x86_64/mmseqs/bin/mmseqs` `-s 7.5`; section 5 uses the pipeline's own
  screen settings (`-e 1e-2 --max-seqs 1000 -c 0.8 --cov-mode 0`), sections 4 and 6 use `>=50 / 80 %` query coverage.
* The W5.5 hold-out is re-derived with `train_pertoken_detector.load_wave55_auxiliary_pool(holdout_frac=0.15)` and asserted
  against the TSV before any identity join.
