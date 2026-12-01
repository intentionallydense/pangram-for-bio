# Held-Out Evaluation Set Health Audit (`audit_eval_set_health.py`)

Forensic pre-shootout audit of `pangram-bio`'s active held-out evaluation sets against the unified `v3 + add_bg` Waves 2–7.1 training mix (zero touch to viral or pilot lockbox files).

## Reproduction

```bash
/home/iodide/projects/pangram-bio/.venv/bin/python /home/iodide/projects/pangram-bio/round2/audit_eval_set_health.py --threads 16 --bootstrap-b 1500
```

## Inputs (Read-Only)
- Exact `v3 + add_bg` Fold-0 dataset & split via `round2/train_pangram_lora_shootout.py` (`load_v3_dataset`, `prepare_fold_or_loao_split`):
  - `round2/natural_strata_12k.fasta`
  - `round2/natural_aux_hardmine_v26.fasta`, `round2/aux_v26_strict_exclusions.tsv`
  - `round2/matched_family_pairs_v3_w71.tsv`, `round2/natural_matched_family_v3_w71.fasta`
  - `round2/w55_holdout_clean_manifest.tsv`, `round2/w55_train_leak_exclusions_v3.tsv`
  - `round2/w7_protmamba_ql_keep_manifest.tsv`, `round2/w71_zymctrl_ql_keep_manifest.tsv`
  - Synthetic pools: `sequences_round2/`, `sequences_wave3/`, `sequences_wave4_filtered/`, `sequences_wave5_filtered/`, `sequences_wave55_filtered/`, `sequences_wave6_filtered/`, `sequences_wave7_filtered/`, `sequences_wave71_filtered/`
- Saved OOF & stress predictions:
  - `round2/oof_predictions_v3.tsv`
  - `round2/wave55_stress_predictions_v3.tsv`
- MMseqs2 binary: `round2/.natural_build/bin_x86_64/mmseqs/bin/mmseqs`

## Outputs
- [`round2/eval_set_health_report.txt`](/home/iodide/projects/pangram-bio/round2/eval_set_health_report.txt) — Full 6-module quantitative report (leakage, score inflation, natural exposure, Mini-LOAO cross-arch overlap, within-cell drift, weighted natural mix, OOB val health, stratified bootstrap CIs, and 4-backbone shootout MDEs).
- [`round2/eval_set_health_summary.json`](/home/iodide/projects/pangram-bio/round2/eval_set_health_summary.json) — Machine-readable summary JSON.
- [`round2/eval_set_health_visual.html`](/home/iodide/projects/pangram-bio/round2/eval_set_health_visual.html) — Summary visual dashboard of leakage, drift, and shootout power.
