# Full-Dataset Forensic Confounder Audit (`round2/audit_full_dataset_confounders.py`)

Audits **all active synthetic waves (Waves 2–7.1: 72,990 sequences across 91 FASTAs / 31 canonical cells; pre-W7.1 baseline Waves 2–7: 61,643 sequences across 74 FASTAs / 31 canonical cells)** and **all active natural pools (47,125 total rows / 45,385 unique across `Nat12k`, `AuxV26`, `MatchedV3`, and Track 2 `W71NetNew` ProtMamba targets)**, plus legacy hygiene checks on Round 1 (`sequences/`) and Pilot (`round2/sequences_pilot/`), and directly correlates discovered confounders against actual `v2.7` out-of-fold predictions (`round2/oof_predictions_v2_7.tsv`, `round2/wave55_stress_predictions_v2_7.tsv`).

## Inputs
- Active synthetics: `sequences_round2/`, `sequences_wave3/`, `sequences_wave4_filtered/`, `sequences_wave5_filtered/`, `sequences_wave55_filtered/`, `sequences_wave6_filtered/`, `sequences_wave7_filtered/` (+ `w7_matched_pairs.tsv`), and `sequences_wave71_filtered/` (+ `w71_matched_pairs.tsv`)
- ProtMamba `Q(L)`-balance keep manifest: `round2/w7_protmamba_ql_keep_manifest.tsv`
- Legacy hygiene scan: `sequences/`, `round2/sequences_pilot/`
- Active naturals: `round2/natural_strata_12k.fasta`, `round2/natural_aux_hardmine_v26.fasta`, `round2/natural_matched_family_v3.fasta`, and Track 2 net-new `W71U50_*` targets in `round2/inputs_cache/wave71/w71_protmamba_nat_targets.fasta`
- Trained detector OOF scores: `round2/oof_predictions_v2_7.tsv`, `round2/wave55_stress_predictions_v2_7.tsv`, `round2/w55_holdout_clean_lt25.fasta`

## Outputs

### Post-Wave 7.1 (W2–W7.1, default / `--include-w71`)
- `round2/full_dataset_confounders_w71_report.txt` — full 10-module tabular report (Modules A–J, including per-cell before/after counts, structure-cell stratum coverage, `Q(L)`-balanced ProtMamba manifest audit, W7.1 length-fix before/after comparison, W7 + W7.1 1:1 matched-pair audits, and 31-cell surface confounder deepdive)
- `round2/full_dataset_confounders_w71_summary.json` — structured metrics from Modules A–J
- `round2/full_dataset_confounders_w71_deepdive.json` — per-cell 96d-HGB & confounder profile across all 31 canonical cells + length-controlled partial Spearman correlations with `v27_ens_head_lora`

### Pre-Wave 7.1 Baseline (W2–W7, `--w2-w7-only`, preserved untouched)
- `round2/full_dataset_confounders_report.txt`
- `round2/full_dataset_confounders_deepdive.json`

## Reproduction
```bash
# Post-Wave 7.1 full audit (default; writes full_dataset_confounders_w71_* without overwriting W2–W7 baseline)
/home/iodide/projects/pangram-bio/.venv/bin/python -u /home/iodide/projects/pangram-bio/round2/audit_full_dataset_confounders.py --include-w71

# Pre-Wave 7.1 baseline reproduction (Waves 2–7 only)
/home/iodide/projects/pangram-bio/.venv/bin/python -u /home/iodide/projects/pangram-bio/round2/audit_full_dataset_confounders.py --w2-w7-only
```
