# Clean `<25%-ID` Wave-5.5 Hold-Out Manifest & Bidirectional Train Exclusions

Built by [`build_clean_w55_holdout_manifest.py`](/home/iodide/projects/pangram-bio/round2/build_clean_w55_holdout_manifest.py) to fix the W5.5 hold-out leakage identified in the v2.6 post-mortem (`160/2,682 = 6.0%` hold-out sequences had a `>=25%-ID` relative among training synthetics under pipeline-default MMseqs2 settings) **without** mutating `sequences_wave55_filtered/*.fasta` or breaking `global_idx` parity with `v2.4` / `v2.5` / `v2.6` TSVs.

## Reproduction

```bash
.venv/bin/python round2/build_clean_w55_holdout_manifest.py
```

## Inputs

- `round2/natural_strata_12k.fasta`
- `sequences/`, `sequences_round2/`, `sequences_wave3/`, `sequences_wave4_filtered/`, `sequences_wave5_filtered/` (31 locked Part-B cells)
- `sequences_wave55_filtered/` (13 W5.5 cells split 85/15 by `base.load_wave55_auxiliary_pool(holdout_frac=0.15)`)
- `sequences_wave6_filtered/` (training-only hard-cell pool)
- MMseqs2 binary (`mmseqs` on PATH or `round2/.natural_build/bin_x86_64/mmseqs/bin/mmseqs`)

## Outputs

1. [`round2/w55_holdout_clean_manifest.tsv`](/home/iodide/projects/pangram-bio/round2/w55_holdout_clean_manifest.tsv):
   - One row per sequence in the canonical 2,682-seq W5.5 hold-out, keyed by `global_idx` and `seq_sha256`.
   - Records `is_clean_lt25_cov80` (MMseqs2 `-s 7.5 -e 1e-2 --min-seq-id 0.25 -c 0.80 --cov-mode 0`) and stricter `is_clean_lt25_cov50` (`-c 0.50 --cov-mode 2`) against ALL synthetic training pools (Part-B all folds, W5.5-mine, Wave-6).
2. [`round2/w55_holdout_clean_lt25.fasta`](/home/iodide/projects/pangram-bio/round2/w55_holdout_clean_lt25.fasta):
   - Strictly `<25%-ID` (`cov80`) subset FASTA of the W5.5 hold-out.
3. [`round2/w55_train_leak_exclusions.tsv`](/home/iodide/projects/pangram-bio/round2/w55_train_leak_exclusions.tsv):
   - Exact `seq_sha256` list of W5.5-mine and Wave-6 training sequences that hit ANY W5.5 hold-out sequence at `>=25%-ID` (`-c 0.50 --cov-mode 2`). Loaded automatically by `train_lora_detector_v2_7.py` to drop those candidates before mining/OOB splitting without shifting `global_idx`.
