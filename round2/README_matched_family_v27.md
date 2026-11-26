# v2.7 1:1 Matched-Family Natural Counterpart Dataset

Built deterministically by `round2/build_matched_family_negatives_v27.py`.
All existing FASTAs (`natural_strata_12k.fasta`, `natural_aux_hardmine_v26.fasta`, `sequences_*/*.fasta`) are completely untouched.

## Headline Summary
- **Total conditioned synthetics audited (Waves 1–6):** `15,309` (`14,358` active train-eligible; `747` W5.5 holdout; `204` excluded via `w55_train_leak_exclusions.tsv` / Wave-3 quarantine).
- **Clean 1:1 matched-family pairs (all-folds eval-safe, incl. `hits_syn_nat12k_ge25 == 0`):** **`9,614` / `14,358` (`67.0%`)**
  - Net-new families not already covered at `>=25%-ID` in `natural_aux_hardmine_v26.fasta`: **`5,280`**
  - Already had a `>=25%-ID` natural in `aux_v26`: `4,334`
- **Excluded from matched natural pool (preserving zero eval leakage):**
  - Template/counterpart hits `natural_strata_12k.fasta` at `>=25%-ID`: `1,722`
  - Synthetic itself hits `natural_strata_12k.fasta` at `>=25%-ID` (template safe): `454` (total train-elig synthetics hitting `nat12k`: `1,367`)
  - Template/counterpart hits `sprot_viral_holdout_ref.fasta` at `>=25%-ID`: `1,144`
  - Template/counterpart hits W5.5 holdout synthetics at `>=25%-ID`: `893`
  - No valid full-coverage (`cov >= 0.50`) natural found (ZymCTRL `<20%-ID` de-novo-like + low-complexity WTs): `531`
- **Unique clean matched naturals written (`round2/natural_matched_family_v27.fasta`):** **`9,220`** (`0` orphan naturals; median len `220.0` aa, mean `239.0` aa)
  - Strata: `{'DarkMatter_Metagenomic': 494, 'Post2021_Temporal': 499, 'Pre2021_InDist': 8227}`
- **Strict `aux_v26` exclusion list (`round2/aux_v26_strict_exclusions.tsv`):** `12` borderline `AuxNatV26_*` IDs caught at `--max-seqs 5000` (`nat12k=1`, `viral=11`).

## Independent Post-Write MMseqs2 Verification (`-s 7.5 -e 5e-2 --max-seqs 5000`, bidirectional `fident >= 0.25`)
- `natural_matched_family_v27.fasta` vs `natural_strata_12k.fasta`: **`0` hits**
- `natural_matched_family_v27.fasta` vs `sprot_viral_holdout_ref.fasta`: **`0` hits**
- `natural_matched_family_v27.fasta` vs all `2,682` W5.5 holdout synthetics: **`0` hits**

## Per-Cell Coverage Audit (Active Train-Eligible Conditioned Synthetics)
| Cell | Train-Elig | Clean 1:1 Matched | Coverage | Net-New (not in aux26) | Drop `nat12k` | Drop `syn12k` | Drop `viral` | Drop `w55h` | No Nat |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ESM-3_Open` | 889 | 460 | 51.7% | 290 | 227 | 60 | 65 | 77 | 0 |
| `ESM-IF1` | 2,132 | 1,425 | 66.8% | 899 | 291 | 83 | 205 | 108 | 20 |
| `ProteinMPNN` | 1,000 | 567 | 56.7% | 348 | 227 | 31 | 94 | 75 | 6 |
| `Saprot` | 1,000 | 524 | 52.4% | 301 | 231 | 79 | 87 | 75 | 4 |
| `dayhoff_3b_homolog` | 2,023 | 1,535 | 75.9% | 787 | 158 | 34 | 171 | 123 | 2 |
| `dplm2_650m_invfold` | 200 | 110 | 55.0% | 70 | 44 | 13 | 16 | 16 | 1 |
| `poet2_homolog` | 2,119 | 1,593 | 75.2% | 868 | 148 | 34 | 190 | 153 | 1 |
| `poet2_struct` | 1,633 | 1,254 | 76.8% | 664 | 144 | 20 | 102 | 105 | 8 |
| `protmamba_qlfix` | 2,345 | 1,808 | 77.1% | 883 | 161 | 47 | 183 | 146 | 0 |
| `zymctrl_base` | 199 | 79 | 39.7% | 45 | 25 | 23 | 6 | 4 | 62 |
| `zymctrl_fulldist` | 818 | 259 | 31.7% | 125 | 66 | 30 | 25 | 11 | 427 |

## Per-(Cell, Wave) Breakdown
| Cell | Wave | Cond | Train-Elig | Clean 1:1 Matched | Coverage | Drop `nat12k` | Drop `syn12k` | Drop `w55h` |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ESM-3_Open` | `round2` | `structure` | 889 | 460 | 51.7% | 227 | 60 | 77 |
| `ESM-IF1` | `round2` | `structure` | 1,000 | 589 | 58.9% | 208 | 37 | 55 |
| `ESM-IF1` | `wave55` | `structure` | 1,132 | 836 | 73.9% | 83 | 46 | 53 |
| `ProteinMPNN` | `round2` | `structure` | 1,000 | 567 | 56.7% | 227 | 31 | 75 |
| `Saprot` | `round2` | `structure` | 1,000 | 524 | 52.4% | 231 | 79 | 75 |
| `dayhoff_3b_homolog` | `wave4` | `homolog` | 186 | 122 | 65.6% | 17 | 3 | 24 |
| `dayhoff_3b_homolog` | `wave5` | `homolog` | 651 | 411 | 63.1% | 73 | 19 | 61 |
| `dayhoff_3b_homolog` | `wave55` | `homolog` | 605 | 474 | 78.3% | 39 | 5 | 36 |
| `dayhoff_3b_homolog` | `wave6` | `homolog` | 581 | 528 | 90.9% | 29 | 7 | 2 |
| `dplm2_650m_invfold` | `wave4` | `structure` | 200 | 110 | 55.0% | 44 | 13 | 16 |
| `poet2_homolog` | `wave4` | `homolog` | 185 | 129 | 69.7% | 15 | 2 | 21 |
| `poet2_homolog` | `wave5` | `homolog` | 626 | 383 | 61.2% | 73 | 11 | 78 |
| `poet2_homolog` | `wave55` | `homolog` | 775 | 601 | 77.5% | 39 | 13 | 48 |
| `poet2_homolog` | `wave6` | `homolog` | 533 | 480 | 90.1% | 21 | 8 | 6 |
| `poet2_struct` | `wave4` | `structure` | 200 | 117 | 58.5% | 43 | 3 | 19 |
| `poet2_struct` | `wave5` | `structure` | 330 | 192 | 58.2% | 67 | 3 | 35 |
| `poet2_struct` | `wave55` | `structure` | 503 | 373 | 74.2% | 30 | 8 | 41 |
| `poet2_struct` | `wave6` | `structure` | 600 | 572 | 95.3% | 4 | 6 | 10 |
| `protmamba_qlfix` | `wave4` | `homolog` | 197 | 122 | 61.9% | 22 | 5 | 27 |
| `protmamba_qlfix` | `wave5` | `homolog` | 640 | 402 | 62.8% | 65 | 24 | 62 |
| `protmamba_qlfix` | `wave55` | `homolog` | 628 | 479 | 76.3% | 38 | 8 | 44 |
| `protmamba_qlfix` | `wave6` | `homolog` | 880 | 805 | 91.5% | 36 | 10 | 13 |
| `zymctrl_base` | `wave3` | `enzyme` | 199 | 79 | 39.7% | 25 | 23 | 4 |
| `zymctrl_fulldist` | `wave3` | `enzyme` | 199 | 64 | 32.2% | 25 | 9 | 4 |
| `zymctrl_fulldist` | `wave5` | `enzyme` | 227 | 79 | 34.8% | 12 | 4 | 5 |
| `zymctrl_fulldist` | `wave55` | `enzyme` | 392 | 116 | 29.6% | 29 | 17 | 2 |

## Fold-Safe Trainer Integration Rules (DO NOT pass flat to `--aux-natural-fasta`!)
1. Join `matched_family_pairs_v27.tsv` with `natural_matched_family_v27.fasta` by `nat_seq_sha256` **inside each fold `f`**, admitting ONLY pairs where `clean_all_folds_pair == 1` AND `syn_seq_sha256` belongs to Fold `f`'s active training positives (after `filter_wave3_near_nat_90`, `w55_train_leak_exclusions.tsv`, and `oob_val_syn` carving).
2. Carve `oob_val_nat` strictly from `natural_aux_hardmine_v26.fasta` (after dropping `aux_v26_strict_exclusions.tsv` and any `AuxNatV26_*` hitting active Fold-`f` matched naturals or Fold-`f` eval/W5.5-holdout templates), and filter `oob_val_nat` against BOTH `train_nat` and `train_syn` at `>=25%-ID`.
3. Bypass `--aux-nat-caps` and `q99.7` pruning for admitted Fold-`f` matched naturals; recompute `1 / k_active_fold_f` dynamically per fold so each matched family keeps exact `50:50` weight parity (`sum(w_syn, F) == sum(w_nat, F)`), and normalize background `w_neg` per stratum.
4. When `--stage-b-crossfit` is enabled, co-assign matched `(syn, nat)` pairs to the same `S0`/`S1` half.

## Reproduction Command
```bash
/home/iodide/projects/pangram-bio/.venv/bin/python /home/iodide/projects/pangram-bio/round2/build_matched_family_negatives_v27.py
```
