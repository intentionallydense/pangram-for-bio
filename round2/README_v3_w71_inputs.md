# PerTokenDetector v3 Unified Wave 2–7.1 Training Inputs & Matched-Family Catalog

Built deterministically and independently leak-verified by `round2/build_v3_w71_training_inputs.py`.
Non-destructive: all prior v2.7/v3 manifests and synthetic FASTAs remain untouched.

## Generated Artifacts
1. `round2/w55_train_leak_exclusions_v3.tsv` — **`1,483`** rows (`939` prior W5.5-mine/Wave-6 + **`544`** newly flagged Wave-7.1 Track-3 seqs hitting `w55_holdout_clean_lt25.fasta` at `>=25%-ID`, holdout `cov >= 0.50`, `-s 7.5 -e 1e-2`).
2. `round2/w71_zymctrl_ql_keep_manifest.tsv` — **`1,881`** rows balancing Wave-7.1 `zymctrl_base` + `zymctrl_fulldist` against `natural_strata_12k.fasta` (`med=235 aa`).
3. `round2/matched_family_pairs_v3_w71.tsv` — **`73,190`** total synthetic rows across Waves 1–7.1 (**`25,094`** `clean_all_folds_pair=1` pairs; exact 30-column v3 schema).
4. `round2/natural_matched_family_v3_w71.fasta` — **`24,467`** deduplicated clean matched-family naturals (`0` orphans, `0` missing SHAs, `0` `aux_v26_strict_exclusions` hits, `med_len=227.0` aa, `mean_len=242.6` aa).
   - Origins: `{'aux_v26': 12890, 'v3_matched': 9976, 'w71_netnew': 486, 'w71_track3': 1115}` (includes ONLY paired `W71NetNew` targets — never the unpaired/drifted targets).
   - Strata: `{'DarkMatter_Metagenomic': 8790, 'Excised_Domains': 926, 'Post2021_Temporal': 2060, 'Pre2021_InDist': 12691}`

## Independent Post-Write MMseqs2 Verification (`-s 7.5 -e 5e-2 --min-seq-id 0.25 --max-seqs 5000`, bidirectional)
- `natural_matched_family_v3_w71.fasta` vs `natural_strata_12k.fasta`: **`0` hits**
- `natural_matched_family_v3_w71.fasta` vs `sprot_viral_holdout_ref.fasta`: **`0` hits**
- `natural_matched_family_v3_w71.fasta` vs `w55_holdout_clean_lt25.fasta`: **`0` hits**
- `load_matched_family_catalog` round-trip check: **PASSED** (`25,094` unique syn SHAs -> `24,467` unique nat SHAs, `0` orphans, `0` missing).
- Borderline `-e 5e-2` hygiene audit on Wave-7 + Wave-7.1(Tracks 1+2) naturals (originally screened at `-e 1e-2`): dropped `{'wave7_e5e2_dropped': 640, 'wave71_t12_e5e2_dropped': 127, 'unified_polish_p1': 10}` rows from `clean_all_folds_pair=1` so the unified FASTA achieves strict 0-hit cleanliness at `-e 5e-2`.

## ZymCTRL Wave-7.1 `Q(L)` Length-Balance Manifest (`w71_zymctrl_ql_keep_manifest.tsv`)
| Cell | Prior Elig N (med) | W7.1 Raw N (med) | Before Comb N / med / KS / L-AUC | W7.1 Kept / Drop (W5.5 excl) | After Comb N / med / KS / L-AUC |
| :--- | ---: | ---: | :---: | :---: | :---: |
| `zymctrl_base` | 199 (206.0) | 936 (298.5) | 1,135 / 290.0 / `0.2612` / `0.6193` | **246** / 690 (77) | **445** / 218.0 / **`0.0999`** / **`0.5003`** |
| `zymctrl_fulldist` | 818 (229.0) | 945 (282.0) | 1,763 / 265.0 / `0.1519` / `0.5662` | **514** / 431 (43) | **1,332** / 229.0 / **`0.1000`** / **`0.5036`** |

## Unified Manifest Breakdown by Wave (`matched_family_pairs_v3_w71.tsv`)
| Wave | Total Rows | Train-Excluded | Clean 1:1 Pairs |
| :--- | ---: | ---: | ---: |
| `round2` | 5,889 | 0 | 2,182 |
| `pilot` | 200 | 0 | 4 |
| `wave3` | 2,200 | 4 | 211 |
| `wave4` | 1,965 | 0 | 697 |
| `wave5` | 5,048 | 0 | 1,622 |
| `wave55` | 17,883 | 454 | 3,050 |
| `wave6` | 16,373 | 485 | 2,671 |
| `wave7` | 12,285 | 118 | 11,527 |
| `wave71` | 11,347 | 1,545 | 3,130 |

## Track-3 Wave-7.1 Audit (10 FASTAs, 9,385 Seqs)
| Cell | Total | Excluded (W5.5 / Q(L)) | Active Elig | Clean 1:1 Pairs | De Novo (`no_nat`) | Drop `nat12k` | Drop `syn12k` | Drop `viral` | Drop `w55h` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dplm2_650m_uncond` | 840 | 47 | 793 | 312 | 66 | 180 | 90 | 119 | 26 |
| `dplm2_650m_uncond_soft` | 877 | 48 | 829 | 299 | 131 | 212 | 76 | 84 | 27 |
| `progen2_xlarge_base` | 1,194 | 117 | 1,077 | 229 | 406 | 157 | 175 | 79 | 31 |
| `rita_xl_base` | 916 | 44 | 872 | 88 | 651 | 42 | 49 | 24 | 18 |
| `rita_m_base` | 918 | 36 | 882 | 55 | 714 | 50 | 36 | 18 | 9 |
| `progen3_762m_uncond` | 919 | 93 | 826 | 100 | 528 | 81 | 71 | 32 | 14 |
| `poet2_uncond` | 920 | 4 | 916 | 0 | 899 | 1 | 15 | 0 | 1 |
| `dayhoff_170m_uncond` | 920 | 35 | 885 | 16 | 778 | 34 | 38 | 13 | 6 |
| `zymctrl_base` | 936 | 690 | 246 | 87 | 111 | 20 | 15 | 5 | 8 |
| `zymctrl_fulldist` | 945 | 431 | 514 | 109 | 327 | 31 | 23 | 14 | 10 |

## Reproduction Command
```bash
/home/iodide/projects/pangram-bio/.venv/bin/python /home/iodide/projects/pangram-bio/round2/build_v3_w71_training_inputs.py --zymctrl-max-ks-base 0.100 --zymctrl-max-ks-fulldist 0.100
```
