# v3 Unified 1:1 Matched-Family Natural Counterpart Dataset (Conditioned + Unconditional)

Built deterministically by `round2/build_matched_family_negatives_v3.py`.
All existing FASTAs and v2.7 artifacts (`matched_family_pairs_v27.tsv`, `natural_matched_family_v27.fasta`) are untouched.

## Headline Summary
- **Total synthetics audited (Waves 1–6, 66 FASTAs):** `49,558` (`45,933` active train-eligible: `14,358` conditioned + `31,575` unconditional).
- **Unified clean 1:1 matched-family pairs:** **`10,447` / `45,933` (`22.7%`)**
  - **Conditioned (Waves 1–6, preserved from v2.7):** `9,614` / `14,358` (`67.0%`)
  - **Unconditional (Waves 1–6, MMseqs2 `>=25%-ID`, `cov >= 0.50`):** **`833` / `31,575` (`2.6%`)** (median pairwise `fident = 0.427`; net-new vs `aux_v26`: `341`)
  - **Unconditional genuinely de novo (`<25%-ID` / `cov < 0.50`, clean unpaired positives):** `27,562` / `31,575` (`87.3%`)
  - **Unconditional colliding with eval sets (dropped from pairing):** `nat12k=1,240`, `syn12k=1,073`, `viral=556`, `w55h=311`
- **Unique clean matched naturals written (`round2/natural_matched_family_v3.fasta`):** **`9,986`** (`+766` net-new vs v2.7's `9,220`; `0` orphans; median len `222.0` aa, mean `239.6` aa)
  - Unified strata: `{'DarkMatter_Metagenomic': 512, 'Excised_Domains': 13, 'Post2021_Temporal': 549, 'Pre2021_InDist': 8912}`
  - Net-new unconditional-only matched naturals by stratum: `{'DarkMatter_Metagenomic': 18, 'Excised_Domains': 13, 'Post2021_Temporal': 50, 'Pre2021_InDist': 685}`

## Independent Post-Write MMseqs2 Verification (`-s 7.5 -e 5e-2 --max-seqs 5000`, bidirectional `fident >= 0.25`)
- `natural_matched_family_v3.fasta` vs `natural_strata_12k.fasta`: **`0` hits**
- `natural_matched_family_v3.fasta` vs `sprot_viral_holdout_ref.fasta`: **`0` hits**
- `natural_matched_family_v3.fasta` vs all `2,682` W5.5 holdout synthetics: **`0` hits**

## Per-Cell Coverage Audit: Unconditional Synthetics (Active Train-Eligible)
| Cell | Train-Elig | Clean 1:1 Matched | Match Rate | Net-New (not in aux26) | De Novo (`no_nat`) | Drop `nat12k` | Drop `syn12k` | Drop `viral` | Drop `w55h` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `EvoDiff` | 5,096 | 8 | 0.2% | 2 | 5,007 | 15 | 48 | 12 | 6 |
| `ProtGPT2` | 1,000 | 40 | 4.0% | 15 | 770 | 77 | 68 | 28 | 17 |
| `dayhoff_170m_fulldist` | 3,583 | 21 | 0.6% | 4 | 3,405 | 46 | 78 | 19 | 14 |
| `dayhoff_170m_uncond` | 200 | 5 | 2.5% | 1 | 169 | 10 | 8 | 6 | 2 |
| `dplm2_650m_uncond` | 197 | 58 | 29.4% | 17 | 8 | 60 | 23 | 31 | 17 |
| `dplm2_650m_uncond_soft` | 420 | 113 | 26.9% | 55 | 73 | 92 | 43 | 58 | 41 |
| `dplm_150m_base` | 1,267 | 48 | 3.8% | 17 | 932 | 101 | 125 | 41 | 20 |
| `dplm_650m_base` | 1,719 | 48 | 2.8% | 25 | 1,441 | 89 | 87 | 37 | 17 |
| `evo_38m_base` | 1,387 | 0 | 0.0% | 0 | 1,355 | 7 | 22 | 3 | 0 |
| `evo_640m_qlfix` | 1,792 | 0 | 0.0% | 0 | 1,761 | 3 | 22 | 2 | 4 |
| `pg2_fulldist_clean` | 3,939 | 81 | 2.1% | 31 | 3,472 | 139 | 153 | 62 | 32 |
| `poet2_fulldist` | 4,544 | 0 | 0.0% | 0 | 4,508 | 2 | 30 | 2 | 2 |
| `poet2_uncond` | 200 | 0 | 0.0% | 0 | 197 | 1 | 2 | 0 | 0 |
| `progen2_large_fulldist` | 1,304 | 55 | 4.2% | 19 | 979 | 107 | 91 | 40 | 32 |
| `progen2_xlarge_base` | 1,216 | 204 | 16.8% | 85 | 495 | 241 | 133 | 102 | 41 |
| `progen3_762m_fulldist` | 1,554 | 53 | 3.4% | 19 | 1,309 | 94 | 43 | 37 | 18 |
| `progen3_762m_uncond` | 200 | 21 | 10.5% | 14 | 112 | 26 | 17 | 16 | 8 |
| `rita_m_base` | 200 | 6 | 3.0% | 5 | 146 | 18 | 11 | 13 | 6 |
| `rita_xl_base` | 199 | 9 | 4.5% | 6 | 148 | 17 | 13 | 6 | 6 |
| `rita_xl_fulldist` | 1,558 | 63 | 4.0% | 26 | 1,275 | 95 | 56 | 41 | 28 |

## Per-Cell Coverage Audit: Conditioned Synthetics (Preserved from v2.7)
| Cell | Train-Elig | Clean 1:1 Matched | Match Rate | Net-New (not in aux26) | No Nat | Drop `nat12k` | Drop `syn12k` | Drop `viral` | Drop `w55h` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ESM-3_Open` | 889 | 460 | 51.7% | 290 | 0 | 227 | 60 | 65 | 77 |
| `ESM-IF1` | 2,132 | 1,425 | 66.8% | 899 | 18 | 291 | 85 | 205 | 108 |
| `ProteinMPNN` | 1,000 | 567 | 56.7% | 348 | 6 | 227 | 31 | 94 | 75 |
| `Saprot` | 1,000 | 524 | 52.4% | 301 | 3 | 231 | 80 | 87 | 75 |
| `dayhoff_3b_homolog` | 2,023 | 1,535 | 75.9% | 787 | 2 | 158 | 34 | 171 | 123 |
| `dplm2_650m_invfold` | 200 | 110 | 55.0% | 70 | 1 | 44 | 13 | 16 | 16 |
| `poet2_homolog` | 2,119 | 1,593 | 75.2% | 868 | 1 | 148 | 34 | 190 | 153 |
| `poet2_struct` | 1,633 | 1,254 | 76.8% | 664 | 8 | 144 | 20 | 102 | 105 |
| `protmamba_qlfix` | 2,345 | 1,808 | 77.1% | 883 | 0 | 161 | 47 | 183 | 146 |
| `zymctrl_base` | 199 | 79 | 39.7% | 45 | 59 | 25 | 26 | 6 | 4 |
| `zymctrl_fulldist` | 818 | 259 | 31.7% | 125 | 416 | 66 | 41 | 25 | 11 |

## Reproduction Command
```bash
/home/iodide/projects/pangram-bio/.venv/bin/python /home/iodide/projects/pangram-bio/round2/build_matched_family_negatives_v3.py
```
