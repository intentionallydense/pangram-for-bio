---
license: mit
tags:
  - protein-language-model
  - biosecurity
  - synthetic-protein-detection
  - benchmark
  - evaluation
---

# ProteinLens `v4.4` — Complete Evaluation Scores & Out-of-Fold Predictions

Unified, zero-leakage evaluation archive for the **ProteinLens `v4.4`** synthetic-vs-natural protein detection suite (`split_sha256 = cbdd01a5dedb3ea1af9c770485ee83ab41ca97f992ef5ba0ae4eac469720715d`, `5` `<25%`-ID homology-clustered CV folds, `99,543` out-of-fold evaluation rows across `31` generative model cells × `4` natural protein strata — **numeric scores & metadata only, no raw sequences**).

### Companion Model Repositories
* Flagship ESM-2 3B: [`sylvestris/proteinlens-esm2-3b-v44`](https://huggingface.co/sylvestris/proteinlens-esm2-3b-v44)
* Flagship ESMC-600M: [`sylvestris/proteinlens-esmc-600m-v44`](https://huggingface.co/sylvestris/proteinlens-esmc-600m-v44)
* Causal ProGen3-3B: [`sylvestris/proteinlens-progen3-3b-v44`](https://huggingface.co/sylvestris/proteinlens-progen3-3b-v44)
* Baseline ESM-2 650M: [`sylvestris/proteinlens-esm2-650m-v44`](https://huggingface.co/sylvestris/proteinlens-esm2-650m-v44)

---

## 5-Fold Cross-Validation Master Leaderboard (`v4.4`, Strict Unweighted OOB-Z)

| Model / Ensemble | 5-Fold `CB pAUC@2%(bal)` | `TPR@1%(bal)` | `TPR@1%(maxS)` | `Neut-19` | `NonESM` | `Struct` | `Homol` | `DarkFPR` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ProGen3-3B Frozen` | `0.6789 ± 0.0019` | `38.65%` | `33.50%` | `0.6376` | `0.6457` | `0.7759` | `0.5277` | `1.80%` |
| `ESM-2 650M Frozen` | `0.7292 ± 0.0108` | `49.21%` | `42.76%` | `0.7059` | `0.7094` | `0.8233` | `0.5522` | `2.08%` |
| `ESM-2 650M LoRA r=8` | `0.7316 ± 0.0067` | `49.53%` | `41.15%` | `0.7117` | `0.7157` | `0.8018` | `0.5543` | `2.24%` |
| `ESM-2 3B Frozen` | `0.7416 ± 0.0051` | `51.86%` | `43.90%` | `0.7197` | `0.7247` | `0.8333` | `0.5626` | `2.07%` |
| `ESMC-600M Frozen` | `0.7449 ± 0.0071` | `52.01%` | `45.59%` | `0.7165` | `0.7238` | `0.8321` | `0.5608` | `2.08%` |
| `ESMC-600M LoRA r=8` | `0.7472 ± 0.0054` | `51.97%` | `45.42%` | `0.7194` | `0.7263` | `0.8209` | `0.5631` | `2.13%` |
| **`ESM-2 3B LoRA r=4`** | **`0.7554 ± 0.0091`** | **`53.96%`** | `45.22%` | **`0.7378`** | **`0.7427`** | `0.8172` | **`0.5707`** | `2.31%` |
| Prior 5-Way SOTA *(650M+P3+ESMC)* | `0.7823 ± 0.0071` | `59.49%` | `50.97%` | `0.7546` | `0.7617` | `0.8625` | `0.5684` | `2.57%` |
| **`5-Way SOTA (ESM-2 3B+P3+ESMC)`** | **`0.7972 ± 0.0073`** | **`62.35%`** | **`53.28%`** | **`0.7698`** | **`0.7775`** | **`0.8754`** | **`0.5766`** | **`2.57%`** |

## Contents
* `all_arms_oof_v44.tsv` — Single aligned `99,543`-row TSV across all 5 folds with raw logits and strict OOB-Z scores for all 8 five-fold arms plus `sota_5way_z` and `old_5way_z`.
* `summary_5fold_and_gen7.json` — Complete 5-fold metrics (including 31 per-cell scores and 4 per-stratum natural FPRs) plus all 7 Fold-0 zero-shot generalization protocols across every arm and the 5-Way SOTA.
* `arms/<model>/` — Original per-arm OOF prediction TSVs, text reports, and JSON summaries for all 7 five-fold arms plus the Fold-0 `ankh3_lora` and `progen3_lora` pilots.
* `lockbox/option1_unseen_gen/` — **Option-1 Frontier Unseen-Generator Lockbox** (8/8 brand-new unseen generators, dual-view `RAW_NONVIRAL` vs strict `<25%`-ID `CLEAN_LT25`, numeric scores, reports, and pre-registered spec).
* `lockbox/option3_regimes/` — **Option-3 Held-Out Decoding Regimes & `>500 aa` Length-Extrapolation Lockbox** (3,000 in-range naturals + 1,500 long `[501..1000 aa]` naturals + 35 synthetic tracks at `max_len=512` and `max_len=1022`).

---

## Prospective Lockbox Evaluations (Frozen `5-Way SOTA`, Frozen `v4.4` OOF `q99 = +2.116277`)

### 1. Option-1: 8/8 Brand-New Unseen Generators (`N_nat = 3,000`, 3-Stratum)

| Unseen Generator | Paradigm | `N_raw → N_cln` | `RAW` pAUC@2% (TPR@1%) | `CLEAN <25%` pAUC@2% (TPR@1%) | Δ (`CLN−RAW`) | Swiss-Prot-Only pA2 |
|---|---|---:|---:|---:|---:|---:|
| `boltzgen_denovo` | All-atom co-diffusion + BoltzIF | `122 → 97` | **`0.9949` (`99.2%`)** | **`0.9989` (`100.0%`)** | `+0.0040` | `0.9972` |
| `soluble_mpnn` | SolubleMPNN inverse folding (`T=0.2`) | `278 → 225` | **`0.9741` (`96.0%`)** | **`0.9710` (`95.6%`)** | `-0.0031` | `0.9839` |
| `ligand_mpnn` | LigandMPNN all-atom IF (`T=0.2`) | `281 → 237` | **`0.9542` (`92.9%`)** | **`0.9540` (`92.8%`)** | `-0.0001` | `0.9680` |
| `frame2seq` | One-shot invariant-point MLM (`T=0.5`) | `284 → 252` | **`0.8411` (`70.1%`)** | **`0.8424` (`70.2%`)** | `+0.0014` | `0.8829` |
| `progen3_3b` | 4× scale AR + self-family stress test | `249 → 177` | **`0.7652` (`57.0%`)** | **`0.7838` (`60.5%`)** | `+0.0186` | `0.8134` |
| `prostt5_invfold` | 3B T5 seq2seq (`Foldseek 3Di → AA`) | `269 → 210` | **`0.7319` (`50.9%`)** | **`0.7236` (`49.0%`)** | `-0.0083` | `0.7729` |
| `proteinglm_3b_clm` | 3B 2D-RoPE GLM-AR (`T=0.95, p=0.95`) | `274 → 215` | **`0.7233` (`47.4%`)** | **`0.7214` (`47.0%`)** | `-0.0019` | `0.7825` |
| `profam_1_homolog` | Unseen Llama protein-family LM | `181 → 178` | `0.5175` (`5.0%`) | `0.5179` (`5.1%`) | `+0.0004` | `0.5256` |
| **Macro (all 8)** | — | `1,938 → 1,591` | **`0.8128` (`64.8%`)** | **`0.8141` (`65.0%`)** | **`+0.0013`** | **`0.8408`** |
| **Macro (7 non-homolog)** | — | `1,757 → 1,413` | **`0.8550` (`73.4%`)** | **`0.8564` (`73.6%`)** | **`+0.0014`** | **`0.8858`** |

*Calibration & key boundary notes:* Frozen `v4.4` `q99` (`+2.116277`) holds **`0.97%` balanced FPR** on the 3,000 fresh lockbox naturals (`Pre2021 0.50%`, `Post2021 0.40%`, `DarkMatter 2.00%`) and delivers **`64.58%` TPR@v44-q99** (`RAW`) / **`64.76%`** (`CLEAN`). Unseen protein-family-conditioned homolog generators (`profam_1_homolog`, `0.5175` / `5.0%` TPR@1%) remain an explicit blind spot at 1% FPR.

### 2. Option-3: Held-Out Decoding Regimes, 50% Hybrids & `>500 aa` Length Extrapolation

| Track | Cells | `5-Way SOTA` Macro pAUC@2% | `TPR@1%(LB)` | `TPR@v44-q99` | Natural FPR@v44-q99 |
|---|---:|---:|---:|---:|---:|
| Fresh held-out decoding regimes (`[50..500 aa]`) | 8 | **`0.8212`** | `66.93%` | `66.45%` | `0.97%` (`3,000` 3-stratum nat) |
| Fresh 50% hybrid / partial redesign (`[50..500 aa]`) | 2 | **`0.6490`** | `32.93%` | `32.93%` | `0.97%` (`3,000` 3-stratum nat) |
| Untouched `sequences_pilot/` `<25%`-ID | 19 | **`0.7799`** | `58.44%` | `58.01%` | `0.97%` (`3,000` 3-stratum nat) |
| `>500 aa` length extrapolation (`max_len=512` shipped) | 6 | **`0.9448`** | `90.27%` | `87.25%` | `0.53%` (`1,500` Swiss-Prot long)* |
| `>500 aa` length extrapolation (`max_len=1022` full) | 6 | **`0.9692`** | `94.69%` | `91.67%` | `0.40%` (`1,500` Swiss-Prot long)* |

*\*Note on `>500 aa` controls:* Long natural controls (`[501..1000 aa]`) are Swiss-Prot only (no `DarkMatter` metagenomic stratum), which explains the lower `0.40–0.53%` FPR relative to the 3-stratum in-range panel. Note also that the legacy `esm2-650m` release exhibits elevated FPR on `>500 aa` sequences (`9.7–37.7%`) due to a `bfloat16` RoPE inference mismatch; the flagship `5-Way SOTA` (`ESM-2 3B + ESMC-600M + ProGen3-3B`) is completely unaffected (`0.40–0.53%` FPR).

