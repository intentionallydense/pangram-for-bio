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
