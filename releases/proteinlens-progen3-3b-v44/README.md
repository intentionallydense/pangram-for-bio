---
license: mit
tags:
  - protein-language-model
  - progen3
  - biosecurity
  - synthetic-protein-detection
  - biology
---

# ProteinLens — ProGen3-3B Frozen (`v4.4`)

Cross-paradigm synthetic protein detector built on top of frozen [`Profluent-Bio/progen3-3b`](https://huggingface.co/Profluent-Bio/progen3-3b) (3B total / ~800M active Sparse-MoE causal autoregressive PLM, averaged bidirectionally `N->C` + `C->N` with exact 1-token causal shift) trained on the `v4.4` zero-leakage 5-fold benchmark (`31` synthetic generator cells × `4` natural strata).

This repository holds all **5 strict fold-local frozen-head checkpoints** (`L4 + L20 + L23`, `64` PCs/layer + geometry + `lm_head/logit2`, `d_in=222`, `3` seeds/fold, embedded PCA preprocessors and OOB calibration).

> **Why use this alongside [`sylvestris/proteinlens-esm2-650m-v44`](https://huggingface.co/sylvestris/proteinlens-esm2-650m-v44)?**
> Standalone causal ProGen3-3B (`0.6789` pAUC@2%) trails bidirectional ESM-2 650M (`0.7292–0.7316`), **but** its natural-sequence errors are strongly decorrelated from ESM-2 (`r_nat = 0.545` vs ESM-2 Frozen, `0.488` vs ESM-2 LoRA `r=8`) and it directly closes ESM-2's blindspot on ESM-lineage discrete diffusion (`dplm2_650m_uncond`: `0.7803` vs `0.7102`). Blending the three arms via leak-free OOB-Z lifts 5-fold CV from **`0.7499` → `0.7617–0.7625`** (**5/5 folds**, beating the 2-way ESM-2 blend on **30/31 cells**) and raises zero-shot Fold-0 `LOAO-4` from **`0.6424` → `0.6485`**.

---

## 5-Fold Cross-Validation Summary (`v4.4`, Strict Fold-Local Bases)

| Model / Blend | All-31 `CB pAUC@2%` | `Neutral-18` | `Struct` | `Homol` | `TPR@1% (bal)` | `TPR@1% (maxS)` | `DarkMatter FPR` | `OOB→Test FPR` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ProGen3-3B Frozen** (`L4+L20+L23`, this repo) | `0.6789 ± 0.0019` | `0.6402` | `0.7759` | `0.5277` | `38.65%` | `33.50%` | `1.80%` | `1.08%` |
| ESM-2 650M Frozen (`proteinlens-esm2-650m-v44`) | `0.7292 ± 0.0108` | `0.7078` | `0.8233` | `0.5522` | `49.21%` | `42.76%` | `2.08%` | `1.12%` |
| ESM-2 650M LoRA `L1..33 r=8` | `0.7316 ± 0.0067` | `0.7135` | `0.8018` | `0.5543` | `49.53%` | `41.15%` | `2.24%` | `0.99%` |
| 2-Way ESM-2 Blend (`50 Fr / 50 LoRA`) | `0.7499 ± 0.0098` | `0.7297` | `0.8345` | `0.5587` | `52.97%` | `45.82%` | `2.33%` | `1.13%` |
| **3-Way Equal** (`33.3 / 33.3 / 33.3`, zero tuning) | **`0.7615 ± 0.0088`** | `0.7344` | **`0.8472`** | `0.5571` | `54.90%` | `46.82%` | `2.42%` | `1.09%` |
| **3-Way Fixed** (`40 ESM2-Fr / 40 LoRA / 20 P3`) | **`0.7617 ± 0.0099`** | **`0.7377`** | `0.8468` | **`0.5596`** | `54.86%` | **`47.26%`** | `2.41%` | `1.11%` |
| **3-Way Nested-CV Opt** (strictly OOF weights) | **`0.7623 ± 0.0093`** | `0.7362` | `0.8458` | `0.5582` | **`55.25%`** | `47.18%` | `2.48%` | `1.05%` |

### Fold-0 Zero-Shot Generalization (`LOAO-4` + Strict `LOFO` / `LOCO`)

| Protocol | ProGen3-3B Frozen | 2-Way ESM-2 Blend | 3-Way (`40/40/20`) |
|---|---:|---:|---:|
| `loao_Dayhoff` | `0.6004 (23.3%)` | `0.6778 (38.3%)` | **`0.6881 (40.8%)`** |
| `loao_EvoDiff` | `0.5616 (13.5%)` | `0.6773 (37.2%)` | **`0.6812 (38.9%)`** |
| `loao_PoET-2` | `0.5798 (17.7%)` | `0.6408 (30.7%)` | **`0.6503 (32.6%)`** |
| `loao_ProtMamba` | `0.5415 (9.9%)` | `0.5737 (16.0%)` | **`0.5744 (16.4%)`** |
| **`LOAO-4 Mean`** | `0.5708 (16.1%)` | `0.6424 (30.6%)` | **`0.6485 (32.2%)`** |
| `lofo_esm_lineage_strict` | `0.6288 (27.6%)` | `0.6461 (31.3%)` | **`0.6639 (35.6%)`** (`0.6689` equal) |
| `lofo_progen_lineage_strict` | `0.6521 (34.1%)` | — | — |
| `loco_homolog_strict` | `0.5224 (5.7%)` | — | — |

---

## Repository Contents

* `frozen_head/fold{0..4}__L4+L20+L23_pc64__logit2_ckpt.pt` — 5 strict fold-local checkpoints (`4.28 MB` each; `basis_exclude_folds=[fi]`, 3-seed `V27CleanPerTokenDetector` weights, embedded PCA preprocessor, and OOB calibration).
* `infer_proteinlens_progen3.py` — Standalone inference CLI and `ProteinLensProGen3` Python API.
* `construct_normalizer.py` — Cloning/purification tag normalizer (`pre_esm` parity).
* `metadata.json` — Full 5-fold metrics, Fold-0 generalization metrics, correlation matrix, and OOB calibration constants.

---

## Quick Start

Requires CUDA + the official [`progen3`](https://github.com/Profluent-AI/progen3) package (with `megablocks` / `grouped_gemm` matching your PyTorch CUDA version) and access to `Profluent-Bio/progen3-3b`.

```bash
python infer_proteinlens_progen3.py \
  --model-dir . \
  --fasta proteins.fasta \
  --folds 0,1,2,3,4 \
  --out scores_progen3.tsv
```

Python API & 3-Way OOB-Z Blend with `proteinlens-esm2-650m-v44`:

```python
from infer_proteinlens_progen3 import ProteinLensProGen3

p3 = ProteinLensProGen3(model_dir=".", folds=(0, 1, 2, 3, 4), device="cuda:0")
res_p3 = p3.score_sequences([("query_1", "MKTAYIAKQRQISFVKSHFSRQ...")])

# Recommended 3-Way Cross-Paradigm OOB-Z Blend (40/40/20):
# score_3way = 0.40 * esm2_frozen_z + 0.40 * esm2_lora_z + 0.20 * res_p3[0]["score_z"]
```

Default balanced-stratum OOB thresholds for standalone `score_z` (5-fold mean): `1% FPR = +2.5282`, `2% FPR = +2.1840`.

---

## Notes & Caveats

* **Causal AR vs. MLM:** ProGen3-3B is causal AR; inference averages `N->C` and `C->N` passes per sequence (exact 1-token causal shift for log-probs), taking 2× forward passes per sequence.
* **Pretraining Corpus Recency:** ProGen3-3B was pretrained through 2024 (vs. ESM-2's 2020 cutoff), contributing to lower standalone `DarkMatter` (`1.80%`) and `Post2021` (`0.39%`) FPRs.
* **High-Identity Homologs:** Single-sequence scoring remains family-variance-limited on close homologs (`>=45%` global identity); retrieval/homolog-conditioned scoring is recommended when close natural database hits exist.
* **Split Provenance:** `split_version=v4.4`, `split_sha256=cbdd01a5dedb3ea1af9c770485ee83ab41ca97f992ef5ba0ae4eac469720715d`.
