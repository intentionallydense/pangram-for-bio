---
license: mit
tags:
  - protein-language-model
  - esmc
  - biosecurity
  - synthetic-protein-detection
  - lora
  - biology
library_name: pytorch
base_model: biohub/ESMC-600M
---

# ProteinLens — ESMC-600M (`v4.4`)

**ProteinLens** synthetic-vs-natural protein detector built on [`biohub/ESMC-600M`](https://huggingface.co/biohub/ESMC-600M) (36-layer, `d=1152` SwiGLU + QK-LN + RoPE MLM), trained and evaluated across **5 strictly `<25%`-ID homology-clustered CV folds** (`v4.4`, `107,331` active sequences across **31 synthetic generator cells** and **4 natural strata**).

This repository bundles **100% self-contained checkpoints** (no base ESMC weights redistributed) for both complementary arms, a pure-PyTorch zero-SDK inference script ([`infer_proteinlens_esmc.py`](./infer_proteinlens_esmc.py)), and all out-of-fold evaluation scores under [`eval/`](./eval/):

1. **Frozen Multi-Layer Per-Token Head (`frozen_head/`):** `L6 + L35 + L36` (`64` fold-local PCs/layer + inter-layer geometry + `lm_head/logit2`, `d_in = 222`), `3`-seed `V27CleanPerTokenDetector` (`d_model = 128`) per fold with strict fold-local PCA bases (`basis_exclude_folds = [fold]`).
2. **All-36-Layer Attention-Only rsLoRA (`lora_all36_r8/` + `lora_all36_other_ranks/`):** Attention-only (`q, k, v, o`, zero SwiGLU/FFN) rsLoRA across `L1..36` (`r = 8` primary 5-fold; `r = 16` 5-fold and `r = 4, 32` Fold-0 also included) with `UniversalPangramReadout` (`pooled_plus_eos`).
3. **50/50 OOB-Z Blend (`mode="blend"`, recommended standalone):** Strict unweighted OOB natural Z-score calibration averaged 50/50 between Frozen and LoRA `r=8` (`0.7642` 5-fold), and a core pillar of the **`0.7972` 5-Way SOTA Ensemble** alongside [`sylvestris/proteinlens-esm2-3b-v44`](https://huggingface.co/sylvestris/proteinlens-esm2-3b-v44) and [`sylvestris/proteinlens-progen3-3b-v44`](https://huggingface.co/sylvestris/proteinlens-progen3-3b-v44).

---

## 5-Fold Cross-Validation Results (`v4.4`, 31 Primary Generator Cells)

| Model | 5-Fold `CB pAUC@2%(bal)` | `TPR@1%(bal)` | `TPR@1%(maxS)` | `NonESM` | `Struct` | `Homol` | `DarkFPR` | `OOB→Te FPR` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Frozen L6+L35+L36 pc64 logit2` | `0.7449 ± 0.0071` | `52.01%` | `45.59%` | `0.7238` | `0.8321` | `0.5608` | `2.08%` | `1.12%` |
| `LoRA L1..36 r=8` *(primary)* | `0.7472 ± 0.0054` | `51.97%` | `45.42%` | `0.7263` | `0.8209` | `0.5631` | `2.13%` | `1.17%` |
| `LoRA L1..36 r=16` | `0.7449 ± 0.0039` | `51.95%` | `44.48%` | `0.7257` | `0.8117` | `0.5633` | `2.23%` | `1.18%` |
| **`2-Way ESMC Blend (50 Fr / 50 LoRA r=8)`** | **`0.7642`** | **`55.77%`** | **`48.35%`** | **`0.7430`** | **`0.8454`** | **`0.5667`** | **`2.29%`** | — |
| **5-Way SOTA** *(with ESM-2 3B + ProGen3-3B)* | **`0.7972 ± 0.0073`** | **`62.35%`** | **`53.28%`** | **`0.7772`** | **`0.8752`** | **`0.5766`** | **`2.57%`** | — |

### Fold-0 Zero-Shot Generalization (`LOAO-4` + Strict `LOFO` / `LOCO`)

| Protocol | `ESMC_Fr` | `ESMC_LoRA r=8` | `ESMC_LoRA r=16` |
|---|---:|---:|---:|
| `loao_Dayhoff` | `0.6647 (36.2%)` | `0.6844 (40.5%)` | `0.6787 (39.6%)` |
| `loao_EvoDiff` | `0.6438 (33.4%)` | `0.6601 (34.4%)` | `0.6699 (37.9%)` |
| `loao_PoET-2` | `0.6324 (28.4%)` | `0.6453 (31.0%)` | `0.6453 (32.3%)` |
| `loao_ProtMamba` | `0.5741 (17.3%)` | `0.5750 (16.7%)` | `0.5794 (17.2%)` |
| **`LOAO-4 Mean`** | `0.6287 (28.8%)` | `0.6412 (30.7%)` | **`0.6433 (31.8%)`** |
| `lofo_esm_lineage_strict` | `0.6507 (33.0%)` | **`0.6710 (37.9%)`** | `0.6693 (37.5%)` |
| `lofo_progen_lineage_strict` | `0.7282 (48.6%)` | `0.7372 (50.6%)` | **`0.7430 (51.9%)`** |
| `loco_homolog_strict` | `0.5422 (9.5%)` | — | — |

---

## Quickstart

Requires only `torch`, `numpy`, `safetensors`, and `huggingface_hub` (pure-PyTorch ESMC implementation — no `esm` SDK required):

```bash
python infer_proteinlens_esmc.py \
  --model-dir . \
  --fasta proteins.fasta \
  --mode blend \
  --folds 0,1,2,3,4 \
  --out scores_esmc.tsv
```

```python
from infer_proteinlens_esmc import ProteinLensESMC

det = ProteinLensESMC(model_dir=".", mode="blend", folds=(0, 1, 2, 3, 4), device="cuda:0")
results = det.score_sequences([("query_1", "MKTAYIAKQRQISFVKSHFSRQ...")])
print(results[0])
```

Default balanced-stratum OOB thresholds for the 50/50 OOB-Z blend (mean single-fold OOB across Folds `0..4`):
* **~1% balanced natural FPR:** `score >= +2.4478`
* **~2% balanced natural FPR:** `score >= +2.1233`

---

## Evaluation Files (`eval/`) & Provenance
* `eval/frozen_oof_predictions.tsv`, `eval/lora_oof_predictions.tsv` — Per-sequence out-of-fold logits (`99,543` rows across 5 folds; no raw sequences).
* `eval/frozen_factorial_report.txt`, `eval/frozen_factorial_summary.json`, `eval/stage1_greedy_summary.json`
* `eval/lora_sweep_report.txt`, `eval/lora_sweep_summary.json`
* **Upstream backbone license:** Base weights are fetched from [`biohub/ESMC-600M`](https://huggingface.co/biohub/ESMC-600M) under the EvolutionaryScale Cambrian Open License; this repository contains only our MIT-licensed heads, LoRA adapters, and evaluation artifacts.
* **Split provenance:** `split_version=v4.4`, `split_sha256=cbdd01a5dedb3ea1af9c770485ee83ab41ca97f992ef5ba0ae4eac469720715d`.
