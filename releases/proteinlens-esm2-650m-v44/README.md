---
license: mit
tags:
  - protein-language-model
  - esm2
  - biosecurity
  - synthetic-protein-detection
  - lora
  - biology
library_name: pytorch
base_model: facebook/esm2_t33_650M_UR50D
---

# ProteinLens — ESM-2 650M (`v4.4`)

**ProteinLens** is a synthetic-vs-natural protein sequence detector built on top of `ESM-2 650M` (`esm2_t33_650M_UR50D`), trained and evaluated across **5 strictly `<25%`-ID homology-clustered cross-validation folds** (`v4.4`, `107,331` active sequences spanning **31 generative protein model cells** and **4 natural protein strata**).

This repository bundles **100% self-contained, inference-ready checkpoints** for both complementary arms — plus the zero-leakage **50/50 OOB-Z Blend** — and a standalone inference script ([`infer_proteinlens.py`](./infer_proteinlens.py)):

1. **Frozen Multi-Layer Per-Token Head (`frozen_head/`):** `L6 + L32 + L33` (`64` fold-local PCs/layer + inter-layer geometry + `lm_head` logit/entropy features, `d_in = 222`), `3`-seed `V27CleanPerTokenDetector` (`d_model = 128`) per fold with strict fold-local PCA bases (`basis_exclude_folds = [fold]`) and full preprocessors embedded directly in each checkpoint.
2. **All-33-Layer Attention-Only rsLoRA (`lora_all33_r8/` + `lora_all33_other_ranks/`):** Attention-only (`q, k, v, o`, zero FFN) LoRA across all 33 layers (`L1..33`, `r = 8`, `alpha = 4√r`, `rslora`) with a `3,841`-parameter `UniversalPangramReadout` (`pooled_plus_eos`) on `H_last`. (`r = 2` and `r = 4` 5-fold checkpoints are also included in `lora_all33_other_ranks/`.)
3. **50/50 OOB-Z Blend (`mode="blend"`, recommended):** Per-fold Z-score normalization using strictly out-of-bag natural calibration statistics (`oob_calibration` embedded in every checkpoint), averaged 50/50 between `frozen` and `lora` (`r = 8`). Natural-logit correlation between the two arms is `r ≈ 0.77`, giving a consistent `+0.017–0.020` `pAUC@2%` gain on every fold.

---

## 5-Fold Cross-Validation Results (`v4.4`, 31 Primary Generator Cells)

All metrics use exact `25/25/25/25%` stratum-balanced natural weighting across `Pre2021_InDist`, `Post2021_Temporal`, `DarkMatter_Metagenomic`, and `Excised_Domains`.

| Model | 5-Fold `CB pAUC@2%(bal)` | 5F `TPR@1%(bal)` | 5F `TPR@1%(maxS)` | `Neutral-18` `pA2` | `DarkMatter` FPR@1% | `OOB→Test` FPR@1% |
|---|---:|---:|---:|---:|---:|---:|
| Classical `len_only_hgb` | `0.5000 ± 0.0004` | `0.8%` | `0.5%` | — | — | — |
| Classical `kmer23_tfidf_lr` | `0.5565 ± 0.0031` | `13.1%` | `10.0%` | — | — | — |
| Classical `biophys96_hgb` | `0.5870 ± 0.0038` | `19.5%` | `14.7%` | — | `1.89%` | `1.06%` |
| `Frozen L6+L32+L33 pc64 logit2` *(fold-local)* | `0.7292 ± 0.0108` | `49.20%` | `42.76%` | `0.7078` | `2.08%` | `1.10%` |
| `LoRA L1..33 r=2` | `0.7214 ± 0.0085` | `47.16%` | `38.40%` | `0.7062` | `2.27%` | `1.01%` |
| `LoRA L1..33 r=4` | `0.7288 ± 0.0068` | `48.80%` | `39.84%` | `0.7104` | `2.23%` | `0.96%` |
| `LoRA L1..33 r=8` | `0.7316 ± 0.0067` | `49.46%` | `41.15%` | `0.7135` | `2.24%` | `0.98%` |
| **`50/50 OOB-Z Blend (Frozen + LoRA r=8)`** | **`0.7499 ± 0.0098`** | **`52.92%`** | **`45.82%`** | **`0.7297`** | **`2.33%`** | **`1.13%`** |

*Note: `Neutral-18` evaluates strictly on the 18 primary generator cells outside both ESM and ProGen lineages (excluding `pg2_fulldist_clean`).*

### Zero-Shot Unseen-Architecture Generalization (Fold-0 Reference)
* **4-Arch LOAO Mean** (`Dayhoff`, `EvoDiff`, `PoET-2`, `ProtMamba` completely held out from training): `0.6252` (Frozen `2x2`), `0.6310` (`LoRA r=8`), **`0.6424`** (50/50 Blend).
* **Strict ESM-Lineage Holdout (`lofo_esm_lineage_strict`, all 8 ESM-lineage cells held out):** `0.6310` (Frozen `2x2`), `0.6199` (`LoRA r=8`), **`0.6461`** (50/50 Blend).

---

## Quickstart

Requires `torch`, `numpy`, and `fair-esm` (`pip install torch numpy fair-esm`).

### CLI
```bash
python infer_proteinlens.py \
  --model-dir . \
  --fasta proteins.fasta \
  --mode blend \
  --folds 0,1,2,3,4 \
  --out scores.tsv
```

### Python API
```python
from infer_proteinlens import ProteinLensESM2

detector = ProteinLensESM2(
    model_dir=".",
    mode="blend",          # "blend" (recommended), "frozen", or "lora"
    folds=(0, 1, 2, 3, 4), # 5-fold ensemble (or a single fold like (0,) for faster inference)
    device="cuda:0",
)

results = detector.score_sequences([
    ("example_protein", "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL"),
])
print(results[0])
```

### Operating Thresholds (50/50 OOB-Z Blend)
* **~1% stratum-balanced natural FPR:** `score >= 2.322` (mean single-fold OOB threshold across Folds `0..4`)
* **~2% stratum-balanced natural FPR:** `score >= 2.072`

*(Higher scores = more likely synthetic. Because the 5-fold ensemble averages 5 fold scores, recalibrating on an application-specific natural validation set is recommended before deploying at strict FPR targets.)*

---

## Known Limitations & Calibration Notes

1. **Metagenomic / unannotated natural tail (`DarkMatter_Metagenomic`):** At the global 1% stratum-balanced threshold, false positive rates are higher on unannotated post-2022 metagenomic/orphan proteins (`~2.1–2.3%`) than on `Pre2021_InDist` (`~0.8–1.0%`), `Post2021_Temporal` (`~0.4–0.5%`), or `Excised_Domains` (`~0.3–0.6%`).
2. **Homolog-conditioned generators:** Homolog-conditioned cells (`poet2_homolog`, `dayhoff_3b_homolog`, `protmamba_qlfix`) are substantially harder at 1% FPR (`~0.54–0.60 pAUC@2%`) than unconditional (`~0.71–0.78`) or structure-conditioned (`~0.84`) generators, though head-to-head paired win rates against each sequence's natural template remain `76%–83%`.
3. **Sequence length:** Performance scales with evidence length (`pAUC@2%` climbs smoothly from `~0.63` on `50–120` aa proteins to `~0.88` on `400–500` aa proteins, with flat FPR across length bins). Sequences shorter than `50` aa are outside the training distribution.
4. **Preprocessing:** By default, `infer_proteinlens.py` strips common recombinant expression/cloning tags (`construct_normalizer.py`) and slices off `10` N-terminal and `5` C-terminal residues (`pre_esm`, retaining a 2-aa RoPE buffer) before running ESM-2 so N-terminal Met and expression vectors cannot confound predictions.

## Provenance
* **Split version:** `v4.4`
* **Split SHA-256:** `cbdd01a5dedb3ea1af9c770485ee83ab41ca97f992ef5ba0ae4eac469720715d`
* **Directory layout:**
  * `frozen_head/fold{0..4}__L6+L32+L33_pc64__logit2_ckpt.pt`
  * `lora_all33_r8/main_r8_fold{0..4}_ckpt.pt`
  * `lora_all33_other_ranks/main_r{2,4}_fold{0..4}_ckpt.pt`
  * `infer_proteinlens.py`, `construct_normalizer.py`, `metadata.json`
