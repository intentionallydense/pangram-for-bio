#!/usr/bin/env python3
"""Package self-contained ProteinLens (ESM-2 3B v4.4) release artifacts + eval scores for HuggingFace."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

ROOT = Path("/home/iodide/projects/pangram-bio")
ROUND2 = ROOT / "round2"
REL_DIR = ROOT / "releases" / "proteinlens-esm2-3b-v44"
FROZEN_DIR = ROUND2 / "esm2_3b_v44_frozen"
LORA_DIR = ROUND2 / "esm2_3b_v44_lora"

sys.path.insert(0, str(ROUND2))
from v4_split.v4_split_loader import load_v4_dataset


def compute_oob_cal(oob_scores: np.ndarray, oob_strata: np.ndarray) -> Dict[str, Any]:
    s = np.asarray(oob_scores, dtype=np.float64)
    st = np.asarray(oob_strata, dtype=np.int64)
    uniq, cnts = np.unique(st, return_counts=True)
    w_map = {int(u): 1.0 / (len(uniq) * float(c)) for u, c in zip(uniq, cnts)}
    w = np.asarray([w_map[int(x)] for x in st], dtype=np.float64)
    order = np.argsort(s)
    cw = np.cumsum(w[order])
    return {
        "oob_nat_mean": float(s.mean()),
        "oob_nat_std": float(s.std()),
        "oob_thr_1pct_bal": float(s[order][min(len(s) - 1, int(np.searchsorted(cw, 0.99)))]),
        "oob_thr_2pct_bal": float(s[order][min(len(s) - 1, int(np.searchsorted(cw, 0.98)))]),
        "n_oob_nat": int(len(s)),
    }


def main() -> None:
    frozen_out = REL_DIR / "frozen_head"
    lora_r4_out = REL_DIR / "lora_all36_r4"
    lora_other_out = REL_DIR / "lora_all36_other_ranks"
    eval_out = REL_DIR / "eval"
    for d in (REL_DIR, frozen_out, lora_r4_out, lora_other_out, eval_out):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Copy construct_normalizer.py
    shutil.copy2(ROUND2 / "construct_normalizer.py", REL_DIR / "construct_normalizer.py")

    # 2. Verify & copy all 5 strict fold-local ESM-2 3B frozen head checkpoints
    frozen_cals: Dict[str, Dict[str, Any]] = {}
    for fi in range(5):
        src = FROZEN_DIR / "checkpoints" / f"fold{fi}__L13+L35+L36_pc64__logit2_ckpt.pt"
        ck = torch.load(src, map_location="cpu", weights_only=False)
        assert ck["basis_exclude_folds"] == [fi], f"Unexpected basis_exclude_folds={ck['basis_exclude_folds']} on fold {fi}"
        assert ck["layers"] == [13, 35, 36]
        assert "preprocessor" in ck and "oob_calibration" in ck and len(ck["seed_state_dicts"]) == 3
        shutil.copy2(src, frozen_out / src.name)
        frozen_cals[f"fold{fi}"] = ck["oob_calibration"]

    # 3. Enrich & save all ESM-2 3B LoRA checkpoints (r=4 all 5 folds; r=2 & r=8 Fold 0)
    lora_cals: Dict[str, Dict[str, Dict[str, Any]]] = {"r2": {}, "r4": {}, "r8": {}}
    blend_cals: Dict[str, Dict[str, Any]] = {}
    rank_folds = [(4, range(5)), (2, [0]), (8, [0])]
    for r, folds in rank_folds:
        out_sub = lora_r4_out if r == 4 else lora_other_out
        for fi in folds:
            ckpt_src = LORA_DIR / "checkpoints" / f"main_r{r}_fold{fi}_ckpt.pt"
            pred_src = LORA_DIR / "lora" / f"main_r{r}_fold{fi}.pt"
            ck = torch.load(ckpt_src, map_location="cpu", weights_only=False)
            pr = torch.load(pred_src, map_location="cpu", weights_only=False)
            cal_be = compute_oob_cal(pr["oob_nat_logits"]["bestep"], pr["oob_nat_strata"])
            cal_bw = compute_oob_cal(pr["oob_nat_logits"]["bestwise"], pr["oob_nat_strata"])
            ck["eos_weight"] = 0.35
            ck["oob_calibration"] = cal_be
            ck["oob_calibration_bestep"] = cal_be
            ck["oob_calibration_bestwise"] = cal_bw
            torch.save(ck, out_sub / ckpt_src.name)
            lora_cals[f"r{r}"][f"fold{fi}"] = cal_be

            if r == 4:
                fr_pr = torch.load(FROZEN_DIR / "main" / f"fold{fi}__L13+L35+L36_pc64__logit2.pt", map_location="cpu", weights_only=False)
                fr_oob = np.asarray(fr_pr["ens_oob_nat_logits"], dtype=np.float64)
                lo_oob = np.asarray(pr["oob_nat_logits"]["bestep"], dtype=np.float64)
                z_fr = (fr_oob - fr_oob.mean()) / (fr_oob.std() + 1e-8)
                z_lo = (lo_oob - lo_oob.mean()) / (lo_oob.std() + 1e-8)
                blend_cals[f"fold{fi}"] = compute_oob_cal(0.5 * z_fr + 0.5 * z_lo, pr["oob_nat_strata"])

    # 4. Compute exact 5-Way SOTA blend OOB thresholds across all 5 folds
    sota_5way_cals: Dict[str, Dict[str, Any]] = {}
    for fi in range(5):
        p_e3f = torch.load(FROZEN_DIR / "main" / f"fold{fi}__L13+L35+L36_pc64__logit2.pt", map_location="cpu", weights_only=False)
        p_e3l = torch.load(LORA_DIR / "lora" / f"main_r4_fold{fi}.pt", map_location="cpu", weights_only=False)
        p_p3  = torch.load(ROUND2 / "progen3_3b_v44_frozen" / "main" / f"fold{fi}__L4+L20+L23_pc64__logit2.pt", map_location="cpu", weights_only=False)
        p_ecf = torch.load(ROUND2 / "esmc_600m_v44_frozen" / "main" / f"fold{fi}__L6+L35+L36_pc64__logit2.pt", map_location="cpu", weights_only=False)
        p_ecl = torch.load(ROUND2 / "esmc_600m_v44_lora" / "lora" / f"main_r8_fold{fi}.pt", map_location="cpu", weights_only=False)

        def _z(arr: Any) -> np.ndarray:
            v = np.asarray(arr, dtype=np.float64)
            return (v - v.mean()) / (v.std() + 1e-8)

        mix = (
            0.20 * _z(p_e3f["ens_oob_nat_logits"])
            + 0.25 * _z(p_e3l["oob_nat_logits"]["bestep"])
            + 0.15 * _z(p_p3["ens_oob_nat_logits"])
            + 0.20 * _z(p_ecf["ens_oob_nat_logits"])
            + 0.20 * _z(p_ecl["oob_nat_logits"]["bestwise"])
        )
        sota_5way_cals[f"fold{fi}"] = compute_oob_cal(mix, p_e3l["oob_nat_strata"])

    # 5. Copy full evaluation reports, JSON summaries, and OOF prediction TSVs into eval/
    eval_copies = [
        (FROZEN_DIR / "factorial_report.txt", eval_out / "frozen_factorial_report.txt"),
        (FROZEN_DIR / "factorial_summary.json", eval_out / "frozen_factorial_summary.json"),
        (FROZEN_DIR / "oof_predictions_head_2x2.tsv", eval_out / "frozen_oof_predictions.tsv"),
        (FROZEN_DIR / "stage1_greedy" / "stage1_greedy_summary.json", eval_out / "stage1_greedy_summary.json"),
        (LORA_DIR / "sweep_report.txt", eval_out / "lora_sweep_report.txt"),
        (LORA_DIR / "sweep_summary.json", eval_out / "lora_sweep_summary.json"),
        (LORA_DIR / "oof_predictions_esm2_3b_lora_v44.tsv", eval_out / "lora_oof_predictions.tsv"),
    ]
    for src, dst in eval_copies:
        assert src.is_file(), f"Missing eval artifact: {src}"
        if src.suffix == ".json":
            txt = src.read_text(encoding="utf-8").replace("/home/iodide/projects/pangram-bio/", "")
            dst.write_text(txt, encoding="utf-8")
        else:
            shutil.copy2(src, dst)

    fr_sum = json.loads((FROZEN_DIR / "factorial_summary.json").read_text(encoding="utf-8"))
    lo_sum = json.loads((LORA_DIR / "sweep_summary.json").read_text(encoding="utf-8"))
    ds = load_v4_dataset(ROUND2 / "v4_split")

    blend_thr1 = float(np.mean([c["oob_thr_1pct_bal"] for c in blend_cals.values()]))
    blend_thr2 = float(np.mean([c["oob_thr_2pct_bal"] for c in blend_cals.values()]))
    sota_thr1 = float(np.mean([c["oob_thr_1pct_bal"] for c in sota_5way_cals.values()]))
    sota_thr2 = float(np.mean([c["oob_thr_2pct_bal"] for c in sota_5way_cals.values()]))

    meta = {
        "model_name": "proteinlens-esm2-3b-v44",
        "base_backbone": "facebook/esm2_t36_3B_UR50D",
        "frozen_head": {
            "layers": [13, 35, 36],
            "n_pcs_per_layer": 64,
            "stats_mode": "logit2",
            "d_in": 222,
            "d_model": 128,
            "n_seeds_per_fold": 3,
            "n_folds": 5,
        },
        "lora": {
            "layers": "L1..36",
            "targets": ["q_proj", "k_proj", "v_proj", "out_proj"],
            "alpha_mode": "rslora",
            "rslora_alpha": 4.0,
            "primary_rank": 4,
            "available_5fold_ranks": [4],
            "available_fold0_ranks": [2, 4, 8],
            "eos_weight": 0.35,
        },
        "split_version": ds.split_version,
        "split_sha256": ds.split_sha256,
        "preprocessing": {
            "trim_mode": "pre_esm",
            "strip_construct_tags": True,
            "max_len": 512,
            "trim_n": 10,
            "trim_c": 5,
            "rope_buf_n": 2,
            "rope_buf_c": 2,
        },
        "five_fold_metrics": {
            "frozen_L13_L35_L36_pc64_logit2": fr_sum["main_summary"]["L13+L35+L36_pc64__logit2"],
            "lora_full_fold_summary": lo_sum["main_summary_full_folds"],
            "lora_matched_fold0_rank_sweep": lo_sum["main_summary_matched_folds"],
            "cross_paradigm_comparison": lo_sum.get("cross_paradigm_comparison"),
        },
        "fold0_generalization": {
            "frozen": fr_sum.get("gen_summary"),
            "lora": lo_sum.get("generalization_fold0"),
        },
        "oob_calibration": {
            "frozen_head": frozen_cals,
            "lora": lora_cals,
            "blend_50_50_r4": blend_cals,
            "blend_50_50_mean_thr_1pct_bal": round(blend_thr1, 5),
            "blend_50_50_mean_thr_2pct_bal": round(blend_thr2, 5),
            "sota_5way_20_25_15_20_20": sota_5way_cals,
            "sota_5way_mean_thr_1pct_bal": round(sota_thr1, 5),
            "sota_5way_mean_thr_2pct_bal": round(sota_thr2, 5),
        },
        "companion_repos": [
            "sylvestris/proteinlens-esmc-600m-v44",
            "sylvestris/proteinlens-progen3-3b-v44",
            "sylvestris/proteinlens-esm2-650m-v44",
            "sylvestris/proteinlens-v44-eval",
        ],
    }
    (REL_DIR / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    readme = f"""---
license: mit
tags:
  - protein-language-model
  - esm2
  - biosecurity
  - synthetic-protein-detection
  - lora
  - biology
library_name: pytorch
base_model: facebook/esm2_t36_3B_UR50D
---

# ProteinLens — ESM-2 3B (`v4.4`, Flagship Backbone)

**ProteinLens** synthetic-vs-natural protein detector built on [`facebook/esm2_t36_3B_UR50D`](https://huggingface.co/facebook/esm2_t36_3B_UR50D) (36-layer, `d=2560` MLM), trained and evaluated across **5 strictly `<25%`-ID homology-clustered CV folds** (`v4.4`, `107,331` active sequences spanning **31 synthetic generator cells** and **4 natural strata**).

This repository bundles **100% self-contained checkpoints** (no base ESM-2 3B weights redistributed) for both complementary arms, a standalone inference script ([`infer_proteinlens_esm2_3b.py`](./infer_proteinlens_esm2_3b.py)), and all out-of-fold evaluation scores under [`eval/`](./eval/):

1. **Frozen Multi-Layer Per-Token Head (`frozen_head/`):** `L13 + L35 + L36` (`64` fold-local PCs/layer + inter-layer geometry + `lm_head/logit2`, `d_in = 222`), `3`-seed `V27CleanPerTokenDetector` (`d_model = 128`) per fold with strict fold-local PCA bases (`basis_exclude_folds = [fold]`).
2. **All-36-Layer Attention-Only rsLoRA (`lora_all36_r4/` + `lora_all36_other_ranks/`):** Attention-only (`q, k, v, o`, zero FFN) rsLoRA across `L1..36` at the optimal **`r = 4`** (`2.95M` params, 5 folds; Fold-0 `r = 2` and `r = 8` also included) with `UniversalPangramReadout` (`pooled_plus_eos`).
3. **5-Way Cross-Paradigm SOTA (`0.7972 ± 0.0073` 5-fold, `0.6814` LOAO-4):** Combining `ESM-2 3B Frozen (20%) + ESM-2 3B LoRA r=4 (25%) + ProGen3-3B Frozen (15%) + ESMC-600M Frozen (20%) + ESMC-600M LoRA r=8 (20%)` via strict unweighted OOB-Z calibration.

---

## 5-Fold Cross-Validation Results (`v4.4`, 31 Primary Generator Cells)

| Model / Ensemble | 5-Fold `CB pAUC@2%(bal)` | `TPR@1%(bal)` | `TPR@1%(maxS)` | `Neut-19` | `NonESM` | `Struct` | `Homol` | `DarkFPR` | `OOB→Te` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ESM2_3B_Fr (L13+L35+L36)` | `0.7416 ± 0.0051` | `51.86%` | `43.90%` | `0.7197` | `0.7247` | `0.8333` | `0.5626` | `2.07%` | `1.10%` |
| `ESM2_3B_LoRA r=4 (bestep)` | `0.7554 ± 0.0091` | `53.96%` | `45.22%` | `0.7378` | `0.7427` | `0.8172` | `0.5707` | `2.31%` | `1.15%` |
| `ESM2_3B_LoRA r=4 (bestwise)` | `0.7550 ± 0.0083` | `54.04%` | `45.07%` | `0.7371` | `0.7420` | `0.8163` | `0.5701` | `2.30%` | `1.16%` |
| **`2-Way ESM-2 3B Blend (50/50)`** | **`0.7717`** | **`57.46%`** | **`48.50%`** | **`0.7510`** | **`0.7563`** | **`0.8521`** | **`0.5729`** | **`2.31%`** | — |
| Prior 5-Way SOTA *(650M + P3 + ESMC)* | `0.7823 ± 0.0071` | `59.49%` | `50.97%` | `0.7546` | `0.7617` | `0.8625` | `0.5684` | `2.57%` | — |
| **`5-Way SOTA (ESM-2 3B + P3 + ESMC)`** | **`0.7972 ± 0.0073`** | **`62.35%`** | **`53.28%`** | **`0.7695`** | **`0.7772`** | **`0.8752`** | **`0.5766`** | **`2.57%`** | — |

### Fold-0 Rank Scaling Curve (`ESM-2 3B` Attention-LoRA)
* `r = 2` (`1.47M` params): `0.7507` (`OOB 0.7638`, `erank = 1.36`)
* **`r = 4` (`2.95M` params, peak):** **`0.7577`** (`OOB 0.7755`, `erank = 1.83`)
* `r = 8` (`5.90M` params): `0.7469` (`OOB 0.7594`, `erank = 2.22`)

### Fold-0 Zero-Shot Generalization (All 7 Protocols)

| Protocol | `ESM2_3B_Fr` | `ESM2_3B_LoRA r=4` | **`5-Way SOTA`** |
|---|---:|---:|---:|
| `loao_Dayhoff` | `0.6651 (36.6%)` | `0.6976 (42.5%)` | **`0.7176 (46.4%)`** |
| `loao_EvoDiff` | `0.6509 (31.3%)` | `0.6935 (41.3%)` | **`0.7253 (48.7%)`** |
| `loao_PoET-2` | `0.6454 (32.1%)` | `0.6604 (33.9%)` | **`0.6864 (40.9%)`** |
| `loao_ProtMamba` | `0.5774 (17.4%)` | `0.5905 (19.7%)` | **`0.5963 (21.8%)`** |
| **`LOAO-4 Mean`** | `0.6347 (29.4%)` | **`0.6605 (34.4%)`** | **`0.6814 (39.4%)`** |
| `lofo_esm_lineage_strict` *(8 ESM cells)* | `0.6359 (29.5%)` | `0.6487 (32.2%)` | **`0.6969 (42.6%)`** |
| `lofo_progen_lineage_strict` *(4 ProGen cells)* | `0.7200 (46.5%)` | `0.7366 (51.3%)` | **`0.7787 (58.9%)`** |
| `loco_homolog_strict` *(0 homologs in train)* | `0.5446 (10.2%)` | `0.5478 (10.8%)` | **`0.5555 (12.9%)`** *(4-arm)* |

---

## Quickstart

Requires `torch`, `numpy`, and `fair-esm` (`pip install torch numpy fair-esm`):

```bash
python infer_proteinlens_esm2_3b.py \\
  --model-dir . \\
  --fasta proteins.fasta \\
  --mode blend \\
  --folds 0,1,2,3,4 \\
  --out scores_esm2_3b.tsv
```

```python
from infer_proteinlens_esm2_3b import ProteinLensESM2_3B

det_3b = ProteinLensESM2_3B(model_dir=".", mode="blend", folds=(0, 1, 2, 3, 4), device="cuda:0")
res_3b = det_3b.score_sequences([("query_1", "MKTAYIAKQRQISFVKSHFSRQ...")])[0]

# Recommended 5-Way SOTA Cross-Paradigm OOB-Z Blend (0.7972 5-fold CV):
# score_5way = (
#     0.20 * res_3b["frozen_z"]
#   + 0.25 * res_3b["lora_z"]
#   + 0.15 * res_progen3["score_z"]
#   + 0.20 * res_esmc["frozen_z"]
#   + 0.20 * res_esmc["lora_z"]
# )
```

### Operating Thresholds (Mean Single-Fold OOB Across Folds `0..4`)
* **2-Way ESM-2 3B Blend (`mode="blend"`):** `1% FPR >= {blend_thr1:+.4f}`, `2% FPR >= {blend_thr2:+.4f}`
* **5-Way SOTA Ensemble (`20/25/15/20/20`):** `1% FPR >= {sota_thr1:+.4f}`, `2% FPR >= {sota_thr2:+.4f}`

---

## Evaluation Files (`eval/`) & Provenance
* `eval/frozen_oof_predictions.tsv`, `eval/lora_oof_predictions.tsv` — Per-sequence out-of-fold logits (`99,543` rows across 5 folds; no raw sequences).
* `eval/frozen_factorial_report.txt`, `eval/frozen_factorial_summary.json`, `eval/stage1_greedy_summary.json`
* `eval/lora_sweep_report.txt`, `eval/lora_sweep_summary.json`
* Full cross-model evaluation dataset (all 7 full-5-fold arms + Fold-0 pilots + unified 5-Way SOTA OOF table): [`sylvestris/proteinlens-v44-eval`](https://huggingface.co/datasets/sylvestris/proteinlens-v44-eval).
* **Split provenance:** `split_version={ds.split_version}`, `split_sha256={ds.split_sha256}`.
"""
    (REL_DIR / "README.md").write_text(readme, encoding="utf-8")
    print(f"Packaged ProteinLens ESM-2 3B v4.4 release -> {REL_DIR}")


if __name__ == "__main__":
    main()
