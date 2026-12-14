#!/usr/bin/env python3
"""Package self-contained ProteinLens (ESMC-600M v4.4) release artifacts + eval scores for HuggingFace."""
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
REL_DIR = ROOT / "releases" / "proteinlens-esmc-600m-v44"
FROZEN_DIR = ROUND2 / "esmc_600m_v44_frozen"
LORA_DIR = ROUND2 / "esmc_600m_v44_lora"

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
    lora_r8_out = REL_DIR / "lora_all36_r8"
    lora_other_out = REL_DIR / "lora_all36_other_ranks"
    eval_out = REL_DIR / "eval"
    for d in (REL_DIR, frozen_out, lora_r8_out, lora_other_out, eval_out):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Copy construct_normalizer.py
    shutil.copy2(ROUND2 / "construct_normalizer.py", REL_DIR / "construct_normalizer.py")

    # 2. Verify & copy all 5 strict fold-local ESMC-600M frozen head checkpoints
    frozen_cals: Dict[str, Dict[str, Any]] = {}
    for fi in range(5):
        src = FROZEN_DIR / "checkpoints" / f"fold{fi}__L6+L35+L36_pc64__logit2_ckpt.pt"
        ck = torch.load(src, map_location="cpu", weights_only=False)
        assert ck["basis_exclude_folds"] == [fi], f"Unexpected basis_exclude_folds={ck['basis_exclude_folds']} on fold {fi}"
        assert ck["layers"] == [6, 35, 36]
        assert "preprocessor" in ck and "oob_calibration" in ck and len(ck["seed_state_dicts"]) == 3
        shutil.copy2(src, frozen_out / src.name)
        frozen_cals[f"fold{fi}"] = ck["oob_calibration"]

    # 3. Enrich & save all ESMC-600M LoRA checkpoints (r=8 & r=16 all 5 folds; r=4 & r=32 Fold 0)
    lora_cals: Dict[str, Dict[str, Dict[str, Any]]] = {"r4": {}, "r8": {}, "r16": {}, "r32": {}}
    blend_cals: Dict[str, Dict[str, Any]] = {}
    rank_folds = [(8, range(5)), (16, range(5)), (4, [0]), (32, [0])]
    for r, folds in rank_folds:
        out_sub = lora_r8_out if r == 8 else lora_other_out
        for fi in folds:
            ckpt_src = LORA_DIR / "checkpoints" / f"main_r{r}_fold{fi}_ckpt.pt"
            pred_src = LORA_DIR / "lora" / f"main_r{r}_fold{fi}.pt"
            ck = torch.load(ckpt_src, map_location="cpu", weights_only=False)
            pr = torch.load(pred_src, map_location="cpu", weights_only=False)
            cal_bw = compute_oob_cal(pr["oob_nat_logits"]["bestwise"], pr["oob_nat_strata"])
            cal_be = compute_oob_cal(pr["oob_nat_logits"]["bestep"], pr["oob_nat_strata"])
            ck["eos_weight"] = 0.35
            ck["oob_calibration"] = cal_bw
            ck["oob_calibration_bestep"] = cal_be
            ck["oob_calibration_bestwise"] = cal_bw
            torch.save(ck, out_sub / ckpt_src.name)
            lora_cals[f"r{r}"][f"fold{fi}"] = cal_bw

            if r == 8:
                fr_pr = torch.load(FROZEN_DIR / "main" / f"fold{fi}__L6+L35+L36_pc64__logit2.pt", map_location="cpu", weights_only=False)
                fr_oob = np.asarray(fr_pr["ens_oob_nat_logits"], dtype=np.float64)
                lo_oob = np.asarray(pr["oob_nat_logits"]["bestwise"], dtype=np.float64)
                z_fr = (fr_oob - fr_oob.mean()) / (fr_oob.std() + 1e-8)
                z_lo = (lo_oob - lo_oob.mean()) / (lo_oob.std() + 1e-8)
                blend_cals[f"fold{fi}"] = compute_oob_cal(0.5 * z_fr + 0.5 * z_lo, pr["oob_nat_strata"])

    # 4. Copy full evaluation reports, JSON summaries, and OOF prediction TSVs into eval/
    eval_copies = [
        (FROZEN_DIR / "factorial_report.txt", eval_out / "frozen_factorial_report.txt"),
        (FROZEN_DIR / "factorial_summary.json", eval_out / "frozen_factorial_summary.json"),
        (FROZEN_DIR / "oof_predictions_head_2x2.tsv", eval_out / "frozen_oof_predictions.tsv"),
        (FROZEN_DIR / "stage1_greedy" / "stage1_greedy_summary.json", eval_out / "stage1_greedy_summary.json"),
        (LORA_DIR / "sweep_report.txt", eval_out / "lora_sweep_report.txt"),
        (LORA_DIR / "sweep_summary.json", eval_out / "lora_sweep_summary.json"),
        (LORA_DIR / "oof_predictions_esmc_lora_v44.tsv", eval_out / "lora_oof_predictions.tsv"),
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

    meta = {
        "model_name": "proteinlens-esmc-600m-v44",
        "base_backbone": "biohub/ESMC-600M",
        "frozen_head": {
            "layers": [6, 35, 36],
            "n_pcs_per_layer": 64,
            "stats_mode": "logit2",
            "d_in": 222,
            "d_model": 128,
            "n_seeds_per_fold": 3,
            "n_folds": 5,
        },
        "lora": {
            "layers": "L1..36",
            "targets": ["q_proj", "k_proj", "v_proj", "o_proj"],
            "alpha_mode": "rslora",
            "rslora_alpha": 4.0,
            "primary_rank": 8,
            "available_5fold_ranks": [8, 16],
            "available_fold0_ranks": [4, 8, 16, 32],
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
            "frozen_L6_L35_L36_pc64_logit2": fr_sum["main_summary"]["L6+L35+L36_pc64__logit2"],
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
            "blend_50_50_r8": blend_cals,
            "blend_50_50_mean_thr_1pct_bal": round(blend_thr1, 5),
            "blend_50_50_mean_thr_2pct_bal": round(blend_thr2, 5),
        },
        "companion_repos": [
            "sylvestris/proteinlens-esm2-3b-v44",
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
python infer_proteinlens_esmc.py \\
  --model-dir . \\
  --fasta proteins.fasta \\
  --mode blend \\
  --folds 0,1,2,3,4 \\
  --out scores_esmc.tsv
```

```python
from infer_proteinlens_esmc import ProteinLensESMC

det = ProteinLensESMC(model_dir=".", mode="blend", folds=(0, 1, 2, 3, 4), device="cuda:0")
results = det.score_sequences([("query_1", "MKTAYIAKQRQISFVKSHFSRQ...")])
print(results[0])
```

Default balanced-stratum OOB thresholds for the 50/50 OOB-Z blend (mean single-fold OOB across Folds `0..4`):
* **~1% balanced natural FPR:** `score >= {blend_thr1:+.4f}`
* **~2% balanced natural FPR:** `score >= {blend_thr2:+.4f}`

---

## Evaluation Files (`eval/`) & Provenance
* `eval/frozen_oof_predictions.tsv`, `eval/lora_oof_predictions.tsv` — Per-sequence out-of-fold logits (`99,543` rows across 5 folds; no raw sequences).
* `eval/frozen_factorial_report.txt`, `eval/frozen_factorial_summary.json`, `eval/stage1_greedy_summary.json`
* `eval/lora_sweep_report.txt`, `eval/lora_sweep_summary.json`
* **Upstream backbone license:** Base weights are fetched from [`biohub/ESMC-600M`](https://huggingface.co/biohub/ESMC-600M) under the EvolutionaryScale Cambrian Open License; this repository contains only our MIT-licensed heads, LoRA adapters, and evaluation artifacts.
* **Split provenance:** `split_version={ds.split_version}`, `split_sha256={ds.split_sha256}`.
"""
    (REL_DIR / "README.md").write_text(readme, encoding="utf-8")
    print(f"Packaged ProteinLens ESMC-600M v4.4 release -> {REL_DIR}")


if __name__ == "__main__":
    main()
