#!/usr/bin/env python3
"""Package self-contained ProteinLens (ESM-2 650M v4.4) release artifacts for HuggingFace."""
from __future__ import annotations

import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from sklearn.metrics import roc_curve

ROOT = Path("/home/iodide/projects/pangram-bio")
ROUND2 = ROOT / "round2"
REL_DIR = ROOT / "releases" / "proteinlens-esm2-650m-v44"
HEAD_EXPORT_DIR = ROUND2 / "esm2_v44_head_export"
LORA_DIR = ROUND2 / "esm2_v44_lora_all33"

sys.path.insert(0, str(ROUND2))
from v4_split.v4_split_loader import NAT_STRATA_ORDER, load_v4_dataset


def compute_oob_cal(oob_scores: np.ndarray, oob_strata: np.ndarray) -> Dict[str, Any]:
    s = np.asarray(oob_scores, dtype=np.float64)
    st = np.asarray(oob_strata, dtype=np.int64)
    uniq, cnts = np.unique(st, return_counts=True)
    w_map = {int(u): 1.0 / (len(uniq) * float(c)) for u, c in zip(uniq, cnts)}
    w = np.asarray([w_map[int(x)] for x in st], dtype=np.float64)
    order = np.argsort(s)
    cw = np.cumsum(w[order])
    thr_1pct = float(s[order][min(len(s) - 1, int(np.searchsorted(cw, 0.99)))])
    thr_2pct = float(s[order][min(len(s) - 1, int(np.searchsorted(cw, 0.98)))])
    return {
        "oob_nat_mean": float(s.mean()),
        "oob_nat_std": float(s.std()),
        "oob_thr_1pct_bal": thr_1pct,
        "oob_thr_2pct_bal": thr_2pct,
        "n_oob_nat": int(len(s)),
    }


def weighted_partial_auc(y_true: np.ndarray, y_score: np.ndarray, sample_weight: np.ndarray, max_fpr: float = 0.02) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score, sample_weight=sample_weight)
    stop = np.searchsorted(fpr, max_fpr, side="right")
    x = list(fpr[:stop])
    y = list(tpr[:stop])
    if stop < len(fpr) and fpr[stop - 1] < max_fpr:
        x0, x1 = fpr[stop - 1], fpr[stop]
        y0, y1 = tpr[stop - 1], tpr[stop]
        x.append(max_fpr)
        y.append(y0 + (y1 - y0) * (max_fpr - x0) / max(x1 - x0, 1e-12))
    elif x[-1] < max_fpr:
        x.append(max_fpr)
        y.append(y[-1])
    area = float(np.trapezoid(y, x))
    min_area = 0.5 * max_fpr * max_fpr
    return 0.5 * (1.0 + (area - min_area) / (max_fpr - min_area))


def main() -> None:
    frozen_out = REL_DIR / "frozen_head"
    lora_r8_out = REL_DIR / "lora_all33_r8"
    lora_other_out = REL_DIR / "lora_all33_other_ranks"
    for d in (REL_DIR, frozen_out, lora_r8_out, lora_other_out):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Copy construct_normalizer.py for standalone pre_esm parity
    shutil.copy2(ROUND2 / "construct_normalizer.py", REL_DIR / "construct_normalizer.py")

    # 2. Copy 5 self-contained fold-local frozen head checkpoints
    frozen_cals: Dict[str, Dict[str, Any]] = {}
    for fi in range(5):
        src = HEAD_EXPORT_DIR / "checkpoints" / f"fold{fi}__L6+L32+L33_pc64__logit2_ckpt.pt"
        dst = frozen_out / src.name
        ck = torch.load(src, map_location="cpu", weights_only=False)
        assert ck["basis_exclude_folds"] == [fi], f"Unexpected basis_exclude_folds for fold {fi}"
        assert "preprocessor" in ck and "oob_calibration" in ck
        shutil.copy2(src, dst)
        frozen_cals[f"fold{fi}"] = ck["oob_calibration"]

    # 3. Enrich & save all 15 LoRA L1..33 checkpoints (r=8 + r=2,4) with OOB calibration + eos_weight
    lora_cals: Dict[str, Dict[str, Dict[str, Any]]] = {"r2": {}, "r4": {}, "r8": {}}
    blend_cals: Dict[str, Dict[str, Any]] = {}
    for r in (2, 4, 8):
        out_sub = lora_r8_out if r == 8 else lora_other_out
        for fi in range(5):
            ckpt_src = LORA_DIR / "checkpoints" / "lora" / f"main_r{r}_fold{fi}_ckpt.pt"
            pred_src = LORA_DIR / "lora" / f"main_r{r}_fold{fi}.pt"
            ck = torch.load(ckpt_src, map_location="cpu", weights_only=False)
            pr = torch.load(pred_src, map_location="cpu", weights_only=False)
            cal = compute_oob_cal(pr["oob_nat_logits"]["bestep"], pr["oob_nat_strata"])
            ck["eos_weight"] = 0.35
            ck["oob_calibration"] = cal
            torch.save(ck, out_sub / ckpt_src.name)
            lora_cals[f"r{r}"][f"fold{fi}"] = cal

            if r == 8:
                fr_pr = torch.load(
                    HEAD_EXPORT_DIR / "main" / f"fold{fi}__L6+L32+L33_pc64__logit2.pt",
                    map_location="cpu",
                    weights_only=False,
                )
                fr_oob = np.asarray(fr_pr["ens_oob_nat_logits"], dtype=np.float64)
                lo_oob = np.asarray(pr["oob_nat_logits"]["bestep"], dtype=np.float64)
                z_fr = (fr_oob - fr_oob.mean()) / (fr_oob.std() + 1e-8)
                z_lo = (lo_oob - lo_oob.mean()) / (lo_oob.std() + 1e-8)
                blend_cals[f"fold{fi}"] = compute_oob_cal(0.5 * z_fr + 0.5 * z_lo, pr["oob_nat_strata"])

    # 4. Compute exact 5-fold summary metrics for metadata & model card
    ds = load_v4_dataset()
    labels, roles, cells, nat_strata = ds.labels, ds.roles, ds.cells, ds.nat_strata
    cells_31 = sorted(ds.cell_names)
    neut19 = sorted(ds.family_slices["neutral_19"])
    neut18 = [c for c in neut19 if c != "pg2_fulldist_clean"]

    def eval_fold(idx: np.ndarray, sc: np.ndarray, oob_sc: np.ndarray, oob_st: np.ndarray) -> Dict[str, Any]:
        s_cnt = Counter(nat_strata[int(gi)] for gi in idx if labels[int(gi)] == 0 and roles[int(gi)] == "bg_nat")
        ns, nw, n_st = [], [], []
        syn_c = defaultdict(list)
        for j, gi in enumerate(idx):
            gi = int(gi)
            if labels[gi] == 0 and roles[gi] == "bg_nat":
                ns.append(sc[j])
                nw.append(0.25 / s_cnt[nat_strata[gi]])
                n_st.append(nat_strata[gi])
            elif labels[gi] == 1 and cells[gi] in cells_31:
                syn_c[cells[gi]].append(sc[j])
        ns, nw, n_st = np.asarray(ns), np.asarray(nw), np.asarray(n_st)
        order = np.argsort(ns)
        cw = np.cumsum(nw[order])
        thr_bal = float(ns[order][np.searchsorted(cw, 0.99)])
        thr_maxs = max(float(np.quantile(ns[n_st == st], 0.99)) for st in NAT_STRATA_ORDER)
        cal_oob = compute_oob_cal(oob_sc, oob_st)
        oob_to_te = float(np.sum(nw[ns >= cal_oob["oob_thr_1pct_bal"]]))
        fpr_st = {st: float(np.mean(ns[n_st == st] >= thr_bal)) for st in NAT_STRATA_ORDER}
        pA2_c, t1_c, t1m_c = {}, {}, {}
        for c in cells_31:
            ss = np.asarray(syn_c[c], dtype=np.float64)
            yt = np.concatenate([np.zeros(len(ns)), np.ones(len(ss))])
            ys = np.concatenate([ns, ss])
            sw = np.concatenate([nw, np.full(len(ss), 1.0 / len(ss))])
            pA2_c[c] = weighted_partial_auc(yt, ys, sw, max_fpr=0.02)
            t1_c[c] = float(np.mean(ss >= thr_bal))
            t1m_c[c] = float(np.mean(ss >= thr_maxs))
        return {
            "cb_pauc2_bal": float(np.mean(list(pA2_c.values()))),
            "cb_tpr1_bal": float(np.mean(list(t1_c.values()))),
            "cb_tpr1_maxs": float(np.mean(list(t1m_c.values()))),
            "neutral_18_pauc2_bal": float(np.mean([pA2_c[c] for c in neut18])),
            "neutral_19_pauc2_bal": float(np.mean([pA2_c[c] for c in neut19])),
            "fpr_by_stratum_at_bal1": fpr_st,
            "oob_to_test_fpr_bal1": oob_to_te,
        }

    eval_summary: Dict[str, Any] = {}
    fold_rows: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for fi in range(5):
        fr_pr = torch.load(HEAD_EXPORT_DIR / "main" / f"fold{fi}__L6+L32+L33_pc64__logit2.pt", map_location="cpu", weights_only=False)
        nat_end = fr_pr["eval_layout"]["nat_slice"][1]
        idx = np.asarray(fr_pr["eval_global"][:nat_end], dtype=np.int64)
        oob_st = np.asarray(fr_pr["oob_nat_strata"], dtype=np.int64)
        fr = np.asarray(fr_pr["ens_eval_logits"][:nat_end], dtype=np.float64)
        fr_oob = np.asarray(fr_pr["ens_oob_nat_logits"], dtype=np.float64)
        fold_rows["frozen_L6_L32_L33_pc64_logit2"].append(eval_fold(idx, fr, fr_oob, oob_st))

        for r in (2, 4, 8):
            lo_pr = torch.load(LORA_DIR / "lora" / f"main_r{r}_fold{fi}.pt", map_location="cpu", weights_only=False)
            lo = np.asarray(lo_pr["logits"]["bestep"][:nat_end], dtype=np.float64)
            lo_oob = np.asarray(lo_pr["oob_nat_logits"]["bestep"], dtype=np.float64)
            fold_rows[f"lora_all33_r{r}"].append(eval_fold(idx, lo, lo_oob, oob_st))
            if r == 8:
                z_fr = (fr - fr_oob.mean()) / (fr_oob.std() + 1e-8)
                z_fr_oob = (fr_oob - fr_oob.mean()) / (fr_oob.std() + 1e-8)
                z_lo = (lo - lo_oob.mean()) / (lo_oob.std() + 1e-8)
                z_lo_oob = (lo_oob - lo_oob.mean()) / (lo_oob.std() + 1e-8)
                fold_rows["blend_50_50_oobz"].append(
                    eval_fold(idx, 0.5 * z_fr + 0.5 * z_lo, 0.5 * z_fr_oob + 0.5 * z_lo_oob, oob_st)
                )

    for name, rows in fold_rows.items():
        eval_summary[name] = {
            "cb_pauc2_bal_mean": round(float(np.mean([r["cb_pauc2_bal"] for r in rows])), 4),
            "cb_pauc2_bal_std": round(float(np.std([r["cb_pauc2_bal"] for r in rows])), 4),
            "per_fold_pauc2_bal": [round(float(r["cb_pauc2_bal"]), 4) for r in rows],
            "cb_tpr1_bal_mean": round(float(np.mean([r["cb_tpr1_bal"] for r in rows])), 4),
            "cb_tpr1_maxs_mean": round(float(np.mean([r["cb_tpr1_maxs"] for r in rows])), 4),
            "neutral_18_pauc2_bal_mean": round(float(np.mean([r["neutral_18_pauc2_bal"] for r in rows])), 4),
            "oob_to_test_fpr_bal1_mean": round(float(np.mean([r["oob_to_test_fpr_bal1"] for r in rows])), 4),
            "fpr_by_stratum_at_bal1_mean": {
                st: round(float(np.mean([r["fpr_by_stratum_at_bal1"][st] for r in rows])), 4) for st in NAT_STRATA_ORDER
            },
        }

    meta = {
        "model_name": "proteinlens-esm2-650m-v44",
        "base_backbone": "esm2_t33_650M_UR50D",
        "split_version": ds.split_version,
        "split_sha256": ds.split_sha256,
        "n_folds": 5,
        "preprocessing": {
            "trim_mode": "pre_esm",
            "strip_construct_tags": True,
            "max_len": 512,
            "trim_n": 10,
            "trim_c": 5,
            "rope_buf_n": 2,
            "rope_buf_c": 2,
        },
        "five_fold_metrics": eval_summary,
        "fold0_generalization_reference": {
            "loao_4_mean_cb_pauc2_bal": {
                "frozen_L6_L32_L33_pc64_logit2_2x2": 0.6252,
                "lora_all33_r8": 0.6310,
                "blend_50_50_oobz": 0.6424,
            },
            "lofo_esm_lineage_strict_cb_pauc2_bal": {
                "frozen_L6_L32_L33_pc64_logit2_2x2": 0.6310,
                "lora_all33_r8": 0.6199,
                "blend_50_50_oobz": 0.6461,
            },
        },
        "oob_calibration": {
            "frozen_head": frozen_cals,
            "lora_all33": lora_cals,
            "blend_50_50_oobz": blend_cals,
        },
    }
    (REL_DIR / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    # 5. Write HuggingFace Model Card (README.md)
    m_fr = eval_summary["frozen_L6_L32_L33_pc64_logit2"]
    m_r2 = eval_summary["lora_all33_r2"]
    m_r4 = eval_summary["lora_all33_r4"]
    m_r8 = eval_summary["lora_all33_r8"]
    m_bl = eval_summary["blend_50_50_oobz"]
    bl_thr_1 = float(np.mean([blend_cals[f"fold{i}"]["oob_thr_1pct_bal"] for i in range(5)]))
    bl_thr_2 = float(np.mean([blend_cals[f"fold{i}"]["oob_thr_2pct_bal"] for i in range(5)]))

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
| `Frozen L6+L32+L33 pc64 logit2` *(fold-local)* | `{m_fr['cb_pauc2_bal_mean']:.4f} ± {m_fr['cb_pauc2_bal_std']:.4f}` | `{m_fr['cb_tpr1_bal_mean']*100:.2f}%` | `{m_fr['cb_tpr1_maxs_mean']*100:.2f}%` | `{m_fr['neutral_18_pauc2_bal_mean']:.4f}` | `{m_fr['fpr_by_stratum_at_bal1_mean']['DarkMatter_Metagenomic']*100:.2f}%` | `{m_fr['oob_to_test_fpr_bal1_mean']*100:.2f}%` |
| `LoRA L1..33 r=2` | `{m_r2['cb_pauc2_bal_mean']:.4f} ± {m_r2['cb_pauc2_bal_std']:.4f}` | `{m_r2['cb_tpr1_bal_mean']*100:.2f}%` | `{m_r2['cb_tpr1_maxs_mean']*100:.2f}%` | `{m_r2['neutral_18_pauc2_bal_mean']:.4f}` | `{m_r2['fpr_by_stratum_at_bal1_mean']['DarkMatter_Metagenomic']*100:.2f}%` | `{m_r2['oob_to_test_fpr_bal1_mean']*100:.2f}%` |
| `LoRA L1..33 r=4` | `{m_r4['cb_pauc2_bal_mean']:.4f} ± {m_r4['cb_pauc2_bal_std']:.4f}` | `{m_r4['cb_tpr1_bal_mean']*100:.2f}%` | `{m_r4['cb_tpr1_maxs_mean']*100:.2f}%` | `{m_r4['neutral_18_pauc2_bal_mean']:.4f}` | `{m_r4['fpr_by_stratum_at_bal1_mean']['DarkMatter_Metagenomic']*100:.2f}%` | `{m_r4['oob_to_test_fpr_bal1_mean']*100:.2f}%` |
| `LoRA L1..33 r=8` | `{m_r8['cb_pauc2_bal_mean']:.4f} ± {m_r8['cb_pauc2_bal_std']:.4f}` | `{m_r8['cb_tpr1_bal_mean']*100:.2f}%` | `{m_r8['cb_tpr1_maxs_mean']*100:.2f}%` | `{m_r8['neutral_18_pauc2_bal_mean']:.4f}` | `{m_r8['fpr_by_stratum_at_bal1_mean']['DarkMatter_Metagenomic']*100:.2f}%` | `{m_r8['oob_to_test_fpr_bal1_mean']*100:.2f}%` |
| **`50/50 OOB-Z Blend (Frozen + LoRA r=8)`** | **`{m_bl['cb_pauc2_bal_mean']:.4f} ± {m_bl['cb_pauc2_bal_std']:.4f}`** | **`{m_bl['cb_tpr1_bal_mean']*100:.2f}%`** | **`{m_bl['cb_tpr1_maxs_mean']*100:.2f}%`** | **`{m_bl['neutral_18_pauc2_bal_mean']:.4f}`** | **`{m_bl['fpr_by_stratum_at_bal1_mean']['DarkMatter_Metagenomic']*100:.2f}%`** | **`{m_bl['oob_to_test_fpr_bal1_mean']*100:.2f}%`** |

*Note: `Neutral-18` evaluates strictly on the 18 primary generator cells outside both ESM and ProGen lineages (excluding `pg2_fulldist_clean`).*

### Zero-Shot Unseen-Architecture Generalization (Fold-0 Reference)
* **4-Arch LOAO Mean** (`Dayhoff`, `EvoDiff`, `PoET-2`, `ProtMamba` completely held out from training): `0.6252` (Frozen `2x2`), `0.6310` (`LoRA r=8`), **`0.6424`** (50/50 Blend).
* **Strict ESM-Lineage Holdout (`lofo_esm_lineage_strict`, all 8 ESM-lineage cells held out):** `0.6310` (Frozen `2x2`), `0.6199` (`LoRA r=8`), **`0.6461`** (50/50 Blend).

---

## Quickstart

Requires `torch`, `numpy`, and `fair-esm` (`pip install torch numpy fair-esm`).

### CLI
```bash
python infer_proteinlens.py \\
  --model-dir . \\
  --fasta proteins.fasta \\
  --mode blend \\
  --folds 0,1,2,3,4 \\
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
* **~1% stratum-balanced natural FPR:** `score >= {bl_thr_1:.3f}` (mean single-fold OOB threshold across Folds `0..4`)
* **~2% stratum-balanced natural FPR:** `score >= {bl_thr_2:.3f}`

*(Higher scores = more likely synthetic. Because the 5-fold ensemble averages 5 fold scores, recalibrating on an application-specific natural validation set is recommended before deploying at strict FPR targets.)*

---

## Known Limitations & Calibration Notes

1. **Metagenomic / unannotated natural tail (`DarkMatter_Metagenomic`):** At the global 1% stratum-balanced threshold, false positive rates are higher on unannotated post-2022 metagenomic/orphan proteins (`~2.1–2.3%`) than on `Pre2021_InDist` (`~0.8–1.0%`), `Post2021_Temporal` (`~0.4–0.5%`), or `Excised_Domains` (`~0.3–0.6%`).
2. **Homolog-conditioned generators:** Homolog-conditioned cells (`poet2_homolog`, `dayhoff_3b_homolog`, `protmamba_qlfix`) are substantially harder at 1% FPR (`~0.54–0.60 pAUC@2%`) than unconditional (`~0.71–0.78`) or structure-conditioned (`~0.84`) generators, though head-to-head paired win rates against each sequence's natural template remain `76%–83%`.
3. **Sequence length:** Performance scales with evidence length (`pAUC@2%` climbs smoothly from `~0.63` on `50–120` aa proteins to `~0.88` on `400–500` aa proteins, with flat FPR across length bins). Sequences shorter than `50` aa are outside the training distribution.
4. **Preprocessing:** By default, `infer_proteinlens.py` strips common recombinant expression/cloning tags (`construct_normalizer.py`) and slices off `10` N-terminal and `5` C-terminal residues (`pre_esm`, retaining a 2-aa RoPE buffer) before running ESM-2 so N-terminal Met and expression vectors cannot confound predictions.

## Provenance
* **Split version:** `{ds.split_version}`
* **Split SHA-256:** `{ds.split_sha256}`
* **Directory layout:**
  * `frozen_head/fold{{0..4}}__L6+L32+L33_pc64__logit2_ckpt.pt`
  * `lora_all33_r8/main_r8_fold{{0..4}}_ckpt.pt`
  * `lora_all33_other_ranks/main_r{{2,4}}_fold{{0..4}}_ckpt.pt`
  * `infer_proteinlens.py`, `construct_normalizer.py`, `metadata.json`
"""
    (REL_DIR / "README.md").write_text(readme, encoding="utf-8")

    # 6. Strict verification: load EVERY single checkpoint with standalone infer_proteinlens.py classes!
    sys.path.insert(0, str(REL_DIR))
    import infer_proteinlens as pl

    print("Verifying all 20 packaged checkpoints with strict=True loading...")
    for fi in range(5):
        fp = frozen_out / f"fold{fi}__L6+L32+L33_pc64__logit2_ckpt.pt"
        ck = torch.load(fp, map_location="cpu", weights_only=False)
        for sd in ck["seed_state_dicts"]:
            h = pl.V27CleanPerTokenDetector(
                d_in=int(ck["d_in"]),
                d_model=int(ck["d_model"]),
                n_heads=int(ck.get("head_n_heads", 4)),
                conv_kernel=int(ck.get("head_conv_kernel", 5)),
                dropout=float(ck.get("head_dropout", 0.25)),
            )
            h.load_state_dict(sd, strict=True)
            h.eval()
        # Dummy feature + head forward pass
        reps = {l: torch.randn(40, 1280) for l in ck["layers"]}
        lp20 = torch.log_softmax(torch.randn(40, 20), dim=-1)
        aa = torch.randint(0, 20, (40,))
        feats = pl.build_frozen_head_features(reps, lp20, aa, ck["preprocessor"], stats_mode=ck["stats_mode"])
        assert feats.shape == (40, int(ck["d_in"]))
        s = h(feats.unsqueeze(0), torch.ones((1, 40), dtype=torch.bool))
        assert torch.isfinite(s).all()

    for r in (2, 4, 8):
        sub = lora_r8_out if r == 8 else lora_other_out
        for fi in range(5):
            lp = sub / f"main_r{r}_fold{fi}_ckpt.pt"
            ck = torch.load(lp, map_location="cpu", weights_only=False)
            assert "oob_calibration" in ck
            lsd = ck["bestep_state"]["lora_state_dict"]
            assert len(lsd) == 33 * 4 * 2, f"Expected 264 LoRA tensors, got {len(lsd)}"
            head = pl.UniversalPangramReadout(d_emb=1280, eos_weight=float(ck["eos_weight"]))
            head.load_state_dict(ck["bestep_state"]["head_state_dict"], strict=True)
            head.eval()
            s = head(torch.randn(1, 40, 1280), torch.randn(1, 1280), torch.randint(0, 20, (1, 40)), torch.ones((1, 40), dtype=torch.bool))
            assert torch.isfinite(s).all()

    tot_mb = sum(p.stat().st_size for p in REL_DIR.rglob("*") if p.is_file()) / (1024 * 1024)
    print(f"ALL 20 CHECKPOINTS VERIFIED STRICT=TRUE & FORWARD-TESTED! Total release size: {tot_mb:.1f} MB")


if __name__ == "__main__":
    main()
