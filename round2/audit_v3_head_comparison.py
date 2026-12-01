#!/usr/bin/env python3
"""Forensic audit comparing PerTokenDetector v3 head-only results against all prior head runs
(v2.1, v2.2, v2.4, v2.6, slim_head_v26, v2.7 pilot, v2.7 main, v2.7 clean_186d, v2.7 scalars_192d).

Answers: Are v3's gains real generalization or artifacts of training data / stratum calibration /
small-N cell backfill / ensembling / surface shortcuts?

Outputs:
  - round2/audit_v3_head_comparison_report.txt
  - round2/audit_v3_head_comparison.json
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROUND2_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND2_DIR.parent
if str(ROUND2_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND2_DIR))

from audit_full_dataset_confounders import (  # noqa: E402
    SCALAR_FEAT_NAMES,
    cohens_d,
    extract_features_parallel,
)
from common import parse_fasta  # noqa: E402
from train_pertoken_detector import load_pertoken_benchmark_sequences  # noqa: E402

SEED = 42
STRATA = ["Pre2021_InDist", "Post2021_Temporal", "DarkMatter_Metagenomic", "Excised_Domains"]


def pauc_at(y_true: np.ndarray, scores: np.ndarray, max_fpr: float = 0.02) -> float:
    return float(roc_auc_score(y_true, scores, max_fpr=max_fpr))


def auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    return float(roc_auc_score(y_true, scores))


def load_oof_tsv(path: Path) -> List[Dict[str, str]]:
    with open(path) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def load_w55_tsv(path: Path) -> List[Dict[str, str]]:
    with open(path) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def index_oof(rows: List[Dict[str, str]], logit_col: str) -> Dict[Tuple[int, str, str, int], Dict[str, Any]]:
    out = {}
    for r in rows:
        val = r.get(logit_col, "")
        if val == "" or val == "nan":
            continue
        v = float(val)
        if not math.isfinite(v):
            continue
        k = (int(r["fold"]), r["kind"], r["source"], int(r["local_idx"]))
        out[k] = {
            "fold": int(r["fold"]),
            "kind": r["kind"],
            "source": r["source"],
            "arch": r["arch"],
            "conditioning": r["conditioning"],
            "local_idx": int(r["local_idx"]),
            "global_idx": int(r["global_idx"]),
            "raw_len": int(r["raw_len"]),
            "int_len": int(r["int_len"]),
            "logit": v,
        }
    return out


def index_w55(rows: List[Dict[str, str]], logit_col: str) -> Dict[int, Dict[str, Any]]:
    out = {}
    for r in rows:
        val = r.get(logit_col, "")
        if val == "" or val == "nan":
            continue
        v = float(val)
        if not math.isfinite(v):
            continue
        gi = int(r["global_idx"])
        out[gi] = {
            "cell": r["cell"],
            "arch": r["arch"],
            "conditioning": r["conditioning"],
            "local_idx": int(r["local_idx"]),
            "global_idx": gi,
            "raw_len": int(r["raw_len"]),
            "int_len": int(r["int_len"]),
            "clean80": int(r.get("is_clean_lt25_cov80", "1")),
            "clean50": int(r.get("is_clean_lt25_cov50", "1")),
            "logit": v,
        }
    return out


def eval_oof_mode(
    oof_idx: Dict[Tuple[int, str, str, int], Dict[str, Any]],
    folds: Sequence[int],
    w55_idx: Optional[Dict[int, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Compute exact per-fold, cell-balanced, Large-N, Small-N, regime, stratum, and ROC-band metrics."""
    per_fold = {}
    per_cell_fold: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    all_nat_by_st: Dict[str, List[float]] = defaultdict(list)

    for f in folds:
        nat_rows = [v for v in oof_idx.values() if v["fold"] == f and v["kind"] == "natural"]
        syn_rows = [v for v in oof_idx.values() if v["fold"] == f and v["kind"] == "synthetic"]
        if not nat_rows or not syn_rows:
            continue
        sn = np.array([r["logit"] for r in nat_rows], dtype=np.float64)
        st = np.array([r["source"] for r in nat_rows])
        q99_pool = float(np.quantile(sn, 0.99))
        q99_st = {s: float(np.quantile(sn[st == s], 0.99)) for s in STRATA if np.any(st == s)}
        q99_max_st = max(q99_st.values()) if q99_st else q99_pool
        q50_st = {s: float(np.median(sn[st == s])) for s in STRATA if np.any(st == s)}

        for s in STRATA:
            all_nat_by_st[s].extend(sn[st == s].tolist())

        # Group synthetics by cell
        by_cell: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in syn_rows:
            by_cell[r["source"]].append(r)

        cells_m = {}
        for cell, crows in sorted(by_cell.items()):
            ss = np.array([r["logit"] for r in crows], dtype=np.float64)
            y = np.r_[np.zeros(len(sn)), np.ones(len(ss))]
            sc = np.r_[sn, ss]
            p2 = pauc_at(y, sc, 0.02)
            p1 = pauc_at(y, sc, 0.01)
            auc = auroc(y, sc)
            # Band TPRs at exact natural quantiles
            tprs = {}
            for fpr_pct in [0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]:
                thr = float(np.quantile(sn, 1.0 - fpr_pct / 100.0))
                tprs[fpr_pct] = float(np.mean(ss >= thr))
            # Stratum-specific AUROC and TPR@1%
            st_aucs = {}
            st_tprs = {}
            for s in STRATA:
                sns = sn[st == s]
                ys = np.r_[np.zeros(len(sns)), np.ones(len(ss))]
                scs = np.r_[sns, ss]
                st_aucs[s] = auroc(ys, scs)
                st_tprs[s] = float(np.mean(ss >= q99_st[s]))
            tpr_maxst = float(np.mean(ss >= q99_max_st))
            cm = {
                "n": len(crows),
                "cond": crows[0]["conditioning"],
                "arch": crows[0]["arch"],
                "pauc2": p2,
                "pauc1": p1,
                "auroc": auc,
                "tpr1_pool": tprs[1.0],
                "tpr1_maxst": tpr_maxst,
                "tprs": tprs,
                "st_aucs": st_aucs,
                "st_tprs": st_tprs,
                "syn_q10": float(np.quantile(ss, 0.10)),
                "syn_q25": float(np.quantile(ss, 0.25)),
                "syn_q50": float(np.quantile(ss, 0.50)),
                "syn_q75": float(np.quantile(ss, 0.75)),
                "syn_q90": float(np.quantile(ss, 0.90)),
            }
            cells_m[cell] = cm
            per_cell_fold[cell].append(cm)

        lgn_cells = [c for c, m in cells_m.items() if m["n"] >= 80]
        smn_cells = [c for c, m in cells_m.items() if m["n"] < 80]

        # Cross-stratum FPR at InD 1% and Pool 1%
        fpr_at_ind1 = {s: float(np.mean(sn[st == s] >= q99_st["Pre2021_InDist"])) for s in STRATA}
        fpr_at_pool1 = {s: float(np.mean(sn[st == s] >= q99_pool)) for s in STRATA}

        # W55 eval against this fold's naturals (if provided)
        w55_m = None
        if w55_idx is not None:
            w55_cells: Dict[str, List[float]] = defaultdict(list)
            for r in w55_idx.values():
                if r["clean80"] == 1:
                    w55_cells[r["cell"]].append(r["logit"])
            wc_res = {}
            for c, vals in sorted(w55_cells.items()):
                ss = np.array(vals, dtype=np.float64)
                y = np.r_[np.zeros(len(sn)), np.ones(len(ss))]
                sc = np.r_[sn, ss]
                wc_res[c] = {
                    "n": len(vals),
                    "pauc2": pauc_at(y, sc, 0.02),
                    "auroc": auroc(y, sc),
                    "tpr1_pool": float(np.mean(ss >= q99_pool)),
                    "tpr1_ind": float(np.mean(ss >= q99_st["Pre2021_InDist"])),
                    "tpr1_dark": float(np.mean(ss >= q99_st["DarkMatter_Metagenomic"])),
                    "tpr1_maxst": float(np.mean(ss >= q99_max_st)),
                }
            w55_m = {
                "cb_pauc2": float(np.mean([m["pauc2"] for m in wc_res.values()])),
                "cb_auroc": float(np.mean([m["auroc"] for m in wc_res.values()])),
                "cb_tpr1_pool": float(np.mean([m["tpr1_pool"] for m in wc_res.values()])),
                "cb_tpr1_ind": float(np.mean([m["tpr1_ind"] for m in wc_res.values()])),
                "cb_tpr1_dark": float(np.mean([m["tpr1_dark"] for m in wc_res.values()])),
                "cb_tpr1_maxst": float(np.mean([m["tpr1_maxst"] for m in wc_res.values()])),
                "cells": wc_res,
            }

        per_fold[f] = {
            "q99_pool": q99_pool,
            "q99_st": q99_st,
            "q99_max_st": q99_max_st,
            "q50_st": q50_st,
            "fpr_at_ind1": fpr_at_ind1,
            "fpr_at_pool1": fpr_at_pool1,
            "cb_pauc2": float(np.mean([m["pauc2"] for m in cells_m.values()])),
            "cb_pauc1": float(np.mean([m["pauc1"] for m in cells_m.values()])),
            "lgn_pauc2": float(np.mean([cells_m[c]["pauc2"] for c in lgn_cells])),
            "smn_pauc2": float(np.mean([cells_m[c]["pauc2"] for c in smn_cells])),
            "cb_auroc": float(np.mean([m["auroc"] for m in cells_m.values()])),
            "lgn_auroc": float(np.mean([cells_m[c]["auroc"] for c in lgn_cells])),
            "smn_auroc": float(np.mean([cells_m[c]["auroc"] for c in smn_cells])),
            "cb_tpr1_pool": float(np.mean([m["tpr1_pool"] for m in cells_m.values()])),
            "lgn_tpr1_pool": float(np.mean([cells_m[c]["tpr1_pool"] for c in lgn_cells])),
            "smn_tpr1_pool": float(np.mean([cells_m[c]["tpr1_pool"] for c in smn_cells])),
            "cb_tpr1_maxst": float(np.mean([m["tpr1_maxst"] for m in cells_m.values()])),
            "cb_tpr1_st": {s: float(np.mean([m["st_tprs"][s] for m in cells_m.values()])) for s in STRATA},
            "cb_auroc_st": {s: float(np.mean([m["st_aucs"][s] for m in cells_m.values()])) for s in STRATA},
            "cb_tprs": {
                fp: float(np.mean([m["tprs"][fp] for m in cells_m.values()]))
                for fp in [0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
            },
            "cells": cells_m,
            "w55": w55_m,
        }

    # Aggregate across folds
    flist = sorted(per_fold.keys())
    agg: Dict[str, Any] = {"folds": flist, "per_fold": per_fold}
    for k in [
        "cb_pauc2", "cb_pauc1", "lgn_pauc2", "smn_pauc2",
        "cb_auroc", "lgn_auroc", "smn_auroc",
        "cb_tpr1_pool", "lgn_tpr1_pool", "smn_tpr1_pool", "cb_tpr1_maxst",
    ]:
        agg[k] = float(np.mean([per_fold[f][k] for f in flist]))
    agg["cb_tpr1_st"] = {s: float(np.mean([per_fold[f]["cb_tpr1_st"][s] for f in flist])) for s in STRATA}
    agg["cb_auroc_st"] = {s: float(np.mean([per_fold[f]["cb_auroc_st"][s] for f in flist])) for s in STRATA}
    agg["fpr_at_ind1"] = {s: float(np.mean([per_fold[f]["fpr_at_ind1"][s] for f in flist])) for s in STRATA}
    agg["fpr_at_pool1"] = {s: float(np.mean([per_fold[f]["fpr_at_pool1"][s] for f in flist])) for s in STRATA}
    agg["cb_tprs"] = {
        fp: float(np.mean([per_fold[f]["cb_tprs"][fp] for f in flist]))
        for fp in [0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
    }
    if all(per_fold[f]["w55"] is not None for f in flist):
        agg["w55"] = {
            k: float(np.mean([per_fold[f]["w55"][k] for f in flist]))
            for k in ["cb_pauc2", "cb_auroc", "cb_tpr1_pool", "cb_tpr1_ind", "cb_tpr1_dark", "cb_tpr1_maxst"]
        }
        w55_cells_agg = {}
        for c in per_fold[flist[0]]["w55"]["cells"]:
            w55_cells_agg[c] = {
                k: float(np.mean([per_fold[f]["w55"]["cells"][c][k] for f in flist]))
                for k in ["pauc2", "auroc", "tpr1_pool", "tpr1_ind", "tpr1_dark", "tpr1_maxst"]
            }
            w55_cells_agg[c]["n"] = per_fold[flist[0]]["w55"]["cells"][c]["n"]
        agg["w55"]["cells"] = w55_cells_agg

    # Per-cell mean across folds
    agg["cells"] = {}
    for c, mlist in sorted(per_cell_fold.items()):
        agg["cells"][c] = {
            "n_per_fold": mlist[0]["n"],
            "cond": mlist[0]["cond"],
            "arch": mlist[0]["arch"],
            "pauc2": float(np.mean([m["pauc2"] for m in mlist])),
            "auroc": float(np.mean([m["auroc"] for m in mlist])),
            "tpr1_pool": float(np.mean([m["tpr1_pool"] for m in mlist])),
            "tpr1_maxst": float(np.mean([m["tpr1_maxst"] for m in mlist])),
            "syn_q10": float(np.mean([m["syn_q10"] for m in mlist])),
            "syn_q50": float(np.mean([m["syn_q50"] for m in mlist])),
            "syn_q90": float(np.mean([m["syn_q90"] for m in mlist])),
        }
    return agg


def inspect_checkpoint_weights(ckpt_path: Path, label: str) -> Dict[str, Any]:
    d = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    d_tok = int(d.get("d_tok", 0))
    n_pcs_l12 = int(d.get("n_pcs_l12", 0))
    leg_mode = d.get("legacy_scalar_mode", "all6" if d.get("include_legacy_scalars") else "none")
    hsd = d.get("head_state_dict")
    hsds = d.get("head_state_dicts")
    sd_list: List[Dict[str, torch.Tensor]] = []
    if isinstance(hsds, list) and hsds:
        sd_list = [s for s in hsds if isinstance(s, dict)]
    elif isinstance(hsd, dict):
        sd_list = [hsd]
    if not sd_list:
        return {"label": label, "d_tok": d_tok, "error": "no head_state_dict(s)"}
    col_norms_list = []
    out_w_norms = []
    for sd in sd_list:
        for k, v in sd.items():
            if k.endswith("in_proj.0.weight"):
                col_norms_list.append(torch.linalg.norm(v.float(), dim=0).numpy())
            if k.endswith("out_head.weight") or k.endswith("head.weight") or k.endswith("fc_out.weight"):
                out_w_norms.append(float(v.float().norm().item()))
    if not col_norms_list:
        return {"label": label, "d_tok": d_tok, "error": "no in_proj.0.weight"}
    col_norms = np.mean(col_norms_list, axis=0)
    # Feature layout in V27CleanTokenPreprocessor:
    # 0..151: base 152d (L24+L33), 152..152+n_pcs_l12+1: L12 (34d), last 2 or 6: scalars
    base_e = float(np.sum(col_norms[:152] ** 2))
    tot_e = float(np.sum(col_norms ** 2))
    l12_end = 152 + (n_pcs_l12 + 2 if n_pcs_l12 > 0 else 0)
    l12_e = float(np.sum(col_norms[152:l12_end] ** 2)) if l12_end > 152 else 0.0
    info: Dict[str, Any] = {
        "label": label,
        "d_tok": d_tok,
        "n_heads_ens": len(col_norms_list),
        "n_pcs_l12": n_pcs_l12,
        "legacy_scalar_mode": leg_mode,
        "mean_col_norm": float(np.mean(col_norms)),
        "max_col_norm": float(np.max(col_norms)),
        "total_in_proj_fro": float(np.sqrt(tot_e)),
        "base152_energy_frac": round(base_e / max(1e-9, tot_e), 4),
        "l12_energy_frac": round(l12_e / max(1e-9, tot_e), 4),
        "thresholds": {k: round(float(v), 3) for k, v in (d.get("thresholds") or {}).items() if isinstance(v, (int, float))},
    }
    if leg_mode == "logit2":
        info["scalar_col_norms"] = {
            "margin_lp": round(float(col_norms[-2]), 4),
            "rank_mass": round(float(col_norms[-1]), 4),
        }
        info["scalar_energy_frac"] = round(float(np.sum(col_norms[-2:] ** 2) / max(1e-9, tot_e)), 4)
    elif leg_mode == "all6":
        names = ["margin_lp", "rank_mass", "off24", "off33", "norm24", "norm33"]
        info["scalar_col_norms"] = {nm: round(float(col_norms[-6 + i]), 4) for i, nm in enumerate(names)}
        info["scalar_energy_frac"] = round(float(np.sum(col_norms[-6:] ** 2) / max(1e-9, tot_e)), 4)
    else:
        info["scalar_col_norms"] = {}
        info["scalar_energy_frac"] = 0.0
    return info


def main() -> None:
    t0 = time.time()
    out_lines: List[str] = []

    def P(s: str = "") -> None:
        out_lines.append(s)
        print(s)

    P("=" * 130)
    P("FORENSIC AUDIT: PER-TOKEN DETECTOR v3 HEAD-ONLY vs ALL PRIOR HEAD RUNS")
    P("=" * 130)

    # Load all prediction TSVs
    oof_v3 = load_oof_tsv(ROUND2_DIR / "oof_predictions_v3.tsv")
    w55_v3 = load_w55_tsv(ROUND2_DIR / "wave55_stress_predictions_v3.tsv")
    oof_v27 = load_oof_tsv(ROUND2_DIR / "oof_predictions_v2_7.tsv")
    w55_v27 = load_w55_tsv(ROUND2_DIR / "wave55_stress_predictions_v2_7.tsv")
    oof_c186 = load_oof_tsv(ROUND2_DIR / "ablation_v2_7_fullhead/clean_186d/oof_predictions_clean186.tsv")
    w55_c186 = load_w55_tsv(ROUND2_DIR / "ablation_v2_7_fullhead/clean_186d/wave55_stress_predictions_clean186.tsv")
    oof_s192 = load_oof_tsv(ROUND2_DIR / "ablation_v2_7_fullhead/scalars_192d/oof_predictions_scalars192.tsv")
    w55_s192 = load_w55_tsv(ROUND2_DIR / "ablation_v2_7_fullhead/scalars_192d/wave55_stress_predictions_scalars192.tsv")
    oof_p27 = load_oof_tsv(ROUND2_DIR / "pilot_stage_a_v2_7/oof_predictions_v2_7.tsv")
    w55_p27 = load_w55_tsv(ROUND2_DIR / "pilot_stage_a_v2_7/wave55_stress_predictions_v2_7.tsv")
    oof_v26 = load_oof_tsv(ROUND2_DIR / "oof_predictions_v2_6.tsv")
    w55_v26 = load_w55_tsv(ROUND2_DIR / "wave55_stress_predictions_v2_6.tsv")
    oof_v24 = load_oof_tsv(ROUND2_DIR / "oof_predictions_v2_4.tsv")
    w55_v24 = load_w55_tsv(ROUND2_DIR / "wave55_stress_predictions_v2_4.tsv")

    # Define head models to evaluate
    # (label, oof_rows, w55_rows, oof_col, w55_col, folds_avail, w55_nfolds)
    models_spec = [
        ("v2.1_fused (F0+1)", oof_v3, w55_v3, "logit_v21_fused", "ens_logit_v21_fused", [0, 1], 2),
        ("v2.2_posneg (F0+1)", oof_v3, w55_v3, "logit_v22_posneg_scr", "ens_logit_v22_posneg_scr", [0, 1], 2),
        ("v2.4_head16_frz (F0)", oof_v24, w55_v24, "logit_v24_head16_frozen", "ens_logit_v24_head16_frozen", [0], 1),
        ("v2.6_head16_frz (F0)", oof_v26, w55_v26, "logit_v26_head16_frozen", "ens_logit_v26_head16_frozen", [0], 1),
        ("v2.6_lora_bestep (F0, ref)", oof_v26, w55_v26, "logit_lora_r32_qkv_ffn_bestep", "ens_logit_lora_r32_qkv_ffn_bestep", [0], 1),
        ("v2.7_pilot_152d_ens (F0+1)", oof_p27, w55_p27, "logit_v27_head16_152d_ens", "ens_logit_v27_head16_152d_ens", [0, 1], 2),
        ("v2.7_pilot_186d_ens (F0+1)", oof_p27, w55_p27, "logit_v27_head16_186d_ens", "ens_logit_v27_head16_186d_ens", [0, 1], 2),
        ("v2.7_abl_clean186_best (F0)", oof_c186, w55_c186, "logit_v27_head16_best", "ens_logit_v27_head16_best", [0], 1),
        ("v2.7_abl_clean186_ens (F0)", oof_c186, w55_c186, "logit_v27_head16_ens", "ens_logit_v27_head16_ens", [0], 1),
        ("v2.7_abl_scal192_best (F0)", oof_s192, w55_s192, "logit_v27_head16_best", "ens_logit_v27_head16_best", [0], 1),
        ("v2.7_abl_scal192_ens (F0)", oof_s192, w55_s192, "logit_v27_head16_ens", "ens_logit_v27_head16_ens", [0], 1),
        ("v2.7_main_head16_best (F0+1)", oof_v27, w55_v27, "logit_v27_head16_best", "ens_logit_v27_head16_best", [0, 1], 2),
        ("v2.7_main_head16_ens (F0+1)", oof_v27, w55_v27, "logit_v27_head16_ens", "ens_logit_v27_head16_ens", [0, 1], 2),
        ("v2.7_ens_head_lora (F0+1, ref)", oof_v27, w55_v27, "logit_v27_ens_head_lora", "ens_logit_v27_ens_head_lora", [0, 1], 2),
        ("v3_head16_best (F0+1)", oof_v3, w55_v3, "logit_v27_head16_best", "ens_logit_v27_head16_best", [0, 1], 2),
        ("v3_head16_ens (F0+1)", oof_v3, w55_v3, "logit_v27_head16_ens", "ens_logit_v27_head16_ens", [0, 1], 2),
    ]

    # Map W55 clean_cov80 mask from v3 (authoritative) so v2.4/v2.6 without clean80 col use exact same 2522 seqs
    w55_clean80_gis = {int(r["global_idx"]) for r in w55_v3 if int(r["is_clean_lt25_cov80"]) == 1}

    results: Dict[str, Any] = {}
    indexed_oof: Dict[str, Any] = {}
    indexed_w55: Dict[str, Any] = {}

    for label, orows, wrows, ocol, wcol, flist, wn in models_spec:
        oi = index_oof(orows, ocol)
        wi = index_w55(wrows, wcol)
        # Ensure exact same clean80 set across all runs
        for gi, rec in wi.items():
            rec["clean80"] = 1 if gi in w55_clean80_gis else 0
        indexed_oof[label] = oi
        indexed_w55[label] = wi
        res_all = eval_oof_mode(oi, flist, wi)
        res_f0 = eval_oof_mode(oi, [0], wi)
        results[label] = {"all_folds": res_all, "fold0": res_f0, "w55_nfolds": wn}

    # -------------------------------------------------------------------------
    # SECTION 1: MASTER COMPARISON TABLE (FOLD 0 LIKE-FOR-LIKE + 2-FOLD)
    # -------------------------------------------------------------------------
    P("\n1A. MASTER HEAD COMPARISON — FOLD 0 ONLY (EXACT LIKE-FOR-LIKE ON PART-B; NOTE W55 ENSEMBLE FOLDS IN 'W55F'):")
    hdr = (
        f"  {'Model':<30} | {'PB pA2':>6} | {'LgN p2':>6} | {'SmN p2':>6} | {'PB AUC':>6} | {'PB@1%P':>6} | {'PB@1%M':>6} | "
        f"{'W55F':>4} | {'W55 p2':>6} | {'W55AUC':>6} | {'W55@1P':>6} | {'W55@1I':>6} | {'W55@1M':>6}"
    )
    P(hdr)
    P("  " + "-" * (len(hdr) - 2))
    for label, _, _, _, _, _, wn in models_spec:
        r = results[label]["fold0"]
        w = r["w55"]
        P(
            f"  {label:<30} | {r['cb_pauc2']:>6.4f} | {r['lgn_pauc2']:>6.4f} | {r['smn_pauc2']:>6.4f} | "
            f"{r['cb_auroc']:>6.4f} | {100*r['cb_tpr1_pool']:>5.2f}% | {100*r['cb_tpr1_maxst']:>5.2f}% | "
            f"{wn:>3d}f | {w['cb_pauc2']:>6.4f} | {w['cb_auroc']:>6.4f} | {100*w['cb_tpr1_pool']:>5.2f}% | "
            f"{100*w['cb_tpr1_ind']:>5.2f}% | {100*w['cb_tpr1_maxst']:>5.2f}%"
        )

    P("\n1B. MASTER HEAD COMPARISON — 2-FOLD [0, 1] LIKE-FOR-LIKE (BOTH PART-B AND W55 ARE 2-FOLD):")
    P(hdr)
    P("  " + "-" * (len(hdr) - 2))
    for label, _, _, _, _, flist, wn in models_spec:
        if len(flist) < 2:
            continue
        r = results[label]["all_folds"]
        w = r["w55"]
        P(
            f"  {label:<30} | {r['cb_pauc2']:>6.4f} | {r['lgn_pauc2']:>6.4f} | {r['smn_pauc2']:>6.4f} | "
            f"{r['cb_auroc']:>6.4f} | {100*r['cb_tpr1_pool']:>5.2f}% | {100*r['cb_tpr1_maxst']:>5.2f}% | "
            f"{wn:>3d}f | {w['cb_pauc2']:>6.4f} | {w['cb_auroc']:>6.4f} | {100*w['cb_tpr1_pool']:>5.2f}% | "
            f"{100*w['cb_tpr1_ind']:>5.2f}% | {100*w['cb_tpr1_maxst']:>5.2f}%"
        )
        # Print F0 vs F1 breakdown
        f0 = r["per_fold"][0]
        f1 = r["per_fold"][1]
        P(
            f"    -> F0 vs F1: PB pA2 ({f0['cb_pauc2']:.4f} vs {f1['cb_pauc2']:.4f}), "
            f"LgN ({f0['lgn_pauc2']:.4f} vs {f1['lgn_pauc2']:.4f}), "
            f"SmN ({f0['smn_pauc2']:.4f} vs {f1['smn_pauc2']:.4f}), "
            f"AUC ({f0['cb_auroc']:.4f} vs {f1['cb_auroc']:.4f}), "
            f"W55 pA2 ({f0['w55']['cb_pauc2']:.4f} vs {f1['w55']['cb_pauc2']:.4f})"
        )

    # -------------------------------------------------------------------------
    # SECTION 2: FULL ROC OPERATING CURVE (WHY DID AUROC DROP -0.020 WHILE pAUC@2% HELD?)
    # -------------------------------------------------------------------------
    P("\n2. FULL ROC OPERATING-POINT PROFILE (PART-B CB TPR AT EXACT POOLED NATURAL FPRs, FOLDS 0+1):")
    fpr_pts = [0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
    P("  " + f"{'Model':<30} | {'pAUC1%':>6} | {'pAUC2%':>6} | {'AUROC':>6} | " + " | ".join(f"{f:>5.2f}%" for f in fpr_pts))
    P("  " + "-" * 124)
    for label in [
        "v2.7_main_head16_best (F0+1)",
        "v2.7_main_head16_ens (F0+1)",
        "v2.7_ens_head_lora (F0+1, ref)",
        "v3_head16_best (F0+1)",
        "v3_head16_ens (F0+1)",
    ]:
        r = results[label]["all_folds"]
        vals = " | ".join(f"{100*r['cb_tprs'][fp]:>5.1f}%" for fp in fpr_pts)
        P(f"  {label:<30} | {r['cb_pauc1']:>6.4f} | {r['cb_pauc2']:>6.4f} | {r['cb_auroc']:>6.4f} | {vals}")

    # Check Fold-0 ROC curve including scalars_192d and clean_186d
    P("\n  (Fold-0 ROC profile including v2.7 ablation heads):")
    for label in [
        "v2.6_head16_frz (F0)",
        "v2.7_abl_clean186_ens (F0)",
        "v2.7_abl_scal192_ens (F0)",
        "v2.7_main_head16_ens (F0+1)",
        "v3_head16_ens (F0+1)",
    ]:
        r = results[label]["fold0"]
        vals = " | ".join(f"{100*r['cb_tprs'][fp]:>5.1f}%" for fp in fpr_pts)
        P(f"  {label:<30} | {r['cb_pauc1']:>6.4f} | {r['cb_pauc2']:>6.4f} | {r['cb_auroc']:>6.4f} | {vals}")

    # -------------------------------------------------------------------------
    # SECTION 3: NATURAL STRATUM CALIBRATION & THRESHOLD SHIFT AUDIT (ARTIFACT TEST #1)
    # -------------------------------------------------------------------------
    P("\n3. NATURAL STRATUM CALIBRATION & THRESHOLD-SHIFT AUDIT (FOLDS 0+1):")
    for label in [
        "v2.7_main_head16_ens (F0+1)",
        "v2.7_ens_head_lora (F0+1, ref)",
        "v3_head16_best (F0+1)",
        "v3_head16_ens (F0+1)",
    ]:
        r = results[label]["all_folds"]
        P(f"\n  [{label}]")
        P(f"    {'Stratum':<24} | {'F0 q50':>7} | {'F0 q99':>7} | {'F1 q50':>7} | {'F1 q99':>7} | {'FPR@Pool1%':>10} | {'FPR@InD1%':>9} | {'CB@1%St':>7} | {'CB AUC_St':>9}")
        for s in STRATA:
            f0 = r["per_fold"][0]
            f1 = r["per_fold"][1]
            P(
                f"    {s:<24} | {f0['q50_st'][s]:>+7.2f} | {f0['q99_st'][s]:>+7.2f} | "
                f"{f1['q50_st'][s]:>+7.2f} | {f1['q99_st'][s]:>+7.2f} | "
                f"{100*r['fpr_at_pool1'][s]:>9.2f}% | {100*r['fpr_at_ind1'][s]:>8.2f}% | "
                f"{100*r['cb_tpr1_st'][s]:>6.2f}% | {r['cb_auroc_st'][s]:>9.4f}"
            )
        f0 = r["per_fold"][0]
        f1 = r["per_fold"][1]
        P(
            f"    Pool q99: F0={f0['q99_pool']:+.2f}, F1={f1['q99_pool']:+.2f} | "
            f"Max-Stratum q99: F0={f0['q99_max_st']:+.2f}, F1={f1['q99_max_st']:+.2f} | "
            f"PB@1%MaxSt={100*r['cb_tpr1_maxst']:.2f}% | W55@1%MaxSt={100*r['w55']['cb_tpr1_maxst']:.2f}%"
        )

    # -------------------------------------------------------------------------
    # SECTION 4: TRAINING DATA VOLUME, MATCHED-PAIR RATE & PER-CELL ATTRIBUTION (ARTIFACT TEST #2)
    # -------------------------------------------------------------------------
    P("\n4. PER-CELL DELTA ATTRIBUTION (v3_head16_ens minus v2.7_main_head16_ens, FOLDS 0+1) vs TRAINING DATA CHANGES:")
    # Load matched_family_pairs_v3_w71.tsv to get exact per-cell wave counts, pair counts, drop rates
    mf_by_cell = defaultdict(lambda: Counter())
    with open(ROUND2_DIR / "matched_family_pairs_v3_w71.tsv") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            c = row["cell"]
            w = row["wave"]
            mf_by_cell[c]["tot"] += 1
            mf_by_cell[c][f"w:{w}"] += 1
            if row["is_w55_holdout"] == "0" and row["is_train_excluded"] == "0":
                mf_by_cell[c]["elig"] += 1
                if w in ("wave7", "wave71"):
                    mf_by_cell[c]["elig_w7_71"] += 1
                else:
                    mf_by_cell[c]["elig_pre_w7"] += 1
                if row["clean_all_folds_pair"] == "1":
                    mf_by_cell[c]["clean_pair"] += 1
                if row["hits_syn_nat12k_ge25"] == "1" or row["hits_nat12k_ge25"] == "1":
                    mf_by_cell[c]["colliding_nat12k"] += 1

    c_v3 = results["v3_head16_ens (F0+1)"]["all_folds"]["cells"]
    c_v27 = results["v2.7_main_head16_ens (F0+1)"]["all_folds"]["cells"]
    c_v27_l = results["v2.7_ens_head_lora (F0+1, ref)"]["all_folds"]["cells"]
    c_v3_f0 = results["v3_head16_ens (F0+1)"]["fold0"]["cells"]
    c_s192_f0 = results["v2.7_abl_scal192_ens (F0)"]["fold0"]["cells"]

    cell_table = []
    for cell in sorted(c_v3.keys()):
        m3 = c_v3[cell]
        m27 = c_v27[cell]
        m27l = c_v27_l[cell]
        ms = mf_by_cell[cell]
        n_pre = ms["elig_pre_w7"]
        n_new = ms["elig_w7_71"]
        n_tot = ms["elig"]
        n_pair = ms["clean_pair"]
        gain_ratio = (n_tot / max(1, n_pre))
        pair_frac = n_pair / max(1, n_tot)
        dp2 = m3["pauc2"] - m27["pauc2"]
        dauc = m3["auroc"] - m27["auroc"]
        dtpr = m3["tpr1_pool"] - m27["tpr1_pool"]
        dp2_s192_f0 = c_v3_f0[cell]["pauc2"] - c_s192_f0[cell]["pauc2"]
        cell_table.append({
            "cell": cell,
            "cond": m3["cond"],
            "arch": m3["arch"],
            "n_eval": m3["n_per_fold"],
            "is_lgn": m3["n_per_fold"] >= 80,
            "n_pre_w7": n_pre,
            "n_w7_71": n_new,
            "gain_ratio": gain_ratio,
            "pair_frac": pair_frac,
            "v27_pauc2": m27["pauc2"],
            "v3_pauc2": m3["pauc2"],
            "dpauc2": dp2,
            "v27_auroc": m27["auroc"],
            "v3_auroc": m3["auroc"],
            "dauroc": dauc,
            "v27_tpr1": m27["tpr1_pool"],
            "v3_tpr1": m3["tpr1_pool"],
            "dtpr1": dtpr,
            "dpauc2_vs_lora": m3["pauc2"] - m27l["pauc2"],
            "dpauc2_vs_s192_f0": dp2_s192_f0,
            "w7_tag": "W7+7.1" if (ms["w:wave7"] > 0 and ms["w:wave71"] > 0) else ("W7" if ms["w:wave7"] > 0 else ("W7.1" if ms["w:wave71"] > 0 else "NONE")),
        })

    cell_table.sort(key=lambda r: -r["dpauc2"])
    P(
        f"  {'Cell':<24} | {'Cond':<9} | {'Nev':>3} | {'W7Tag':<6} | {'PreW7':>5} | {'+W7/71':>6} | {'Pair%':>5} | "
        f"{'v27 p2':>6} | {'v3 p2':>6} | {'dpA2':>7} | {'dAUC':>7} | {'d@1%P':>7} | {'vs192F0':>7}"
    )
    P("  " + "-" * 130)
    for r in cell_table:
        P(
            f"  {r['cell']:<24} | {r['cond']:<9} | {r['n_eval']:>3d} | {r['w7_tag']:<6} | "
            f"{r['n_pre_w7']:>5d} | {r['n_w7_71']:>+6d} | {100*r['pair_frac']:>4.0f}% | "
            f"{r['v27_pauc2']:>6.4f} | {r['v3_pauc2']:>6.4f} | {r['dpauc2']:>+7.4f} | "
            f"{r['dauroc']:>+7.4f} | {100*r['dtpr1']:>+6.1f}% | {r['dpauc2_vs_s192_f0']:>+7.4f}"
        )

    # Group summaries
    P("\n  GROUPED ATTRIBUTION SUMMARIES (v3_head16_ens minus v2.7_main_head16_ens, Folds 0+1):")
    groups = [
        ("ALL 31 cells", cell_table),
        ("Large-N (>=80/fold, 18 cells)", [r for r in cell_table if r["is_lgn"]]),
        ("Small-N (<80/fold, 13 cells)", [r for r in cell_table if not r["is_lgn"]]),
        ("UNTOUCHED cells (0 W7/W7.1 data, 12 cells)", [r for r in cell_table if r["w7_tag"] == "NONE"]),
        ("W7.1-ONLY Track-3 uncond/ec cells (10 cells)", [r for r in cell_table if r["w7_tag"] == "W7.1"]),
        ("W7.1-ONLY Small-N (<80) uncond cells (7 cells)", [r for r in cell_table if r["w7_tag"] == "W7.1" and not r["is_lgn"] and r["cond"] == "uncond"]),
        ("W7/W7.1 Structure cells (6 cells)", [r for r in cell_table if r["cond"] == "structure"]),
        ("W7/W7.1 Homolog cells (3 cells)", [r for r in cell_table if r["cond"] == "homolog"]),
        ("EC-tag ZymCTRL cells (2 cells)", [r for r in cell_table if r["cond"] == "ec_tag"]),
        ("Unconditional cells (20 cells)", [r for r in cell_table if r["cond"] == "uncond"]),
        ("Uncond UNTOUCHED (12 cells)", [r for r in cell_table if r["cond"] == "uncond" and r["w7_tag"] == "NONE"]),
        ("Uncond W7.1-backfilled (8 cells)", [r for r in cell_table if r["cond"] == "uncond" and r["w7_tag"] == "W7.1"]),
    ]
    for gname, rows in groups:
        if not rows:
            continue
        P(
            f"    {gname:<46}: n={len(rows):2d} | mean dpA2={np.mean([r['dpauc2'] for r in rows]):>+7.4f} | "
            f"mean dAUC={np.mean([r['dauroc'] for r in rows]):>+7.4f} | "
            f"mean d@1%P={100*np.mean([r['dtpr1'] for r in rows]):>+6.2f}% | "
            f"mean vs192F0={np.mean([r['dpauc2_vs_s192_f0'] for r in rows]):>+7.4f}"
        )

    # Correlations across 31 cells
    log_gain = np.array([math.log(max(1.0, r["gain_ratio"])) for r in cell_table])
    pair_fr = np.array([r["pair_frac"] for r in cell_table])
    dp2_arr = np.array([r["dpauc2"] for r in cell_table])
    dauc_arr = np.array([r["dauroc"] for r in cell_table])
    nev_arr = np.array([r["n_eval"] for r in cell_table])
    P("\n  ACROSS-CELL SPEARMAN CORRELATIONS (N=31 cells):")
    P(f"    corr(log(N_v3/N_v27), dpAUC2)   = {spearmanr(log_gain, dp2_arr).statistic:+.3f} (p={spearmanr(log_gain, dp2_arr).pvalue:.3g})")
    P(f"    corr(log(N_v3/N_v27), dAUROC)   = {spearmanr(log_gain, dauc_arr).statistic:+.3f} (p={spearmanr(log_gain, dauc_arr).pvalue:.3g})")
    P(f"    corr(pair_frac,       dpAUC2)   = {spearmanr(pair_fr, dp2_arr).statistic:+.3f} (p={spearmanr(pair_fr, dp2_arr).pvalue:.3g})")
    P(f"    corr(pair_frac,       dAUROC)   = {spearmanr(pair_fr, dauc_arr).statistic:+.3f} (p={spearmanr(pair_fr, dauc_arr).pvalue:.3g})")
    P(f"    corr(N_eval_per_fold, dpAUC2)   = {spearmanr(nev_arr, dp2_arr).statistic:+.3f} (p={spearmanr(nev_arr, dp2_arr).pvalue:.3g})")

    # W5.5 per-cell table
    P("\n  HELD-OUT CLEAN WAVE-5.5 (<25%-ID, 2522 SEQS) PER-CELL ATTRIBUTION (v3_head16_ens vs v2.7_main_head16_ens, 2-fold):")
    w3_c = results["v3_head16_ens (F0+1)"]["all_folds"]["w55"]["cells"]
    w27_c = results["v2.7_main_head16_ens (F0+1)"]["all_folds"]["w55"]["cells"]
    w27l_c = results["v2.7_ens_head_lora (F0+1, ref)"]["all_folds"]["w55"]["cells"]
    P(
        f"  {'W5.5 Cell':<24} | {'Cond':<9} | {'W7Tag':<6} | {'+W7/71':>6} | {'N':>3} | "
        f"{'v27 p2':>6} | {'v3 p2':>6} | {'dpA2':>7} | {'dAUC':>7} | {'d@1%P':>7} | {'d@1%I':>7} | {'d@1%M':>7}"
    )
    P("  " + "-" * 124)
    w55_rows_tbl = []
    for c in sorted(w3_c.keys(), key=lambda x: -(w3_c[x]["pauc2"] - w27_c[x]["pauc2"])):
        ms = mf_by_cell[c]
        wtag = "W7+7.1" if (ms["w:wave7"] > 0 and ms["w:wave71"] > 0) else ("W7" if ms["w:wave7"] > 0 else ("W7.1" if ms["w:wave71"] > 0 else "NONE"))
        cond = c_v3[c]["cond"]
        dp2 = w3_c[c]["pauc2"] - w27_c[c]["pauc2"]
        dauc = w3_c[c]["auroc"] - w27_c[c]["auroc"]
        dtp = w3_c[c]["tpr1_pool"] - w27_c[c]["tpr1_pool"]
        dti = w3_c[c]["tpr1_ind"] - w27_c[c]["tpr1_ind"]
        dtm = w3_c[c]["tpr1_maxst"] - w27_c[c]["tpr1_maxst"]
        w55_rows_tbl.append({
            "cell": c, "cond": cond, "w7_tag": wtag, "n_w7_71": ms["elig_w7_71"], "n": w3_c[c]["n"],
            "v27_pauc2": w27_c[c]["pauc2"], "v3_pauc2": w3_c[c]["pauc2"], "dpauc2": dp2, "dauroc": dauc,
            "dtpr1_pool": dtp, "dtpr1_ind": dti, "dtpr1_maxst": dtm,
            "dpauc2_vs_lora": w3_c[c]["pauc2"] - w27l_c[c]["pauc2"],
        })
        P(
            f"  {c:<24} | {cond:<9} | {wtag:<6} | {ms['elig_w7_71']:>+6d} | {w3_c[c]['n']:>3d} | "
            f"{w27_c[c]['pauc2']:>6.4f} | {w3_c[c]['pauc2']:>6.4f} | {dp2:>+7.4f} | {dauc:>+7.4f} | "
            f"{100*dtp:>+6.1f}% | {100*dti:>+6.1f}% | {100*dtm:>+6.1f}%"
        )
    # W55 summary excluding the 2 structure cells!
    non_struct_w55 = [r for r in w55_rows_tbl if r["cond"] != "structure"]
    untouched_w55 = [r for r in w55_rows_tbl if r["w7_tag"] == "NONE"]
    struct_w55 = [r for r in w55_rows_tbl if r["cond"] == "structure"]
    P("\n  W5.5 GROUPED SUMMARY (v3_head16_ens minus v2.7_main_head16_ens):")
    for gname, rows in [
        ("ALL 13 W5.5 cells", w55_rows_tbl),
        ("2 Structure cells (poet2_struct, ESM-IF1)", struct_w55),
        ("OTHER 11 W5.5 cells (excluding structure)", non_struct_w55),
        ("6 UNTOUCHED W5.5 cells (0 W7/W7.1 data)", untouched_w55),
        ("3 Homolog W5.5 cells", [r for r in w55_rows_tbl if r["cond"] == "homolog"]),
    ]:
        P(
            f"    {gname:<44}: dpA2={np.mean([r['dpauc2'] for r in rows]):>+7.4f} | "
            f"dAUC={np.mean([r['dauroc'] for r in rows]):>+7.4f} | "
            f"d@1%Pool={100*np.mean([r['dtpr1_pool'] for r in rows]):>+6.2f}% | "
            f"d@1%MaxSt={100*np.mean([r['dtpr1_maxst'] for r in rows]):>+6.2f}%"
        )

    # -------------------------------------------------------------------------
    # SECTION 5: SURFACE CONFOUNDER & SHORTCUT AUDIT (v3 vs v2.7_head16_ens vs v2.7_ens_head_lora)
    # -------------------------------------------------------------------------
    P("\n5. SURFACE CONFOUNDER & SHORTCUT AUDIT (96d TRIMMED FEATURES -> v3 vs v2.7 LOGITS, FOLDS 0+1):")
    pb_cells, pb_nat = load_pertoken_benchmark_sequences(
        natural_fasta=ROUND2_DIR / "natural_strata_12k.fasta",
        wave5_dir=REPO_ROOT / "sequences_wave5_filtered",
    )
    v3_oi = indexed_oof["v3_head16_ens (F0+1)"]
    v27_oi = indexed_oof["v2.7_main_head16_ens (F0+1)"]
    v27l_oi = indexed_oof["v2.7_ens_head_lora (F0+1, ref)"]
    keys_nat = sorted(k for k in v3_oi if k[1] == "natural")
    keys_syn = sorted(k for k in v3_oi if k[1] == "synthetic")

    nat_seqs = [pb_nat.seqs[v3_oi[k]["local_idx"]] for k in keys_nat]
    syn_seqs = [pb_cells[v3_oi[k]["source"]].seqs[v3_oi[k]["local_idx"]] for k in keys_syn]

    X_n, _, _, _, _, _, _ = extract_features_parallel(nat_seqs)
    X_s, _, _, _, _, _, _ = extract_features_parallel(syn_seqs)

    # Use trimmed scalar columns (exclude raw_N/raw_C positional features if any — wait, SCALAR_FEAT_NAMES are all 96d!)
    # Check which indices are the 96 trimmed scalars
    n_sc = X_n.shape[1]
    y_n_v3 = np.array([v3_oi[k]["logit"] for k in keys_nat])
    y_s_v3 = np.array([v3_oi[k]["logit"] for k in keys_syn])
    y_n_v27 = np.array([v27_oi[k]["logit"] for k in keys_nat])
    y_s_v27 = np.array([v27_oi[k]["logit"] for k in keys_syn])
    y_n_v27l = np.array([v27l_oi[k]["logit"] for k in keys_nat])
    y_s_v27l = np.array([v27l_oi[k]["logit"] for k in keys_syn])

    def oof_r2(X_in: np.ndarray, y_in: np.ndarray) -> Tuple[float, float]:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        bins = np.digitize(y_in, np.quantile(y_in, [0.2, 0.4, 0.6, 0.8]))
        p_lr = np.zeros(len(y_in))
        p_hg = np.zeros(len(y_in))
        for tr, te in skf.split(X_in, bins):
            sc = StandardScaler()
            Xtr = sc.fit_transform(X_in[tr])
            Xte = sc.transform(X_in[te])
            p_lr[te] = Ridge(alpha=50.0).fit(Xtr, y_in[tr]).predict(Xte)
            p_hg[te] = HistGradientBoostingRegressor(
                max_iter=150, max_depth=5, learning_rate=0.06, min_samples_leaf=25, random_state=SEED
            ).fit(X_in[tr], y_in[tr]).predict(X_in[te])
        return float(r2_score(y_in, p_lr)), float(r2_score(y_in, p_hg))

    X_all = np.vstack([X_n, X_s])
    surf_r2 = {}
    for mname, yn, ys in [
        ("v2.7_main_head16_ens", y_n_v27, y_s_v27),
        ("v2.7_ens_head_lora", y_n_v27l, y_s_v27l),
        ("v3_head16_ens", y_n_v3, y_s_v3),
    ]:
        r2_p = oof_r2(X_all, np.r_[yn, ys])
        r2_n = oof_r2(X_n, yn)
        r2_s = oof_r2(X_s, ys)
        surf_r2[mname] = {"pool_lr": r2_p[0], "pool_hgb": r2_p[1], "nat_lr": r2_n[0], "nat_hgb": r2_n[1], "syn_lr": r2_s[0], "syn_hgb": r2_s[1]}
        P(
            f"  {mname:<22} | Pooled: Ridge={100*r2_p[0]:5.1f}%, HGB={100*r2_p[1]:5.1f}% | "
            f"Nat-only: Ridge={100*r2_n[0]:5.1f}%, HGB={100*r2_n[1]:5.1f}% | "
            f"Syn-only: Ridge={100*r2_s[0]:5.1f}%, HGB={100*r2_s[1]:5.1f}%"
        )

    # Compare key confounder Spearman correlations (v3 vs v2.7_head16_ens)
    key_feats = [
        "raw_len", "shannon_ent", "zlib_ratio", "max_single_aa_frac", "q10_ent20",
        "eka_frac", "garp_frac", "gc_axis", "aa_A", "aa_S", "aa_N", "aa_C", "cys_zero",
        "arom_frac", "top_idp_mean", "homodipep_obs", "abs_ncpr", "frac_low_ent20",
    ]
    name_to_idx = {n: i for i, n in enumerate(SCALAR_FEAT_NAMES)}
    P("\n  KEY CONFOUNDER SPEARMAN CORRELATIONS (v2.7_head16_ens vs v3_head16_ens):")
    P(f"  {'Feature':<20} | {'v27_Nat':>8} | {'v3_Nat':>8} | {'dNat':>7} || {'v27_Syn':>8} | {'v3_Syn':>8} | {'dSyn':>7}")
    P("  " + "-" * 80)
    conf_corrs = []
    for fn in key_feats:
        if fn not in name_to_idx:
            continue
        fi = name_to_idx[fn]
        rn27 = float(spearmanr(X_n[:, fi], y_n_v27).statistic)
        rn3 = float(spearmanr(X_n[:, fi], y_n_v3).statistic)
        rs27 = float(spearmanr(X_s[:, fi], y_s_v27).statistic)
        rs3 = float(spearmanr(X_s[:, fi], y_s_v3).statistic)
        conf_corrs.append({"feat": fn, "rn27": rn27, "rn3": rn3, "rs27": rs27, "rs3": rs3})
        P(f"  {fn:<20} | {rn27:>+8.3f} | {rn3:>+8.3f} | {rn3-rn27:>+7.3f} || {rs27:>+8.3f} | {rs3:>+8.3f} | {rs3-rs27:>+7.3f}")

    # -------------------------------------------------------------------------
    # SECTION 6: W5.5 STRUCTURE FLIP FORENSICS (WHY DID poet2_struct & ESM-IF1 JUMP SO MUCH?)
    # -------------------------------------------------------------------------
    P("\n6. W5.5 CLEAN STRUCTURE FLIP FORENSICS (poet2_struct + ESM-IF1: v3 vs v2.7_head16_ens):")
    w55_clean_fasta = ROUND2_DIR / "w55_holdout_clean_lt25.fasta"
    w55_by_gi = {}
    for hdr, seq in parse_fasta(w55_clean_fasta):
        m_gi = re.search(r"gi=(\d+)", hdr)
        if m_gi:
            w55_by_gi[int(m_gi.group(1))] = (hdr, seq)

    # Get pooled 1% thresholds (mean across F0, F1)
    thr_v3 = float(np.mean([results["v3_head16_ens (F0+1)"]["all_folds"]["per_fold"][f]["q99_pool"] for f in [0, 1]]))
    thr_v27 = float(np.mean([results["v2.7_main_head16_ens (F0+1)"]["all_folds"]["per_fold"][f]["q99_pool"] for f in [0, 1]]))

    w3_idx = indexed_w55["v3_head16_ens (F0+1)"]
    w27_idx = indexed_w55["v2.7_main_head16_ens (F0+1)"]
    for target_cell in ["poet2_struct", "ESM-IF1", "poet2_homolog", "EvoDiff", "zymctrl_fulldist"]:
        gis = sorted(gi for gi, r in w3_idx.items() if r["cell"] == target_cell and r["clean80"] == 1 and gi in w55_by_gi)
        seqs_c = [w55_by_gi[gi][1] for gi in gis]
        Xc, _, _, _, _, _, _ = extract_features_parallel(seqs_c)
        l3 = np.array([w3_idx[gi]["logit"] for gi in gis])
        l27 = np.array([w27_idx[gi]["logit"] for gi in gis])
        # Compare standardized margin above pooled q99 (z-score relative to nat std)
        sn3_all = np.array([v3_oi[k]["logit"] for k in keys_nat])
        sn27_all = np.array([v27_oi[k]["logit"] for k in keys_nat])
        z3 = (l3 - np.quantile(sn3_all, 0.99)) / np.std(sn3_all)
        z27 = (l27 - np.quantile(sn27_all, 0.99)) / np.std(sn27_all)
        dz = z3 - z27
        tp3 = l3 >= thr_v3
        tp27 = l27 >= thr_v27
        gained = tp3 & (~tp27)
        lost = (~tp3) & tp27
        # Top correlated features with dz (what made v3 score these higher than v2.7?)
        dz_corrs = []
        for fn in key_feats:
            if fn in name_to_idx and np.std(Xc[:, name_to_idx[fn]]) > 1e-9:
                rho = float(spearmanr(Xc[:, name_to_idx[fn]], dz).statistic)
                dz_corrs.append((abs(rho), rho, fn))
        dz_corrs.sort(reverse=True)
        top_c = ", ".join(f"{fn}({rho:+.2f})" for _, rho, fn in dz_corrs[:6])
        P(
            f"  {target_cell:<18} N={len(gis):3d} | TP@1%P: v27={int(tp27.sum()):3d} -> v3={int(tp3.sum()):3d} "
            f"(+{int(gained.sum())} gained / -{int(lost.sum())} lost) | mean_dz={np.mean(dz):+.3f} | "
            f"top corr(feat, z3-z27): {top_c}"
        )

    # -------------------------------------------------------------------------
    # SECTION 7: CHECKPOINT WEIGHT & LOGIT2 ATTRIBUTION AUDIT
    # -------------------------------------------------------------------------
    P("\n7. CHECKPOINT WEIGHT & FEATURE-GROUP ATTRIBUTION AUDIT:")
    ckpt_infos = []
    for lbl, cp in [
        ("v2.7_main_head16_ens (186d)", ROUND2_DIR / "checkpoints/pertoken_detector_v2_7_head16_ens.pt"),
        ("v2.7_abl_clean186_ens (186d)", ROUND2_DIR / "ablation_v2_7_fullhead/clean_186d/checkpoints/pertoken_detector_v2_7_clean186_fullhead_head16_ens.pt"),
        ("v2.7_abl_scal192_ens (192d)", ROUND2_DIR / "ablation_v2_7_fullhead/scalars_192d/checkpoints/pertoken_detector_v2_7_scalars192_fullhead_head16_ens.pt"),
        ("v3_head16_best (188d)", ROUND2_DIR / "checkpoints/pertoken_detector_v3_head16_best.pt"),
        ("v3_head16_ens (188d)", ROUND2_DIR / "checkpoints/pertoken_detector_v3_head16_ens.pt"),
    ]:
        if cp.exists():
            ci = inspect_checkpoint_weights(cp, lbl)
            ckpt_infos.append(ci)
            P(
                f"  {lbl:<32} | d={ci['d_tok']} | n_ens={ci['n_heads_ens']} | leg={ci['legacy_scalar_mode']:<6} | "
                f"in_proj Fro={ci['total_in_proj_fro']:.2f} | mean_col={ci['mean_col_norm']:.3f} | max_col={ci['max_col_norm']:.3f} | "
                f"scalars={ci.get('scalar_col_norms', {})} (E_frac={ci.get('scalar_energy_frac', 0.0):.3f})"
            )

    # -------------------------------------------------------------------------
    # SECTION 8: SCORE DISTRIBUTION & AUROC COLLAPSE DIAGNOSIS (LOWER TAIL OF SYNTHETICS!)
    # -------------------------------------------------------------------------
    P("\n8. WHY DID AUROC DROP -0.020 (0.933 -> 0.913) WHILE pAUC@2% HELD (0.734 -> 0.732)?")
    # Compare logit quantiles of naturals vs synthetics by conditioning regime
    for cond in ["homolog", "ec_tag", "uncond", "structure"]:
        ks_c = [k for k in keys_syn if v3_oi[k]["conditioning"] == cond]
        s3 = np.array([v3_oi[k]["logit"] for k in ks_c])
        s27 = np.array([v27_oi[k]["logit"] for k in ks_c])
        # Standardized by natural median & IQR
        n3_med, n3_iqr = np.median(y_n_v3), np.quantile(y_n_v3, 0.75) - np.quantile(y_n_v3, 0.25)
        n27_med, n27_iqr = np.median(y_n_v27), np.quantile(y_n_v27, 0.75) - np.quantile(y_n_v27, 0.25)
        z3_c = (s3 - n3_med) / max(1e-6, n3_iqr)
        z27_c = (s27 - n27_med) / max(1e-6, n27_iqr)
        # Fraction of synthetics scoring BELOW natural median (q50) or BELOW natural q75!
        below_med_3 = float(np.mean(s3 < n3_med))
        below_med_27 = float(np.mean(s27 < n27_med))
        below_q75_3 = float(np.mean(s3 < np.quantile(y_n_v3, 0.75)))
        below_q75_27 = float(np.mean(s27 < np.quantile(y_n_v27, 0.75)))
        P(
            f"  Cond={cond:<10} (N={len(ks_c):4d}) | Syn<Nat_q50: v27={100*below_med_27:4.1f}% -> v3={100*below_med_3:4.1f}% | "
            f"Syn<Nat_q75: v27={100*below_q75_27:4.1f}% -> v3={100*below_q75_3:4.1f}% | "
            f"q10_z: {np.quantile(z27_c, 0.10):+.2f}->{np.quantile(z3_c, 0.10):+.2f} | "
            f"q50_z: {np.quantile(z27_c, 0.50):+.2f}->{np.quantile(z3_c, 0.50):+.2f} | "
            f"q90_z: {np.quantile(z27_c, 0.90):+.2f}->{np.quantile(z3_c, 0.90):+.2f}"
        )

    # Also check natural logit distribution tail & skewness
    for mname, yn in [("v2.7_main_head16_ens", y_n_v27), ("v3_head16_ens", y_n_v3)]:
        qs = np.quantile(yn, [0.05, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.995])
        P(f"  Nat quantiles [{mname:<20}]: " + " ".join(f"q{int(100*p):02d}={q:+.2f}" for p, q in zip([0.05, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.995], qs)))

    # Check correlation between v3 and v2.7 logits
    P("\n  LOGIT CORRELATIONS (v3_head16_ens vs v2.7_main_head16_ens & v2.7_ens_head_lora, Folds 0+1):")
    P(f"    Naturals  (N={len(y_n_v3)}): r(v3, v27_head)={pearsonr(y_n_v3, y_n_v27)[0]:.4f}, rho={spearmanr(y_n_v3, y_n_v27).statistic:.4f} | r(v3, v27_lora)={pearsonr(y_n_v3, y_n_v27l)[0]:.4f}")
    P(f"    Synthetics(N={len(y_s_v3)}): r(v3, v27_head)={pearsonr(y_s_v3, y_s_v27)[0]:.4f}, rho={spearmanr(y_s_v3, y_s_v27).statistic:.4f} | r(v3, v27_lora)={pearsonr(y_s_v3, y_s_v27l)[0]:.4f}")

    # Check if negative tail of naturals got crushed/compressed or positive tail stretched
    # Specifically check how many naturals have logit > 0 in v3 vs v2.7!
    P(f"    Fraction of naturals with logit > 0.0: v2.7={100*np.mean(y_n_v27 > 0):.2f}%, v3={100*np.mean(y_n_v3 > 0):.2f}%")
    P(f"    Fraction of naturals with logit > +2.0: v2.7={100*np.mean(y_n_v27 > 2):.2f}%, v3={100*np.mean(y_n_v3 > 2):.2f}%")
    P(f"    Fraction of naturals with logit < -4.0: v2.7={100*np.mean(y_n_v27 < -4):.2f}%, v3={100*np.mean(y_n_v3 < -4):.2f}%")
    P(f"    Fraction of synthetics with logit < 0.0: v2.7={100*np.mean(y_s_v27 < 0):.2f}%, v3={100*np.mean(y_s_v3 < 0):.2f}%")

    # -------------------------------------------------------------------------
    # SECTION 9: REGIME x NATURAL-STRATUM AUROC & pAUC2 MATRIX (IS AUROC DROP JUST DARKMATTER OR ALL STRATA?)
    # -------------------------------------------------------------------------
    P("\n9. REGIME x NATURAL-STRATUM DISSECTION (PART-B & W5.5 CLEAN, v2.7_head16_ens -> v3_head16_ens, FOLDS 0+1):")
    regime_stratum_matrix: Dict[str, Any] = {}
    for split_name, is_w55 in [("Part-B", False), ("W5.5 Clean", True)]:
        P(f"\n  [{split_name}] AUROC (v2.7 -> v3, delta) and pAUC@2% (v2.7 -> v3, delta) by Regime x Natural Stratum:")
        for cond in ["homolog", "ec_tag", "uncond", "structure"]:
            vals_auc = []
            vals_p2 = []
            for st in STRATA:
                aucs27, aucs3, p2s27, p2s3 = [], [], [], []
                for f in [0, 1]:
                    kn = [k for k in keys_nat if k[0] == f and v3_oi[k]["source"] == st]
                    sn27 = np.array([v27_oi[k]["logit"] for k in kn])
                    sn3 = np.array([v3_oi[k]["logit"] for k in kn])
                    if not is_w55:
                        cells_c = sorted({v3_oi[k]["source"] for k in keys_syn if k[0] == f and v3_oi[k]["conditioning"] == cond})
                        for c in cells_c:
                            ks = [k for k in keys_syn if k[0] == f and v3_oi[k]["source"] == c]
                            ss27 = np.array([v27_oi[k]["logit"] for k in ks])
                            ss3 = np.array([v3_oi[k]["logit"] for k in ks])
                            y = np.r_[np.zeros(len(sn3)), np.ones(len(ss3))]
                            aucs27.append(auroc(y, np.r_[sn27, ss27]))
                            aucs3.append(auroc(y, np.r_[sn3, ss3]))
                            p2s27.append(pauc_at(y, np.r_[sn27, ss27], 0.02))
                            p2s3.append(pauc_at(y, np.r_[sn3, ss3], 0.02))
                    else:
                        cells_c = sorted({r["cell"] for r in w3_idx.values() if r["clean80"] == 1 and r["conditioning"] == cond})
                        for c in cells_c:
                            gis = [gi for gi, r in w3_idx.items() if r["clean80"] == 1 and r["cell"] == c]
                            ss27 = np.array([w27_idx[gi]["logit"] for gi in gis])
                            ss3 = np.array([w3_idx[gi]["logit"] for gi in gis])
                            y = np.r_[np.zeros(len(sn3)), np.ones(len(ss3))]
                            aucs27.append(auroc(y, np.r_[sn27, ss27]))
                            aucs3.append(auroc(y, np.r_[sn3, ss3]))
                            p2s27.append(pauc_at(y, np.r_[sn27, ss27], 0.02))
                            p2s3.append(pauc_at(y, np.r_[sn3, ss3], 0.02))
                a27, a3 = float(np.mean(aucs27)), float(np.mean(aucs3))
                q27, q3 = float(np.mean(p2s27)), float(np.mean(p2s3))
                vals_auc.append(f"{st[:4]}:{a27:.3f}->{a3:.3f}({a3-a27:+.3f})")
                vals_p2.append(f"{st[:4]}:{q27:.3f}->{q3:.3f}({q3-q27:+.3f})")
                regime_stratum_matrix[f"{split_name}|{cond}|{st}"] = {
                    "auc_v27": round(a27, 4), "auc_v3": round(a3, 4), "d_auc": round(a3 - a27, 4),
                    "pauc2_v27": round(q27, 4), "pauc2_v3": round(q3, 4), "d_pauc2": round(q3 - q27, 4),
                }
            P(f"    {cond:<10} AUROC : " + " | ".join(vals_auc))
            P(f"    {cond:<10} pAUC2 : " + " | ".join(vals_p2))

    # Also check natural stratum surface-feature means (why did DarkMatter jump +0.74 logits?)
    P("\n  NATURAL STRATUM SURFACE FEATURE PROFILE (EVAL FOLDS 0+1) — WHY DARKMATTER SHIFTED:")
    st_arr_n = np.array([v3_oi[k]["source"] for k in keys_nat])
    for st in STRATA:
        m = st_arr_n == st
        P(
            f"    {st:<24}: v27_med={np.median(y_n_v27[m]):+.2f} -> v3_med={np.median(y_n_v3[m]):+.2f} "
            f"(d={np.median(y_n_v3[m])-np.median(y_n_v27[m]):+.2f}) | "
            f"ent={np.mean(X_n[m, name_to_idx['shannon_ent']]):.3f} | "
            f"cys0={100*np.mean(X_n[m, name_to_idx['cys_zero']]):4.1f}% | "
            f"maxAA={100*np.mean(X_n[m, name_to_idx['max_single_aa_frac']]):4.1f}% | "
            f"gc={np.mean(X_n[m, name_to_idx['gc_axis']]):+.3f} | "
            f"len={np.median(X_n[m, name_to_idx['raw_len']]):.0f}"
        )

    # Save report & json
    P(f"\nAudit complete in {time.time() - t0:.1f}s.")
    rep_path = ROUND2_DIR / "audit_v3_head_comparison_report.txt"
    json_path = ROUND2_DIR / "audit_v3_head_comparison.json"
    rep_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    payload = {
        "results": results,
        "cell_table": cell_table,
        "w55_table": w55_rows_tbl,
        "surf_r2": surf_r2,
        "conf_corrs": conf_corrs,
        "ckpt_infos": ckpt_infos,
        "regime_stratum_matrix": regime_stratum_matrix,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    P(f"Wrote {rep_path} and {json_path}")


if __name__ == "__main__":
    main()
