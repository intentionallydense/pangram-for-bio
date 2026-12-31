#!/usr/bin/env python3
"""Uniform 5-Way SOTA CPU analyses for the ProteinLens v4.4 arXiv technical report.

Computes and saves to report/data/techreport_uniform_sota.{json,txt}:
  1. Homolog-conditioned detection ceiling & exact sequence-identity stratification
     on 5-Way SOTA (and all 5 constituent arms), reusing cached MMseqs2 alignments
     from round2/homolog_ceiling_v44/ via analyze_homolog_ceiling_v44.py.
  2. Unified length-stratified performance & natural FPR calibration for 5-Way SOTA
     across v4.4 OOF [50..500 aa], lockbox in-range [50..500 aa], Option-3 long
     [501..1000 aa] (max_len=512 and 1022), and ProteinBase <50 aa.
  3. 31-cell 5-fold CV breakdown across all 5 SOTA arms + 5-Way SOTA (pAUC@2% and
     TPR@1% bal) plus per-fold mean±std of the 5x5 cross-arm correlation matrices.
  4. Within-conditioning Stage-2 attribution breakdown (31-aa prefix sequence models
     vs 0-prefix inverse-folding models) and paradigm-level confusion matrix on
     Emma Wrenn's independent target-matched OOF predictions.
  5. Bootstrap 95% CIs (B=1000) for Option-3 lockbox tracks and key real wet-lab /
     ProteinBase cohorts.
"""

from __future__ import annotations

import csv
import io
import json
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[2]
ROUND2_DIR = REPO_ROOT / "round2"
sys.path.insert(0, str(ROUND2_DIR))

import analyze_homolog_ceiling_v44 as hceil  # noqa: E402

EVAL_DIR = REPO_ROOT / "releases/proteinlens-v44-eval"
OOF_TSV = EVAL_DIR / "all_arms_oof_v44.tsv"
OPT3_512_TSV = EVAL_DIR / "lockbox/option3_regimes/lockbox_scores_len512.tsv"
OPT3_1022_TSV = EVAL_DIR / "lockbox/option3_regimes/lockbox_scores_len1022.tsv"
WETLAB_TSV = ROUND2_DIR / "eval_wetlab_llm_v44/wetlab_llm_scores.tsv"
V4_SEQS_TSV = ROUND2_DIR / "v4_split/v4_sequences.tsv"
HOMOLOG_CACHE_DIR = ROUND2_DIR / "homolog_ceiling_v44"
CPU_SUMMARY_JSON = REPO_ROOT / "report/data/cpu_analysis_summary.json"

EMMA_BRANCH = "origin/synthetic-natural/which-plm/matched-dataset"
EMMA_OOF_PATH = "models/protein-origin-cascade-existing-data/evaluation/oof_predictions.csv"

OUT_JSON = REPO_ROOT / "report/data/techreport_uniform_sota.json"
OUT_TXT = REPO_ROOT / "report/data/techreport_uniform_sota.txt"

SOTA_ARMS = [
    "esm2_3b_fr",
    "esm2_3b_lora4",
    "progen3_3b_fr",
    "esmc_600m_fr",
    "esmc_600m_lora8",
]

NAT_STRATA_ORDER = (
    "Pre2021_InDist",
    "Post2021_Temporal",
    "DarkMatter_Metagenomic",
    "Excised_Domains",
)


def load_tsv(path: Path) -> List[Dict[str, str]]:
    with path.open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cum = np.cumsum(w) / np.sum(w)
    return float(np.interp(q, cum, v))


def bal_weights(strata: List[str]) -> np.ndarray:
    counts = Counter(strata)
    k = len(counts)
    return np.array([1.0 / (k * counts[s]) for s in strata], dtype=np.float64)


def compute_pauc2_and_tpr(
    neg: np.ndarray,
    pos: np.ndarray,
    neg_w: np.ndarray,
    thr_q99: float | None = None,
) -> Dict[str, float]:
    y = np.concatenate([np.zeros(len(neg)), np.ones(len(pos))])
    s = np.concatenate([neg, pos])
    nw = neg_w / np.sum(neg_w)
    pw = np.full(len(pos), 1.0 / len(pos))
    w = np.concatenate([nw, pw])
    pauc2 = float(roc_auc_score(y, s, max_fpr=0.02, sample_weight=w))
    auroc = float(roc_auc_score(y, s, sample_weight=w))
    thr_lb1 = weighted_quantile(neg, nw, 0.99)
    out = {
        "auroc": auroc,
        "pauc2": pauc2,
        "tpr@1%": float(np.mean(pos >= thr_lb1)),
    }
    if thr_q99 is not None:
        out["tpr@q99"] = float(np.mean(pos >= thr_q99))
    return out


def bootstrap_binary_ci(
    neg: np.ndarray,
    pos: np.ndarray,
    neg_w: np.ndarray,
    thr_q99: float,
    thr_q999: float,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Bootstrap 95% CIs resampling positives (and negatives for pAUC@2%/TPR@1%LB)."""
    rng = np.random.default_rng(seed)
    n_pos = len(pos)
    n_neg = len(neg)
    nw = neg_w / np.sum(neg_w)

    pt = compute_pauc2_and_tpr(neg, pos, nw, thr_q99=thr_q99)
    pt["tpr@q999"] = float(np.mean(pos >= thr_q999))

    # Fast bootstrap for fixed-threshold TPRs + pAUC@2%
    pos_idx = rng.integers(0, n_pos, size=(n_boot, n_pos))
    pos_boot = pos[pos_idx]
    tpr_q99_b = np.mean(pos_boot >= thr_q99, axis=1)
    tpr_q999_b = np.mean(pos_boot >= thr_q999, axis=1)

    pauc2_b = np.empty(n_boot, dtype=np.float64)
    tpr1_lb_b = np.empty(n_boot, dtype=np.float64)
    y = np.concatenate([np.zeros(n_neg), np.ones(n_pos)])
    pw = np.full(n_pos, 1.0 / n_pos)
    for b in range(n_boot):
        n_idx = rng.integers(0, n_neg, size=n_neg)
        nb = neg[n_idx]
        nwb = nw[n_idx]
        nwb = nwb / np.sum(nwb)
        pb = pos_boot[b]
        sb = np.concatenate([nb, pb])
        wb = np.concatenate([nwb, pw])
        pauc2_b[b] = float(roc_auc_score(y, sb, max_fpr=0.02, sample_weight=wb))
        t1 = weighted_quantile(nb, nwb, 0.99)
        tpr1_lb_b[b] = float(np.mean(pb >= t1))

    def ci(arr: np.ndarray) -> List[float]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    return {
        "n": int(n_pos),
        "pauc2": round(pt["pauc2"], 4),
        "pauc2_ci95": ci(pauc2_b),
        "tpr1_lb": round(pt["tpr@1%"], 4),
        "tpr1_lb_ci95": ci(tpr1_lb_b),
        "tpr_q99": round(pt["tpr@q99"], 4),
        "tpr_q99_ci95": ci(tpr_q99_b),
        "tpr_q999": round(pt["tpr@q999"], 4),
        "tpr_q999_ci95": ci(tpr_q999_b),
    }


def bootstrap_macro_ci(
    neg: np.ndarray,
    neg_w: np.ndarray,
    cell_pos: Dict[str, np.ndarray],
    thr_q99: float,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Bootstrap 95% CIs for cell-macro pAUC@2%, TPR@1%LB, and TPR@v44_q99."""
    rng = np.random.default_rng(seed)
    cells = sorted(cell_pos.keys())
    n_neg = len(neg)
    nw = neg_w / np.sum(neg_w)

    pt_p, pt_t1, pt_q = [], [], []
    for c in cells:
        m = compute_pauc2_and_tpr(neg, cell_pos[c], nw, thr_q99=thr_q99)
        pt_p.append(m["pauc2"])
        pt_t1.append(m["tpr@1%"])
        pt_q.append(m["tpr@q99"])

    p_b = np.empty(n_boot, dtype=np.float64)
    t1_b = np.empty(n_boot, dtype=np.float64)
    q_b = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        n_idx = rng.integers(0, n_neg, size=n_neg)
        nb = neg[n_idx]
        nwb = nw[n_idx]
        nwb = nwb / np.sum(nwb)
        thr1 = weighted_quantile(nb, nwb, 0.99)
        cp_list, ct1_list, cq_list = [], [], []
        for c in cells:
            arr = cell_pos[c]
            pb = arr[rng.integers(0, len(arr), size=len(arr))]
            y = np.concatenate([np.zeros(n_neg), np.ones(len(pb))])
            w = np.concatenate([nwb, np.full(len(pb), 1.0 / len(pb))])
            cp_list.append(float(roc_auc_score(y, np.concatenate([nb, pb]), max_fpr=0.02, sample_weight=w)))
            ct1_list.append(float(np.mean(pb >= thr1)))
            cq_list.append(float(np.mean(pb >= thr_q99)))
        p_b[b] = float(np.mean(cp_list))
        t1_b[b] = float(np.mean(ct1_list))
        q_b[b] = float(np.mean(cq_list))

    def ci(arr: np.ndarray) -> List[float]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    return {
        "n_cells": len(cells),
        "pauc2": round(float(np.mean(pt_p)), 4),
        "pauc2_ci95": ci(p_b),
        "tpr1_lb": round(float(np.mean(pt_t1)), 4),
        "tpr1_lb_ci95": ci(t1_b),
        "tpr_q99": round(float(np.mean(pt_q)), 4),
        "tpr_q99_ci95": ci(q_b),
    }


def run_homolog_sota_analysis() -> Dict[str, Any]:
    """Run exact homolog ceiling & identity stratification on 5-Way SOTA + 5 arms."""
    print("[1/5] Running homolog ceiling & identity stratification on 5-Way SOTA...")
    seqs_meta, matched_pairs, mp_aln, nn_best_all, nn_best_cov70, syn_retr = (
        hceil.load_or_compute_alignments(ROUND2_DIR / "v4_split", HOMOLOG_CACHE_DIR, reuse=True)
    )
    _, all_scores = hceil.load_oof_predictions(OOF_TSV)
    target_cols = ["sota_5way_z"] + [f"{a}_z" for a in SOTA_ARMS]
    out: Dict[str, Any] = {}
    for col in target_cols:
        do_boot = col == "sota_5way_z"
        print(f"   analyzing {col} (boot={do_boot})...")
        out[col] = hceil.analyze_model(
            col,
            all_scores[col],
            seqs_meta,
            matched_pairs,
            mp_aln,
            nn_best_all,
            nn_best_cov70,
            syn_retr,
            run_bootstrap=do_boot,
        )
    return out


def run_length_stratified_sota(
    oof: List[Dict[str, str]],
    opt3_512: List[Dict[str, str]],
    opt3_1022: List[Dict[str, str]],
    wetlab: List[Dict[str, str]],
    thr_q99: float,
) -> Dict[str, Any]:
    """Unified length-stratified calibration & TPR curve on 5-Way SOTA."""
    print("[2/5] Computing unified length-stratified performance & calibration on 5-Way SOTA...")
    seq_lens: Dict[str, int] = {}
    with V4_SEQS_TSV.open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            seq_lens[r["v4_idx"]] = len(r["seq"])

    oof_bins = [(50, 100), (100, 150), (150, 250), (250, 350), (350, 500)]
    nat_rows = [r for r in oof if r["role"] == "bg_nat"]
    syn_rows = [r for r in oof if r["role"] == "syn"]
    syn_cells = sorted({r["cell_or_stratum"] for r in syn_rows})

    # Global v4.4 balanced natural scores & weights for bin-level pAUC@2%
    all_nat_s = np.array([float(r["sota_5way_z"]) for r in nat_rows])
    all_nat_w = bal_weights([r["cell_or_stratum"] for r in nat_rows])
    all_nat_lens = np.array([seq_lens[r["v4_idx"]] for r in nat_rows])

    v44_by_len: Dict[str, Any] = {}
    for lo, hi in oof_bins:
        n_sub = [r for r in nat_rows if lo <= seq_lens[r["v4_idx"]] <= hi]
        s_sub = [r for r in syn_rows if lo <= seq_lens[r["v4_idx"]] <= hi]

        # Stratum-balanced natural FPR@q99 within length bin
        n_strata = [r["cell_or_stratum"] for r in n_sub]
        nw_sub = bal_weights(n_strata)
        ns_sub = np.array([float(r["sota_5way_z"]) for r in n_sub])
        nat_fpr_bal = float(np.sum(nw_sub * (ns_sub >= thr_q99)))
        per_st_fpr = {}
        for st in NAT_STRATA_ORDER:
            st_vals = [float(r["sota_5way_z"]) for r in n_sub if r["cell_or_stratum"] == st]
            if st_vals:
                per_st_fpr[st] = round(float(np.mean(np.array(st_vals) >= thr_q99)), 5)

        # Cell-balanced synthetic TPR@q99 and pAUC@2% (vs length-matched naturals & vs all naturals)
        cell_tprs = []
        cell_pauc_global = []
        cell_pauc_lenmatched = []
        by_c: Dict[str, List[float]] = defaultdict(list)
        for r in s_sub:
            by_c[r["cell_or_stratum"]].append(float(r["sota_5way_z"]))
        for c in syn_cells:
            if len(by_c[c]) >= 10:
                arr = np.array(by_c[c])
                cell_tprs.append(float(np.mean(arr >= thr_q99)))
                cell_pauc_global.append(compute_pauc2_and_tpr(all_nat_s, arr, all_nat_w)["pauc2"])
                cell_pauc_lenmatched.append(compute_pauc2_and_tpr(ns_sub, arr, nw_sub)["pauc2"])

        v44_by_len[f"{lo}-{hi}"] = {
            "n_nat": len(n_sub),
            "n_syn": len(s_sub),
            "n_cells_ge10": len(cell_tprs),
            "nat_fpr_bal_at_q99": round(nat_fpr_bal, 5),
            "nat_fpr_unw_at_q99": round(float(np.mean(ns_sub >= thr_q99)), 5),
            "nat_score_mean": round(float(np.mean(ns_sub)), 4),
            "nat_per_stratum_fpr": per_st_fpr,
            "syn_tpr_cellbal_at_q99": round(float(np.mean(cell_tprs)), 5),
            "syn_tpr_pooled_at_q99": round(float(np.mean(np.array([float(r["sota_5way_z"]) for r in s_sub]) >= thr_q99)), 5),
            "pauc2_vs_all_nat": round(float(np.mean(cell_pauc_global)), 5),
            "pauc2_vs_lenmatched_nat": round(float(np.mean(cell_pauc_lenmatched)), 5),
        }

    # Lockbox in-range [50..500 aa] natural FPR by length bin
    lb_nat = [r for r in opt3_512 if r["role"] == "nat" and r["track"] == "nat_inrange"]
    lb_inrange_len = {}
    for lo, hi in oof_bins:
        sub = [r for r in lb_nat if lo <= int(r["seq_len"]) <= hi]
        ns = np.array([float(r["sota_5way_z_ens5"]) for r in sub])
        nw = bal_weights([r["cell_or_stratum"] for r in sub])
        lb_inrange_len[f"{lo}-{hi}"] = {
            "n_nat": len(sub),
            "nat_fpr_bal_at_q99": round(float(np.sum(nw * (ns >= thr_q99))), 5),
            "nat_fpr_unw_at_q99": round(float(np.mean(ns >= thr_q99)), 5),
            "nat_score_mean": round(float(np.mean(ns)), 4),
        }

    # Option-3 Long [501..1000 aa] bins at max_len=512 and max_len=1022
    long_bins = [("501-650", 501, 650), ("651-800", 651, 800), ("801-1000", 801, 1000)]
    lb_long_len: Dict[str, Any] = {}
    for tag, rows in [("len512", opt3_512), ("len1022", opt3_1022)]:
        nat_l = [r for r in rows if r["role"] == "nat" and r["track"] == "nat_long"]
        syn_l = [r for r in rows if r["role"] == "syn" and "long" in r["track"]]
        cells_l = sorted({r["cell_or_stratum"] for r in syn_l})
        lb_long_len[tag] = {}
        for bname, lo, hi in long_bins:
            nsub = [r for r in nat_l if lo <= int(r["seq_len"]) <= hi]
            ssub = [r for r in syn_l if lo <= int(r["seq_len"]) <= hi]
            ns = np.array([float(r["sota_5way_z_ens5"]) for r in nsub])
            by_c = defaultdict(list)
            for r in ssub:
                by_c[r["cell_or_stratum"]].append(float(r["sota_5way_z_ens5"]))
            c_tprs = [float(np.mean(np.array(by_c[c]) >= thr_q99)) for c in cells_l if len(by_c[c]) >= 5]
            lb_long_len[tag][bname] = {
                "n_nat": len(nsub),
                "n_syn": len(ssub),
                "nat_fpr_at_q99": round(float(np.mean(ns >= thr_q99)), 5),
                "syn_tpr_cellbal_at_q99": round(float(np.mean(c_tprs)), 5) if c_tprs else None,
                "syn_tpr_pooled_at_q99": round(float(np.mean(np.array([float(r["sota_5way_z_ens5"]) for r in ssub]) >= thr_q99)), 5) if ssub else None,
            }

    # ProteinBase <50 aa reference point
    pb_lt50 = [r for r in wetlab if r["source_dataset"] == "adaptyv_proteinbase" and int(r["seq_len"]) < 50]
    pb_lt50_s = np.array([float(r["sota_5way_z"]) for r in pb_lt50])
    pb_short = {
        "n": len(pb_lt50),
        "tpr_at_q99": round(float(np.mean(pb_lt50_s >= thr_q99)), 5),
        "med_z": round(float(np.median(pb_lt50_s)), 4),
    }

    return {
        "v44_oof_by_length": v44_by_len,
        "lockbox_inrange_nat_by_length": lb_inrange_len,
        "lockbox_long_by_length": lb_long_len,
        "proteinbase_lt50aa": pb_short,
    }


def run_cv_31cell_and_corr(oof: List[Dict[str, str]]) -> Dict[str, Any]:
    """31-cell breakdown across all 5 SOTA arms + SOTA (5-fold mean) and per-fold correlation SDs."""
    print("[3/5] Computing 31-cell CV breakdown and per-fold 5x5 arm correlations...")
    folds = sorted({int(r["fold"]) for r in oof})
    arms = SOTA_ARMS + ["sota_5way"]
    by_fold_nat = defaultdict(list)
    by_fold_syn = defaultdict(lambda: defaultdict(list))
    cell_meta: Dict[str, Dict[str, Any]] = {}
    for r in oof:
        f = int(r["fold"])
        if r["role"] == "bg_nat":
            by_fold_nat[f].append(r)
        elif r["role"] == "syn":
            c = r["cell_or_stratum"]
            by_fold_syn[f][c].append(r)
            if c not in cell_meta:
                cell_meta[c] = {"arch": r["arch"], "conditioning": r["conditioning"], "n": 0}
            cell_meta[c]["n"] += 1

    syn_cells = sorted(cell_meta.keys())
    per_cell: Dict[str, Any] = {}
    for c in syn_cells:
        per_cell[c] = {
            "n": cell_meta[c]["n"],
            "arch": cell_meta[c]["arch"],
            "conditioning": cell_meta[c]["conditioning"],
            "arms": {},
        }
        for a in arms:
            col = f"{a}_z"
            p_list, t_list, auc_list = [], [], []
            for f in folds:
                nrows = by_fold_nat[f]
                nw = bal_weights([r["cell_or_stratum"] for r in nrows])
                ns = np.array([float(r[col]) for r in nrows])
                ss = np.array([float(r[col]) for r in by_fold_syn[f][c]])
                m = compute_pauc2_and_tpr(ns, ss, nw)
                p_list.append(m["pauc2"])
                t_list.append(m["tpr@1%"])
                auc_list.append(m["auroc"])
            per_cell[c]["arms"][a] = {
                "pauc2": round(float(np.mean(p_list)), 4),
                "tpr1": round(float(np.mean(t_list)), 4),
                "auroc": round(float(np.mean(auc_list)), 4),
            }

    # Per-fold 5x5 correlation matrices
    nat_corrs = []
    syn_corrs = []
    for f in folds:
        nrows = by_fold_nat[f]
        srows = [r for c in syn_cells for r in by_fold_syn[f][c]]
        nmat = np.column_stack([[float(r[f"{a}_z"]) for r in nrows] for a in SOTA_ARMS])
        smat = np.column_stack([[float(r[f"{a}_z"]) for r in srows] for a in SOTA_ARMS])
        nat_corrs.append(np.corrcoef(nmat, rowvar=False))
        syn_corrs.append(np.corrcoef(smat, rowvar=False))
    nat_corrs_arr = np.stack(nat_corrs)
    syn_corrs_arr = np.stack(syn_corrs)

    return {
        "per_cell_5fold_mean": per_cell,
        "arm_corr_5fold": {
            "arms": SOTA_ARMS,
            "r_nat_mean": np.round(np.mean(nat_corrs_arr, axis=0), 4).tolist(),
            "r_nat_std": np.round(np.std(nat_corrs_arr, axis=0), 4).tolist(),
            "r_syn_mean": np.round(np.mean(syn_corrs_arr, axis=0), 4).tolist(),
            "r_syn_std": np.round(np.std(syn_corrs_arr, axis=0), 4).tolist(),
        },
    }


def run_emma_within_conditioning() -> Dict[str, Any]:
    """Within-conditioning Stage-2 attribution & paradigm confusion on Emma's OOF CSV."""
    print("[4/5] Computing within-conditioning attribution & paradigm confusion on Emma's OOF...")
    raw = subprocess.check_output(["git", "show", f"{EMMA_BRANCH}:{EMMA_OOF_PATH}"], cwd=REPO_ROOT, text=True)
    rows = list(csv.DictReader(io.StringIO(raw)))
    ai_rows = [r for r in rows if r["origin"] != "natural"]

    # Conditioning groups (excluding collapsed SaProt-IF-650M and ESM3-open)
    prefix31_all8 = {
        "DPLM-150M",
        "EvoDiff_OA_DM_38M",
        "ProGen2-small",
        "ProtGPT2",
        "ProtMamba-Long-foundation",
        "RITA-L",
        "RITA-s",
        "ZymCTRL",
    }
    prefix31_bal7 = prefix31_all8 - {"ZymCTRL"}
    invfold_0pref2 = {"ESM-IF1", "ProteinMPNN-v_48_020"}

    paradigm_map = {
        "ProGen2-small": "AR",
        "ProtGPT2": "AR",
        "RITA-L": "AR",
        "RITA-s": "AR",
        "ZymCTRL": "AR",
        "DPLM-150M": "Diffusion",
        "EvoDiff_OA_DM_38M": "Diffusion",
        "ProtMamba-Long-foundation": "SSM",
        "ESM-IF1": "InvFold",
        "ProteinMPNN-v_48_020": "InvFold",
    }

    def eval_subset(sub: List[Dict[str, str]], allowed: set[str], label: str) -> Dict[str, Any]:
        classes = sorted(allowed)
        y_true = [r["model"] for r in sub]
        y_pred = [r["stage2_source_prediction_oof"] for r in sub]
        in_group_pred = [p in allowed for p in y_pred]
        acc_raw = sum(t == p for t, p in zip(y_true, y_pred)) / len(sub)
        in_grp_rate = sum(in_group_pred) / len(sub)
        # Conditional accuracy among rows where predicted class is in the same conditioning group
        in_grp_rows = [(t, p) for t, p in zip(y_true, y_pred) if p in allowed]
        acc_given_in_grp = sum(t == p for t, p in in_grp_rows) / max(1, len(in_grp_rows))
        per_cls = {}
        for c in classes:
            c_rows = [r for r in sub if r["model"] == c]
            c_in = [r for r in c_rows if r["stage2_source_prediction_oof"] in allowed]
            per_cls[c] = {
                "n": len(c_rows),
                "recall_raw": round(sum(r["stage2_source_prediction_oof"] == c for r in c_rows) / len(c_rows), 4),
                "in_group_pred_rate": round(len(c_in) / len(c_rows), 4),
                "recall_given_in_group": round(
                    sum(r["stage2_source_prediction_oof"] == c for r in c_in) / max(1, len(c_in)), 4
                ),
            }
        return {
            "label": label,
            "n_rows": len(sub),
            "n_classes": len(classes),
            "chance": round(1.0 / len(classes), 4),
            "accuracy_raw": round(acc_raw, 4),
            "mean_class_recall_raw": round(float(np.mean([v["recall_raw"] for v in per_cls.values()])), 4),
            "in_group_pred_rate": round(in_grp_rate, 4),
            "cross_group_leak_rate": round(1.0 - in_grp_rate, 4),
            "accuracy_given_in_group": round(acc_given_in_grp, 4),
            "per_class": per_cls,
        }

    clean10 = [r for r in ai_rows if r["model"] not in ("SaProt-IF-650M", "ESM3-open")]
    qual = [r for r in clean10 if r.get("quality_subset_pass") == "True"]

    # Paradigm-level confusion matrix on clean10 (rows: true paradigm, cols: pred paradigm incl. Collapsed)
    p_order = ["AR", "Diffusion", "SSM", "InvFold"]
    p_cols = p_order + ["Collapsed(SaProt/ESM3)"]
    conf = {t: {p: 0 for p in p_cols} for t in p_order}
    for r in clean10:
        tp = paradigm_map[r["model"]]
        pp = paradigm_map.get(r["stage2_source_prediction_oof"], "Collapsed(SaProt/ESM3)")
        conf[tp][pp] += 1
    conf_norm = {
        t: {p: round(conf[t][p] / sum(conf[t].values()), 4) for p in p_cols}
        for t in p_order
    }
    paradigm_acc = sum(conf[t][t] for t in p_order) / len(clean10)
    paradigm_bal = float(np.mean([conf_norm[t][t] for t in p_order]))

    # Also within-prefix31 paradigm accuracy (AR vs Diffusion vs SSM)
    p31_rows = [r for r in clean10 if r["model"] in prefix31_all8]
    p31_order = ["AR", "Diffusion", "SSM"]
    p31_acc = sum(
        paradigm_map[r["model"]] == paradigm_map.get(r["stage2_source_prediction_oof"], "")
        for r in p31_rows
    ) / len(p31_rows)

    return {
        "clean10_prefix31_8cls": eval_subset(
            [r for r in clean10 if r["model"] in prefix31_all8], prefix31_all8, "clean10_prefix31_8cls"
        ),
        "clean10_prefix31_bal7cls": eval_subset(
            [r for r in clean10 if r["model"] in prefix31_bal7], prefix31_bal7, "clean10_prefix31_bal7cls"
        ),
        "clean10_invfold_0pref_2cls": eval_subset(
            [r for r in clean10 if r["model"] in invfold_0pref2], invfold_0pref2, "clean10_invfold_0pref_2cls"
        ),
        "qual_prefix31_6cls": eval_subset(
            [r for r in qual if r["model"] in (prefix31_all8 - {"EvoDiff_OA_DM_38M", "ProtGPT2"})],
            prefix31_all8 - {"EvoDiff_OA_DM_38M", "ProtGPT2"},
            "qual_prefix31_6cls_ge50",
        ),
        "qual_invfold_0pref_2cls": eval_subset(
            [r for r in qual if r["model"] in invfold_0pref2], invfold_0pref2, "qual_invfold_0pref_2cls"
        ),
        "paradigm_confusion_clean10": {
            "counts": conf,
            "row_norm": conf_norm,
            "paradigm_accuracy_4way": round(paradigm_acc, 4),
            "paradigm_mean_recall_4way": round(paradigm_bal, 4),
            "prefix31_paradigm_accuracy_3way": round(p31_acc, 4),
        },
    }


def run_bootstraps_opt3_and_wetlab(
    opt3_512: List[Dict[str, str]],
    opt3_1022: List[Dict[str, str]],
    wetlab: List[Dict[str, str]],
    thr_q99: float,
    thr_q999: float,
) -> Dict[str, Any]:
    """Bootstrap 95% CIs (B=1000) for Option-3 tracks and key Wet-Lab / ProteinBase cohorts."""
    print("[5/5] Computing B=1000 bootstrap 95% CIs for Option-3 & Wet-Lab cohorts...")
    nat_in = [r for r in opt3_512 if r["role"] == "nat" and r["track"] == "nat_inrange"]
    nat_in_s = np.array([float(r["sota_5way_z_ens5"]) for r in nat_in])
    nat_in_w = bal_weights([r["cell_or_stratum"] for r in nat_in])

    nat_l512 = [r for r in opt3_512 if r["role"] == "nat" and r["track"] == "nat_long"]
    nat_l512_s = np.array([float(r["sota_5way_z_ens5"]) for r in nat_l512])
    nat_l512_w = bal_weights([r["cell_or_stratum"] for r in nat_l512])

    nat_l1022 = [r for r in opt3_1022 if r["role"] == "nat" and r["track"] == "nat_long"]
    nat_l1022_s = np.array([float(r["sota_5way_z_ens5"]) for r in nat_l1022])
    nat_l1022_w = bal_weights([r["cell_or_stratum"] for r in nat_l1022])

    # Option-3 macro bootstraps
    opt3_boot: Dict[str, Any] = {}
    for label, rows, track_name, ns, nw in [
        ("track2_regimes_8cells", opt3_512, "track2_decoding", nat_in_s, nat_in_w),
        ("track2b_hybrids_2cells", opt3_512, "track2_hybrid", nat_in_s, nat_in_w),
        ("track1_pilot_19cells", opt3_512, "track1_pilot", nat_in_s, nat_in_w),
        ("track3_long_len512_6cells", opt3_512, "track3_long", nat_l512_s, nat_l512_w),
        ("track3_long_len1022_6cells", opt3_1022, "track3_long", nat_l1022_s, nat_l1022_w),
    ]:
        srows = [r for r in rows if r["role"] == "syn" and r["track"] == track_name]
        by_c: Dict[str, List[float]] = defaultdict(list)
        for r in srows:
            by_c[r["cell_or_stratum"]].append(float(r["sota_5way_z_ens5"]))
        c_arrs = {c: np.array(v) for c, v in by_c.items()}
        opt3_boot[label] = bootstrap_macro_ci(ns, nw, c_arrs, thr_q99=thr_q99, n_boot=1000, seed=42)

    # Wet-Lab & ProteinBase cohorts
    anth = [r for r in wetlab if r["cohort"] == "anthropic_claude_binders"]
    pb = [r for r in wetlab if r["source_dataset"] == "adaptyv_proteinbase"]

    def opt_round_bin(r: Dict[str, str]) -> str:
        x = int(float(r["opt_rounds"]))
        if x == 0:
            return "0_rounds"
        if x <= 2:
            return "1_2_rounds"
        if x <= 5:
            return "3_5_rounds"
        if x <= 10:
            return "6_10_rounds"
        return "11_26_rounds"

    wetlab_groups: List[Tuple[str, List[Dict[str, str]]]] = [
        ("ALL_LLM_ORCHESTRATED", [r for r in wetlab if r["is_llm_orchestrated"] == "1"]),
        ("anthropic_claude_binders", anth),
        ("anthropic_confirmed_binder", [r for r in anth if r["wetlab_binding"] == "True"]),
        ("anthropic_non_binder", [r for r in anth if r["wetlab_binding"] == "False"]),
        ("anthropic_binder_lt10nM", [r for r in anth if r["wetlab_binding"] == "True" and r["wetlab_kd_nM"] != "" and float(r["wetlab_kd_nM"]) < 10.0]),
        ("anthropic_0_rounds", [r for r in anth if opt_round_bin(r) == "0_rounds"]),
        ("anthropic_1_2_rounds", [r for r in anth if opt_round_bin(r) == "1_2_rounds"]),
        ("anthropic_3_5_rounds", [r for r in anth if opt_round_bin(r) == "3_5_rounds"]),
        ("anthropic_6_10_rounds", [r for r in anth if opt_round_bin(r) == "6_10_rounds"]),
        ("anthropic_11_26_rounds", [r for r in anth if opt_round_bin(r) == "11_26_rounds"]),
        ("anthropic_caliby", [r for r in anth if "Caliby" in r["seq_design_method"]]),
        ("anthropic_freebindcraft", [r for r in anth if "BindCraft" in r["backbone_method"]]),
        ("pb_llm_anthropic", [r for r in pb if r["cohort"] == "pb_llm_anthropic"]),
        ("pb_llm_multi_agents", [r for r in pb if r["cohort"] == "pb_llm_multi_agents"]),
        ("pb_human_bdt", [r for r in pb if r["cohort"] == "pb_human_bdt"]),
        ("pb_alphaproteo", [r for r in pb if r["backbone_method"] == "synthidbio-alphaproteo-parent"]),
        ("pb_synthidbio_no_wm", [r for r in pb if r["backbone_method"] == "synthidbio-proteinmpnn-no-watermark"]),
        ("pb_synthidbio_nondist_wm", [r for r in pb if r["backbone_method"] == "synthidbio-proteinmpnn-non-distortionary"]),
        ("pb_synthidbio_dist_wm", [r for r in pb if r["backbone_method"] == "synthidbio-proteinmpnn-distortionary"]),
        ("pb_rfdiffusion", [r for r in pb if r["backbone_method"] == "rfdiffusion"]),
        ("pb_bindcraft", [r for r in pb if r["backbone_method"] == "bindcraft"]),
        ("pb_boltzgen_all", [r for r in pb if r["backbone_method"] == "boltzgen"]),
        ("pb_boltzgen_50_120aa", [r for r in pb if r["backbone_method"] == "boltzgen" and 50 <= int(r["seq_len"]) <= 120]),
        ("pb_boltzgen_vhh_gt120aa", [r for r in pb if r["backbone_method"] == "boltzgen" and int(r["seq_len"]) > 120]),
        ("pb_mosaic", [r for r in pb if r["backbone_method"] == "mosaic"]),
        ("pb_protrl", [r for r in pb if r["backbone_method"] == "protrl"]),
    ]

    wetlab_boot: Dict[str, Any] = {}
    for gname, grows in wetlab_groups:
        if not grows:
            continue
        arr = np.array([float(r["sota_5way_z"]) for r in grows])
        wetlab_boot[gname] = bootstrap_binary_ci(
            nat_in_s, arr, nat_in_w, thr_q99=thr_q99, thr_q999=thr_q999, n_boot=1000, seed=42
        )

    return {"option3_tracks": opt3_boot, "wetlab_cohorts": wetlab_boot}


def main() -> None:
    t0 = time.time()
    cpu_sum = json.loads(CPU_SUMMARY_JSON.read_text())
    thr_q99 = float(cpu_sum["v44_oof_thresholds"]["sota_5way"]["q99"])
    thr_q999 = float(cpu_sum["v44_oof_thresholds"]["sota_5way"]["q99.9"])

    oof = load_tsv(OOF_TSV)
    opt3_512 = load_tsv(OPT3_512_TSV)
    opt3_1022 = load_tsv(OPT3_1022_TSV)
    wetlab = load_tsv(WETLAB_TSV)

    homolog_res = run_homolog_sota_analysis()
    length_res = run_length_stratified_sota(oof, opt3_512, opt3_1022, wetlab, thr_q99)
    cv_res = run_cv_31cell_and_corr(oof)
    emma_res = run_emma_within_conditioning()
    boot_res = run_bootstraps_opt3_and_wetlab(opt3_512, opt3_1022, wetlab, thr_q99, thr_q999)

    out = {
        "runtime_sec": round(time.time() - t0, 2),
        "sota_5way_q99": thr_q99,
        "sota_5way_q999": thr_q999,
        "homolog_sota_5way": homolog_res,
        "length_stratified_sota_5way": length_res,
        "cv_31cell_and_corr": cv_res,
        "emma_within_conditioning": emma_res,
        "bootstraps": boot_res,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")

    # Format concise readable report
    lines = ["PROTEINLENS v4.4 — UNIFORM 5-WAY SOTA TECH-REPORT ANALYSES", "=" * 96]

    # 1. Homolog summary
    lines.append("\n1. HOMOLOG IDENTITY STRATIFICATION & RETRIEVAL CEILING (5-WAY SOTA):")
    sota_h = homolog_res["sota_5way_z"]
    lines.append(f"   Nat-Nat optimal beta* = {sota_h['cv_beta_mean']:.3f}, ANOVA(K>=3) ICC = {sota_h['anova_icc_k3']['icc']:.3f}")
    for cell in ("poet2_homolog", "dayhoff_3b_homolog", "protmamba_qlfix", "poet2_struct", "ProteinMPNN"):
        cr = sota_h["per_cell"][cell]
        raw = cr["regimes"]["raw_vs_full_bg"]
        optb = cr["regimes"]["opt_beta_vs_nn_all"]
        idz = cr["regimes"]["adapt_z_vs_nn_all"]
        mid = cr["regimes"]["matched_id_retrieval_ceiling"]
        lines.append(
            f"   {cell:<20} | Raw AUC={raw['auroc_bal']:.4f} TPR1={raw['tpr1_bal']*100:5.1f}% | "
            f"PairAcc={cr['paired_acc']*100:5.1f}% | Opt-b AUC={optb['auroc_bal']:.4f} | "
            f"ID-Z TPR1={idz['tpr1_bal']*100:5.1f}% | MatchID(emp)={mid['tpr1_bal']*100:5.1f}% (2.65s={mid['tpr1_ht265']*100:5.1f}%)"
        )
        if cell in ("poet2_homolog", "dayhoff_3b_homolog", "protmamba_qlfix"):
            bstr = ", ".join(
                f"{b['bin']}:{b['global_all']['tpr1_bal']*100:.1f}%(AUC {b['global_all']['auroc_bal']:.3f})"
                for b in cr["identity_bins"] if b.get("n_all", 0) > 0 and "global_all" in b
            )
            if bstr:
                lines.append(f"      bins: {bstr}")

    # 2. Length stratification
    lines.append("\n2. UNIFIED LENGTH-STRATIFIED CALIBRATION & TPR (5-WAY SOTA @ v4.4 q99):")
    for bname, v in length_res["v44_oof_by_length"].items():
        lines.append(
            f"   v4.4 OOF {bname:<8} | N_nat={v['n_nat']:5d} NatFPR(bal)={v['nat_fpr_bal_at_q99']*100:5.2f}% | "
            f"N_syn={v['n_syn']:5d} SynTPR(cb)={v['syn_tpr_cellbal_at_q99']*100:5.1f}% | pA2(all)={v['pauc2_vs_all_nat']:.4f} pA2(len)={v['pauc2_vs_lenmatched_nat']:.4f}"
        )
    for tag in ("len512", "len1022"):
        for bname, v in length_res["lockbox_long_by_length"][tag].items():
            lines.append(
                f"   Opt3 {tag:<7} {bname:<8} | N_nat={v['n_nat']:4d} NatFPR={v['nat_fpr_at_q99']*100:5.2f}% | "
                f"N_syn={v['n_syn']:4d} SynTPR(cb)={v['syn_tpr_cellbal_at_q99']*100:5.1f}%"
            )
    pb_s = length_res["proteinbase_lt50aa"]
    lines.append(f"   ProteinBase <50aa  | N={pb_s['n']} TPR@q99={pb_s['tpr_at_q99']*100:.1f}% MedZ={pb_s['med_z']:+.2f}")

    # 3. Emma within-conditioning
    lines.append("\n3. EMMA STAGE-2 ATTRIBUTION — WITHIN-CONDITIONING & PARADIGM BREAKDOWN:")
    for k in ("clean10_prefix31_8cls", "clean10_prefix31_bal7cls", "clean10_invfold_0pref_2cls", "qual_prefix31_6cls", "qual_invfold_0pref_2cls"):
        v = emma_res[k]
        lines.append(
            f"   {k:<28} | N={v['n_rows']:4d} K={v['n_classes']} (chance={v['chance']*100:4.1f}%) | "
            f"Acc={v['accuracy_raw']*100:5.1f}% BalRec={v['mean_class_recall_raw']*100:5.1f}% | "
            f"InGrp={v['in_group_pred_rate']*100:5.1f}% Acc|InGrp={v['accuracy_given_in_group']*100:5.1f}%"
        )
    pc = emma_res["paradigm_confusion_clean10"]
    lines.append(
        f"   Paradigm 4-way (clean10): Acc={pc['paradigm_accuracy_4way']*100:.1f}%, MeanRec={pc['paradigm_mean_recall_4way']*100:.1f}% | "
        f"Within-prefix31 3-way (AR/Diff/SSM): Acc={pc['prefix31_paradigm_accuracy_3way']*100:.1f}%"
    )

    # 4. Option-3 & Wet-Lab Bootstraps
    lines.append("\n4. OPTION-3 MACRO BOOTSTRAP 95% CIs (B=1000):")
    for k, v in boot_res["option3_tracks"].items():
        lines.append(
            f"   {k:<28} | pA2={v['pauc2']:.4f} {v['pauc2_ci95']} | TPR@1%LB={v['tpr1_lb']*100:5.1f}% {[round(x*100,1) for x in v['tpr1_lb_ci95']]} | TPR@q99={v['tpr_q99']*100:5.1f}% {[round(x*100,1) for x in v['tpr_q99_ci95']]}"
        )
    lines.append("\n5. WET-LAB & PROTEINBASE BOOTSTRAP 95% CIs (B=1000, @v4.4 q99):")
    for k, v in boot_res["wetlab_cohorts"].items():
        lines.append(
            f"   {k:<28} N={v['n']:4d} | pA2={v['pauc2']:.4f} {v['pauc2_ci95']} | "
            f"TPR@q99={v['tpr_q99']*100:5.1f}% {[round(x*100,1) for x in v['tpr_q99_ci95']]} | "
            f"TPR@q999={v['tpr_q999']*100:5.1f}% {[round(x*100,1) for x in v['tpr_q999_ci95']]}"
        )

    txt = "\n".join(lines) + "\n"
    OUT_TXT.write_text(txt)
    print(txt)
    print(f"[done] Wrote {OUT_JSON} and {OUT_TXT} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
