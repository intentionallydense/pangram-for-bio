#!/usr/bin/env python3
"""Diagnostic (4) + (5) for ESM-2 650M v4.4 Homolog-Conditioned Cells.

Computes:
  (4) Retrieval / Family-Normalized Detection Ceiling:
      - Empirical natural-natural homolog score correlation r_nn(I) and
        residual dispersion SD(s1 - s2) as a function of exact pairwise
        sequence identity I (from within-component bg_nat sibling pairs).
      - Multi-homolog natural family variance decomposition (ANOVA / ICC)
        and empirical leave-one-out family-mean residuals (K >= 3, K >= 5).
      - Head-to-head detection comparison on homolog cells (poet2_homolog,
        dayhoff_3b_homolog, protmamba_qlfix) and structure controls
        (poet2_struct, ProteinMPNN, ESM-IF1, ESM-3_Open):
          * Raw single-sequence detector s(x) (full bg_nat & sibling pool)
          * Single-homolog pure subtraction s(x) - s(h(x)) (beta = 1)
          * Single-homolog CV-optimal linear residual s(x) - beta_cv * s(h(x))
          * Identity-adaptive CV Z-score (s(x) - beta(I)*s(h(x))) / sigma_nn(I)
          * Non-oracle realistic DB retrieval (MMseqs easy-search vs bg_nat)
          * Empirical multi-homolog MSA (K >= 2/3 natural family mean) and
            exact variance-decomposed infinite-MSA (K -> inf) ceiling.
  (5) Exact Pairwise Sequence-Identity Stratification:
      - Exact SIMD BLOSUM62 Smith-Waterman alignment (via custom-prefilter
        `mmseqs align -a`) for 100% of matched pairs in focus cells.
      - Stratifies global balanced AUROC, pAUC@2%, TPR@1% (balanced & vs
        DarkMatter), paired accuracy P(syn > template), template correlation r,
        and family-normalized TPR@1% across exact global sequence-identity
        bins (<25%, 25-35%, 35-45%, 45-55%, 55-70%, 70-85%, >=85%) plus
        unpaired synthetics so 100% of each cell is accounted for.
      - Compares all OOF model columns present in `oof_predictions_esm2_v44.tsv`
        (automatically picks up Phase-2 LoRA columns when rerun with
        `--reuse-alignments`).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import struct
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent
ROUND2_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROUND2_DIR))

from build_clean_w55_holdout_manifest import find_mmseqs_binary  # noqa: E402

NAT_STRATA_ORDER = (
    "Pre2021_InDist",
    "Post2021_Temporal",
    "DarkMatter_Metagenomic",
    "Excised_Domains",
)

HOMOLOG_CELLS = ("poet2_homolog", "dayhoff_3b_homolog", "protmamba_qlfix")
CONTROL_CELLS = ("poet2_struct", "ProteinMPNN", "ESM-IF1", "ESM-3_Open")
FOCUS_CELLS = HOMOLOG_CELLS + CONTROL_CELLS

IDENTITY_BINS: List[Tuple[str, float, float]] = [
    ("<25%", 0.00, 0.25),
    ("25-35%", 0.25, 0.35),
    ("35-45%", 0.35, 0.45),
    ("45-55%", 0.45, 0.55),
    ("55-70%", 0.55, 0.70),
    ("70-85%", 0.70, 0.85),
    (">=85%", 0.85, 1.01),
]

NAT_ID_BINS: List[Tuple[str, float, float]] = [
    ("<25%", 0.00, 0.25),
    ("25-35%", 0.25, 0.35),
    ("35-65%", 0.35, 0.65),
    (">=65%", 0.65, 1.01),
]


def weighted_quantile(values: np.ndarray, q: float, weights: Optional[np.ndarray]) -> float:
    """Exact weighted quantile matching round2/train_esm2_v44_sweep.py."""
    vals = np.asarray(values, dtype=np.float64)
    if vals.size == 0:
        return float("nan")
    if weights is None:
        return float(np.quantile(vals, q))
    w = np.asarray(weights, dtype=np.float64)
    order = np.argsort(vals)
    vs = vals[order]
    ws = w[order]
    cdf = np.cumsum(ws)
    tot = float(cdf[-1]) if cdf.size > 0 else 0.0
    if tot <= 0.0:
        return float(np.quantile(vals, q))
    cdf = cdf / tot
    return float(np.interp(float(q), cdf, vs))


def balanced_stratum_weights(strata: Sequence[str]) -> np.ndarray:
    """Equal 1/K weight per present natural stratum (25/25/25/25 across all 4)."""
    arr = np.asarray(strata, dtype=object)
    present = [s for s in NAT_STRATA_ORDER if int(np.sum(arr == s)) > 0]
    w = np.zeros(len(arr), dtype=np.float64)
    if not present:
        return np.full(len(arr), 1.0 / max(1, len(arr)), dtype=np.float64)
    for s in present:
        m = arr == s
        w[m] = (1.0 / float(len(present))) / float(np.sum(m))
    return w


def compute_fold_thresholds(
    neg_scores: np.ndarray,
    neg_folds: np.ndarray,
    neg_strata: np.ndarray,
    fpr: float = 0.01,
) -> Dict[str, Any]:
    """Compute within-fold and pooled balanced/DarkMatter/unweighted thresholds."""
    q = 1.0 - fpr
    fold_thr_bal: Dict[int, float] = {}
    fold_thr_dm: Dict[int, float] = {}
    fold_thr_unw: Dict[int, float] = {}
    for fi in sorted({int(x) for x in neg_folds}):
        m = neg_folds == fi
        ns = neg_scores[m]
        st = neg_strata[m]
        wb = balanced_stratum_weights(st)
        fold_thr_bal[fi] = weighted_quantile(ns, q, wb)
        fold_thr_unw[fi] = float(np.quantile(ns, q))
        dm = st == "DarkMatter_Metagenomic"
        fold_thr_dm[fi] = float(np.quantile(ns[dm], q)) if int(np.sum(dm)) >= 10 else fold_thr_bal[fi]
    wb_all = balanced_stratum_weights(neg_strata)
    dm_all = neg_strata == "DarkMatter_Metagenomic"
    return {
        "fold_bal": fold_thr_bal,
        "fold_dm": fold_thr_dm,
        "fold_unw": fold_thr_unw,
        "pooled_bal": weighted_quantile(neg_scores, q, wb_all),
        "pooled_dm": float(np.quantile(neg_scores[dm_all], q)) if int(np.sum(dm_all)) >= 10 else float(np.quantile(neg_scores, q)),
        "pooled_unw": float(np.quantile(neg_scores, q)),
        "neg_w_bal": wb_all,
    }


def eval_pos_vs_neg(
    pos_scores: np.ndarray,
    pos_folds: np.ndarray,
    neg_scores: np.ndarray,
    neg_folds: np.ndarray,
    neg_strata: np.ndarray,
    thr_bundle: Optional[Dict[str, Any]] = None,
) -> Dict[str, float]:
    """Evaluate AUROC (bal), pAUC@2% (bal), TPR@1% (fold-wise bal & DM, plus pooled)."""
    ps = np.asarray(pos_scores, dtype=np.float64)
    pf = np.asarray(pos_folds, dtype=np.int64)
    ns = np.asarray(neg_scores, dtype=np.float64)
    if ps.size == 0 or ns.size == 0:
        return {
            "n_pos": int(ps.size),
            "auroc_bal": float("nan"),
            "pauc2_bal": float("nan"),
            "tpr1_bal": float("nan"),
            "tpr1_dm": float("nan"),
            "tpr1_unw": float("nan"),
            "tpr1_bal_pooled": float("nan"),
            "tpr5_bal_pooled": float("nan"),
        }
    if thr_bundle is None:
        thr_bundle = compute_fold_thresholds(ns, neg_folds, neg_strata, fpr=0.01)

    y = np.r_[np.ones(ps.size, dtype=np.int32), np.zeros(ns.size, dtype=np.int32)]
    sc = np.r_[ps, ns]
    w_bal = np.r_[np.full(ps.size, 1.0 / float(ps.size), dtype=np.float64), thr_bundle["neg_w_bal"]]
    auroc_bal = float(roc_auc_score(y, sc, sample_weight=w_bal))
    pauc2_bal = float(roc_auc_score(y, sc, max_fpr=0.02, sample_weight=w_bal))

    # Within-fold 1% FPR threshold hit indicator (exact match to eval_fold_metrics_v4)
    hits_bal = np.zeros(ps.size, dtype=np.float64)
    hits_dm = np.zeros(ps.size, dtype=np.float64)
    hits_unw = np.zeros(ps.size, dtype=np.float64)
    for fi, thr_b in thr_bundle["fold_bal"].items():
        m = pf == fi
        if np.any(m):
            hits_bal[m] = (ps[m] > thr_b).astype(np.float64)
            hits_dm[m] = (ps[m] > thr_bundle["fold_dm"][fi]).astype(np.float64)
            hits_unw[m] = (ps[m] > thr_bundle["fold_unw"][fi]).astype(np.float64)

    thr5_bal = weighted_quantile(ns, 0.95, thr_bundle["neg_w_bal"])
    return {
        "n_pos": int(ps.size),
        "auroc_bal": auroc_bal,
        "pauc2_bal": pauc2_bal,
        "tpr1_bal": float(np.mean(hits_bal)),
        "tpr1_dm": float(np.mean(hits_dm)),
        "tpr1_unw": float(np.mean(hits_unw)),
        "tpr1_bal_pooled": float(np.mean(ps > thr_bundle["pooled_bal"])),
        "tpr5_bal_pooled": float(np.mean(ps > thr5_bal)),
    }


def cluster_bootstrap_ci(
    values: np.ndarray,
    clusters: np.ndarray,
    stat_fn=np.mean,
    n_boot: int = 400,
    seed: int = 42,
) -> Tuple[float, float]:
    """95% cluster-block bootstrap CI over component_id."""
    if len(values) < 5:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    by_c: Dict[int, List[int]] = defaultdict(list)
    for i, c in enumerate(clusters):
        by_c[int(c)].append(i)
    c_keys = list(by_c.keys())
    c_arrs = [np.asarray(by_c[k], dtype=np.int64) for k in c_keys]
    n_c = len(c_arrs)
    stats = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw = rng.integers(0, n_c, size=n_c)
        idx = np.concatenate([c_arrs[d] for d in draw])
        stats[b] = float(stat_fn(values[idx]))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return (float(lo), float(hi))


def run_mmseqs_exact_pairs(
    mmseqs_bin: Path,
    seqs: Dict[int, str],
    pairs: Sequence[Tuple[int, int]],
) -> Dict[Tuple[int, int], Dict[str, float]]:
    """Run exact SIMD BLOSUM62 Smith-Waterman alignment on an exact list of (q, t) pairs."""
    if not pairs:
        return {}
    q_ids = sorted({q for q, _ in pairs})
    t_ids = sorted({t for _, t in pairs})
    with tempfile.TemporaryDirectory(prefix="mmseqs_exact_pairs_") as td_s:
        td = Path(td_s)
        with open(td / "q.fa", "w") as f:
            for v in q_ids:
                f.write(f">{v}\n{seqs[v]}\n")
        with open(td / "t.fa", "w") as f:
            for v in t_ids:
                f.write(f">{v}\n{seqs[v]}\n")
        subprocess.run([str(mmseqs_bin), "createdb", str(td / "q.fa"), str(td / "qdb"), "-v", "0"], check=True)
        subprocess.run([str(mmseqs_bin), "createdb", str(td / "t.fa"), str(td / "tdb"), "-v", "0"], check=True)

        q_map: Dict[int, int] = {}
        with open(td / "qdb.lookup") as f:
            for line in f:
                k, name, *_ = line.strip().split("\t")
                q_map[int(name)] = int(k)
        t_map: Dict[int, int] = {}
        with open(td / "tdb.lookup") as f:
            for line in f:
                k, name, *_ = line.strip().split("\t")
                t_map[int(name)] = int(k)

        adj: Dict[int, List[int]] = defaultdict(list)
        seen = set()
        for q, t in pairs:
            if (q, t) in seen:
                continue
            seen.add((q, t))
            adj[q_map[q]].append(t_map[t])

        pref = td / "pref"
        with open(pref, "wb") as df, open(str(pref) + ".index", "w") as idx_f:
            off = 0
            for qi in sorted(adj.keys()):
                body = "".join(f"{ti}\t100\t0\n" for ti in adj[qi]).encode("ascii") + b"\x00"
                df.write(body)
                idx_f.write(f"{qi}\t{off}\t{len(body)}\n")
                off += len(body)
        with open(str(pref) + ".dbtype", "wb") as f:
            f.write(struct.pack("<I", 7))

        subprocess.run(
            [
                str(mmseqs_bin),
                "align",
                str(td / "qdb"),
                str(td / "tdb"),
                str(pref),
                str(td / "aln"),
                "-a",
                "--alignment-mode",
                "3",
                "--min-seq-id",
                "0.0",
                "-e",
                "1e9",
                "--comp-bias-corr",
                "0",
                "-v",
                "0",
            ],
            check=True,
        )
        subprocess.run(
            [
                str(mmseqs_bin),
                "convertalis",
                str(td / "qdb"),
                str(td / "tdb"),
                str(td / "aln"),
                str(td / "out.tsv"),
                "--format-output",
                "query,target,fident,nident,alnlen,qlen,tlen,qcov,tcov,evalue,bits",
                "-v",
                "0",
            ],
            check=True,
        )

        out: Dict[Tuple[int, int], Dict[str, float]] = {}
        with open(td / "out.tsv") as f:
            for line in f:
                p = line.strip().split("\t")
                q, t = int(p[0]), int(p[1])
                fident = float(p[2])
                nident = int(p[3])
                alnlen = int(p[4])
                qlen = int(p[5])
                tlen = int(p[6])
                qcov = float(p[7])
                tcov = float(p[8])
                evalue = float(p[9])
                bits = float(p[10])
                pid_global = float(nident) / float(max(qlen, tlen))
                out[(q, t)] = {
                    "pid_global": pid_global,
                    "pid_local": fident,
                    "nident": nident,
                    "alnlen": alnlen,
                    "qlen": qlen,
                    "tlen": tlen,
                    "qcov": qcov,
                    "tcov": tcov,
                    "min_cov": min(qcov, tcov),
                    "rel_len_diff": abs(qlen - tlen) / float(max(qlen, tlen)),
                    "evalue": evalue,
                    "bits": bits,
                }
        return out


def run_mmseqs_retrieval_search(
    mmseqs_bin: Path,
    query_seqs: Dict[int, str],
    target_seqs: Dict[int, str],
) -> Dict[int, Dict[str, Any]]:
    """Non-oracle realistic DB retrieval: query each synthetic against bg_nat with MMseqs2."""
    with tempfile.TemporaryDirectory(prefix="mmseqs_retr_") as td_s:
        td = Path(td_s)
        q_fa = td / "q.fa"
        t_fa = td / "t.fa"
        out_tsv = td / "hits.tsv"
        with open(q_fa, "w") as f:
            for v, s in query_seqs.items():
                f.write(f">{v}\n{s}\n")
        with open(t_fa, "w") as f:
            for v, s in target_seqs.items():
                f.write(f">{v}\n{s}\n")
        subprocess.run(
            [
                str(mmseqs_bin),
                "easy-search",
                str(q_fa),
                str(t_fa),
                str(out_tsv),
                str(td / "tmp"),
                "-a",
                "-s",
                "7.5",
                "-e",
                "1e-2",
                "--min-seq-id",
                "0.15",
                "-c",
                "0.3",
                "--cov-mode",
                "0",
                "--alignment-mode",
                "3",
                "--max-seqs",
                "20",
                "-v",
                "0",
                "--format-output",
                "query,target,fident,nident,alnlen,qlen,tlen,qcov,tcov,evalue,bits",
            ],
            check=True,
        )
        best: Dict[int, Dict[str, Any]] = {}
        with open(out_tsv) as f:
            for line in f:
                p = line.strip().split("\t")
                q, t = int(p[0]), int(p[1])
                fident = float(p[2])
                nident = int(p[3])
                alnlen = int(p[4])
                qlen = int(p[5])
                tlen = int(p[6])
                qcov = float(p[7])
                tcov = float(p[8])
                evalue = float(p[9])
                bits = float(p[10])
                pid_global = float(nident) / float(max(qlen, tlen))
                # Rank by bitscore (standard realistic DB retrieval without knowing template!)
                if q not in best or bits > best[q]["bits"]:
                    best[q] = {
                        "target_v4_idx": t,
                        "pid_global": pid_global,
                        "pid_local": fident,
                        "nident": nident,
                        "alnlen": alnlen,
                        "qlen": qlen,
                        "tlen": tlen,
                        "qcov": qcov,
                        "tcov": tcov,
                        "min_cov": min(qcov, tcov),
                        "evalue": evalue,
                        "bits": bits,
                    }
        return best


def fit_identity_adaptive_params(
    s_q: np.ndarray,
    s_h: np.ndarray,
    pid: np.ndarray,
    knots: Sequence[float] = (0.15, 0.25, 0.35, 0.50, 0.70, 0.90),
    bandwidth: float = 0.14,
) -> Dict[str, Any]:
    """Fit smooth kernel-weighted beta(I) and residual SD sigma_nn(I) on natural-natural pairs.

    Regularizes toward global beta and enforces monotonically non-increasing
    sigma_nn(I) with sequence identity I (isotonic / cumulative min) so small
    high-identity bins remain well-behaved out-of-fold.
    """
    # Global baseline
    v_h = float(np.var(s_h))
    beta_glob = float(np.cov(s_q, s_h, ddof=0)[0, 1] / v_h) if v_h > 1e-12 else 0.0
    beta_glob = float(np.clip(beta_glob, 0.0, 1.0))
    res_glob = s_q - beta_glob * s_h
    sd_glob = float(np.std(res_glob)) if len(res_glob) > 1 else 1.0

    k_arr = np.asarray(knots, dtype=np.float64)
    betas = np.empty_like(k_arr)
    sigmas = np.empty_like(k_arr)
    prior_n = 25.0  # empirical Bayes shrinkage weight toward global estimate

    for i, k in enumerate(k_arr):
        w = np.exp(-0.5 * ((pid - k) / bandwidth) ** 2)
        w_sum = float(np.sum(w))
        if w_sum < 1e-6:
            betas[i] = beta_glob
            sigmas[i] = sd_glob
            continue
        mu_q = float(np.sum(w * s_q) / w_sum)
        mu_h = float(np.sum(w * s_h) / w_sum)
        cov_qh = float(np.sum(w * (s_q - mu_q) * (s_h - mu_h)) / w_sum)
        var_h = float(np.sum(w * (s_h - mu_h) ** 2) / w_sum)
        b_loc = cov_qh / var_h if var_h > 1e-8 else beta_glob
        b_loc = float(np.clip(b_loc, 0.0, 1.0))
        # Empirical Bayes blend
        b_shrunk = (w_sum * b_loc + prior_n * beta_glob) / (w_sum + prior_n)
        betas[i] = b_shrunk
        res = s_q - b_shrunk * s_h
        mu_r = float(np.sum(w * res) / w_sum)
        var_r = float(np.sum(w * (res - mu_r) ** 2) / w_sum)
        sd_loc = math.sqrt(max(var_r, 1e-6))
        sigmas[i] = (w_sum * sd_loc + prior_n * sd_glob) / (w_sum + prior_n)

    # Enforce monotonicity: beta(I) non-decreasing, sigma(I) non-increasing with identity I
    betas = np.maximum.accumulate(betas)
    sigmas = np.minimum.accumulate(sigmas)
    return {
        "knots": k_arr.tolist(),
        "betas": betas.tolist(),
        "sigmas": sigmas.tolist(),
        "beta_global": beta_glob,
        "sigma_global": sd_glob,
    }


def apply_identity_adaptive(
    s_q: np.ndarray,
    s_h: np.ndarray,
    pid: np.ndarray,
    params: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (beta_adaptive_residual, z_adaptive) using fitted knot curves."""
    knots = np.asarray(params["knots"], dtype=np.float64)
    betas = np.asarray(params["betas"], dtype=np.float64)
    sigmas = np.asarray(params["sigmas"], dtype=np.float64)
    b = np.interp(pid, knots, betas)
    sig = np.interp(pid, knots, sigmas)
    resid = s_q - b * s_h
    z = resid / np.maximum(sig, 0.15)
    return resid, z


def compute_anova_icc(
    scores_by_comp: Dict[int, List[float]],
    min_k: int = 3,
) -> Dict[str, Any]:
    """One-way random-effects ANOVA variance decomposition (ICC) + exact empirical LOO residuals."""
    groups = [np.asarray(v, dtype=np.float64) for v in scores_by_comp.values() if len(v) >= min_k]
    if len(groups) < 5:
        return {"n_clusters": len(groups), "n_seqs": sum(len(g) for g in groups)}
    n_g = len(groups)
    ns = np.array([len(g) for g in groups], dtype=np.float64)
    n_tot = float(np.sum(ns))
    all_x = np.concatenate(groups)
    grand_mean = float(np.mean(all_x))

    ss_within = float(sum(np.sum((g - np.mean(g)) ** 2) for g in groups))
    ss_between = float(sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in groups))
    df_within = n_tot - n_g
    df_between = n_g - 1.0
    ms_within = ss_within / max(df_within, 1.0)
    ms_between = ss_between / max(df_between, 1.0)
    # Effective group size n0 for unbalanced one-way random effects
    n0 = (n_tot - float(np.sum(ns ** 2)) / n_tot) / max(df_between, 1.0)
    var_within = ms_within
    var_between = max(0.0, (ms_between - ms_within) / max(n0, 1e-9))
    icc = var_between / max(var_between + var_within, 1e-12)

    # Exact empirical leave-one-out residuals: s_i - mean(cluster \ {i})
    loo_res = []
    for g in groups:
        s_sum = float(np.sum(g))
        k = len(g)
        for val in g:
            loo_mean = (s_sum - val) / float(k - 1)
            loo_res.append(val - loo_mean)
    loo_arr = np.asarray(loo_res, dtype=np.float64)
    return {
        "min_k": int(min_k),
        "n_clusters": int(n_g),
        "n_seqs": int(n_tot),
        "var_total": float(var_between + var_within),
        "var_between": float(var_between),
        "var_within": float(var_within),
        "sd_total": math.sqrt(var_between + var_within),
        "sd_within": math.sqrt(var_within),
        "icc": float(icc),
        "snr_gain_inf_msa_vs_raw": math.sqrt(1.0 / max(1.0 - icc, 1e-6)),
        "loo_sd": float(np.std(loo_arr)),
        "loo_p99": float(np.percentile(loo_arr, 99)),
        "raw_sd": float(np.std(all_x)),
        "raw_p99": float(np.percentile(all_x, 99)),
        "loo_residuals": loo_arr,
    }


def load_or_compute_alignments(
    v4_split_dir: Path,
    out_dir: Path,
    reuse: bool,
) -> Tuple[
    Dict[int, Dict[str, Any]],
    List[Dict[str, Any]],
    Dict[Tuple[int, int], Dict[str, float]],
    Dict[int, Dict[str, Any]],
    Dict[int, Dict[str, Any]],
    Dict[int, Dict[str, Any]],
]:
    """Load v4_sequences, v4_matched_pairs, and compute/cache all MMseqs alignments."""
    seqs_meta: Dict[int, Dict[str, Any]] = {}
    seqs_str: Dict[int, str] = {}
    bg_by_comp: Dict[int, List[int]] = defaultdict(list)
    with open(v4_split_dir / "v4_sequences.tsv") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            idx = int(r["v4_idx"])
            seqs_meta[idx] = {
                "v4_idx": idx,
                "seq_len": int(r["seq_len"]),
                "label": int(r["label"]),
                "role": r["role"],
                "cell": r["cell"],
                "arch": r["arch"],
                "conditioning": r["conditioning"],
                "nat_stratum": r["nat_stratum"],
                "component_id": int(r["component_id"]),
                "fold": int(r["fold"]),
                "norm_trim_sha256": r["norm_trim_sha256"],
            }
            seqs_str[idx] = r["seq"]
            if r["role"] == "bg_nat":
                bg_by_comp[int(r["component_id"])].append(idx)

    matched_pairs: List[Dict[str, Any]] = []
    with open(v4_split_dir / "v4_matched_pairs.tsv") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["cell"] in FOCUS_CELLS:
                matched_pairs.append(
                    {
                        "syn_v4_idx": int(r["syn_v4_idx"]),
                        "nat_v4_idx": int(r["nat_v4_idx"]),
                        "cell": r["cell"],
                        "conditioning": r["conditioning"],
                        "nat_role": r["nat_role"],
                        "nat_stratum": r["nat_stratum"],
                        "component_id": int(r["component_id"]),
                        "fold": int(r["fold"]),
                    }
                )

    mp_cache = out_dir / "matched_pair_alignments.tsv"
    nn_cache = out_dir / "nat_nat_homolog_pairs.tsv"
    retr_cache = out_dir / "syn_retrieval_homologs.tsv"

    mmseqs_bin = find_mmseqs_binary()
    if mmseqs_bin is None:
        raise RuntimeError("MMseqs2 binary not found via find_mmseqs_binary()")

    # 1) Matched pairs exact alignment
    mp_aln: Dict[Tuple[int, int], Dict[str, float]] = {}
    if reuse and mp_cache.exists():
        with open(mp_cache) as f:
            for r in csv.DictReader(f, delimiter="\t"):
                mp_aln[(int(r["syn_v4_idx"]), int(r["nat_v4_idx"]))] = {
                    k: float(r[k]) for k in ("pid_global", "pid_local", "nident", "alnlen", "qlen", "tlen", "qcov", "tcov", "min_cov", "rel_len_diff", "evalue", "bits")
                }
        print(f"[cache] Loaded {len(mp_aln)} matched-pair alignments from {mp_cache}")
    else:
        t0 = time.time()
        pair_list = [(p["syn_v4_idx"], p["nat_v4_idx"]) for p in matched_pairs]
        mp_aln = run_mmseqs_exact_pairs(mmseqs_bin, seqs_str, pair_list)
        print(f"[mmseqs] Aligned {len(mp_aln)}/{len(pair_list)} matched pairs in {time.time()-t0:.2f}s")
        with open(mp_cache, "w", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(["syn_v4_idx", "nat_v4_idx", "cell", "nat_role", "nat_stratum", "pid_global", "pid_local", "nident", "alnlen", "qlen", "tlen", "qcov", "tcov", "min_cov", "rel_len_diff", "evalue", "bits"])
            for p in matched_pairs:
                key = (p["syn_v4_idx"], p["nat_v4_idx"])
                a = mp_aln.get(key)
                if a is None:
                    continue
                w.writerow([
                    p["syn_v4_idx"], p["nat_v4_idx"], p["cell"], p["nat_role"], p["nat_stratum"],
                    f"{a['pid_global']:.6f}", f"{a['pid_local']:.6f}", int(a["nident"]), int(a["alnlen"]),
                    int(a["qlen"]), int(a["tlen"]), f"{a['qcov']:.4f}", f"{a['tcov']:.4f}",
                    f"{a['min_cov']:.4f}", f"{a['rel_len_diff']:.4f}", f"{a['evalue']:.3e}", f"{a['bits']:.1f}",
                ])

    # 2) Within-component bg_nat vs bg_nat exact alignment (best sibling per bg_nat, all & cov>=0.70)
    nn_best_all: Dict[int, Dict[str, Any]] = {}
    nn_best_cov70: Dict[int, Dict[str, Any]] = {}
    if reuse and nn_cache.exists():
        with open(nn_cache) as f:
            for r in csv.DictReader(f, delimiter="\t"):
                q = int(r["query_v4_idx"])
                entry = {
                    "target_v4_idx": int(r["target_v4_idx"]),
                    "pid_global": float(r["pid_global"]),
                    "pid_local": float(r["pid_local"]),
                    "min_cov": float(r["min_cov"]),
                    "rel_len_diff": float(r["rel_len_diff"]),
                    "same_stratum": r["same_stratum"] == "1",
                    "bits": float(r["bits"]),
                }
                if r["mode"] == "all":
                    nn_best_all[q] = entry
                elif r["mode"] == "cov70":
                    nn_best_cov70[q] = entry
        print(f"[cache] Loaded nat-nat homologs: all={len(nn_best_all)}, cov70={len(nn_best_cov70)}")
    else:
        t0 = time.time()
        nn_pairs = []
        for cid, idxs in bg_by_comp.items():
            if len(idxs) < 2:
                continue
            for a_i in range(len(idxs)):
                for b_i in range(a_i + 1, len(idxs)):
                    u, v = idxs[a_i], idxs[b_i]
                    if seqs_meta[u]["norm_trim_sha256"] != seqs_meta[v]["norm_trim_sha256"]:
                        nn_pairs.append((u, v))
        nn_aln = run_mmseqs_exact_pairs(mmseqs_bin, seqs_str, nn_pairs)
        for (a, b), al in nn_aln.items():
            if al["pid_global"] >= 0.995:
                continue
            same_st = seqs_meta[a]["nat_stratum"] == seqs_meta[b]["nat_stratum"]
            for u, v in ((a, b), (b, a)):
                cand = {
                    "target_v4_idx": v,
                    "pid_global": al["pid_global"],
                    "pid_local": al["pid_local"],
                    "min_cov": al["min_cov"],
                    "rel_len_diff": al["rel_len_diff"],
                    "same_stratum": same_st,
                    "bits": al["bits"],
                }
                if u not in nn_best_all or cand["pid_global"] > nn_best_all[u]["pid_global"]:
                    nn_best_all[u] = cand
                if al["min_cov"] >= 0.70:
                    if u not in nn_best_cov70 or cand["pid_global"] > nn_best_cov70[u]["pid_global"]:
                        nn_best_cov70[u] = cand
        print(f"[mmseqs] Aligned {len(nn_aln)} within-component bg_nat pairs in {time.time()-t0:.2f}s "
              f"(all={len(nn_best_all)}, cov70={len(nn_best_cov70)})")
        with open(nn_cache, "w", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(["mode", "query_v4_idx", "target_v4_idx", "q_stratum", "t_stratum", "same_stratum", "component_id", "fold", "pid_global", "pid_local", "min_cov", "rel_len_diff", "bits"])
            for mode_name, dmap in (("all", nn_best_all), ("cov70", nn_best_cov70)):
                for q, e in sorted(dmap.items()):
                    t = e["target_v4_idx"]
                    w.writerow([
                        mode_name, q, t, seqs_meta[q]["nat_stratum"], seqs_meta[t]["nat_stratum"],
                        "1" if e["same_stratum"] else "0", seqs_meta[q]["component_id"], seqs_meta[q]["fold"],
                        f"{e['pid_global']:.6f}", f"{e['pid_local']:.6f}", f"{e['min_cov']:.4f}",
                        f"{e['rel_len_diff']:.4f}", f"{e['bits']:.1f}",
                    ])

    # 3) Non-oracle realistic DB retrieval: all homolog synthetics vs all bg_nat
    syn_retr: Dict[int, Dict[str, Any]] = {}
    if reuse and retr_cache.exists():
        with open(retr_cache) as f:
            for r in csv.DictReader(f, delimiter="\t"):
                syn_retr[int(r["syn_v4_idx"])] = {
                    "target_v4_idx": int(r["target_v4_idx"]),
                    "pid_global": float(r["pid_global"]),
                    "pid_local": float(r["pid_local"]),
                    "min_cov": float(r["min_cov"]),
                    "evalue": float(r["evalue"]),
                    "bits": float(r["bits"]),
                }
        print(f"[cache] Loaded {len(syn_retr)} realistic retrieval hits from {retr_cache}")
    else:
        t0 = time.time()
        hom_q = {idx: seqs_str[idx] for idx, m in seqs_meta.items() if m["cell"] in HOMOLOG_CELLS}
        bg_t = {idx: seqs_str[idx] for idx, m in seqs_meta.items() if m["role"] == "bg_nat"}
        syn_retr = run_mmseqs_retrieval_search(mmseqs_bin, hom_q, bg_t)
        print(f"[mmseqs] Realistic retrieval: {len(syn_retr)}/{len(hom_q)} homolog synthetics hit bg_nat in {time.time()-t0:.2f}s")
        with open(retr_cache, "w", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(["syn_v4_idx", "cell", "target_v4_idx", "t_stratum", "pid_global", "pid_local", "min_cov", "evalue", "bits"])
            for s, e in sorted(syn_retr.items()):
                t = e["target_v4_idx"]
                w.writerow([
                    s, seqs_meta[s]["cell"], t, seqs_meta[t]["nat_stratum"],
                    f"{e['pid_global']:.6f}", f"{e['pid_local']:.6f}", f"{e['min_cov']:.4f}",
                    f"{e['evalue']:.3e}", f"{e['bits']:.1f}",
                ])

    return seqs_meta, matched_pairs, mp_aln, nn_best_all, nn_best_cov70, syn_retr


def load_oof_predictions(oof_path: Path) -> Tuple[List[str], Dict[str, Dict[int, float]]]:
    """Load all model prediction columns from oof_predictions_esm2_v44.tsv."""
    with open(oof_path) as f:
        reader = csv.DictReader(f, delimiter="\t")
        assert reader.fieldnames is not None
        meta_cols = {"v4_idx", "fold", "role", "cell_or_stratum", "arch", "conditioning", "wave"}
        model_cols = [c for c in reader.fieldnames if c not in meta_cols]
        scores: Dict[str, Dict[int, float]] = {m: {} for m in model_cols}
        for r in reader:
            idx = int(r["v4_idx"])
            for m in model_cols:
                val = r[m]
                if val != "" and val.lower() != "nan":
                    scores[m][idx] = float(val)
    return model_cols, scores


def analyze_model(
    model_name: str,
    model_scores: Dict[int, float],
    seqs_meta: Dict[int, Dict[str, Any]],
    matched_pairs: List[Dict[str, Any]],
    mp_aln: Dict[Tuple[int, int], Dict[str, float]],
    nn_best_all: Dict[int, Dict[str, Any]],
    nn_best_cov70: Dict[int, Dict[str, Any]],
    syn_retr: Dict[int, Dict[str, Any]],
    run_bootstrap: bool = True,
) -> Dict[str, Any]:
    """Run full (4) and (5) analyses for one OOF score column."""
    # Full bg_nat pool available in this model's OOF
    bg_ids = sorted(i for i, m in seqs_meta.items() if m["role"] == "bg_nat" and i in model_scores)
    bg_scores = np.array([model_scores[i] for i in bg_ids], dtype=np.float64)
    bg_folds = np.array([seqs_meta[i]["fold"] for i in bg_ids], dtype=np.int64)
    bg_strata = np.array([seqs_meta[i]["nat_stratum"] for i in bg_ids], dtype=object)
    full_thr = compute_fold_thresholds(bg_scores, bg_folds, bg_strata, fpr=0.01)

    # Index matched pairs by cell and syn_v4_idx
    mp_by_cell: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    mp_syn_set: Dict[str, set] = defaultdict(set)
    mp_by_syn: Dict[int, Dict[str, Any]] = {}
    for p in matched_pairs:
        s = p["syn_v4_idx"]
        if s not in model_scores:
            continue
        if (s, p["nat_v4_idx"]) not in mp_aln:
            continue
        mp_by_cell[p["cell"]].append(p)
        mp_syn_set[p["cell"]].add(s)
        mp_by_syn[s] = p

    # =====================================================================
    # PART (4A): Natural-Natural Homolog Correlation & CV Normalization Fit
    # =====================================================================
    def _build_nn_arrays(nn_map: Dict[int, Dict[str, Any]]) -> Dict[str, np.ndarray]:
        qs = sorted(q for q, e in nn_map.items() if q in model_scores and e["target_v4_idx"] in model_scores)
        return {
            "q_ids": np.array(qs, dtype=np.int64),
            "t_ids": np.array([nn_map[q]["target_v4_idx"] for q in qs], dtype=np.int64),
            "s_q": np.array([model_scores[q] for q in qs], dtype=np.float64),
            "s_h": np.array([model_scores[nn_map[q]["target_v4_idx"]] for q in qs], dtype=np.float64),
            "pid": np.array([nn_map[q]["pid_global"] for q in qs], dtype=np.float64),
            "folds": np.array([seqs_meta[q]["fold"] for q in qs], dtype=np.int64),
            "strata": np.array([seqs_meta[q]["nat_stratum"] for q in qs], dtype=object),
            "comps": np.array([seqs_meta[q]["component_id"] for q in qs], dtype=np.int64),
        }

    nn_all = _build_nn_arrays(nn_best_all)
    nn_cov70 = _build_nn_arrays(nn_best_cov70)

    # Natural-natural identity profile
    nat_id_profile = []
    for label, lo, hi in NAT_ID_BINS:
        m = (nn_all["pid"] >= lo) & (nn_all["pid"] < hi)
        n = int(np.sum(m))
        if n >= 5:
            sq, sh = nn_all["s_q"][m], nn_all["s_h"][m]
            d = sq - sh
            r = float(np.corrcoef(sq, sh)[0, 1]) if n >= 3 else float("nan")
            vh = float(np.var(sh))
            b_opt = float(np.clip(np.cov(sq, sh, ddof=0)[0, 1] / vh, 0.0, 1.0)) if vh > 1e-12 else 0.0
            res_opt = sq - b_opt * sh
            nat_id_profile.append({
                "bin": label,
                "n": n,
                "pid_med": float(np.median(nn_all["pid"][m])),
                "r": r,
                "beta_opt": b_opt,
                "sd_raw": float(np.std(sq)),
                "sd_diff": float(np.std(d)),
                "sd_opt": float(np.std(res_opt)),
                "p99_raw": float(np.percentile(sq, 99)),
                "p99_diff": float(np.percentile(d, 99)),
                "p99_opt": float(np.percentile(res_opt, 99)),
            })

    # 5-fold CV fit of optimal beta and identity-adaptive (beta(I), sigma(I)) on nn_all
    unique_folds = sorted({int(f) for f in bg_folds})
    cv_beta_by_fold: Dict[int, float] = {}
    cv_adapt_by_fold: Dict[int, Dict[str, Any]] = {}
    for fi in unique_folds:
        tr = nn_all["folds"] != fi
        if int(np.sum(tr)) < 20:
            tr = np.ones_like(nn_all["folds"], dtype=bool)
        sq_tr, sh_tr, pid_tr = nn_all["s_q"][tr], nn_all["s_h"][tr], nn_all["pid"][tr]
        vh = float(np.var(sh_tr))
        cv_beta_by_fold[fi] = float(np.clip(np.cov(sq_tr, sh_tr, ddof=0)[0, 1] / vh, 0.0, 1.0)) if vh > 1e-12 else 0.0
        cv_adapt_by_fold[fi] = fit_identity_adaptive_params(sq_tr, sh_tr, pid_tr)

    # Full-fit adaptive params just for inspection/reporting
    full_adapt_params = fit_identity_adaptive_params(nn_all["s_q"], nn_all["s_h"], nn_all["pid"])

    def _apply_cv_transforms(
        s_q: np.ndarray, s_h: np.ndarray, pid: np.ndarray, folds: np.ndarray
    ) -> Dict[str, np.ndarray]:
        diff = s_q - s_h
        opt = np.empty_like(s_q)
        ad_res = np.empty_like(s_q)
        ad_z = np.empty_like(s_q)
        for fi in unique_folds:
            m = folds == fi
            if not np.any(m):
                continue
            opt[m] = s_q[m] - cv_beta_by_fold[fi] * s_h[m]
            r_loc, z_loc = apply_identity_adaptive(s_q[m], s_h[m], pid[m], cv_adapt_by_fold[fi])
            ad_res[m] = r_loc
            ad_z[m] = z_loc
        return {"raw": s_q, "diff": diff, "opt_beta": opt, "adapt_resid": ad_res, "adapt_z": ad_z}

    nn_all_t = _apply_cv_transforms(nn_all["s_q"], nn_all["s_h"], nn_all["pid"], nn_all["folds"])
    nn_cov70_t = _apply_cv_transforms(nn_cov70["s_q"], nn_cov70["s_h"], nn_cov70["pid"], nn_cov70["folds"])

    nn_all_thrs = {
        k: compute_fold_thresholds(v, nn_all["folds"], nn_all["strata"], fpr=0.01)
        for k, v in nn_all_t.items()
    }
    nn_cov70_thrs = {
        k: compute_fold_thresholds(v, nn_cov70["folds"], nn_cov70["strata"], fpr=0.01)
        for k, v in nn_cov70_t.items()
    }

    # =====================================================================
    # PART (4B): Multi-Homolog Family Variance Decomposition (ANOVA / ICC)
    # =====================================================================
    bg_scores_by_comp: Dict[int, List[float]] = defaultdict(list)
    bg_items_by_comp: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
    for i in bg_ids:
        cid = seqs_meta[i]["component_id"]
        sc = model_scores[i]
        bg_scores_by_comp[cid].append(sc)
        bg_items_by_comp[cid].append((i, sc))

    icc_k3 = compute_anova_icc(bg_scores_by_comp, min_k=3)
    icc_k5 = compute_anova_icc(bg_scores_by_comp, min_k=5)

    # Build empirical LOO-MSA negative vector on K>=3 clusters (with fold & stratum)
    loo_neg_scores, loo_neg_folds, loo_neg_strata = [], [], []
    for cid, items in bg_items_by_comp.items():
        if len(items) < 3:
            continue
        k = len(items)
        tot = sum(sc for _, sc in items)
        for idx, sc in items:
            loo_mean = (tot - sc) / float(k - 1)
            loo_neg_scores.append(sc - loo_mean)
            loo_neg_folds.append(seqs_meta[idx]["fold"])
            loo_neg_strata.append(seqs_meta[idx]["nat_stratum"])
    loo_neg_scores_arr = np.asarray(loo_neg_scores, dtype=np.float64)
    loo_neg_folds_arr = np.asarray(loo_neg_folds, dtype=np.int64)
    loo_neg_strata_arr = np.asarray(loo_neg_strata, dtype=object)
    loo_thr = compute_fold_thresholds(loo_neg_scores_arr, loo_neg_folds_arr, loo_neg_strata_arr, fpr=0.01)

    # Also build family-mean map for K>=2 bg_nat clusters (to test empirical multi-homolog MSA subtraction on syn!)
    comp_bg_mean_k2 = {cid: float(np.mean(vals)) for cid, vals in bg_scores_by_comp.items() if len(vals) >= 2}
    comp_bg_k = {cid: len(vals) for cid, vals in bg_scores_by_comp.items()}

    # =====================================================================
    # PART (4C) & (5): Per-Cell Overall, Retrieval Ceilings, & Identity Bins
    # =====================================================================
    per_cell_results: Dict[str, Any] = {}
    for cell in FOCUS_CELLS:
        # All synthetics in this cell (including unpaired!)
        all_cell_ids = sorted(i for i, m in seqs_meta.items() if m["cell"] == cell and i in model_scores)
        all_cell_sc = np.array([model_scores[i] for i in all_cell_ids], dtype=np.float64)
        all_cell_f = np.array([seqs_meta[i]["fold"] for i in all_cell_ids], dtype=np.int64)
        overall_full = eval_pos_vs_neg(all_cell_sc, all_cell_f, bg_scores, bg_folds, bg_strata, full_thr)

        unpaired_ids = [i for i in all_cell_ids if i not in mp_syn_set[cell]]
        unp_eval = eval_pos_vs_neg(
            np.array([model_scores[i] for i in unpaired_ids], dtype=np.float64),
            np.array([seqs_meta[i]["fold"] for i in unpaired_ids], dtype=np.int64),
            bg_scores, bg_folds, bg_strata, full_thr,
        )

        # All matched pairs (bg_nat + mf_train_only) for unbiased global identity curves
        cell_mps = mp_by_cell[cell]
        bg_mps = [p for p in cell_mps if p["nat_role"] == "bg_nat" and p["nat_v4_idx"] in model_scores]

        # Arrays for bg_nat-paired subset (where both syn and template have OOF scores)
        bg_s_syn = np.array([model_scores[p["syn_v4_idx"]] for p in bg_mps], dtype=np.float64)
        bg_s_nat = np.array([model_scores[p["nat_v4_idx"]] for p in bg_mps], dtype=np.float64)
        bg_pid = np.array([mp_aln[(p["syn_v4_idx"], p["nat_v4_idx"])]["pid_global"] for p in bg_mps], dtype=np.float64)
        bg_f = np.array([p["fold"] for p in bg_mps], dtype=np.int64)
        bg_comp = np.array([p["component_id"] for p in bg_mps], dtype=np.int64)

        syn_t = _apply_cv_transforms(bg_s_syn, bg_s_nat, bg_pid, bg_f)

        # Evaluate raw & family-normalized regimes on bg_nat-paired subset
        regimes: Dict[str, Any] = {}
        regimes["raw_vs_full_bg"] = eval_pos_vs_neg(bg_s_syn, bg_f, bg_scores, bg_folds, bg_strata, full_thr)
        regimes["raw_vs_nn_sib_pool"] = eval_pos_vs_neg(
            syn_t["raw"], bg_f, nn_all_t["raw"], nn_all["folds"], nn_all["strata"], nn_all_thrs["raw"]
        )
        regimes["diff_beta1_vs_nn_all"] = eval_pos_vs_neg(
            syn_t["diff"], bg_f, nn_all_t["diff"], nn_all["folds"], nn_all["strata"], nn_all_thrs["diff"]
        )
        regimes["opt_beta_vs_nn_all"] = eval_pos_vs_neg(
            syn_t["opt_beta"], bg_f, nn_all_t["opt_beta"], nn_all["folds"], nn_all["strata"], nn_all_thrs["opt_beta"]
        )
        regimes["adapt_z_vs_nn_all"] = eval_pos_vs_neg(
            syn_t["adapt_z"], bg_f, nn_all_t["adapt_z"], nn_all["folds"], nn_all["strata"], nn_all_thrs["adapt_z"]
        )
        regimes["diff_beta1_vs_nn_cov70"] = eval_pos_vs_neg(
            syn_t["diff"], bg_f, nn_cov70_t["diff"], nn_cov70["folds"], nn_cov70["strata"], nn_cov70_thrs["diff"]
        )
        regimes["opt_beta_vs_nn_cov70"] = eval_pos_vs_neg(
            syn_t["opt_beta"], bg_f, nn_cov70_t["opt_beta"], nn_cov70["folds"], nn_cov70["strata"], nn_cov70_thrs["opt_beta"]
        )
        regimes["adapt_z_vs_nn_cov70"] = eval_pos_vs_neg(
            syn_t["adapt_z"], bg_f, nn_cov70_t["adapt_z"], nn_cov70["folds"], nn_cov70["strata"], nn_cov70_thrs["adapt_z"]
        )

        # Pairwise summary on bg_nat-paired subset
        delta = bg_s_syn - bg_s_nat
        pair_acc = float(np.mean(delta > 0))
        pair_ci = cluster_bootstrap_ci((delta > 0).astype(np.float64), bg_comp) if run_bootstrap else (float("nan"), float("nan"))
        r_sn = float(np.corrcoef(bg_s_syn, bg_s_nat)[0, 1]) if len(bg_s_syn) >= 3 else float("nan")

        # Empirical multi-homolog MSA (on synthetics whose component has >=2 bg_nat!)
        msa_syn_res, msa_syn_f, msa_raw_syn = [], [], []
        for idx in all_cell_ids:
            cid = seqs_meta[idx]["component_id"]
            if cid in comp_bg_mean_k2:
                msa_syn_res.append(model_scores[idx] - comp_bg_mean_k2[cid])
                msa_raw_syn.append(model_scores[idx])
                msa_syn_f.append(seqs_meta[idx]["fold"])
        if len(msa_syn_res) >= 20:
            msa_arr = np.asarray(msa_syn_res, dtype=np.float64)
            msa_f_arr = np.asarray(msa_syn_f, dtype=np.int64)
            msa_eval = eval_pos_vs_neg(msa_arr, msa_f_arr, loo_neg_scores_arr, loo_neg_folds_arr, loo_neg_strata_arr, loo_thr)
            msa_raw_eval = eval_pos_vs_neg(
                np.asarray(msa_raw_syn, dtype=np.float64), msa_f_arr, bg_scores, bg_folds, bg_strata, full_thr
            )
            regimes["empirical_msa_k2plus_vs_loo_k3"] = {
                **msa_eval,
                "raw_subset_auroc_bal": msa_raw_eval["auroc_bal"],
                "raw_subset_tpr1_bal": msa_raw_eval["tpr1_bal"],
                "mean_k_bg_nat": float(np.mean([comp_bg_k[seqs_meta[i]["component_id"]] for i in all_cell_ids if seqs_meta[i]["component_id"] in comp_bg_mean_k2])),
            }

        # Matched-Identity Homolog Subtraction Ceiling:
        # Compare delta = s(syn) - s(template) against natural-natural homolog
        # pairs (s_nat1 - s_nat2) AT THE SAME SEQUENCE-IDENTITY BIN (fixing the
        # 91%-<30%-ID mismatch of 30%-clustered bg_nat). Reports both:
        #   - empirical p99(nat1 - nat2) within each NAT_ID_BINS stratum
        #   - conservative heavy-tail threshold (2.65 * SD_nn(bin), matching
        #     empirical p99/SD ~= 2.65-2.80 across large bins, guarding small n>=65%)
        #   - Gaussian-equivalent 2.326 * SD_nn(bin)
        nn_diff_all = nn_all["s_q"] - nn_all["s_h"]
        matched_id_bins_list = []
        tot_hits_emp = 0
        tot_hits_ht265 = 0
        tot_hits_gauss = 0
        tot_hits_raw_bg = 0
        tot_n_mid = 0
        weighted_auc_num = 0.0
        for nb_label, n_lo, n_hi in NAT_ID_BINS:
            m_nn = (nn_all["pid"] >= n_lo) & (nn_all["pid"] < n_hi)
            m_sy = (bg_pid >= n_lo) & (bg_pid < n_hi)
            n_sy = int(np.sum(m_sy))
            n_nn = int(np.sum(m_nn))
            if n_sy == 0 or n_nn < 5:
                continue
            d_nn = nn_diff_all[m_nn]
            d_sy = delta[m_sy]
            sd_nn = float(np.std(d_nn))
            p99_nn = float(np.percentile(d_nn, 99))
            thr_ht265 = 2.65 * sd_nn
            thr_gauss = 2.326347874 * sd_nn
            auc_bin = float(roc_auc_score(np.r_[np.ones(n_sy), np.zeros(n_nn)], np.r_[d_sy, d_nn]))
            h_emp = int(np.sum(d_sy > p99_nn))
            h_ht = int(np.sum(d_sy > thr_ht265))
            h_ga = int(np.sum(d_sy > thr_gauss))
            raw_bin_ev = eval_pos_vs_neg(bg_s_syn[m_sy], bg_f[m_sy], bg_scores, bg_folds, bg_strata, full_thr)
            h_raw = int(round(raw_bin_ev["tpr1_bal"] * n_sy))
            tot_hits_emp += h_emp
            tot_hits_ht265 += h_ht
            tot_hits_gauss += h_ga
            tot_hits_raw_bg += h_raw
            tot_n_mid += n_sy
            weighted_auc_num += auc_bin * n_sy
            matched_id_bins_list.append({
                "bin": nb_label,
                "n_syn": n_sy,
                "n_nat_nat": n_nn,
                "mean_delta_syn": float(np.mean(d_sy)),
                "sd_delta_syn": float(np.std(d_sy)),
                "sd_nat_nat": sd_nn,
                "snr_d_over_sd_nn": float(np.mean(d_sy)) / max(sd_nn, 1e-6),
                "p99_nat_nat": p99_nn,
                "thr_ht265": thr_ht265,
                "raw_auroc_bal": raw_bin_ev["auroc_bal"],
                "raw_tpr1_bal": raw_bin_ev["tpr1_bal"],
                "matched_id_auroc": auc_bin,
                "matched_id_tpr1_emp": h_emp / float(n_sy),
                "matched_id_tpr1_ht265": h_ht / float(n_sy),
                "matched_id_tpr1_gauss": h_ga / float(n_sy),
            })

        if tot_n_mid > 0:
            regimes["matched_id_retrieval_ceiling"] = {
                "n_pos": tot_n_mid,
                "auroc_bal": weighted_auc_num / float(tot_n_mid),
                "pauc2_bal": float("nan"),
                "tpr1_bal": tot_hits_emp / float(tot_n_mid),
                "tpr1_ht265": tot_hits_ht265 / float(tot_n_mid),
                "tpr1_gauss": tot_hits_gauss / float(tot_n_mid),
                "tpr1_dm": float("nan"),
                "tpr5_bal_pooled": float("nan"),
                "raw_tpr1_bal_same_n": tot_hits_raw_bg / float(tot_n_mid),
                "by_bin": matched_id_bins_list,
            }

        # Non-oracle realistic DB retrieval (for homolog cells)
        realistic_retr = None
        if cell in HOMOLOG_CELLS:
            hit_s, hit_h, hit_pid, hit_f = [], [], [], []
            exact_template_hits = 0
            same_comp_hits = 0
            n_with_bg_template = 0
            for idx in all_cell_ids:
                mp = mp_by_syn.get(idx)
                has_bg_tpl = mp is not None and mp["nat_role"] == "bg_nat"
                if has_bg_tpl:
                    n_with_bg_template += 1
                h = syn_retr.get(idx)
                if h is not None and h["target_v4_idx"] in model_scores:
                    t = h["target_v4_idx"]
                    hit_s.append(model_scores[idx])
                    hit_h.append(model_scores[t])
                    hit_pid.append(h["pid_global"])
                    hit_f.append(seqs_meta[idx]["fold"])
                    if has_bg_tpl and t == mp["nat_v4_idx"]:
                        exact_template_hits += 1
                    if seqs_meta[t]["component_id"] == seqs_meta[idx]["component_id"]:
                        same_comp_hits += 1
            if hit_s:
                hs_arr = np.asarray(hit_s, dtype=np.float64)
                hh_arr = np.asarray(hit_h, dtype=np.float64)
                hp_arr = np.asarray(hit_pid, dtype=np.float64)
                hf_arr = np.asarray(hit_f, dtype=np.int64)
                rt = _apply_cv_transforms(hs_arr, hh_arr, hp_arr, hf_arr)
                realistic_retr = {
                    "n_cell": len(all_cell_ids),
                    "n_hit": len(hit_s),
                    "hit_rate": len(hit_s) / max(1, len(all_cell_ids)),
                    "exact_bg_template_recovery_rate": exact_template_hits / max(1, n_with_bg_template),
                    "same_component_hit_rate": same_comp_hits / max(1, len(hit_s)),
                    "hit_pid_global_med": float(np.median(hp_arr)),
                    "r_syn_retrieved": float(np.corrcoef(hs_arr, hh_arr)[0, 1]),
                    "paired_acc_retrieved": float(np.mean(hs_arr > hh_arr)),
                    "raw_hit_subset": eval_pos_vs_neg(hs_arr, hf_arr, bg_scores, bg_folds, bg_strata, full_thr),
                    "diff_beta1_vs_nn_all": eval_pos_vs_neg(rt["diff"], hf_arr, nn_all_t["diff"], nn_all["folds"], nn_all["strata"], nn_all_thrs["diff"]),
                    "opt_beta_vs_nn_all": eval_pos_vs_neg(rt["opt_beta"], hf_arr, nn_all_t["opt_beta"], nn_all["folds"], nn_all["strata"], nn_all_thrs["opt_beta"]),
                    "adapt_z_vs_nn_all": eval_pos_vs_neg(rt["adapt_z"], hf_arr, nn_all_t["adapt_z"], nn_all["folds"], nn_all["strata"], nn_all_thrs["adapt_z"]),
                }

        # =================================================================
        # PART (5): Exact Sequence-Identity Stratification
        # =================================================================
        id_bins_out = []
        for b_label, lo, hi in IDENTITY_BINS:
            # All matched pairs (bg_nat + mf_train_only) in this bin -> unbiased global metrics!
            sub_all = [p for p in cell_mps if lo <= mp_aln[(p["syn_v4_idx"], p["nat_v4_idx"])]["pid_global"] < hi]
            sub_bg_idx = [
                k for k, p in enumerate(bg_mps)
                if lo <= bg_pid[k] < hi
            ]
            if not sub_all:
                id_bins_out.append({"bin": b_label, "n_all": 0, "n_bg": 0})
                continue

            alns = [mp_aln[(p["syn_v4_idx"], p["nat_v4_idx"])] for p in sub_all]
            sc_all = np.array([model_scores[p["syn_v4_idx"]] for p in sub_all], dtype=np.float64)
            f_all = np.array([p["fold"] for p in sub_all], dtype=np.int64)
            ev_all = eval_pos_vs_neg(sc_all, f_all, bg_scores, bg_folds, bg_strata, full_thr)

            bin_entry: Dict[str, Any] = {
                "bin": b_label,
                "n_all": len(sub_all),
                "frac_matched": len(sub_all) / max(1, len(cell_mps)),
                "pid_global_med": float(np.median([a["pid_global"] for a in alns])),
                "pid_local_med": float(np.median([a["pid_local"] for a in alns])),
                "min_cov_med": float(np.median([a["min_cov"] for a in alns])),
                "rel_len_diff_med": float(np.median([a["rel_len_diff"] for a in alns])),
                "global_all": ev_all,
                "n_bg": len(sub_bg_idx),
            }

            if len(sub_bg_idx) >= 5:
                ix = np.asarray(sub_bg_idx, dtype=np.int64)
                s_s = bg_s_syn[ix]
                s_n = bg_s_nat[ix]
                f_b = bg_f[ix]
                c_b = bg_comp[ix]
                d_b = s_s - s_n
                p_acc = float(np.mean(d_b > 0))
                p_ci = cluster_bootstrap_ci((d_b > 0).astype(np.float64), c_b, n_boot=300) if run_bootstrap else (float("nan"), float("nan"))
                bin_entry["bg_paired"] = {
                    "mean_syn": float(np.mean(s_s)),
                    "mean_nat": float(np.mean(s_n)),
                    "mean_delta": float(np.mean(d_b)),
                    "sd_delta": float(np.std(d_b)),
                    "r_syn_nat": float(np.corrcoef(s_s, s_n)[0, 1]) if len(s_s) >= 3 else float("nan"),
                    "paired_acc": p_acc,
                    "paired_acc_ci95": [p_ci[0], p_ci[1]],
                    "raw_vs_full_bg": eval_pos_vs_neg(s_s, f_b, bg_scores, bg_folds, bg_strata, full_thr),
                    "diff_beta1_vs_nn_all": eval_pos_vs_neg(syn_t["diff"][ix], f_b, nn_all_t["diff"], nn_all["folds"], nn_all["strata"], nn_all_thrs["diff"]),
                    "opt_beta_vs_nn_all": eval_pos_vs_neg(syn_t["opt_beta"][ix], f_b, nn_all_t["opt_beta"], nn_all["folds"], nn_all["strata"], nn_all_thrs["opt_beta"]),
                    "adapt_z_vs_nn_all": eval_pos_vs_neg(syn_t["adapt_z"][ix], f_b, nn_all_t["adapt_z"], nn_all["folds"], nn_all["strata"], nn_all_thrs["adapt_z"]),
                }
            id_bins_out.append(bin_entry)

        # Correlation between pid_global and raw score / delta
        all_pids = np.array([mp_aln[(p["syn_v4_idx"], p["nat_v4_idx"])]["pid_global"] for p in cell_mps], dtype=np.float64)
        all_scs = np.array([model_scores[p["syn_v4_idx"]] for p in cell_mps], dtype=np.float64)
        per_cell_results[cell] = {
            "n_total": len(all_cell_ids),
            "n_matched_all": len(cell_mps),
            "n_matched_bg": len(bg_mps),
            "n_unpaired": len(unpaired_ids),
            "pid_global_quantiles": {
                "p10": float(np.percentile(all_pids, 10)),
                "p25": float(np.percentile(all_pids, 25)),
                "p50": float(np.percentile(all_pids, 50)),
                "p75": float(np.percentile(all_pids, 75)),
                "p90": float(np.percentile(all_pids, 90)),
            },
            "r_pid_vs_raw_score": float(np.corrcoef(all_pids, all_scs)[0, 1]),
            "r_pid_vs_delta": float(np.corrcoef(bg_pid, delta)[0, 1]) if len(bg_pid) >= 3 else float("nan"),
            "r_syn_vs_template": r_sn,
            "mean_delta": float(np.mean(delta)),
            "sd_delta": float(np.std(delta)),
            "paired_acc": pair_acc,
            "paired_acc_ci95": [pair_ci[0], pair_ci[1]],
            "overall_full_cell": overall_full,
            "unpaired_subset": unp_eval,
            "regimes": regimes,
            "realistic_retrieval": realistic_retr,
            "identity_bins": id_bins_out,
        }

    # Strip large array from icc dicts before JSON serialization
    icc_k3_clean = {k: v for k, v in icc_k3.items() if k != "loo_residuals"}
    icc_k5_clean = {k: v for k, v in icc_k5.items() if k != "loo_residuals"}

    return {
        "model": model_name,
        "n_bg_nat": len(bg_ids),
        "n_nn_all": int(len(nn_all["q_ids"])),
        "n_nn_cov70": int(len(nn_cov70["q_ids"])),
        "cv_beta_by_fold": {str(k): v for k, v in cv_beta_by_fold.items()},
        "cv_beta_mean": float(np.mean(list(cv_beta_by_fold.values()))),
        "full_adapt_params": full_adapt_params,
        "nat_id_profile": nat_id_profile,
        "anova_icc_k3": icc_k3_clean,
        "anova_icc_k5": icc_k5_clean,
        "per_cell": per_cell_results,
    }


def format_report(summary: Dict[str, Any], primary_model: str) -> str:
    """Format a clean, readable human report covering (4) and (5)."""
    lines: List[str] = []
    P = lines.append
    res = summary["models"][primary_model]
    model_names = list(summary["models"].keys())

    P("=" * 124)
    P(f"HOMOLOG-CONDITIONED DETECTION CEILING (4) & EXACT SEQUENCE-IDENTITY STRATIFICATION (5) — v4.4")
    P(f"Primary model: {primary_model} | All models analyzed: {', '.join(model_names)}")
    P("=" * 124)

    # Section 1: Natural-Natural Homolog Baseline & Multi-Homolog ICC
    P("\n1. NATURAL-NATURAL HOMOLOG SCORE CORRELATION & FAMILY VARIANCE DECOMPOSITION (bg_nat)")
    P(f"   bg_nat OOF: n={res['n_bg_nat']} | with non-identical homolog in same component: n={res['n_nn_all']} (cov>=0.70: n={res['n_nn_cov70']})")
    P(f"   5-fold CV optimal shrinkage beta* = {res['cv_beta_mean']:.3f} (per-fold: " +
      ", ".join(f"f{k}={v:.3f}" for k, v in res["cv_beta_by_fold"].items()) + ")")
    P(f"   {'Nat-Nat Global ID':18s} | {'n':>5s} | {'med_ID':>6s} | {'r(s1,s2)':>8s} | {'beta*':>6s} | {'SD(s)':>6s} | {'SD(s1-s2)':>9s} | {'SD(opt)':>7s} | {'p99(s)':>7s} | {'p99(s1-s2)':>10s}")
    P("   " + "-" * 108)
    for row in res["nat_id_profile"]:
        P(
            f"   {row['bin']:18s} | {row['n']:5d} | {row['pid_med']*100:5.1f}% | {row['r']:+8.3f} | "
            f"{row['beta_opt']:6.3f} | {row['sd_raw']:6.3f} | {row['sd_diff']:9.3f} | {row['sd_opt']:7.3f} | "
            f"{row['p99_raw']:+7.3f} | {row['p99_diff']:+10.3f}"
        )

    for tag, icc in (("K >= 3 clusters", res["anova_icc_k3"]), ("K >= 5 clusters", res["anova_icc_k5"])):
        P(
            f"   ANOVA ({tag}): {icc['n_clusters']} families ({icc['n_seqs']} bg_nat) | "
            f"ICC = {icc['icc']:.3f} (SD_total={icc['sd_total']:.3f} -> SD_within={icc['sd_within']:.3f}, "
            f"SNR gain vs raw={icc['snr_gain_inf_msa_vs_raw']:.2f}x) | "
            f"LOO residual SD={icc['loo_sd']:.3f}, p99={icc['loo_p99']:+.3f} (vs raw p99={icc['raw_p99']:+.3f})"
        )

    # Section 2: Part (4) Family-Normalized & Retrieval Ceiling Comparison
    P("\n2. PART (4): RETRIEVAL / FAMILY-NORMALIZED DETECTION CEILING (bg_nat-paired OOF)")
    P(f"   {'Cell':20s} | {'Regime':30s} | {'n':>5s} | {'AUROC(b)':>8s} | {'pAUC2(b)':>8s} | {'TPR@1(b)':>8s} | {'TPR@1(DM)':>9s} | {'TPR@5(b)':>8s}")
    P("   " + "-" * 116)
    regime_labels = [
        ("raw_vs_full_bg", "0. Raw s(x) vs full bg_nat"),
        ("raw_vs_nn_sib_pool", "0b. Raw s(x) vs nn-sib pool"),
        ("diff_beta1_vs_nn_all", "1. Pure diff s-h (b=1, nn_all)"),
        ("opt_beta_vs_nn_all", "2. Opt shrinkage (b*, nn_all)"),
        ("adapt_z_vs_nn_all", "3. ID-adaptive Z (CV, nn_all)"),
        ("adapt_z_vs_nn_cov70", "3b. ID-adaptive Z (cov>=0.70)"),
        ("empirical_msa_k2plus_vs_loo_k3", "4. Empirical MSA (K>=2 vs LOO)"),
        ("matched_id_retrieval_ceiling", "5. Matched-ID retrieval ceil."),
    ]
    for cell in ("poet2_homolog", "dayhoff_3b_homolog", "protmamba_qlfix", "poet2_struct", "ProteinMPNN"):
        cr = res["per_cell"][cell]
        for rk, rlabel in regime_labels:
            if rk not in cr["regimes"]:
                continue
            m = cr["regimes"][rk]
            pauc_s = f"{m['pauc2_bal']:8.4f}" if not math.isnan(m["pauc2_bal"]) else "       -"
            dm_s = f"{m['tpr1_dm']*100:8.1f}%" if not math.isnan(m["tpr1_dm"]) else "        -"
            tp5_s = f"{m['tpr5_bal_pooled']*100:7.1f}%" if not math.isnan(m["tpr5_bal_pooled"]) else "       -"
            extra = ""
            if rk == "empirical_msa_k2plus_vs_loo_k3":
                extra = f"  [raw_sub AUC={m['raw_subset_auroc_bal']:.3f}, TPR1={m['raw_subset_tpr1_bal']*100:.1f}%, k={m['mean_k_bg_nat']:.1f}]"
            elif rk == "matched_id_retrieval_ceiling":
                extra = f"  [2.65*SD={m['tpr1_ht265']*100:.1f}%, gauss={m['tpr1_gauss']*100:.1f}%]"
            P(
                f"   {cell:20s} | {rlabel:30s} | {m['n_pos']:5d} | {m['auroc_bal']:8.4f} | "
                f"{pauc_s} | {m['tpr1_bal']*100:7.1f}% | {dm_s} | {tp5_s}{extra}"
            )
        if cr["realistic_retrieval"] is not None:
            rr = cr["realistic_retrieval"]
            m_opt = rr["opt_beta_vs_nn_all"]
            m_az = rr["adapt_z_vs_nn_all"]
            P(
                f"   {cell:20s} | {'R1. Realistic MMseqs opt-b*':30s} | {m_opt['n_pos']:5d} | {m_opt['auroc_bal']:8.4f} | "
                f"{m_opt['pauc2_bal']:8.4f} | {m_opt['tpr1_bal']*100:7.1f}% | {m_opt['tpr1_dm']*100:8.1f}% | {m_opt['tpr5_bal_pooled']*100:7.1f}%"
                f"  [hit={rr['hit_rate']*100:.1f}%, tpl_rec={rr['exact_bg_template_recovery_rate']*100:.1f}%]"
            )
            P(
                f"   {cell:20s} | {'R2. Realistic MMseqs ID-Z':30s} | {m_az['n_pos']:5d} | {m_az['auroc_bal']:8.4f} | "
                f"{m_az['pauc2_bal']:8.4f} | {m_az['tpr1_bal']*100:7.1f}% | {m_az['tpr1_dm']*100:8.1f}% | {m_az['tpr5_bal_pooled']*100:7.1f}%"
            )
        P("   " + "-" * 116)

    # Section 2b: Matched-Identity SNR & Retrieval Ceiling by Identity Bin
    P("\n2b. MATCHED-IDENTITY SIGNAL-TO-NOISE & RETRIEVAL CEILING (syn-template vs nat-nat IN THE SAME ID BIN)")
    P(f"   {'Cell':20s} | {'ID Bin':8s} | {'n_syn':>5s} | {'n_nn':>5s} | {'dLogit':>6s} | {'SD_nn':>5s} | {'d/SD_nn':>7s} | {'Raw TPR1':>8s} | {'MID TPR1(emp)':>13s} | {'MID TPR1(2.65s)':>15s} | {'MID AUC':>7s}")
    P("   " + "-" * 124)
    for cell in HOMOLOG_CELLS:
        mid = res["per_cell"][cell]["regimes"].get("matched_id_retrieval_ceiling", {})
        for row in mid.get("by_bin", []):
            P(
                f"   {cell:20s} | {row['bin']:8s} | {row['n_syn']:5d} | {row['n_nat_nat']:5d} | "
                f"{row['mean_delta_syn']:+6.2f} | {row['sd_nat_nat']:5.2f} | {row['snr_d_over_sd_nn']:+7.2f} | "
                f"{row['raw_tpr1_bal']*100:7.1f}% | {row['matched_id_tpr1_emp']*100:12.1f}% | "
                f"{row['matched_id_tpr1_ht265']*100:14.1f}% | {row['matched_id_auroc']:7.3f}"
            )
        P("   " + "-" * 124)

    # Section 3: Part (5) Exact Sequence-Identity Stratification
    P("\n3. PART (5): EXACT SEQUENCE-IDENTITY STRATIFICATION (pid_global = nident / max(qlen, tlen))")
    for cell in ("poet2_homolog", "dayhoff_3b_homolog", "protmamba_qlfix", "poet2_struct", "ProteinMPNN"):
        cr = res["per_cell"][cell]
        q = cr["pid_global_quantiles"]
        P(
            f"\n   >>> {cell} (total={cr['n_total']}, matched_all={cr['n_matched_all']}, bg_paired={cr['n_matched_bg']}, unpaired={cr['n_unpaired']}) | "
            f"pid_global p10/p50/p90 = {q['p10']*100:.1f}% / {q['p50']*100:.1f}% / {q['p90']*100:.1f}% | "
            f"r(pid, raw)={cr['r_pid_vs_raw_score']:+.3f}, r(pid, delta)={cr['r_pid_vs_delta']:+.3f}"
        )
        P(
            f"   {'ID Bin':8s} | {'n_all':>5s} | {'%cell':>5s} | {'locID':>5s} | {'cov':>5s} | "
            f"{'AUROC':>6s} | {'TPR1%':>6s} | {'vsDM':>6s} | "
            f"{'n_bg':>4s} | {'PairAcc (95% CI)':>19s} | {'dLogit':>6s} | {'r(s,t)':>6s} | "
            f"{'Opt-b TPR1':>10s} | {'ID-Z TPR1':>9s} | {'ID-Z AUC':>8s}"
        )
        P("   " + "-" * 136)
        for b in cr["identity_bins"]:
            if b["n_all"] == 0:
                continue
            ga = b["global_all"]
            bp = b.get("bg_paired")
            if bp:
                ci = bp["paired_acc_ci95"]
                ci_s = f"{bp['paired_acc']*100:5.1f}% [{ci[0]*100:4.1f}-{ci[1]*100:4.1f}]"
                d_s = f"{bp['mean_delta']:+6.2f}"
                r_s = f"{bp['r_syn_nat']:+6.3f}"
                ob_tp = f"{bp['opt_beta_vs_nn_all']['tpr1_bal']*100:9.1f}%"
                az_tp = f"{bp['adapt_z_vs_nn_all']['tpr1_bal']*100:8.1f}%"
                az_au = f"{bp['adapt_z_vs_nn_all']['auroc_bal']:8.4f}"
            else:
                ci_s, d_s, r_s, ob_tp, az_tp, az_au = "        n/a        ", "   n/a", "   n/a", "       n/a", "      n/a", "     n/a"
            P(
                f"   {b['bin']:8s} | {b['n_all']:5d} | {b['frac_matched']*100:4.1f}% | {b['pid_local_med']*100:4.1f}% | {b['min_cov_med']*100:4.0f}% | "
                f"{ga['auroc_bal']:6.3f} | {ga['tpr1_bal']*100:5.1f}% | {ga['tpr1_dm']*100:5.1f}% | "
                f"{b['n_bg']:4d} | {ci_s:>19s} | {d_s} | {r_s} | {ob_tp} | {az_tp} | {az_au}"
            )
        unp = cr["unpaired_subset"]
        if unp["n_pos"] > 0:
            P(
                f"   {'unpaired':8s} | {unp['n_pos']:5d} | {unp['n_pos']/max(1,cr['n_total'])*100:4.1f}% | {'-':>5s} | {'-':>5s} | "
                f"{unp['auroc_bal']:6.3f} | {unp['tpr1_bal']*100:5.1f}% | {unp['tpr1_dm']*100:5.1f}% | "
                f"{'-':>4s} | {'-':>19s} | {'-':>6s} | {'-':>6s} | {'-':>10s} | {'-':>9s} | {'-':>8s}"
            )

    # Section 4: Cross-Model Comparison Across All OOF Models
    P("\n4. CROSS-MODEL COMPARISON ON HOMOLOG CELLS (Raw vs Opt-Beta vs ID-Adaptive Z vs Matched-ID Ceiling)")
    P(f"   {'Cell':20s} | {'Model':20s} | {'Raw AUC':>7s} | {'Raw TPR1':>8s} | {'PairAcc':>7s} | {'Opt-b AUC':>9s} | {'ID-Z TPR1':>9s} | {'MatchID(emp)':>12s} | {'MatchID(2.65s)':>14s}")
    P("   " + "-" * 130)
    for cell in HOMOLOG_CELLS:
        for mname in model_names:
            cr = summary["models"][mname]["per_cell"][cell]
            r_raw = cr["regimes"]["raw_vs_full_bg"]
            r_opt = cr["regimes"]["opt_beta_vs_nn_all"]
            r_az = cr["regimes"]["adapt_z_vs_nn_all"]
            r_mid = cr["regimes"].get("matched_id_retrieval_ceiling", {})
            mid_emp = f"{r_mid['tpr1_bal']*100:11.1f}%" if "tpr1_bal" in r_mid else "         n/a"
            mid_ht = f"{r_mid['tpr1_ht265']*100:13.1f}%" if "tpr1_ht265" in r_mid else "           n/a"
            P(
                f"   {cell:20s} | {mname:20s} | {r_raw['auroc_bal']:7.4f} | {r_raw['tpr1_bal']*100:7.1f}% | "
                f"{cr['paired_acc']*100:6.1f}% | {r_opt['auroc_bal']:9.4f} | "
                f"{r_az['tpr1_bal']*100:8.1f}% | {mid_emp} | {mid_ht}"
            )
        P("   " + "-" * 130)

    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze v4.4 homolog detection ceiling (4) and exact sequence-identity stratification (5).")
    ap.add_argument("--v4-split-dir", type=Path, default=ROUND2_DIR / "v4_split")
    ap.add_argument("--oof", type=Path, default=ROUND2_DIR / "esm2_v44_sweep" / "oof_predictions_esm2_v44.tsv")
    ap.add_argument("--out-dir", type=Path, default=ROUND2_DIR / "homolog_ceiling_v44")
    ap.add_argument("--primary-model", type=str, default="head188_d256_ens3")
    ap.add_argument("--reuse-alignments", action="store_true", help="Reuse cached MMseqs alignment TSVs in out-dir.")
    ap.add_argument("--no-bootstrap", action="store_true", help="Skip cluster-bootstrap CIs for speed.")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    seqs_meta, matched_pairs, mp_aln, nn_best_all, nn_best_cov70, syn_retr = load_or_compute_alignments(
        args.v4_split_dir, args.out_dir, reuse=args.reuse_alignments
    )
    model_cols, oof_scores = load_oof_predictions(args.oof)
    if args.primary_model not in model_cols:
        raise ValueError(f"Primary model {args.primary_model!r} not in OOF columns {model_cols}")

    models_out: Dict[str, Any] = {}
    for m in model_cols:
        # Run full bootstrap on primary model + pangram_lp_ens3 + any lora models
        do_boot = (not args.no_bootstrap) and (m == args.primary_model or m == "pangram_lp_ens3" or "lora" in m)
        print(f"[analyze] Running (4)+(5) for model={m} (n_oof={len(oof_scores[m])}, bootstrap={do_boot})...")
        models_out[m] = analyze_model(
            m, oof_scores[m], seqs_meta, matched_pairs, mp_aln, nn_best_all, nn_best_cov70, syn_retr, run_bootstrap=do_boot
        )

    summary = {
        "provenance": {
            "v4_split_dir": str(args.v4_split_dir),
            "oof_path": str(args.oof),
            "primary_model": args.primary_model,
            "models_analyzed": model_cols,
            "runtime_sec": round(time.time() - t0, 2),
        },
        "models": models_out,
    }

    json_path = args.out_dir / "homolog_ceiling_summary.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    report = format_report(summary, args.primary_model)
    report_path = args.out_dir / "homolog_ceiling_report.txt"
    with open(report_path, "w") as f:
        f.write(report)

    print(report)
    print(f"[done] Wrote {report_path} and {json_path} in {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
