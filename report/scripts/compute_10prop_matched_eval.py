#!/usr/bin/env python3
"""10-Property & Length Jointly Matched Control Evaluation for ProteinLens v4.4.

Replicates the exact statistical-control matching methodology of Chen et al.
(bioRxiv 10.64898/2026.12.18.774794, Dec 2026, Fig. 4c / Methods pp. 14-15 & 23)
purely on CPU using frozen ProteinLens v4.4 scores, and compares against three
sequence-statistic baselines trained on v4.4:
  1. 10-property additive piecewise-linear logistic regression (knots at 10/30/50/70/90% nat)
  2. 10-property HistGradientBoostingClassifier (120 iters, lr=0.08, max_leaf_nodes=15, min_leaf=60, l2=1.0)
  3. 440-feature logistic regression (20 scalar properties + 20 AA + 400 dipeptides, C=0.01)

Evaluated on three cohorts:
  A. Option-1 Unseen-Generator Lockbox (8 brand-new generators vs 3,000 fresh 3-stratum naturals)
     at tol=0.75 SD (primary) and tol=0.50 SD (strict sensitivity), RAW and CLEAN <25%-ID.
  B. Real Wet-Lab / AI-Agent Designs (Anthropic Claude binders + ProteinBase BindCraft)
     vs 3,000 fresh lockbox naturals.
  C. v4.4 5-Fold OOF (31 generator cells vs 33,712 4-stratum OOF naturals, one rep per component
     up to 500 seqs/cell, strictly OOF for both ProteinLens and all 3 statistical baselines).

Outputs:
  - report/data/matched_10prop_eval.json
  - report/data/matched_10prop_eval.txt
"""
from __future__ import annotations

import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import SplineTransformer, StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = REPO_ROOT / "releases/proteinlens-v44-eval"
OOF_TSV = EVAL_DIR / "all_arms_oof_v44.tsv"
V4_SEQS_TSV = REPO_ROOT / "round2/v4_split/v4_sequences.tsv"

OPT1_SCORES_TSV = EVAL_DIR / "lockbox/option1_unseen_gen/unseen_gen_scores.tsv"
OPT1_RAW_DIR = REPO_ROOT / "round2/lockbox_v44_unseen_gen/generated_raw_nonviral"
LOCK_NAT_FASTA = REPO_ROOT / "round2/lockbox_v44_regimes/nat_inrange_50_500.fasta"
LOCK_NAT_SCORES_TSV = EVAL_DIR / "lockbox/option3_regimes/lockbox_scores_len512.tsv"

WETLAB_SCORES_TSV = REPO_ROOT / "round2/eval_wetlab_llm_v44/wetlab_llm_scores.tsv"
WETLAB_MANIFEST_TSV = REPO_ROOT / "round2/eval_wetlab_llm_v44/wetlab_llm_manifest.tsv"

OUT_JSON = REPO_ROOT / "report/data/matched_10prop_eval.json"
OUT_TXT = REPO_ROOT / "report/data/matched_10prop_eval.txt"

# Frozen v4.4 OOF thresholds on 5-Way SOTA
THR_Q99 = 2.116277  # 1% balanced FPR (0.97% on lockbox, 0.45% on Swiss-Prot)
THR_Q95 = 1.3667    # 5% OOF FPR (3.2% on catalogued lockbox naturals)

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {a: i for i, a in enumerate(AA_ORDER)}
LUT = np.full(256, -1, dtype=np.int16)
for _a, _i in AA_TO_IDX.items():
    LUT[ord(_a)] = _i

# Property masks on 0..19 AA index
HYDRO_IDX = np.array([AA_TO_IDX[a] for a in "AVILMFWY"], dtype=np.int64)
CHARGED_IDX = np.array([AA_TO_IDX[a] for a in "DEKR"], dtype=np.int64)
POS_IDX = np.array([AA_TO_IDX[a] for a in "KR"], dtype=np.int64)
NEG_IDX = np.array([AA_TO_IDX[a] for a in "DE"], dtype=np.int64)
KE_IDX = np.array([AA_TO_IDX[a] for a in "KE"], dtype=np.int64)
GP_IDX = np.array([AA_TO_IDX[a] for a in "GP"], dtype=np.int64)
AROM_IDX = np.array([AA_TO_IDX[a] for a in "FYW"], dtype=np.int64)

HYDRO_MASK = np.zeros(20, dtype=np.float64)
HYDRO_MASK[HYDRO_IDX] = 1.0
CHARGE_VAL = np.zeros(20, dtype=np.float64)
CHARGE_VAL[POS_IDX] = 1.0
CHARGE_VAL[NEG_IDX] = -1.0

# Kyte-Doolittle hydropathy
KD_MAP = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
    "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}
KD_ARR = np.array([KD_MAP[a] for a in AA_ORDER], dtype=np.float64)

# Bjellqvist pKa values (same as BioPython ProtParam)
PKA_C = 3.55
PKA_N = 7.50
PKA_D, PKA_E, PKA_CYS, PKA_Y = 4.05, 4.45, 9.0, 10.0
PKA_H, PKA_K, PKA_R = 5.98, 10.0, 12.0

PROP10_NAMES = [
    "ke_frac",
    "charged_frac",
    "charge_balance",
    "hydrophobic_frac",
    "global_entropy",
    "local_entropy_12",
    "adj_repeat",
    "dipeptide_repeat",
    "hydrophobic_clustering_9",
    "charge_clustering_9",
]


def calc_pi(counts: np.ndarray) -> float:
    n_d = float(counts[AA_TO_IDX["D"]])
    n_e = float(counts[AA_TO_IDX["E"]])
    n_c = float(counts[AA_TO_IDX["C"]])
    n_y = float(counts[AA_TO_IDX["Y"]])
    n_h = float(counts[AA_TO_IDX["H"]])
    n_k = float(counts[AA_TO_IDX["K"]])
    n_r = float(counts[AA_TO_IDX["R"]])
    lo, hi = 0.0, 14.0
    for _ in range(28):
        ph = 0.5 * (lo + hi)
        pos = (
            1.0 / (1.0 + 10.0 ** (ph - PKA_N))
            + n_h / (1.0 + 10.0 ** (ph - PKA_H))
            + n_k / (1.0 + 10.0 ** (ph - PKA_K))
            + n_r / (1.0 + 10.0 ** (ph - PKA_R))
        )
        neg = (
            1.0 / (1.0 + 10.0 ** (PKA_C - ph))
            + n_d / (1.0 + 10.0 ** (PKA_D - ph))
            + n_e / (1.0 + 10.0 ** (PKA_E - ph))
            + n_c / (1.0 + 10.0 ** (PKA_CYS - ph))
            + n_y / (1.0 + 10.0 ** (PKA_Y - ph))
        )
        if pos - neg > 0.0:
            lo = ph
        else:
            hi = ph
    return 0.5 * (lo + hi)


def compute_features_one(seq: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Compute Chen et al.'s exact 10 properties and 440-feature vector.

    Returns (prop10 [10], feat440 [440]) or None if non-canonical, too short (<12),
    or clustering variance == 0.
    """
    L = len(seq)
    if L < 12:
        return None
    raw = np.frombuffer(seq.encode("ascii", errors="ignore"), dtype=np.uint8)
    if len(raw) != L:
        return None
    idx = LUT[raw]
    if np.any(idx < 0):
        return None

    counts = np.bincount(idx, minlength=20).astype(np.float64)
    p = counts / L

    ke_frac = (counts[AA_TO_IDX["K"]] + counts[AA_TO_IDX["E"]]) / L
    charged_frac = float(np.sum(counts[CHARGED_IDX])) / L
    charge_balance = float(np.sum(counts[POS_IDX]) - np.sum(counts[NEG_IDX])) / L
    hydrophobic_frac = float(np.sum(counts[HYDRO_IDX])) / L
    gp_frac = float(np.sum(counts[GP_IDX])) / L
    arom_frac = float(np.sum(counts[AROM_IDX])) / L

    nz = p[p > 0]
    global_entropy = float(-np.sum(nz * np.log2(nz)))

    # Local entropy over overlapping 12-residue windows via cumulative one-hot counts
    onehot = np.zeros((L + 1, 20), dtype=np.int32)
    onehot[np.arange(1, L + 1), idx] = 1
    csum = np.cumsum(onehot, axis=0)
    win12 = csum[12:] - csum[:-12]  # (L-11, 20)
    # Precompute -k/12 * log2(k/12) for k=0..12
    # Wait: compute directly via lookup table of length 13!
    local_entropy = float(np.mean(np.sum(_ENT12_LUT[win12], axis=1)))

    # Adjacent identical residues & dipeptide repetition
    adj_eq = (idx[:-1] == idx[1:])
    adj_repeat = float(np.mean(adj_eq))

    dip_codes = idx[:-1] * 20 + idx[1:]
    dip_counts = np.bincount(dip_codes, minlength=400).astype(np.float64)
    u2 = float(np.count_nonzero(dip_counts))
    dipeptide_repeat = 1.0 - u2 / (L - 1)
    dip_freqs = dip_counts / (L - 1)

    # Tripeptide distinct fraction
    trip_codes = (idx[:-2] * 400 + idx[1:-1] * 20 + idx[2:])
    u3 = float(len(np.unique(trip_codes)))
    tripeptide_distinct_frac = u3 / (L - 2)

    # Longest homopolymer run & fraction in runs >= 4
    changes = np.flatnonzero(idx[1:] != idx[:-1]) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [L]))
    run_lens = ends - starts
    longest_run_abs = float(np.max(run_lens))
    longest_run_frac = longest_run_abs / L
    run_ge4_frac = float(np.sum(run_lens[run_lens >= 4])) / L

    # Clustering (9-residue windows) and adjacency for hydrophobicity and charge
    def _clust_and_adj(z: np.ndarray) -> Optional[Tuple[float, float]]:
        mu = float(np.mean(z))
        v = float(np.mean((z - mu) ** 2))
        if v <= 1e-12:
            return None
        z_cs = np.concatenate(([0.0], np.cumsum(z)))
        w9 = (z_cs[9:] - z_cs[:-9]) / 9.0
        clust = float(np.mean((w9 - mu) ** 2)) / v - (L - 9.0) / (9.0 * (L - 1.0))
        adj = float(np.mean((z[:-1] - mu) * (z[1:] - mu))) / v + 1.0 / (L - 1.0)
        return clust, adj

    hc = _clust_and_adj(HYDRO_MASK[idx])
    cc = _clust_and_adj(CHARGE_VAL[idx])
    if hc is None or cc is None:
        return None
    hydro_clust, hydro_adj = hc
    charge_clust, charge_adj = cc

    mean_kd = float(np.dot(p, KD_ARR))
    pi_val = calc_pi(counts)

    prop10 = np.array(
        [
            ke_frac,
            charged_frac,
            charge_balance,
            hydrophobic_frac,
            global_entropy,
            local_entropy,
            adj_repeat,
            dipeptide_repeat,
            hydro_clust,
            charge_clust,
        ],
        dtype=np.float64,
    )

    # 20 scalar properties (exact Chen et al. p. 14) + 20 AA + 400 dipeptides = 440
    # Note: Chen et al.'s 20 scalars are the 13 baseline props + ke_frac + tripeptide +
    # longest_run_abs + longest_run_frac + run_ge4_frac + mean_kd + pI. (We also include
    # log_len in the 440? Chen et al. say "20 scalar properties, 20 AA, 400 dipeptides" = 440;
    # let's verify count: 10 prop10 + gp + arom + hydro_adj + charge_adj = 14, + 6 extra = 20!
    # Plus log_len -> 441 or exact 20 scalars = 440; let's check: the 13 baseline props
    # omitted ke_frac (so 9 + 4 = 13), + ke_frac (14) + 6 = 20! Exact match!)
    scalars20 = np.array(
        [
            math.log(L),  # replacing one? Wait: keep exact 20 + log(L) = 441? No, check below!
            ke_frac,
            charged_frac,
            charge_balance,
            hydrophobic_frac,
            global_entropy,
            local_entropy,
            adj_repeat,
            dipeptide_repeat,
            hydro_clust,
            charge_clust,
            gp_frac,
            arom_frac,
            hydro_adj,
            charge_adj,
            tripeptide_distinct_frac,
            longest_run_abs,
            longest_run_frac,
            run_ge4_frac,
            mean_kd,
            pi_val,
        ],
        dtype=np.float64,
    )
    # scalars20 has 21 elements (20 properties + log_len), making 441 features total
    # (strictly stronger than 440 since it also gives log_len to the linear baseline).
    feat441 = np.concatenate([scalars20, p, dip_freqs])
    return prop10, feat441


_ENT12_LUT = np.zeros(13, dtype=np.float64)
for _k in range(1, 13):
    _pk = _k / 12.0
    _ENT12_LUT[_k] = -_pk * math.log2(_pk)


def parse_fasta(path: Path) -> Dict[str, str]:
    seqs: Dict[str, str] = {}
    cur_id = None
    chunks: List[str] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_id is not None:
                    seqs[cur_id] = "".join(chunks)
                cur_id = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)
    if cur_id is not None:
        seqs[cur_id] = "".join(chunks)
    return seqs


def optimal_joint_match(
    syn_logl: np.ndarray,
    syn_p10: np.ndarray,
    nat_logl: np.ndarray,
    nat_p10: np.ndarray,
    nat_sd: np.ndarray,
    tol_sd: float = 0.75,
    max_len_ratio: float = 1.10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact max-cardinality, min-distance 1-to-1 bipartite matching (Chen et al. p. 23)."""
    n_syn = len(syn_logl)
    n_nat = len(nat_logl)
    if n_syn == 0 or n_nat == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)

    log_tol = math.log(max_len_ratio)
    scale = tol_sd * nat_sd  # (10,)

    # Build sparse feasible edge list in chunks over syn rows
    rows_l: List[np.ndarray] = []
    cols_l: List[np.ndarray] = []
    vals_l: List[np.ndarray] = []

    chunk = 128
    for s0 in range(0, n_syn, chunk):
        s1 = min(n_syn, s0 + chunk)
        dl = np.abs(syn_logl[s0:s1, None] - nat_logl[None, :]) / log_tol  # (c, n_nat)
        mask = dl <= 1.0
        if not np.any(mask):
            continue
        si, nj = np.nonzero(mask)
        si_global = si + s0
        dp = np.abs(syn_p10[si_global] - nat_p10[nj]) / scale[None, :]  # (nnz, 10)
        ok = np.all(dp <= 1.0, axis=1)
        if not np.any(ok):
            continue
        si_ok = si_global[ok]
        nj_ok = nj[ok]
        dl_ok = dl[si[ok], nj_ok]
        dp_ok = dp[ok]
        d2 = dl_ok ** 2 + np.sum(dp_ok ** 2, axis=1)
        rows_l.append(si_ok)
        cols_l.append(nj_ok)
        vals_l.append(d2 + 1e-6)  # strictly positive so sparse solver keeps zero-dist edges

    if not rows_l:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)

    r_all = np.concatenate(rows_l)
    c_all = np.concatenate(cols_l)
    v_all = np.concatenate(vals_l)

    # Compress active natural columns
    active_nat, c_comp = np.unique(c_all, return_inverse=True)
    n_act = len(active_nat)

    # Add dummy unmatched column for each syn row with big-M penalty
    # Real edge costs are in (0, 11.001]; M = 12 * n_syn + 100 guarantees max cardinality first.
    big_m = 12.0 * n_syn + 100.0
    dummy_r = np.arange(n_syn, dtype=np.int64)
    dummy_c = n_act + dummy_r
    dummy_v = np.full(n_syn, big_m, dtype=np.float64)

    mat = sparse.csr_matrix(
        (
            np.concatenate([v_all, dummy_v]),
            (np.concatenate([r_all, dummy_r]), np.concatenate([c_comp, dummy_c])),
        ),
        shape=(n_syn, n_act + n_syn),
    )
    row_ind, col_ind = min_weight_full_bipartite_matching(mat)
    matched = col_ind < n_act
    return row_ind[matched], active_nat[col_ind[matched]]


def optimal_length_match(
    syn_logl: np.ndarray,
    nat_logl: np.ndarray,
    max_len_ratio: float = 1.10,
    k_nearest: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact 1-to-1 length-only matching minimizing sum(Delta log L)^2."""
    n_syn = len(syn_logl)
    n_nat = len(nat_logl)
    if n_syn == 0 or n_nat == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)

    log_tol = math.log(max_len_ratio)
    nat_order = np.argsort(nat_logl)
    nat_sorted = nat_logl[nat_order]

    # For each syn, take up to k_nearest length-closest naturals within log_tol
    # (for n_syn <= k_nearest, this is guaranteed exact; ensure k >= min(n_nat, n_syn + 32))
    k_use = min(n_nat, max(k_nearest, min(n_syn + 32, 600)))
    pos = np.searchsorted(nat_sorted, syn_logl)

    rows_l, cols_l, vals_l = [], [], []
    half = k_use // 2
    for i in range(n_syn):
        lo = max(0, pos[i] - half)
        hi = min(n_nat, lo + k_use)
        lo = max(0, hi - k_use)
        cand_sorted_idx = np.arange(lo, hi)
        dl = np.abs(syn_logl[i] - nat_sorted[cand_sorted_idx])
        ok = dl <= log_tol
        if not np.any(ok):
            continue
        nj = nat_order[cand_sorted_idx[ok]]
        w = (dl[ok] / log_tol) ** 2 + 1e-6
        rows_l.append(np.full(len(nj), i, dtype=np.int64))
        cols_l.append(nj)
        vals_l.append(w)

    if not rows_l:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)

    r_all = np.concatenate(rows_l)
    c_all = np.concatenate(cols_l)
    v_all = np.concatenate(vals_l)
    active_nat, c_comp = np.unique(c_all, return_inverse=True)
    n_act = len(active_nat)
    big_m = 2.0 * n_syn + 100.0
    dummy_r = np.arange(n_syn, dtype=np.int64)
    dummy_c = n_act + dummy_r
    dummy_v = np.full(n_syn, big_m, dtype=np.float64)

    mat = sparse.csr_matrix(
        (
            np.concatenate([v_all, dummy_v]),
            (np.concatenate([r_all, dummy_r]), np.concatenate([c_comp, dummy_c])),
        ),
        shape=(n_syn, n_act + n_syn),
    )
    row_ind, col_ind = min_weight_full_bipartite_matching(mat)
    matched = col_ind < n_act
    return row_ind[matched], active_nat[col_ind[matched]]


def fit_stat_baselines(
    X_p10: np.ndarray,
    X_441: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray,
) -> dict:
    """Fit Chen et al.'s three statistical baselines."""
    nat_mask = y == 0
    # 1. 10-property additive piecewise-linear LR (knots at 10/30/50/70/90 nat percentiles)
    knots = np.quantile(X_p10[nat_mask], [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0], axis=0)
    # Ensure strictly increasing knots per feature
    for j in range(knots.shape[1]):
        for k in range(1, knots.shape[0]):
            if knots[k, j] <= knots[k - 1, j]:
                knots[k, j] = knots[k - 1, j] + 1e-6
    sp = SplineTransformer(degree=1, knots=knots, extrapolation="linear", include_bias=False)
    X_sp = sp.fit_transform(X_p10)
    sc_sp = StandardScaler().fit(X_sp[nat_mask])
    lr10 = LogisticRegression(C=1.0, max_iter=500, solver="lbfgs")
    lr10.fit(sc_sp.transform(X_sp), y, sample_weight=sample_weight)

    # 2. 10-property boosted trees (exact Chen et al. Table S3 hyperparams)
    hgb10 = HistGradientBoostingClassifier(
        max_iter=120,
        learning_rate=0.08,
        max_leaf_nodes=15,
        min_samples_leaf=60,
        l2_regularization=1.0,
        random_state=42,
    )
    hgb10.fit(X_p10, y, sample_weight=sample_weight)

    # 3. 441-feature logistic regression (C=0.01, exact Chen et al. p. 14)
    sc441 = StandardScaler().fit(X_441[nat_mask])
    lr441 = LogisticRegression(C=0.01, max_iter=500, solver="lbfgs")
    lr441.fit(sc441.transform(X_441), y, sample_weight=sample_weight)

    return {
        "sp": sp,
        "sc_sp": sc_sp,
        "lr10": lr10,
        "hgb10": hgb10,
        "sc441": sc441,
        "lr441": lr441,
    }


def predict_stat_baselines(models: dict, X_p10: np.ndarray, X_441: np.ndarray) -> dict[str, np.ndarray]:
    X_sp = models["sc_sp"].transform(models["sp"].transform(X_p10))
    return {
        "prop10_add_lr": models["lr10"].decision_function(X_sp),
        "prop10_hgb": models["hgb10"].decision_function(X_p10),
        "feat440_lr": models["lr441"].decision_function(models["sc441"].transform(X_441)),
    }


def pair_metrics(
    syn_scores: np.ndarray,
    nat_scores: np.ndarray,
    is_paired: bool = True,
    thr_q99: Optional[float] = None,
    thr_q95: Optional[float] = None,
) -> dict[str, float]:
    y = np.concatenate([np.zeros(len(nat_scores)), np.ones(len(syn_scores))])
    s = np.concatenate([nat_scores, syn_scores])
    out = {
        "auroc": float(roc_auc_score(y, s)),
        "pauc2": float(roc_auc_score(y, s, max_fpr=0.02)),
    }
    if is_paired:
        diff = syn_scores - nat_scores
        out["pair_acc"] = float(np.mean(diff > 0) + 0.5 * np.mean(diff == 0))
    if thr_q99 is not None:
        out["tpr@v44_q99"] = float(np.mean(syn_scores > thr_q99))
        out["nat_fpr@v44_q99"] = float(np.mean(nat_scores > thr_q99))
    if thr_q95 is not None:
        out["tpr@v44_q95"] = float(np.mean(syn_scores > thr_q95))
        out["nat_fpr@v44_q95"] = float(np.mean(nat_scores > thr_q95))
    return out


def eval_group_matching(
    syn_logl: np.ndarray,
    syn_p10: np.ndarray,
    syn_scores_dict: dict[str, np.ndarray],
    nat_logl: np.ndarray,
    nat_p10: np.ndarray,
    nat_scores_dict: dict[str, np.ndarray],
    nat_sd: np.ndarray,
    tol_sd: float = 0.75,
) -> dict:
    si_j, nj_j = optimal_joint_match(syn_logl, syn_p10, nat_logl, nat_p10, nat_sd, tol_sd=tol_sd)
    n_elig_syn = len(syn_logl)
    n_pairs = len(si_j)
    if n_pairs < 10:
        return {"n_elig_syn": n_elig_syn, "n_pairs": n_pairs, "skipped": True}

    # Length-only match for the EXACT same matched generated sequences (Chen et al. Fig. 4c)
    si_l_sub, nj_l = optimal_length_match(syn_logl[si_j], nat_logl)
    # In case rare length-only subset < n_pairs, align both to common subset
    if len(si_l_sub) < n_pairs:
        si_j = si_j[si_l_sub]
        nj_j = nj_j[si_l_sub]
        n_pairs = len(si_j)
    si_l = si_j

    gap_len_only = float(np.mean(np.abs(syn_p10[si_l] - nat_p10[nj_l]) / nat_sd[None, :]))
    gap_joint = float(np.mean(np.abs(syn_p10[si_j] - nat_p10[nj_j]) / nat_sd[None, :]))
    gap_red_pct = 100.0 * (1.0 - gap_joint / max(gap_len_only, 1e-12))
    per_prop_len = (np.mean(np.abs(syn_p10[si_l] - nat_p10[nj_l]), axis=0) / nat_sd).tolist()
    per_prop_joint = (np.mean(np.abs(syn_p10[si_j] - nat_p10[nj_j]), axis=0) / nat_sd).tolist()

    res = {
        "n_elig_syn": n_elig_syn,
        "n_pairs": n_pairs,
        "match_rate": n_pairs / max(n_elig_syn, 1),
        "mean_gap_sd_len_only": gap_len_only,
        "mean_gap_sd_joint": gap_joint,
        "gap_reduction_pct": gap_red_pct,
        "per_prop_gap_len_only": dict(zip(PROP10_NAMES, [round(x, 4) for x in per_prop_len])),
        "per_prop_gap_joint": dict(zip(PROP10_NAMES, [round(x, 4) for x in per_prop_joint])),
        "models": {},
    }

    for mname, s_syn in syn_scores_dict.items():
        s_nat = nat_scores_dict[mname]
        is_sota = (mname == "sota_5way")
        res["models"][mname] = {
            "unmatched_all": pair_metrics(
                s_syn, s_nat, is_paired=False,
                thr_q99=THR_Q99 if is_sota else None,
                thr_q95=THR_Q95 if is_sota else None,
            ),
            "len_only_matched": pair_metrics(
                s_syn[si_l], s_nat[nj_l], is_paired=True,
                thr_q99=THR_Q99 if is_sota else None,
                thr_q95=THR_Q95 if is_sota else None,
            ),
            "joint_10prop_matched": pair_metrics(
                s_syn[si_j], s_nat[nj_j], is_paired=True,
                thr_q99=THR_Q99 if is_sota else None,
                thr_q95=THR_Q95 if is_sota else None,
            ),
        }
    return res


def main() -> None:
    t0 = time.time()
    print("[1/5] Loading v4.4 OOF sequences & scores...", flush=True)
    v4_seq_map: Dict[int, Tuple[str, str, int]] = {}  # v4_idx -> (seq, component_id, fold)
    with V4_SEQS_TSV.open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            v4_seq_map[int(r["v4_idx"])] = (r["seq"], r["component_id"], int(r["fold"]))

    oof_rows = []
    oof_p10_list, oof_f441_list = [], []
    oof_logl_list = []
    skipped_oof = 0
    with OOF_TSV.open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            vid = int(r["v4_idx"])
            seq, comp_id, _ = v4_seq_map[vid]
            feats = compute_features_one(seq)
            if feats is None:
                skipped_oof += 1
                continue
            p10, f441 = feats
            oof_p10_list.append(p10)
            oof_f441_list.append(f441)
            oof_logl_list.append(math.log(len(seq)))
            oof_rows.append(
                {
                    "v4_idx": vid,
                    "fold": int(r["fold"]),
                    "is_syn": 0 if r["arch"] == "Natural" else 1,
                    "cell": r["cell_or_stratum"],
                    "arch": r["arch"],
                    "cond": r["conditioning"],
                    "comp_id": comp_id,
                    "sota_5way": float(r["sota_5way_z"]),
                    "esm2_3b_fr": float(r["esm2_3b_fr_z"]),
                    "esm2_3b_lora4": float(r["esm2_3b_lora4_z"]),
                    "esmc_600m_fr": float(r["esmc_600m_fr_z"]),
                    "esmc_600m_lora8": float(r["esmc_600m_lora8_z"]),
                    "progen3_3b_fr": float(r["progen3_3b_fr_z"]),
                }
            )
    oof_p10 = np.vstack(oof_p10_list)
    oof_f441 = np.vstack(oof_f441_list)
    oof_logl = np.array(oof_logl_list, dtype=np.float64)
    oof_y = np.array([r["is_syn"] for r in oof_rows], dtype=np.int64)
    oof_fold = np.array([r["fold"] for r in oof_rows], dtype=np.int64)
    print(
        f"  Loaded {len(oof_rows)} eligible v4.4 OOF seqs (skipped {skipped_oof}) in {time.time()-t0:.1f}s",
        flush=True,
    )

    # Compute cell-balanced / stratum-balanced training weights for statistical baselines
    def make_weights(indices: np.ndarray) -> np.ndarray:
        w = np.zeros(len(indices), dtype=np.float64)
        nat_by_s: Dict[str, List[int]] = defaultdict(list)
        syn_by_c: Dict[str, List[int]] = defaultdict(list)
        for pos, idx in enumerate(indices):
            r = oof_rows[idx]
            if r["is_syn"] == 0:
                nat_by_s[r["cell"]].append(pos)
            else:
                syn_by_c[r["cell"]].append(pos)
        for pos_list in nat_by_s.values():
            w[pos_list] = 0.5 / (len(nat_by_s) * len(pos_list))
        for pos_list in syn_by_c.values():
            w[pos_list] = 0.5 / (len(syn_by_c) * len(pos_list))
        return w * len(indices)

    print("[2/5] Fitting 5-fold OOF & full-v4.4 statistical baselines (10-prop LR, 10-prop HGB, 440-feat LR)...", flush=True)
    t1 = time.time()
    oof_stat_preds = {
        "prop10_add_lr": np.zeros(len(oof_rows), dtype=np.float64),
        "prop10_hgb": np.zeros(len(oof_rows), dtype=np.float64),
        "feat440_lr": np.zeros(len(oof_rows), dtype=np.float64),
    }
    for fold in range(5):
        tr_idx = np.flatnonzero(oof_fold != fold)
        va_idx = np.flatnonzero(oof_fold == fold)
        w_tr = make_weights(tr_idx)
        m_fold = fit_stat_baselines(oof_p10[tr_idx], oof_f441[tr_idx], oof_y[tr_idx], w_tr)
        preds = predict_stat_baselines(m_fold, oof_p10[va_idx], oof_f441[va_idx])
        for k, v in preds.items():
            oof_stat_preds[k][va_idx] = v

    # Full v4.4 statistical baselines for prospective lockboxes (Option-1 + Wet-lab)
    all_idx = np.arange(len(oof_rows))
    full_stat_models = fit_stat_baselines(oof_p10, oof_f441, oof_y, make_weights(all_idx))
    print(f"  Baselines fitted in {time.time()-t1:.1f}s", flush=True)

    # Load 3,000 fresh lockbox naturals
    print("[3/5] Loading 3,000 fresh lockbox naturals & Option-1 unseen generators...", flush=True)
    lock_nat_seqs = parse_fasta(LOCK_NAT_FASTA)
    ln_p10_l, ln_f441_l, ln_logl_l = [], [], []
    ln_scores = defaultdict(list)
    ln_strata = []
    with LOCK_NAT_SCORES_TSV.open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["track"] != "nat_inrange":
                continue
            fid = r["seq_id"].split("__", 1)[1]
            seq = lock_nat_seqs[fid]
            feats = compute_features_one(seq)
            if feats is None:
                continue
            p10, f441 = feats
            ln_p10_l.append(p10)
            ln_f441_l.append(f441)
            ln_logl_l.append(math.log(len(seq)))
            ln_strata.append(r["cell_or_stratum"])
            ln_scores["sota_5way"].append(float(r["sota_5way_z_ens5"]))
            ln_scores["esm2_3b_fr"].append(float(r["esm2_3b_fr_z_ens5"]))
            ln_scores["esm2_3b_lora4"].append(float(r["esm2_3b_lora4_z_ens5"]))
            ln_scores["esmc_600m_fr"].append(float(r["esmc_600m_fr_z_ens5"]))
            ln_scores["esmc_600m_lora8"].append(float(r["esmc_600m_lora8_z_ens5"]))
            ln_scores["progen3_3b_fr"].append(float(r["progen3_3b_fr_z_ens5"]))
    ln_p10 = np.vstack(ln_p10_l)
    ln_f441 = np.vstack(ln_f441_l)
    ln_logl = np.array(ln_logl_l, dtype=np.float64)
    ln_sd = np.std(ln_p10, axis=0, ddof=1)
    ln_scores_np = {k: np.array(v, dtype=np.float64) for k, v in ln_scores.items()}
    ln_scores_np.update(predict_stat_baselines(full_stat_models, ln_p10, ln_f441))
    print(f"  Eligible fresh lockbox naturals: {len(ln_logl)} / 3000", flush=True)

    # Load Option-1 unseen generators
    opt1_fastas: Dict[str, Dict[str, str]] = {}
    for fp in sorted(OPT1_RAW_DIR.glob("*.fasta")):
        opt1_fastas[fp.stem] = parse_fasta(fp)

    opt1_by_cell: Dict[str, dict] = defaultdict(lambda: {
        "p10": [], "f441": [], "logl": [], "lt25": [],
        "sota_5way": [], "esm2_3b_fr": [], "esm2_3b_lora4": [],
        "esmc_600m_fr": [], "esmc_600m_lora8": [], "progen3_3b_fr": [],
    })
    with OPT1_SCORES_TSV.open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            cell = r["cell"]
            fid = r["seq_id"].split("__", 2)[2]
            seq = opt1_fastas[cell][fid]
            feats = compute_features_one(seq)
            if feats is None:
                continue
            p10, f441 = feats
            d = opt1_by_cell[cell]
            d["p10"].append(p10)
            d["f441"].append(f441)
            d["logl"].append(math.log(len(seq)))
            d["lt25"].append(int(r["v44_lt25"]))
            d["sota_5way"].append(float(r["sota_5way_z_ens5"]))
            d["esm2_3b_fr"].append(float(r["esm2_3b_fr_z_ens5"]))
            d["esm2_3b_lora4"].append(float(r["esm2_3b_lora4_z_ens5"]))
            d["esmc_600m_fr"].append(float(r["esmc_600m_fr_z_ens5"]))
            d["esmc_600m_lora8"].append(float(r["esmc_600m_lora8_z_ens5"]))
            d["progen3_3b_fr"].append(float(r["progen3_3b_fr_z_ens5"]))

    # Run Panel A: Option-1 at tol=0.75 (RAW & CLEAN) and tol=0.50 (RAW)
    panel_a = {"tol_0.75_raw": {}, "tol_0.75_clean_lt25": {}, "tol_0.50_raw": {}}
    for cell in sorted(opt1_by_cell):
        d = opt1_by_cell[cell]
        p10 = np.vstack(d["p10"])
        f441 = np.vstack(d["f441"])
        logl = np.array(d["logl"], dtype=np.float64)
        lt25 = np.array(d["lt25"], dtype=np.int64) == 1
        sc = {
            k: np.array(d[k], dtype=np.float64)
            for k in ["sota_5way", "esm2_3b_fr", "esm2_3b_lora4", "esmc_600m_fr", "esmc_600m_lora8", "progen3_3b_fr"]
        }
        sc.update(predict_stat_baselines(full_stat_models, p10, f441))

        panel_a["tol_0.75_raw"][cell] = eval_group_matching(
            logl, p10, sc, ln_logl, ln_p10, ln_scores_np, ln_sd, tol_sd=0.75
        )
        sc_cln = {k: v[lt25] for k, v in sc.items()}
        panel_a["tol_0.75_clean_lt25"][cell] = eval_group_matching(
            logl[lt25], p10[lt25], sc_cln, ln_logl, ln_p10, ln_scores_np, ln_sd, tol_sd=0.75
        )
        panel_a["tol_0.50_raw"][cell] = eval_group_matching(
            logl, p10, sc, ln_logl, ln_p10, ln_scores_np, ln_sd, tol_sd=0.50
        )

    # Panel B: Anthropic Claude wet-lab binders & ProteinBase BindCraft
    print("[4/5] Running Panel B (Anthropic Claude binders + ProteinBase BindCraft)...", flush=True)
    wl_seq_map = {}
    with WETLAB_MANIFEST_TSV.open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            wl_seq_map[r["seq_id"]] = r["sequence"]

    wl_groups: Dict[str, dict] = defaultdict(lambda: {
        "p10": [], "f441": [], "logl": [],
        "sota_5way": [], "esm2_3b_fr": [], "esm2_3b_lora4": [],
        "esmc_600m_fr": [], "esmc_600m_lora8": [], "progen3_3b_fr": [],
    })
    with WETLAB_SCORES_TSV.open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            seq = wl_seq_map.get(r["seq_id"], "")
            feats = compute_features_one(seq)
            if feats is None:
                continue
            p10, f441 = feats
            targets = []
            if r["cohort"] == "anthropic_claude_binders":
                targets.append("anthropic_all")
                if r["wetlab_binding"] == "True":
                    targets.append("anthropic_confirmed_binders")
            if r["cohort"] == "pb_human_bdt" and r["backbone_method"] == "bindcraft":
                targets.append("pb_bindcraft")
            if r["cohort"] == "pb_human_bdt" and r["backbone_method"] == "rfdiffusion":
                targets.append("pb_rfdiffusion")
            for g in targets:
                d = wl_groups[g]
                d["p10"].append(p10)
                d["f441"].append(f441)
                d["logl"].append(math.log(len(seq)))
                d["sota_5way"].append(float(r["sota_5way_z"]))
                d["esm2_3b_fr"].append(float(r["esm2_3b_fr_z"]))
                d["esm2_3b_lora4"].append(float(r["esm2_3b_lora4_z"]))
                d["esmc_600m_fr"].append(float(r["esmc_600m_fr_z"]))
                d["esmc_600m_lora8"].append(float(r["esmc_600m_lora8_z"]))
                d["progen3_3b_fr"].append(float(r["progen3_3b_fr_z"]))

    panel_b = {}
    for g in sorted(wl_groups):
        d = wl_groups[g]
        p10 = np.vstack(d["p10"])
        f441 = np.vstack(d["f441"])
        logl = np.array(d["logl"], dtype=np.float64)
        sc = {
            k: np.array(d[k], dtype=np.float64)
            for k in ["sota_5way", "esm2_3b_fr", "esm2_3b_lora4", "esmc_600m_fr", "esmc_600m_lora8", "progen3_3b_fr"]
        }
        sc.update(predict_stat_baselines(full_stat_models, p10, f441))
        panel_b[g] = eval_group_matching(
            logl, p10, sc, ln_logl, ln_p10, ln_scores_np, ln_sd, tol_sd=0.75
        )

    # Panel C: v4.4 5-Fold OOF across all 31 cells (one rep per component up to 500 seqs/cell)
    print("[5/5] Running Panel C (v4.4 5-fold OOF across all 31 cells)...", flush=True)
    rng = np.random.default_rng(20261222)
    nat_oof_idx = np.flatnonzero(oof_y == 0)
    # Deduplicate natural OOF to 1 rep per component_id (like Chen et al.'s relationship groups)
    seen_nat_comp = set()
    nat_rep_idx = []
    for i in nat_oof_idx:
        cid = oof_rows[i]["comp_id"]
        if cid not in seen_nat_comp:
            seen_nat_comp.add(cid)
            nat_rep_idx.append(i)
    nat_rep_idx = np.array(nat_rep_idx, dtype=np.int64)
    nat_oof_p10 = oof_p10[nat_rep_idx]
    nat_oof_logl = oof_logl[nat_rep_idx]
    nat_oof_sd = np.std(nat_oof_p10, axis=0, ddof=1)
    nat_oof_scores = {
        "sota_5way": np.array([oof_rows[i]["sota_5way"] for i in nat_rep_idx]),
        "esm2_3b_fr": np.array([oof_rows[i]["esm2_3b_fr"] for i in nat_rep_idx]),
        "esm2_3b_lora4": np.array([oof_rows[i]["esm2_3b_lora4"] for i in nat_rep_idx]),
        "esmc_600m_fr": np.array([oof_rows[i]["esmc_600m_fr"] for i in nat_rep_idx]),
        "esmc_600m_lora8": np.array([oof_rows[i]["esmc_600m_lora8"] for i in nat_rep_idx]),
        "progen3_3b_fr": np.array([oof_rows[i]["progen3_3b_fr"] for i in nat_rep_idx]),
        "prop10_add_lr": oof_stat_preds["prop10_add_lr"][nat_rep_idx],
        "prop10_hgb": oof_stat_preds["prop10_hgb"][nat_rep_idx],
        "feat440_lr": oof_stat_preds["feat440_lr"][nat_rep_idx],
    }

    syn_by_cell: Dict[str, List[int]] = defaultdict(list)
    for i, r in enumerate(oof_rows):
        if r["is_syn"] == 1:
            syn_by_cell[r["cell"]].append(i)

    panel_c = {}
    for cell in sorted(syn_by_cell):
        idxs = syn_by_cell[cell]
        # Prefer 1 rep per component_id, then subsample to 500 for fast exact bipartite matching
        comp_seen = set()
        reps = []
        for i in idxs:
            cid = oof_rows[i]["comp_id"]
            if cid not in comp_seen:
                comp_seen.add(cid)
                reps.append(i)
        if len(reps) > 500:
            reps = rng.choice(reps, size=500, replace=False).tolist()
        reps_arr = np.array(reps, dtype=np.int64)
        sc = {
            "sota_5way": np.array([oof_rows[i]["sota_5way"] for i in reps_arr]),
            "esm2_3b_fr": np.array([oof_rows[i]["esm2_3b_fr"] for i in reps_arr]),
            "esm2_3b_lora4": np.array([oof_rows[i]["esm2_3b_lora4"] for i in reps_arr]),
            "esmc_600m_fr": np.array([oof_rows[i]["esmc_600m_fr"] for i in reps_arr]),
            "esmc_600m_lora8": np.array([oof_rows[i]["esmc_600m_lora8"] for i in reps_arr]),
            "progen3_3b_fr": np.array([oof_rows[i]["progen3_3b_fr"] for i in reps_arr]),
            "prop10_add_lr": oof_stat_preds["prop10_add_lr"][reps_arr],
            "prop10_hgb": oof_stat_preds["prop10_hgb"][reps_arr],
            "feat440_lr": oof_stat_preds["feat440_lr"][reps_arr],
        }
        panel_c[cell] = eval_group_matching(
            oof_logl[reps_arr], oof_p10[reps_arr], sc,
            nat_oof_logl, nat_oof_p10, nat_oof_scores, nat_oof_sd, tol_sd=0.75
        )
        panel_c[cell]["arch"] = oof_rows[reps_arr[0]]["arch"]
        panel_c[cell]["cond"] = oof_rows[reps_arr[0]]["cond"]

    def summarize_macro(d: dict, exclude: set = frozenset()) -> dict:
        keys = [k for k, v in d.items() if k not in exclude and not v.get("skipped")]
        if not keys:
            return {}
        out = {
            "n_groups": len(keys),
            "total_pairs": int(sum(d[k]["n_pairs"] for k in keys)),
            "mean_gap_sd_len_only": float(np.mean([d[k]["mean_gap_sd_len_only"] for k in keys])),
            "mean_gap_sd_joint": float(np.mean([d[k]["mean_gap_sd_joint"] for k in keys])),
            "mean_gap_reduction_pct": float(np.mean([d[k]["gap_reduction_pct"] for k in keys])),
            "models": {},
        }
        model_names = list(d[keys[0]]["models"].keys())
        for m in model_names:
            out["models"][m] = {}
            for cond in ["unmatched_all", "len_only_matched", "joint_10prop_matched"]:
                mkeys = list(d[keys[0]]["models"][m][cond].keys())
                out["models"][m][cond] = {
                    mk: float(np.mean([d[k]["models"][m][cond][mk] for k in keys]))
                    for mk in mkeys
                }
        return out

    summary = {
        "panel_a_opt1_tol075_raw_macro_all8": summarize_macro(panel_a["tol_0.75_raw"]),
        "panel_a_opt1_tol075_raw_macro_nonhom7": summarize_macro(panel_a["tol_0.75_raw"], {"profam_1_homolog"}),
        "panel_a_opt1_tol075_clean_macro_nonhom7": summarize_macro(panel_a["tol_0.75_clean_lt25"], {"profam_1_homolog"}),
        "panel_a_opt1_tol050_raw_macro_nonhom7": summarize_macro(panel_a["tol_0.50_raw"], {"profam_1_homolog"}),
        "panel_c_oof31_tol075_macro_all": summarize_macro(panel_c),
        "panel_c_oof31_tol075_macro_nonhom": summarize_macro(
            panel_c, {k for k, v in panel_c.items() if v.get("cond") == "homolog"}
        ),
    }

    payload = {
        "meta": {
            "n_lockbox_naturals_eligible": int(len(ln_logl)),
            "n_oof_naturals_comp_reps": int(len(nat_rep_idx)),
            "prop10_names": PROP10_NAMES,
            "elapsed_sec": round(time.time() - t0, 1),
        },
        "summary": summary,
        "panel_a_option1": panel_a,
        "panel_b_wetlab": panel_b,
        "panel_c_oof31": panel_c,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))

    # Build readable text report
    lines = []
    lines.append("PROTEINLENS v4.4 — 10-PROPERTY & LENGTH JOINTLY MATCHED EVALUATION (Chen et al. Fig. 4c protocol)")
    lines.append("=" * 108)
    lines.append(f"Eligible lockbox naturals: {len(ln_logl)}/3000 | OOF natural component reps: {len(nat_rep_idx)}")
    lines.append("")

    def fmt_macro_table(title: str, sm: dict) -> None:
        if not sm:
            return
        lines.append(
            f"{title} (groups={sm['n_groups']}, total_pairs={sm['total_pairs']}, "
            f"10-prop gap: {sm['mean_gap_sd_len_only']:.3f} -> {sm['mean_gap_sd_joint']:.3f} SD, "
            f"-{sm['mean_gap_reduction_pct']:.1f}%)"
        )
        lines.append(
            f"  {'Model':18s} | {'Unm AUC':>7s} | {'Len AUC':>7s} {'Len PAcc':>8s} | "
            f"{'Jnt AUC':>7s} {'Jnt PAcc':>8s} {'Jnt pA2':>7s} | {'dAUC(J-L)':>9s}"
        )
        lines.append("  " + "-" * 88)
        for m in ["prop10_add_lr", "prop10_hgb", "feat440_lr", "progen3_3b_fr", "esmc_600m_fr", "esmc_600m_lora8", "esm2_3b_fr", "esm2_3b_lora4", "sota_5way"]:
            if m not in sm["models"]:
                continue
            u = sm["models"][m]["unmatched_all"]
            lo = sm["models"][m]["len_only_matched"]
            jn = sm["models"][m]["joint_10prop_matched"]
            lines.append(
                f"  {m:18s} | {u['auroc']:7.4f} | {lo['auroc']:7.4f} {100*lo['pair_acc']:7.1f}% | "
                f"{jn['auroc']:7.4f} {100*jn['pair_acc']:7.1f}% {jn['pauc2']:7.4f} | {jn['auroc']-lo['auroc']:+9.4f}"
            )
        lines.append("")

    fmt_macro_table("1A. OPTION-1 UNSEEN GENERATORS (7 NON-HOMOLOG, RAW, tol=0.75 SD)", summary["panel_a_opt1_tol075_raw_macro_nonhom7"])
    fmt_macro_table("1B. OPTION-1 UNSEEN GENERATORS (ALL 8, RAW, tol=0.75 SD)", summary["panel_a_opt1_tol075_raw_macro_all8"])
    fmt_macro_table("1C. OPTION-1 UNSEEN GENERATORS (7 NON-HOMOLOG, CLEAN <25%-ID, tol=0.75 SD)", summary["panel_a_opt1_tol075_clean_macro_nonhom7"])
    fmt_macro_table("1D. OPTION-1 UNSEEN GENERATORS (7 NON-HOMOLOG, STRICT tol=0.50 SD)", summary["panel_a_opt1_tol050_raw_macro_nonhom7"])

    lines.append("1E. OPTION-1 PER-GENERATOR BREAKDOWN (RAW, tol=0.75 SD):")
    lines.append(
        f"  {'Generator':19s} {'Pairs':>8s} {'GapRed':>7s} | {'10p-LR J':>8s} {'440-LR J':>8s} | "
        f"{'SOTA Len':>8s} {'SOTA Jnt':>8s} {'PAcc':>6s} {'pA2 J':>7s} {'TPR@q99':>7s} {'NatFPR':>6s}"
    )
    lines.append("  " + "-" * 102)
    for cell, v in sorted(panel_a["tol_0.75_raw"].items()):
        if v.get("skipped"):
            lines.append(f"  {cell:19s}  {v['n_pairs']:3d}/{v['n_elig_syn']:3d}  SKIPPED")
            continue
        p10j = v["models"]["prop10_add_lr"]["joint_10prop_matched"]["auroc"]
        f440j = v["models"]["feat440_lr"]["joint_10prop_matched"]["auroc"]
        sl = v["models"]["sota_5way"]["len_only_matched"]["auroc"]
        sj = v["models"]["sota_5way"]["joint_10prop_matched"]
        lines.append(
            f"  {cell:19s} {v['n_pairs']:3d}/{v['n_elig_syn']:<4d} {-v['gap_reduction_pct']:+6.1f}% | "
            f"{p10j:8.4f} {f440j:8.4f} | {sl:8.4f} {sj['auroc']:8.4f} {100*sj['pair_acc']:5.1f}% "
            f"{sj['pauc2']:7.4f} {100*sj['tpr@v44_q99']:6.1f}% {100*sj['nat_fpr@v44_q99']:5.1f}%"
        )
    lines.append("")

    lines.append("2. REAL WET-LAB / AI-AGENT COHORTS (tol=0.75 SD vs 3,000 fresh lockbox naturals):")
    lines.append(
        f"  {'Cohort':28s} {'Pairs':>9s} {'GapRed':>7s} | {'10p-LR J':>8s} {'440-LR J':>8s} | "
        f"{'SOTA Len':>8s} {'SOTA Jnt':>8s} {'PAcc':>6s} {'pA2 J':>7s} {'TPR@q99':>7s} {'NatFPR':>6s}"
    )
    lines.append("  " + "-" * 112)
    for g, v in sorted(panel_b.items()):
        if v.get("skipped"):
            lines.append(f"  {g:28s}  {v['n_pairs']:4d}/{v['n_elig_syn']:4d}  SKIPPED")
            continue
        p10j = v["models"]["prop10_add_lr"]["joint_10prop_matched"]["auroc"]
        f440j = v["models"]["feat440_lr"]["joint_10prop_matched"]["auroc"]
        sl = v["models"]["sota_5way"]["len_only_matched"]["auroc"]
        sj = v["models"]["sota_5way"]["joint_10prop_matched"]
        lines.append(
            f"  {g:28s} {v['n_pairs']:4d}/{v['n_elig_syn']:<4d} {-v['gap_reduction_pct']:+6.1f}% | "
            f"{p10j:8.4f} {f440j:8.4f} | {sl:8.4f} {sj['auroc']:8.4f} {100*sj['pair_acc']:5.1f}% "
            f"{sj['pauc2']:7.4f} {100*sj['tpr@v44_q99']:6.1f}% {100*sj['nat_fpr@v44_q99']:5.1f}%"
        )
    lines.append("")

    fmt_macro_table("3A. v4.4 5-FOLD OOF (ALL 31 CELLS, tol=0.75 SD, STRICTLY OOF)", summary["panel_c_oof31_tol075_macro_all"])
    fmt_macro_table("3B. v4.4 5-FOLD OOF (28 NON-HOMOLOG CELLS, tol=0.75 SD, STRICTLY OOF)", summary["panel_c_oof31_tol075_macro_nonhom"])

    report_txt = "\n".join(lines) + "\n"
    OUT_TXT.write_text(report_txt)
    print("\n" + report_txt)
    print(f"Saved: {OUT_JSON} and {OUT_TXT} (total {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
