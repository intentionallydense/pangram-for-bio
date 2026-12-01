#!/usr/bin/env python3
"""Step 1 CPU Proof-of-Concept on cached 1280-dim ESM-2 embeddings:
Testing our Two-Stage Non-Surface + Composition Combiner & Over-Stripping Fixes.

Compares 5 detector variants on the exact 27-cell / 15-arch clean pool & 3,000 naturals
from `meeting_prep_coverage_and_fpr.py`:
  1. `trim`        : Baseline unconstrained LogisticRegression on trimmed ESM-2 embeddings.
  2. `resid_pool`  : Current baseline Ridge(Z -> X) fit on POOLED (Nat + Syn) train fold.
                     (Suffers from between-class confounding: subtracts synthetic structural
                     shifts that happen to co-vary with generator composition shifts.)
  3. `resid_nat`   : Within-Natural Ridge(Z_nat -> X_nat) + Cosine/L2-normalized embeddings.
                     Erases the natural ESM-2 composition subspace (so DarkMatter naturals with
                     unusual AA composition get zero composition penalty) without erasing
                     between-class synthetic structural shifts.
  4. `stage1_mlp`  : Non-Surface Stage 1 Detector:
                     Within-Natural composition/norm erasure + Non-Linear MLP + Natural
                     Mahalanobis / Cosine-Subspace anomaly features on the residualized space
                     + explicit post-LEACE orthogonality projection of the output logit s_seq
                     against Z_nat so Cov(s_seq, Z | Natural) == 0.
  5. `stage2_comb` : Full Two-Stage Architecture:
                     Freezes Stage 1 (using out-of-fold s_seq logits) and trains the Stage 2
                     Composition + Natural-Mahalanobis Combiner on [s_seq, Z_comp, d_Mahal_AA].
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grand_pooled_benchmark import (  # noqa: E402
    CELL_SPECS,
    MAX_WORKERS,
    N_FOLDS,
    SEED,
    get_nat_folds,
    load_all_data,
    sample_weighted_cells,
)
from meeting_prep_coverage_and_fpr import SYN_TRAIN_TARGET, per_cell_folds  # noqa: E402

MODES = ["trim", "resid_pool", "resid_nat", "stage1_mlp", "stage2_comb"]

# Globals for COW multiprocessing
_G_CELLS = None
_G_NAT = None
_G_NAT_FOLDS = None
_G_CLEAN_NAMES = None


def compute_mahal(Z_tr_nat: np.ndarray, Z_eval: np.ndarray, reg_cov: float = 1e-2) -> np.ndarray:
    """Mahalanobis distance of [20-AA, len, log(len), L2_norm] from the Natural training distribution."""
    mu = np.mean(Z_tr_nat, axis=0)
    sd = np.std(Z_tr_nat, axis=0) + 1e-8
    Z_nat_s = (Z_tr_nat - mu) / sd
    Z_eval_s = (Z_eval - mu) / sd
    cov = np.cov(Z_nat_s, rowvar=False) + reg_cov * np.eye(Z_tr_nat.shape[1])
    inv_cov = np.linalg.pinv(cov)
    diff = Z_eval_s
    d2 = np.sum((diff @ inv_cov) * diff, axis=1)
    return np.log1p(np.maximum(0.0, d2)).reshape(-1, 1)


def compute_emb_subspace_features(X_tr_nat: np.ndarray, X_eval: np.ndarray, n_pcs: int = 64) -> np.ndarray:
    """Non-surface manifold features from residualized ESM-2 embeddings relative to the Natural manifold:
    1. Residualized embedding L2 norm
    2. Mahalanobis distance within top-64 Natural PCs
    3. Orthogonal reconstruction error (distance off the Natural 64-PC manifold!)
    """
    pca = PCA(n_components=min(n_pcs, X_tr_nat.shape[0] - 1, X_tr_nat.shape[1]), random_state=SEED)
    proj_nat = pca.fit_transform(X_tr_nat)
    proj_eval = pca.transform(X_eval)
    var_nat = np.var(proj_nat, axis=0) + 1e-6

    # Mahalanobis in top natural PCs
    d2_in = np.sum((proj_eval ** 2) / var_nat, axis=1, keepdims=True)
    # Orthogonal residual norm (off-manifold distance — strong non-linear anomaly signal!)
    recon_eval = pca.inverse_transform(proj_eval)
    off_manifold = np.linalg.norm(X_eval - recon_eval, axis=1, keepdims=True)
    total_norm = np.linalg.norm(X_eval, axis=1, keepdims=True)
    return np.hstack([np.log1p(d2_in), off_manifold, total_norm]), (pca, var_nat)


def apply_emb_subspace_features(X_eval: np.ndarray, pca_state: Tuple[PCA, np.ndarray]) -> np.ndarray:
    pca, var_nat = pca_state
    proj_eval = pca.transform(X_eval)
    d2_in = np.sum((proj_eval ** 2) / var_nat, axis=1, keepdims=True)
    recon_eval = pca.inverse_transform(proj_eval)
    off_manifold = np.linalg.norm(X_eval - recon_eval, axis=1, keepdims=True)
    total_norm = np.linalg.norm(X_eval, axis=1, keepdims=True)
    return np.hstack([np.log1p(d2_in), off_manifold, total_norm])


def fit_all_models(X_tr: np.ndarray, y_tr: np.ndarray, Z_tr: np.ndarray, seed: int = SEED) -> Dict[str, Any]:
    """Fit all 5 models on a single training fold (X_tr, y_tr, Z_tr)."""
    nat_mask = (y_tr == 0)
    X_tr_nat = X_tr[nat_mask]
    Z_tr_nat = Z_tr[nat_mask]

    models: Dict[str, Any] = {}

    # 1. trim
    sc_trim = StandardScaler()
    X_tr_s = sc_trim.fit_transform(X_tr)
    clf_trim = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs", random_state=seed)
    clf_trim.fit(X_tr_s, y_tr)
    models["trim"] = (sc_trim, clf_trim)

    # 2. resid_pool (current baseline: Ridge fit on pooled Nat+Syn)
    z_sc_pool = StandardScaler()
    Z_tr_pool_s = z_sc_pool.fit_transform(Z_tr)
    reg_pool = Ridge(alpha=1.0).fit(Z_tr_pool_s, X_tr)
    X_tr_res_pool = X_tr - reg_pool.predict(Z_tr_pool_s)
    sc_res_pool = StandardScaler()
    clf_res_pool = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs", random_state=seed)
    clf_res_pool.fit(sc_res_pool.fit_transform(X_tr_res_pool), y_tr)
    models["resid_pool"] = (z_sc_pool, reg_pool, sc_res_pool, clf_res_pool)

    # 3. resid_nat (Within-Natural Ridge residualization: erases the biological Z->X mapping)
    z_sc_nat = StandardScaler()
    Z_nat_s = z_sc_nat.fit_transform(Z_tr_nat)
    Z_all_s = z_sc_nat.transform(Z_tr)
    reg_nat = Ridge(alpha=10.0).fit(Z_nat_s, X_tr_nat)
    X_tr_res_nat = X_tr - reg_nat.predict(Z_all_s)
    sc_res_nat = StandardScaler()
    clf_res_nat = LogisticRegression(max_iter=2000, C=0.5, solver="lbfgs", random_state=seed)
    clf_res_nat.fit(sc_res_nat.fit_transform(X_tr_res_nat), y_tr)
    models["resid_nat"] = (z_sc_nat, reg_nat, sc_res_nat, clf_res_nat)

    # 4 & 5. Stage 1 Non-Linear MLP (with within-natural LEACE + manifold distance) & Stage 2 OOF Combiner
    # Fit 3-fold internal OOF inside the training fold so Stage 2 gets strictly out-of-fold s_seq logits!
    skf_inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    oof_s_seq = np.zeros(len(y_tr), dtype=np.float64)

    for itr, ival in skf_inner.split(X_tr_res_nat, y_tr):
        X_in_tr, y_in_tr, Z_in_tr = X_tr_res_nat[itr], y_tr[itr], Z_all_s[itr]
        X_in_val, Z_in_val = X_tr_res_nat[ival], Z_all_s[ival]
        X_in_tr_nat = X_in_tr[y_in_tr == 0]

        sub_tr, pca_st = compute_emb_subspace_features(X_in_tr_nat, X_in_tr, n_pcs=64)
        sub_val = apply_emb_subspace_features(X_in_val, pca_st)

        F_in_tr = np.hstack([X_in_tr, sub_tr])
        F_in_val = np.hstack([X_in_val, sub_val])
        sc_in = StandardScaler()
        F_in_tr_s = sc_in.fit_transform(F_in_tr)
        F_in_val_s = sc_in.transform(F_in_val)

        # Blend linear L2 probe + non-linear MLP on residualized embeddings + off-manifold features
        lr_in = LogisticRegression(max_iter=1000, C=0.25, solver="lbfgs", random_state=seed)
        lr_in.fit(F_in_tr_s, y_in_tr)
        mlp_in = MLPClassifier(
            hidden_layer_sizes=(128, 32),
            activation="relu",
            alpha=1.0,
            max_iter=150,
            early_stopping=True,
            n_iter_no_change=10,
            random_state=seed,
        )
        mlp_in.fit(F_in_tr_s, y_in_tr)

        raw_tr_logit = 0.5 * lr_in.decision_function(F_in_tr_s) + 0.5 * (
            np.log(np.clip(mlp_in.predict_proba(F_in_tr_s)[:, 1], 1e-6, 1 - 1e-6))
            - np.log(np.clip(mlp_in.predict_proba(F_in_tr_s)[:, 0], 1e-6, 1 - 1e-6))
        )
        raw_val_logit = 0.5 * lr_in.decision_function(F_in_val_s) + 0.5 * (
            np.log(np.clip(mlp_in.predict_proba(F_in_val_s)[:, 1], 1e-6, 1 - 1e-6))
            - np.log(np.clip(mlp_in.predict_proba(F_in_val_s)[:, 0], 1e-6, 1 - 1e-6))
        )
        # Policeman enforcement on the logit: project out any residual correlation with Z on Naturals
        pol_reg = Ridge(alpha=10.0).fit(Z_in_tr[y_in_tr == 0], raw_tr_logit[y_in_tr == 0])
        oof_s_seq[ival] = raw_val_logit - pol_reg.predict(Z_in_val)

    # Fit full Stage 1 on the entire training fold
    sub_tr_full, pca_st_full = compute_emb_subspace_features(X_tr_res_nat[nat_mask], X_tr_res_nat, n_pcs=64)
    F_tr_full = np.hstack([X_tr_res_nat, sub_tr_full])
    sc_s1 = StandardScaler()
    F_tr_full_s = sc_s1.fit_transform(F_tr_full)
    lr_s1 = LogisticRegression(max_iter=1000, C=0.25, solver="lbfgs", random_state=seed).fit(F_tr_full_s, y_tr)
    mlp_s1 = MLPClassifier(
        hidden_layer_sizes=(128, 32),
        activation="relu",
        alpha=1.0,
        max_iter=150,
        early_stopping=True,
        n_iter_no_change=10,
        random_state=seed,
    ).fit(F_tr_full_s, y_tr)
    raw_full_logit = 0.5 * lr_s1.decision_function(F_tr_full_s) + 0.5 * (
        np.log(np.clip(mlp_s1.predict_proba(F_tr_full_s)[:, 1], 1e-6, 1 - 1e-6))
        - np.log(np.clip(mlp_s1.predict_proba(F_tr_full_s)[:, 0], 1e-6, 1 - 1e-6))
    )
    pol_s1 = Ridge(alpha=10.0).fit(Z_all_s[nat_mask], raw_full_logit[nat_mask])
    s1_cal = LogisticRegression(C=1.0, random_state=seed).fit(oof_s_seq.reshape(-1, 1), y_tr)
    models["stage1_mlp"] = (z_sc_nat, reg_nat, pca_st_full, sc_s1, lr_s1, mlp_s1, pol_s1, s1_cal)

    # 5. Stage 2 OOF Combiner: [s_seq_OOF, Z_comp (23-dim), Mahalanobis_AA_dist (1-dim)]
    d_mahal_tr = compute_mahal(Z_tr_nat, Z_tr)
    S2_tr = np.hstack([oof_s_seq.reshape(-1, 1), Z_tr, d_mahal_tr])
    sc_s2 = StandardScaler()
    S2_tr_s = sc_s2.fit_transform(S2_tr)
    clf_s2 = LogisticRegression(max_iter=1000, C=0.5, solver="lbfgs", random_state=seed).fit(S2_tr_s, y_tr)
    models["stage2_comb"] = (models["stage1_mlp"], Z_tr_nat, sc_s2, clf_s2)

    return models


def score_model(models: Dict[str, Any], mode: str, X_te: np.ndarray, Z_te: np.ndarray) -> np.ndarray:
    if mode == "trim":
        sc, clf = models["trim"]
        return clf.predict_proba(sc.transform(X_te))[:, 1]
    elif mode == "resid_pool":
        z_sc, reg, sc, clf = models["resid_pool"]
        X_use = X_te - reg.predict(z_sc.transform(Z_te))
        return clf.predict_proba(sc.transform(X_use))[:, 1]
    elif mode == "resid_nat":
        z_sc, reg, sc, clf = models["resid_nat"]
        X_use = X_te - reg.predict(z_sc.transform(Z_te))
        return clf.predict_proba(sc.transform(X_use))[:, 1]
    elif mode == "stage1_mlp":
        z_sc, reg, pca_st, sc_s1, lr_s1, mlp_s1, pol_s1, s1_cal = models["stage1_mlp"]
        Z_s = z_sc.transform(Z_te)
        X_res = X_te - reg.predict(Z_s)
        sub_te = apply_emb_subspace_features(X_res, pca_st)
        F_s = sc_s1.transform(np.hstack([X_res, sub_te]))
        raw_logit = 0.5 * lr_s1.decision_function(F_s) + 0.5 * (
            np.log(np.clip(mlp_s1.predict_proba(F_s)[:, 1], 1e-6, 1 - 1e-6))
            - np.log(np.clip(mlp_s1.predict_proba(F_s)[:, 0], 1e-6, 1 - 1e-6))
        )
        s_seq = raw_logit - pol_s1.predict(Z_s)
        return s1_cal.predict_proba(s_seq.reshape(-1, 1))[:, 1]
    elif mode == "stage2_comb":
        s1_pack, Z_tr_nat, sc_s2, clf_s2 = models["stage2_comb"]
        z_sc, reg, pca_st, sc_s1, lr_s1, mlp_s1, pol_s1, _ = s1_pack
        Z_s = z_sc.transform(Z_te)
        X_res = X_te - reg.predict(Z_s)
        sub_te = apply_emb_subspace_features(X_res, pca_st)
        F_s = sc_s1.transform(np.hstack([X_res, sub_te]))
        raw_logit = 0.5 * lr_s1.decision_function(F_s) + 0.5 * (
            np.log(np.clip(mlp_s1.predict_proba(F_s)[:, 1], 1e-6, 1 - 1e-6))
            - np.log(np.clip(mlp_s1.predict_proba(F_s)[:, 0], 1e-6, 1 - 1e-6))
        )
        s_seq = raw_logit - pol_s1.predict(Z_s)
        d_mahal = compute_mahal(Z_tr_nat, Z_te)
        S2_te = sc_s2.transform(np.hstack([s_seq.reshape(-1, 1), Z_te, d_mahal]))
        return clf_s2.predict_proba(S2_te)[:, 1]
    raise ValueError(mode)


def _worker_loao(held_arch: str):
    cells, nat, nat_folds, clean_names = _G_CELLS, _G_NAT, _G_NAT_FOLDS, _G_CLEAN_NAMES
    train_cells = [n for n in clean_names if cells[n].spec.arch != held_arch]
    test_cells = [n for n in clean_names if cells[n].spec.arch == held_arch]
    syn_tr_folds = per_cell_folds(cells, train_cells)
    syn_te_folds = per_cell_folds(cells, test_cells)

    arch_acc = {m: [] for m in MODES}
    cell_acc = {n: {m: [] for m in MODES} for n in test_cells}

    Xn, Zn = nat.embs_trim, nat.Z_trim
    for fi, (nat_tr, nat_te) in enumerate(nat_folds):
        rng_base = np.random.RandomState(SEED + 100 * fi)
        tr_sub = {n: syn_tr_folds[n][fi][0] for n in train_cells}
        X_syn_tr, Z_syn_tr = sample_weighted_cells(
            train_cells, cells, SYN_TRAIN_TARGET, rng_base, "trim", subset_indices=tr_sub, weight_by="arch"
        )
        X_tr = np.vstack([X_syn_tr, Xn[nat_tr]])
        Z_tr = np.vstack([Z_syn_tr, Zn[nat_tr]])
        y_tr = np.r_[np.ones(len(X_syn_tr)), np.zeros(len(nat_tr))]
        models = fit_all_models(X_tr, y_tr, Z_tr, seed=SEED)

        for mode in MODES:
            rng_eval = np.random.RandomState(SEED + 1000 * fi + 17)
            arch_syn, arch_z = [], []
            for n in test_cells:
                cd = cells[n]
                Xc, Zc = cd.embs_trim, cd.Z_trim
                te_idx = syn_te_folds[n][fi][1]
                Xs, Zs = Xc[te_idx], Zc[te_idx]
                arch_syn.append(Xs)
                arch_z.append(Zs)
                n_te_c = rng_eval.choice(nat_te, min(len(Xs), len(nat_te)), replace=False)
                prc = score_model(models, mode, np.vstack([Xs, Xn[n_te_c]]), np.vstack([Zs, Zn[n_te_c]]))
                yc = np.r_[np.ones(len(Xs)), np.zeros(len(n_te_c))]
                cell_acc[n][mode].append((roc_auc_score(yc, prc), float(np.mean(prc[: len(Xs)] >= 0.5))))
            Xa = np.vstack(arch_syn)
            Za = np.vstack(arch_z)
            n_te = rng_eval.choice(nat_te, min(len(Xa), len(nat_te)), replace=False)
            pra = score_model(models, mode, np.vstack([Xa, Xn[n_te]]), np.vstack([Za, Zn[n_te]]))
            ya = np.r_[np.ones(len(Xa)), np.zeros(len(n_te))]
            arch_acc[mode].append((roc_auc_score(ya, pra), float(np.mean(pra[: len(Xa)] >= 0.5))))

    arch_mean = {k: (float(np.mean([v[0] for v in vs])), float(np.mean([v[1] for v in vs]))) for k, vs in arch_acc.items()}
    per_cell = {
        n: {k: (float(np.mean([v[0] for v in vs])), float(np.mean([v[1] for v in vs]))) for k, vs in md.items()}
        for n, md in cell_acc.items()
    }
    return held_arch, arch_mean, per_cell


def run_fpr_calibration(cells, clean_names, nat, nat_folds):
    syn_folds = per_cell_folds(cells, clean_names)
    strata = np.array(nat.strata)
    results = {m: defaultdict(list) for m in MODES}
    per_arch_dark = {m: defaultdict(list) for m in MODES}
    Xn, Zn = nat.embs_trim, nat.Z_trim

    for fi, (nat_tr, nat_te) in enumerate(nat_folds):
        rng = np.random.RandomState(SEED + 7 * fi)
        tr_sub = {n: syn_folds[n][fi][0] for n in clean_names}
        X_syn_tr, Z_syn_tr = sample_weighted_cells(
            clean_names, cells, SYN_TRAIN_TARGET, rng, "trim", subset_indices=tr_sub, weight_by="arch"
        )
        X_tr = np.vstack([X_syn_tr, Xn[nat_tr]])
        Z_tr = np.vstack([Z_syn_tr, Zn[nat_tr]])
        y_tr = np.r_[np.ones(len(X_syn_tr)), np.zeros(len(nat_tr))]
        models = fit_all_models(X_tr, y_tr, Z_tr, seed=SEED)

        te_strata = strata[nat_te]
        for mode in MODES:
            nat_scores = score_model(models, mode, Xn[nat_te], Zn[nat_te])
            strat_scores = {st: nat_scores[te_strata == st] for st in np.unique(te_strata)}

            arch_scores = defaultdict(list)
            all_syn = []
            for n in clean_names:
                cd = cells[n]
                te_idx = syn_folds[n][fi][1]
                s = score_model(models, mode, cd.embs_trim[te_idx], cd.Z_trim[te_idx])
                all_syn.append(s)
                arch_scores[cd.spec.arch].append(s)
            syn_scores = np.concatenate(all_syn)

            thr_indist = float(np.quantile(strat_scores["Pre2021_InDist"], 0.99))
            thr_dark = float(np.quantile(strat_scores["DarkMatter_Metagenomic"], 0.99))
            thr_post = float(np.quantile(strat_scores["Post2021_Temporal"], 0.99))

            results[mode]["fpr_indist_at_indistThr"].append(np.mean(strat_scores["Pre2021_InDist"] > thr_indist))
            results[mode]["fpr_post_at_indistThr"].append(np.mean(strat_scores["Post2021_Temporal"] > thr_indist))
            results[mode]["fpr_dark_at_indistThr"].append(np.mean(strat_scores["DarkMatter_Metagenomic"] > thr_indist))
            results[mode]["tpr_at_indistThr"].append(np.mean(syn_scores > thr_indist))
            results[mode]["tpr_at_1pct_indist"].append(np.mean(syn_scores > thr_indist))
            results[mode]["tpr_at_1pct_post"].append(np.mean(syn_scores > thr_post))
            results[mode]["tpr_at_1pct_dark"].append(np.mean(syn_scores > thr_dark))

            n_bal = rng.choice(len(nat_scores), min(len(syn_scores), len(nat_scores)), replace=False)
            y = np.r_[np.ones(len(syn_scores)), np.zeros(len(n_bal))]
            results[mode]["auroc"].append(roc_auc_score(y, np.r_[syn_scores, nat_scores[n_bal]]))

            for arch, lst in arch_scores.items():
                per_arch_dark[mode][arch].append(np.mean(np.concatenate(lst) > thr_dark))

    return results, per_arch_dark


def main():
    global _G_CELLS, _G_NAT, _G_NAT_FOLDS, _G_CLEAN_NAMES
    t0 = time.time()
    print("Loading cached ESM-2 embeddings (CPU-only)...")
    _G_CELLS, _G_NAT = load_all_data()
    _G_NAT_FOLDS = get_nat_folds(_G_NAT, n_folds=N_FOLDS, seed=SEED)
    _G_CLEAN_NAMES = [s.name for s in CELL_SPECS if s.in_clean_pool]
    arches = sorted({_G_CELLS[n].spec.arch for n in _G_CLEAN_NAMES})

    print(f"Running parallel 15-arch LOAO across {len(MODES)} modes ({MAX_WORKERS} workers)...")
    loao_arch_res = {}
    loao_cell_res = {}
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for held_arch, arch_mean, per_cell in ex.map(_worker_loao, arches):
            loao_arch_res[held_arch] = arch_mean
            loao_cell_res.update(per_cell)

    print("Running Part B: FPR calibration & honest operating point...")
    res, per_arch_dark = run_fpr_calibration(_G_CELLS, _G_CLEAN_NAMES, _G_NAT, _G_NAT_FOLDS)

    out = []
    P = out.append
    P("=" * 116)
    P("STEP 1 POC (CPU, CACHED 1280-DIM ESM-2): WITHIN-NATURAL RESIDUALIZATION + STAGE-1 MLP + STAGE-2 COMBINER")
    P("=" * 116)
    P("  Modes:")
    P("    trim        : Unresidualized LogisticRegression(C=1.0) on trimmed mean-pooled ESM-2")
    P("    resid_pool  : Current baseline: Ridge(Z->X) fit on POOLED (Nat+Syn) train fold (over-strips between-class signal)")
    P("    resid_nat   : Within-Natural Ridge(Z_nat->X_nat): removes natural AA->ESM2 subspace without erasing syn shift")
    P("    stage1_mlp  : Stage 1 Non-Surface (resid_nat + Natural 64-PC off-manifold distance + MLP + Policeman s_seq ⊥ Z_nat)")
    P("    stage2_comb : Stage 2 OOF Combiner on [Frozen Stage-1 s_seq, 23-dim Z_comp, Natural AA Mahalanobis distance]")
    P("")
    P("1. LEAVE-ONE-ARCHITECTURE-OUT (LOAO) AUROC (and TPR@50%) ACROSS ALL 15 BASE ARCHITECTURES:")
    P(f"  {'Architecture':<14} | {'trim':>15} | {'resid_pool':>15} | {'resid_nat':>15} | {'stage1_mlp':>15} | {'stage2_comb':>15}")
    P("  " + "-" * 102)
    for arch in arches:
        am = loao_arch_res[arch]
        row_str = f"  {arch:<14}"
        for m in MODES:
            au, tp = am[m]
            row_str += f" | {au:>6.3f} ({tp*100:>4.1f}%)"
        P(row_str)
    P("  " + "-" * 102)
    mean_row = f"  {'MEAN (15 Arch)':<14}"
    for m in MODES:
        au = float(np.mean([loao_arch_res[a][m][0] for a in arches]))
        tp = float(np.mean([loao_arch_res[a][m][1] for a in arches]))
        mean_row += f" | {au:>6.3f} ({tp*100:>4.1f}%)"
    P(mean_row)

    P("\n2. PER-CONDITIONING-PROTOCOL LOAO AUROC (and TPR@50%):")
    cond_cells = defaultdict(list)
    for n in _G_CLEAN_NAMES:
        cond_cells[_G_CELLS[n].spec.conditioning].append(n)
    P(f"  {'Conditioning':<14} | {'trim':>15} | {'resid_pool':>15} | {'resid_nat':>15} | {'stage1_mlp':>15} | {'stage2_comb':>15}")
    P("  " + "-" * 102)
    for cond in ["homolog", "structure", "uncond", "ec_tag"]:
        cnames = cond_cells[cond]
        row_str = f"  {cond:<10}({len(cnames):>2}) "
        for m in MODES:
            au = float(np.mean([loao_cell_res[n][m][0] for n in cnames]))
            tp = float(np.mean([loao_cell_res[n][m][1] for n in cnames]))
            row_str += f" | {au:>6.3f} ({tp*100:>4.1f}%)"
        P(row_str)

    P("\n  Hardest Homolog/Structure Cells (LOAO):")
    for cname in ["poet2_homolog", "dayhoff_3b_homolog", "protmamba_qlfix", "ESM-IF1", "poet2_struct", "EvoDiff"]:
        row_str = f"    {cname:<18}"
        for m in MODES:
            au, tp = loao_cell_res[cname][m]
            row_str += f" | {au:>6.3f} ({tp*100:>4.1f}%)"
        P(row_str)

    def mval(mode, key):
        return float(np.mean(res[mode][key]))

    P("\n3. HONEST OPERATING POINT — TPR @ 1% FPR (Part B Benchmark):")
    P(f"  {'Mode':<12} | {'bal.AUROC':>9} | {'TPR @1%FPR InDist':>18} | {'TPR @1%FPR Post2021':>20} | {'TPR @1%FPR DarkMatter':>22} | {'FPR Dark@InDist1%':>18}")
    P("  " + "-" * 110)
    for mode in MODES:
        P(
            f"  {mode:<12} | {mval(mode,'auroc'):>9.3f} | {mval(mode,'tpr_at_1pct_indist')*100:>17.1f}% | "
            f"{mval(mode,'tpr_at_1pct_post')*100:>19.1f}% | {mval(mode,'tpr_at_1pct_dark')*100:>21.1f}% | "
            f"{mval(mode,'fpr_dark_at_indistThr')*100:>17.1f}%"
        )

    P(f"\nCompleted in {time.time() - t0:.1f}s.")
    text = "\n".join(out)
    print("\n" + text)
    out_path = Path(__file__).resolve().parent / "poc_step1_cpu_report.txt"
    out_path.write_text(text + "\n", encoding="utf-8")
    print(f"[written] {out_path}")


if __name__ == "__main__":
    main()
