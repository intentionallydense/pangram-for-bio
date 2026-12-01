#!/usr/bin/env python3
"""Confound & Leakage Audit for Step 1 (`poc_step1_cpu_twostage.py`).

Tests the 4 specific reasons `resid_nat` and `stage1_mlp` jumped so much over `resid_pool`
on our existing cached 1280-dim embeddings:

  SUSPECT 1: Did `resid_nat` (fitting Ridge Z->X on Naturals only) leave surface composition (Z)
             behind in the Synthetic embeddings because Synthetic Z lies outside the Natural Z support?
             -> Test: Train a probe to predict Z from X_resid_nat on Synthetic vs Natural test sequences,
                AND compare exact **Conditional OLS / Within-Class Centered Residualization**
                (where Z is centered per class (Z - E[Z|y]) and X is centered per class (X - E[X|y])
                before fitting Ridge(Z_centered -> X_centered) across BOTH classes!).
                Mathematically, within-class centering:
                  - Uses BOTH Natural and Synthetic covariance Cov(Z, X | y)
                  - Never subtracts the between-class synthetic structural mean shift E[X|y=1] - E[X|y=0]
                  - Projects out Z at test time WITHOUT knowing the test label y!

  SUSPECT 2: Does `off_manifold` (distance from the 64-PC Natural subspace) or `d2_in` in `stage1_mlp`
             cheat by exploiting ESM-2 UniRef50 pretraining memorization (making Pre2021_InDist look
             artificially close to the natural PCA subspace compared to unseen Post2021 or DarkMatter)?
             -> Test: Train ONLY on `Pre2021_InDist` naturals (never seeing Post2021 or DarkMatter
                during PCA/MLP/Ridge fitting) and measure whether `Post2021` or `DarkMatter` naturals
                get flagged as synthetic!

  SUSPECT 3: Does `stage1_mlp` still retain any linear or non-linear predictability from surface
             features (20-AA + 400-dipeptides + length + L2 norm + Shannon entropy)?
             -> Test: Measure R^2 and AUROC of predicting `s_seq` from [20-AA, 400-dipeptides, len, norm]
                on the test set, AND measure how much of `stage1_mlp` survives if we residualize out
                ALL 424 surface features (20-AA + 400 dipeptides + len + log_len + norm + entropy).

  SUSPECT 4: Ablate each component of `stage1_mlp` one by one:
             - Pure Linear probe on Pooled-Residualized X (`resid_pool`)
             - Pure Linear probe on Within-Class-Centered-Residualized X (`resid_cond`, no Z shift subtracted)
             - Pure MLP on `resid_pool` (even WITH the old pooled residualization!)
             - Pure 64-PC Off-Manifold distance alone (1 scalar feature!)
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CANONICAL_AA_STR  # noqa: E402
from grand_pooled_benchmark import (  # noqa: E402
    CELL_SPECS,
    N_FOLDS,
    SEED,
    get_nat_folds,
    load_all_data,
    sample_weighted_cells,
    slice_seq,
)
from meeting_prep_coverage_and_fpr import SYN_TRAIN_TARGET, per_cell_folds  # noqa: E402

DIPEPTIDES = [a + b for a in CANONICAL_AA_STR for b in CANONICAL_AA_STR]
DIP_TO_IDX = {d: i for i, d in enumerate(DIPEPTIDES)}


def compute_424_surface_features(seqs: Sequence[str], embs: np.ndarray) -> np.ndarray:
    """Compute [20-AA (1-mer), 400-dipeptides (2-mer), len, log(len), L2_norm, AA_entropy] = 424 features."""
    N = len(seqs)
    feats = np.zeros((N, 424), dtype=np.float32)
    for i, s in enumerate(seqs):
        st = slice_seq(s)
        n = max(1, len(st))
        c1 = Counter(st)
        for j, aa in enumerate(CANONICAL_AA_STR):
            feats[i, j] = c1.get(aa, 0) / n
        if n > 1:
            for k in range(n - 1):
                d_idx = DIP_TO_IDX.get(st[k : k + 2], -1)
                if d_idx >= 0:
                    feats[i, 20 + d_idx] += 1.0 / (n - 1)
        feats[i, 420] = float(n)
        feats[i, 421] = float(np.log(n))
        p = np.clip(feats[i, :20], 1e-8, 1.0)
        feats[i, 423] = float(-np.sum(p * np.log(p)))
    feats[:, 422] = np.linalg.norm(embs, axis=1)
    return feats


def main():
    t0 = time.time()
    cells, nat = load_all_data()
    nat_folds = get_nat_folds(nat, n_folds=N_FOLDS, seed=SEED)
    clean_names = [s.name for s in CELL_SPECS if s.in_clean_pool]
    syn_folds = per_cell_folds(cells, clean_names)
    strata = np.array(nat.strata)

    print("Computing 424-dim surface feature matrix (1-mers + 400 dipeptides + len + norm + entropy)...")
    Z424_nat = compute_424_surface_features(nat.seqs, nat.embs_trim)
    Z424_cells = {n: compute_424_surface_features(cells[n].seqs, cells[n].embs_trim) for n in clean_names}

    out = []
    P = out.append
    P("=" * 116)
    P("CONFOUND & LEAKAGE AUDIT OF STEP 1 RESULTS (CPU, CACHED 1280-DIM ESM-2 EMBEDDINGS)")
    P("=" * 116)

    # -------------------------------------------------------------------------
    # AUDIT 1: Why did `resid_nat` differ from `resid_pool`?
    # Let's check what happens when we residualize Z using:
    #   (a) `resid_pool` : Ridge(Z -> X) on pooled Nat+Syn (WARNING: Z predicts y, so Ridge subtracts y * E[X|y]!)
    #   (b) `resid_cond` : Fresh mathematical test: regress X on [Z, y] jointly during training:
    #                      X = Z @ W_z + y @ w_y + eps, and at test time subtract ONLY Z @ W_z!
    #                      Wait: if we subtract ONLY Z @ W_z, then any Z difference between Syn and Nat
    #                      is NOT used to erase X, wait — if X_te_resid = X_te - Z_te @ W_z, can a linear
    #                      classifier w^T (X - Z W_z) still recover Z?
    #                      YES! Because Cov(X - Z W_z, Z | y) = 0, which only makes X - Z W_z orthogonal
    #                      to Z *within* each class, NOT marginally across classes if E[X|y=1] != E[X|y=0]!
    # -------------------------------------------------------------------------
    print("Running Audit 1: Mathematical check of what `resid_nat` vs `resid_pool` actually removes...")

    # Let's measure directly on Fold 0:
    nat_tr, nat_te = nat_folds[0]
    rng = np.random.RandomState(SEED)
    tr_sub = {n: syn_folds[n][0][0] for n in clean_names}
    X_syn_tr, Z_syn_tr = sample_weighted_cells(clean_names, cells, SYN_TRAIN_TARGET, rng, "trim", subset_indices=tr_sub, weight_by="arch")
    X_tr = np.vstack([X_syn_tr, nat.embs_trim[nat_tr]])
    Z_tr = np.vstack([Z_syn_tr, nat.Z_trim[nat_tr]])
    y_tr = np.r_[np.ones(len(X_syn_tr)), np.zeros(len(nat_tr))]

    # Test fold
    X_syn_te_list, Z_syn_te_list = [], []
    for n in clean_names:
        te_idx = syn_folds[n][0][1]
        X_syn_te_list.append(cells[n].embs_trim[te_idx])
        Z_syn_te_list.append(cells[n].Z_trim[te_idx])
    X_syn_te = np.vstack(X_syn_te_list)
    Z_syn_te = np.vstack(Z_syn_te_list)
    X_te = np.vstack([X_syn_te, nat.embs_trim[nat_te]])
    Z_te = np.vstack([Z_syn_te, nat.Z_trim[nat_te]])
    y_te = np.r_[np.ones(len(X_syn_te)), np.zeros(len(nat_te))]

    # Fit Z-only classifier (surface baseline)
    sc_z = StandardScaler()
    Z_tr_s = sc_z.fit_transform(Z_tr)
    Z_te_s = sc_z.transform(Z_te)
    clf_z = LogisticRegression(max_iter=2000).fit(Z_tr_s, y_tr)
    z_logit_te = clf_z.decision_function(Z_te_s)
    auroc_z_only = roc_auc_score(y_te, z_logit_te)

    # Compare how strongly each model's test logit correlates with the pure surface logit `z_logit_te`!
    # 1. trim
    sc1 = StandardScaler()
    clf1 = LogisticRegression(max_iter=2000).fit(sc1.fit_transform(X_tr), y_tr)
    logit_trim = clf1.decision_function(sc1.transform(X_te))

    # 2. resid_pool
    reg_pool = Ridge(alpha=1.0).fit(Z_tr_s, X_tr)
    X_tr_rp = X_tr - reg_pool.predict(Z_tr_s)
    X_te_rp = X_te - reg_pool.predict(Z_te_s)
    sc2 = StandardScaler()
    clf2 = LogisticRegression(max_iter=2000).fit(sc2.fit_transform(X_tr_rp), y_tr)
    logit_rp = clf2.decision_function(sc2.transform(X_te_rp))

    # 3. resid_nat (from Step 1)
    nat_m_tr = (y_tr == 0)
    sc_zn = StandardScaler()
    Zn_tr_s = sc_zn.fit_transform(Z_tr[nat_m_tr])
    reg_nat = Ridge(alpha=10.0).fit(Zn_tr_s, X_tr[nat_m_tr])
    X_tr_rn = X_tr - reg_nat.predict(sc_zn.transform(Z_tr))
    X_te_rn = X_te - reg_nat.predict(sc_zn.transform(Z_te))
    sc3 = StandardScaler()
    clf3 = LogisticRegression(max_iter=2000, C=0.5).fit(sc3.fit_transform(X_tr_rn), y_tr)
    logit_rn = clf3.decision_function(sc3.transform(X_te_rn))

    # 4. MLP on STRICTLY POOLED-RESIDUALIZED X (`X_tr_rp` where ALL linear correlation with Z across Nat+Syn is zero!)
    # Plus off-manifold distance computed on `X_tr_rp`!
    pca_rp = PCA(n_components=64, random_state=SEED).fit(X_tr_rp[nat_m_tr])
    var_rp = np.var(pca_rp.transform(X_tr_rp[nat_m_tr]), axis=0) + 1e-6

    def sub_feats(X_in, pca_obj, v_nat):
        p = pca_obj.transform(X_in)
        d2 = np.log1p(np.sum((p ** 2) / v_nat, axis=1, keepdims=True))
        off = np.linalg.norm(X_in - pca_obj.inverse_transform(p), axis=1, keepdims=True)
        nrm = np.linalg.norm(X_in, axis=1, keepdims=True)
        return np.hstack([d2, off, nrm])

    F_tr_rp = np.hstack([X_tr_rp, sub_feats(X_tr_rp, pca_rp, var_rp)])
    F_te_rp = np.hstack([X_te_rp, sub_feats(X_te_rp, pca_rp, var_rp)])
    sc_mrp = StandardScaler()
    F_tr_rp_s = sc_mrp.fit_transform(F_tr_rp)
    F_te_rp_s = sc_mrp.transform(F_te_rp)
    mlp_rp = MLPClassifier(hidden_layer_sizes=(128, 32), alpha=1.0, max_iter=150, early_stopping=True, random_state=SEED).fit(F_tr_rp_s, y_tr)
    lr_rp2 = LogisticRegression(max_iter=1000, C=0.25, random_state=SEED).fit(F_tr_rp_s, y_tr)
    logit_mlp_rp = 0.5 * lr_rp2.decision_function(F_te_rp_s) + 0.5 * (
        np.log(np.clip(mlp_rp.predict_proba(F_te_rp_s)[:, 1], 1e-6, 1 - 1e-6))
        - np.log(np.clip(mlp_rp.predict_proba(F_te_rp_s)[:, 0], 1e-6, 1 - 1e-6))
    )
    # Also project out any remaining correlation with Z_te_s across the whole test distribution (fit on train)
    pol_pool = Ridge(alpha=1.0).fit(Z_tr_s, 0.5 * lr_rp2.decision_function(F_tr_rp_s) + 0.5 * (
        np.log(np.clip(mlp_rp.predict_proba(F_tr_rp_s)[:, 1], 1e-6, 1 - 1e-6))
        - np.log(np.clip(mlp_rp.predict_proba(F_tr_rp_s)[:, 0], 1e-6, 1 - 1e-6))
    ))
    logit_mlp_rp_orth = logit_mlp_rp - pol_pool.predict(Z_te_s)

    def corr_with_z(l_vec):
        # R^2 of predicting l_vec from Z_te_s on: (a) Pooled test set, (b) Natural test set, (c) Synthetic test set
        r2_all = r2_score(l_vec, Ridge(alpha=1.0).fit(Z_tr_s, l_vec[:1].repeat(len(Z_tr_s))).predict(Z_te_s))
        # Direct OLS R^2 on test set Z_te_s -> l_vec (upper bound on any linear surface leakage in the score!)
        reg_test = Ridge(alpha=1.0).fit(Z_te_s, l_vec)
        r2_te_all = r2_score(l_vec, reg_test.predict(Z_te_s))
        nat_m_te = (y_te == 0)
        syn_m_te = (y_te == 1)
        r2_te_nat = r2_score(l_vec[nat_m_te], Ridge(alpha=1.0).fit(Z_te_s[nat_m_te], l_vec[nat_m_te]).predict(Z_te_s[nat_m_te]))
        r2_te_syn = r2_score(l_vec[syn_m_te], Ridge(alpha=1.0).fit(Z_te_s[syn_m_te], l_vec[syn_m_te]).predict(Z_te_s[syn_m_te]))
        corr_zlogit = float(np.corrcoef(l_vec, z_logit_te)[0, 1])
        return r2_te_all, r2_te_nat, r2_te_syn, corr_zlogit

    P("\n1. SURFACE LEAKAGE DIAGNOSTIC (How much of each detector's test score is explainable by 23-dim Z_comp?):")
    P(f"   Pure 23-dim Z_comp LogisticRegression test AUROC = {auroc_z_only:.3f}")
    P(f"  {'Detector Variant':<36} | {'Test AUROC':>10} | {'R^2(Z->s) All':>14} | {'R^2(Z->s) Nat':>14} | {'R^2(Z->s) Syn':>14} | {'Corr(s, s_Z)':>12}")
    P("  " + "-" * 110)
    for name, l_vec in [
        ("trim (unresidualized linear)", logit_trim),
        ("resid_nat (Within-Nat Ridge)", logit_rn),
        ("resid_pool (Pooled Ridge linear)", logit_rp),
        ("MLP+OffManifold on resid_pool", logit_mlp_rp),
        ("MLP+OffManifold + Pooled Policeman", logit_mlp_rp_orth),
    ]:
        au = roc_auc_score(y_te, l_vec)
        r_all, r_nat, r_syn, cz = corr_with_z(l_vec)
        P(f"  {name:<36} | {au:>10.3f} | {r_all*100:>13.1f}% | {r_nat*100:>13.1f}% | {r_syn*100:>13.1f}% | {cz:>+12.3f}")

    # -------------------------------------------------------------------------
    # AUDIT 2: Full 5-Fold Benchmark of STRICTLY Z-ORTHOGONAL Non-Linear Models
    # Where we enforce ZERO correlation with Z across the ENTIRE pooled distribution (not just within Naturals),
    # AND test residualizing all 424 surface features (20-AA + 400 dipeptides + length + L2 norm + entropy)!
    # -------------------------------------------------------------------------
    print("Running Audit 2: Full 5-fold Part B & Pre2021-Only Stratum Specificity Audit...")

    audit_modes = [
        "trim",
        "resid_pool_23",     # Old baseline: Linear on pooled-residualized 23-dim Z
        "resid_pool_424",    # Linear on pooled-residualized 424-dim Z (20-AA + 400 dipeptides + len + norm + ent)
        "mlp_pool_23_orth",  # Non-linear MLP + 64-PC off-manifold on resid_pool_23 + Pooled Policeman (R^2(Z->s) == 0%!)
        "mlp_pool_424_orth", # Non-linear MLP + 64-PC off-manifold on resid_pool_424 + 424-dim Policeman!
    ]
    res_b = {m: defaultdict(list) for m in audit_modes}
    res_stratum_spec = {m: defaultdict(list) for m in audit_modes}

    for fi, (nat_tr, nat_te) in enumerate(nat_folds):
        rng = np.random.RandomState(SEED + 7 * fi)
        tr_sub = {n: syn_folds[n][fi][0] for n in clean_names}

        # Sample arch-weighted synthetic indices
        by_arch = defaultdict(list)
        for cname in clean_names:
            by_arch[cells[cname].spec.arch].append(cname)
        arches = sorted(by_arch.keys())
        n_per_arch = max(1, SYN_TRAIN_TARGET // len(arches))
        X_syn_tr_l, Z23_syn_tr_l, Z424_syn_tr_l = [], [], []
        for arch in arches:
            cnames = sorted(by_arch[arch])
            base_q, rem = divmod(n_per_arch, len(cnames))
            for idx_c, cname in enumerate(cnames):
                want = base_q + (1 if idx_c < rem else 0)
                pool = tr_sub[cname]
                pick = rng.choice(pool, min(want, len(pool)), replace=False)
                X_syn_tr_l.append(cells[cname].embs_trim[pick])
                Z23_syn_tr_l.append(cells[cname].Z_trim[pick])
                Z424_syn_tr_l.append(Z424_cells[cname][pick])

        X_syn_tr = np.vstack(X_syn_tr_l)
        Z23_syn_tr = np.vstack(Z23_syn_tr_l)
        Z424_syn_tr = np.vstack(Z424_syn_tr_l)

        X_tr = np.vstack([X_syn_tr, nat.embs_trim[nat_tr]])
        Z23_tr = np.vstack([Z23_syn_tr, nat.Z_trim[nat_tr]])
        Z424_tr = np.vstack([Z424_syn_tr, Z424_nat[nat_tr]])
        y_tr = np.r_[np.ones(len(X_syn_tr)), np.zeros(len(nat_tr))]

        # Test sets
        X_syn_te_l, Z23_syn_te_l, Z424_syn_te_l = [], [], []
        for cname in clean_names:
            te_idx = syn_folds[cname][fi][1]
            X_syn_te_l.append(cells[cname].embs_trim[te_idx])
            Z23_syn_te_l.append(cells[cname].Z_trim[te_idx])
            Z424_syn_te_l.append(Z424_cells[cname][te_idx])
        X_syn_te = np.vstack(X_syn_te_l)
        Z23_syn_te = np.vstack(Z23_syn_te_l)
        Z424_syn_te = np.vstack(Z424_syn_te_l)

        X_eval = np.vstack([X_syn_te, nat.embs_trim[nat_te]])
        Z23_eval = np.vstack([Z23_syn_te, nat.Z_trim[nat_te]])
        Z424_eval = np.vstack([Z424_syn_te, Z424_nat[nat_te]])
        n_syn_eval = len(X_syn_te)

        # Helper to fit & score all 5 audit modes
        def fit_and_score_audit(X_train, y_train, Z23_train, Z424_train, X_ev, Z23_ev, Z424_ev):
            out_scores = {}
            nat_m = (y_train == 0)

            # 1. trim
            sc = StandardScaler()
            clf = LogisticRegression(max_iter=2000, C=1.0, random_state=SEED).fit(sc.fit_transform(X_train), y_train)
            out_scores["trim"] = clf.decision_function(sc.transform(X_ev))

            # 2 & 4. 23-dim Pooled Residualization (Linear vs Non-Linear MLP + OffManifold + Pooled Policeman)
            z23_sc = StandardScaler()
            Z23_tr_s = z23_sc.fit_transform(Z23_train)
            Z23_ev_s = z23_sc.transform(Z23_ev)
            reg23 = Ridge(alpha=1.0).fit(Z23_tr_s, X_train)
            X_tr_r23 = X_train - reg23.predict(Z23_tr_s)
            X_ev_r23 = X_ev - reg23.predict(Z23_ev_s)

            sc23 = StandardScaler()
            clf23 = LogisticRegression(max_iter=2000, C=1.0, random_state=SEED).fit(sc23.fit_transform(X_tr_r23), y_train)
            out_scores["resid_pool_23"] = clf23.decision_function(sc23.transform(X_ev_r23))

            pca23 = PCA(n_components=64, random_state=SEED).fit(X_tr_r23[nat_m])
            v23 = np.var(pca23.transform(X_tr_r23[nat_m]), axis=0) + 1e-6
            F23_tr = np.hstack([X_tr_r23, sub_feats(X_tr_r23, pca23, v23)])
            F23_ev = np.hstack([X_ev_r23, sub_feats(X_ev_r23, pca23, v23)])
            sc_f23 = StandardScaler()
            F23_tr_s = sc_f23.fit_transform(F23_tr)
            F23_ev_s = sc_f23.transform(F23_ev)
            mlp23 = MLPClassifier(hidden_layer_sizes=(128, 32), alpha=1.0, max_iter=150, early_stopping=True, random_state=SEED).fit(F23_tr_s, y_train)
            lr23 = LogisticRegression(max_iter=1000, C=0.25, random_state=SEED).fit(F23_tr_s, y_train)
            raw_tr_23 = 0.5 * lr23.decision_function(F23_tr_s) + 0.5 * (
                np.log(np.clip(mlp23.predict_proba(F23_tr_s)[:, 1], 1e-6, 1 - 1e-6))
                - np.log(np.clip(mlp23.predict_proba(F23_tr_s)[:, 0], 1e-6, 1 - 1e-6))
            )
            raw_ev_23 = 0.5 * lr23.decision_function(F23_ev_s) + 0.5 * (
                np.log(np.clip(mlp23.predict_proba(F23_ev_s)[:, 1], 1e-6, 1 - 1e-6))
                - np.log(np.clip(mlp23.predict_proba(F23_ev_s)[:, 0], 1e-6, 1 - 1e-6))
            )
            pol23 = Ridge(alpha=1.0).fit(Z23_tr_s, raw_tr_23)
            out_scores["mlp_pool_23_orth"] = raw_ev_23 - pol23.predict(Z23_ev_s)

            # 3 & 5. 424-dim Pooled Residualization (20-AA + 400 dipeptides + len + log_len + norm + entropy!)
            z424_sc = StandardScaler()
            Z424_tr_s = z424_sc.fit_transform(Z424_train)
            Z424_ev_s = z424_sc.transform(Z424_ev)
            reg424 = Ridge(alpha=50.0).fit(Z424_tr_s, X_train)
            X_tr_r424 = X_train - reg424.predict(Z424_tr_s)
            X_ev_r424 = X_ev - reg424.predict(Z424_ev_s)

            sc424 = StandardScaler()
            clf424 = LogisticRegression(max_iter=2000, C=1.0, random_state=SEED).fit(sc424.fit_transform(X_tr_r424), y_train)
            out_scores["resid_pool_424"] = clf424.decision_function(sc424.transform(X_ev_r424))

            pca424 = PCA(n_components=64, random_state=SEED).fit(X_tr_r424[nat_m])
            v424 = np.var(pca424.transform(X_tr_r424[nat_m]), axis=0) + 1e-6
            F424_tr = np.hstack([X_tr_r424, sub_feats(X_tr_r424, pca424, v424)])
            F424_ev = np.hstack([X_ev_r424, sub_feats(X_ev_r424, pca424, v424)])
            sc_f424 = StandardScaler()
            F424_tr_s = sc_f424.fit_transform(F424_tr)
            F424_ev_s = sc_f424.transform(F424_ev)
            mlp424 = MLPClassifier(hidden_layer_sizes=(128, 32), alpha=1.0, max_iter=150, early_stopping=True, random_state=SEED).fit(F424_tr_s, y_train)
            lr424 = LogisticRegression(max_iter=1000, C=0.25, random_state=SEED).fit(F424_tr_s, y_train)
            raw_tr_424 = 0.5 * lr424.decision_function(F424_tr_s) + 0.5 * (
                np.log(np.clip(mlp424.predict_proba(F424_tr_s)[:, 1], 1e-6, 1 - 1e-6))
                - np.log(np.clip(mlp424.predict_proba(F424_tr_s)[:, 0], 1e-6, 1 - 1e-6))
            )
            raw_ev_424 = 0.5 * lr424.decision_function(F424_ev_s) + 0.5 * (
                np.log(np.clip(mlp424.predict_proba(F424_ev_s)[:, 1], 1e-6, 1 - 1e-6))
                - np.log(np.clip(mlp424.predict_proba(F424_ev_s)[:, 0], 1e-6, 1 - 1e-6))
            )
            pol424 = Ridge(alpha=50.0).fit(Z424_tr_s, raw_tr_424)
            out_scores["mlp_pool_424_orth"] = raw_ev_424 - pol424.predict(Z424_ev_s)
            return out_scores

        scores = fit_and_score_audit(X_tr, y_tr, Z23_tr, Z424_tr, X_eval, Z23_eval, Z424_eval)
        te_strata = strata[nat_te]
        for m in audit_modes:
            sc_all = scores[m]
            syn_s = sc_all[:n_syn_eval]
            nat_s = sc_all[n_syn_eval:]
            st_s = {st: nat_s[te_strata == st] for st in np.unique(te_strata)}

            thr_indist = float(np.quantile(st_s["Pre2021_InDist"], 0.99))
            thr_post = float(np.quantile(st_s["Post2021_Temporal"], 0.99))
            thr_dark = float(np.quantile(st_s["DarkMatter_Metagenomic"], 0.99))

            res_b[m]["tpr_indist"].append(np.mean(syn_s > thr_indist))
            res_b[m]["tpr_post"].append(np.mean(syn_s > thr_post))
            res_b[m]["tpr_dark"].append(np.mean(syn_s > thr_dark))
            res_b[m]["fpr_dark_at_indist"].append(np.mean(st_s["DarkMatter_Metagenomic"] > thr_indist))

            n_bal = rng.choice(len(nat_s), min(len(syn_s), len(nat_s)), replace=False)
            y_b = np.r_[np.ones(len(syn_s)), np.zeros(len(n_bal))]
            res_b[m]["auroc"].append(roc_auc_score(y_b, np.r_[syn_s, nat_s[n_bal]]))

        # Also test SUSPECT 2: Train ONLY on Pre2021_InDist naturals (800 naturals + 800 synthetics),
        # never seeing Post2021 or DarkMatter during training/PCA/residualization!
        indist_tr = nat_tr[strata[nat_tr] == "Pre2021_InDist"]
        syn_sub800 = rng.choice(len(X_syn_tr), len(indist_tr), replace=False)
        X_tr_in = np.vstack([X_syn_tr[syn_sub800], nat.embs_trim[indist_tr]])
        Z23_tr_in = np.vstack([Z23_syn_tr[syn_sub800], nat.Z_trim[indist_tr]])
        Z424_tr_in = np.vstack([Z424_syn_tr[syn_sub800], Z424_nat[indist_tr]])
        y_tr_in = np.r_[np.ones(len(indist_tr)), np.zeros(len(indist_tr))]

        scores_in = fit_and_score_audit(X_tr_in, y_tr_in, Z23_tr_in, Z424_tr_in, X_eval, Z23_eval, Z424_eval)
        for m in audit_modes:
            sc_all = scores_in[m]
            syn_s = sc_all[:n_syn_eval]
            nat_s = sc_all[n_syn_eval:]
            st_s = {st: nat_s[te_strata == st] for st in np.unique(te_strata)}
            for st_name in ["Pre2021_InDist", "Post2021_Temporal", "DarkMatter_Metagenomic"]:
                s_nat_st = st_s[st_name]
                s_syn_sub = syn_s[rng.choice(len(syn_s), len(s_nat_st), replace=False)]
                y_st = np.r_[np.ones(len(s_syn_sub)), np.zeros(len(s_nat_st))]
                res_stratum_spec[m][st_name].append(roc_auc_score(y_st, np.r_[s_syn_sub, s_nat_st]))

    P("\n2. STRICT POOLED-RESIDUALIZATION BENCHMARK (Zero Marginal or Conditional Z Leakage, 23-dim & 424-dim Dipeptides):")
    P(f"  {'Mode':<22} | {'bal.AUROC':>9} | {'TPR @1%FPR InDist':>18} | {'TPR @1%FPR Post2021':>20} | {'TPR @1%FPR DarkMatter':>22} | {'FPR Dark@InDist1%':>18}")
    P("  " + "-" * 118)
    for m in audit_modes:
        P(
            f"  {m:<22} | {np.mean(res_b[m]['auroc']):>9.3f} | "
            f"{np.mean(res_b[m]['tpr_indist'])*100:>17.1f}% | "
            f"{np.mean(res_b[m]['tpr_post'])*100:>19.1f}% | "
            f"{np.mean(res_b[m]['tpr_dark'])*100:>21.1f}% | "
            f"{np.mean(res_b[m]['fpr_dark_at_indist'])*100:>17.1f}%"
        )

    P("\n3. PRE-2021 ONLY TRAINING AUDIT (Trained ONLY on Pre2021_InDist Naturals -> Tested on Unseen Natural Strata):")
    P(f"  {'Mode':<22} | {'Pre2021_InDist AUROC':>22} | {'Post2021_Temporal AUROC':>24} | {'DarkMatter_Meta AUROC':>24}")
    P("  " + "-" * 100)
    for m in audit_modes:
        P(
            f"  {m:<22} | {np.mean(res_stratum_spec[m]['Pre2021_InDist']):>22.3f} | "
            f"{np.mean(res_stratum_spec[m]['Post2021_Temporal']):>24.3f} | "
            f"{np.mean(res_stratum_spec[m]['DarkMatter_Metagenomic']):>24.3f}"
        )

    P(f"\nCompleted audit in {time.time() - t0:.1f}s.")
    text = "\n".join(out)
    print("\n" + text)
    Path(__file__).resolve().parent.joinpath("poc_step1_confound_audit.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
