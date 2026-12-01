#!/usr/bin/env python3
"""Apples-to-Apples Confounder & Shortcut Forensics: v2.7 vs v3 (Run 4) + Wave 7.1 / MF-v3 Dataset Check.

Compares `logit_v27_base_ens` (v2.7 reference) vs `logit_v27_head16_ens` (v3 fixed Stage-A ensemble)
and `logit_v27_head16_best` on the EXACT same 4,800 OOF eval naturals, 6,126 OOF Part-B eval synthetics,
and 2,522 Clean W5.5 holdout synthetics, plus audits the new Wave 7.1 synthetics and
`natural_matched_family_v3_w71.fasta` pool.

Outputs:
  - `round2/v3_confounders_forensics_report.txt`
  - `round2/v3_confounders_forensics_summary.json`
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import csv
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import ks_2samp, pearsonr, spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROUND2_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND2_DIR.parent
if str(ROUND2_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND2_DIR))

import audit_full_dataset_confounders as afc  # noqa: E402
from common import is_valid_synthetic_seq, parse_fasta  # noqa: E402
from construct_normalizer import normalize_construct_seq  # noqa: E402
from train_pertoken_detector import load_pertoken_benchmark_sequences  # noqa: E402

SEED = 42
IDX_ALL = list(range(0, 22)) + list(range(24, 86)) + list(range(90, 102))
IDX_AA = list(range(0, 20))
FI_MAP = {n: i for i, n in enumerate(afc.SCALAR_FEAT_NAMES)}


def partial_resid(vec: np.ndarray, length_vec: np.ndarray) -> np.ndarray:
    L = np.column_stack([length_vec, np.log(np.maximum(1.0, length_vec)), 1.0 / np.maximum(1.0, length_vec)])
    sc = StandardScaler()
    Ls = sc.fit_transform(L)
    reg = Ridge(alpha=1.0).fit(Ls, vec)
    return vec - reg.predict(Ls)


def oof_r2_pair(X_in: np.ndarray, y_in: np.ndarray) -> Tuple[float, float]:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    qs = np.quantile(y_in, [0.2, 0.4, 0.6, 0.8])
    bins = np.digitize(y_in, qs)
    p_lr = np.zeros(len(y_in), dtype=np.float64)
    p_hg = np.zeros(len(y_in), dtype=np.float64)
    for tr, te in skf.split(X_in, bins):
        sc = StandardScaler()
        Xtr = sc.fit_transform(X_in[tr])
        Xte = sc.transform(X_in[te])
        p_lr[te] = Ridge(alpha=50.0).fit(Xtr, y_in[tr]).predict(Xte)
        p_hg[te] = HistGradientBoostingRegressor(
            max_iter=150, max_depth=5, learning_rate=0.06, min_samples_leaf=25, random_state=SEED
        ).fit(X_in[tr], y_in[tr]).predict(X_in[te])
    return float(r2_score(y_in, p_lr)), float(r2_score(y_in, p_hg))


def main() -> None:
    t0 = time.time()
    out: List[str] = []
    P = out.append
    summary: Dict[str, Any] = {}

    P("=" * 122)
    P("v2.7 vs v3 (RUN 4 FIXED) CONFOUNDER & SHORTCUT FORENSICS + WAVE 7.1 / MF-v3 DATASET AUDIT")
    P("=" * 122)

    # =========================================================================
    # 1. WAVE 7.1 & NATURAL_MATCHED_FAMILY_V3_W71 DATASET CHECK
    # =========================================================================
    print("[1/5] Auditing Wave 7.1 synthetics and natural_matched_family_v3_w71.fasta...")
    nat12_recs = [(afc.extract_stratum(h), s) for h, s in parse_fasta(ROUND2_DIR / "natural_strata_12k.fasta") if is_valid_synthetic_seq(s)]
    mf3_recs = [(afc.extract_stratum(h), s) for h, s in parse_fasta(ROUND2_DIR / "natural_matched_family_v3_w71.fasta") if is_valid_synthetic_seq(s)]
    aux26_recs = [(afc.extract_stratum(h), s) for h, s in parse_fasta(ROUND2_DIR / "natural_aux_hardmine_v26.fasta") if is_valid_synthetic_seq(s)]

    w71_dir = REPO_ROOT / "sequences_wave71_filtered"
    w71_recs = []
    for fp in sorted(w71_dir.glob("*.fasta")):
        cell = afc.canonical_cell_name(fp.stem.replace("w71_", ""))
        cond = afc.infer_conditioning(fp.stem)
        for h, s in parse_fasta(fp):
            w71_recs.append((cell, cond, h, s, is_valid_synthetic_seq(s)))

    w71_valid = [r for r in w71_recs if r[4]]
    X_n12, _, _, _, _, _, _ = afc.extract_features_parallel([s for _, s in nat12_recs])
    X_mf3, _, _, _, _, _, _ = afc.extract_features_parallel([s for _, s in mf3_recs])
    X_a26, _, _, _, _, _, _ = afc.extract_features_parallel([s for _, s in aux26_recs])
    X_w71, _, _, _, _, _, _ = afc.extract_features_parallel([r[3] for r in w71_valid])

    st_n12 = np.array([st for st, _ in nat12_recs])
    st_mf3 = np.array([st for st, _ in mf3_recs])
    st_a26 = np.array([st for st, _ in aux26_recs])

    # Hygiene check for W7.1 + MF-v3
    n12_set = {s for _, s in nat12_recs}
    mf3_set = {s for _, s in mf3_recs}
    w71_set = {r[3] for r in w71_valid}
    w71_trim_set = {afc.trim_seq(normalize_construct_seq(r[3])) for r in w71_valid}
    n12_trim_set = {afc.trim_seq(normalize_construct_seq(s)) for _, s in nat12_recs}

    P("\n1. WAVE 7.1 & UNIFIED MATCHED-FAMILY NATURAL POOL (`natural_matched_family_v3_w71.fasta`) AUDIT:")
    P(f"  W7.1 filtered: {len(w71_recs)} raw, {len(w71_valid)} valid ({100*len(w71_valid)/max(1,len(w71_recs)):.1f}%), unique={len(w71_set)} (dups={len(w71_valid)-len(w71_set)}), W71∩Nat12k exact={len(w71_set & n12_set)}, trim={len(w71_trim_set & n12_trim_set)}")
    P(f"  MF_v3_w71 nat: {len(mf3_recs)} valid, unique={len(mf3_set)}, MF3∩Nat12k exact={len(mf3_set & n12_set)}")
    P(f"  W7.1 Length vs Nat12k: med={np.median(X_w71[:,20]):.0f} (IQR {np.quantile(X_w71[:,20],0.25):.0f}-{np.quantile(X_w71[:,20],0.75):.0f}) vs Nat12k 235 (144-345), KS={ks_2samp(X_w71[:,20], X_n12[:,20]).statistic:.3f}, L-AUC={afc.discrete_length_auroc(X_w71[:,20], X_n12[:,20]):.3f}")

    # Compare MF_v3_w71 vs Nat12k per stratum + overall!
    rng = np.random.RandomState(SEED)
    r_mf_all = afc.cv_eval_classifier(
        X_mf3[rng.choice(len(X_mf3), 6000, replace=False)][:, IDX_ALL],
        X_n12[rng.choice(len(X_n12), 6000, replace=False)][:, IDX_ALL],
        model_kind="hgb",
    )
    r_w71_all = afc.cv_eval_classifier(
        X_w71[rng.choice(len(X_w71), min(6000, len(X_w71)), replace=False)][:, IDX_ALL],
        X_n12[:, IDX_ALL],
        model_kind="hgb",
    )
    P(f"  MF_v3_w71 vs Nat12k (96d Trimmed HGB): AUROC={r_mf_all['auroc']:.3f} (was 0.620 for old MatchedV3)")
    P(f"  W7.1 Syn vs Nat12k  (96d Trimmed HGB): AUROC={r_w71_all['auroc']:.3f} (@1%Pool={100*r_w71_all['tpr1_pool']:.1f}%)")
    P("\n  Training Natural Composition by Stratum (`MF_v3_w71` vs `Nat12k` — checking DarkMatter GC/surface drift!):")
    P(f"  {'Pool : Stratum':<34} | {'N':>6} | {'GC_axis':>7} | {'K/KR':>6} | {'Cys0%':>6} | {'Met0%':>6} | {'E+K+A':>6} | {'Ent':>5} | {'TM>=1.6':>7} | {'HGB vs N12':>10}")
    P("  " + "-" * 114)
    for st in ["DarkMatter_Metagenomic", "Pre2021_InDist", "Post2021_Temporal", "Excised_Domains"]:
        for pname, Xarr, starr in [("Nat12k", X_n12, st_n12), ("AuxV26", X_a26, st_a26), ("MF_v3_w71", X_mf3, st_mf3)]:
            sub = Xarr[starr == st]
            if pname == "Nat12k":
                h_au = 0.500
            else:
                ia = rng.choice(len(sub), min(3000, len(sub)), replace=False)
                h_au = afc.cv_eval_classifier(sub[ia][:, IDX_ALL], X_n12[st_n12 == st][:, IDX_ALL], model_kind="hgb")["auroc"]
            P(
                f"  {pname + ':' + st[:20]:<34} | {len(sub):>6d} | {np.mean(sub[:,FI_MAP['gc_axis']]):>+7.4f} | "
                f"{np.mean(sub[:,FI_MAP['ratio_K_KR']]):>6.3f} | {100*np.mean(sub[:,FI_MAP['cys_zero']]):>5.1f}% | "
                f"{100*np.mean(sub[:,FI_MAP['int_met_zero']]):>5.1f}% | {100*np.mean(sub[:,FI_MAP['eka_frac']]):>5.1f}% | "
                f"{np.mean(sub[:,FI_MAP['shannon_ent']]):>5.2f} | {100*np.mean(sub[:,FI_MAP['tm_ge16']]):>6.1f}% | {h_au:>10.3f}"
            )

    # =========================================================================
    # 2. LOAD & JOIN v3 OOF PREDICTIONS (BOTH v27_base_ens AND v3 head16_ens!)
    # =========================================================================
    print("[2/5] Loading and joining oof_predictions_v3.tsv (v2.7 vs v3 on identical 4,800 nat + 6,126 syn)...")
    pb_cells, pb_nat = load_pertoken_benchmark_sequences(
        natural_fasta=ROUND2_DIR / "natural_strata_12k.fasta",
        wave5_dir=REPO_ROOT / "sequences_wave5_filtered",
    )

    on_seqs, on_st, on_fold = [], [], []
    on_v27, on_v3, on_v3b, on_trim = [], [], [], []
    on_fp_v27, on_fp_v3 = [], []
    on_thr_v27, on_thr_v3 = [], []

    os_seqs, os_cell, os_cond, os_fold = [], [], [], []
    os_v27, os_v3, os_v3b, os_trim = [], [], [], []
    os_tp_v27, os_tp_v3 = [], []

    with open(ROUND2_DIR / "oof_predictions_v3.tsv") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            li = int(row["local_idx"])
            lv27 = float(row["logit_v27_base_ens"])
            lv3 = float(row["logit_v27_head16_ens"])
            lv3b = float(row["logit_v27_head16_best"])
            ltr = float(row["logit_trim"])
            p27 = int(row["pred_1pct_v27_base_ens"])
            p3 = int(row["pred_1pct_v27_head16_ens"])
            if row["kind"] == "natural":
                seq = pb_nat.seqs[li]
                assert len(seq) == int(row["raw_len"])
                on_seqs.append(seq)
                on_st.append(row["source"])
                on_fold.append(int(row["fold"]))
                on_v27.append(lv27)
                on_v3.append(lv3)
                on_v3b.append(lv3b)
                on_trim.append(ltr)
                on_fp_v27.append(p27)
                on_fp_v3.append(p3)
                on_thr_v27.append(float(row["fold_thr_1pct_v27_base_ens"]))
                on_thr_v3.append(float(row["fold_thr_1pct_v27_head16_ens"]))
            else:
                seq = pb_cells[row["source"]].seqs[li]
                assert len(seq) == int(row["raw_len"])
                os_seqs.append(seq)
                os_cell.append(row["source"])
                os_cond.append(row["conditioning"])
                os_fold.append(int(row["fold"]))
                os_v27.append(lv27)
                os_v3.append(lv3)
                os_v3b.append(lv3b)
                os_trim.append(ltr)
                os_tp_v27.append(p27)
                os_tp_v3.append(p3)

    X_on, _, _, _, _, _, _ = afc.extract_features_parallel(on_seqs)
    X_os, _, _, _, _, _, _ = afc.extract_features_parallel(os_seqs)
    st_on = np.array(on_st)
    fold_on = np.array(on_fold)
    cond_os = np.array(os_cond)
    cell_os = np.array(os_cell)

    y_on_27 = np.array(on_v27)
    y_on_3 = np.array(on_v3)
    y_on_3b = np.array(on_v3b)
    y_on_tr = np.array(on_trim)
    fp_27 = np.array(on_fp_v27, dtype=bool)
    fp_3 = np.array(on_fp_v3, dtype=bool)
    # Also compute InDist-1%-threshold FPs per fold (matching Dark@InD1%!)
    fp_ind_27 = np.zeros(len(y_on_27), dtype=bool)
    fp_ind_3 = np.zeros(len(y_on_3), dtype=bool)
    for f in sorted(set(on_fold)):
        mf = fold_on == f
        m_ind = mf & (st_on == "Pre2021_InDist")
        t27 = float(np.quantile(y_on_27[m_ind], 0.99))
        t3 = float(np.quantile(y_on_3[m_ind], 0.99))
        fp_ind_27[mf] = y_on_27[mf] > t27
        fp_ind_3[mf] = y_on_3[mf] > t3

    y_os_27 = np.array(os_v27)
    y_os_3 = np.array(os_v3)
    y_os_3b = np.array(os_v3b)
    tp_27 = np.array(os_tp_v27, dtype=bool)
    tp_3 = np.array(os_tp_v3, dtype=bool)

    # =========================================================================
    # 3. SURFACE-PREDICTABLE VARIANCE R^2: v2.7 vs v3!
    # =========================================================================
    print("[3/5] Computing 5-fold surface-predictable R^2 for v2.7 vs v3 (pooled, nat-only, syn-only, per-stratum)...")
    P("\n" + "=" * 122)
    P("2. SURFACE-PREDICTABLE LOGIT VARIANCE R^2 (96d TRIMMED FEATURES -> DETECTOR LOGIT, 5-FOLD CV): v2.7 vs v3")
    P("=" * 122)

    X_pool_all = np.vstack([X_on[:, IDX_ALL], X_os[:, IDX_ALL]])
    r2_table = []
    for label, yn, ys in [
        ("trim (baseline)", y_on_tr, np.array(os_trim)),
        ("v27_base_ens (v2.7)", y_on_27, y_os_27),
        ("v3_head16_best", y_on_3b, y_os_3b),
        ("v3_head16_ens (v3)", y_on_3, y_os_3),
    ]:
        rp_lr, rp_hg = oof_r2_pair(X_pool_all, np.r_[yn, ys])
        rn_lr, rn_hg = oof_r2_pair(X_on[:, IDX_ALL], yn)
        rs_lr, rs_hg = oof_r2_pair(X_os[:, IDX_ALL], ys)
        r2_table.append({
            "model": label,
            "pool_ridge": round(rp_lr, 4), "pool_hgb": round(rp_hg, 4),
            "nat_ridge": round(rn_lr, 4), "nat_hgb": round(rn_hg, 4),
            "syn_ridge": round(rs_lr, 4), "syn_hgb": round(rs_hg, 4),
        })
        P(
            f"  {label:<22} | Pooled: Ridge={100*rp_lr:>5.1f}% HGB={100*rp_hg:>5.1f}% | "
            f"Nat-only: Ridge={100*rn_lr:>5.1f}% HGB={100*rn_hg:>5.1f}% | "
            f"Syn-only: Ridge={100*rs_lr:>5.1f}% HGB={100*rs_hg:>5.1f}%"
        )
    summary["r2_comparison"] = r2_table

    # Per-stratum Nat-only surface R^2
    P("\n  Per-Stratum Natural-Only Surface R^2 (HGB, v2.7 vs v3):")
    for st in ["Pre2021_InDist", "Post2021_Temporal", "DarkMatter_Metagenomic", "Excised_Domains"]:
        m = st_on == st
        _, h27 = oof_r2_pair(X_on[m][:, IDX_ALL], y_on_27[m])
        _, h3 = oof_r2_pair(X_on[m][:, IDX_ALL], y_on_3[m])
        P(f"    {st:<24}: v2.7 HGB R^2={100*h27:>5.1f}%  ->  v3 HGB R^2={100*h3:>5.1f}%  (delta={100*(h3-h27):>+5.1f}pp)")

    # =========================================================================
    # 4. LENGTH-CONTROLLED PARTIAL CORRELATIONS: v2.7 vs v3!
    # =========================================================================
    print("[4/5] Comparing length-controlled partial Spearman correlations (v2.7 vs v3)...")
    P("\n" + "=" * 122)
    P("3. LENGTH-CONTROLLED PARTIAL SPEARMAN CORRELATIONS (AFTER REMOVING L, log L, 1/L): v2.7 -> v3 SHIFT")
    P("=" * 122)

    yn27_r = partial_resid(y_on_27, X_on[:, 21])
    yn3_r = partial_resid(y_on_3, X_on[:, 21])
    ys27_r = partial_resid(y_os_27, X_os[:, 21])
    ys3_r = partial_resid(y_os_3, X_os[:, 21])

    pcorr_rows = []
    for fi in IDX_ALL:
        fn = afc.SCALAR_FEAT_NAMES[fi]
        if fn in ("raw_len", "trim_len"):
            continue
        if np.std(X_on[:, fi]) < 1e-9 or np.std(X_os[:, fi]) < 1e-9:
            continue
        xn_r = partial_resid(X_on[:, fi], X_on[:, 21])
        xs_r = partial_resid(X_os[:, fi], X_os[:, 21])
        rn27 = float(spearmanr(xn_r, yn27_r).statistic)
        rn3 = float(spearmanr(xn_r, yn3_r).statistic)
        rs27 = float(spearmanr(xs_r, ys27_r).statistic)
        rs3 = float(spearmanr(xs_r, ys3_r).statistic)
        pcorr_rows.append({
            "name": fn,
            "rn27": rn27, "rn3": rn3, "d_abs_rn": abs(rn3) - abs(rn27),
            "rs27": rs27, "rs3": rs3, "d_abs_rs": abs(rs3) - abs(rs27),
            "same_v3": (rn3 * rs3) > 0,
            "max_abs_n": max(abs(rn27), abs(rn3)),
        })

    pcorr_rows.sort(key=lambda r: -r["max_abs_n"])
    P(f"  {'Feature':<22} | {'Nat ρ v27':>9} | {'Nat ρ v3':>9} | {'Δ|ρ_Nat|':>8} | {'Syn ρ v27':>9} | {'Syn ρ v3':>9} | {'Δ|ρ_Syn|':>8} | {'Status'}")
    P("  " + "-" * 106)
    for r in pcorr_rows[:28]:
        st_lbl = ""
        if r["d_abs_rn"] <= -0.025:
            st_lbl = "IMPROVED"
        elif r["d_abs_rn"] >= 0.025:
            st_lbl = "WORSE!"
        elif r["same_v3"] and abs(r["rn3"]) >= 0.08 and abs(r["rs3"]) >= 0.08:
            st_lbl = "persists"
        P(
            f"  {r['name']:<22} | {r['rn27']:>+9.3f} | {r['rn3']:>+9.3f} | {r['d_abs_rn']:>+8.3f} | "
            f"{r['rs27']:>+9.3f} | {r['rs3']:>+9.3f} | {r['d_abs_rs']:>+8.3f} | {st_lbl}"
        )
    summary["partial_corr_shift"] = pcorr_rows[:28]

    # Raw length correlation comparison (signal accumulation)
    P(
        f"\n  Raw length correlation (evidence accumulation): "
        f"Nat ρ(L,logit) {spearmanr(X_on[:,21], y_on_27).statistic:+.3f} -> {spearmanr(X_on[:,21], y_on_3).statistic:+.3f} | "
        f"Syn ρ(L,logit) {spearmanr(X_os[:,21], y_os_27).statistic:+.3f} -> {spearmanr(X_os[:,21], y_os_3).statistic:+.3f}"
    )

    # =========================================================================
    # 5. WHY DID DARKMATTER FPR JUMP FROM 1.92% -> 2.83% (@InD1%)?!
    # =========================================================================
    print("[5/5] Diagnosing DarkMatter FP jump (1.92% -> 2.83%) and W5.5 holdout shifts...")
    P("\n" + "=" * 122)
    P("4. DIAGNOSING THE DARKMATTER FP JUMP (`Dark@InD1%`: 1.92% -> 2.83%) & NATURAL FP CHURN (v2.7 vs v3)")
    P("=" * 122)

    # Stratum calibration table
    P(f"  {'Stratum':<24} | {'v27 med':>7} | {'v3 med':>7} | {'Δmed':>6} | {'v27 q99':>7} | {'v3 q99':>7} | {'Δq99':>6} | {'FP@Pool1% 27->3':>15} | {'FP@InD1% 27->3':>15}")
    P("  " + "-" * 116)
    stratum_cal = []
    for st in ["Pre2021_InDist", "Post2021_Temporal", "DarkMatter_Metagenomic", "Excised_Domains"]:
        m = st_on == st
        m27, m3 = float(np.median(y_on_27[m])), float(np.median(y_on_3[m]))
        q27, q3 = float(np.quantile(y_on_27[m], 0.99)), float(np.quantile(y_on_3[m], 0.99))
        p27_c, p3_c = int(np.sum(fp_27[m])), int(np.sum(fp_3[m]))
        i27_c, i3_c = int(np.sum(fp_ind_27[m])), int(np.sum(fp_ind_3[m]))
        stratum_cal.append({
            "stratum": st, "med_27": round(m27, 3), "med_3": round(m3, 3),
            "q99_27": round(q27, 3), "q99_3": round(q3, 3),
            "fp_pool_27": p27_c, "fp_pool_3": p3_c, "fp_ind_27": i27_c, "fp_ind_3": i3_c,
        })
        P(
            f"  {st:<24} | {m27:>+7.2f} | {m3:>+7.2f} | {m3-m27:>+6.2f} | {q27:>+7.2f} | {q3:>+7.2f} | {q3-q27:>+6.2f} | "
            f"{p27_c:>2d} ({100*p27_c/1200:>4.2f}%)->{p3_c:>2d} ({100*p3_c/1200:>4.2f}%) | "
            f"{i27_c:>2d} ({100*i27_c/1200:>4.2f}%)->{i3_c:>2d} ({100*i3_c/1200:>4.2f}%)"
        )
    summary["stratum_calibration"] = stratum_cal

    # FP churn at Pooled 1% and at InDist 1%
    both_fp = fp_27 & fp_3
    new_fp = (~fp_27) & fp_3
    fixed_fp = fp_27 & (~fp_3)
    P(f"\n  Pooled @1% Nat FP churn: Persistent={int(np.sum(both_fp))}, Fixed(v27-only)={int(np.sum(fixed_fp))}, New(v3-only)={int(np.sum(new_fp))}")
    P(f"    Fixed FPs by stratum: {dict(Counter(st_on[fixed_fp]))}")
    P(f"    New   FPs by stratum: {dict(Counter(st_on[new_fp]))}")

    both_ifp = fp_ind_27 & fp_ind_3
    new_ifp = (~fp_ind_27) & fp_ind_3
    fixed_ifp = fp_ind_27 & (~fp_ind_3)
    P(f"  @InD1% Nat FP churn    : Persistent={int(np.sum(both_ifp))}, Fixed(v27-only)={int(np.sum(fixed_ifp))}, New(v3-only)={int(np.sum(new_ifp))}")
    P(f"    Fixed @InD1% by stratum: {dict(Counter(st_on[fixed_ifp]))}")
    P(f"    New   @InD1% by stratum: {dict(Counter(st_on[new_ifp]))}")

    # Profile of v3 Pooled-1% Natural FPs vs TNs (compare Cohen's d with v2.7!)
    P("\n  Profile of v3 Natural FPs (@1%Pool, N=48) vs Natural TNs (with v2.7 FP Cohen's d for comparison):")
    fp_shifts = []
    for fi in IDX_ALL:
        fn = afc.SCALAR_FEAT_NAMES[fi]
        d3 = afc.cohens_d(X_on[fp_3, fi], X_on[~fp_3, fi])
        d27 = afc.cohens_d(X_on[fp_27, fi], X_on[~fp_27, fi])
        fp_shifts.append((abs(d3), d3, d27, fn, float(np.mean(X_on[fp_3, fi])), float(np.mean(X_on[~fp_3, fi]))))
    fp_shifts.sort(reverse=True)
    for _, d3, d27, fn, mf, mt in fp_shifts[:16]:
        P(f"    {fn:<22} | v3 FP d={d3:>+6.2f} (v2.7 was {d27:>+6.2f}) | v3 FP={mf:>8.4f} vs TN={mt:>8.4f}")
    summary["v3_nat_fp_shifts"] = [{"name": fn, "d_v3": round(d3, 3), "d_v27": round(d27, 3), "fp_mean": round(mf, 4), "tn_mean": round(mt, 4)} for _, d3, d27, fn, mf, mt in fp_shifts[:16]]

    # What predicts delta_logit = (v3_z - v27_z) INSIDE DarkMatter_Metagenomic and INSIDE Pre2021_InDist?!
    # Standardize each model's natural logits so delta is scale-free!
    z27 = (y_on_27 - np.mean(y_on_27)) / np.std(y_on_27)
    z3 = (y_on_3 - np.mean(y_on_3)) / np.std(y_on_3)
    dz_nat = z3 - z27
    P("\n  What drives the relative logit jump `z(v3) - z(v2.7)` INSIDE each natural stratum?")
    for st in ["DarkMatter_Metagenomic", "Pre2021_InDist", "Post2021_Temporal", "Excised_Domains"]:
        m = st_on == st
        # Mean relative shift
        mean_dz = float(np.mean(dz_nat[m]))
        corrs_dz = []
        for fi in IDX_ALL:
            if np.std(X_on[m, fi]) > 1e-9:
                rc = float(spearmanr(X_on[m, fi], dz_nat[m]).statistic)
                corrs_dz.append((abs(rc), rc, afc.SCALAR_FEAT_NAMES[fi]))
        corrs_dz.sort(reverse=True)
        P(f"    [{st:<22}] mean Δz={mean_dz:+.3f} | Top drivers of v3>v27 jump: " + ", ".join(f"{fn}({rc:+.3f})" for _, rc, fn in corrs_dz[:8]))

    # Also check DarkMatter-only FP profile in v3 (N=29 or whatever @InD1%!)
    m_dm = st_on == "DarkMatter_Metagenomic"
    dm_fp3 = m_dm & fp_ind_3
    dm_tn3 = m_dm & (~fp_ind_3)
    P(f"\n  Profile of v3 DarkMatter FPs @InD1% (N={int(np.sum(dm_fp3))}/1200) vs DarkMatter TNs:")
    dm_shifts = []
    for fi in IDX_ALL:
        fn = afc.SCALAR_FEAT_NAMES[fi]
        ddm = afc.cohens_d(X_on[dm_fp3, fi], X_on[dm_tn3, fi])
        dm_shifts.append((abs(ddm), ddm, fn, float(np.mean(X_on[dm_fp3, fi])), float(np.mean(X_on[dm_tn3, fi]))))
    dm_shifts.sort(reverse=True)
    for _, ddm, fn, mf, mt in dm_shifts[:12]:
        P(f"    {fn:<22} | DM-FP d={ddm:>+6.2f} | FP={mf:>8.4f} vs DM-TN={mt:>8.4f}")
    summary["dm_fp_profile"] = [{"name": fn, "d_dm": round(ddm, 3), "fp_mean": round(mf, 4), "tn_mean": round(mt, 4)} for _, ddm, fn, mf, mt in dm_shifts[:12]]

    # =========================================================================
    # 6. CLEAN W5.5 HOLDOUT & PART-B SYNTHETIC DELTA (v2.7 vs v3)
    # =========================================================================
    P("\n" + "=" * 122)
    P("5. SYNTHETIC SCORE SHIFTS (CLEAN W5.5 HOLDOUT N=2,522 & PART-B N=6,126): v2.7 vs v3")
    P("=" * 122)

    w55_by_gi = {}
    for hdr, seq in parse_fasta(ROUND2_DIR / "w55_holdout_clean_lt25.fasta"):
        m_gi = re.search(r"gi=(\d+)", hdr)
        if m_gi:
            w55_by_gi[int(m_gi.group(1))] = seq
    w55_seqs, w55_27, w55_3, w55_cond, w55_cell = [], [], [], [], []
    with open(ROUND2_DIR / "wave55_stress_predictions_v3.tsv") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            gi = int(row["global_idx"])
            if gi in w55_by_gi:
                w55_seqs.append(w55_by_gi[gi])
                w55_27.append(float(row["ens_logit_v27_base_ens"]))
                w55_3.append(float(row["ens_logit_v27_head16_ens"]))
                w55_cond.append(row["conditioning"])
                w55_cell.append(row["cell"])
    X_w55, _, _, _, _, _, _ = afc.extract_features_parallel(w55_seqs)
    y_w55_27 = np.array(w55_27)
    y_w55_3 = np.array(w55_3)
    # Length-controlled partial correlations on Clean W5.5!
    yw27_r = partial_resid(y_w55_27, X_w55[:, 21])
    yw3_r = partial_resid(y_w55_3, X_w55[:, 21])
    w55_pcorrs = []
    for fi in IDX_ALL:
        fn = afc.SCALAR_FEAT_NAMES[fi]
        if fn in ("raw_len", "trim_len"):
            continue
        if np.std(X_w55[:, fi]) < 1e-9:
            continue
        xw_r = partial_resid(X_w55[:, fi], X_w55[:, 21])
        r27 = float(spearmanr(xw_r, yw27_r).statistic)
        r3 = float(spearmanr(xw_r, yw3_r).statistic)
        w55_pcorrs.append((max(abs(r27), abs(r3)), r27, r3, fn))
    w55_pcorrs.sort(reverse=True)
    P(f"  Clean W5.5 Holdout (N={len(X_w55)}) Length-Controlled Partial ρ with Detector Logit (v2.7 -> v3):")
    for _, r27, r3, fn in w55_pcorrs[:16]:
        P(f"    {fn:<22} | v2.7={r27:>+6.3f} -> v3={r3:>+6.3f} (Δ|ρ|={abs(r3)-abs(r27):>+6.3f})")

    # Surface R^2 on W5.5 holdout
    w55_r2_27 = oof_r2_pair(X_w55[:, IDX_ALL], y_w55_27)
    w55_r2_3 = oof_r2_pair(X_w55[:, IDX_ALL], y_w55_3)
    P(f"  Clean W5.5 Surface-Predictable R^2: v2.7 Ridge={100*w55_r2_27[0]:.1f}% HGB={100*w55_r2_27[1]:.1f}%  ->  v3 Ridge={100*w55_r2_3[0]:.1f}% HGB={100*w55_r2_3[1]:.1f}%")

    # Per-conditioning TPR@1%Pool and @1%InD on Part-B (v2.7 vs v3)
    P("\n  Part-B Per-Conditioning TPR@1%Pool (v2.7 -> v3):")
    for cond in ["uncond", "structure", "homolog", "ec_tag"]:
        m = cond_os == cond
        P(f"    cond={cond:<10} (N={int(np.sum(m)):>4d}): v2.7={100*np.mean(tp_27[m]):>5.1f}% -> v3={100*np.mean(tp_3[m]):>5.1f}% (delta={100*(np.mean(tp_3[m])-np.mean(tp_27[m])):>+5.1f}pp)")

    P(f"\nCompleted v3 confounder forensics in {time.time() - t0:.1f}s.")
    rep_path = ROUND2_DIR / "v3_confounders_forensics_report.txt"
    sum_path = ROUND2_DIR / "v3_confounders_forensics_summary.json"
    rep_path.write_text("\n".join(out) + "\n", encoding="utf-8")
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {rep_path} and {sum_path} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
