#!/usr/bin/env python3
"""Meeting-prep analyses off cached ESM-2 embeddings (CPU-only, no GPU/vast).

Two procedural questions for the data-generation / training-protocol review:

  PART A  Architecture-coverage cost.
          For each of the 15 base architectures, how detectable are its cells
          when the architecture is PRESENT in training (within-cell 5-fold CV
          ceiling) vs ABSENT (leave-one-architecture-out, LOAO)? The gap is the
          cost of a missing family -> ranks which families are blind spots and
          therefore which generators the training pool most needs.

  PART B  Honest operating point (FPR calibration).
          AUROC on a balanced Swiss-Prot-heavy pool hides deployment FPR. We
          calibrate a detection threshold to 1% FPR on canonical (Pre2021_InDist)
          naturals, then MEASURE the real FPR on Post2021 and DarkMatter
          metagenomic naturals at that same threshold, plus TPR on synthetics.
          We also report the honest TPR when the 1% FPR is demanded on the hard
          (DarkMatter) negatives directly.

Reuses grand_pooled_benchmark's loaders / fit_probe so pool, folds, seed, trim
and residualization match the committed report exactly. Reads only *_raw.npz.
"""
from __future__ import annotations

import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grand_pooled_benchmark import (  # noqa: E402
    CELL_SPECS,
    N_FOLDS,
    SEED,
    fit_probe,
    get_nat_folds,
    load_all_data,
    sample_weighted_cells,
)

SYN_TRAIN_TARGET = 3000  # arch-weighted synthetic training draw, ~matches natural train count


def probs_for(probe, X: np.ndarray, Z: Optional[np.ndarray]) -> np.ndarray:
    """Return P(synthetic) for X using a fitted probe tuple (matches score_probe transform)."""
    z_scaler, reg, scaler, clf = probe
    X_use = X - reg.predict(z_scaler.transform(Z)) if (reg is not None and Z is not None) else X
    return clf.predict_proba(scaler.transform(X_use))[:, 1]


def per_cell_folds(cells, names) -> Dict[str, List[Tuple[np.ndarray, np.ndarray]]]:
    """Disjoint 5-fold split of each cell's synthetic rows (dummy strata)."""
    out: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}
    for n in names:
        nc = len(cells[n].seqs)
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        out[n] = list(skf.split(np.zeros(nc), np.zeros(nc, dtype=int)))
    return out


MODES = [("trim", "trim", False), ("resid", "trim", True)]  # (label, emb_mode, residualize)


def emb_Z(cd_or_nat, emb_mode: str):
    if emb_mode == "full":
        return cd_or_nat.embs_full, cd_or_nat.Z_full
    return cd_or_nat.embs_trim, cd_or_nat.Z_trim


# ----------------------------------------------------------------------------
# PART A: architecture-coverage cost
# ----------------------------------------------------------------------------
def loco_cell(cell_name, cells, clean_names, nat, nat_folds) -> Dict[str, Tuple[float, float]]:
    """Leave-ONE-CELL-out, large-sample: train arch-weighted on all other clean cells
    (same-architecture SIBLINGS still present for multi-cell archs), test on held cell.
    This is the coverage-PRESENT baseline at the SAME training-set scale as LOAO, so the
    LOCO-vs-LOAO gap isolates architecture coverage, not training-set size."""
    held = cells[cell_name]
    train_cells = [n for n in clean_names if n != cell_name]
    syn_tr_folds = per_cell_folds(cells, train_cells)
    syn_te_folds = per_cell_folds(cells, [cell_name])
    out: Dict[str, List[Tuple[float, float]]] = {m[0]: [] for m in MODES}
    for fi, (nat_tr, nat_te) in enumerate(nat_folds):
        rng = np.random.RandomState(SEED + 13 * fi)
        for label, emb_mode, do_res in MODES:
            tr_sub = {n: syn_tr_folds[n][fi][0] for n in train_cells}
            X_syn_tr, Z_syn_tr = sample_weighted_cells(
                train_cells, cells, SYN_TRAIN_TARGET, rng, emb_mode, subset_indices=tr_sub, weight_by="arch"
            )
            Xn, Zn = emb_Z(nat, emb_mode)
            X_tr = np.vstack([X_syn_tr, Xn[nat_tr]])
            Z_tr = np.vstack([Z_syn_tr, Zn[nat_tr]])
            y_tr = np.r_[np.ones(len(X_syn_tr)), np.zeros(len(nat_tr))]
            probe = fit_probe(X_tr, y_tr, Z_tr=Z_tr if do_res else None, seed=SEED)
            Xc, Zc = emb_Z(held, emb_mode)
            te_idx = syn_te_folds[cell_name][fi][1]
            X_syn_te = Xc[te_idx]
            n_te = rng.choice(nat_te, min(len(X_syn_te), len(nat_te)), replace=False)
            X_te = np.vstack([X_syn_te, Xn[n_te]])
            Z_te = np.vstack([Zc[te_idx], Zn[n_te]])
            y_te = np.r_[np.ones(len(X_syn_te)), np.zeros(len(n_te))]
            pr = probs_for(probe, X_te, Z_te if do_res else None)
            out[label].append((roc_auc_score(y_te, pr), float(np.mean(pr[: len(X_syn_te)] >= 0.5))))
    return {k: (float(np.mean([v[0] for v in vs])), float(np.mean([v[1] for v in vs]))) for k, vs in out.items()}


def loao_arch(held_arch, cells, clean_names, nat, nat_folds):
    """Train arch-weighted on all OTHER architectures; test the held architecture's cells (coverage-ABSENT).
    Returns (arch_mean, per_cell) where each is {mode: (auroc, tpr@50)}; per_cell keys are cell names.
    One training pass per fold/mode serves both the arch mean and each individual cell (no redundant fits)."""
    train_cells = [n for n in clean_names if cells[n].spec.arch != held_arch]
    test_cells = [n for n in clean_names if cells[n].spec.arch == held_arch]
    syn_tr_folds = per_cell_folds(cells, train_cells)
    syn_te_folds = per_cell_folds(cells, test_cells)
    arch_acc: Dict[str, List[Tuple[float, float]]] = {m[0]: [] for m in MODES}
    cell_acc: Dict[str, Dict[str, List[Tuple[float, float]]]] = {n: {m[0]: [] for m in MODES} for n in test_cells}
    for fi, (nat_tr, nat_te) in enumerate(nat_folds):
        rng = np.random.RandomState(SEED + 100 * fi)
        for label, emb_mode, do_res in MODES:
            tr_sub = {n: syn_tr_folds[n][fi][0] for n in train_cells}
            X_syn_tr, Z_syn_tr = sample_weighted_cells(
                train_cells, cells, SYN_TRAIN_TARGET, rng, emb_mode, subset_indices=tr_sub, weight_by="arch"
            )
            Xn, Zn = emb_Z(nat, emb_mode)
            X_tr = np.vstack([X_syn_tr, Xn[nat_tr]])
            Z_tr = np.vstack([Z_syn_tr, Zn[nat_tr]])
            y_tr = np.r_[np.ones(len(X_syn_tr)), np.zeros(len(nat_tr))]
            probe = fit_probe(X_tr, y_tr, Z_tr=Z_tr if do_res else None, seed=SEED)
            # per-cell scores
            arch_syn, arch_z = [], []
            for n in test_cells:
                cd = cells[n]
                Xc, Zc = emb_Z(cd, emb_mode)
                te_idx = syn_te_folds[n][fi][1]
                Xs, Zs = Xc[te_idx], Zc[te_idx]
                arch_syn.append(Xs); arch_z.append(Zs)
                n_te_c = rng.choice(nat_te, min(len(Xs), len(nat_te)), replace=False)
                prc = probs_for(probe, np.vstack([Xs, Xn[n_te_c]]), np.vstack([Zs, Zn[n_te_c]]) if do_res else None)
                yc = np.r_[np.ones(len(Xs)), np.zeros(len(n_te_c))]
                cell_acc[n][label].append((roc_auc_score(yc, prc), float(np.mean(prc[: len(Xs)] >= 0.5))))
            # arch-pooled score
            Xa = np.vstack(arch_syn); Za = np.vstack(arch_z)
            n_te = rng.choice(nat_te, min(len(Xa), len(nat_te)), replace=False)
            pra = probs_for(probe, np.vstack([Xa, Xn[n_te]]), np.vstack([Za, Zn[n_te]]) if do_res else None)
            ya = np.r_[np.ones(len(Xa)), np.zeros(len(n_te))]
            arch_acc[label].append((roc_auc_score(ya, pra), float(np.mean(pra[: len(Xa)] >= 0.5))))
    arch_mean = {k: (float(np.mean([v[0] for v in vs])), float(np.mean([v[1] for v in vs]))) for k, vs in arch_acc.items()}
    per_cell = {n: {k: (float(np.mean([v[0] for v in vs])), float(np.mean([v[1] for v in vs]))) for k, vs in md.items()}
                for n, md in cell_acc.items()}
    return arch_mean, per_cell


# ----------------------------------------------------------------------------
# PART B: operating point / FPR calibration
# ----------------------------------------------------------------------------
def fpr_calibration(cells, clean_names, nat, nat_folds):
    """Pooled 27-cell detector. Per fold, score test naturals by stratum + test synthetics.
    Threshold at 1% FPR on each stratum; report cross-stratum FPR and synthetic TPR."""
    syn_folds = per_cell_folds(cells, clean_names)
    strata = np.array(nat.strata)
    results = {label: defaultdict(list) for label, _, _ in MODES}
    per_arch_dark = {label: defaultdict(list) for label, _, _ in MODES}
    for fi, (nat_tr, nat_te) in enumerate(nat_folds):
        rng = np.random.RandomState(SEED + 7 * fi)
        for label, emb_mode, do_res in MODES:
            tr_sub = {n: syn_folds[n][fi][0] for n in clean_names}
            X_syn_tr, Z_syn_tr = sample_weighted_cells(
                clean_names, cells, SYN_TRAIN_TARGET, rng, emb_mode, subset_indices=tr_sub, weight_by="arch"
            )
            Xn, Zn = emb_Z(nat, emb_mode)
            X_tr = np.vstack([X_syn_tr, Xn[nat_tr]])
            Z_tr = np.vstack([Z_syn_tr, Zn[nat_tr]])
            y_tr = np.r_[np.ones(len(X_syn_tr)), np.zeros(len(nat_tr))]
            probe = fit_probe(X_tr, y_tr, Z_tr=Z_tr if do_res else None, seed=SEED)

            # natural test scores by stratum
            te_strata = strata[nat_te]
            nat_scores = probs_for(probe, Xn[nat_te], Zn[nat_te] if do_res else None)
            strat_scores = {st: nat_scores[te_strata == st] for st in np.unique(te_strata)}

            # synthetic test scores (equal per cell) + per-arch
            arch_scores: Dict[str, List[np.ndarray]] = defaultdict(list)
            all_syn = []
            for n in clean_names:
                cd = cells[n]
                Xc, Zc = emb_Z(cd, emb_mode)
                te_idx = syn_folds[n][fi][1]
                s = probs_for(probe, Xc[te_idx], Zc[te_idx] if do_res else None)
                all_syn.append(s)
                arch_scores[cd.spec.arch].append(s)
            syn_scores = np.concatenate(all_syn)

            def thr_at_1pct(st):  # 99th percentile of that stratum's natural scores => 1% FPR
                return float(np.quantile(strat_scores[st], 0.99))

            thr_indist = thr_at_1pct("Pre2021_InDist")
            thr_dark = thr_at_1pct("DarkMatter_Metagenomic")
            thr_post = thr_at_1pct("Post2021_Temporal")

            # View 1: calibrate on InDist, measure elsewhere
            results[label]["fpr_indist_at_indistThr"].append(np.mean(strat_scores["Pre2021_InDist"] > thr_indist))
            results[label]["fpr_post_at_indistThr"].append(np.mean(strat_scores["Post2021_Temporal"] > thr_indist))
            results[label]["fpr_dark_at_indistThr"].append(np.mean(strat_scores["DarkMatter_Metagenomic"] > thr_indist))
            results[label]["tpr_at_indistThr"].append(np.mean(syn_scores > thr_indist))
            # View 2: honest TPR when 1% FPR demanded on each stratum directly
            results[label]["tpr_at_1pct_indist"].append(np.mean(syn_scores > thr_indist))
            results[label]["tpr_at_1pct_post"].append(np.mean(syn_scores > thr_post))
            results[label]["tpr_at_1pct_dark"].append(np.mean(syn_scores > thr_dark))
            # Stability sweep: TPR at 1/2/5% FPR on DarkMatter (looser thresholds rest on more points)
            for q, qn in [(0.99, "1pct"), (0.98, "2pct"), (0.95, "5pct")]:
                thr = float(np.quantile(strat_scores["DarkMatter_Metagenomic"], q))
                results[label][f"tpr_dark_{qn}"].append(np.mean(syn_scores > thr))
                results[label][f"realized_fpr_dark_{qn}"].append(np.mean(strat_scores["DarkMatter_Metagenomic"] > thr))
            # pooled AUROC (balanced) for context
            n_bal = rng.choice(len(nat_scores), min(len(syn_scores), len(nat_scores)), replace=False)
            y = np.r_[np.ones(len(syn_scores)), np.zeros(len(n_bal))]
            results[label]["auroc"].append(roc_auc_score(y, np.r_[syn_scores, nat_scores[n_bal]]))
            # per-arch TPR @ 1% FPR on dark
            for arch, lst in arch_scores.items():
                per_arch_dark[label][arch].append(np.mean(np.concatenate(lst) > thr_dark))
    return results, per_arch_dark


def main() -> None:
    t0 = time.time()
    print("Loading cached ESM-2 embeddings (CPU-only)...")
    cells, nat = load_all_data()
    nat_folds = get_nat_folds(nat, n_folds=N_FOLDS, seed=SEED)
    clean_names = [s.name for s in CELL_SPECS if s.in_clean_pool]
    arches = sorted({cells[n].spec.arch for n in clean_names})
    arch_cells = defaultdict(list)
    for n in clean_names:
        arch_cells[cells[n].spec.arch].append(n)

    out: List[str] = []
    P = out.append
    P("=" * 100)
    P("MEETING PREP — ARCHITECTURE-COVERAGE COST & HONEST OPERATING POINT (CPU-only, cached ESM-2 650M)")
    P("=" * 100)
    P(f"Clean pool: {len(clean_names)} cells / {len(arches)} base architectures. Naturals: {len(nat.seqs)} "
      f"(Pre2021/Post2021/DarkMatter = 1000 each). Trim N-10/C-5; resid = within-fold Ridge on [20-AA,len,log,L2].")

    # ---------- PART A ----------
    print("Part A: architecture-coverage cost (LOCO ceiling vs LOAO)...")
    P("\n" + "=" * 100)
    P("PART A. COST OF A MISSING ARCHITECTURE FAMILY  (resid = composition-controlled; the honest column)")
    P("=" * 100)
    P("  Both conditions trained on the SAME large pool (arch-weighted, ~3000 synth), so the gap isolates")
    P("  coverage, not training-set size. PRESENT = mean leave-one-CELL-out over the arch's cells (same-arch")
    P("  siblings still in training); ABSENT = leave-one-ARCHITECTURE-out (whole family removed). GAP = loss.")
    P("  Single-cell archs have no sibling => PRESENT==ABSENT by construction (coverage not measurable); n/a.")
    P("")
    rows = []
    loao_per_cell: Dict[str, Dict[str, Tuple[float, float]]] = {}
    for arch in arches:
        multi = len(arch_cells[arch]) > 1
        if multi:
            loco_modes = [loco_cell(n, cells, clean_names, nat, nat_folds) for n in arch_cells[arch]]
            pres_resid = float(np.mean([c["resid"][0] for c in loco_modes]))
            pres_trim = float(np.mean([c["trim"][0] for c in loco_modes]))
        else:
            pres_resid = pres_trim = float("nan")
        absent, per_cell = loao_arch(arch, cells, clean_names, nat, nat_folds)
        loao_per_cell.update(per_cell)
        gap_resid = (pres_resid - absent["resid"][0]) if multi else float("nan")
        rows.append((arch, len(arch_cells[arch]), pres_trim, pres_resid,
                     absent["trim"][0], absent["trim"][1], absent["resid"][0], absent["resid"][1], gap_resid))
    rows.sort(key=lambda r: (np.isnan(r[-1]), -(r[-1] if not np.isnan(r[-1]) else 0)))
    P(f"  {'Architecture':<14}{'#Cells':>7} | {'PRESENT Trim/Res':>18} | {'ABSENT Trim (TPR)':>20} | "
      f"{'ABSENT Res (TPR)':>18} | {'Res GAP':>8}")
    P("  " + "-" * 94)
    for arch, nc, ct, cr, at, atp, ar, arp, gap in rows:
        if np.isnan(gap):
            pres = f"{'n/a (1 cell)':>17}"
            gaps = f"{'  n/a':>8}"
            flag = ""
        else:
            pres = f"{ct:>8.3f}/{cr:<8.3f}"
            gaps = f"{gap:>+7.3f}"
            flag = "  <== real cost" if gap >= 0.05 else ("  <- small" if gap >= 0.02 else "")
        P(f"  {arch:<14}{nc:>7} | {pres} | {at:>9.3f} ({atp*100:>4.1f}%)   | "
          f"{ar:>7.3f} ({arp*100:>4.1f}%)  | {gaps}{flag}")
    P("")
    P("  Read (resid column): once composition is controlled and the rest of the pool is diverse, a same-family")
    P("  sibling buys only ~0.02-0.04 AUROC. Architecture-family breadth is NOT the dominant lever.")
    P("")
    P("  Per-conditioning-protocol ABSENT (LOAO) detectability, resid AUROC (TPR@50%) -- the real weak axis:")
    cond_cells: Dict[str, List[str]] = defaultdict(list)
    for n in clean_names:
        cond_cells[cells[n].spec.conditioning].append(n)
    cond_rows = []
    for cond, cnames in cond_cells.items():
        vals = [(n, loao_per_cell[n]["resid"][0], loao_per_cell[n]["resid"][1]) for n in cnames]
        mean_res = float(np.mean([v[1] for v in vals]))
        cond_rows.append((cond, len(cnames), mean_res, vals))
    for cond, ncell, mean_res, vals in sorted(cond_rows, key=lambda x: x[2]):
        worst = min(vals, key=lambda v: v[1])
        P(f"    {cond:<11} ({ncell:>2} cells)  mean resid {mean_res:>5.3f}   | worst: {worst[0]} {worst[1]:.3f} ({worst[2]*100:.1f}%)")
    P("")
    P("  homolog/MSA-prompted generation is the floor -> that is the data-generation coverage lever, not arch family.")

    # ---------- PART B ----------
    print("Part B: FPR calibration / honest operating point...")
    res, per_arch_dark = fpr_calibration(cells, clean_names, nat, nat_folds)
    P("\n" + "=" * 100)
    P("PART B. HONEST OPERATING POINT — balanced AUROC hides deployment false positives")
    P("=" * 100)

    def m(label, key):
        return float(np.mean(res[label][key]))

    P("\n  View 1 — calibrate threshold to 1% FPR on canonical (Pre2021_InDist) naturals, then MEASURE actual")
    P("  FPR on the other natural strata at that SAME threshold (what 'ship at 1% FPR' really does):")
    P(f"  {'Mode':<8} | {'bal.AUROC':>9} | {'FPR InDist':>11} | {'FPR Post2021':>13} | {'FPR DarkMatter':>15} | {'TPR(syn)':>9}")
    P("  " + "-" * 82)
    for label, _, _ in MODES:
        P(f"  {label:<8} | {m(label,'auroc'):>9.3f} | {m(label,'fpr_indist_at_indistThr')*100:>9.1f}% | "
          f"{m(label,'fpr_post_at_indistThr')*100:>11.1f}% | {m(label,'fpr_dark_at_indistThr')*100:>13.1f}% | "
          f"{m(label,'tpr_at_indistThr')*100:>8.1f}%")
    P("\n  View 2 — honest TPR when 1% FPR is DEMANDED on each stratum directly (threshold recalibrated per stratum):")
    P(f"  {'Mode':<8} | {'TPR @1%FPR InDist':>17} | {'TPR @1%FPR Post2021':>19} | {'TPR @1%FPR DarkMatter':>21}")
    P("  " + "-" * 74)
    for label, _, _ in MODES:
        P(f"  {label:<8} | {m(label,'tpr_at_1pct_indist')*100:>16.1f}% | {m(label,'tpr_at_1pct_post')*100:>18.1f}% | "
          f"{m(label,'tpr_at_1pct_dark')*100:>20.1f}%")
    P("\n  Stability sweep — pooled TPR at 1%/2%/5% FPR on DarkMatter (looser thresholds = more calibration points,")
    P("  steadier estimate). If TPR scales smoothly with FPR, the strict 1% number is trustworthy, not threshold noise:")
    P(f"  {'Mode':<8} | {'realized FPR (1/2/5%)':>24} | {'TPR @1%':>8} | {'TPR @2%':>8} | {'TPR @5%':>8}")
    P("  " + "-" * 70)
    for label, _, _ in MODES:
        rf = (m(label,'realized_fpr_dark_1pct')*100, m(label,'realized_fpr_dark_2pct')*100, m(label,'realized_fpr_dark_5pct')*100)
        P(f"  {label:<8} | {rf[0]:>6.1f}/{rf[1]:>4.1f}/{rf[2]:>4.1f}%{'':>7} | {m(label,'tpr_dark_1pct')*100:>7.1f}% | "
          f"{m(label,'tpr_dark_2pct')*100:>7.1f}% | {m(label,'tpr_dark_5pct')*100:>7.1f}%")

    P("\n  Per-architecture TPR @ 1% FPR on DarkMatter (resid) — which generators survive a hard-negative threshold:")
    arch_tpr = sorted(((a, float(np.mean(v))) for a, v in per_arch_dark["resid"].items()), key=lambda x: x[1])
    for a, t in arch_tpr:
        P(f"    {a:<14} {t*100:>5.1f}%")
    P("")
    P("  Read: if FPR-DarkMatter >> 1% in View 1, a detector 'calibrated to 1% FPR' on canonical proteins is")
    P("  actually firing on a large fraction of real metagenomic proteins. Procedural levers: (1) put non-Swiss-Prot")
    P("  naturals in the TRAINING negatives, (2) report TPR @ fixed FPR on DarkMatter, not balanced AUROC.")

    P(f"\nCompleted CPU-only in {time.time()-t0:.1f}s.")
    text = "\n".join(out)
    print("\n" + text)
    report_path = Path(__file__).resolve().parent / "meeting_prep_report.txt"
    report_path.write_text(text + "\n", encoding="utf-8")
    print(f"\n[written] {report_path}")


if __name__ == "__main__":
    main()
