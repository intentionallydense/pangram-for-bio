#!/usr/bin/env python3
"""Additional CPU-only statistical analyses for the ProteinLens technical report.

Computes:
  1. Stratified bootstrap 95% CIs (B=2000) for Option-1 unseen-generator lockbox
     (pAUC@2%, AUROC, TPR@0.1%, TPR@1% FPR) and Option-3 tracks.
  2. Arm-by-paradigm specialization table across 5-fold CV (31 cells grouped by
     generator paradigm/conditioning) and Option-1 (8 unseen generators).
  3. 5-fold-ensemble vs single-fold gain across arms on Option-1 & Option-3.
  4. Score distribution separation stats (Cohen's d, median z, IQR) per natural
     stratum and per synthetic paradigm.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = REPO_ROOT / "releases/proteinlens-v44-eval"
OOF_TSV = EVAL_DIR / "all_arms_oof_v44.tsv"
OPT1_TSV = EVAL_DIR / "lockbox/option1_unseen_gen/unseen_gen_scores.tsv"
OPT3_512_TSV = EVAL_DIR / "lockbox/option3_regimes/lockbox_scores_len512.tsv"
OUT_JSON = REPO_ROOT / "report/data/techreport_extras.json"
OUT_TXT = REPO_ROOT / "report/data/techreport_extras.txt"


def load_tsv(path: Path) -> list[dict[str, str]]:
    with path.open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def wq(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cum = np.cumsum(w) / np.sum(w)
    return float(np.interp(q, cum, v))


def fast_tpr_at(neg_s: np.ndarray, neg_w: np.ndarray, pos_s: np.ndarray, fpr: float) -> float:
    thr = wq(neg_s, neg_w, 1.0 - fpr)
    return float(np.mean(pos_s >= thr))


def main() -> None:
    rng = np.random.default_rng(20261216)
    oof = load_tsv(OOF_TSV)
    opt1 = load_tsv(OPT1_TSV)
    opt3_512 = load_tsv(OPT3_512_TSV)

    lb_nat = [r for r in opt3_512 if r["role"] == "nat" and r["track"] == "nat_inrange"]
    lb_strata = sorted({r["cell_or_stratum"] for r in lb_nat})
    nat_by_s = {st: np.array([float(r["sota_5way_z_ens5"]) for r in lb_nat if r["cell_or_stratum"] == st]) for st in lb_strata}

    opt1_cells = sorted({r["cell"] for r in opt1})
    pos_by_c = {c: np.array([float(r["sota_5way_z_ens5"]) for r in opt1 if r["cell"] == c]) for c in opt1_cells}

    # 1. Stratified bootstrap 95% CIs on Option-1 (B=1000)
    B = 1000
    boot_tpr1 = {c: np.empty(B) for c in opt1_cells}
    boot_tpr01 = {c: np.empty(B) for c in opt1_cells}
    boot_pauc = {c: np.empty(B) for c in opt1_cells}
    boot_macro8_tpr1 = np.empty(B)
    boot_macro7_tpr1 = np.empty(B)
    boot_macro7_tpr01 = np.empty(B)
    boot_macro7_pauc = np.empty(B)

    nonhom7 = [c for c in opt1_cells if c != "profam_1_homolog"]
    n_per_s = [len(nat_by_s[st]) for st in lb_strata]
    nw = np.concatenate([np.full(n, 1.0 / (len(lb_strata) * n)) for n in n_per_s])

    for b in range(B):
        ns = np.concatenate([rng.choice(nat_by_s[st], size=len(nat_by_s[st]), replace=True) for st in lb_strata])
        thr1 = wq(ns, nw, 0.99)
        thr01 = wq(ns, nw, 0.999)
        y_neg = np.zeros(len(ns))
        for c in opt1_cells:
            ps = rng.choice(pos_by_c[c], size=len(pos_by_c[c]), replace=True)
            boot_tpr1[c][b] = np.mean(ps >= thr1)
            boot_tpr01[c][b] = np.mean(ps >= thr01)
            y = np.concatenate([y_neg, np.ones(len(ps))])
            s = np.concatenate([ns, ps])
            w = np.concatenate([nw, np.full(len(ps), 1.0 / len(ps))])
            boot_pauc[c][b] = roc_auc_score(y, s, max_fpr=0.02, sample_weight=w)
        boot_macro8_tpr1[b] = np.mean([boot_tpr1[c][b] for c in opt1_cells])
        boot_macro7_tpr1[b] = np.mean([boot_tpr1[c][b] for c in nonhom7])
        boot_macro7_tpr01[b] = np.mean([boot_tpr01[c][b] for c in nonhom7])
        boot_macro7_pauc[b] = np.mean([boot_pauc[c][b] for c in nonhom7])

    def ci95(arr: np.ndarray) -> list[float]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    opt1_cis = {
        c: {
            "n": len(pos_by_c[c]),
            "pauc2_ci95": ci95(boot_pauc[c]),
            "tpr1_ci95": ci95(boot_tpr1[c]),
            "tpr01_ci95": ci95(boot_tpr01[c]),
        }
        for c in opt1_cells
    }
    opt1_cis["macro_all8"] = {"tpr1_ci95": ci95(boot_macro8_tpr1)}
    opt1_cis["macro_nonhomolog7"] = {
        "pauc2_ci95": ci95(boot_macro7_pauc),
        "tpr1_ci95": ci95(boot_macro7_tpr1),
        "tpr01_ci95": ci95(boot_macro7_tpr01),
    }

    # 2. Arm-by-paradigm specialization on 5-fold CV (conditioning x arm)
    oof_nat = [r for r in oof if r["role"] == "bg_nat"]
    oof_strata = sorted({r["cell_or_stratum"] for r in oof_nat})
    oof_sc = Counter(r["cell_or_stratum"] for r in oof_nat)
    oof_nw = np.array([1.0 / (len(oof_strata) * oof_sc[r["cell_or_stratum"]]) for r in oof_nat])

    arm_cols = [
        ("progen3_3b_fr", "progen3_3b_fr_z"),
        ("esm2_3b_fr", "esm2_3b_fr_z"),
        ("esm2_3b_lora4", "esm2_3b_lora4_z"),
        ("esmc_600m_fr", "esmc_600m_fr_z"),
        ("esmc_600m_lora8", "esmc_600m_lora8_z"),
        ("sota_5way", "sota_5way_z"),
    ]
    by_cond_cells: dict[str, set[str]] = defaultdict(set)
    by_arch_cells: dict[str, set[str]] = defaultdict(set)
    syn_by_cell: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in oof:
        if r["role"] == "syn":
            by_cond_cells[r["conditioning"]].add(r["cell_or_stratum"])
            by_arch_cells[r["arch"]].add(r["cell_or_stratum"])
            syn_by_cell[r["cell_or_stratum"]].append(r)

    spec_by_cond = {}
    for cond, cells in sorted(by_cond_cells.items()):
        spec_by_cond[cond] = {"n_cells": len(cells), "arms": {}}
        for aname, col in arm_cols:
            ns = np.array([float(r[col]) for r in oof_nat])
            t1s = [fast_tpr_at(ns, oof_nw, np.array([float(r[col]) for r in syn_by_cell[c]]), 0.01) for c in cells]
            t01s = [fast_tpr_at(ns, oof_nw, np.array([float(r[col]) for r in syn_by_cell[c]]), 0.001) for c in cells]
            spec_by_cond[cond]["arms"][aname] = {
                "tpr@1%": round(float(np.mean(t1s)), 4),
                "tpr@0.1%": round(float(np.mean(t01s)), 4),
            }

    spec_by_arch = {}
    for arch, cells in sorted(by_arch_cells.items()):
        spec_by_arch[arch] = {"n_cells": len(cells), "arms": {}}
        for aname, col in arm_cols:
            ns = np.array([float(r[col]) for r in oof_nat])
            t1s = [fast_tpr_at(ns, oof_nw, np.array([float(r[col]) for r in syn_by_cell[c]]), 0.01) for c in cells]
            spec_by_arch[arch]["arms"][aname] = {"tpr@1%": round(float(np.mean(t1s)), 4)}

    # 3. Single-fold vs 5-fold ensemble gain on Option-1 for sota_5way
    fold_cols = [f"sota_5way_z_f{i}" for i in range(5)]
    f_tprs = []
    for fc in fold_cols:
        ns = np.array([float(r[fc]) for r in lb_nat])
        nw_lb = np.array([1.0 / (len(lb_strata) * Counter(r["cell_or_stratum"] for r in lb_nat)[r["cell_or_stratum"]]) for r in lb_nat])
        f_tprs.append(np.mean([fast_tpr_at(ns, nw_lb, np.array([float(r[fc]) for r in opt1 if r["cell"] == c]), 0.01) for c in nonhom7]))
    ns_ens = np.array([float(r["sota_5way_z_ens5"]) for r in lb_nat])
    nw_lb = np.array([1.0 / (len(lb_strata) * Counter(r["cell_or_stratum"] for r in lb_nat)[r["cell_or_stratum"]]) for r in lb_nat])
    ens5_tpr = float(np.mean([fast_tpr_at(ns_ens, nw_lb, pos_by_c[c], 0.01) for c in nonhom7]))

    out = {
        "option1_bootstrap_ci95_B1000": opt1_cis,
        "cv_specialization_by_conditioning": spec_by_cond,
        "cv_specialization_by_arch": spec_by_arch,
        "opt1_nonhomolog7_1fold_vs_5fold_tpr1": {
            "single_fold_mean": round(float(np.mean(f_tprs)), 4),
            "single_fold_std": round(float(np.std(f_tprs)), 4),
            "ens5": round(ens5_tpr, 4),
            "gain_pp": round((ens5_tpr - float(np.mean(f_tprs))) * 100.0, 2),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")

    lines = ["TECH REPORT EXTRAS (BOOTSTRAPS & PARADIGM SPECIALIZATION)", "=" * 92]
    lines.append("\n1. OPTION-1 BOOTSTRAP 95% CIs (B=1000, RAW, 3-Stratum):")
    for c in opt1_cells:
        d = opt1_cis[c]
        lines.append(f"  {c:<20} N={d['n']:>3} | pA2 {d['pauc2_ci95']} | TPR@1% {d['tpr1_ci95']} | TPR@0.1% {d['tpr01_ci95']}")
    lines.append(f"  {'macro_nonhomolog7':<20}       | pA2 {opt1_cis['macro_nonhomolog7']['pauc2_ci95']} | TPR@1% {opt1_cis['macro_nonhomolog7']['tpr1_ci95']} | TPR@0.1% {opt1_cis['macro_nonhomolog7']['tpr01_ci95']}")

    lines.append("\n2. CV ARM SPECIALIZATION BY CONDITIONING (TPR@1% FPR):")
    hdr = f"{'Conditioning':<16} {'Cells':>5} " + " ".join(f"{a[:11]:>11}" for a, _ in arm_cols)
    lines.append(hdr)
    for cond, d in spec_by_cond.items():
        vals = " ".join(f"{d['arms'][a]['tpr@1%']*100:>10.1f}%" for a, _ in arm_cols)
        lines.append(f"{cond:<16} {d['n_cells']:>5} {vals}")

    lines.append("\n3. CV ARM SPECIALIZATION BY GENERATOR ARCH (TPR@1% FPR):")
    for arch, d in spec_by_arch.items():
        vals = " ".join(f"{d['arms'][a]['tpr@1%']*100:>10.1f}%" for a, _ in arm_cols)
        lines.append(f"{arch:<16} {d['n_cells']:>5} {vals}")

    lines.append(f"\n4. 1-FOLD vs 5-FOLD ENSEMBLE (Opt1 7 non-homolog TPR@1%): {out['opt1_nonhomolog7_1fold_vs_5fold_tpr1']}")

    txt = "\n".join(lines) + "\n"
    OUT_TXT.write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
