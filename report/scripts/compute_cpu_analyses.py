#!/usr/bin/env python3
"""Comprehensive CPU-only analysis of ProteinLens v4.4 OOF & prospective lockbox scores.

Computes:
  1. Multi-operating-point metrics (AUROC, pAUC@2%, TPR @ 0.1%, 0.5%, 1%, 2%, 5% FPR)
     for 5-fold CV (balanced & worst-stratum), Option-1 unseen-generator lockbox
     (8/8 generators, RAW & CLEAN <25%-ID, 3-stratum & Swiss-Prot), and Option-3
     held-out regimes / 50% hybrids / pilot / >500aa extrapolation.
  2. Exact frozen-threshold transfer (v4.4 OOF q99.9, q99.5, q99, q98) onto fresh
     lockbox naturals (Pre2021, Post2021, DarkMatter, Long Swiss-Prot).
  3. Ensemble complementarity: pairwise arm score correlations (natural vs synthetic),
     leave-one-arm-out (LOA) ablation on 5-fold CV and Option-1 unseen lockbox, and
     length-binned natural FPR & synthetic TPR diagnostics.
  4. Natural false-positive forensics (top-scoring natural sequences in v4.4 OOF:
     stratum, length, entropy, homopolymers, max-AA fraction).
  5. Operational base-rate / triage math for synthesis screening vs metagenomics.

Reads only local files under releases/proteinlens-v44-eval/ and round2/v4_split/.
Outputs machine-readable JSON + readable summary text under report/data/.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = REPO_ROOT / "releases/proteinlens-v44-eval"
OOF_TSV = EVAL_DIR / "all_arms_oof_v44.tsv"
OPT1_TSV = EVAL_DIR / "lockbox/option1_unseen_gen/unseen_gen_scores.tsv"
OPT3_512_TSV = EVAL_DIR / "lockbox/option3_regimes/lockbox_scores_len512.tsv"
OPT3_1022_TSV = EVAL_DIR / "lockbox/option3_regimes/lockbox_scores_len1022.tsv"
V4_SEQS_TSV = REPO_ROOT / "round2/v4_split/v4_sequences.tsv"

OUT_JSON = REPO_ROOT / "report/data/cpu_analysis_summary.json"
OUT_TXT = REPO_ROOT / "report/data/cpu_analysis_summary.txt"

FPR_GRID = [0.001, 0.005, 0.01, 0.02, 0.05]

SOTA_WEIGHTS = {
    "esm2_3b_fr": 0.20,
    "esm2_3b_lora4": 0.25,
    "progen3_3b_fr": 0.15,
    "esmc_600m_fr": 0.20,
    "esmc_600m_lora8": 0.20,
}

CV_ARMS = [
    ("progen3_3b_fr", "progen3_3b_fr_z"),
    ("esm2_650m_fr", "esm2_650m_fr_z"),
    ("esm2_650m_lora", "esm2_650m_lora_z"),
    ("esm2_3b_fr", "esm2_3b_fr_z"),
    ("esmc_600m_fr", "esmc_600m_fr_z"),
    ("esmc_600m_lora8", "esmc_600m_lora8_z"),
    ("esm2_3b_lora4", "esm2_3b_lora4_z"),
    ("old_5way", "old_5way_z"),
    ("sota_5way", "sota_5way_z"),
]


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cum = np.cumsum(w) / np.sum(w)
    return float(np.interp(q, cum, v))


def binary_metrics(
    neg_scores: np.ndarray,
    pos_scores: np.ndarray,
    neg_weights: np.ndarray | None = None,
) -> dict[str, float]:
    y = np.concatenate([np.zeros(len(neg_scores)), np.ones(len(pos_scores))])
    s = np.concatenate([neg_scores, pos_scores])
    if neg_weights is None:
        w = np.ones_like(y)
        nw = np.ones(len(neg_scores))
    else:
        nw = neg_weights / np.sum(neg_weights)
        pw = np.full(len(pos_scores), 1.0 / len(pos_scores))
        w = np.concatenate([nw, pw])

    auroc = float(roc_auc_score(y, s, sample_weight=w))
    pauc2 = float(roc_auc_score(y, s, max_fpr=0.02, sample_weight=w))
    out = {"auroc": auroc, "pauc2": pauc2}
    for fpr_t in FPR_GRID:
        thr = weighted_quantile(neg_scores, nw, 1.0 - fpr_t)
        tpr = float(np.mean(pos_scores >= thr))
        out[f"tpr@{fpr_t*100:g}%"] = tpr
    return out


def load_tsv(path: Path) -> list[dict[str, str]]:
    with path.open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def seq_entropy(seq: str) -> float:
    n = len(seq)
    if not n:
        return 0.0
    c = Counter(seq)
    return -sum((v / n) * math.log2(v / n) for v in c.values())


def max_hpoly(seq: str) -> int:
    if not seq:
        return 0
    best = cur = 1
    for i in range(1, len(seq)):
        if seq[i] == seq[i - 1]:
            cur += 1
            best = max(best, cur)
        else:
            cur = 1
    return best


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    oof = load_tsv(OOF_TSV)
    opt1 = load_tsv(OPT1_TSV)
    opt3_512 = load_tsv(OPT3_512_TSV)
    opt3_1022 = load_tsv(OPT3_1022_TSV)

    results: dict[str, object] = {}

    # ------------------------------------------------------------------
    # 1. 5-Fold CV multi-operating-point metrics (cell-balanced, stratum-balanced)
    # ------------------------------------------------------------------
    folds = sorted({int(r["fold"]) for r in oof})
    nat_strata = sorted({r["cell_or_stratum"] for r in oof if r["role"] == "bg_nat"})
    syn_cells = sorted({r["cell_or_stratum"] for r in oof if r["role"] == "syn"})

    cv_summary = {}
    oof_thresholds: dict[str, dict[str, float]] = {}

    # Pre-index by fold
    by_fold_nat: dict[int, list[dict[str, str]]] = defaultdict(list)
    by_fold_syn: dict[int, dict[str, list[dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for r in oof:
        f = int(r["fold"])
        if r["role"] == "bg_nat":
            by_fold_nat[f].append(r)
        elif r["role"] == "syn":
            by_fold_syn[f][r["cell_or_stratum"]].append(r)

    # Compute pooled OOF stratum-balanced weights on all 33,712 bg_nat
    all_nat_rows = [r for r in oof if r["role"] == "bg_nat"]
    stratum_counts_all = Counter(r["cell_or_stratum"] for r in all_nat_rows)
    all_nat_w = np.array([1.0 / (len(nat_strata) * stratum_counts_all[r["cell_or_stratum"]]) for r in all_nat_rows])

    for arm_name, col in CV_ARMS:
        fold_metrics = []
        for f in folds:
            nrows = by_fold_nat[f]
            scounts = Counter(r["cell_or_stratum"] for r in nrows)
            nw = np.array([1.0 / (len(nat_strata) * scounts[r["cell_or_stratum"]]) for r in nrows])
            nscores = np.array([float(r[col]) for r in nrows])
            cell_ms = []
            for c in syn_cells:
                sscores = np.array([float(r[col]) for r in by_fold_syn[f][c]])
                cell_ms.append(binary_metrics(nscores, sscores, nw))
            agg = {k: float(np.mean([m[k] for m in cell_ms])) for k in cell_ms[0]}
            fold_metrics.append(agg)

        cv_summary[arm_name] = {
            k: {
                "mean": round(float(np.mean([fm[k] for fm in fold_metrics])), 5),
                "std": round(float(np.std([fm[k] for fm in fold_metrics], ddof=0)), 5),
            }
            for k in fold_metrics[0]
        }

        # Pooled OOF balanced thresholds (for lockbox frozen-threshold transfer check)
        nscores_all = np.array([float(r[col]) for r in all_nat_rows])
        oof_thresholds[arm_name] = {
            f"q{100*(1-fpr):g}": round(weighted_quantile(nscores_all, all_nat_w, 1.0 - fpr), 6)
            for fpr in FPR_GRID
        }

    results["cv_5fold_multi_fpr"] = cv_summary
    results["v44_oof_thresholds"] = oof_thresholds

    # Per-paradigm / per-conditioning breakdown for sota_5way on 5-fold CV
    cond_groups: dict[str, list[str]] = defaultdict(list)
    arch_groups: dict[str, list[str]] = defaultdict(list)
    for r in oof:
        if r["role"] == "syn":
            c = r["cell_or_stratum"]
            if c not in cond_groups[r["conditioning"]]:
                cond_groups[r["conditioning"]].append(c)
            if c not in arch_groups[r["arch"]]:
                arch_groups[r["arch"]].append(c)

    cv_per_cell_sota = {}
    all_nat_sota = np.array([float(r["sota_5way_z"]) for r in all_nat_rows])
    for c in syn_cells:
        c_rows = [r for r in oof if r["role"] == "syn" and r["cell_or_stratum"] == c]
        s_scores = np.array([float(r["sota_5way_z"]) for r in c_rows])
        m = binary_metrics(all_nat_sota, s_scores, all_nat_w)
        cv_per_cell_sota[c] = {
            "n": len(c_rows),
            "arch": c_rows[0]["arch"],
            "conditioning": c_rows[0]["conditioning"],
            **{k: round(v, 5) for k, v in m.items()},
        }
    results["cv_per_cell_sota_5way"] = cv_per_cell_sota

    # ------------------------------------------------------------------
    # 2. Option-1 Unseen-Generator Lockbox (multi-FPR + AUROC + frozen transfer)
    # ------------------------------------------------------------------
    # Lockbox 3,000 in-range naturals live in opt3_512 (role == 'nat', track == 'nat_inrange')
    lb_nat_rows = [r for r in opt3_512 if r["role"] == "nat" and r["track"] == "nat_inrange"]
    lb_strata = sorted({r["cell_or_stratum"] for r in lb_nat_rows})
    lb_scounts = Counter(r["cell_or_stratum"] for r in lb_nat_rows)
    lb_nat_w = np.array([1.0 / (len(lb_strata) * lb_scounts[r["cell_or_stratum"]]) for r in lb_nat_rows])
    lb_nat_sota = np.array([float(r["sota_5way_z_ens5"]) for r in lb_nat_rows])

    sp_nat_rows = [r for r in lb_nat_rows if r["cell_or_stratum"] != "DarkMatter_Metagenomic"]
    sp_nat_sota = np.array([float(r["sota_5way_z_ens5"]) for r in sp_nat_rows])

    # Frozen v4.4 threshold transfer audit on 3,000 lockbox naturals
    frozen_transfer = {}
    for fpr in FPR_GRID:
        qkey = f"q{100*(1-fpr):g}"
        thr = oof_thresholds["sota_5way"][qkey]
        per_s = {}
        for st in lb_strata:
            st_scores = np.array([float(r["sota_5way_z_ens5"]) for r in lb_nat_rows if r["cell_or_stratum"] == st])
            per_s[st] = round(float(np.mean(st_scores >= thr)), 5)
        bal_fpr = float(np.mean(list(per_s.values())))
        frozen_transfer[f"target_{fpr*100:g}%"] = {
            "v44_oof_thr": thr,
            "lb_bal_fpr": round(bal_fpr, 5),
            "per_stratum": per_s,
        }
    results["frozen_threshold_transfer_sota_5way"] = frozen_transfer

    opt1_cells = sorted({r["cell"] for r in opt1})
    opt1_summary = {"per_generator": {}, "macro_all8": {}, "macro_nonhomolog7": {}}
    for view_name, filt_fn in [("raw", lambda r: True), ("clean_lt25", lambda r: r["v44_lt25"] == "1")]:
        per_g = {}
        for c in opt1_cells:
            crows = [r for r in opt1 if r["cell"] == c and filt_fn(r)]
            s = np.array([float(r["sota_5way_z_ens5"]) for r in crows])
            m3 = binary_metrics(lb_nat_sota, s, lb_nat_w)
            msp = binary_metrics(sp_nat_sota, s, None)
            # Also exact TPR at frozen v4.4 q99.9, q99.5, q99, q98
            froz = {
                f"tpr@v44_{fpr*100:g}%": round(float(np.mean(s >= oof_thresholds["sota_5way"][f"q{100*(1-fpr):g}"])), 5)
                for fpr in [0.001, 0.005, 0.01, 0.02]
            }
            per_g[c] = {
                "n": len(crows),
                "paradigm": crows[0]["paradigm"],
                "3stratum": {k: round(v, 5) for k, v in m3.items()},
                "swissprot_only": {k: round(v, 5) for k, v in msp.items()},
                "frozen_v44": froz,
            }
        opt1_summary["per_generator"][view_name] = per_g
        for key_scope, subset in [
            ("macro_all8", opt1_cells),
            ("macro_nonhomolog7", [c for c in opt1_cells if c != "profam_1_homolog"]),
        ]:
            opt1_summary[key_scope][view_name] = {
                "3stratum": {
                    k: round(float(np.mean([per_g[c]["3stratum"][k] for c in subset])), 5)
                    for k in per_g[subset[0]]["3stratum"]
                },
                "swissprot_only": {
                    k: round(float(np.mean([per_g[c]["swissprot_only"][k] for c in subset])), 5)
                    for k in per_g[subset[0]]["swissprot_only"]
                },
                "frozen_v44": {
                    k: round(float(np.mean([per_g[c]["frozen_v44"][k] for c in subset])), 5)
                    for k in per_g[subset[0]]["frozen_v44"]
                },
            }
    results["option1_unseen_lockbox"] = opt1_summary

    # ------------------------------------------------------------------
    # 3. Option-3 Lockbox multi-FPR (tracks: heldout regimes, hybrids, pilot, >500aa)
    # ------------------------------------------------------------------
    opt3_summary = {}
    for label, rows_src, track_name, nat_rows_src in [
        ("heldout_regimes_8", opt3_512, "track2_regimes", lb_nat_rows),
        ("hybrids_50pct_2", opt3_512, "track2b_hybrids", lb_nat_rows),
        ("pilot_untouched_19", opt3_512, "track1_pilot", lb_nat_rows),
        ("long_gt500_len512_6", opt3_512, "track3_long", [r for r in opt3_512 if r["role"] == "nat" and r["track"] == "nat_long"]),
        ("long_gt500_len1022_6", opt3_1022, "track3_long", [r for r in opt3_1022 if r["role"] == "nat" and r["track"] == "nat_long"]),
    ]:
        syn_rows = [r for r in rows_src if r["role"] == "syn" and r["track"] == track_name]
        if not syn_rows:
            # discover actual track names if different
            continue
        cells = sorted({r["cell_or_stratum"] for r in syn_rows})
        n_strata = sorted({r["cell_or_stratum"] for r in nat_rows_src})
        n_sc = Counter(r["cell_or_stratum"] for r in nat_rows_src)
        nw = np.array([1.0 / (len(n_strata) * n_sc[r["cell_or_stratum"]]) for r in nat_rows_src])
        ns = np.array([float(r["sota_5way_z_ens5"]) for r in nat_rows_src])
        per_c = {}
        for c in cells:
            ss = np.array([float(r["sota_5way_z_ens5"]) for r in syn_rows if r["cell_or_stratum"] == c])
            per_c[c] = {k: round(v, 5) for k, v in binary_metrics(ns, ss, nw).items()}
        opt3_summary[label] = {
            "n_cells": len(cells),
            "macro": {k: round(float(np.mean([per_c[c][k] for c in cells])), 5) for k in per_c[cells[0]]},
            "per_cell": per_c,
        }

    # Check actual track names in opt3_512 and opt3_1022
    tracks_512 = Counter((r["track"], r["role"]) for r in opt3_512)
    tracks_1022 = Counter((r["track"], r["role"]) for r in opt3_1022)
    results["opt3_track_discovery"] = {
        "len512": {f"{k[0]}|{k[1]}": v for k, v in tracks_512.items()},
        "len1022": {f"{k[0]}|{k[1]}": v for k, v in tracks_1022.items()},
    }
    # Re-run Option-3 cleanly using discovered track names
    opt3_summary = {}
    nat_inrange = [r for r in opt3_512 if r["role"] == "nat" and r["track"] == "nat_inrange"]
    nat_long_512 = [r for r in opt3_512 if r["role"] == "nat" and r["track"] == "nat_long"]
    nat_long_1022 = [r for r in opt3_1022 if r["role"] == "nat" and r["track"] == "nat_long"]
    for tname in sorted({r["track"] for r in opt3_512 if r["role"] == "syn"}):
        nat_ref = nat_long_512 if "long" in tname else nat_inrange
        syn_rows = [r for r in opt3_512 if r["role"] == "syn" and r["track"] == tname]
        cells = sorted({r["cell_or_stratum"] for r in syn_rows})
        n_strata = sorted({r["cell_or_stratum"] for r in nat_ref})
        n_sc = Counter(r["cell_or_stratum"] for r in nat_ref)
        nw = np.array([1.0 / (len(n_strata) * n_sc[r["cell_or_stratum"]]) for r in nat_ref])
        ns = np.array([float(r["sota_5way_z_ens5"]) for r in nat_ref])
        per_c = {
            c: {k: round(v, 5) for k, v in binary_metrics(ns, np.array([float(r["sota_5way_z_ens5"]) for r in syn_rows if r["cell_or_stratum"] == c]), nw).items()}
            for c in cells
        }
        opt3_summary[f"{tname}__len512"] = {
            "n_cells": len(cells),
            "macro": {k: round(float(np.mean([per_c[c][k] for c in cells])), 5) for k in per_c[cells[0]]},
            "per_cell": per_c,
        }
    for tname in sorted({r["track"] for r in opt3_1022 if r["role"] == "syn"}):
        syn_rows = [r for r in opt3_1022 if r["role"] == "syn" and r["track"] == tname]
        cells = sorted({r["cell_or_stratum"] for r in syn_rows})
        n_strata = sorted({r["cell_or_stratum"] for r in nat_long_1022})
        n_sc = Counter(r["cell_or_stratum"] for r in nat_long_1022)
        nw = np.array([1.0 / (len(n_strata) * n_sc[r["cell_or_stratum"]]) for r in nat_long_1022])
        ns = np.array([float(r["sota_5way_z_ens5"]) for r in nat_long_1022])
        per_c = {
            c: {k: round(v, 5) for k, v in binary_metrics(ns, np.array([float(r["sota_5way_z_ens5"]) for r in syn_rows if r["cell_or_stratum"] == c]), nw).items()}
            for c in cells
        }
        opt3_summary[f"{tname}__len1022"] = {
            "n_cells": len(cells),
            "macro": {k: round(float(np.mean([per_c[c][k] for c in cells])), 5) for k in per_c[cells[0]]},
            "per_cell": per_c,
        }
    results["option3_lockbox"] = opt3_summary

    # ------------------------------------------------------------------
    # 4. Ensemble complementarity: arm correlations & leave-one-arm-out ablation
    # ------------------------------------------------------------------
    arm_keys = list(SOTA_WEIGHTS.keys())
    nat_mat = np.column_stack([[float(r[f"{k}_z"]) for r in all_nat_rows] for k in arm_keys])
    syn_rows_oof = [r for r in oof if r["role"] == "syn"]
    syn_mat = np.column_stack([[float(r[f"{k}_z"]) for r in syn_rows_oof] for k in arm_keys])

    nat_corr = np.corrcoef(nat_mat, rowvar=False)
    syn_corr = np.corrcoef(syn_mat, rowvar=False)

    # Leave-one-arm-out ablation on Option-1 unseen lockbox (RAW, 3-stratum) and 5-fold CV pooled
    loa_ablation = {}
    for drop_arm in [None] + arm_keys:
        kept = [k for k in arm_keys if k != drop_arm]
        wsum = sum(SOTA_WEIGHTS[k] for k in kept)
        wmap = {k: SOTA_WEIGHTS[k] / wsum for k in kept}
        label = "full_5way" if drop_arm is None else f"drop_{drop_arm}"

        # Option-1 lockbox score
        lb_n = sum(wmap[k] * np.array([float(r[f"{k}_z_ens5"]) for r in lb_nat_rows]) for k in kept)
        opt1_pauc_all8 = []
        opt1_tpr1_all8 = []
        for c in opt1_cells:
            crows = [r for r in opt1 if r["cell"] == c]
            s = sum(wmap[k] * np.array([float(r[f"{k}_z_ens5"]) for r in crows]) for k in kept)
            m = binary_metrics(lb_n, s, lb_nat_w)
            opt1_pauc_all8.append(m["pauc2"])
            opt1_tpr1_all8.append(m["tpr@1%"])

        # CV 5-fold pooled macro
        cv_n = sum(wmap[k] * np.array([float(r[f"{k}_z"]) for r in all_nat_rows]) for k in kept)
        cv_pauc = []
        cv_tpr1 = []
        for c in syn_cells:
            crows = [r for r in syn_rows_oof if r["cell_or_stratum"] == c]
            s = sum(wmap[k] * np.array([float(r[f"{k}_z"]) for r in crows]) for k in kept)
            m = binary_metrics(cv_n, s, all_nat_w)
            cv_pauc.append(m["pauc2"])
            cv_tpr1.append(m["tpr@1%"])

        loa_ablation[label] = {
            "cv_pauc2": round(float(np.mean(cv_pauc)), 5),
            "cv_tpr1": round(float(np.mean(cv_tpr1)), 5),
            "opt1_pauc2": round(float(np.mean(opt1_pauc_all8)), 5),
            "opt1_tpr1": round(float(np.mean(opt1_tpr1_all8)), 5),
        }

    results["ensemble_complementarity"] = {
        "arms": arm_keys,
        "nat_score_corr": np.round(nat_corr, 4).tolist(),
        "syn_score_corr": np.round(syn_corr, 4).tolist(),
        "leave_one_arm_out": loa_ablation,
    }

    # ------------------------------------------------------------------
    # 5. Length dependence on lockbox naturals & Natural FP forensics on v4.4
    # ------------------------------------------------------------------
    thr_q99 = oof_thresholds["sota_5way"]["q99"]
    len_bins = [(50, 100), (100, 200), (200, 350), (350, 500)]
    lb_len_fpr = {}
    for lo, hi in len_bins:
        sub = [r for r in lb_nat_rows if lo <= int(r["seq_len"]) <= hi]
        sub_s = np.array([float(r["sota_5way_z_ens5"]) for r in sub])
        lb_len_fpr[f"{lo}-{hi}"] = {
            "n": len(sub),
            "fpr@v44_q99": round(float(np.mean(sub_s >= thr_q99)), 5),
            "score_mean": round(float(np.mean(sub_s)), 4),
        }
    results["lockbox_natural_fpr_by_length"] = lb_len_fpr

    # Join v4_sequences.tsv for FP forensics on v4.4 bg_nat
    if V4_SEQS_TSV.exists():
        seq_meta = {}
        with V4_SEQS_TSV.open() as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if r["role"] == "bg_nat":
                    seq_meta[r["v4_idx"]] = r["seq"]
        fp_stats = {"flagged_q99": [], "unflagged": []}
        fp_by_stratum = Counter()
        tot_by_stratum = Counter()
        for r in all_nat_rows:
            s = seq_meta.get(r["v4_idx"], "")
            if not s:
                continue
            sc = float(r["sota_5way_z"])
            st = r["cell_or_stratum"]
            tot_by_stratum[st] += 1
            rec = (len(s), seq_entropy(s), max_hpoly(s), Counter(s).most_common(1)[0][1] / len(s))
            if sc >= thr_q99:
                fp_stats["flagged_q99"].append(rec)
                fp_by_stratum[st] += 1
            else:
                fp_stats["unflagged"].append(rec)
        fp_summary = {}
        for grp, arr in fp_stats.items():
            a = np.array(arr)
            fp_summary[grp] = {
                "n": len(arr),
                "len_med": round(float(np.median(a[:, 0])), 1),
                "entropy_med": round(float(np.median(a[:, 1])), 3),
                "hpoly_ge6_frac": round(float(np.mean(a[:, 2] >= 6)), 4),
                "max_aa_med": round(float(np.median(a[:, 3])), 4),
            }
        fp_summary["per_stratum_fpr_at_q99"] = {
            st: round(fp_by_stratum[st] / tot_by_stratum[st], 5) for st in sorted(tot_by_stratum)
        }
        results["natural_fp_forensics_v44"] = fp_summary

    # ------------------------------------------------------------------
    # 6. Operational Base-Rate / Triage Math (Synthesis Screening vs Metagenomics)
    # ------------------------------------------------------------------
    # Use Option-1 non-homolog / structure-designer TPRs at frozen v4.4 thresholds
    nonhom7_raw = opt1_summary["macro_nonhomolog7"]["raw"]["3stratum"]
    boltz_raw = opt1_summary["per_generator"]["raw"]["boltzgen_denovo"]["3stratum"]
    solmpnn_raw = opt1_summary["per_generator"]["raw"]["soluble_mpnn"]["3stratum"]
    triage_scenarios = []
    for scenario, volume, base_rate, fpr, tpr_label, tpr in [
        ("Synthesis screening (10k orders/mo, 1% AI-designed)", 10_000, 0.01, 0.01, "non-homolog7@1%", nonhom7_raw["tpr@1%"]),
        ("Synthesis screening (10k orders/mo, 1% AI-designed, strict 0.1% FPR)", 10_000, 0.01, 0.001, "non-homolog7@0.1%", nonhom7_raw["tpr@0.1%"]),
        ("Synthesis screening (10k orders/mo, 0.1% malicious/novel, MPNN-like @ 0.1% FPR)", 10_000, 0.001, 0.001, "SolubleMPNN@0.1%", solmpnn_raw["tpr@0.1%"]),
        ("Synthesis screening (10k orders/mo, 0.1% malicious/novel, BoltzGen @ 0.1% FPR)", 10_000, 0.001, 0.001, "BoltzGen@0.1%", boltz_raw["tpr@0.1%"]),
        ("Wastewater metagenomics (1M novel ORFs, 1e-5 AI, DarkMatter 2.0% FPR)", 1_000_000, 1e-5, 0.02, "non-homolog7@1%", nonhom7_raw["tpr@1%"]),
    ]:
        exp_tp = volume * base_rate * tpr
        exp_fp = volume * (1.0 - base_rate) * fpr
        ppv = exp_tp / (exp_tp + exp_fp) if (exp_tp + exp_fp) > 0 else 0.0
        triage_scenarios.append({
            "scenario": scenario,
            "volume": volume,
            "base_rate": base_rate,
            "fpr": fpr,
            "tpr_source": tpr_label,
            "tpr": round(tpr, 4),
            "expected_tp": round(exp_tp, 2),
            "expected_fp": round(exp_fp, 1),
            "ppv": round(ppv, 5),
        })
    results["operational_base_rate_math"] = triage_scenarios

    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n")

    # Readable summary text
    lines = ["PROTEINLENS v4.4 — CPU MULTI-FPR & COMPLEMENTARITY SUMMARY", "=" * 96]
    lines.append("\n1. 5-FOLD CV MULTI-OPERATING-POINT TABLE (cell-balanced, stratum-balanced):")
    lines.append(f"{'Arm':<18} {'AUROC':>8} {'pAUC@2%':>8} {'TPR@0.1%':>9} {'TPR@0.5%':>9} {'TPR@1%':>9} {'TPR@2%':>9} {'TPR@5%':>9}")
    for arm_name, _ in CV_ARMS:
        m = cv_summary[arm_name]
        lines.append(
            f"{arm_name:<18} {m['auroc']['mean']:>8.4f} {m['pauc2']['mean']:>8.4f} "
            f"{m['tpr@0.1%']['mean']*100:>8.2f}% {m['tpr@0.5%']['mean']*100:>8.2f}% "
            f"{m['tpr@1%']['mean']*100:>8.2f}% {m['tpr@2%']['mean']*100:>8.2f}% {m['tpr@5%']['mean']*100:>8.2f}%"
        )

    lines.append("\n2. OPTION-1 UNSEEN-GENERATOR LOCKBOX (5-Way SOTA, RAW vs 3-Stratum Naturals):")
    lines.append(f"{'Generator':<20} {'N':>4} {'AUROC':>7} {'pAUC2':>7} {'@0.1%':>7} {'@0.5%':>7} {'@1.0%':>7} {'@2.0%':>7} {'@5.0%':>7}")
    for c in sorted(opt1_cells, key=lambda x: -opt1_summary["per_generator"]["raw"][x]["3stratum"]["pauc2"]):
        d = opt1_summary["per_generator"]["raw"][c]
        m = d["3stratum"]
        lines.append(
            f"{c:<20} {d['n']:>4} {m['auroc']:>7.4f} {m['pauc2']:>7.4f} "
            f"{m['tpr@0.1%']*100:>6.1f}% {m['tpr@0.5%']*100:>6.1f}% {m['tpr@1%']*100:>6.1f}% "
            f"{m['tpr@2%']*100:>6.1f}% {m['tpr@5%']*100:>6.1f}%"
        )
    for label, key in [("Macro (all 8)", "macro_all8"), ("Macro (7 non-hom)", "macro_nonhomolog7")]:
        m = opt1_summary[key]["raw"]["3stratum"]
        lines.append(
            f"{label:<20} {'-':>4} {m['auroc']:>7.4f} {m['pauc2']:>7.4f} "
            f"{m['tpr@0.1%']*100:>6.1f}% {m['tpr@0.5%']*100:>6.1f}% {m['tpr@1%']*100:>6.1f}% "
            f"{m['tpr@2%']*100:>6.1f}% {m['tpr@5%']*100:>6.1f}%"
        )

    lines.append("\n3. FROZEN v4.4 THRESHOLD TRANSFER ON 3,000 LOCKBOX NATURALS (5-Way SOTA):")
    for k, v in frozen_transfer.items():
        lines.append(f"  {k:<12} thr={v['v44_oof_thr']:+.4f} -> LB bal FPR={v['lb_bal_fpr']*100:.2f}%  {v['per_stratum']}")

    lines.append("\n4. LEAVE-ONE-ARM-OUT ENSEMBLE ABLATION:")
    for k, v in loa_ablation.items():
        lines.append(f"  {k:<22} CV pA2={v['cv_pauc2']:.4f} TPR1={v['cv_tpr1']*100:.2f}% | Opt1 pA2={v['opt1_pauc2']:.4f} TPR1={v['opt1_tpr1']*100:.2f}%")

    lines.append("\n5. NATURAL FP FORENSICS (v4.4 OOF @ q99):")
    lines.append(json.dumps(results.get("natural_fp_forensics_v44", {}), indent=2))

    lines.append("\n6. OPERATIONAL BASE-RATE TRIAGE MATH:")
    for sc in triage_scenarios:
        lines.append(f"  {sc['scenario']}: TPR={sc['tpr']*100:.1f}%, expTP={sc['expected_tp']}, expFP={sc['expected_fp']}, PPV={sc['ppv']*100:.2f}%")

    txt = "\n".join(lines) + "\n"
    OUT_TXT.write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
