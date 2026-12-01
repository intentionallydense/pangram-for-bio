#!/usr/bin/env python3
"""Apples-to-Apples v3 Baselines & Generalization Benchmark (Lockbox-Safe: ZERO Viral/Pilot Touch).

Trains classical / surface / confounder-ceiling baselines on the EXACT v3 Waves 2-7.1 + AuxV26 +
MF_v3_w71 (+ additive-bg) training splits across Folds 0 & 1, evaluates them on identical OOF Part-B
(4,800 naturals across 4 strata + 6,126 synthetics across 31 cells) and Clean W5.5 (<25%-ID, 2,522
seqs across 13 cells), and runs BOTH:
  - 4-Arch Mini-LOAO (Fold 0): PoET-2, EvoDiff, Dayhoff, ProtMamba
  - 4 Stricter Group Holdouts (Fold 0):
      * LOFO_SSM       (drop BOTH Dayhoff + ProtMamba)
      * LOFO_Diffusion (drop EvoDiff + DPLM + DPLM-2)
      * LOFO_Structure (drop ALL structure-conditioned cells)
      * LOCO_Homolog   (drop ALL homolog-conditioned cells)

Also ingests `oof_predictions_v3.tsv` (+ optional `v3_run4_backup/oof_predictions_v3.tsv`) and
`wave55_stress_predictions_v3.tsv` so every baseline sits side-by-side with `trim`, `v2.7`,
`v3 (Run 4)`, and `v3 (Run 5 + additive-bg)`.

Caches baseline predictions to `round2/baselines_v3_cache.npz` so re-running with `--reuse-cache`
after a new v3 training run refreshes all comparison tables in ~2 seconds.

Outputs:
  - `round2/eval_baselines_vs_v3_report.txt`
  - `round2/eval_baselines_vs_v3_summary.json`
  - `round2/baselines_v3_cache.npz`
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import argparse
import csv
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler

ROUND2_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND2_DIR.parent
if str(ROUND2_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND2_DIR))

import audit_full_dataset_confounders as afc  # noqa: E402
import train_lora_detector_v2_6 as v26  # noqa: E402
import train_lora_detector_v2_7 as v27  # noqa: E402
import train_pertoken_detector as base  # noqa: E402
from common import CANONICAL_AA_STR, is_valid_synthetic_seq, parse_fasta  # noqa: E402
from construct_normalizer import normalize_construct_seq  # noqa: E402

SEED = base.SEED
IDX_96 = list(range(0, 22)) + list(range(24, 86)) + list(range(90, 102))
IDX_LEN_ENT = [21, 27, 29]  # trim_len, shannon_ent, max_run
IDX_27_BASE = list(range(0, 20)) + [21, 27, 29, 37, 44, 26]  # 20-AA + len, ent, run, cys, ncpr, n_distinct (plus log_len added)

MINI_LOAO_ARCHS: Tuple[str, ...] = ("PoET-2", "EvoDiff", "Dayhoff", "ProtMamba")
GROUP_HOLDOUTS: Tuple[Tuple[str, str, Set[str]], ...] = (
    ("LOFO_SSM", "arch", {"Dayhoff", "ProtMamba"}),
    ("LOFO_Diffusion", "arch", {"EvoDiff", "DPLM", "DPLM-2"}),
    ("LOFO_Structure", "cond", {"structure"}),
    ("LOCO_Homolog", "cond", {"homolog"}),
)

LOW_CONFOUNDER_CELLS: Set[str] = {
    "poet2_homolog", "dayhoff_3b_homolog", "protmamba_qlfix",
    "poet2_fulldist", "dayhoff_170m_fulldist", "EvoDiff",
    "evo_38m_base", "evo_640m_qlfix", "pg2_fulldist_clean",
}
HIGH_CONFOUNDER_CELLS: Set[str] = {
    "ProteinMPNN", "ESM-3_Open", "dplm2_650m_invfold", "dplm2_650m_uncond",
    "dplm2_650m_uncond_soft", "poet2_uncond", "dplm_650m_base", "dplm_150m_base",
    "ESM-IF1", "Saprot", "progen3_762m_uncond", "dayhoff_170m_uncond",
}


def compute_pauc_at_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float = 0.02) -> float:
    """Normalized partial AUROC in [0, 1] matching `train_lora_detector_v2_7.py`."""
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, scores, max_fpr=max_fpr))


def extract_27d(X96_full: np.ndarray) -> np.ndarray:
    """27-d [20-AA, trim_len, log(trim_len), shannon_ent, max_run, aa_C, ncpr, n_distinct/20]."""
    L = np.maximum(1.0, X96_full[:, 21])
    return np.column_stack(
        [
            X96_full[:, :20],
            L,
            np.log(L),
            X96_full[:, 27],
            X96_full[:, 29],
            X96_full[:, 1],   # aa_C
            X96_full[:, 44],  # ncpr
            X96_full[:, 26] / 20.0,
        ]
    ).astype(np.float32)


def nearest_centroid_cosine(X_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray, X_ev: np.ndarray) -> np.ndarray:
    m1 = y_tr > 0.5
    m0 = ~m1
    w1 = w_tr[m1].astype(np.float64)
    w0 = w_tr[m0].astype(np.float64)
    mu1 = np.average(X_tr[m1].astype(np.float64), axis=0, weights=w1)
    mu0 = np.average(X_tr[m0].astype(np.float64), axis=0, weights=w0)
    mu1 /= max(1e-12, float(np.linalg.norm(mu1)))
    mu0 /= max(1e-12, float(np.linalg.norm(mu0)))
    norms = np.maximum(1e-12, np.linalg.norm(X_ev.astype(np.float64), axis=1))
    return ((X_ev @ mu1) / norms - (X_ev @ mu0) / norms).astype(np.float32)


def fit_predict_baseline(
    kind: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_ev: np.ndarray,
    seed: int = SEED,
) -> np.ndarray:
    w_norm = w_tr.astype(np.float64)
    w_norm = w_norm * (len(w_norm) / max(1e-9, float(np.sum(w_norm))))
    if kind == "nb":
        sc = StandardScaler()
        clf = GaussianNB()
        clf.fit(sc.fit_transform(X_tr), y_tr, sample_weight=w_norm)
        p = np.clip(clf.predict_proba(sc.transform(X_ev))[:, 1], 1e-6, 1.0 - 1e-6)
        return np.log(p / (1.0 - p)).astype(np.float32)
    if kind == "nc":
        return nearest_centroid_cosine(X_tr, y_tr, w_norm, X_ev)
    if kind == "lr":
        sc = StandardScaler()
        clf = LogisticRegression(C=0.5, max_iter=1000, random_state=seed)
        clf.fit(sc.fit_transform(X_tr), y_tr, sample_weight=w_norm)
        return clf.decision_function(sc.transform(X_ev)).astype(np.float32)
    if kind == "hgb":
        clf = HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=6,
            max_bins=128,
            learning_rate=0.07,
            min_samples_leaf=30,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=15,
            random_state=seed,
        )
        clf.fit(X_tr, y_tr, sample_weight=w_norm)
        p = np.clip(clf.predict_proba(X_ev)[:, 1], 1e-6, 1.0 - 1e-6)
        return np.log(p / (1.0 - p)).astype(np.float32)
    raise ValueError(kind)


def compute_v3_split_weights(
    pos_cnames: Sequence[str],
    neg_strata: Sequence[str],
    neg_is_aux_or_tr: np.ndarray,
    neg_is_mf: np.ndarray,
    pos_to_neg_idx: Dict[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact v3 decoupled + additive-bg training weights (`w_pos`, `w_neg`) matching
    `train_lora_detector_v2_7.py --syn-grad-budget-profile v3 --matched-family-bg-mode decoupled --matched-family-additive-bg`."""
    w_pos = v27.compute_v27_pos_cell_weights(pos_cnames, grad_budgets=v27.DEFAULT_V3_SYN_CELL_GRAD_BUDGETS)
    w_pos_tot = float(np.sum(w_pos))

    n_neg = len(neg_strata)
    w_mf = np.zeros(n_neg, dtype=np.float64)
    for i_p, j_n in pos_to_neg_idx.items():
        w_mf[j_n] += float(w_pos[i_p])
    w_mf_sum = float(np.sum(w_mf))
    target_bg_w = max(0.25 * w_pos_tot, w_pos_tot - w_mf_sum)

    shares = v27.DEFAULT_V3_UNPAIRED_BG_STRATUM_SHARES
    st_arr = np.array(neg_strata)
    w_bg = np.zeros(n_neg, dtype=np.float64)
    active_sts = [st for st in shares if np.any(neg_is_aux_or_tr & (st_arr == st))]
    sum_sh = sum(shares[st] for st in active_sts)
    for st in active_sts:
        m = neg_is_aux_or_tr & (st_arr == st)
        alloc = target_bg_w * (shares[st] / max(1e-9, sum_sh))
        w_bg[m] = alloc / float(np.sum(m))
    w_neg = (w_bg + w_mf).astype(np.float32)
    return w_pos.astype(np.float32), w_neg


def eval_metrics_block(
    nat_scores_by_fold: Dict[int, np.ndarray],
    nat_strata_by_fold: Dict[int, np.ndarray],
    syn_scores_by_fold: Dict[int, Dict[str, np.ndarray]],
    w55_scores_by_cell: Dict[str, np.ndarray],
    w55_clean_mask_by_cell: Dict[str, np.ndarray],
    folds: Sequence[int],
) -> Dict[str, float]:
    """Compute exact 2-fold cell-balanced Part-B + Clean W5.5 metrics matching `train_head_detector_v3_report.txt`."""
    pb_pauc2_f, pb_auc_f, pb_tpr1_f, pb_ind_f, pb_dark_f, pb_dom_f = [], [], [], [], [], []
    dk_at_ind1_f = []
    cond_tprs: Dict[str, List[float]] = defaultdict(list)
    low_c_tprs, high_c_tprs = [], []

    for fi in folds:
        ns = nat_scores_by_fold[fi]
        nst = nat_strata_by_fold[fi]
        thr_pool = float(np.quantile(ns, 0.99))
        m_ind = nst == "Pre2021_InDist"
        m_dark = nst == "DarkMatter_Metagenomic"
        m_dom = nst == "Excised_Domains"
        thr_ind = float(np.quantile(ns[m_ind], 0.99))
        thr_dark = float(np.quantile(ns[m_dark], 0.99))
        thr_dom = float(np.quantile(ns[m_dom], 0.99))
        dk_at_ind1_f.append(float(np.mean(ns[m_dark] > thr_ind)))

        c_p2, c_auc, c_tp, c_ti, c_td, c_tdom = [], [], [], [], [], []
        for cname, ss in syn_scores_by_fold[fi].items():
            if len(ss) == 0:
                continue
            y = np.r_[np.ones(len(ss)), np.zeros(len(ns))]
            sc = np.r_[ss, ns]
            c_p2.append(compute_pauc_at_fpr(y, sc, 0.02))
            c_auc.append(float(roc_auc_score(y, sc)))
            tp = float(np.mean(ss > thr_pool))
            c_tp.append(tp)
            c_ti.append(float(np.mean(ss > thr_ind)))
            c_td.append(float(np.mean(ss > thr_dark)))
            c_tdom.append(float(np.mean(ss > thr_dom)))
            cond_tprs[afc.infer_conditioning(cname)].append(tp)
            if cname in LOW_CONFOUNDER_CELLS:
                low_c_tprs.append(tp)
            if cname in HIGH_CONFOUNDER_CELLS:
                high_c_tprs.append(tp)
        pb_pauc2_f.append(float(np.mean(c_p2)))
        pb_auc_f.append(float(np.mean(c_auc)))
        pb_tpr1_f.append(float(np.mean(c_tp)))
        pb_ind_f.append(float(np.mean(c_ti)))
        pb_dark_f.append(float(np.mean(c_td)))
        pb_dom_f.append(float(np.mean(c_tdom)))

    # Clean W5.5 metrics evaluated against fold-average pooled & InD natural pools
    w55_p2_f, w55_auc_f, w55_tp_f, w55_ti_f = [], [], [], []
    for fi in folds:
        ns = nat_scores_by_fold[fi]
        nst = nat_strata_by_fold[fi]
        thr_pool = float(np.quantile(ns, 0.99))
        thr_ind = float(np.quantile(ns[nst == "Pre2021_InDist"], 0.99))
        cp2, cauc, ctp, cti = [], [], [], []
        for cname, ss in w55_scores_by_cell.items():
            cm = w55_clean_mask_by_cell[cname]
            sc_c = ss[cm]
            if len(sc_c) == 0:
                continue
            y = np.r_[np.ones(len(sc_c)), np.zeros(len(ns))]
            cp2.append(compute_pauc_at_fpr(y, np.r_[sc_c, ns], 0.02))
            cauc.append(float(roc_auc_score(y, np.r_[sc_c, ns])))
            ctp.append(float(np.mean(sc_c > thr_pool)))
            cti.append(float(np.mean(sc_c > thr_ind)))
        if cp2:
            w55_p2_f.append(float(np.mean(cp2)))
            w55_auc_f.append(float(np.mean(cauc)))
            w55_tp_f.append(float(np.mean(ctp)))
            w55_ti_f.append(float(np.mean(cti)))

    return {
        "pb_pauc2": float(np.mean(pb_pauc2_f)),
        "pb_auc": float(np.mean(pb_auc_f)),
        "pb_tpr1_pool": float(np.mean(pb_tpr1_f)),
        "pb_tpr1_ind": float(np.mean(pb_ind_f)),
        "pb_tpr1_dark": float(np.mean(pb_dark_f)),
        "pb_tpr1_dom": float(np.mean(pb_dom_f)),
        "dk_at_ind1": float(np.mean(dk_at_ind1_f)),
        "w55_cln_pauc2": float(np.mean(w55_p2_f)) if w55_p2_f else float("nan"),
        "w55_cln_auc": float(np.mean(w55_auc_f)) if w55_auc_f else float("nan"),
        "w55_cln_tpr1_pool": float(np.mean(w55_tp_f)) if w55_tp_f else float("nan"),
        "w55_cln_tpr1_ind": float(np.mean(w55_ti_f)) if w55_ti_f else float("nan"),
        "tpr1_uncond": float(np.mean(cond_tprs["uncond"])) if cond_tprs["uncond"] else float("nan"),
        "tpr1_structure": float(np.mean(cond_tprs["structure"])) if cond_tprs["structure"] else float("nan"),
        "tpr1_homolog": float(np.mean(cond_tprs["homolog"])) if cond_tprs["homolog"] else float("nan"),
        "tpr1_ec_tag": float(np.mean(cond_tprs["ec_tag"])) if cond_tprs["ec_tag"] else float("nan"),
        "tpr1_low_conf": float(np.mean(low_c_tprs)) if low_c_tprs else float("nan"),
        "tpr1_high_conf": float(np.mean(high_c_tprs)) if high_c_tprs else float("nan"),
    }


def load_tsv_model_metrics(
    oof_path: Path,
    w55_path: Path,
    mode_col: str,
    folds: Sequence[int],
) -> Optional[Dict[str, float]]:
    if not oof_path.is_file() or not w55_path.is_file():
        return None
    nat_s: Dict[int, List[float]] = defaultdict(list)
    nat_st: Dict[int, List[str]] = defaultdict(list)
    syn_s: Dict[int, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    with open(oof_path, encoding="utf-8") as fh:
        r = csv.DictReader(fh, delimiter="\t")
        if f"logit_{mode_col}" not in (r.fieldnames or []):
            return None
        for row in r:
            fi = int(row["fold"])
            if fi not in folds:
                continue
            val = float(row[f"logit_{mode_col}"])
            if not math.isfinite(val):
                return None
            if row["kind"] == "natural":
                nat_s[fi].append(val)
                nat_st[fi].append(row["source"])
            else:
                syn_s[fi][row["source"]].append(val)
    w55_s: Dict[str, List[float]] = defaultdict(list)
    w55_cm: Dict[str, List[bool]] = defaultdict(list)
    with open(w55_path, encoding="utf-8") as fh:
        r = csv.DictReader(fh, delimiter="\t")
        if f"ens_logit_{mode_col}" not in (r.fieldnames or []):
            return None
        for row in r:
            val = float(row[f"ens_logit_{mode_col}"])
            w55_s[row["cell"]].append(val)
            w55_cm[row["cell"]].append(row.get("is_clean_lt25_cov80", "1") == "1")
    return eval_metrics_block(
        nat_scores_by_fold={f: np.array(v, dtype=np.float32) for f, v in nat_s.items()},
        nat_strata_by_fold={f: np.array(v) for f, v in nat_st.items()},
        syn_scores_by_fold={f: {c: np.array(vs, dtype=np.float32) for c, vs in d.items()} for f, d in syn_s.items()},
        w55_scores_by_cell={c: np.array(v, dtype=np.float32) for c, v in w55_s.items()},
        w55_clean_mask_by_cell={c: np.array(v, dtype=bool) for c, v in w55_cm.items()},
        folds=folds,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Apples-to-apples v3 baselines & generalization suite (lockbox-safe).")
    ap.add_argument("--folds", type=str, default="0,1")
    ap.add_argument("--reuse-cache", action="store_true", help="Reuse cached baseline predictions & refresh v3 TSV comparison only.")
    ap.add_argument("--v3-oof", type=str, default=str(ROUND2_DIR / "oof_predictions_v3.tsv"))
    ap.add_argument("--v3-w55", type=str, default=str(ROUND2_DIR / "wave55_stress_predictions_v3.tsv"))
    ap.add_argument("--v3-run4-dir", type=str, default=str(ROUND2_DIR / "v3_run4_backup"))
    args = ap.parse_args()

    t0 = time.time()
    folds = [int(x.strip()) for x in args.folds.split(",") if x.strip()]
    cache_path = ROUND2_DIR / "baselines_v3_cache.json"

    if args.reuse_cache and cache_path.is_file():
        print(f"[reuse-cache] Loading cached baseline metrics from {cache_path}...")
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        baseline_results: Dict[str, Dict[str, float]] = cached["baseline_results"]
        loao_results: Dict[str, Dict[str, Dict[str, float]]] = cached["loao_results"]
        group_holdout_results: Dict[str, Dict[str, Dict[str, float]]] = cached["group_holdout_results"]
    else:
        print("[1/5] Loading exact v3 Waves 2-7.1 + AuxV26 + MF_v3_w71 training & eval pools (0 viral/pilot touch)...")
        nat_fasta = ROUND2_DIR / "natural_strata_12k.fasta"
        cells, nat = base.load_pertoken_benchmark_sequences(nat_fasta, wave5_dir=REPO_ROOT / "sequences_wave5_filtered")
        base.filter_wave3_near_nat_90(cells)
        clean_names = list(cells.keys())
        arch_by_cell = {c: cells[c].spec.arch for c in clean_names}
        cond_by_cell = {c: cells[c].spec.conditioning for c in clean_names}

        seen_locked = set(nat.seqs)
        for cd in cells.values():
            seen_locked.update(cd.seqs)

        w55_pools = base.load_wave55_auxiliary_pool(REPO_ROOT / "sequences_wave55_filtered", cells, holdout_frac=0.15, extra_seen=seen_locked)
        w55_cell_names = [c for _, c, _ in base.WAVE55_AUX_SPECS if c in w55_pools]
        w55_excl_shas = v27.load_w55_train_leak_exclusions(ROUND2_DIR / "w55_train_leak_exclusions_v3.tsv")
        w55_clean_shas = {afc.seq_sha256(s) for _, s in parse_fasta(ROUND2_DIR / "w55_holdout_clean_lt25.fasta")}

        seen_plus_w55 = set(seen_locked)
        for wp in w55_pools.values():
            seen_plus_w55.update(wp.mine_seqs)
            seen_plus_w55.update(wp.eval_seqs)

        # Load AuxV26 minus strict exclusions (exact parity with train_lora_detector_v2_7.py)
        aux_nat_p = ROUND2_DIR / "natural_aux_hardmine_v26.fasta"
        aux_strict_excl = v27.load_aux_v26_strict_exclusion_shas(
            ROUND2_DIR / "aux_v26_strict_exclusions.tsv", aux_nat_p
        )

        aux_seqs_list: List[str] = []
        aux_strata_list: List[str] = []
        for h, s in parse_fasta(aux_nat_p):
            if is_valid_synthetic_seq(s) and s not in seen_plus_w55 and afc.seq_sha256(s) not in aux_strict_excl:
                aux_seqs_list.append(s)
                aux_strata_list.append(afc.extract_stratum(h))
        seen_plus_aux = set(seen_plus_w55) | set(aux_seqs_list)

        # Load W6 + W7 (with ProtMamba manifest) + W7.1 (with ZymCTRL manifest)
        wave6_pools = v26.load_wave6_training_pool(REPO_ROOT / "sequences_wave6_filtered", cells=cells, cap_per_cell=0, extra_seen=seen_plus_aux)
        seen_plus_w6 = set(seen_plus_aux)
        for p in wave6_pools.values():
            seen_plus_w6.update(p.mine_seqs)
        w7_keep_map = v27.load_ql_keep_manifest(
            ROUND2_DIR / "w7_protmamba_ql_keep_manifest.tsv", default_cells=("protmamba_qlfix",)
        )
        wave7_pools = v27.load_extra_wave_training_pool(
            REPO_ROOT / "sequences_wave7_filtered",
            cells=cells,
            wave_tag="Wave7",
            cap_per_cell=0,
            extra_seen=seen_plus_w6,
            keep_shas_by_cell=w7_keep_map,
        )
        seen_plus_w7 = set(seen_plus_w6)
        for p in wave7_pools.values():
            seen_plus_w7.update(p.mine_seqs)
        w71_keep_map = v27.load_ql_keep_manifest(
            ROUND2_DIR / "w71_zymctrl_ql_keep_manifest.tsv", default_cells=("zymctrl_base", "zymctrl_fulldist")
        )
        wave71_pools = v27.load_extra_wave_training_pool(
            REPO_ROOT / "sequences_wave71_filtered",
            cells=cells,
            wave_tag="Wave71",
            cap_per_cell=0,
            extra_seen=seen_plus_w7,
            keep_shas_by_cell=w71_keep_map,
        )

        # Load matched-family catalog (v3_w71) for exact additive-bg natural admission & eval-parent/sibling blocking
        mf_cat = v27.load_matched_family_catalog(
            ROUND2_DIR / "matched_family_pairs_v3_w71.tsv",
            ROUND2_DIR / "natural_matched_family_v3_w71.fasta",
        )
        assert mf_cat is not None
        mf_syn_to_nat = mf_cat.syn_sha_to_nat_sha
        mf_nat_to_seq = mf_cat.nat_sha_to_seq
        mf_nat_to_st = mf_cat.nat_sha_to_stratum
        mf_all_syn_to_nat = mf_cat.all_syn_sha_to_nat_sha
        mf_colliding_syn = mf_cat.colliding_syn_shas
        mf_all_syn_to_tmpl = mf_cat.all_syn_sha_to_tmpl
        mf_tmpl_to_nat_shas = mf_cat.tmpl_to_nat_shas
        mf_w55_holdout_nat_shas = mf_cat.w55_holdout_nat_shas

        # Build single deduplicated master sequence list for fast one-shot parallel feature extraction!
        master_seqs: List[str] = []
        seq_to_mid: Dict[str, int] = {}

        def reg(seq_iter: Sequence[str]) -> np.ndarray:
            ids = []
            for s in seq_iter:
                mid = seq_to_mid.get(s)
                if mid is None:
                    mid = len(master_seqs)
                    master_seqs.append(s)
                    seq_to_mid[s] = mid
                ids.append(mid)
            return np.array(ids, dtype=np.int64)

        nat_mids = reg(nat.seqs)
        pb_mids = {c: reg(cells[c].seqs) for c in clean_names}
        w55_mine_mids = {c: reg([s for s in w55_pools[c].mine_seqs if afc.seq_sha256(s) not in w55_excl_shas]) for c in w55_cell_names}
        w55_eval_mids = {c: reg(w55_pools[c].eval_seqs) for c in w55_cell_names}
        w55_clean_masks = {c: np.array([afc.seq_sha256(s) in w55_clean_shas for s in w55_pools[c].eval_seqs], dtype=bool) for c in w55_cell_names}
        w6_mids = {c: reg([s for s in wave6_pools[c].mine_seqs if afc.seq_sha256(s) not in w55_excl_shas]) for c in wave6_pools}
        w7_mids = {c: reg([s for s in wave7_pools[c].mine_seqs if afc.seq_sha256(s) not in w55_excl_shas]) for c in wave7_pools}
        w71_mids = {c: reg([s for s in wave71_pools[c].mine_seqs if afc.seq_sha256(s) not in w55_excl_shas]) for c in wave71_pools}
        aux_mids = reg(aux_seqs_list)
        mf_extra_seqs = [s for sh, s in mf_nat_to_seq.items() if s not in seq_to_mid]
        reg(mf_extra_seqs)

        print(f"[2/5] Extracting 96d rich features + 400 dipeptides across {len(master_seqs)} unique v3 sequences...")
        t_f = time.time()
        X_full, D_all, _, _, _, _, _ = afc.extract_features_parallel(master_seqs)
        X_27 = extract_27d(X_full)
        X_96 = X_full[:, IDX_96]
        X_427 = np.hstack([X_27, D_all])
        X_496 = np.hstack([X_96, D_all])
        master_shas = [afc.seq_sha256(s) for s in master_seqs]
        print(f"   Feature extraction done in {time.time() - t_f:.1f}s.")

        nat_folds = base.get_nat_folds(nat, n_folds=5, seed=SEED)
        syn_folds = base.per_cell_folds(cells, clean_names, n_folds=5, seed=SEED)
        nat_strata_arr = np.array(nat.strata)

        # Helper to assemble exact fold-safe v3+additive-bg training data for any fold + optional holdout filter
        def assemble_v3_train(
            fi: int,
            exclude_arches: Optional[Set[str]] = None,
            exclude_conds: Optional[Set[str]] = None,
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            ex_a = exclude_arches or set()
            ex_c = exclude_conds or set()

            def keep_cell(c: str) -> bool:
                return (arch_by_cell[c] not in ex_a) and (cond_by_cell[c] not in ex_c)

            nat_tr_l, nat_te_l = nat_folds[fi]
            # Eval WT parent shas (blocked from all training naturals!)
            eval_syn_shas: Set[str] = set()
            for c in clean_names:
                ev_m = pb_mids[c][syn_folds[c][fi][1]] if keep_cell(c) else pb_mids[c]
                for m in ev_m:
                    eval_syn_shas.add(master_shas[int(m)])
            for c in w55_cell_names:
                for m in w55_eval_mids[c]:
                    eval_syn_shas.add(master_shas[int(m)])
            forb_nat_shas: Set[str] = set(mf_w55_holdout_nat_shas)
            for ss in eval_syn_shas:
                ns = mf_all_syn_to_nat.get(ss)
                if ns:
                    forb_nat_shas.add(ns)
                tk = mf_all_syn_to_tmpl.get(ss)
                if tk is not None:
                    forb_nat_shas.update(mf_tmpl_to_nat_shas.get(tk, ()))

            # Positives: Part-B train + W5.5 mine + W6 + W7 + W7.1 (filtered by keep_cell & drop colliding syn)
            pos_ids: List[int] = []
            pos_cnames: List[str] = []
            for c in clean_names:
                if not keep_cell(c):
                    continue
                for pool_arr in [
                    pb_mids[c][syn_folds[c][fi][0]],
                    w55_mine_mids.get(c, np.empty(0, dtype=np.int64)),
                    w6_mids.get(c, np.empty(0, dtype=np.int64)),
                    w7_mids.get(c, np.empty(0, dtype=np.int64)),
                    w71_mids.get(c, np.empty(0, dtype=np.int64)),
                ]:
                    for m in pool_arr.tolist():
                        if master_shas[m] in mf_colliding_syn:
                            continue
                        pos_ids.append(m)
                        pos_cnames.append(c)

            # Background naturals: Fold-train Nat12k + ALL non-forbidden AuxV26 (exact additive-bg!)
            neg_ids: List[int] = []
            neg_strata: List[str] = []
            neg_is_bg: List[bool] = []
            neg_mid_to_idx: Dict[int, int] = {}

            for idx_l in nat_tr_l:
                m = int(nat_mids[idx_l])
                neg_mid_to_idx[m] = len(neg_ids)
                neg_ids.append(m)
                neg_strata.append(str(nat_strata_arr[idx_l]))
                neg_is_bg.append(True)
            for idx_a, m in enumerate(aux_mids.tolist()):
                if master_shas[m] in forb_nat_shas:
                    continue
                if m not in neg_mid_to_idx:
                    neg_mid_to_idx[m] = len(neg_ids)
                    neg_ids.append(m)
                    neg_strata.append(aux_strata_list[idx_a])
                    neg_is_bg.append(True)

            # Matched-family naturals (reuse existing bg row or append extra mf-only row!)
            pos_to_neg_idx: Dict[int, int] = {}
            for i_p, m_p in enumerate(pos_ids):
                n_sha = mf_syn_to_nat.get(master_shas[m_p])
                if not n_sha or n_sha in forb_nat_shas:
                    continue
                n_seq = mf_nat_to_seq.get(n_sha)
                if not n_seq:
                    continue
                m_n = seq_to_mid[n_seq]
                j_n = neg_mid_to_idx.get(m_n)
                if j_n is None:
                    j_n = len(neg_ids)
                    neg_mid_to_idx[m_n] = j_n
                    neg_ids.append(m_n)
                    neg_strata.append(mf_nat_to_st[n_sha])
                    neg_is_bg.append(False)
                pos_to_neg_idx[i_p] = j_n

            w_pos, w_neg = compute_v3_split_weights(
                pos_cnames=pos_cnames,
                neg_strata=neg_strata,
                neg_is_aux_or_tr=np.array(neg_is_bg, dtype=bool),
                neg_is_mf=np.array([j in set(pos_to_neg_idx.values()) for j in range(len(neg_ids))], dtype=bool),
                pos_to_neg_idx=pos_to_neg_idx,
            )
            tr_mids = np.array(pos_ids + neg_ids, dtype=np.int64)
            y_tr = np.r_[np.ones(len(pos_ids), dtype=np.int32), np.zeros(len(neg_ids), dtype=np.int32)]
            w_tr = np.concatenate([w_pos, w_neg]).astype(np.float32)
            return tr_mids, y_tr, w_tr, np.array([len(pos_ids), len(neg_ids)], dtype=np.int64)

        BASELINES: List[Tuple[str, str, np.ndarray]] = [
            ("Stat: Len+Ent+Run (LogReg v3)", "lr", X_full[:, IDX_LEN_ENT]),
            ("Stat: 27d AA+Scalars (NaiveBayes v3)", "nb", X_27),
            ("Stat: 400d Dipeptide (Cosine NC v3)", "nc", D_all),
            ("Stat: 27d AA+Scalars (LogReg v3)", "lr", X_27),
            ("Stat: 427d AA+Dipep (LogReg v3)", "lr", X_427),
            ("Stat: 427d AA+Dipep (HistGB v3)", "hgb", X_427),
            ("Stat: 96d Rich Confounders (HistGB v3)", "hgb", X_96),
            ("Stat: 96d+400 Dipep (LogReg v3)", "lr", X_496),
        ]

        # [3/5] 2-Fold Part-B + Clean W5.5 for all 8 baselines
        print(f"[3/5] Running 8 classical/surface baselines on exact v3+add_bg splits (folds={folds})...")
        b_nat_s: Dict[str, Dict[int, np.ndarray]] = {b[0]: {} for b in BASELINES}
        b_nat_st: Dict[int, np.ndarray] = {}
        b_syn_s: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {b[0]: {f: {} for f in folds} for b in BASELINES}
        b_w55_s: Dict[str, Dict[str, List[np.ndarray]]] = {b[0]: defaultdict(list) for b in BASELINES}

        for fi in folds:
            tr_mids, y_tr, w_tr, counts = assemble_v3_train(fi)
            _, nat_te_l = nat_folds[fi]
            nat_te_mids = nat_mids[nat_te_l]
            b_nat_st[fi] = nat_strata_arr[nat_te_l]
            ev_mids_list = [nat_te_mids]
            slices_pb = {}
            off = len(nat_te_mids)
            for c in clean_names:
                cm = pb_mids[c][syn_folds[c][fi][1]]
                ev_mids_list.append(cm)
                slices_pb[c] = (off, off + len(cm))
                off += len(cm)
            slices_w55 = {}
            for c in w55_cell_names:
                cm = w55_eval_mids[c]
                ev_mids_list.append(cm)
                slices_w55[c] = (off, off + len(cm))
                off += len(cm)
            ev_mids = np.concatenate(ev_mids_list)
            print(f"  Fold {fi}: train pos={counts[0]}, neg={counts[1]}, eval={len(ev_mids)}")

            for bname, bkind, Xmat in BASELINES:
                tb = time.time()
                sc_ev = fit_predict_baseline(bkind, Xmat[tr_mids], y_tr, w_tr, Xmat[ev_mids], seed=SEED + fi)
                b_nat_s[bname][fi] = sc_ev[: len(nat_te_mids)]
                for c, (a, b) in slices_pb.items():
                    b_syn_s[bname][fi][c] = sc_ev[a:b]
                for c, (a, b) in slices_w55.items():
                    b_w55_s[bname][c].append(sc_ev[a:b])
                print(f"    {bname:<40} done ({time.time() - tb:.1f}s)")

        baseline_results = {}
        for bname, _, _ in BASELINES:
            w55_avg = {c: np.mean(np.vstack(vs), axis=0) for c, vs in b_w55_s[bname].items()}
            baseline_results[bname] = eval_metrics_block(
                nat_scores_by_fold=b_nat_s[bname],
                nat_strata_by_fold=b_nat_st,
                syn_scores_by_fold=b_syn_s[bname],
                w55_scores_by_cell=w55_avg,
                w55_clean_mask_by_cell=w55_clean_masks,
                folds=folds,
            )

        # [4/5] 4-Arch Mini-LOAO + 4 Stricter Group Holdouts (Fold 0) for top surface baselines!
        TOP_GEN_BASELINES = [
            ("Stat: 27d AA+Scalars (LogReg v3)", "lr", X_27),
            ("Stat: 427d AA+Dipep (HistGB v3)", "hgb", X_427),
            ("Stat: 96d Rich Confounders (HistGB v3)", "hgb", X_96),
        ]
        print("[4/5] Running Fold-0 Zero-Shot Generalization (4-Arch Mini-LOAO + 4 LOFO/LOCO Group Holdouts)...")
        _, nat_te0_l = nat_folds[0]
        nat_te0_mids = nat_mids[nat_te0_l]

        def eval_holdout_split(
            label: str,
            ex_a: Optional[Set[str]],
            ex_c: Optional[Set[str]],
        ) -> Dict[str, Dict[str, float]]:
            tr_mids, y_tr, w_tr, _ = assemble_v3_train(0, exclude_arches=ex_a, exclude_conds=ex_c)
            held_pb_cells = [
                c for c in clean_names
                if (ex_a and arch_by_cell[c] in ex_a) or (ex_c and cond_by_cell[c] in ex_c)
            ]
            held_w55_cells = [
                c for c in w55_cell_names
                if (ex_a and arch_by_cell[c] in ex_a) or (ex_c and cond_by_cell[c] in ex_c)
            ]
            ev_list = [nat_te0_mids]
            off = len(nat_te0_mids)
            sl_pb, sl_w55 = {}, {}
            for c in held_pb_cells:
                cm = pb_mids[c][syn_folds[c][0][1]]
                ev_list.append(cm)
                sl_pb[c] = (off, off + len(cm))
                off += len(cm)
            for c in held_w55_cells:
                cm = w55_eval_mids[c][w55_clean_masks[c]]
                ev_list.append(cm)
                sl_w55[c] = (off, off + len(cm))
                off += len(cm)
            ev_mids = np.concatenate(ev_list)

            res_h: Dict[str, Dict[str, float]] = {}
            for bname, bkind, Xmat in TOP_GEN_BASELINES:
                sc_ev = fit_predict_baseline(bkind, Xmat[tr_mids], y_tr, w_tr, Xmat[ev_mids], seed=SEED + 200)
                ns = sc_ev[: len(nat_te0_mids)]
                thr1 = float(np.quantile(ns, 0.99))
                pb_p2, pb_tp = [], []
                for c, (a, b) in sl_pb.items():
                    ss = sc_ev[a:b]
                    if len(ss) == 0:
                        continue
                    y = np.r_[np.ones(len(ss)), np.zeros(len(ns))]
                    pb_p2.append(compute_pauc_at_fpr(y, np.r_[ss, ns], 0.02))
                    pb_tp.append(float(np.mean(ss > thr1)))
                w_p2, w_tp = [], []
                for c, (a, b) in sl_w55.items():
                    ss = sc_ev[a:b]
                    if len(ss) == 0:
                        continue
                    y = np.r_[np.ones(len(ss)), np.zeros(len(ns))]
                    w_p2.append(compute_pauc_at_fpr(y, np.r_[ss, ns], 0.02))
                    w_tp.append(float(np.mean(ss > thr1)))
                res_h[bname] = {
                    "pb_pauc2": float(np.mean(pb_p2)) if pb_p2 else float("nan"),
                    "pb_tpr1": float(np.mean(pb_tp)) if pb_tp else float("nan"),
                    "w55_pauc2": float(np.mean(w_p2)) if w_p2 else float("nan"),
                    "w55_tpr1": float(np.mean(w_tp)) if w_tp else float("nan"),
                }
            print(f"  Holdout {label:<16}: 96d-HGB PB pAUC2={res_h['Stat: 96d Rich Confounders (HistGB v3)']['pb_pauc2']:.4f} (@1%={100*res_h['Stat: 96d Rich Confounders (HistGB v3)']['pb_tpr1']:.1f}%)")
            return res_h

        loao_results = {arch: eval_holdout_split(f"LOAO:{arch}", {arch}, None) for arch in MINI_LOAO_ARCHS}
        group_holdout_results = {}
        for gname, gkind, gvals in GROUP_HOLDOUTS:
            group_holdout_results[gname] = eval_holdout_split(
                gname, gvals if gkind == "arch" else None, gvals if gkind == "cond" else None
            )

        cache_path.write_text(
            json.dumps(
                {
                    "baseline_results": baseline_results,
                    "loao_results": loao_results,
                    "group_holdout_results": group_holdout_results,
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

    # [5/5] Ingest live v2.7, v3 Run 4, and latest v3 predictions for side-by-side comparison!
    print("[5/5] Assembling apples-to-apples report against v2.7 and v3 TSVs...")
    v3_oof = Path(args.v3_oof)
    v3_w55 = Path(args.v3_w55)
    run4_dir = Path(args.v3_run4_dir)

    esm_rows: List[Tuple[str, Optional[Dict[str, float]]]] = [
        ("Frozen ESM-2: L33 Linear (`trim`)", load_tsv_model_metrics(v3_oof, v3_w55, "trim", folds)),
        ("Frozen ESM-2: PerToken MLP (`v21_fused`)", load_tsv_model_metrics(v3_oof, v3_w55, "v21_fused", folds)),
        ("Frozen ESM-2: PosNeg (`v22_posneg_scr`)", load_tsv_model_metrics(v3_oof, v3_w55, "v22_posneg_scr", folds)),
        ("v2.7 Head+LoRA Ens (`v27_base_ens`)", load_tsv_model_metrics(v3_oof, v3_w55, "v27_base_ens", folds)),
    ]
    if (run4_dir / "oof_predictions_v3.tsv").is_file():
        esm_rows.append(
            ("v3 Run 4 Head16 Ens (pre-add_bg)", load_tsv_model_metrics(run4_dir / "oof_predictions_v3.tsv", run4_dir / "wave55_stress_predictions_v3.tsv", "v27_head16_ens", folds))
        )
    esm_rows.append(("v3 Latest Head16 Best (`v27_head16_best`)", load_tsv_model_metrics(v3_oof, v3_w55, "v27_head16_best", folds)))
    esm_rows.append(("v3 Latest Head16 Ens  (`v27_head16_ens`)", load_tsv_model_metrics(v3_oof, v3_w55, "v27_head16_ens", folds)))

    out: List[str] = []
    P = out.append
    P("=" * 138)
    P(f"APPLES-TO-APPLES v3 BASELINES & GENERALIZATION BENCHMARK (FOLDS={folds}, ZERO LOCKBOX TOUCH)")
    P("=" * 138)
    P("\n1. HEADLINE PART-B (31 CELLS) & CLEAN W5.5 (<25%-ID, 2,522 SEQS ACROSS 13 CELLS):")
    P(f"  {'Model / Baseline':<42} | {'PB pA2':>6} | {'PB AUC':>6} | {'PB@1%P':>6} | {'@1%InD':>6} | {'@1%Drk':>6} | {'Dk@In1':>6} || {'W55pA2':>6} | {'W55@1P':>6} | {'W55@1I':>6}")
    P("  " + "-" * 130)
    all_rows = [(k, v) for k, v in baseline_results.items()] + [(k, v) for k, v in esm_rows if v is not None]
    for name, m in all_rows:
        P(
            f"  {name:<42} | {m['pb_pauc2']:>6.4f} | {m['pb_auc']:>6.3f} | {100*m['pb_tpr1_pool']:>5.1f}% | "
            f"{100*m['pb_tpr1_ind']:>5.1f}% | {100*m['pb_tpr1_dark']:>5.1f}% | {100*m['dk_at_ind1']:>5.2f}% || "
            f"{m['w55_cln_pauc2']:>6.4f} | {100*m['w55_cln_tpr1_pool']:>5.1f}% | {100*m['w55_cln_tpr1_ind']:>5.1f}%"
        )

    P("\n2. CONDITIONING & LOW- vs HIGH-CONFOUNDER CELL SPLIT (PART-B TPR @ 1% POOLED FPR):")
    P(f"  {'Model / Baseline':<42} | {'Uncond':>7} | {'Struct':>7} | {'Homolog':>7} | {'EC-tag':>7} || {'LowConf(9)':>10} | {'HighConf(12)':>12}")
    P("  " + "-" * 112)
    for name, m in all_rows:
        P(
            f"  {name:<42} | {100*m['tpr1_uncond']:>6.1f}% | {100*m['tpr1_structure']:>6.1f}% | "
            f"{100*m['tpr1_homolog']:>6.1f}% | {100*m['tpr1_ec_tag']:>6.1f}% || "
            f"{100*m['tpr1_low_conf']:>9.1f}% | {100*m['tpr1_high_conf']:>11.1f}%"
        )

    P("\n3. ZERO-SHOT GENERALIZATION BASELINES (FOLD 0): 4-ARCH MINI-LOAO + 4 LOFO/LOCO GROUP HOLDOUTS (PB pAUC@2% (TPR@1%)):")
    top_names = list(next(iter(loao_results.values())).keys())
    P(f"  {'Holdout Split':<18} | " + " | ".join(f"{n.replace('Stat: ', ''):<28}" for n in top_names))
    P("  " + "-" * 116)
    for arch in MINI_LOAO_ARCHS:
        vals = [f"{loao_results[arch][n]['pb_pauc2']:.4f} ({100*loao_results[arch][n]['pb_tpr1']:>4.1f}%) [W55:{loao_results[arch][n]['w55_pauc2']:.3f}]" for n in top_names]
        P(f"  {'LOAO:' + arch:<18} | " + " | ".join(f"{v:<28}" for v in vals))
    # 4-Arch Mean
    mean_vals = []
    for n in top_names:
        mp2 = float(np.mean([loao_results[a][n]["pb_pauc2"] for a in MINI_LOAO_ARCHS]))
        mtp = float(np.mean([loao_results[a][n]["pb_tpr1"] for a in MINI_LOAO_ARCHS]))
        mw2 = float(np.mean([loao_results[a][n]["w55_pauc2"] for a in MINI_LOAO_ARCHS]))
        mean_vals.append(f"{mp2:.4f} ({100*mtp:>4.1f}%) [W55:{mw2:.3f}]")
    P(f"  {'4-Arch LOAO Mean':<18} | " + " | ".join(f"{v:<28}" for v in mean_vals))
    P("  " + "-" * 116)
    for gname, _, _ in GROUP_HOLDOUTS:
        vals = [f"{group_holdout_results[gname][n]['pb_pauc2']:.4f} ({100*group_holdout_results[gname][n]['pb_tpr1']:>4.1f}%)" for n in top_names]
        P(f"  {gname:<18} | " + " | ".join(f"{v:<28}" for v in vals))

    P(f"\nCompleted in {time.time() - t0:.1f}s.")
    rep_path = ROUND2_DIR / "eval_baselines_vs_v3_report.txt"
    sum_path = ROUND2_DIR / "eval_baselines_vs_v3_summary.json"
    rep_path.write_text("\n".join(out) + "\n", encoding="utf-8")
    sum_path.write_text(
        json.dumps(
            {
                "headline": {k: v for k, v in all_rows},
                "loao": loao_results,
                "group_holdouts": group_holdout_results,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {rep_path} and {sum_path} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
