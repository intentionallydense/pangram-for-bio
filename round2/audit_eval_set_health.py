#!/usr/bin/env python3
"""Comprehensive Held-Out Evaluation Set Health Audit for pangram-bio (Pre-4-Backbone Shootout).

Audits the exact active v3 Waves 2-7.1 training mix and held-out evaluation sets
(Part-B 31-cell CV, Clean Wave-5.5 hold-out, Mini-LOAO, and OOB validation) with
ZERO touch to viral or pilot lockbox files.

Modules:
  1. Clean W5.5 Hold-Out (2,522 clean / 2,682 full) homology leakage vs active Fold-0 train
     (specifically testing unscreened Wave-7 & Wave-7.1 Tracks 1+2 + score inflation).
  2. Part-B Fold-0 Test Synthetics (31 cells) homology leakage vs active Fold-0 train
     (within-Part-B random fold split + W5.5-mine/W6/W7/W7.1 + score inflation).
  3. Part-B Fold-0 Test Naturals (Nat12k) cross-fold natural homology & synthetic-homolog
     exposure across waves + actual FP rates.
  4. Mini-LOAO (PoET-2, EvoDiff, Dayhoff, ProtMamba) cross-architecture homology audit.
  5. Eval coverage, cell-size imbalance, within-cell distribution drift (old Part-B vs W7/W7.1),
     weighted training natural composition vs Nat12k, and OOB validation set health.
  6. Statistical power, stratified bootstrap CIs, Fold-0 vs Fold-1 gap, and 4-backbone shootout
     Minimum Detectable Effects (MDEs) using saved v3 / v2.7 OOF & W5.5 predictions.

Outputs:
  - round2/eval_set_health_report.txt
  - round2/eval_set_health_summary.json
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import math
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.stats import ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROUND2_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND2_DIR.parent
if str(ROUND2_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND2_DIR))

import train_pangram_lora_shootout as pls  # noqa: E402
from build_clean_w55_holdout_manifest import find_mmseqs_binary, seq_sha256  # noqa: E402
from common import CANONICAL_AA_STR  # noqa: E402
from compare_modes_paired import pauc2 as fast_pauc2  # noqa: E402

AA_TO_ID = {aa: i for i, aa in enumerate(CANONICAL_AA_STR)}
SEED = 42

# Wave-7.1 Tracks 1+2 cells (structure + ProtMamba); Track-3 are the 8 uncond + 2 ZymCTRL cells
W71_TRACK12_CELLS = {
    "dplm2_650m_invfold",
    "ESM-3_Open",
    "ESM-IF1",
    "poet2_struct",
    "ProteinMPNN",
    "Saprot",
    "protmamba_qlfix",
}


def write_fasta_idx(path: Path, seqs: Sequence[str], prefix: str = "s") -> None:
    with path.open("w", encoding="utf-8") as fh:
        for i, s in enumerate(seqs):
            fh.write(f">{prefix}{i}\n{s}\n")


def run_mmseqs_bidir(
    mmseqs_bin: Path,
    q_seqs: Sequence[str],
    t_seqs: Sequence[str],
    work_dir: Path,
    tag: str,
    min_id: float = 0.25,
    evalue: str = "1e-2",
    cov: float = 0.50,
    q_cov_only: bool = True,
    max_seqs: int = 5000,
    threads: int = 16,
) -> Dict[int, List[Tuple[int, float]]]:
    """Bidirectional MMseqs2 search returning `qi -> [(ti, fident), ...]` (deduplicated to max fident per pair).

    If `q_cov_only=True`: enforces coverage >= `cov` on query (`q->t` with `--cov-mode 2`, `t->q` with `--cov-mode 1`).
    If `q_cov_only=False`: enforces bidirectional coverage >= `cov` (`--cov-mode 0` in both directions).
    """
    if len(q_seqs) == 0 or len(t_seqs) == 0:
        return {}
    q_fa = work_dir / f"{tag}_q.fasta"
    t_fa = work_dir / f"{tag}_t.fasta"
    write_fasta_idx(q_fa, q_seqs, prefix="q")
    write_fasta_idx(t_fa, t_seqs, prefix="t")

    pair_best: Dict[Tuple[int, int], float] = {}
    directions = (
        ("fwd", q_fa, t_fa, 2 if q_cov_only else 0, True),
        ("rev", t_fa, q_fa, 1 if q_cov_only else 0, False),
    )
    for dtag, fa_a, fa_b, cmode, fwd in directions:
        out_tsv = work_dir / f"{tag}_{dtag}.tsv"
        tmp_d = work_dir / f"{tag}_{dtag}_tmp"
        tmp_d.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(mmseqs_bin),
            "easy-search",
            str(fa_a),
            str(fa_b),
            str(out_tsv),
            str(tmp_d),
            "-s",
            "7.5",
            "-e",
            str(evalue),
            "--min-seq-id",
            f"{min_id:.4f}",
            "-c",
            f"{cov:.4f}",
            "--cov-mode",
            str(cmode),
            "--max-seqs",
            str(int(max_seqs)),
            "--format-output",
            "query,target,fident",
            "--threads",
            str(max(1, int(threads))),
            "-v",
            "0",
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if out_tsv.is_file():
            with out_tsv.open("r", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 3:
                        continue
                    fid = float(parts[2])
                    if fid < min_id:
                        continue
                    if fwd:
                        qi = int(parts[0][1:])
                        ti = int(parts[1][1:])
                    else:
                        ti = int(parts[0][1:])
                        qi = int(parts[1][1:])
                    key = (qi, ti)
                    if fid > pair_best.get(key, 0.0):
                        pair_best[key] = fid

    by_q: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
    for (qi, ti), fid in pair_best.items():
        by_q[qi].append((ti, fid))
    return by_q


def extract_fast_surface_features(seqs: Sequence[str]) -> np.ndarray:
    """Fast 28-dim trimmed-interior surface features:
    [20 AA freqs, trim_len, log_trim_len, shannon_ent, gc_axis, K/KR, E+K+A, cys_zero, max_run].
    """
    n = len(seqs)
    X = np.zeros((n, 28), dtype=np.float32)
    idx_G, idx_A, idx_R, idx_P = AA_TO_ID["G"], AA_TO_ID["A"], AA_TO_ID["R"], AA_TO_ID["P"]
    idx_F, idx_Y, idx_M, idx_I, idx_N, idx_K = (
        AA_TO_ID["F"], AA_TO_ID["Y"], AA_TO_ID["M"], AA_TO_ID["I"], AA_TO_ID["N"], AA_TO_ID["K"]
    )
    idx_E, idx_C = AA_TO_ID["E"], AA_TO_ID["C"]
    for i, s_raw in enumerate(seqs):
        L_raw = len(s_raw)
        s = s_raw[10 : L_raw - 5] if L_raw >= 45 else s_raw
        L = max(1, len(s))
        cnt = np.zeros(20, dtype=np.float32)
        max_run = 1
        cur_run = 1
        prev_ch = ""
        for ch in s:
            aid = AA_TO_ID.get(ch, -1)
            if aid >= 0:
                cnt[aid] += 1.0
            if ch == prev_ch:
                cur_run += 1
                if cur_run > max_run:
                    max_run = cur_run
            else:
                cur_run = 1
                prev_ch = ch
        p = cnt / float(L)
        X[i, :20] = p
        X[i, 20] = float(L)
        X[i, 21] = math.log(float(L))
        nz = p[p > 0]
        X[i, 22] = float(-np.sum(nz * np.log2(nz)))
        garp = p[idx_G] + p[idx_A] + p[idx_R] + p[idx_P]
        fymink = p[idx_F] + p[idx_Y] + p[idx_M] + p[idx_I] + p[idx_N] + p[idx_K]
        X[i, 23] = garp - fymink  # gc_axis
        kr = cnt[idx_K] + cnt[idx_R]
        X[i, 24] = float(cnt[idx_K] / kr) if kr > 0 else 0.5
        X[i, 25] = p[idx_E] + p[idx_K] + p[idx_A]
        X[i, 26] = 1.0 if cnt[idx_C] == 0 else 0.0
        X[i, 27] = float(max_run)
    return X


def cv_auroc_2class(X_a: np.ndarray, X_b: np.ndarray, seed: int = SEED) -> float:
    """5-fold HistGB AUROC distinguishing group A (1) from group B (0)."""
    if len(X_a) < 20 or len(X_b) < 20:
        return float("nan")
    X = np.vstack([X_a, X_b])
    y = np.r_[np.ones(len(X_a), dtype=np.int32), np.zeros(len(X_b), dtype=np.int32)]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, te in skf.split(X, y):
        clf = HistGradientBoostingClassifier(max_iter=120, max_depth=4, min_samples_leaf=20, random_state=seed)
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, oof))


def load_tsv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def compute_cb_metrics(
    nat_scores: np.ndarray,
    nat_strata: Sequence[str],
    syn_scores_by_cell: Dict[str, np.ndarray],
) -> Dict[str, float]:
    nat_asc = np.sort(nat_scores)
    thr_pool = float(np.quantile(nat_scores, 0.99))
    ind_mask = np.array([s == "Pre2021_InDist" for s in nat_strata], dtype=bool)
    dark_mask = np.array([s == "DarkMatter_Metagenomic" for s in nat_strata], dtype=bool)
    post_mask = np.array([s == "Post2021_Temporal" for s in nat_strata], dtype=bool)
    dom_mask = np.array([s == "Excised_Domains" for s in nat_strata], dtype=bool)
    thr_ind = float(np.quantile(nat_scores[ind_mask], 0.99))

    paucs, tprs_pool, tprs_ind = [], [], []
    for c, sc in syn_scores_by_cell.items():
        if len(sc) == 0:
            continue
        paucs.append(fast_pauc2(nat_asc, np.sort(sc), max_fpr=0.02))
        tprs_pool.append(float(np.mean(sc > thr_pool)))
        tprs_ind.append(float(np.mean(sc > thr_ind)))

    return {
        "cb_pauc2": float(np.mean(paucs)),
        "cb_tpr1_pool": float(np.mean(tprs_pool)),
        "cb_tpr1_ind": float(np.mean(tprs_ind)),
        "dark_fpr_at_ind1": float(np.mean(nat_scores[dark_mask] > thr_ind)),
        "post_fpr_at_ind1": float(np.mean(nat_scores[post_mask] > thr_ind)),
        "exdom_fpr_at_ind1": float(np.mean(nat_scores[dom_mask] > thr_ind)),
        "thr_pool": thr_pool,
        "thr_ind": thr_ind,
    }


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Audit held-out evaluation set health for pangram-bio.")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--bootstrap-b", type=int, default=1500)
    ap.add_argument("--report-out", type=str, default=str(ROUND2_DIR / "eval_set_health_report.txt"))
    ap.add_argument("--json-out", type=str, default=str(ROUND2_DIR / "eval_set_health_summary.json"))
    args = ap.parse_args()

    mmseqs_bin = find_mmseqs_binary()
    print(f"[init] Using MMseqs2: {mmseqs_bin} (threads={args.threads})", flush=True)

    # Load exact v3 dataset & Fold-0 split via train_pangram_lora_shootout
    pls_args = pls.build_arg_parser().parse_args([])
    pls_args.mmseqs_threads = args.threads
    with contextlib.redirect_stdout(io.StringIO()):
        ds = pls.load_v3_dataset(pls_args)
        split_f0, nat_tr_f0, nat_te_f0, te_cells_f0, te_w55_f0, _ = pls.prepare_fold_or_loao_split(
            ds, fi=0, exclude_arch=None, mmseqs_threads=args.threads
        )

    # Build lookup from global_idx -> (pool_tag, cell_name) for ALL active Fold-0 training synthetics
    pb_tr_set: Set[int] = set()
    for c in ds.clean_names:
        pb_tr_set.update(int(g) for g in ds.cell_global_offsets[c][ds.syn_folds[c][0][0]])
    w55_mine_set: Set[int] = set(int(g) for arr in ds.w55_mine_offsets_clean.values() for g in arr)
    w6_set: Set[int] = set(int(g) for arr in ds.wave6_offsets_clean.values() for g in arr)
    w7_set: Set[int] = set(int(g) for arr in ds.wave7_offsets_clean.values() for g in arr)
    w71_t12_set: Set[int] = set()
    w71_t3_set: Set[int] = set()
    for c, arr in ds.wave71_offsets_clean.items():
        if c in W71_TRACK12_CELLS:
            w71_t12_set.update(int(g) for g in arr)
        else:
            w71_t3_set.update(int(g) for g in arr)

    train_syn_g = split_f0.pos_canon_global
    train_syn_seqs = [ds.all_seqs[int(g)] for g in train_syn_g]
    train_syn_cells = list(split_f0.pos_cnames)
    train_syn_pools: List[str] = []
    for g in train_syn_g:
        gi = int(g)
        if gi in pb_tr_set:
            train_syn_pools.append("partb_f0_tr")
        elif gi in w55_mine_set:
            train_syn_pools.append("w55_mine")
        elif gi in w6_set:
            train_syn_pools.append("wave6")
        elif gi in w7_set:
            train_syn_pools.append("wave7")
        elif gi in w71_t12_set:
            train_syn_pools.append("wave71_t12")
        elif gi in w71_t3_set:
            train_syn_pools.append("wave71_t3")
        else:
            train_syn_pools.append("other")

    pool_counts_tr = Counter(train_syn_pools)
    print(f"[data] Fold-0 active train syn N={len(train_syn_g):,}: {dict(pool_counts_tr)}", flush=True)
    print(f"[data] Fold-0 active train nat N={len(split_f0.neg_canon_global):,}, OOB nat={len(split_f0.oob_val_nat_global):,}, OOB syn={len(split_f0.oob_val_syn_global):,}", flush=True)

    # Identify Part-B Fold-0 test synthetics and W5.5 holdout synthetics
    pb_te_g_list: List[int] = []
    pb_te_cells: List[str] = []
    pb_te_arches: List[str] = []
    pb_te_conds: List[str] = []
    for c in ds.clean_names:
        offs = ds.cell_global_offsets[c][ds.syn_folds[c][0][1]]
        sp = ds.cells[c].spec
        for g in offs:
            pb_te_g_list.append(int(g))
            pb_te_cells.append(c)
            pb_te_arches.append(sp.arch)
            pb_te_conds.append(sp.conditioning)
    pb_te_g = np.array(pb_te_g_list, dtype=np.int64)
    pb_te_seqs = [ds.all_seqs[int(g)] for g in pb_te_g]

    w55_eval_g = ds.w55_all_eval_global
    w55_eval_seqs = [ds.all_seqs[int(g)] for g in w55_eval_g]
    w55_clean_mask = ds.w55_clean_mask_cov80.astype(bool)
    w55_eval_cells: List[str] = []
    w55_eval_arches: List[str] = []
    w55_eval_conds: List[str] = []
    for c in ds.w55_cell_names:
        n_c = len(ds.w55_eval_offsets[c])
        sp = ds.cells[c].spec
        w55_eval_cells.extend([c] * n_c)
        w55_eval_arches.extend([sp.arch] * n_c)
        w55_eval_conds.extend([sp.conditioning] * n_c)

    nat_te_g = ds.nat_global_idx[nat_te_f0]
    nat_te_seqs = [ds.all_seqs[int(g)] for g in nat_te_g]
    nat_te_strata = [ds.nat.strata[int(i)] for i in nat_te_f0]

    nat_tr_g = ds.nat_global_idx[nat_tr_f0]
    nat_tr_seqs = [ds.all_seqs[int(g)] for g in nat_tr_g]

    # Load saved v3 OOF and W5.5 predictions for score-inflation and bootstrap analyses
    oof_v3_rows = load_tsv_rows(ROUND2_DIR / "oof_predictions_v3.tsv")
    w55_v3_rows = load_tsv_rows(ROUND2_DIR / "wave55_stress_predictions_v3.tsv")
    oof_f0_by_g: Dict[int, Dict[str, str]] = {
        int(r["global_idx"]): r for r in oof_v3_rows if int(r["fold"]) == 0
    }
    w55_v3_by_g: Dict[int, Dict[str, str]] = {int(r["global_idx"]): r for r in w55_v3_rows}

    summary: Dict[str, Any] = {"dataset_counts": {"train_syn_by_pool": dict(pool_counts_tr)}}
    lines: List[str] = []

    def log(s: str = "") -> None:
        lines.append(s)

    log("=" * 118)
    log("PANGRAM-BIO HELD-OUT EVALUATION SET HEALTH AUDIT (PRE-4-BACKBONE ISO-COMPUTE SHOOTOUT)")
    log("=" * 118)
    log(f"Active Fold-0 train syn: N={len(train_syn_g):,} ({dict(pool_counts_tr)})")
    log(f"Active Fold-0 train nat: N={len(split_f0.neg_canon_global):,} | OOB val: nat={len(split_f0.oob_val_nat_global):,}, syn={len(split_f0.oob_val_syn_global):,}")
    log(f"Fold-0 eval sets: Part-B syn={len(pb_te_g):,} (31 cells), Part-B nat={len(nat_te_g):,} (600/stratum), W5.5 holdout={len(w55_eval_g):,} (clean_cov80={int(np.sum(w55_clean_mask)):,}, 13 cells)")
    log()

    # =========================================================================
    # MODULE 1: CLEAN W5.5 HOLD-OUT HOMOLOGY LEAKAGE VS ACTIVE FOLD-0 TRAIN
    # =========================================================================
    print("[Module 1] Running bidirectional MMseqs2: W5.5 holdout vs active Fold-0 train syn...", flush=True)
    with tempfile.TemporaryDirectory(prefix="eval_audit_mmseqs_") as td_s:
        td = Path(td_s)

        w55_hits_c80 = run_mmseqs_bidir(
            mmseqs_bin, w55_eval_seqs, train_syn_seqs, td, "w55_vs_tr_c80",
            min_id=0.25, evalue="1e-2", cov=0.80, q_cov_only=False, threads=args.threads,
        )
        w55_hits_c50 = run_mmseqs_bidir(
            mmseqs_bin, w55_eval_seqs, train_syn_seqs, td, "w55_vs_tr_c50",
            min_id=0.25, evalue="1e-2", cov=0.50, q_cov_only=True, threads=args.threads,
        )

        # Analyze contamination of the 2,522 "clean_cov80" W5.5 holdout sequences!
        clean_idx = np.where(w55_clean_mask)[0]
        w55_c80_best_id = np.zeros(len(w55_eval_seqs), dtype=np.float32)
        w55_c50_best_id = np.zeros(len(w55_eval_seqs), dtype=np.float32)
        w55_c80_best_pool = ["none"] * len(w55_eval_seqs)
        w55_c50_best_pool = ["none"] * len(w55_eval_seqs)
        w55_c50_pools_hit: List[Set[str]] = [set() for _ in range(len(w55_eval_seqs))]
        w55_c80_pools_hit: List[Set[str]] = [set() for _ in range(len(w55_eval_seqs))]

        # Also count how many unique TRAINING seqs in each pool hit ANY clean W5.5 holdout seq (cov50)
        tr_hitting_w55_clean_c50: Dict[str, Set[int]] = defaultdict(set)
        tr_hitting_w55_all_c50: Dict[str, Set[int]] = defaultdict(set)
        tr_hitting_w55_clean_by_cell: Dict[Tuple[str, str], Set[int]] = defaultdict(set)

        for qi, hlist in w55_hits_c80.items():
            for ti, fid in hlist:
                w55_c80_pools_hit[qi].add(train_syn_pools[ti])
                if fid > w55_c80_best_id[qi]:
                    w55_c80_best_id[qi] = fid
                    w55_c80_best_pool[qi] = train_syn_pools[ti]

        for qi, hlist in w55_hits_c50.items():
            is_cln = bool(w55_clean_mask[qi])
            for ti, fid in hlist:
                p = train_syn_pools[ti]
                w55_c50_pools_hit[qi].add(p)
                tr_hitting_w55_all_c50[p].add(ti)
                if is_cln:
                    tr_hitting_w55_clean_c50[p].add(ti)
                    tr_hitting_w55_clean_by_cell[(p, train_syn_cells[ti])].add(ti)
                if fid > w55_c50_best_id[qi]:
                    w55_c50_best_id[qi] = fid
                    w55_c50_best_pool[qi] = p

        cln_leak_c80 = clean_idx[w55_c80_best_id[clean_idx] >= 0.25]
        cln_leak_c50 = clean_idx[w55_c50_best_id[clean_idx] >= 0.25]
        cln_leak_c50_ge50 = clean_idx[w55_c50_best_id[clean_idx] >= 0.50]
        cln_leak_c50_ge70 = clean_idx[w55_c50_best_id[clean_idx] >= 0.70]

        log("=" * 118)
        log("MODULE 1: CLEAN WAVE-5.5 HOLD-OUT (N=2,522 CLEAN / 2,682 FULL) LEAKAGE FROM ACTIVE FOLD-0 TRAINING MIX")
        log("=" * 118)
        log(f"  'Clean' W5.5 holdout (2,522 seqs) NOW hitting active Fold-0 train syn (>=25%-ID):")
        log(f"    - At cov>=80% (cov_mode=0, manifest def): {len(cln_leak_c80):4d} / {len(clean_idx)} ({100*len(cln_leak_c80)/len(clean_idx):.2f}%)")
        log(f"    - At cov>=50% (holdout-cov, excl def)   : {len(cln_leak_c50):4d} / {len(clean_idx)} ({100*len(cln_leak_c50)/len(clean_idx):.2f}%) | >=50%-ID: {len(cln_leak_c50_ge50)} | >=70%-ID: {len(cln_leak_c50_ge70)}")
        log(f"    - Closest pool (cov80) among newly leaked clean W5.5: {dict(Counter(w55_c80_best_pool[i] for i in cln_leak_c80))}")
        log(f"    - Closest pool (cov50) among newly leaked clean W5.5: {dict(Counter(w55_c50_best_pool[i] for i in cln_leak_c50))}")
        log()
        log("  Active Fold-0 TRAINING synthetics hitting W5.5 holdout (>=25%-ID, holdout cov>=50%) DESPITE exclusions:")
        for p in ("partb_f0_tr", "w55_mine", "wave6", "wave7", "wave71_t12", "wave71_t3"):
            log(f"    - {p:<14}: {len(tr_hitting_w55_clean_c50[p]):4d} train seqs hit Clean W5.5 (2,522) | {len(tr_hitting_w55_all_c50[p]):4d} hit Full W5.5 (2,682)")
        log("  Top (pool, cell) active training leaks into Clean W5.5 (cov50):")
        for (p, c), sset in sorted(tr_hitting_w55_clean_by_cell.items(), key=lambda kv: -len(kv[1]))[:15]:
            log(f"    - {p:<12} | {c:<24}: {len(sset):4d} train seqs")

        # Per-cell Clean W5.5 contamination table + v3 score inflation check
        log()
        log("  Per-Cell Clean W5.5 Contamination & v3 Score Inflation (v27_head16_ens, Fold-0 pooled 1% thr):")
        nat_f0_v3_sc = np.array([float(oof_f0_by_g[int(g)]["logit_v27_head16_ens"]) for g in nat_te_g], dtype=np.float64)
        thr_f0_v3 = float(np.quantile(nat_f0_v3_sc, 0.99))
        w55_v3_sc = np.array([float(w55_v3_by_g[int(g)]["ens_logit_v27_head16_ens"]) for g in w55_eval_g], dtype=np.float64)

        w55_cell_stats = {}
        log(f"  {'Cell':<24} | {'Cln N':>5} | {'Leak c80':>8} | {'Leak c50':>8} | {'c50%':>6} | {'v3@1% Cln':>9} | {'v3@1% Lk50':>10} | {'Δlogit(Lk-Cln)':>14}")
        log("  " + "-" * 104)
        for c in ds.w55_cell_names:
            c_idx = [i for i in clean_idx if w55_eval_cells[i] == c]
            lk80 = [i for i in c_idx if w55_c80_best_id[i] >= 0.25]
            lk50 = [i for i in c_idx if w55_c50_best_id[i] >= 0.25]
            truly_cln = [i for i in c_idx if w55_c50_best_id[i] < 0.25]
            tpr_cln = float(np.mean(w55_v3_sc[truly_cln] > thr_f0_v3)) if truly_cln else float("nan")
            tpr_lk = float(np.mean(w55_v3_sc[lk50] > thr_f0_v3)) if lk50 else float("nan")
            dlog = (float(np.mean(w55_v3_sc[lk50])) - float(np.mean(w55_v3_sc[truly_cln]))) if (lk50 and truly_cln) else float("nan")
            w55_cell_stats[c] = {
                "clean_n": len(c_idx), "leak_c80": len(lk80), "leak_c50": len(lk50),
                "leak_c50_pct": 100.0 * len(lk50) / max(1, len(c_idx)),
                "tpr1_truly_clean": tpr_cln, "tpr1_leaked_c50": tpr_lk, "delta_logit": dlog,
            }
            dlog_s = f"{dlog:+.3f}" if not math.isnan(dlog) else "   n/a"
            tpr_lk_s = f"{100*tpr_lk:9.1f}%" if not math.isnan(tpr_lk) else "       n/a"
            log(f"  {c:<24} | {len(c_idx):5d} | {len(lk80):8d} | {len(lk50):8d} | {100*len(lk50)/max(1,len(c_idx)):5.1f}% | {100*tpr_cln:8.1f}% | {tpr_lk_s} | {dlog_s:>14}")

        all_truly_cln_w55 = clean_idx[w55_c50_best_id[clean_idx] < 0.25]
        w55_pauc_orig = fast_pauc2(np.sort(nat_f0_v3_sc), np.sort(w55_v3_sc[clean_idx]), 0.02)
        w55_pauc_strict = fast_pauc2(np.sort(nat_f0_v3_sc), np.sort(w55_v3_sc[all_truly_cln_w55]), 0.02)
        w55_pauc_leaked = fast_pauc2(np.sort(nat_f0_v3_sc), np.sort(w55_v3_sc[cln_leak_c50]), 0.02) if len(cln_leak_c50) > 5 else float("nan")
        log(f"  -> Overall Clean W5.5 v3 pAUC@2%: Orig(2522)={w55_pauc_orig:.4f} | StrictlyClean<{25}%-ID({len(all_truly_cln_w55)})={w55_pauc_strict:.4f} | LeakedSubset({len(cln_leak_c50)})={w55_pauc_leaked:.4f}")
        log(f"  -> Overall Clean W5.5 v3 TPR@1% : Orig={100*np.mean(w55_v3_sc[clean_idx]>thr_f0_v3):.2f}% | StrictlyClean={100*np.mean(w55_v3_sc[all_truly_cln_w55]>thr_f0_v3):.2f}% | LeakedSubset={100*np.mean(w55_v3_sc[cln_leak_c50]>thr_f0_v3):.2f}%")
        log()

        summary["module1_w55_leakage"] = {
            "clean_n": int(len(clean_idx)),
            "leaked_cov80_n": int(len(cln_leak_c80)),
            "leaked_cov80_pct": 100.0 * len(cln_leak_c80) / len(clean_idx),
            "leaked_cov50_n": int(len(cln_leak_c50)),
            "leaked_cov50_pct": 100.0 * len(cln_leak_c50) / len(clean_idx),
            "leaked_cov50_ge50_n": int(len(cln_leak_c50_ge50)),
            "leaked_cov50_ge70_n": int(len(cln_leak_c50_ge70)),
            "train_seqs_hitting_clean_w55_by_pool": {p: len(s) for p, s in tr_hitting_w55_clean_c50.items()},
            "train_seqs_hitting_all_w55_by_pool": {p: len(s) for p, s in tr_hitting_w55_all_c50.items()},
            "pauc2_orig": w55_pauc_orig,
            "pauc2_strict_clean": w55_pauc_strict,
            "pauc2_leaked_subset": w55_pauc_leaked,
            "per_cell": w55_cell_stats,
        }

        # =====================================================================
        # MODULE 2: PART-B FOLD-0 TEST SYNTHETICS LEAKAGE VS ACTIVE FOLD-0 TRAIN
        # =====================================================================
        print("[Module 2] Running bidirectional MMseqs2: Part-B Fold-0 test syn vs active Fold-0 train syn...", flush=True)
        pb_hits_c80 = run_mmseqs_bidir(
            mmseqs_bin, pb_te_seqs, train_syn_seqs, td, "pb_vs_tr_c80",
            min_id=0.25, evalue="1e-2", cov=0.80, q_cov_only=False, threads=args.threads,
        )
        pb_hits_c50 = run_mmseqs_bidir(
            mmseqs_bin, pb_te_seqs, train_syn_seqs, td, "pb_vs_tr_c50",
            min_id=0.25, evalue="1e-2", cov=0.50, q_cov_only=True, threads=args.threads,
        )

        pb_best_id_c80 = np.zeros(len(pb_te_seqs), dtype=np.float32)
        pb_best_id_c50 = np.zeros(len(pb_te_seqs), dtype=np.float32)
        pb_best_id_pbtr_c50 = np.zeros(len(pb_te_seqs), dtype=np.float32)  # from Part-B F0 train ONLY
        pb_best_id_w55_w6_c50 = np.zeros(len(pb_te_seqs), dtype=np.float32)
        pb_best_id_w7_w71_c50 = np.zeros(len(pb_te_seqs), dtype=np.float32)
        pb_best_pool_c50 = ["none"] * len(pb_te_seqs)
        pb_same_cell_c50 = np.zeros(len(pb_te_seqs), dtype=bool)

        for qi, hlist in pb_hits_c80.items():
            for ti, fid in hlist:
                if fid > pb_best_id_c80[qi]:
                    pb_best_id_c80[qi] = fid

        for qi, hlist in pb_hits_c50.items():
            qc = pb_te_cells[qi]
            for ti, fid in hlist:
                p = train_syn_pools[ti]
                if fid > pb_best_id_c50[qi]:
                    pb_best_id_c50[qi] = fid
                    pb_best_pool_c50[qi] = p
                if train_syn_cells[ti] == qc:
                    pb_same_cell_c50[qi] = True
                if p == "partb_f0_tr" and fid > pb_best_id_pbtr_c50[qi]:
                    pb_best_id_pbtr_c50[qi] = fid
                elif p in ("w55_mine", "wave6") and fid > pb_best_id_w55_w6_c50[qi]:
                    pb_best_id_w55_w6_c50[qi] = fid
                elif p in ("wave7", "wave71_t12", "wave71_t3") and fid > pb_best_id_w7_w71_c50[qi]:
                    pb_best_id_w7_w71_c50[qi] = fid

        pb_v3_sc = np.array([float(oof_f0_by_g[int(g)]["logit_v27_head16_ens"]) for g in pb_te_g], dtype=np.float64)
        pb_v27_sc = np.array([float(oof_f0_by_g[int(g)]["logit_v27_base_ens"]) for g in pb_te_g], dtype=np.float64)
        pb_trim_sc = np.array([float(oof_f0_by_g[int(g)]["logit_trim"]) for g in pb_te_g], dtype=np.float64)

        log("=" * 118)
        log("MODULE 2: PART-B FOLD-0 TEST SYNTHETICS (N=3,063, 31 CELLS) HOMOLOGY LEAKAGE VS ACTIVE FOLD-0 TRAIN")
        log("=" * 118)
        n_pb = len(pb_te_seqs)
        log(f"  Overall Part-B Fold-0 test syn hitting active Fold-0 train syn:")
        log(f"    - cov>=80% (>=25%-ID)             : {int(np.sum(pb_best_id_c80>=0.25)):4d}/{n_pb} ({100*np.mean(pb_best_id_c80>=0.25):.1f}%) | >=50%-ID: {int(np.sum(pb_best_id_c80>=0.50)):4d} ({100*np.mean(pb_best_id_c80>=0.50):.1f}%) | >=70%-ID: {int(np.sum(pb_best_id_c80>=0.70)):4d} ({100*np.mean(pb_best_id_c80>=0.70):.1f}%)")
        log(f"    - cov>=50% (>=25%-ID) ALL train   : {int(np.sum(pb_best_id_c50>=0.25)):4d}/{n_pb} ({100*np.mean(pb_best_id_c50>=0.25):.1f}%) | >=50%-ID: {int(np.sum(pb_best_id_c50>=0.50)):4d} ({100*np.mean(pb_best_id_c50>=0.50):.1f}%) | >=70%-ID: {int(np.sum(pb_best_id_c50>=0.70)):4d} ({100*np.mean(pb_best_id_c50>=0.70):.1f}%)")
        log(f"      * From Part-B F0 train ONLY     : {int(np.sum(pb_best_id_pbtr_c50>=0.25)):4d}/{n_pb} ({100*np.mean(pb_best_id_pbtr_c50>=0.25):.1f}%)")
        log(f"      * From W5.5-mine + Wave-6       : {int(np.sum(pb_best_id_w55_w6_c50>=0.25)):4d}/{n_pb} ({100*np.mean(pb_best_id_w55_w6_c50>=0.25):.1f}%)")
        log(f"      * From Wave-7 + Wave-7.1        : {int(np.sum(pb_best_id_w7_w71_c50>=0.25)):4d}/{n_pb} ({100*np.mean(pb_best_id_w7_w71_c50>=0.25):.1f}%)")
        newly_w7_pb = (pb_best_id_w7_w71_c50 >= 0.25) & (pb_best_id_pbtr_c50 < 0.25) & (pb_best_id_w55_w6_c50 < 0.25)
        log(f"      * NEWLY leaked ONLY by W7+W7.1  : {int(np.sum(newly_w7_pb)):4d}/{n_pb} ({100*np.mean(newly_w7_pb):.1f}%)")
        log()

        # By conditioning
        log("  Part-B Fold-0 Leakage & Score Inflation by Conditioning (cov>=50% vs active Fold-0 train syn):")
        log(f"  {'Conditioning':<12} | {'N':>5} | {'PB-tr':>6} | {'W55/6':>6} | {'W7/71':>6} | {'ALL25':>6} | {'ALL50':>6} | {'v3@1% <25':>9} | {'v3@1% >=25':>10} | {'v3@1% >=50':>10} | {'ΔTPR(>=25-<25)':>14}")
        log("  " + "-" * 116)
        pb_cond_stats = {}
        for cond in ("structure", "homolog", "ec_tag", "uncond"):
            m_c = np.array([x == cond for x in pb_te_conds], dtype=bool)
            n_c = int(np.sum(m_c))
            m_lt25 = m_c & (pb_best_id_c50 < 0.25)
            m_ge25 = m_c & (pb_best_id_c50 >= 0.25)
            m_ge50 = m_c & (pb_best_id_c50 >= 0.50)
            t_lt = float(np.mean(pb_v3_sc[m_lt25] > thr_f0_v3)) if np.any(m_lt25) else float("nan")
            t_ge = float(np.mean(pb_v3_sc[m_ge25] > thr_f0_v3)) if np.any(m_ge25) else float("nan")
            t_50 = float(np.mean(pb_v3_sc[m_ge50] > thr_f0_v3)) if np.any(m_ge50) else float("nan")
            pb_cond_stats[cond] = {
                "n": n_c,
                "pct_pbtr": 100.0 * float(np.mean(pb_best_id_pbtr_c50[m_c] >= 0.25)),
                "pct_w55_6": 100.0 * float(np.mean(pb_best_id_w55_w6_c50[m_c] >= 0.25)),
                "pct_w7_71": 100.0 * float(np.mean(pb_best_id_w7_w71_c50[m_c] >= 0.25)),
                "pct_all25": 100.0 * float(np.mean(pb_best_id_c50[m_c] >= 0.25)),
                "pct_all50": 100.0 * float(np.mean(pb_best_id_c50[m_c] >= 0.50)),
                "v3_tpr1_lt25": t_lt,
                "v3_tpr1_ge25": t_ge,
                "v3_tpr1_ge50": t_50,
            }
            s_lt = f"{100*t_lt:8.1f}%" if not math.isnan(t_lt) else "      n/a"
            s_ge = f"{100*t_ge:9.1f}%" if not math.isnan(t_ge) else "       n/a"
            s_50 = f"{100*t_50:9.1f}%" if not math.isnan(t_50) else "       n/a"
            s_dl = f"{100*(t_ge-t_lt):+13.1f}pp" if (not math.isnan(t_lt) and not math.isnan(t_ge)) else "           n/a"
            log(
                f"  {cond:<12} | {n_c:5d} | {pb_cond_stats[cond]['pct_pbtr']:5.1f}% | "
                f"{pb_cond_stats[cond]['pct_w55_6']:5.1f}% | {pb_cond_stats[cond]['pct_w7_71']:5.1f}% | "
                f"{pb_cond_stats[cond]['pct_all25']:5.1f}% | {pb_cond_stats[cond]['pct_all50']:5.1f}% | "
                f"{s_lt} | {s_ge} | {s_50} | {s_dl}"
            )

        # Per-cell leakage table (sorted by ALL25%)
        log()
        log("  Per-Cell Part-B Fold-0 Leakage & Eval Size (top 18 most leaked cells + summary):")
        log(f"  {'Cell':<24} | {'Cond':<9} | {'TeN':>4} | {'TrN':>5} | {'PB-tr':>6} | {'W55-71':>6} | {'ALL25':>6} | {'ALL50':>6} | {'v3@1% <25':>9} | {'v3@1% >=25':>10}")
        log("  " + "-" * 108)
        tr_cell_cnt = Counter(train_syn_cells)
        pb_cell_stats = {}
        for c in ds.clean_names:
            m_c = np.array([x == c for x in pb_te_cells], dtype=bool)
            n_c = int(np.sum(m_c))
            m_lt = m_c & (pb_best_id_c50 < 0.25)
            m_ge = m_c & (pb_best_id_c50 >= 0.25)
            m_ext = m_c & ((pb_best_id_w55_w6_c50 >= 0.25) | (pb_best_id_w7_w71_c50 >= 0.25))
            pb_cell_stats[c] = {
                "cond": ds.cells[c].spec.conditioning,
                "arch": ds.cells[c].spec.arch,
                "te_n": n_c,
                "tr_n": int(tr_cell_cnt[c]),
                "pct_pbtr": 100.0 * float(np.mean(pb_best_id_pbtr_c50[m_c] >= 0.25)),
                "pct_ext": 100.0 * float(np.mean(m_ext[m_c])),
                "pct_all25": 100.0 * float(np.mean(pb_best_id_c50[m_c] >= 0.25)),
                "pct_all50": 100.0 * float(np.mean(pb_best_id_c50[m_c] >= 0.50)),
                "n_lt25": int(np.sum(m_lt)),
                "v3_tpr1_all": float(np.mean(pb_v3_sc[m_c] > thr_f0_v3)),
                "v3_tpr1_lt25": float(np.mean(pb_v3_sc[m_lt] > thr_f0_v3)) if np.any(m_lt) else float("nan"),
                "v3_tpr1_ge25": float(np.mean(pb_v3_sc[m_ge] > thr_f0_v3)) if np.any(m_ge) else float("nan"),
            }
        for c, st in sorted(pb_cell_stats.items(), key=lambda kv: -kv[1]["pct_all25"])[:20]:
            s_lt = f"{100*st['v3_tpr1_lt25']:8.1f}%" if not math.isnan(st["v3_tpr1_lt25"]) else "      n/a"
            s_ge = f"{100*st['v3_tpr1_ge25']:9.1f}%" if not math.isnan(st["v3_tpr1_ge25"]) else "       n/a"
            log(
                f"  {c:<24} | {st['cond']:<9} | {st['te_n']:4d} | {st['tr_n']:5d} | {st['pct_pbtr']:5.1f}% | "
                f"{st['pct_ext']:5.1f}% | {st['pct_all25']:5.1f}% | {st['pct_all50']:5.1f}% | {s_lt} | {s_ge}"
            )

        # Compute Part-B Fold-0 CB pAUC@2% ALL vs strictly <25%-ID (cells with >=10 clean seqs)
        pauc_all_list, pauc_cln_list, pauc_lk_list = [], [], []
        nat_asc_v3 = np.sort(nat_f0_v3_sc)
        for c in ds.clean_names:
            m_c = np.array([x == c for x in pb_te_cells], dtype=bool)
            pauc_all_list.append(fast_pauc2(nat_asc_v3, np.sort(pb_v3_sc[m_c]), 0.02))
            m_lt = m_c & (pb_best_id_c50 < 0.25)
            if np.sum(m_lt) >= 10:
                pauc_cln_list.append(fast_pauc2(nat_asc_v3, np.sort(pb_v3_sc[m_lt]), 0.02))
            m_ge = m_c & (pb_best_id_c50 >= 0.25)
            if np.sum(m_ge) >= 10:
                pauc_lk_list.append(fast_pauc2(nat_asc_v3, np.sort(pb_v3_sc[m_ge]), 0.02))
        log(f"  -> Part-B Fold-0 CB pAUC@2% (v3): All31={np.mean(pauc_all_list):.4f} | Clean<25%({len(pauc_cln_list)} cells w/ >=10)={np.mean(pauc_cln_list):.4f} | Leaked>=25%({len(pauc_lk_list)} cells w/ >=10)={np.mean(pauc_lk_list):.4f}")
        log(f"  -> Pooled Part-B Fold-0 v3 TPR@1%: <25%-ID({int(np.sum(pb_best_id_c50<0.25))})={100*np.mean(pb_v3_sc[pb_best_id_c50<0.25]>thr_f0_v3):.2f}% vs >=25%-ID({int(np.sum(pb_best_id_c50>=0.25))})={100*np.mean(pb_v3_sc[pb_best_id_c50>=0.25]>thr_f0_v3):.2f}% vs >=50%-ID({int(np.sum(pb_best_id_c50>=0.50))})={100*np.mean(pb_v3_sc[pb_best_id_c50>=0.50]>thr_f0_v3):.2f}%")
        log(f"  -> Pooled Part-B Fold-0 trim(frozen) TPR@1%: <25%-ID={100*np.mean(pb_trim_sc[pb_best_id_c50<0.25]>float(np.quantile([float(oof_f0_by_g[int(g)]['logit_trim']) for g in nat_te_g], 0.99))):.2f}% vs >=25%-ID={100*np.mean(pb_trim_sc[pb_best_id_c50>=0.25]>float(np.quantile([float(oof_f0_by_g[int(g)]['logit_trim']) for g in nat_te_g], 0.99))):.2f}%")
        log()

        summary["module2_partb_leakage"] = {
            "n_total": n_pb,
            "pct_cov80_ge25": 100.0 * float(np.mean(pb_best_id_c80 >= 0.25)),
            "pct_cov50_ge25": 100.0 * float(np.mean(pb_best_id_c50 >= 0.25)),
            "pct_cov50_ge50": 100.0 * float(np.mean(pb_best_id_c50 >= 0.50)),
            "pct_cov50_ge70": 100.0 * float(np.mean(pb_best_id_c50 >= 0.70)),
            "pct_pbtr_only": 100.0 * float(np.mean(pb_best_id_pbtr_c50 >= 0.25)),
            "pct_w55_w6": 100.0 * float(np.mean(pb_best_id_w55_w6_c50 >= 0.25)),
            "pct_w7_w71": 100.0 * float(np.mean(pb_best_id_w7_w71_c50 >= 0.25)),
            "newly_leaked_by_w7_w71_n": int(np.sum(newly_w7_pb)),
            "by_conditioning": pb_cond_stats,
            "per_cell": pb_cell_stats,
        }

        # =====================================================================
        # MODULE 3: PART-B FOLD-0 TEST NATURALS HOMOLOGY AUDIT
        # =====================================================================
        print("[Module 3] Running bidirectional MMseqs2: Nat12k Fold-0 test vs Nat12k train & active train syn...", flush=True)
        nat_vs_nat_hits = run_mmseqs_bidir(
            mmseqs_bin, nat_te_seqs, nat_tr_seqs, td, "nat_te_vs_nat_tr",
            min_id=0.25, evalue="1e-2", cov=0.50, q_cov_only=True, threads=args.threads,
        )
        nat_vs_syn_hits = run_mmseqs_bidir(
            mmseqs_bin, nat_te_seqs, train_syn_seqs, td, "nat_te_vs_tr_syn",
            min_id=0.25, evalue="1e-2", cov=0.50, q_cov_only=True, threads=args.threads,
        )

        nat_nat_best = np.zeros(len(nat_te_seqs), dtype=np.float32)
        for qi, hlist in nat_vs_nat_hits.items():
            nat_nat_best[qi] = max(fid for _, fid in hlist)

        nat_syn_best = np.zeros(len(nat_te_seqs), dtype=np.float32)
        nat_syn_pb = np.zeros(len(nat_te_seqs), dtype=np.float32)
        nat_syn_w55_6 = np.zeros(len(nat_te_seqs), dtype=np.float32)
        nat_syn_w7_71 = np.zeros(len(nat_te_seqs), dtype=np.float32)
        for qi, hlist in nat_vs_syn_hits.items():
            for ti, fid in hlist:
                p = train_syn_pools[ti]
                if fid > nat_syn_best[qi]:
                    nat_syn_best[qi] = fid
                if p == "partb_f0_tr" and fid > nat_syn_pb[qi]:
                    nat_syn_pb[qi] = fid
                elif p in ("w55_mine", "wave6") and fid > nat_syn_w55_6[qi]:
                    nat_syn_w55_6[qi] = fid
                elif p in ("wave7", "wave71_t12", "wave71_t3") and fid > nat_syn_w7_71[qi]:
                    nat_syn_w7_71[qi] = fid

        log("=" * 118)
        log("MODULE 3: PART-B FOLD-0 TEST NATURALS (N=2,400, 600/STRATUM) HOMOLOGY & SYNTHETIC-HOMOLOG FP AUDIT")
        log("=" * 118)
        log(f"  1) Cross-fold Natural-to-Natural homology (Nat12k F0-test vs Nat12k F0-train, >=25%-ID cov50):")
        nat_nat_by_st = {}
        for st in ("Pre2021_InDist", "Post2021_Temporal", "DarkMatter_Metagenomic", "Excised_Domains"):
            m = np.array([x == st for x in nat_te_strata], dtype=bool)
            h25 = int(np.sum(nat_nat_best[m] >= 0.25))
            h50 = int(np.sum(nat_nat_best[m] >= 0.50))
            nat_nat_by_st[st] = {"n": int(np.sum(m)), "ge25": h25, "ge50": h50}
            log(f"     - {st:<24}: >=25%-ID={h25:3d}/600 ({100*h25/600:4.1f}%) | >=50%-ID={h50:3d}/600 ({100*h50/600:4.1f}%)")
        log(f"     - TOTAL Nat12k F0-test  : >=25%-ID={int(np.sum(nat_nat_best>=0.25)):3d}/2400 ({100*np.mean(nat_nat_best>=0.25):.1f}%) | >=50%-ID={int(np.sum(nat_nat_best>=0.50)):3d}/2400 ({100*np.mean(nat_nat_best>=0.50):.1f}%)")
        log()
        log("  2) Eval Natural exposure to Active Training Synthetics (>=25%-ID cov50) by Wave & Stratum:")
        log(f"  {'Stratum':<24} | {'PB-tr':>6} | {'+W55/6':>7} | {'W7/71':>6} | {'ALL25':>7} | {'ALL50':>6} | {'v3 FPR(hit)':>11} | {'v3 FPR(no)':>10} | {'Δmed logit':>10}")
        log("  " + "-" * 108)
        nat_syn_by_st = {}
        for st in ("Pre2021_InDist", "Post2021_Temporal", "DarkMatter_Metagenomic", "Excised_Domains"):
            m = np.array([x == st for x in nat_te_strata], dtype=bool)
            hit_pb = float(np.mean(nat_syn_pb[m] >= 0.25))
            hit_pre7 = float(np.mean((nat_syn_pb[m] >= 0.25) | (nat_syn_w55_6[m] >= 0.25)))
            hit_w7 = float(np.mean(nat_syn_w7_71[m] >= 0.25))
            hit_all = float(np.mean(nat_syn_best[m] >= 0.25))
            hit_50 = float(np.mean(nat_syn_best[m] >= 0.50))
            mh = m & (nat_syn_best >= 0.25)
            mn = m & (nat_syn_best < 0.25)
            fpr_h = float(np.mean(nat_f0_v3_sc[mh] > thr_f0_v3)) if np.any(mh) else float("nan")
            fpr_n = float(np.mean(nat_f0_v3_sc[mn] > thr_f0_v3)) if np.any(mn) else float("nan")
            dmed = float(np.median(nat_f0_v3_sc[mh]) - np.median(nat_f0_v3_sc[mn])) if (np.any(mh) and np.any(mn)) else float("nan")
            nat_syn_by_st[st] = {
                "pct_pb": 100 * hit_pb, "pct_pre7": 100 * hit_pre7, "pct_w7_71": 100 * hit_w7,
                "pct_all25": 100 * hit_all, "pct_all50": 100 * hit_50,
                "fpr_hit": fpr_h, "fpr_nohit": fpr_n, "delta_med_logit": dmed,
            }
            log(
                f"  {st:<24} | {100*hit_pb:5.1f}% | {100*hit_pre7:6.1f}% | {100*hit_w7:5.1f}% | "
                f"{100*hit_all:6.1f}% | {100*hit_50:5.1f}% | {100*fpr_h:10.2f}% | {100*fpr_n:9.2f}% | {dmed:+10.3f}"
            )
        mh_all = nat_syn_best >= 0.25
        log(f"  {'ALL NAT (2400)':<24} | {100*np.mean(nat_syn_pb>=0.25):5.1f}% | {100*np.mean((nat_syn_pb>=0.25)|(nat_syn_w55_6>=0.25)):6.1f}% | {100*np.mean(nat_syn_w7_71>=0.25):5.1f}% | {100*np.mean(mh_all):6.1f}% | {100*np.mean(nat_syn_best>=0.50):5.1f}% | {100*np.mean(nat_f0_v3_sc[mh_all]>thr_f0_v3):10.2f}% | {100*np.mean(nat_f0_v3_sc[~mh_all]>thr_f0_v3):9.2f}% | {float(np.median(nat_f0_v3_sc[mh_all])-np.median(nat_f0_v3_sc[~mh_all])):+10.3f}")
        log()

        summary["module3_nat_homology"] = {
            "nat_to_nat_crossfold": nat_nat_by_st,
            "nat_to_train_syn": nat_syn_by_st,
            "nat_to_train_syn_all_pct": 100.0 * float(np.mean(mh_all)),
            "nat_to_train_syn_pre7_pct": 100.0 * float(np.mean((nat_syn_pb >= 0.25) | (nat_syn_w55_6 >= 0.25))),
        }

        # =====================================================================
        # MODULE 4: MINI-LOAO CROSS-ARCHITECTURE HOMOLOGY AUDIT
        # =====================================================================
        print("[Module 4] Auditing Mini-LOAO cross-architecture homology...", flush=True)
        log("=" * 118)
        log("MODULE 4: MINI-LOAO CROSS-ARCHITECTURE HOMOLOGY AUDIT (DOES OTHER-ARCH TRAIN SHARE FAMILIES/PDBS WITH HELD-OUT ARCH?)")
        log("=" * 118)
        log(f"  {'Held-Out Arch':<14} | {'PB TeN':>6} | {'PB >=25%':>9} | {'PB >=50%':>9} | {'W55 ClnN':>8} | {'W55 >=25%':>10} | {'Top Other-Arch Train Contributors'}")
        log("  " + "-" * 112)
        loao_stats = {}
        train_syn_arches = [ds.cells[c].spec.arch for c in train_syn_cells]
        for arch in ("PoET-2", "EvoDiff", "Dayhoff", "ProtMamba"):
            pb_a_idx = [i for i, a in enumerate(pb_te_arches) if a == arch]
            w55_a_idx = [i for i in clean_idx if w55_eval_arches[i] == arch]
            other_pb_25, other_pb_50 = 0, 0
            contrib_pb = Counter()
            for qi in pb_a_idx:
                best_other = 0.0
                best_oa = ""
                for ti, fid in pb_hits_c50.get(qi, ()):
                    if train_syn_arches[ti] != arch and fid > best_other:
                        best_other = fid
                        best_oa = train_syn_arches[ti]
                if best_other >= 0.25:
                    other_pb_25 += 1
                    contrib_pb[best_oa] += 1
                if best_other >= 0.50:
                    other_pb_50 += 1

            other_w55_25 = 0
            for qi in w55_a_idx:
                best_other = 0.0
                for ti, fid in w55_hits_c50.get(qi, ()):
                    if train_syn_arches[ti] != arch and fid > best_other:
                        best_other = fid
                if best_other >= 0.25:
                    other_w55_25 += 1

            top_c = ", ".join(f"{k}:{v}" for k, v in contrib_pb.most_common(4)) or "none"
            loao_stats[arch] = {
                "pb_n": len(pb_a_idx), "pb_other_ge25": other_pb_25, "pb_other_ge50": other_pb_50,
                "pb_other_ge25_pct": 100.0 * other_pb_25 / max(1, len(pb_a_idx)),
                "w55_n": len(w55_a_idx), "w55_other_ge25": other_w55_25,
                "w55_other_ge25_pct": 100.0 * other_w55_25 / max(1, len(w55_a_idx)),
                "top_contributors": dict(contrib_pb.most_common(5)),
            }
            log(
                f"  {arch:<14} | {len(pb_a_idx):6d} | {other_pb_25:4d}({100*other_pb_25/max(1,len(pb_a_idx)):4.1f}%) | "
                f"{other_pb_50:4d}({100*other_pb_50/max(1,len(pb_a_idx)):4.1f}%) | {len(w55_a_idx):8d} | "
                f"{other_w55_25:4d}({100*other_w55_25/max(1,len(w55_a_idx)):4.1f}%) | {top_c}"
            )
        log()
        summary["module4_loao_cross_arch"] = loao_stats

    # =========================================================================
    # MODULE 5: COVERAGE, CELL IMBALANCE, WITHIN-CELL DRIFT & WEIGHTED NAT MIX
    # =========================================================================
    print("[Module 5] Auditing coverage gaps, within-cell drift, weighted natural mix, and OOB val...", flush=True)
    log("=" * 118)
    log("MODULE 5: TRAINING MIX VS HELD-OUT COVERAGE, CELL SIZE IMBALANCE, WITHIN-CELL DRIFT & NATURAL WEIGHTS")
    log("=" * 118)

    # 5a. Cell size imbalance & W5.5 missing cells
    tiny_cells = [(c, pb_cell_stats[c]["te_n"], pb_cell_stats[c]["tr_n"]) for c in ds.clean_names if pb_cell_stats[c]["te_n"] < 50]
    med_cells = [(c, pb_cell_stats[c]["te_n"], pb_cell_stats[c]["tr_n"]) for c in ds.clean_names if 50 <= pb_cell_stats[c]["te_n"] < 80]
    w55_set = set(ds.w55_cell_names)
    missing_w55_cells = [c for c in ds.clean_names if c not in w55_set]
    missing_w55_arches = sorted({ds.cells[c].spec.arch for c in ds.clean_names} - {ds.cells[c].spec.arch for c in ds.w55_cell_names})
    log(f"  5a. Part-B Fold-0 Cell Size Skew (31 cells equal-weighted in CB pAUC@2%):")
    log(f"      - Tiny cells (<50 seqs/fold): {len(tiny_cells)} cells (min={min(x[1] for x in tiny_cells)}, max={max(x[1] for x in tiny_cells)}):")
    for c, ten, trn in sorted(tiny_cells, key=lambda x: x[1]):
        log(f"        * {c:<24}: Fold-0 eval N={ten:3d} vs active train N={trn:5d} (train/eval ratio={trn/max(1,ten):.1f}x)")
    log(f"      - Mid cells (50-79 seqs/fold): {len(med_cells)} cells | Large cells (>=80): {31 - len(tiny_cells) - len(med_cells)} cells")
    log(f"      - Clean W5.5 covers ONLY {len(ds.w55_cell_names)}/31 cells -> MISSING {len(missing_w55_cells)} cells & {len(missing_w55_arches)} ENTIRE architectures:")
    log(f"        Missing arches in W5.5: {missing_w55_arches}")
    log(f"        W5.5 conditioning breakdown: {dict(Counter(w55_eval_conds[i] for i in clean_idx))}")
    log(f"        Part-B Fold-0 conditioning breakdown: {dict(Counter(pb_te_conds))} (by cell: {dict(Counter(ds.cells[c].spec.conditioning for c in ds.clean_names))})")
    log()

    # 5b. Generator family shares (for 4-backbone home-field-advantage check)
    pb_fam_cells = Counter(ds.cells[c].spec.family for c in ds.clean_names)
    w55_fam_seqs = Counter(ds.cells[w55_eval_cells[i]].spec.family for i in clean_idx)
    pb_esm_cells = [c for c in ds.clean_names if ds.cells[c].spec.arch in ("ESM-3", "ESM-IF1", "DPLM", "DPLM-2", "Saprot")]
    log(f"  5b. Generator Family Share in Eval Sets (Home-Field Advantage Risk across 4 Backbones):")
    log(f"      - Part-B by cell family (31 cells): {dict(pb_fam_cells)}")
    log(f"      - Part-B ESM-lineage cells (ESM-3, ESM-IF1, DPLM, DPLM-2, SaProt): {len(pb_esm_cells)}/31 ({100*len(pb_esm_cells)/31:.1f}% of CB weight!)")
    log(f"      - Clean W5.5 by family (2,522 seqs): {dict(w55_fam_seqs)}")
    log()

    # 5c. Within-cell distribution drift: Part-B eval vs W7+W7.1 train of the SAME cell
    log("  5c. Within-Cell Distribution Drift: Old Part-B Eval (R2-W5) vs New W7+W7.1 Train (Same Cell!):")
    log(f"  {'Cell':<24} | {'PB N':>4} | {'W7+N':>5} | {'PB medL':>7} | {'W7+ medL':>8} | {'L-KS':>6} | {'28d HGB AUC':>11} | {'ΔGC_axis':>9} | {'ΔCys0%':>8} | {'ΔEnt':>7}")
    log("  " + "-" * 112)
    drift_stats = {}
    for c in ds.clean_names:
        w7_arr = ds.wave7_offsets_clean.get(c, np.empty(0, dtype=np.int64))
        w71_arr = ds.wave71_offsets_clean.get(c, np.empty(0, dtype=np.int64))
        new_g = np.concatenate([w7_arr, w71_arr]) if (len(w7_arr) + len(w71_arr)) > 0 else np.empty(0, dtype=np.int64)
        if len(new_g) < 100:
            continue
        pb_all_g = ds.cell_global_offsets[c]
        s_old = [ds.all_seqs[int(g)] for g in pb_all_g]
        s_new = [ds.all_seqs[int(g)] for g in new_g]
        X_old = extract_fast_surface_features(s_old)
        X_new = extract_fast_surface_features(s_new)
        auc_drift = cv_auroc_2class(X_new, X_old, seed=SEED)
        l_old = np.array([len(s) for s in s_old])
        l_new = np.array([len(s) for s in s_new])
        ks_val = float(ks_2samp(l_old, l_new).statistic)
        d_gc = float(np.mean(X_new[:, 23]) - np.mean(X_old[:, 23]))
        d_cys0 = 100.0 * float(np.mean(X_new[:, 26]) - np.mean(X_old[:, 26]))
        d_ent = float(np.mean(X_new[:, 22]) - np.mean(X_old[:, 22]))
        drift_stats[c] = {
            "pb_n": len(s_old), "w7_71_n": len(s_new),
            "pb_med_len": float(np.median(l_old)), "w7_71_med_len": float(np.median(l_new)),
            "len_ks": ks_val, "surface_hgb_auc": auc_drift,
            "delta_gc_axis": d_gc, "delta_cys0_pp": d_cys0, "delta_ent": d_ent,
        }
    for c, st in sorted(drift_stats.items(), key=lambda kv: -kv[1]["surface_hgb_auc"]):
        log(
            f"  {c:<24} | {st['pb_n']:4d} | {st['w7_71_n']:5d} | {st['pb_med_len']:7.1f} | {st['w7_71_med_len']:8.1f} | "
            f"{st['len_ks']:6.3f} | {st['surface_hgb_auc']:11.3f} | {st['delta_gc_axis']:+9.4f} | {st['delta_cys0_pp']:+7.1f}pp | {st['delta_ent']:+7.3f}"
        )
    log()

    # 5d. Weighted active training naturals (`neg_canon` with `w_canon`) vs Eval `Nat12k` per stratum
    neg_mask = split_f0.y_canon == 0.0
    neg_g = split_f0.canon_global[neg_mask]
    neg_w = split_f0.w_canon[neg_mask]
    neg_st_id = split_f0.st_canon[neg_mask]
    id_to_st = {v: k for k, v in pls.v27.V27_STRATUM_TO_ID.items()}
    neg_seqs = [ds.all_seqs[int(g)] for g in neg_g]
    X_neg_tr = extract_fast_surface_features(neg_seqs)
    X_nat_te = extract_fast_surface_features(nat_te_seqs)

    nat12k_tr_set = set(int(g) for g in nat_tr_g)
    aux_tr_set = set(int(g) for arr in ds.aux_nat_offsets_clean.values() for g in arr)

    log("  5d. Effective Weighted Training Natural Mix (`neg_canon`, N={:,}) vs Eval `Nat12k` (F0 test, N=2,400):".format(len(neg_g)))
    log(f"  {'Stratum':<24} | {'TrN':>6} | {'EffWt%':>7} | {'Nat12k%':>7} | {'Aux26%':>7} | {'MF_v3%':>7} | {'TrW GC':>8} | {'Ev GC':>8} | {'ΔGC':>8} | {'TrW K/KR':>8} | {'Ev K/KR':>8}")
    log("  " + "-" * 116)
    tot_neg_w = float(np.sum(neg_w))
    nat_mix_stats = {}
    for sid, st_name in sorted(id_to_st.items()):
        m_tr = neg_st_id == sid
        w_s = neg_w[m_tr]
        g_s = neg_g[m_tr]
        ws_sum = max(1e-9, float(np.sum(w_s)))
        is_n12 = np.array([int(g) in nat12k_tr_set for g in g_s], dtype=bool)
        is_aux = np.array([int(g) in aux_tr_set for g in g_s], dtype=bool)
        is_mf_only = (~is_n12) & (~is_aux)
        gc_tr_w = float(np.sum(w_s * X_neg_tr[m_tr, 23]) / ws_sum)
        kkr_tr_w = float(np.sum(w_s * X_neg_tr[m_tr, 24]) / ws_sum)
        m_ev = np.array([s == st_name for s in nat_te_strata], dtype=bool)
        gc_ev = float(np.mean(X_nat_te[m_ev, 23]))
        kkr_ev = float(np.mean(X_nat_te[m_ev, 24]))
        nat_mix_stats[st_name] = {
            "tr_n": int(np.sum(m_tr)),
            "eff_weight_pct": 100.0 * ws_sum / tot_neg_w,
            "src_nat12k_wt_pct": 100.0 * float(np.sum(w_s[is_n12])) / ws_sum,
            "src_aux26_wt_pct": 100.0 * float(np.sum(w_s[is_aux])) / ws_sum,
            "src_mf_only_wt_pct": 100.0 * float(np.sum(w_s[is_mf_only])) / ws_sum,
            "gc_tr_weighted": gc_tr_w,
            "gc_eval": gc_ev,
            "delta_gc": gc_tr_w - gc_ev,
            "kkr_tr_weighted": kkr_tr_w,
            "kkr_eval": kkr_ev,
        }
        log(
            f"  {st_name:<24} | {int(np.sum(m_tr)):6d} | {100*ws_sum/tot_neg_w:6.1f}% | "
            f"{nat_mix_stats[st_name]['src_nat12k_wt_pct']:6.1f}% | {nat_mix_stats[st_name]['src_aux26_wt_pct']:6.1f}% | "
            f"{nat_mix_stats[st_name]['src_mf_only_wt_pct']:6.1f}% | {gc_tr_w:+8.4f} | {gc_ev:+8.4f} | "
            f"{gc_tr_w - gc_ev:+8.4f} | {kkr_tr_w:8.3f} | {kkr_ev:8.3f}"
        )

    # 5e. OOB validation set health + sequence length >512 truncation check
    oob_st_cnt = Counter(id_to_st.get(int(x), str(x)) for x in split_f0.oob_val_nat_strata)
    oob_cell_cnt = Counter(split_f0.oob_val_cell_names[int(x)] for x in split_f0.oob_val_syn_cell_ids)
    n_gt512_nat = sum(1 for s in ds.nat.seqs if len(s) > 512)
    n_gt512_pb = sum(1 for s in pb_te_seqs if len(s) > 512)
    n_gt512_w55 = sum(1 for s in w55_eval_seqs if len(s) > 512)
    log()
    log(f"  5e. OOB Validation Set Health (used for epoch selection, WiSE-FT, tau_nat anchor):")
    log(f"      - Filter stats: {split_f0.oob_id_filter_stats}")
    log(f"      - Surviving OOB naturals by stratum: {dict(oob_st_cnt)} (1% tail = {int(round(0.01*len(split_f0.oob_val_nat_global)))} seqs pooled, ~{min(oob_st_cnt.values())//100} seqs/stratum)")
    log(f"      - Surviving OOB syn cells: {len(oob_cell_cnt)}/31 (min cell N={min(oob_cell_cnt.values())}, med={int(np.median(list(oob_cell_cnt.values())))}, max={max(oob_cell_cnt.values())})")
    log(f"      - Sequences >512 aa (MAX_LEN cap): Nat12k={n_gt512_nat}, Part-B F0={n_gt512_pb}, W5.5={n_gt512_w55}")
    log()

    summary["module5_drift_and_coverage"] = {
        "tiny_cells_lt50": [{"cell": c, "te_n": ten, "tr_n": trn} for c, ten, trn in tiny_cells],
        "missing_w55_cells": missing_w55_cells,
        "missing_w55_arches": missing_w55_arches,
        "pb_esm_lineage_cell_count": len(pb_esm_cells),
        "within_cell_drift": drift_stats,
        "weighted_nat_mix_vs_eval": nat_mix_stats,
        "oob_val": {
            "filter_stats": split_f0.oob_id_filter_stats,
            "nat_by_stratum": dict(oob_st_cnt),
            "syn_cell_count": len(oob_cell_cnt),
            "syn_min_cell_n": min(oob_cell_cnt.values()),
        },
    }

    # =========================================================================
    # MODULE 6: STATISTICAL POWER, BOOTSTRAP CIs, FOLD-0 VS FOLD-1 & MDEs
    # =========================================================================
    print(f"[Module 6] Running stratified bootstrap (B={args.bootstrap_b}) on v3/v2.7 OOF & W5.5 predictions...", flush=True)
    log("=" * 118)
    log(f"MODULE 6: STATISTICAL POWER, BOOTSTRAP CIs (B={args.bootstrap_b}), FOLD-0 VS FOLD-1 GAP & 4-BACKBONE MDE")
    log("=" * 118)

    # Organize Fold 0 and Fold 1 rows from oof_predictions_v3.tsv
    def extract_fold_arrays(rows: List[Dict[str, str]], folds: Set[int], col: str) -> Tuple[np.ndarray, List[str], Dict[str, np.ndarray]]:
        nat_sc, nat_st = [], []
        syn_by_c: Dict[str, List[float]] = defaultdict(list)
        for r in rows:
            if int(r["fold"]) not in folds:
                continue
            v = float(r[col])
            if math.isnan(v):
                continue
            if r["kind"] == "natural":
                nat_sc.append(v)
                nat_st.append(r["source"])
            else:
                syn_by_c[r["source"]].append(v)
        return np.array(nat_sc, dtype=np.float64), nat_st, {c: np.array(v, dtype=np.float64) for c, v in syn_by_c.items()}

    # 6a. Fold-0 vs Fold-1 comparison (checking for Fold-0 reuse optimism!)
    log("  6a. Fold-0 vs Fold-1 Metric Drift (Checking for Fold-0 Adaptive Overfitting / Reuse Bias):")
    log(f"  {'Model':<18} | {'F0 pA2':>7} | {'F1 pA2':>7} | {'F0-F1':>7} | {'F0@1%P':>7} | {'F1@1%P':>7} | {'F0 Dk@I1':>8} | {'F1 Dk@I1':>8}")
    log("  " + "-" * 86)
    f0_vs_f1 = {}
    for mname, col in (
        ("trim", "logit_trim"),
        ("v21_fused", "logit_v21_fused"),
        ("v22_posneg_scr", "logit_v22_posneg_scr"),
        ("v27_base_ens", "logit_v27_base_ens"),
        ("v27_head16_best", "logit_v27_head16_best"),
        ("v27_head16_ens", "logit_v27_head16_ens"),
    ):
        n0, st0, s0 = extract_fold_arrays(oof_v3_rows, {0}, col)
        n1, st1, s1 = extract_fold_arrays(oof_v3_rows, {1}, col)
        m0 = compute_cb_metrics(n0, st0, s0)
        m1 = compute_cb_metrics(n1, st1, s1)
        f0_vs_f1[mname] = {"f0": m0, "f1": m1, "delta_pauc2": m0["cb_pauc2"] - m1["cb_pauc2"]}
        log(
            f"  {mname:<18} | {m0['cb_pauc2']:7.4f} | {m1['cb_pauc2']:7.4f} | {m0['cb_pauc2']-m1['cb_pauc2']:+7.4f} | "
            f"{100*m0['cb_tpr1_pool']:6.2f}% | {100*m1['cb_tpr1_pool']:6.2f}% | {100*m0['dark_fpr_at_ind1']:7.2f}% | {100*m1['dark_fpr_at_ind1']:7.2f}%"
        )
    log()

    # 6b. Stratified bootstrap for single-model CIs AND paired-difference SEs on Fold-0 vs Folds 0+1
    rng_b = np.random.RandomState(SEED)
    B = int(args.bootstrap_b)

    def run_paired_bootstrap(
        folds: Set[int],
        col_a: str,
        col_b: str,
        w55_col_a: Optional[str] = None,
        w55_col_b: Optional[str] = None,
    ) -> Dict[str, Any]:
        # Align exact sequences by global_idx
        nat_rows = [r for r in oof_v3_rows if int(r["fold"]) in folds and r["kind"] == "natural"]
        syn_rows_by_c: Dict[str, List[Dict[str, str]]] = defaultdict(list)
        for r in oof_v3_rows:
            if int(r["fold"]) in folds and r["kind"] != "natural":
                syn_rows_by_c[r["source"]].append(r)

        nat_by_st: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for st in ("Pre2021_InDist", "Post2021_Temporal", "DarkMatter_Metagenomic", "Excised_Domains"):
            sr = [r for r in nat_rows if r["source"] == st]
            nat_by_st[st] = (
                np.array([float(r[col_a]) for r in sr], dtype=np.float64),
                np.array([float(r[col_b]) for r in sr], dtype=np.float64),
            )
        cells_sorted = sorted(syn_rows_by_c.keys())
        syn_by_c_ab: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
            c: (
                np.array([float(r[col_a]) for r in syn_rows_by_c[c]], dtype=np.float64),
                np.array([float(r[col_b]) for r in syn_rows_by_c[c]], dtype=np.float64),
            )
            for c in cells_sorted
        }

        has_w55 = w55_col_a is not None and w55_col_b is not None
        if has_w55:
            w55_clean_rows = [r for r in w55_v3_rows if r["is_clean_lt25_cov80"] == "1"]
            w55_a = np.array([float(r[w55_col_a]) for r in w55_clean_rows], dtype=np.float64)
            w55_b = np.array([float(r[w55_col_b]) for r in w55_clean_rows], dtype=np.float64)

        keys = ["cb_pauc2", "cb_tpr1_pool", "cb_tpr1_ind", "dark_fpr_ind1", "post_fpr_ind1", "exdom_fpr_ind1"]
        if has_w55:
            keys += ["w55_pauc2", "w55_tpr1_pool"]
        vals_a = {k: np.zeros(B, dtype=np.float64) for k in keys}
        vals_b = {k: np.zeros(B, dtype=np.float64) for k in keys}

        for bi in range(B):
            na_parts, nb_parts = [], []
            st_a_dict, st_b_dict = {}, {}
            for st, (aa, bb) in nat_by_st.items():
                idx = rng_b.randint(0, len(aa), size=len(aa))
                sa, sb = aa[idx], bb[idx]
                na_parts.append(sa)
                nb_parts.append(sb)
                st_a_dict[st] = sa
                st_b_dict[st] = sb
            na = np.concatenate(na_parts)
            nb = np.concatenate(nb_parts)
            na_asc, nb_asc = np.sort(na), np.sort(nb)
            ta_p, tb_p = float(np.quantile(na, 0.99)), float(np.quantile(nb, 0.99))
            ta_i, tb_i = float(np.quantile(st_a_dict["Pre2021_InDist"], 0.99)), float(np.quantile(st_b_dict["Pre2021_InDist"], 0.99))

            pa_a, pa_b, tp_a, tp_b, ti_a, ti_b = [], [], [], [], [], []
            for c in cells_sorted:
                aa, bb = syn_by_c_ab[c]
                idx = rng_b.randint(0, len(aa), size=len(aa))
                sa, sb = aa[idx], bb[idx]
                pa_a.append(fast_pauc2(na_asc, np.sort(sa), 0.02))
                pa_b.append(fast_pauc2(nb_asc, np.sort(sb), 0.02))
                tp_a.append(float(np.mean(sa > ta_p)))
                tp_b.append(float(np.mean(sb > tb_p)))
                ti_a.append(float(np.mean(sa > ta_i)))
                ti_b.append(float(np.mean(sb > tb_i)))

            vals_a["cb_pauc2"][bi] = float(np.mean(pa_a))
            vals_b["cb_pauc2"][bi] = float(np.mean(pa_b))
            vals_a["cb_tpr1_pool"][bi] = float(np.mean(tp_a))
            vals_b["cb_tpr1_pool"][bi] = float(np.mean(tp_b))
            vals_a["cb_tpr1_ind"][bi] = float(np.mean(ti_a))
            vals_b["cb_tpr1_ind"][bi] = float(np.mean(ti_b))
            vals_a["dark_fpr_ind1"][bi] = float(np.mean(st_a_dict["DarkMatter_Metagenomic"] > ta_i))
            vals_b["dark_fpr_ind1"][bi] = float(np.mean(st_b_dict["DarkMatter_Metagenomic"] > tb_i))
            vals_a["post_fpr_ind1"][bi] = float(np.mean(st_a_dict["Post2021_Temporal"] > ta_i))
            vals_b["post_fpr_ind1"][bi] = float(np.mean(st_b_dict["Post2021_Temporal"] > tb_i))
            vals_a["exdom_fpr_ind1"][bi] = float(np.mean(st_a_dict["Excised_Domains"] > ta_i))
            vals_b["exdom_fpr_ind1"][bi] = float(np.mean(st_b_dict["Excised_Domains"] > tb_i))

            if has_w55:
                idxw = rng_b.randint(0, len(w55_a), size=len(w55_a))
                swa, swb = w55_a[idxw], w55_b[idxw]
                vals_a["w55_pauc2"][bi] = fast_pauc2(na_asc, np.sort(swa), 0.02)
                vals_b["w55_pauc2"][bi] = fast_pauc2(nb_asc, np.sort(swb), 0.02)
                vals_a["w55_tpr1_pool"][bi] = float(np.mean(swa > ta_p))
                vals_b["w55_tpr1_pool"][bi] = float(np.mean(swb > tb_p))

        # Compute correlation of logits on naturals & synthetics
        all_na = np.concatenate([nat_by_st[s][0] for s in nat_by_st])
        all_nb = np.concatenate([nat_by_st[s][1] for s in nat_by_st])
        all_sa = np.concatenate([syn_by_c_ab[c][0] for c in cells_sorted])
        all_sb = np.concatenate([syn_by_c_ab[c][1] for c in cells_sorted])
        r_nat = float(np.corrcoef(all_na, all_nb)[0, 1])
        r_syn = float(np.corrcoef(all_sa, all_sb)[0, 1])

        out: Dict[str, Any] = {"r_nat": r_nat, "r_syn": r_syn, "metrics": {}}
        for k in keys:
            da = vals_a[k]
            db = vals_b[k]
            diff = da - db
            se_a = float(np.std(da, ddof=1))
            se_diff = float(np.std(diff, ddof=1))
            out["metrics"][k] = {
                "a_mean": float(np.mean(da)),
                "a_se": se_a,
                "a_ci95_lo": float(np.quantile(da, 0.025)),
                "a_ci95_hi": float(np.quantile(da, 0.975)),
                "diff_mean": float(np.mean(diff)),
                "diff_se": se_diff,
                "mde_80_alpha05": 2.802 * se_diff,      # z_0.975 + z_0.80 = 1.96 + 0.842
                "mde_80_bonf6": 3.480 * se_diff,        # z_{1-0.05/12} + z_0.80 = 2.638 + 0.842 (6 pairs for 4 backbones)
            }
        return out

    boot_f0_close = run_paired_bootstrap({0}, "logit_v27_head16_ens", "logit_v27_base_ens", "ens_logit_v27_head16_ens", "ens_logit_v27_base_ens")
    boot_f0_div = run_paired_bootstrap({0}, "logit_v27_head16_ens", "logit_v22_posneg_scr", "ens_logit_v27_head16_ens", "ens_logit_v22_posneg_scr")
    boot_f01_close = run_paired_bootstrap({0, 1}, "logit_v27_head16_ens", "logit_v27_base_ens", "ens_logit_v27_head16_ens", "ens_logit_v27_base_ens")
    boot_f01_div = run_paired_bootstrap({0, 1}, "logit_v27_head16_ens", "logit_v22_posneg_scr", "ens_logit_v27_head16_ens", "ens_logit_v22_posneg_scr")

    log("  6b. Single-Model Uncertainty on `v27_head16_ens` (95% Stratified Bootstrap CI):")
    log(f"  {'Metric':<18} | {'Fold-0 (N_nat=2400) 95% CI (SE)':<36} | {'Folds 0+1 (N_nat=4800) 95% CI (SE)':<36} | {'Extrap 5-Fold SE'}")
    log("  " + "-" * 112)
    for k in ("cb_pauc2", "cb_tpr1_pool", "cb_tpr1_ind", "w55_pauc2", "w55_tpr1_pool", "dark_fpr_ind1", "post_fpr_ind1", "exdom_fpr_ind1"):
        m0 = boot_f0_close["metrics"][k]
        m01 = boot_f01_close["metrics"][k]
        is_pct = k != "cb_pauc2" and k != "w55_pauc2"
        mult = 100.0 if is_pct else 1.0
        unit = "%" if is_pct else ""
        fmt = ".2f" if is_pct else ".4f"
        se5 = m0["a_se"] / math.sqrt(5.0)
        s0 = f"[{m0['a_ci95_lo']*mult:{fmt}}{unit}, {m0['a_ci95_hi']*mult:{fmt}}{unit}] (SE={m0['a_se']*mult:{fmt}}{unit})"
        s01 = f"[{m01['a_ci95_lo']*mult:{fmt}}{unit}, {m01['a_ci95_hi']*mult:{fmt}}{unit}] (SE={m01['a_se']*mult:{fmt}}{unit})"
        log(f"  {k:<18} | {s0:<36} | {s01:<36} | {se5*mult:{fmt}}{unit}")
    log()

    log("  6c. Paired Minimum Detectable Effect (MDE at 80% Power) for a 4-Backbone Shootout (6 Pairwise Tests, Bonferroni alpha=0.0083):")
    log(f"      - Same-backbone close pair (`v3` vs `v2.7`, r_nat={boot_f0_close['r_nat']:.2f}, r_syn={boot_f0_close['r_syn']:.2f}) -> optimistic lower bound on SE")
    log(f"      - More divergent pair (`v3` vs `v22`, r_nat={boot_f0_div['r_nat']:.2f}, r_syn={boot_f0_div['r_syn']:.2f}) -> realistic cross-backbone proxy")
    log(f"  {'Metric':<16} | {'F0 SE(div)':>10} | {'F0 MDE(a=.05)':>13} | {'F0 MDE(4-bb)':>13} | {'F01 MDE(4-bb)':>13} | {'5F MDE(4-bb)*':>13}")
    log("  " + "-" * 96)
    for k in ("cb_pauc2", "cb_tpr1_pool", "cb_tpr1_ind", "w55_pauc2", "w55_tpr1_pool", "dark_fpr_ind1"):
        d0 = boot_f0_div["metrics"][k]
        d01 = boot_f01_div["metrics"][k]
        is_pct = k not in ("cb_pauc2", "w55_pauc2")
        mult = 100.0 if is_pct else 1.0
        unit = "pp" if is_pct else ""
        fmt = ".2f" if is_pct else ".4f"
        mde5 = d0["mde_80_bonf6"] / math.sqrt(5.0)
        log(
            f"  {k:<16} | {d0['diff_se']*mult:8{fmt}}{unit:>2} | {d0['mde_80_alpha05']*mult:11{fmt}}{unit:>2} | "
            f"{d0['mde_80_bonf6']*mult:11{fmt}}{unit:>2} | {d01['mde_80_bonf6']*mult:11{fmt}}{unit:>2} | {mde5*mult:11{fmt}}{unit:>2}"
        )
    log("  *Note: For W5.5, 5-fold shrinks ONLY the natural-threshold variance (W5.5 syn pool is fixed at 2,522 seqs).")
    log()

    # Variance decomposition on Fold-0 CB TPR@1%Pool: natural-only vs synthetic-only bootstrap!
    nat_f0_rows = [r for r in oof_v3_rows if int(r["fold"]) == 0 and r["kind"] == "natural"]
    syn_f0_by_c = defaultdict(list)
    for r in oof_v3_rows:
        if int(r["fold"]) == 0 and r["kind"] != "natural":
            syn_f0_by_c[r["source"]].append(float(r["logit_v27_head16_ens"]))
    nat_f0_st = {
        st: np.array([float(r["logit_v27_head16_ens"]) for r in nat_f0_rows if r["source"] == st], dtype=np.float64)
        for st in ("Pre2021_InDist", "Post2021_Temporal", "DarkMatter_Metagenomic", "Excised_Domains")
    }
    syn_f0_arr = {c: np.array(v, dtype=np.float64) for c, v in syn_f0_by_c.items()}
    v_nat_only, v_syn_only = [], []
    na_fixed = np.concatenate(list(nat_f0_st.values()))
    ta_fixed = float(np.quantile(na_fixed, 0.99))
    for _ in range(500):
        na_b = np.concatenate([arr[rng_b.randint(0, len(arr), len(arr))] for arr in nat_f0_st.values()])
        tb = float(np.quantile(na_b, 0.99))
        v_nat_only.append(float(np.mean([np.mean(sc > tb) for sc in syn_f0_arr.values()])))
        v_syn_only.append(float(np.mean([np.mean(sc[rng_b.randint(0, len(sc), len(sc))] > ta_fixed) for sc in syn_f0_arr.values()])))
    var_n = float(np.var(v_nat_only, ddof=1))
    var_s = float(np.var(v_syn_only, ddof=1))
    log(f"  6d. Fold-0 CB TPR@1%Pool Variance Decomposition (v3): Natural-tail threshold noise = {100*var_n/(var_n+var_s):.1f}% of variance (SE={100*math.sqrt(var_n):.2f}pp) vs Synthetic sampling = {100*var_s/(var_n+var_s):.1f}% (SE={100*math.sqrt(var_s):.2f}pp)")
    log()

    summary["module6_power"] = {
        "fold0_vs_fold1": f0_vs_f1,
        "boot_f0_close": boot_f0_close,
        "boot_f0_div": boot_f0_div,
        "boot_f01_close": boot_f01_close,
        "boot_f01_div": boot_f01_div,
        "var_decomp_cb_tpr1_pool_f0": {
            "nat_tail_var_share_pct": 100.0 * var_n / (var_n + var_s),
            "syn_var_share_pct": 100.0 * var_s / (var_n + var_s),
            "nat_tail_se_pp": 100.0 * math.sqrt(var_n),
            "syn_se_pp": 100.0 * math.sqrt(var_s),
        },
    }

    log(f"Completed held-out evaluation set health audit in {time.time() - t0:.1f}s.")
    rep_text = "\n".join(lines) + "\n"
    Path(args.report_out).write_text(rep_text, encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(rep_text, flush=True)
    print(f"[saved] {args.report_out}\n[saved] {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
