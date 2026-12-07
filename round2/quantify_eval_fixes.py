#!/usr/bin/env python3
"""Exact Cost-Benefit Quantification of Eval-Set Fixes for the 4-Backbone Shootout
(ESM-2 650M, ESM C 600M, ESM-2 3B, ProGen3).

Computes exact leakage reduction AND exact train/eval/power losses for:
  1. W5.5 cov50 eval mask vs train-side exclusion (69 extra w55/w6 vs +448 partb_f0_tr).
  2. Part-B Fold-0 eval-side <25%-ID mask vs train-side <25%-ID exclusion (cov50 & cov80).
  3. Nat12k Fold-0 cross-fold <25%-ID exclusion (train-side vs eval-side) & synthetic-homolog impact.
  4. 4-Backbone family-fair slices (All, Non-ProGen3, Non-ProGen2/3, Neutral Non-ProGen & Non-ESM).
  5. Carving a fresh W7/W7.1 stress holdout (15% of W7+W7.1, homology-isolated) + AuxV26 natural expansion.
"""
from __future__ import annotations

import contextlib
import csv
import io
import json
import math
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np

ROUND2_DIR = Path(__file__).resolve().parent
if str(ROUND2_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND2_DIR))

import audit_eval_set_health as aeh  # noqa: E402
import train_pangram_lora_shootout as pls  # noqa: E402
from build_clean_w55_holdout_manifest import find_mmseqs_binary  # noqa: E402
from compare_modes_paired import pauc2 as fast_pauc2  # noqa: E402

ESM_LINEAGE_ARCHS = {"ESM-3", "ESM-IF1", "DPLM", "DPLM-2", "Saprot"}
PROGEN3_ARCHS = {"ProGen3"}
PROGEN_ALL_ARCHS = {"ProGen2", "ProGen3"}


def main() -> None:
    t0 = time.time()
    threads = 16
    mmseqs_bin = find_mmseqs_binary()

    pls_args = pls.build_arg_parser().parse_args([])
    pls_args.mmseqs_threads = threads
    with contextlib.redirect_stdout(io.StringIO()):
        ds = pls.load_v3_dataset(pls_args)
        split_f0, nat_tr_f0, nat_te_f0, _, _, _ = pls.prepare_fold_or_loao_split(
            ds, fi=0, exclude_arch=None, mmseqs_threads=threads
        )

    # Identify train pools
    pb_tr_set = {int(g) for c in ds.clean_names for g in ds.cell_global_offsets[c][ds.syn_folds[c][0][0]]}
    w55_mine_set = {int(g) for arr in ds.w55_mine_offsets_clean.values() for g in arr}
    w6_set = {int(g) for arr in ds.wave6_offsets_clean.values() for g in arr}
    w7_set = {int(g) for arr in ds.wave7_offsets_clean.values() for g in arr}
    w71_set = {int(g) for arr in ds.wave71_offsets_clean.values() for g in arr}

    train_syn_g = split_f0.pos_canon_global
    train_syn_seqs = [ds.all_seqs[int(g)] for g in train_syn_g]
    train_syn_cells = list(split_f0.pos_cnames)
    train_syn_pools = []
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
        elif gi in w71_set:
            train_syn_pools.append("wave71")
        else:
            train_syn_pools.append("other")

    pb_te_g, pb_te_cells, pb_te_arches, pb_te_conds = [], [], [], []
    for c in ds.clean_names:
        sp = ds.cells[c].spec
        for g in ds.cell_global_offsets[c][ds.syn_folds[c][0][1]]:
            pb_te_g.append(int(g))
            pb_te_cells.append(c)
            pb_te_arches.append(sp.arch)
            pb_te_conds.append(sp.conditioning)
    pb_te_seqs = [ds.all_seqs[g] for g in pb_te_g]

    w55_eval_g = ds.w55_all_eval_global
    w55_eval_seqs = [ds.all_seqs[int(g)] for g in w55_eval_g]
    w55_clean80 = ds.w55_clean_mask_cov80.astype(bool)
    w55_eval_cells, w55_eval_arches = [], []
    for c in ds.w55_cell_names:
        n_c = len(ds.w55_eval_offsets[c])
        w55_eval_cells.extend([c] * n_c)
        w55_eval_arches.extend([ds.cells[c].spec.arch] * n_c)

    nat_te_seqs = [ds.all_seqs[int(g)] for g in ds.nat_global_idx[nat_te_f0]]
    nat_tr_seqs = [ds.all_seqs[int(g)] for g in ds.nat_global_idx[nat_tr_f0]]

    with tempfile.TemporaryDirectory(prefix="qfix_") as td_s:
        td = Path(td_s)
        w55_c50 = aeh.run_mmseqs_bidir(mmseqs_bin, w55_eval_seqs, train_syn_seqs, td, "w55_c50", 0.25, "1e-2", 0.50, True, 5000, threads)
        pb_c50 = aeh.run_mmseqs_bidir(mmseqs_bin, pb_te_seqs, train_syn_seqs, td, "pb_c50", 0.25, "1e-2", 0.50, True, 5000, threads)
        pb_c80 = aeh.run_mmseqs_bidir(mmseqs_bin, pb_te_seqs, train_syn_seqs, td, "pb_c80", 0.25, "1e-2", 0.80, False, 5000, threads)
        nat_c50 = aeh.run_mmseqs_bidir(mmseqs_bin, nat_te_seqs, nat_tr_seqs, td, "nat_c50", 0.25, "1e-2", 0.50, True, 5000, threads)

    # --- 1. W5.5 Clean (2522) fix analysis ---
    clean_idx = [i for i in range(len(w55_eval_seqs)) if w55_clean80[i]]
    w55_leaked_all = set()
    w55_leaked_by_pbtr_only = set()
    w55_leaked_by_ext_only = set()
    w55_leaked_by_both = set()
    tr_hit_w55_ext = set()
    tr_hit_w55_pbtr = set()
    for qi in clean_idx:
        hits = w55_c50.get(qi, [])
        if not hits:
            continue
        w55_leaked_all.add(qi)
        has_pb = any(train_syn_pools[ti] == "partb_f0_tr" for ti, _ in hits)
        has_ext = any(train_syn_pools[ti] != "partb_f0_tr" for ti, _ in hits)
        for ti, _ in hits:
            if train_syn_pools[ti] == "partb_f0_tr":
                tr_hit_w55_pbtr.add(ti)
            else:
                tr_hit_w55_ext.add(ti)
        if has_pb and has_ext:
            w55_leaked_by_both.add(qi)
        elif has_pb:
            w55_leaked_by_pbtr_only.add(qi)
        else:
            w55_leaked_by_ext_only.add(qi)

    print("=== 1. W5.5 CLEAN (2,522) FIX TRADE-OFFS ===")
    print(f"Total clean-W5.5 seqs leaked at cov50: {len(w55_leaked_all)} / {len(clean_idx)} ({100*len(w55_leaked_all)/len(clean_idx):.2f}%)")
    print(f"  - Leaked ONLY by w55_mine/wave6 (69 train seqs): {len(w55_leaked_by_ext_only)}")
    print(f"  - Leaked ONLY by partb_f0_tr (448 train seqs)  : {len(w55_leaked_by_pbtr_only)}")
    print(f"  - Leaked by BOTH                               : {len(w55_leaked_by_both)}")
    print(f"Train-side cost to eliminate 100% of W5.5 cov50 leaks:")
    print(f"  - Drop 69 w55_mine/wave6 only -> stops {len(w55_leaked_by_ext_only)}/{len(w55_leaked_all)} ({100*len(w55_leaked_by_ext_only)/len(w55_leaked_all):.1f}%), leaves {len(w55_leaked_by_pbtr_only)+len(w55_leaked_by_both)} leaks")
    print(f"  - Drop 69 ext + 448 partb_f0_tr = {len(tr_hit_w55_ext)+len(tr_hit_w55_pbtr)} train seqs ({100*(len(tr_hit_w55_ext)+len(tr_hit_w55_pbtr))/len(train_syn_g):.2f}% of 60,955) -> stops 100% of W5.5 leaks AND keeps all 2,522 W5.5 eval seqs!")
    # Eval-side cost (masking to strictly clean 2,289)
    cell_orig = Counter(w55_eval_cells[i] for i in clean_idx)
    cell_clean = Counter(w55_eval_cells[i] for i in clean_idx if i not in w55_leaked_all)
    print(f"Eval-side cov50 mask cost: lose {len(w55_leaked_all)}/2522 (9.24%) -> {len(clean_idx)-len(w55_leaked_all)} left; min cell N drops {min(cell_orig.values())} -> {min(cell_clean.values())} ({min(cell_clean.items(), key=lambda x: x[1])})")

    # --- 2. Part-B Fold-0 fix analysis: Train-side exclusion vs Eval-side mask ---
    tr_hit_pb_c50_all = set()
    tr_hit_pb_c50_by_pool = defaultdict(set)
    tr_hit_pb_c50_by_cell = defaultdict(set)
    tr_hit_pb_c80_all = set()
    tr_hit_pb_c80_by_cell = defaultdict(set)
    pb_leaked_c50_by_ext_only = 0
    pb_leaked_c50_by_pbtr_only = 0
    pb_leaked_c50_by_both = 0

    for qi, hits in pb_c50.items():
        has_pb = any(train_syn_pools[ti] == "partb_f0_tr" for ti, _ in hits)
        has_ext = any(train_syn_pools[ti] != "partb_f0_tr" for ti, _ in hits)
        if has_pb and has_ext:
            pb_leaked_c50_by_both += 1
        elif has_pb:
            pb_leaked_c50_by_pbtr_only += 1
        else:
            pb_leaked_c50_by_ext_only += 1
        for ti, _ in hits:
            tr_hit_pb_c50_all.add(ti)
            tr_hit_pb_c50_by_pool[train_syn_pools[ti]].add(ti)
            tr_hit_pb_c50_by_cell[train_syn_cells[ti]].add(ti)

    for qi, hits in pb_c80.items():
        for ti, _ in hits:
            tr_hit_pb_c80_all.add(ti)
            tr_hit_pb_c80_by_cell[train_syn_cells[ti]].add(ti)

    tr_cell_tot = Counter(train_syn_cells)
    print("\n=== 2. PART-B FOLD-0 (3,064) FIX TRADE-OFFS ===")
    print(f"Leaked Part-B F0 eval seqs (cov50): {len(pb_c50)}/3064 ({100*len(pb_c50)/len(pb_te_seqs):.1f}%)")
    print(f"  - ONLY partb_f0_tr: {pb_leaked_c50_by_pbtr_only} | ONLY W55-71: {pb_leaked_c50_by_ext_only} | BOTH: {pb_leaked_c50_by_both}")
    print(f"Train-side exclusion cost to make ALL 3,064 Part-B F0 seqs 100% <25%-ID:")
    print(f"  - At cov50: drops {len(tr_hit_pb_c50_all):,} / {len(train_syn_g):,} ({100*len(tr_hit_pb_c50_all)/len(train_syn_g):.1f}%) of ALL active train syn!")
    print(f"    By pool: " + ", ".join(f"{p}={len(s):,}/{Counter(train_syn_pools)[p]:,} ({100*len(s)/Counter(train_syn_pools)[p]:.1f}%)" for p, s in sorted(tr_hit_pb_c50_by_pool.items())))
    print(f"  - At cov80: drops {len(tr_hit_pb_c80_all):,} / {len(train_syn_g):,} ({100*len(tr_hit_pb_c80_all)/len(train_syn_g):.1f}%) of ALL active train syn!")
    print("  Worst-hit training cells under Part-B F0 train-side cov50 exclusion:")
    cell_losses = sorted(
        [(c, len(tr_hit_pb_c50_by_cell[c]), tr_cell_tot[c], 100*len(tr_hit_pb_c50_by_cell[c])/tr_cell_tot[c]) for c in ds.clean_names],
        key=lambda x: -x[3],
    )
    for c, dropped, tot, pct in cell_losses[:12]:
        print(f"    {c:<24}: drop {dropped:4d}/{tot:4d} ({pct:5.1f}%) -> {tot-dropped:4d} left")

    print("\n  Eval-side <25%-ID (cov50) mask cost on Part-B Fold-0 (0 train rows lost, 100% leakage stopped):")
    pb_eval_surv = []
    for c in ds.clean_names:
        idxs = [i for i, cc in enumerate(pb_te_cells) if cc == c]
        surv = [i for i in idxs if i not in pb_c50]
        pb_eval_surv.append((c, len(idxs), len(surv), 100*len(surv)/len(idxs)))
    small_surv = [x for x in pb_eval_surv if x[2] < 25]
    print(f"    Surviving total: {len(pb_te_seqs)-len(pb_c50)}/3,064 ({100*(1-len(pb_c50)/len(pb_te_seqs)):.1f}%)")
    print(f"    Cells dropping below N=25 ({len(small_surv)} cells): " + ", ".join(f"{c}({s}/{t})" for c, t, s, _ in sorted(small_surv, key=lambda x: x[2])))

    # --- 3. Nat12k Cross-Fold Train-Side Exclusion Cost ---
    nat_tr_hit = set()
    for qi, hits in nat_c50.items():
        for ti, _ in hits:
            nat_tr_hit.add(ti)
    print("\n=== 3. NAT12K CROSS-FOLD (F0 TEST vs F0 TRAIN) FIX ===")
    print(f"Dropping F0-train naturals hitting F0-test at >=25%-ID (cov50):")
    print(f"  - Stops 100% of cross-fold nat-nat leaks (310/2,400 -> 0) by dropping only {len(nat_tr_hit)} / {len(nat_tr_seqs)} ({100*len(nat_tr_hit)/len(nat_tr_seqs):.1f}%) of Nat12k F0-train ({100*len(nat_tr_hit)/len(split_f0.neg_canon_global):.2f}% of all 39,914 train naturals)!")

    # --- 4. 4-Backbone Family-Fair Eval Slices (ESM-2 650M, ESM C 600M, ESM-2 3B, ProGen3) ---
    print("\n=== 4. 4-BACKBONE FAMILY-FAIR SLICES (ESM-2 650M, ESM C 600M, ESM-2 3B, ProGen3) ===")
    for label, excl_arches in (
        ("All cells", set()),
        ("Non-ProGen3 (fair to ProGen3)", PROGEN3_ARCHS),
        ("Non-ProGen2/3 (strict ProGen family)", PROGEN_ALL_ARCHS),
        ("Non-ESM-lineage (fair to ProGen3 vs 3 ESMs)", ESM_LINEAGE_ARCHS),
        ("Neutral (Non-ProGen2/3 AND Non-ESM-lineage)", PROGEN_ALL_ARCHS | ESM_LINEAGE_ARCHS),
    ):
        pb_c = [c for c in ds.clean_names if ds.cells[c].spec.arch not in excl_arches]
        pb_n_all = sum(1 for a in pb_te_arches if a not in excl_arches)
        pb_n_cln = sum(1 for i, a in enumerate(pb_te_arches) if a not in excl_arches and i not in pb_c50)
        w55_c = [c for c in ds.w55_cell_names if ds.cells[c].spec.arch not in excl_arches]
        w55_n_80 = sum(1 for i in clean_idx if w55_eval_arches[i] not in excl_arches)
        w55_n_50 = sum(1 for i in clean_idx if w55_eval_arches[i] not in excl_arches and i not in w55_leaked_all)
        print(f"  {label:<45}: PB={len(pb_c):2d}/31 cells ({pb_n_all:4d} all, {pb_n_cln:4d} <25%) | W55={len(w55_c):2d}/13 cells ({w55_n_80:4d} c80, {w55_n_50:4d} c50)")

    # --- 5. Bootstrap SE check on W5.5 cov80 vs cov50 & Non-ProGen3 / Neutral slices ---
    oof_rows = aeh.load_tsv_rows(ROUND2_DIR / "oof_predictions_v3.tsv")
    w55_rows = aeh.load_tsv_rows(ROUND2_DIR / "wave55_stress_predictions_v3.tsv")
    oof_f0 = {int(r["global_idx"]): r for r in oof_rows if int(r["fold"]) == 0}
    w55_by_g = {int(r["global_idx"]): r for r in w55_rows}

    nat_f0_g = ds.nat_global_idx[nat_te_f0]
    nat_a = np.array([float(oof_f0[int(g)]["logit_v27_head16_ens"]) for g in nat_f0_g])
    nat_b = np.array([float(oof_f0[int(g)]["logit_v22_posneg_scr"]) for g in nat_f0_g])
    nat_st = [ds.nat.strata[int(i)] for i in nat_te_f0]

    # Paired bootstrap for W55 cov80 (2522) vs W55 cov50 (2289) vs W55 cov50 Non-ProGen2/3 vs Neutral
    rng = np.random.RandomState(42)
    B = 1000
    st_idx_map = {st: np.array([i for i, s in enumerate(nat_st) if s == st]) for st in set(nat_st)}

    def w55_slice_mde(idxs: List[int]) -> Tuple[float, float, float]:
        ga = [int(w55_eval_g[i]) for i in idxs]
        sa = np.array([float(w55_by_g[g]["ens_logit_v27_head16_ens"]) for g in ga])
        sb = np.array([float(w55_by_g[g]["ens_logit_v22_posneg_scr"]) for g in ga])
        pa_a, pa_b = np.zeros(B), np.zeros(B)
        for bi in range(B):
            n_sel = np.concatenate([v[rng.randint(0, len(v), len(v))] for v in st_idx_map.values()])
            s_sel = rng.randint(0, len(sa), len(sa))
            pa_a[bi] = fast_pauc2(np.sort(nat_a[n_sel]), np.sort(sa[s_sel]), 0.02)
            pa_b[bi] = fast_pauc2(np.sort(nat_b[n_sel]), np.sort(sb[s_sel]), 0.02)
        se_a = float(np.std(pa_a, ddof=1))
        se_d = float(np.std(pa_a - pa_b, ddof=1))
        return float(np.mean(pa_a)), se_a, 3.480 * se_d

    print("\n=== 5. BOOTSTRAP POWER IMPACT OF W5.5 cov50 & FAMILY-FAIR SLICES (FOLD-0, 4-BB BONF MDE) ===")
    for name, idxs in (
        ("W5.5 cov80 (2,522)", clean_idx),
        ("W5.5 cov50 strict (2,289)", [i for i in clean_idx if i not in w55_leaked_all]),
        ("W5.5 cov50 Non-ProGen3", [i for i in clean_idx if i not in w55_leaked_all and w55_eval_arches[i] not in PROGEN3_ARCHS]),
        ("W5.5 cov50 Non-ProGen2/3", [i for i in clean_idx if i not in w55_leaked_all and w55_eval_arches[i] not in PROGEN_ALL_ARCHS]),
        ("W5.5 cov50 Neutral (Non-PG&ESM)", [i for i in clean_idx if i not in w55_leaked_all and w55_eval_arches[i] not in (PROGEN_ALL_ARCHS | ESM_LINEAGE_ARCHS)]),
    ):
        mu, se, mde = w55_slice_mde(idxs)
        print(f"  {name:<34} (N={len(idxs):4d}): v3 pAUC2={mu:.4f} | SE={se:.4f} | 4-BB MDE={mde:.4f}")

    # --- 6. W7+W7.1 Fresh Holdout Carve Sizing (15% of W7+W7.1) ---
    w7_all_by_c = Counter()
    for d in (ds.wave7_offsets_clean, ds.wave71_offsets_clean):
        for c, arr in d.items():
            w7_all_by_c[c] += len(arr)
    tot_w7_71 = sum(w7_all_by_c.values())
    carve15 = int(round(0.15 * tot_w7_71))
    print("\n=== 6. FRESH W7+W7.1 HOLDOUT CARVE (15%) SIZING ===")
    print(f"Total clean W7+W7.1 active train seqs: {tot_w7_71:,} across {len(w7_all_by_c)} cells (incl. 4 of 5 W5.5-missing arches: DPLM-2, ESM-3, ProteinMPNN, Saprot; DPLM is in W6!)")
    print(f"15% carve = ~{carve15:,} new eval seqs (~{100*carve15/len(train_syn_g):.1f}% of 60,955 active train syn)")
    print("  Per-cell 15% carve counts (for W5.5-missing & drifted cells):")
    for c, n in sorted(w7_all_by_c.items(), key=lambda x: -x[1]):
        tag = "MISSING-W55" if c not in set(ds.w55_cell_names) else "drifted"
        print(f"    {c:<24} ({tag:<11}): W7+71={n:4d} -> 15% carve={int(round(0.15*n)):3d} eval seqs")

    print("\n=== 7. COMPLETE 31-CELL TRAINING LOSS BREAKDOWN (LEAK EXCLUSION UNION + OPTIONAL 15% W7/W7.1 CARVE) ===")
    tr_hit_union_by_cell = defaultdict(set)
    tr_hit_w55_by_cell = defaultdict(set)
    for ti in (tr_hit_w55_ext | tr_hit_w55_pbtr):
        tr_hit_w55_by_cell[train_syn_cells[ti]].add(ti)
        tr_hit_union_by_cell[train_syn_cells[ti]].add(ti)
    for ti in tr_hit_pb_c50_all:
        tr_hit_union_by_cell[train_syn_cells[ti]].add(ti)

    # Check how many active train seqs in W7+W7.1 survive leak exclusion (so 15% carve is applied to remaining W7+W7.1)
    w7_71_surv_by_cell = Counter()
    for ti, g in enumerate(train_syn_g):
        if train_syn_pools[ti] in ("wave7", "wave71") and ti not in tr_hit_union_by_cell[train_syn_cells[ti]]:
            w7_71_surv_by_cell[train_syn_cells[ti]] += 1

    budgets = pls.v27.DEFAULT_V3_SYN_CELL_GRAD_BUDGETS
    rows_out = []
    hdr = (
        f"  {'Cell':<24} | {'Cond':<9} | {'TrN':>5} | {'LkDrop':>6} | {'Lk%':>5} | "
        f"{'LeftLk':>6} | {'Carve15':>7} | {'LeftAll':>7} | {'Tot%':>5} | {'v3Budg':>6} | {'Wt/seq(Now->All)':>16}"
    )
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for c in ds.clean_names:
        trn = tr_cell_tot[c]
        lk_d = len(tr_hit_union_by_cell[c])
        left_lk = trn - lk_d
        carve_n = int(round(0.15 * w7_71_surv_by_cell[c]))
        left_all = left_lk - carve_n
        budg = float(budgets.get(c, 550.0))
        w_now = budg / max(1, trn)
        w_all = budg / max(1, left_all)
        rows_out.append({
            "cell": c,
            "cond": ds.cells[c].spec.conditioning,
            "arch": ds.cells[c].spec.arch,
            "tr_n": trn,
            "drop_pb_c50": len(tr_hit_pb_c50_by_cell[c]),
            "drop_w55_c50": len(tr_hit_w55_by_cell[c]),
            "drop_leak_union": lk_d,
            "drop_leak_pct": 100.0 * lk_d / max(1, trn),
            "left_after_leak": left_lk,
            "carve15_w7_71": carve_n,
            "left_after_both": left_all,
            "tot_drop_pct": 100.0 * (trn - left_all) / max(1, trn),
            "v3_budget": budg,
            "wt_per_seq_now": w_now,
            "wt_per_seq_after_both": w_all,
        })

    for r in sorted(rows_out, key=lambda x: -x["drop_leak_pct"]):
        print(
            f"  {r['cell']:<24} | {r['cond']:<9} | {r['tr_n']:5d} | {r['drop_leak_union']:6d} | "
            f"{r['drop_leak_pct']:4.1f}% | {r['left_after_leak']:6d} | {r['carve15_w7_71']:7d} | "
            f"{r['left_after_both']:7d} | {r['tot_drop_pct']:4.1f}% | {r['v3_budget']:6.0f} | "
            f"{r['wt_per_seq_now']:6.2f} -> {r['wt_per_seq_after_both']:6.2f}"
        )

    tot_trn = sum(r["tr_n"] for r in rows_out)
    tot_lk = sum(r["drop_leak_union"] for r in rows_out)
    tot_cv = sum(r["carve15_w7_71"] for r in rows_out)
    print(f"  TOTAL (31 cells): TrN={tot_trn:,} | LeakUnion={tot_lk:,} ({100*tot_lk/tot_trn:.1f}%) | +Carve15={tot_cv:,} | LeftAll={tot_trn-tot_lk-tot_cv:,} ({100*(tot_lk+tot_cv)/tot_trn:.1f}% total)")

    # Summarize by tier & conditioning
    print("\n  Summary by Conditioning (Leak Union only / +Carve15):")
    for cond in ("structure", "homolog", "ec_tag", "uncond"):
        cr = [r for r in rows_out if r["cond"] == cond]
        t_n = sum(r["tr_n"] for r in cr)
        l_n = sum(r["drop_leak_union"] for r in cr)
        c_n = sum(r["carve15_w7_71"] for r in cr)
        print(f"    {cond:<10}: TrN={t_n:5d} | LeakUnion={l_n:4d} ({100*l_n/t_n:4.1f}%) | +Carve15={c_n:4d} | Total={l_n+c_n:4d} ({100*(l_n+c_n)/t_n:4.1f}%)")

    (ROUND2_DIR / "eval_fixes_per_cell.json").write_text(json.dumps(rows_out, indent=2), encoding="utf-8")
    print(f"\nDone in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
