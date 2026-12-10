#!/usr/bin/env python3
"""Pangram-Style Attention-Only LoRA (`q, k, v, o`, zero FFN) + Universal `H_last` Readout Shootout:
`ESM-2 650M` vs. `Tranception_Large` (700M Causal Grouped-ALiBi + Depthwise Conv) on Exact `v3 + add_bg` Splits.

Designed for 2-GPU parallel execution:
  - GPU 0: `--backbone esm2_650m` -> `round2/pangram_lora_v3/esm2_650m/results_fold0.pt`
  - GPU 1: `--backbone tranception_large` -> `round2/pangram_lora_v3/tranception_large/results_fold0.pt`
  - Aggregator: `--aggregate-only` -> combines both backbones with existing `ESM-2 v3` Run-5 (`188d` frozen
    multi-layer head), `v2.7` LoRA (`qkv` & `qkv+ffn`), and `trim` baselines, verifies 100% `global_idx`
    parity, evaluates leak-free OOB-calibrated cross-backbone blends, runs the Section 3b MMseqs2 `>=25%-ID`
    synthetic-homolog natural FP audit, and writes `shootout_report.txt` + `shootout_summary.json` + TSVs.

Strict Lockbox & Artifact Safety:
  - Zero viral/pilot lockbox files touched (identical dataset inputs to `v3_head_run.sh` / `eval_baselines_vs_v3.py`).
  - Writes strictly under `--out-root` (`round2/pangram_lora_v3/`); never modifies `v2.7` or `v3` files.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

ROUND2_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND2_DIR.parent
if str(ROUND2_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND2_DIR))

import audit_full_dataset_confounders as afc  # noqa: E402
import detector_head_v2_7 as hd27  # noqa: E402
import pangram_lora_detector as pld  # noqa: E402
import train_lora_detector_v2_6 as v26  # noqa: E402
import train_lora_detector_v2_7 as v27  # noqa: E402
import train_pertoken_detector as base  # noqa: E402
from build_clean_w55_holdout_manifest import find_mmseqs_binary, run_mmseqs_hits, seq_sha256  # noqa: E402
from train_lora_detector_v2_3 import _cast_esm_backbone_cuda, _default_esm_loader  # noqa: E402

SEED = base.SEED
N_FOLDS_BENCH = 5
DEFAULT_MINI_LOAO_ARCHS: Tuple[str, ...] = ("PoET-2", "EvoDiff", "Dayhoff", "ProtMamba")
DEFAULT_LOAO_LORA_ARCHS: Tuple[str, ...] = ("PoET-2", "EvoDiff")
DEFAULT_WISE_ALPHAS: Tuple[float, ...] = (0.35, 0.50, 0.65, 0.80)


# =============================================================================
# 1. Exact Teacher-Free `v3 + add_bg` Split + `<25%-ID` OOB-Val Builder
# =============================================================================

@dataclass
class V3PangramSplit:
    pos_canon_global: np.ndarray
    pos_cnames: List[str]
    neg_canon_global: np.ndarray
    neg_strata: np.ndarray
    canon_global: np.ndarray
    y_canon: np.ndarray
    w_canon: np.ndarray
    st_canon: np.ndarray
    pair_edges_canon: Optional[np.ndarray]
    pair_neg_weights_canon: Optional[np.ndarray]
    oob_val_nat_global: np.ndarray
    oob_val_nat_strata: np.ndarray
    oob_val_syn_global: np.ndarray
    oob_val_syn_cell_ids: np.ndarray
    oob_val_syn_is_hard: np.ndarray
    oob_val_cell_names: List[str]
    oob_id_filter_stats: Dict[str, int]
    n_matched_pairs: int
    n_matched_nat: int


def build_v3_pangram_split(
    all_seqs: Sequence[str],
    nat_tr_global: np.ndarray,
    nat_tr_strata: np.ndarray,
    anchor_syn_global: np.ndarray,
    anchor_syn_by_cell: Dict[str, np.ndarray],
    unselected_partb_tr_by_cell: Dict[str, np.ndarray],
    w55_elig_by_cell: Dict[str, np.ndarray],
    extra_waves_elig_by_cell: Dict[str, np.ndarray],
    aux_elig_by_stratum: Dict[str, np.ndarray],
    matched_family_catalog: Optional[v27.MatchedFamilyCatalog],
    fold_eval_parent_nat_shas: Set[str],
    oob_val_nat_size: int = 2600,
    oob_val_w55_frac: float = 0.06,
    oob_val_partb_per_cell: int = 10,
    oob_val_min_cell_n: int = 20,
    oob_val_mmseqs_filter: bool = True,
    mmseqs_threads: int = 16,
    seed: int = SEED,
) -> V3PangramSplit:
    """Deterministic, teacher-free `v3 + add_bg` split builder (`--use-all-aux-nat --oob-carve-before-matched
    --matched-family-additive-bg --syn-grad-budget-profile v3 --matched-family-bg-mode decoupled`).

    Guarantees 100% identical training rows, weights, matched-family pairs, and `<25%-ID` OOB validation
    across `ESM-2 650M`, `Tranception_Large`, and any future pLM backbone without needing an ESM-2 v2.2 teacher.
    """
    rng_val = np.random.RandomState(seed + 1777)
    eval_parent_forb = set(fold_eval_parent_nat_shas)

    # 1. Exclude eval/W5.5-holdout WT parent + template-sibling naturals from aux pool BEFORE OOB carve
    aux_clean: Dict[str, np.ndarray] = {}
    for st, g_n in aux_elig_by_stratum.items():
        if len(g_n) == 0 or not eval_parent_forb:
            aux_clean[st] = g_n
        else:
            keep_m = np.array([seq_sha256(all_seqs[int(g)]) not in eval_parent_forb for g in g_n], dtype=bool)
            aux_clean[st] = g_n[keep_m]

    # 2. Carve stratum-balanced OOB validation naturals (`<=25%` per stratum), unlock 100% of remainder for bg
    val_nat_parts: List[np.ndarray] = []
    val_nat_st_parts: List[np.ndarray] = []
    aux_rem_by_st: Dict[str, np.ndarray] = {}
    nonempty_st = [st for st, g_n in aux_clean.items() if len(g_n) > 0]
    if nonempty_st:
        want_per_st = max(1, int(round(float(oob_val_nat_size) / max(1, len(nonempty_st)))))
        avail_by_st = {
            st: (min(want_per_st, max(1, int(round(0.25 * len(g_n))))) if len(g_n) >= 5 else 0)
            for st, g_n in aux_clean.items()
        }
        pos_av = [avail_by_st[st] for st in nonempty_st if avail_by_st.get(st, 0) > 0]
        bal_cap = min(pos_av) if (len(pos_av) == len(nonempty_st) >= 2 and min(pos_av) >= 250) else None
        for st, g_n in aux_clean.items():
            M_st = len(g_n)
            if M_st == 0:
                aux_rem_by_st[st] = np.empty(0, dtype=np.int64)
                continue
            n_v = avail_by_st[st]
            if bal_cap is not None:
                n_v = min(n_v, bal_cap)
            if n_v > 0:
                perm = rng_val.permutation(M_st)
                val_g = g_n[np.sort(perm[:n_v])]
                val_nat_parts.append(val_g)
                val_nat_st_parts.append(np.full(len(val_g), v27.V27_STRATUM_TO_ID.get(st, -1), dtype=np.int64))
                aux_rem_by_st[st] = g_n[np.sort(perm[n_v:])]
            else:
                aux_rem_by_st[st] = g_n

    nat_tr_use = nat_tr_global
    nat_tr_st_use = nat_tr_strata
    if val_nat_parts:
        oob_val_nat_global = np.concatenate(val_nat_parts)
        oob_val_nat_strata = np.concatenate(val_nat_st_parts)
    elif len(nat_tr_global) >= 4:
        n_fb = min(400, max(1, len(nat_tr_global) // 10))
        p_fb = rng_val.permutation(len(nat_tr_global))
        vi, ti = np.sort(p_fb[:n_fb]), np.sort(p_fb[n_fb:])
        oob_val_nat_global = nat_tr_global[vi]
        oob_val_nat_strata = nat_tr_strata[vi]
        nat_tr_use = nat_tr_global[ti]
        nat_tr_st_use = nat_tr_strata[ti]
    else:
        oob_val_nat_global = np.empty(0, dtype=np.int64)
        oob_val_nat_strata = np.empty(0, dtype=np.int64)

    oob_val_nat_shas: Set[str] = {seq_sha256(all_seqs[int(g)]) for g in oob_val_nat_global}

    # 3. Carve canonical-cell-deduplicated OOB validation synthetics from unselected Part-B, W5.5, and W6/7/7.1
    w55_rem_by_cell: Dict[str, np.ndarray] = {}
    w55_val_by_cell: Dict[str, np.ndarray] = {}
    for cname, g_w in w55_elig_by_cell.items():
        M_w = len(g_w)
        if M_w >= 5 and oob_val_w55_frac > 0.0:
            n_vw = min(max(1, int(round(oob_val_w55_frac * M_w))), M_w - 1)
            perm = rng_val.permutation(M_w)
            w55_val_by_cell[cname] = g_w[np.sort(perm[:n_vw])]
            w55_rem_by_cell[cname] = g_w[np.sort(perm[n_vw:])]
        else:
            w55_rem_by_cell[cname] = g_w

    w6_rem_by_cell: Dict[str, np.ndarray] = {}
    w6_val_by_cell: Dict[str, np.ndarray] = {}
    for cname, g_6 in extra_waves_elig_by_cell.items():
        M_6 = len(g_6)
        if M_6 >= 10 and oob_val_w55_frac > 0.0:
            n_v6 = min(60, max(1, int(round(0.05 * M_6))), M_6 - 1)
            perm = rng_val.permutation(M_6)
            w6_val_by_cell[cname] = g_6[np.sort(perm[:n_v6])]
            w6_rem_by_cell[cname] = g_6[np.sort(perm[n_v6:])]
        else:
            w6_rem_by_cell[cname] = g_6

    pb_val_by_cell: Dict[str, np.ndarray] = {}
    pb_extra_by_cell: Dict[str, np.ndarray] = {}
    for cname in sorted(unselected_partb_tr_by_cell.keys()):
        rem_pb = unselected_partb_tr_by_cell[cname]
        if len(rem_pb) == 0:
            continue
        take_pb = min(len(rem_pb), max(1, int(oob_val_partb_per_cell)))
        perm_pb = rng_val.choice(len(rem_pb), size=take_pb, replace=False)
        vm = np.zeros(len(rem_pb), dtype=bool)
        vm[perm_pb] = True
        pb_val_by_cell[cname] = rem_pb[vm]
        if np.any(~vm):
            pb_extra_by_cell[cname] = rem_pb[~vm]

    all_oob_cells = sorted(set(pb_val_by_cell) | set(w55_val_by_cell) | set(w6_val_by_cell))
    kept_oob_cells = [
        c for c in all_oob_cells
        if (len(pb_val_by_cell.get(c, ())) + len(w55_val_by_cell.get(c, ())) + len(w6_val_by_cell.get(c, ())))
        >= max(1, int(oob_val_min_cell_n))
    ]
    if len(kept_oob_cells) < 2:
        kept_oob_cells = all_oob_cells

    val_syn_parts: List[np.ndarray] = []
    val_syn_cids: List[np.ndarray] = []
    val_syn_hard: List[np.ndarray] = []
    oob_cell_names: List[str] = []
    for cid, cname in enumerate(kept_oob_cells):
        cp: List[np.ndarray] = []
        ch: List[np.ndarray] = []
        if cname in pb_val_by_cell and len(pb_val_by_cell[cname]) > 0:
            a = pb_val_by_cell[cname]
            cp.append(a)
            ch.append(np.zeros(len(a), dtype=bool))
        if cname in w55_val_by_cell and len(w55_val_by_cell[cname]) > 0:
            a = w55_val_by_cell[cname]
            cp.append(a)
            ch.append(np.ones(len(a), dtype=bool))
        if cname in w6_val_by_cell and len(w6_val_by_cell[cname]) > 0:
            a = w6_val_by_cell[cname]
            cp.append(a)
            ch.append(np.ones(len(a), dtype=bool))
        if cp:
            cat_c = np.concatenate(cp)
            val_syn_parts.append(cat_c)
            val_syn_cids.append(np.full(len(cat_c), cid, dtype=np.int32))
            val_syn_hard.append(np.concatenate(ch))
            oob_cell_names.append(cname)

    if val_syn_parts:
        oob_val_syn_global = np.concatenate(val_syn_parts)
        oob_val_syn_cell_ids = np.concatenate(val_syn_cids)
        oob_val_syn_is_hard = np.concatenate(val_syn_hard)
    else:
        oob_val_syn_global = np.empty(0, dtype=np.int64)
        oob_val_syn_cell_ids = np.empty(0, dtype=np.int32)
        oob_val_syn_is_hard = np.empty(0, dtype=bool)

    # 4. Assemble uncapped training positives + drop any synthetic whose matched natural landed in `oob_val_nat`
    pos_parts: List[np.ndarray] = [anchor_syn_global]
    cell_of_g: Dict[int, str] = {}
    for cname, g_arr in anchor_syn_by_cell.items():
        for gi in g_arr:
            cell_of_g[int(gi)] = cname
    for d_extra in (pb_extra_by_cell, w55_rem_by_cell, w6_rem_by_cell):
        for cname in sorted(d_extra.keys()):
            g_arr = d_extra[cname]
            if len(g_arr) > 0:
                pos_parts.append(g_arr)
                for gi in g_arr:
                    cell_of_g[int(gi)] = cname

    pos_canon = np.concatenate(pos_parts) if pos_parts else np.empty(0, dtype=np.int64)
    pos_cnames = [cell_of_g.get(int(gi), "") for gi in pos_canon]

    if matched_family_catalog is not None and len(pos_canon) > 0 and oob_val_nat_shas:
        keep_no_oob_nat = np.array(
            [
                matched_family_catalog.syn_sha_to_nat_sha.get(seq_sha256(all_seqs[int(gi)]), "") not in oob_val_nat_shas
                for gi in pos_canon
            ],
            dtype=bool,
        )
        if np.any(keep_no_oob_nat):
            pos_canon = pos_canon[keep_no_oob_nat]
            pos_cnames = [cn for cn, k in zip(pos_cnames, keep_no_oob_nat) if k]

    w_pos = v27.compute_v27_pos_cell_weights(pos_cnames, grad_budgets=v27.DEFAULT_V3_SYN_CELL_GRAD_BUDGETS)
    st_pos = np.full(len(pos_canon), -1, dtype=np.int64)

    # 5. Assemble additive background naturals + 1:1 fold-safe matched-family naturals (`decoupled` shares)
    aux_parts: List[np.ndarray] = []
    aux_st_parts: List[np.ndarray] = []
    for st in v27.V27_AUX_NAT_STRATA_ORDER:
        rem_n = aux_rem_by_st.get(st, np.empty(0, dtype=np.int64))
        if len(rem_n) > 0:
            aux_parts.append(rem_n)
            aux_st_parts.append(np.full(len(rem_n), v27.V27_STRATUM_TO_ID[st], dtype=np.int64))
    for st, rem_n in aux_rem_by_st.items():
        if st not in v27.V27_STRATUM_TO_ID and len(rem_n) > 0:
            aux_parts.append(rem_n)
            aux_st_parts.append(np.full(len(rem_n), -1, dtype=np.int64))

    aux_all = np.concatenate(aux_parts) if aux_parts else np.empty(0, dtype=np.int64)
    aux_all_st = np.concatenate(aux_st_parts) if aux_st_parts else np.empty(0, dtype=np.int64)
    neg_bg_canon = np.concatenate([nat_tr_use, aux_all])
    st_neg_bg = np.concatenate([nat_tr_st_use, aux_all_st])
    neg_bg_g_to_idx: Dict[int, int] = {int(g): idx for idx, g in enumerate(neg_bg_canon.tolist())}
    oob_nat_set = set(int(x) for x in oob_val_nat_global.tolist())

    matched_nat_w_by_g: Dict[int, float] = defaultdict(float)
    matched_nat_st_by_g: Dict[int, int] = {}
    paired_pos_to_nat_g: List[Tuple[int, int]] = []
    if matched_family_catalog is not None and len(pos_canon) > 0:
        for i_p, g_syn in enumerate(pos_canon):
            n_sha = matched_family_catalog.syn_sha_to_nat_sha.get(seq_sha256(all_seqs[int(g_syn)]))
            if not n_sha or n_sha in eval_parent_forb:
                continue
            g_nat = matched_family_catalog.nat_sha_to_global.get(n_sha)
            if g_nat is None or g_nat in oob_nat_set:
                continue
            matched_nat_w_by_g[g_nat] += float(w_pos[i_p])
            if g_nat not in matched_nat_st_by_g:
                st_nm = matched_family_catalog.nat_sha_to_stratum.get(n_sha, "Pre2021_InDist")
                matched_nat_st_by_g[g_nat] = v27.V27_STRATUM_TO_ID.get(st_nm, v27.V27_STRATUM_TO_ID["Pre2021_InDist"])
            paired_pos_to_nat_g.append((i_p, g_nat))

    matched_nat_sorted = sorted(matched_nat_w_by_g.keys())
    pair_edges_canon: Optional[np.ndarray] = None
    pair_neg_weights_canon: Optional[np.ndarray] = None

    if matched_nat_sorted:
        bg_n = len(neg_bg_canon)
        extra_mf_g: List[int] = []
        extra_mf_st: List[int] = []
        nat_g_to_neg_idx: Dict[int, int] = {}
        for g in matched_nat_sorted:
            if g in neg_bg_g_to_idx:
                nat_g_to_neg_idx[g] = neg_bg_g_to_idx[g]
            else:
                nat_g_to_neg_idx[g] = bg_n + len(extra_mf_g)
                extra_mf_g.append(g)
                extra_mf_st.append(matched_nat_st_by_g[g])

        w_pos_tot = float(np.sum(w_pos))
        w_mf_sum = float(sum(matched_nat_w_by_g.values()))
        target_bg_w = max(0.25 * w_pos_tot, w_pos_tot - w_mf_sum)

        target_shares = v27.parse_bg_stratum_shares("")
        bg_strata_uniq = [int(sid) for sid in np.unique(st_neg_bg) if int(sid) >= 0]
        if len(bg_strata_uniq) >= 2:
            des_by_st = {sid: float(target_shares.get(sid, 0.25)) for sid in bg_strata_uniq}
            sum_des = max(1e-6, sum(des_by_st.values()))
            w_bg = np.ones(len(neg_bg_canon), dtype=np.float32)
            for sid in bg_strata_uniq:
                m_s = st_neg_bg == sid
                alloc_s = target_bg_w * (des_by_st[sid] / sum_des)
                w_bg[m_s] = float(alloc_s / max(1, int(np.sum(m_s))))
            m_unk = st_neg_bg < 0
            if np.any(m_unk):
                w_bg[m_unk] = float(target_bg_w / max(1, len(neg_bg_canon)))
                w_bg *= float(target_bg_w / max(1e-6, float(np.sum(w_bg))))
        else:
            w_bg = np.full(len(neg_bg_canon), float(target_bg_w / max(1, len(neg_bg_canon))), dtype=np.float32)

        if extra_mf_g:
            neg_canon = np.concatenate([neg_bg_canon, np.array(extra_mf_g, dtype=np.int64)])
            st_neg = np.concatenate([st_neg_bg, np.array(extra_mf_st, dtype=np.int64)])
            w_bg_on_neg = np.concatenate([w_bg, np.zeros(len(extra_mf_g), dtype=np.float32)])
        else:
            neg_canon = neg_bg_canon.copy()
            st_neg = st_neg_bg.copy()
            w_bg_on_neg = w_bg.copy()

        w_mf_on_neg = np.zeros(len(neg_canon), dtype=np.float32)
        for g in matched_nat_sorted:
            w_mf_on_neg[nat_g_to_neg_idx[g]] = float(matched_nat_w_by_g[g])
        w_neg = (w_bg_on_neg + w_mf_on_neg).astype(np.float32)

        # Canonical co-batching pair edges `(row_pos, row_neg)` conserving `w_mf_on_neg`
        n_pos_c = len(pos_canon)
        sum_wp_by_neg: Dict[int, float] = defaultdict(float)
        local_edges = [(i_p, nat_g_to_neg_idx[g_nat]) for i_p, g_nat in paired_pos_to_nat_g]
        for i_p, j_n in local_edges:
            sum_wp_by_neg[j_n] += float(w_pos[i_p])
        edge_rows: List[Tuple[int, int]] = []
        edge_neg_w: List[float] = []
        for i_p, j_n in local_edges:
            r_p = int(i_p)
            r_n = n_pos_c + int(j_n)
            share = float(w_pos[i_p]) / max(1e-12, sum_wp_by_neg[j_n])
            edge_rows.append((r_p, r_n))
            edge_neg_w.append(share * float(w_mf_on_neg[j_n]))
        if edge_rows:
            pair_edges_canon = np.array(edge_rows, dtype=np.int64)
            pair_neg_weights_canon = np.array(edge_neg_w, dtype=np.float32)
    else:
        neg_canon = neg_bg_canon
        st_neg = st_neg_bg
        w_neg = np.full(
            len(neg_canon),
            float(np.sum(w_pos)) / max(1.0, float(len(neg_canon))),
            dtype=np.float32,
        )

    # 6. Bidirectional + cross-class MMseqs2 `<25%-ID` isolation on OOB validation vs training sets
    oob_id_stats = {
        "oob_nat_before": int(len(oob_val_nat_global)),
        "oob_nat_dropped_id25": 0,
        "oob_syn_before": int(len(oob_val_syn_global)),
        "oob_syn_dropped_id25": 0,
    }
    if oob_val_mmseqs_filter and (len(oob_val_nat_global) > 0 or len(oob_val_syn_global) > 0):
        (
            oob_val_nat_global,
            oob_val_nat_strata,
            oob_val_syn_global,
            oob_val_syn_cell_ids,
            oob_val_syn_is_hard,
            oob_id_stats,
        ) = v27.filter_oob_val_identity_25(
            oob_val_nat_global=oob_val_nat_global,
            oob_val_nat_strata=oob_val_nat_strata,
            oob_val_syn_global=oob_val_syn_global,
            oob_val_syn_cell_ids=oob_val_syn_cell_ids,
            oob_val_syn_is_hard=oob_val_syn_is_hard,
            train_nat_global=neg_canon,
            train_syn_global=pos_canon,
            all_seqs=all_seqs,
            threads=mmseqs_threads,
        )

    canon_global = np.concatenate([pos_canon, neg_canon])
    y_canon = np.r_[np.ones(len(pos_canon), dtype=np.float32), np.zeros(len(neg_canon), dtype=np.float32)]
    w_canon = np.concatenate([w_pos, w_neg]).astype(np.float32)
    st_canon = np.concatenate([st_pos, st_neg]).astype(np.int64)

    oob_set = set(int(x) for x in oob_val_nat_global.tolist()) | set(int(x) for x in oob_val_syn_global.tolist())
    assert oob_set.isdisjoint(canon_global.tolist()), "OOB validation leaked into training canonical indices!"

    return V3PangramSplit(
        pos_canon_global=pos_canon,
        pos_cnames=pos_cnames,
        neg_canon_global=neg_canon,
        neg_strata=st_neg,
        canon_global=canon_global,
        y_canon=y_canon,
        w_canon=w_canon,
        st_canon=st_canon,
        pair_edges_canon=pair_edges_canon,
        pair_neg_weights_canon=pair_neg_weights_canon,
        oob_val_nat_global=oob_val_nat_global,
        oob_val_nat_strata=oob_val_nat_strata,
        oob_val_syn_global=oob_val_syn_global,
        oob_val_syn_cell_ids=oob_val_syn_cell_ids,
        oob_val_syn_is_hard=oob_val_syn_is_hard,
        oob_val_cell_names=oob_cell_names,
        oob_id_filter_stats=oob_id_stats,
        n_matched_pairs=int(len(paired_pos_to_nat_g)),
        n_matched_nat=int(len(matched_nat_sorted)),
    )


# =============================================================================
# 2. Stage-A LP (`UniversalPangramReadout`) & Stage-B Attention-LoRA Trainers
# =============================================================================

@torch.no_grad()
def predict_pangram_lp_cache(
    head: pld.UniversalPangramReadout,
    cache: pld.FrozenHLastCache,
    view_indices: np.ndarray,
    device: str | torch.device = "cuda",
    batch_size: int = 2048,
) -> np.ndarray:
    head.eval()
    dev = torch.device(device)
    N = len(view_indices)
    if N == 0:
        return np.empty(0, dtype=np.float32)
    out = np.zeros(N, dtype=np.float32)
    v_idx = np.asarray(view_indices, dtype=np.int64)
    for st in range(0, N, batch_size):
        en = min(N, st + batch_size)
        sel = v_idx[st:en]
        mh = torch.from_numpy(cache.mean_h_raw[sel]).to(device=dev, dtype=torch.float32)
        af = torch.from_numpy(cache.aa_freq[sel]).to(device=dev, dtype=torch.float32)
        he = torch.from_numpy(cache.h_eos_raw[sel]).to(device=dev, dtype=torch.float32)
        out[st:en] = head.forward_from_means(mh, af, he).float().cpu().numpy()
    return out


def train_pangram_lp_stage_a(
    cache: pld.FrozenHLastCache,
    nat_train_local: np.ndarray,
    split: V3PangramSplit,
    crop_view_of: Optional[np.ndarray],
    crop_weight_share: float = 0.35,
    epochs: int = 24,
    batch_size: int = 512,
    lr: float = 2.0e-3,
    weight_decay: float = 3.0e-2,
    eos_weight: float = 0.35,
    readout_mode: str = "pooled_plus_eos",
    device: str | torch.device = "cuda",
    seed: int = SEED,
) -> Tuple[pld.UniversalPangramReadout, float, Dict[str, float]]:
    """Fit exact `UniversalPangramReadout` (`w_gate == 0` or `eos_only`) on cached frozen `H_last`
    using the exact `v3` sample weights, crop views, and `compute_v27_tail_loss`, selecting best OOB epoch.
    """
    dev = torch.device(device)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.RandomState(seed)

    mu_aa, rms_tok, mu_eos, rms_eos = pld.fit_fold_calibration_from_hlast_cache(cache, nat_train_local)
    eos_drop = 0.15 if readout_mode == "eos_only" else 0.25
    head = pld.UniversalPangramReadout(
        d_emb=cache.d_emb,
        eos_weight=eos_weight,
        eos_dropout=eos_drop,
        readout_mode=readout_mode,
    ).to(dev)
    head.set_fold_natural_stats(mu_aa, rms_tok, mu_eos, rms_eos)
    # Keep w_gate frozen at 0 during Stage-A LP so summary-mean forward == token-level forward to float32 precision!
    head.w_gate.weight.requires_grad_(False)

    views_tr, y_tr, w_tr, st_tr = v27.augment_with_crop_views_weights_and_strata(
        split.canon_global,
        split.y_canon,
        split.w_canon,
        split.st_canon,
        crop_view_of,
        conserve_parent_weight=True,
        crop_weight_share=crop_weight_share,
    )
    N = len(views_tr)
    mh_all = torch.from_numpy(cache.mean_h_raw[views_tr]).to(device=dev, dtype=torch.float32)
    af_all = torch.from_numpy(cache.aa_freq[views_tr]).to(device=dev, dtype=torch.float32)
    he_all = torch.from_numpy(cache.h_eos_raw[views_tr]).to(device=dev, dtype=torch.float32)
    y_t = torch.from_numpy(y_tr).to(device=dev, dtype=torch.float32)
    w_t = torch.from_numpy(w_tr).to(device=dev, dtype=torch.float32)
    st_t = torch.from_numpy(st_tr).to(device=dev, dtype=torch.long)

    decay_params = [p for p in (head.w_cls.weight, head.w_eos.weight) if p.requires_grad]
    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "lr": lr, "weight_decay": weight_decay},
            {"params": [head.w_cls.bias], "lr": lr, "weight_decay": 0.0},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.10)
    tracker = hd27.StratumNatQuantileTracker(
        maxlen_per_stratum=1024, quantile=0.985, init_tau=1.5, max_syn_tau=4.5, max_nat_tau=4.0
    )

    has_oob = len(split.oob_val_nat_global) > 0 and len(split.oob_val_syn_global) > 0
    snaps: List[Tuple[float, int, float, Dict[str, float], Dict[str, torch.Tensor]]] = []

    for ep_i in range(epochs):
        head.train()
        perm = torch.from_numpy(rng.permutation(N)).to(device=dev, dtype=torch.long)
        for st in range(0, N, batch_size):
            sel = perm[st : st + batch_size]
            opt.zero_grad(set_to_none=True)
            s_seq = head.forward_from_means(mh_all[sel], af_all[sel], he_all[sel])
            by = y_t[sel]
            bw = w_t[sel]
            bst = st_t[sel]
            tracker.record_microbatch_detached(s_seq, by, bst)
            loss = hd27.compute_v27_tail_loss(
                s_seq,
                by,
                tau_syn_base=tracker.effective_syn_tau(),
                tau_nat_base=tracker.nat_tau_tensor(bst, dev),
                sample_weights=bw,
            )
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            opt.step()
            tracker.step_update()
        sched.step()

        ep_1 = ep_i + 1
        if has_oob and ep_1 >= min(3, epochs):
            sn = predict_pangram_lp_cache(head, cache, split.oob_val_nat_global, device=dev)
            ss = predict_pangram_lp_cache(head, cache, split.oob_val_syn_global, device=dev)
            m_ep = v27.compute_oob_val_metrics_v27(
                sn, ss, split.oob_val_syn_cell_ids, split.oob_val_nat_strata, split.oob_val_syn_is_hard
            )
            sd_cpu = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            snaps.append((float(m_ep["oob_score"]), ep_1, float(tracker.effective_syn_tau()), m_ep, sd_cpu))

    best_m: Dict[str, float] = {}
    final_tau = float(tracker.effective_syn_tau())
    if snaps:
        snaps.sort(key=lambda x: (x[0], x[1]), reverse=True)
        _, best_ep, final_tau, best_m, best_sd = snaps[0]
        head.load_state_dict({k: v.to(dev) for k, v in best_sd.items()}, strict=True)
        head.best_oob_epoch_ = int(best_ep)  # type: ignore[attr-defined]
    else:
        head.best_oob_epoch_ = epochs  # type: ignore[attr-defined]

    # Re-enable w_gate gradient in pooled mode so Stage-B Attention-LoRA + readout can adapt residue gating jointly!
    if readout_mode != "eos_only":
        head.w_gate.weight.requires_grad_(True)
    head.eval()
    return head, final_tau, best_m


def reverse_view_spec(sp: Tuple[str, str, int]) -> Tuple[str, str, int]:
    """Reverse `(s_esm, s_int, tok_off)` to C->N orientation while preserving exact interior alignment."""
    s_esm, s_int, tok_off = sp
    s_esm_r = s_esm[::-1]
    s_int_r = s_int[::-1]
    buf_c = max(0, len(s_esm) - (tok_off - 1) - len(s_int))
    tok_off_r = 1 + buf_c
    return s_esm_r, s_int_r, tok_off_r


def sample_epoch_reverse_flags(
    n_samples: int,
    pair_edges_canon: Optional[np.ndarray],
    rev_prob: float,
    rng: np.random.RandomState,
) -> np.ndarray:
    """Sample per-epoch C->N reversal flags (`rev_prob=0.5` for Tranception) while keeping matched
    `(pos, neg)` pairs synchronized on orientation (many-to-one safe).
    """
    rev = np.zeros(n_samples, dtype=bool)
    if rev_prob <= 0.0 or n_samples == 0:
        return rev

    handled = np.zeros(n_samples, dtype=bool)
    nat_rev: Dict[int, bool] = {}
    if pair_edges_canon is not None and len(pair_edges_canon) > 0:
        for r_p, r_n in pair_edges_canon:
            rp, rn = int(r_p), int(r_n)
            if rn not in nat_rev:
                use_r = bool(rng.rand() < rev_prob)
                nat_rev[rn] = use_r
                rev[rn] = use_r
                handled[rn] = True
            if not handled[rp]:
                rev[rp] = nat_rev[rn]
                handled[rp] = True

    for i in range(n_samples):
        if not handled[i] and rng.rand() < rev_prob:
            rev[i] = True
    return rev


@torch.no_grad()
def predict_pangram_lora_detector(
    det: pld.PangramBackboneLoRADetector,
    view_specs: Sequence[Tuple[str, str, int]],
    eval_view_indices: np.ndarray,
    device: str | torch.device = "cuda",
    batch_size: int = 72,
    reverse: bool = False,
    bidirectional_avg: bool = False,
) -> np.ndarray:
    if bidirectional_avg:
        s_fwd = predict_pangram_lora_detector(
            det, view_specs, eval_view_indices, device=device, batch_size=batch_size, reverse=False, bidirectional_avg=False
        )
        s_rev = predict_pangram_lora_detector(
            det, view_specs, eval_view_indices, device=device, batch_size=batch_size, reverse=True, bidirectional_avg=False
        )
        return (0.5 * (s_fwd + s_rev)).astype(np.float32)

    det.set_mode_train(False)
    N = len(eval_view_indices)
    if N == 0:
        return np.empty(0, dtype=np.float32)
    out = np.zeros(N, dtype=np.float32)
    order = np.argsort([len(view_specs[int(eval_view_indices[i])][0]) for i in range(N)])[::-1]
    for st in range(0, N, batch_size):
        ord_sel = order[st : st + batch_size]
        if reverse:
            b_specs = [reverse_view_spec(view_specs[int(eval_view_indices[i])]) for i in ord_sel]
            rev_flags: Optional[List[bool]] = [True] * len(b_specs)
        else:
            b_specs = [view_specs[int(eval_view_indices[i])] for i in ord_sel]
            rev_flags = None
        s_seq = det.forward_batch_specs(b_specs, device=device, reverse_flags=rev_flags)
        out[ord_sel] = s_seq.float().cpu().numpy()
    return out


def sample_epoch_view_indices(
    canon_global: np.ndarray,
    crop_view_of: Optional[np.ndarray],
    pair_edges_canon: Optional[np.ndarray],
    crop_prob: float,
    rng: np.random.RandomState,
) -> np.ndarray:
    """Sample per-epoch canonical vs construct-cropped view indices (`crop_prob=0.35`) while keeping
    matched `(pos, neg)` pairs synchronized when both members have crop views and handling many-to-one
    shared naturals safely (always indexing `crop_view_of` with canonical indices `canon_global`).
    """
    canon = np.asarray(canon_global, dtype=np.int64)
    views = canon.copy()
    if crop_view_of is None or crop_prob <= 0.0 or len(views) == 0:
        return views

    handled = np.zeros(len(views), dtype=bool)
    nat_cropped: Dict[int, bool] = {}
    if pair_edges_canon is not None and len(pair_edges_canon) > 0:
        for r_p, r_n in pair_edges_canon:
            rp, rn = int(r_p), int(r_n)
            cp = int(crop_view_of[canon[rp]])
            cn = int(crop_view_of[canon[rn]])

            # Decide each shared matched natural's crop state at most once so subsequent
            # edges sharing `rn` stay synchronized and never re-index `crop_view_of` with a crop ID.
            if rn not in nat_cropped:
                use_n = bool(cn >= 0 and rng.rand() < crop_prob)
                nat_cropped[rn] = use_n
                if use_n:
                    views[rn] = cn
                handled[rn] = True

            if not handled[rp]:
                if cp >= 0 and cn >= 0:
                    if nat_cropped[rn]:
                        views[rp] = cp
                elif cp >= 0:
                    if rng.rand() < crop_prob:
                        views[rp] = cp
                handled[rp] = True

    for i in range(len(views)):
        if handled[i]:
            continue
        ci = int(crop_view_of[canon[i]])
        if ci >= 0 and rng.rand() < crop_prob:
            views[i] = ci
    return views


def _crop_view_spec_dynamic(
    spec: Tuple[str, str, int],
    extra_n: int,
    extra_c: int,
) -> Tuple[str, str, int]:
    """Dynamically crop a canonical `(s_esm, s_int, tok_off)` pre_esm spec by `(extra_n, extra_c)`,
    clamping proportionally so `len(s_int_crop) >= 50` while preserving exact `ROPE_BUF` alignment."""
    s_esm, s_int, tok_off = spec
    l_int = len(s_int)
    if l_int < 95 or (extra_n <= 0 and extra_c <= 0):
        return spec
    max_extra = max(0, l_int - 50)
    en, ec = int(extra_n), int(extra_c)
    if en + ec > max_extra and (en + ec) > 0:
        scale = max_extra / float(en + ec)
        en = int(math.floor(en * scale))
        ec = int(math.floor(ec * scale))
    if en <= 0 and ec <= 0:
        return spec
    s_esm_c = s_esm[en : len(s_esm) - ec if ec > 0 else len(s_esm)]
    s_int_c = s_int[en : l_int - ec if ec > 0 else l_int]
    if len(s_int_c) < 50 or len(s_esm_c) < len(s_int_c):
        return spec
    return (s_esm_c, s_int_c, tok_off)


def build_epoch_dynamic_view_specs(
    canon_global: np.ndarray,
    view_specs: Sequence[Tuple[str, str, int]],
    pair_edges_canon: Optional[np.ndarray],
    crop_prob: float,
    rng: np.random.RandomState,
    crop_jitter_n_max: int = 60,
    crop_jitter_c_max: int = 35,
) -> List[Tuple[str, str, int]]:
    """Build per-epoch Stage-B `view_specs` with true `crop_prob` (no double-Bernoulli attenuation
    against Stage-A's load-time 35% cache) and 100% matched-pair synchronized `(extra_n, extra_c)`."""
    canon = np.asarray(canon_global, dtype=np.int64)
    out: List[Tuple[str, str, int]] = [view_specs[int(g)] for g in canon]
    if crop_prob <= 0.0 or len(out) == 0:
        return out

    n_lo = min(10, crop_jitter_n_max)
    c_lo = min(5, crop_jitter_c_max)

    def _draw_crop() -> Tuple[bool, int, int]:
        if rng.rand() >= crop_prob:
            return False, 0, 0
        return True, int(rng.randint(n_lo, crop_jitter_n_max + 1)), int(rng.randint(c_lo, crop_jitter_c_max + 1))

    handled = np.zeros(len(out), dtype=bool)
    nat_draw: Dict[int, Tuple[bool, int, int]] = {}
    if pair_edges_canon is not None and len(pair_edges_canon) > 0:
        for r_p, r_n in pair_edges_canon:
            rp, rn = int(r_p), int(r_n)
            if rn not in nat_draw:
                nat_draw[rn] = _draw_crop()
                do_c, en, ec = nat_draw[rn]
                if do_c:
                    out[rn] = _crop_view_spec_dynamic(out[rn], en, ec)
                handled[rn] = True
            if not handled[rp]:
                do_c, en, ec = nat_draw[rn]
                if do_c:
                    out[rp] = _crop_view_spec_dynamic(out[rp], en, ec)
                handled[rp] = True

    for i in range(len(out)):
        if handled[i]:
            continue
        do_c, en, ec = _draw_crop()
        if do_c:
            out[i] = _crop_view_spec_dynamic(out[i], en, ec)
    return out


@dataclass
class PangramEpochSnapshot:
    epoch_1idx: int
    train_loss: float
    train_tau_obs: float
    eff_syn_tau: float
    eff_nat_tau: float
    b_attn_norm: float
    oob_metrics: Dict[str, float]
    oob_nat_logits: np.ndarray
    stage_b_state: Dict[str, Any]


@dataclass
class PangramLoRATrainResult:
    init_head_sd: Dict[str, torch.Tensor]
    live_init_oob_metrics: Dict[str, float]
    live_init_oob_nat_logits: np.ndarray
    epoch_snapshots: List[PangramEpochSnapshot]
    best_epoch_1idx: int
    wise_grid_results: List[Dict[str, Any]]
    best_wise_spec: Dict[str, Any]
    bestep_spectrum: Dict[str, float]


def train_pangram_attn_lora(
    det: pld.PangramBackboneLoRADetector,
    init_head: pld.UniversalPangramReadout,
    init_tau_nat: float,
    view_specs: Sequence[Tuple[str, str, int]],
    split: V3PangramSplit,
    crop_view_of: Optional[np.ndarray],
    crop_prob: float = 0.35,
    rev_prob: float = 0.0,
    bidirectional_eval: bool = False,
    epochs: int = 3,
    micro_batch_size: int = 40,
    effective_batch_size: int = 256,
    eval_batch_size: int = 72,
    attn_lora_lr: float = 1.2e-4,
    attn_lora_wd: float = 0.05,
    early_lr_mult: float = 0.50,
    head_lr: float = 2.5e-5,
    head_wd: float = 0.03,
    wise_alphas: Sequence[float] = DEFAULT_WISE_ALPHAS,
    device: str | torch.device = "cuda",
    seed: int = SEED,
    log_prefix: str = "",
) -> PangramLoRATrainResult:
    """End-to-end Stage-B `LP-FT` trainer for `PangramBackboneLoRADetector` (`q, k, v, o` LoRA, zero FFN)
    with OOB-anchored `StratumNatQuantileTracker`, length-bucketed co-batched matched-family pairs,
    and full all-epoch `WiSE-FT` selection on `<25%-ID` OOB `cb_pAUC@2%`.
    """
    dev = torch.device(device)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.RandomState(seed)

    # Reset LoRA adapters cleanly to exact zero (B=0) and load LP-initialized head
    for _, unit in pld.iter_pangram_lora_units(det.backbone):
        unit.reset_lora_zero()
    init_head_sd = {k: v.detach().cpu().clone() for k, v in init_head.state_dict().items()}
    det.head.load_state_dict({k: v.to(dev) for k, v in init_head_sd.items()}, strict=True)
    det.set_wise_scale_mult(1.0)

    param_groups = det.build_layerwise_lora_param_groups(
        attn_lr=attn_lora_lr,
        attn_wd=attn_lora_wd,
        early_lr_mult=early_lr_mult,
    )
    head_decay = [p for p in (det.head.w_cls.weight, det.head.w_gate.weight, det.head.w_eos.weight) if p.requires_grad]
    head_nodecay = [p for p in (det.head.w_cls.bias,) if p.requires_grad]
    if not det.freeze_head_completely:
        if head_decay:
            param_groups.append({"params": head_decay, "lr": head_lr, "weight_decay": head_wd})
        if head_nodecay:
            param_groups.append({"params": head_nodecay, "lr": head_lr, "weight_decay": 0.0})

    all_trainable = [p for g in param_groups for p in g["params"] if p.requires_grad]
    assert len(all_trainable) > 0, "No trainable parameters in PangramBackboneLoRADetector!"
    opt = torch.optim.AdamW(param_groups)

    N = len(split.canon_global)
    use_paired = split.pair_edges_canon is not None and len(split.pair_edges_canon) > 0
    if use_paired:
        assert split.pair_edges_canon is not None
        p_r0, _, _, _, u_r0, _ = hd27._prepare_paired_units(
            N, split.pair_edges_canon, split.pair_neg_weights_canon, split.w_canon
        )
        n_eff_ep = max(1, 2 * len(p_r0) + len(u_r0))
    else:
        n_eff_ep = max(1, N)

    grad_accum = max(1, (effective_batch_size + micro_batch_size - 1) // micro_batch_size)
    micro_steps_per_ep = max(1, (n_eff_ep + micro_batch_size - 1) // micro_batch_size)
    opt_steps_per_ep = max(1, (micro_steps_per_ep + grad_accum - 1) // grad_accum)
    total_opt_steps = max(2, epochs * opt_steps_per_ep)
    warmup_steps = max(1, int(round(0.14 * total_opt_steps)))

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return 0.12 + 0.88 * float(step_idx + 1) / float(warmup_steps)
        prog = float(step_idx - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    has_oob = len(split.oob_val_nat_global) > 0 and len(split.oob_val_syn_global) > 0
    tracker = hd27.StratumNatQuantileTracker(
        maxlen_per_stratum=1024,
        quantile=0.985,
        init_tau=float(init_tau_nat),
        tau_floor=None if has_oob else float(init_tau_nat),
        nat_tau_floor=None if has_oob else float(init_tau_nat),
        freeze_train_updates=True,
    )
    n_oob_syn = len(split.oob_val_syn_global)
    oob_cat = (
        np.concatenate([split.oob_val_syn_global, split.oob_val_nat_global])
        if has_oob
        else np.empty(0, dtype=np.int64)
    )

    # Live alpha=0.0 OOB evaluation & OOB tau_nat anchor lock BEFORE Epoch 1
    if has_oob:
        s_oob_0 = predict_pangram_lora_detector(
            det, view_specs, oob_cat, device=dev, batch_size=eval_batch_size, bidirectional_avg=bidirectional_eval
        )
        s_oob_s0, s_oob_n0 = s_oob_0[:n_oob_syn], s_oob_0[n_oob_syn:]
        live_init_m = v27.compute_oob_val_metrics_v27(
            s_oob_n0, s_oob_s0, split.oob_val_syn_cell_ids, split.oob_val_nat_strata, split.oob_val_syn_is_hard
        )
        tracker.update_from_oob_nat(s_oob_n0, split.oob_val_nat_strata, lock_nat_anchor=True)
    else:
        s_oob_n0 = np.empty(0, dtype=np.float32)
        live_init_m = v27.compute_oob_val_metrics_v27(s_oob_n0, s_oob_n0)

    if log_prefix:
        print(
            f"{log_prefix} live alpha=0.0 LP-init | oob_cb_pauc2={live_init_m['oob_cb_pauc2']:.4f} "
            f"oob@1%={live_init_m['oob_tpr1']*100:.2f}% oob_q99={live_init_m['oob_nat_q99']:+.2f} "
            f"tau_anchor={tracker.effective_nat_tau():+.2f}",
            flush=True,
        )

    epoch_snaps: List[PangramEpochSnapshot] = []
    for ep_i in range(epochs):
        t_ep = time.time()
        det.set_mode_train(True)
        opt.zero_grad(set_to_none=True)

        ep_specs = build_epoch_dynamic_view_specs(
            split.canon_global, view_specs, split.pair_edges_canon, crop_prob, rng
        )
        ep_rev = sample_epoch_reverse_flags(N, split.pair_edges_canon, rev_prob, rng)
        ep_lens = np.array([len(sp[0]) for sp in ep_specs], dtype=np.int32)

        if use_paired:
            assert split.pair_edges_canon is not None
            mbs = hd27.build_paired_length_bucketed_microbatches(
                n_samples=N,
                pair_edges=split.pair_edges_canon,
                pair_neg_weights=split.pair_neg_weights_canon,
                sample_weights=split.w_canon,
                seq_lens=ep_lens,
                micro_batch_size=micro_batch_size,
                rng=rng,
            )
        else:
            # Length-bucketed mega-batches conserving exact weights
            n_mb_tot = max(1, (N + micro_batch_size - 1) // micro_batch_size)
            n_mega = max(1, (n_mb_tot + 7) // 8)
            perm = rng.permutation(N)
            mbs = []
            for mg in np.array_split(perm, n_mega):
                if len(mg) == 0:
                    continue
                mg_s = mg[np.argsort(ep_lens[mg])[::-1]]
                k_c = max(1, (len(mg_s) + micro_batch_size - 1) // micro_batch_size)
                sub_l = [
                    (ch.astype(np.int64), split.w_canon[ch].astype(np.float32), 0, np.empty(0, dtype=np.float32))
                    for ch in np.array_split(mg_s, k_c)
                    if len(ch) > 0
                ]
                rng.shuffle(sub_l)
                mbs.extend(sub_l)

        loss_sum, w_sum = 0.0, 0.0
        n_mbs = len(mbs)
        win_w_sum = 1.0
        for mb_i, (sel_rows, bw_np, _n_pairs_b, _wp_np) in enumerate(mbs):
            if mb_i % grad_accum == 0:
                win_end = min(n_mbs, mb_i + grad_accum)
                win_w_sum = max(1e-6, sum(float(np.sum(mbs[j][1])) for j in range(mb_i, win_end)))

            b_specs = [
                reverse_view_spec(ep_specs[int(r)])
                if ep_rev[int(r)]
                else ep_specs[int(r)]
                for r in sel_rows
            ]
            b_rev_flags = [bool(ep_rev[int(r)]) for r in sel_rows] if rev_prob > 0.0 else None
            by = torch.from_numpy(split.y_canon[sel_rows]).to(device=dev, dtype=torch.float32)
            bw = torch.from_numpy(bw_np).to(device=dev, dtype=torch.float32)
            bst = torch.from_numpy(split.st_canon[sel_rows]).to(device=dev, dtype=torch.long)

            s_seq = det.forward_batch_specs(b_specs, device=dev, reverse_flags=b_rev_flags)
            tracker.record_microbatch_detached(s_seq, by, bst)
            loss_raw = hd27.compute_v27_tail_loss(
                s_seq,
                by,
                tau_syn_base=tracker.effective_syn_tau(),
                tau_nat_base=tracker.nat_tau_tensor(bst, dev),
                sample_weights=bw,
            )

            # Exact sample-weight-conserving gradient accumulation across variable-weight microbatches:
            # `loss_raw` is already normalized by `bw_s`, so scaling by `bw_s / win_w_sum` yields the exact
            # weighted mean over the full accumulated optimizer step window.
            is_step = ((mb_i + 1) % grad_accum == 0) or ((mb_i + 1) == n_mbs)
            bw_s = float(np.sum(bw_np))
            (loss_raw * (bw_s / win_w_sum)).backward()

            loss_sum += float(loss_raw.detach().item()) * bw_s
            w_sum += bw_s

            if is_step:
                nn.utils.clip_grad_norm_(all_trainable, 1.5)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                tracker.step_update()

        ep_loss = loss_sum / max(1e-6, w_sum)
        ep_1 = ep_i + 1

        if has_oob:
            s_oob = predict_pangram_lora_detector(
                det, view_specs, oob_cat, device=dev, batch_size=eval_batch_size, bidirectional_avg=bidirectional_eval
            )
            s_oob_s, s_oob_n = s_oob[:n_oob_syn], s_oob[n_oob_syn:]
            m_oob = v27.compute_oob_val_metrics_v27(
                s_oob_n, s_oob_s, split.oob_val_syn_cell_ids, split.oob_val_nat_strata, split.oob_val_syn_is_hard
            )
            tracker.update_from_oob_nat(s_oob_n, split.oob_val_nat_strata, lock_nat_anchor=True)
        else:
            s_oob_n = np.empty(0, dtype=np.float32)
            m_oob = live_init_m

        spec_ep = pld.summarize_pangram_lora_spectrum(det.backbone)
        st_b = det.extract_stage_b_state_dict()
        epoch_snaps.append(
            PangramEpochSnapshot(
                epoch_1idx=ep_1,
                train_loss=ep_loss,
                train_tau_obs=float(tracker.train_tau_obs),
                eff_syn_tau=float(tracker.effective_syn_tau()),
                eff_nat_tau=float(tracker.effective_nat_tau()),
                b_attn_norm=float(spec_ep["b_attn_norm"]),
                oob_metrics=m_oob,
                oob_nat_logits=s_oob_n,
                stage_b_state=st_b,
            )
        )
        if log_prefix:
            print(
                f"{log_prefix} ep {ep_1}/{epochs} | loss={ep_loss:.4f} | "
                f"tau(syn={tracker.effective_syn_tau():+.2f},nat={tracker.effective_nat_tau():+.2f},tr={tracker.train_tau_obs:+.2f}) | "
                f"oob_q99={m_oob['oob_nat_q99']:+.2f} cb_pauc2={m_oob['oob_cb_pauc2']:.4f} "
                f"oob@1%={m_oob['oob_tpr1']*100:.2f}% score={m_oob['oob_score']:.4f} | "
                f"||dW_attn||={spec_ep['b_attn_norm']:.2f} erank={spec_ep['erank']:.2f} | {time.time() - t_ep:.1f}s",
                flush=True,
            )

    # Select leak-free `bestep` on OOB `oob_score`
    best_snap = max(epoch_snaps, key=lambda s: (s.oob_metrics["oob_score"], s.epoch_1idx))
    best_ep_1idx = best_snap.epoch_1idx

    # Evaluate WiSE-FT grid across `best_snap` AND `final_snap` (plus `alpha=0.0` baseline)
    wise_grid: List[Dict[str, Any]] = [
        {
            "epoch_1idx": 0,
            "alpha": 0.0,
            "tag": "0.00 (LP-init)",
            "oob_metrics": live_init_m,
            "oob_nat_logits": s_oob_n0,
        }
    ]
    cand_eps = sorted({best_ep_1idx, epoch_snaps[-1].epoch_1idx})
    snap_by_ep = {s.epoch_1idx: s for s in epoch_snaps}
    for ep_c in cand_eps:
        sn_c = snap_by_ep[ep_c]
        for a_val in wise_alphas:
            det.apply_wise_interpolation(init_head_sd, sn_c.stage_b_state, alpha=float(a_val))
            if has_oob:
                sw = predict_pangram_lora_detector(
                    det, view_specs, oob_cat, device=dev, batch_size=eval_batch_size, bidirectional_avg=bidirectional_eval
                )
                sw_s, sw_n = sw[:n_oob_syn], sw[n_oob_syn:]
                mw = v27.compute_oob_val_metrics_v27(
                    sw_n, sw_s, split.oob_val_syn_cell_ids, split.oob_val_nat_strata, split.oob_val_syn_is_hard
                )
            else:
                sw_n = np.empty(0, dtype=np.float32)
                mw = sn_c.oob_metrics
            wise_grid.append(
                {
                    "epoch_1idx": ep_c,
                    "alpha": float(a_val),
                    "tag": f"ep{ep_c}@{a_val:.2f}",
                    "oob_metrics": mw,
                    "oob_nat_logits": sw_n,
                }
            )
        wise_grid.append(
            {
                "epoch_1idx": ep_c,
                "alpha": 1.0,
                "tag": f"ep{ep_c}@1.00",
                "oob_metrics": sn_c.oob_metrics,
                "oob_nat_logits": sn_c.oob_nat_logits,
            }
        )

    best_wise = max(wise_grid, key=lambda d: (float(d["oob_metrics"]["oob_score"]), float(d["alpha"])))
    det.load_stage_b_state_dict(best_snap.stage_b_state, scale_mult=1.0)
    bestep_spec = pld.summarize_pangram_lora_spectrum(det.backbone)

    if log_prefix:
        print(
            f"{log_prefix} OOB selection: bestep=ep{best_ep_1idx} "
            f"(cb_pauc2={best_snap.oob_metrics['oob_cb_pauc2']:.4f}, score={best_snap.oob_metrics['oob_score']:.4f}) | "
            f"bestwise={best_wise['tag']} "
            f"(cb_pauc2={best_wise['oob_metrics']['oob_cb_pauc2']:.4f}, score={best_wise['oob_metrics']['oob_score']:.4f})",
            flush=True,
        )

    return PangramLoRATrainResult(
        init_head_sd=init_head_sd,
        live_init_oob_metrics=live_init_m,
        live_init_oob_nat_logits=s_oob_n0,
        epoch_snapshots=epoch_snaps,
        best_epoch_1idx=best_ep_1idx,
        wise_grid_results=wise_grid,
        best_wise_spec=best_wise,
        bestep_spectrum=bestep_spec,
    )


# =============================================================================
# 3. Dataset Loader (Exact `v3` `global_idx` Order, Zero Viral/Pilot Touch)
# =============================================================================

@dataclass
class V3BenchmarkDataset:
    cells: Dict[str, base.CellSeqData]
    nat: base.NatSeqData
    clean_names: List[str]
    all_seqs: List[str]
    nat_global_idx: np.ndarray
    nat_strata_ids_all: np.ndarray
    cell_global_offsets: Dict[str, np.ndarray]
    n_locked_benchmark: int
    w55_pools: Dict[str, Any]
    w55_cell_names: List[str]
    w55_mine_offsets_clean: Dict[str, np.ndarray]
    w55_eval_offsets: Dict[str, np.ndarray]
    w55_all_eval_global: np.ndarray
    w55_clean_mask_cov80: np.ndarray
    aux_nat_offsets_clean: Dict[str, np.ndarray]
    wave6_offsets_clean: Dict[str, np.ndarray]
    wave7_offsets_clean: Dict[str, np.ndarray]
    wave71_offsets_clean: Dict[str, np.ndarray]
    matched_family_catalog: v27.MatchedFamilyCatalog
    view_specs: List[Tuple[str, str, int]]
    crop_view_of: np.ndarray
    nat_folds: List[Tuple[np.ndarray, np.ndarray]]
    syn_folds: Dict[str, List[Tuple[np.ndarray, np.ndarray]]]
    v4_dataset: Optional[Any] = None
    v4_oob_shards: int = 1


def load_v4_as_benchmark_dataset(args: argparse.Namespace) -> V3BenchmarkDataset:
    """Load unified jointly <25%-ID-clustered `v4` split (`round2/v4_split/`) into a drop-in
    `V3BenchmarkDataset` wrapper so every backbone worker, frozen probe, LoRA trainer, and
    aggregator uses byte-for-byte identical v4 rows, weights, OOB shards, and test folds.
    """
    v4_dir = Path(args.v4_split_dir)
    if str(v4_dir) not in sys.path:
        sys.path.insert(0, str(v4_dir))
    import v4_split_loader as v4l  # noqa: E402

    v4ds = v4l.load_v4_dataset(
        v4_dir,
        prepare_views=True,
        crop_jitter_prob=float(args.crop_jitter_prob),
        seed=SEED,
        verify_provenance=True,
    )
    oob_shards_cnt = int(getattr(args, "v4_oob_shards", 1))
    if not bool(getattr(args, "skip_split_gate", False)):
        from pre_gpu_split_gate import run_pre_gpu_split_gate  # noqa: E402

        run_pre_gpu_split_gate(
            split_dir=v4_dir,
            ds=v4ds,
            require_recorded_provenance=True,
            oob_shards_count=oob_shards_cnt,
            run_adversarial=False,
            quiet=False,
        )
    assert v4ds.view_specs is not None and v4ds.crop_view_of is not None, (
        "Shootout training/eval requires `prepare_views=True` (`pre_esm` construct-normalized views)!"
    )
    # All `bg_nat` occupy the contiguous prefix `0 .. n_bg_nat - 1`
    bg_nat_idx = np.array([i for i, r in enumerate(v4ds.roles) if r == "bg_nat"], dtype=np.int64)
    assert len(bg_nat_idx) > 0 and np.array_equal(bg_nat_idx, np.arange(len(bg_nat_idx), dtype=np.int64)), (
        "v4 bg_nat rows must form a contiguous prefix starting at 0!"
    )
    nat_seqs = [v4ds.all_seqs[i] for i in bg_nat_idx.tolist()]
    nat_strata = [v4ds.nat_strata[i] for i in bg_nat_idx.tolist()]
    st_idx_map: Dict[str, List[int]] = defaultdict(list)
    for local_i, st_nm in enumerate(nat_strata):
        st_idx_map[st_nm].append(local_i)
    nat_obj = base.NatSeqData(
        seqs=nat_seqs,
        strata=nat_strata,
        stratum_indices={k: np.array(v, dtype=np.int64) for k, v in st_idx_map.items()},
    )

    clean_names = list(v4ds.cell_names)
    cells_map: Dict[str, base.CellSeqData] = {}
    cell_global_offsets: Dict[str, np.ndarray] = {}
    syn_folds: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}
    n_folds = int(v4ds.metadata["n_folds"])
    oob_shards_cnt = int(getattr(args, "v4_oob_shards", 1))

    from grand_pooled_benchmark import CellSpec  # noqa: E402

    for cname in clean_names:
        offs = np.array([i for i, r in enumerate(v4ds.roles) if r == "syn" and v4ds.cells[i] == cname], dtype=np.int64)
        cell_global_offsets[cname] = offs
        spec = CellSpec(
            name=cname,
            wave="V4",
            dir_rel=str(v4_dir.relative_to(REPO_ROOT)) if v4_dir.is_relative_to(REPO_ROOT) else str(v4_dir),
            arch=v4ds.cell_to_arch[cname],
            family=v4ds.cell_to_family[cname],
            conditioning=v4ds.cell_to_cond[cname],
            in_clean_pool=True,
        )
        cells_map[cname] = base.CellSeqData(
            spec=spec,
            seqs=[v4ds.all_seqs[int(g)] for g in offs],
            v1_count=0,
            w3_filtered=True,
        )
        f_list: List[Tuple[np.ndarray, np.ndarray]] = []
        for fi in range(n_folds):
            te_local = np.where(v4ds.folds[offs] == fi)[0].astype(np.int64)
            tr_local = np.where(v4ds.folds[offs] != fi)[0].astype(np.int64)
            f_list.append((tr_local, te_local))
        syn_folds[cname] = f_list

    nat_folds: List[Tuple[np.ndarray, np.ndarray]] = []
    for fi in range(n_folds):
        sp_fi = v4l.build_v4_split(v4ds, test_fold=fi, protocol="full", oob_shards_count=oob_shards_cnt)
        tr_nat_local = sp_fi.neg_canon_global[sp_fi.neg_canon_global < len(bg_nat_idx)].astype(np.int64)
        te_nat_local = sp_fi.test_nat_global.astype(np.int64)
        nat_folds.append((tr_nat_local, te_nat_local))

    return V3BenchmarkDataset(
        cells=cells_map,
        nat=nat_obj,
        clean_names=clean_names,
        all_seqs=v4ds.all_seqs,
        nat_global_idx=bg_nat_idx,
        nat_strata_ids_all=v4ds.nat_strata_ids[bg_nat_idx].copy(),
        cell_global_offsets=cell_global_offsets,
        n_locked_benchmark=len(v4ds.all_seqs),
        w55_pools={},
        w55_cell_names=[],
        w55_mine_offsets_clean={},
        w55_eval_offsets={},
        w55_all_eval_global=np.empty(0, dtype=np.int64),
        w55_clean_mask_cov80=np.empty(0, dtype=bool),
        aux_nat_offsets_clean={},
        wave6_offsets_clean={},
        wave7_offsets_clean={},
        wave71_offsets_clean={},
        matched_family_catalog=None,  # type: ignore[arg-type]
        view_specs=v4ds.view_specs or [],
        crop_view_of=v4ds.crop_view_of if v4ds.crop_view_of is not None else np.full(len(v4ds.all_seqs), -1, dtype=np.int64),
        nat_folds=nat_folds,
        syn_folds=syn_folds,
        v4_dataset=v4ds,
        v4_oob_shards=oob_shards_cnt,
    )


def load_benchmark_dataset(args: argparse.Namespace) -> V3BenchmarkDataset:
    if str(getattr(args, "split_version", "v3")).lower() == "v4":
        return load_v4_as_benchmark_dataset(args)
    return load_v3_dataset(args)


def load_v3_dataset(args: argparse.Namespace) -> V3BenchmarkDataset:
    nat_fasta = Path(args.natural_fasta)
    wave5_dir = Path(args.wave5_dir)
    wave55_dir = Path(args.wave55_dir)
    wave6_dir = Path(args.wave6_dir)
    wave7_dir = Path(args.wave7_dir)
    wave71_dir = Path(args.wave71_dir)
    aux_nat_path = Path(args.aux_natural_fasta)

    cells, nat = base.load_pertoken_benchmark_sequences(nat_fasta, wave5_dir=wave5_dir)
    clean_names = list(cells.keys())
    base.filter_wave3_near_nat_90(cells)

    seen_locked = set(nat.seqs)
    for cd in cells.values():
        seen_locked.update(cd.seqs)

    w55_pools = base.load_wave55_auxiliary_pool(wave55_dir, cells, holdout_frac=0.15, extra_seen=seen_locked)
    w55_cell_names = [c for _, c, _ in base.WAVE55_AUX_SPECS if c in w55_pools]
    seen_plus_w55 = set(seen_locked)
    for wp in w55_pools.values():
        seen_plus_w55.update(wp.mine_seqs)
        seen_plus_w55.update(wp.eval_seqs)

    caps_by_st, fb_cap = v26.parse_aux_nat_caps(v27.DEFAULT_V27_AUX_NAT_CAPS_STR, 1500)
    aux_nat_pools = v26.load_aux_natural_mining_pool_v26(
        aux_nat_path, caps_by_stratum=caps_by_st, fallback_cap=fb_cap, extra_seen=seen_plus_w55
    )
    aux_strata_names = list(aux_nat_pools.keys())
    seen_plus_aux = set(seen_plus_w55)
    for ap in aux_nat_pools.values():
        seen_plus_aux.update(ap.seqs)

    wave6_pools = v26.load_wave6_training_pool(wave6_dir, cells=cells, cap_per_cell=0, extra_seen=seen_plus_aux)
    wave6_cell_names = list(wave6_pools.keys())
    seen_plus_w6 = set(seen_plus_aux)
    for p in wave6_pools.values():
        seen_plus_w6.update(p.mine_seqs)

    w7_keep = v27.load_ql_keep_manifest(Path(args.w7_protmamba_keep_manifest), default_cells=("protmamba_qlfix",))
    wave7_pools = v27.load_extra_wave_training_pool(
        wave7_dir, cells=cells, wave_tag="Wave7", cap_per_cell=0, extra_seen=seen_plus_w6, keep_shas_by_cell=w7_keep
    )
    wave7_cell_names = list(wave7_pools.keys())
    seen_plus_w7 = set(seen_plus_w6)
    for p in wave7_pools.values():
        seen_plus_w7.update(p.mine_seqs)

    w71_keep = v27.load_ql_keep_manifest(
        Path(args.w71_zymctrl_keep_manifest), default_cells=("zymctrl_base", "zymctrl_fulldist")
    )
    wave71_pools = v27.load_extra_wave_training_pool(
        wave71_dir, cells=cells, wave_tag="Wave71", cap_per_cell=0, extra_seen=seen_plus_w7, keep_shas_by_cell=w71_keep
    )
    wave71_cell_names = list(wave71_pools.keys())

    # Exact `global_idx` assembly matching `oof_predictions_v3.tsv` byte-for-byte
    all_seqs: List[str] = list(nat.seqs)
    nat_global_idx = np.arange(len(nat.seqs), dtype=np.int64)
    nat_strata_ids_all = np.array([v27.V27_STRATUM_TO_ID.get(str(st), -1) for st in nat.strata], dtype=np.int64)
    cell_global_offsets: Dict[str, np.ndarray] = {}
    cur = len(all_seqs)
    for name in clean_names:
        s_list = cells[name].seqs
        cell_global_offsets[name] = np.arange(cur, cur + len(s_list), dtype=np.int64)
        all_seqs.extend(s_list)
        cur += len(s_list)
    n_locked_benchmark = cur

    w55_mine_offsets: Dict[str, np.ndarray] = {}
    w55_eval_offsets: Dict[str, np.ndarray] = {}
    for cname in w55_cell_names:
        wp = w55_pools[cname]
        w55_mine_offsets[cname] = np.arange(cur, cur + len(wp.mine_seqs), dtype=np.int64)
        all_seqs.extend(wp.mine_seqs)
        cur += len(wp.mine_seqs)
        w55_eval_offsets[cname] = np.arange(cur, cur + len(wp.eval_seqs), dtype=np.int64)
        all_seqs.extend(wp.eval_seqs)
        cur += len(wp.eval_seqs)
    w55_all_eval_global = (
        np.concatenate([w55_eval_offsets[c] for c in w55_cell_names if len(w55_eval_offsets[c]) > 0])
        if w55_cell_names
        else np.empty(0, dtype=np.int64)
    )

    aux_nat_offsets: Dict[str, np.ndarray] = {}
    for st_n in aux_strata_names:
        ap = aux_nat_pools[st_n]
        aux_nat_offsets[st_n] = np.arange(cur, cur + len(ap.seqs), dtype=np.int64)
        all_seqs.extend(ap.seqs)
        cur += len(ap.seqs)

    wave6_offsets: Dict[str, np.ndarray] = {}
    for cname in wave6_cell_names:
        p6 = wave6_pools[cname]
        wave6_offsets[cname] = np.arange(cur, cur + len(p6.mine_seqs), dtype=np.int64)
        all_seqs.extend(p6.mine_seqs)
        cur += len(p6.mine_seqs)

    wave7_offsets: Dict[str, np.ndarray] = {}
    for cname in wave7_cell_names:
        p7 = wave7_pools[cname]
        wave7_offsets[cname] = np.arange(cur, cur + len(p7.mine_seqs), dtype=np.int64)
        all_seqs.extend(p7.mine_seqs)
        cur += len(p7.mine_seqs)

    wave71_offsets: Dict[str, np.ndarray] = {}
    for cname in wave71_cell_names:
        p71 = wave71_pools[cname]
        wave71_offsets[cname] = np.arange(cur, cur + len(p71.mine_seqs), dtype=np.int64)
        all_seqs.extend(p71.mine_seqs)
        cur += len(p71.mine_seqs)

    aux26_excl = v27.load_aux_v26_strict_exclusion_shas(Path(args.aux_v26_strict_excl_tsv), aux_nat_path)
    aux_nat_offsets_clean = {
        st_n: offs[np.array([seq_sha256(all_seqs[int(g)]) not in aux26_excl for g in offs], dtype=bool)]
        for st_n, offs in aux_nat_offsets.items()
    }

    mf_cat = v27.load_matched_family_catalog(Path(args.matched_family_pairs_tsv), Path(args.matched_family_nat_fasta))
    assert mf_cat is not None
    seq_to_aux_g: Dict[str, int] = {}
    for st_n in aux_strata_names:
        for ga in aux_nat_offsets_clean[st_n]:
            seq_to_aux_g.setdefault(all_seqs[int(ga)], int(ga))
    for n_sha in sorted(mf_cat.nat_sha_to_seq.keys()):
        n_seq = mf_cat.nat_sha_to_seq[n_sha]
        if n_seq in seq_to_aux_g:
            mf_cat.nat_sha_to_global[n_sha] = seq_to_aux_g[n_seq]
        else:
            mf_cat.nat_sha_to_global[n_sha] = cur
            all_seqs.append(n_seq)
            cur += 1

    w55_clean_cov80, _ = v27.load_w55_holdout_clean_masks(Path(args.w55_clean_manifest), all_seqs, w55_all_eval_global)
    assert w55_clean_cov80 is not None
    w55_excl_shas = v27.load_w55_train_leak_exclusions(Path(args.w55_train_excl_tsv))

    def _filt_excl(d_in: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        return {
            c: offs[np.array([seq_sha256(all_seqs[int(g)]) not in w55_excl_shas for g in offs], dtype=bool)]
            for c, offs in d_in.items()
        }

    w55_mine_clean = _filt_excl(w55_mine_offsets)
    w6_clean = _filt_excl(wave6_offsets)
    w7_clean = _filt_excl(wave7_offsets)
    w71_clean = _filt_excl(wave71_offsets)

    view_specs, crop_view_of = base.plan_two_view_inputs(
        all_seqs, trim_mode="pre_esm", crop_jitter_prob=float(args.crop_jitter_prob), seed=SEED
    )
    nat_folds = base.get_nat_folds(nat, n_folds=N_FOLDS_BENCH, seed=SEED)
    syn_folds = base.per_cell_folds(cells, clean_names, n_folds=N_FOLDS_BENCH, seed=SEED)

    return V3BenchmarkDataset(
        cells=cells,
        nat=nat,
        clean_names=clean_names,
        all_seqs=all_seqs,
        nat_global_idx=nat_global_idx,
        nat_strata_ids_all=nat_strata_ids_all,
        cell_global_offsets=cell_global_offsets,
        n_locked_benchmark=n_locked_benchmark,
        w55_pools=w55_pools,
        w55_cell_names=w55_cell_names,
        w55_mine_offsets_clean=w55_mine_clean,
        w55_eval_offsets=w55_eval_offsets,
        w55_all_eval_global=w55_all_eval_global,
        w55_clean_mask_cov80=w55_clean_cov80,
        aux_nat_offsets_clean=aux_nat_offsets_clean,
        wave6_offsets_clean=w6_clean,
        wave7_offsets_clean=w7_clean,
        wave71_offsets_clean=w71_clean,
        matched_family_catalog=mf_cat,
        view_specs=view_specs,
        crop_view_of=crop_view_of,
        nat_folds=nat_folds,
        syn_folds=syn_folds,
    )


def prepare_fold_or_loao_split(
    ds: V3BenchmarkDataset,
    fi: int = 0,
    exclude_arch: Optional[str] = None,
    mmseqs_threads: int = 16,
    seed_offset: int = 0,
) -> Tuple[V3PangramSplit, np.ndarray, np.ndarray, List[str], List[str], np.ndarray]:
    """Build `V3PangramSplit` + `(nat_tr_local, nat_te_local, te_cells, te_w55_cells, eval_global)`
    for either full Fold `fi` (`exclude_arch=None`) or zero-shot Mini-LOAO (`exclude_arch=<arch>`).
    Supports both legacy `v3` and unified jointly <25%-ID-clustered `v4` splits.
    """
    if ds.v4_dataset is not None:
        v4_dir = Path(ds.v4_dataset.split_dir)
        if str(v4_dir) not in sys.path:
            sys.path.insert(0, str(v4_dir))
        import v4_split_loader as v4l  # noqa: E402

        protos_meta = ds.v4_dataset.metadata.get("generalization_protocols", {})
        if exclude_arch is None:
            proto = "full"
        elif exclude_arch == "full" or exclude_arch.startswith("loao:") or exclude_arch in protos_meta:
            proto = exclude_arch
        else:
            proto = f"loao:{exclude_arch}"
        sp4 = v4l.build_v4_split(
            ds.v4_dataset, test_fold=fi, protocol=proto, oob_shards_count=int(ds.v4_oob_shards)
        )
        n_bg = len(ds.nat_global_idx)
        nat_tr = sp4.neg_canon_global[sp4.neg_canon_global < n_bg].astype(np.int64)
        nat_te = sp4.test_nat_global.astype(np.int64)
        te_cells = list(sp4.test_cells)
        te_w55_cells: List[str] = []
        syn_te_global = np.concatenate([sp4.test_syn_by_cell[c] for c in te_cells]) if te_cells else np.empty(0, dtype=np.int64)
        if exclude_arch is None:
            syn_te_crops = ds.crop_view_of[syn_te_global][ds.crop_view_of[syn_te_global] >= 0]
            nat_te_crops = ds.crop_view_of[nat_te][ds.crop_view_of[nat_te] >= 0]
            eval_global = np.concatenate([syn_te_global, nat_te, syn_te_crops, nat_te_crops])
        else:
            eval_global = np.concatenate([syn_te_global, nat_te])
        split_v3_compat = V3PangramSplit(
            pos_canon_global=sp4.pos_canon_global,
            pos_cnames=sp4.pos_cnames,
            neg_canon_global=sp4.neg_canon_global,
            neg_strata=sp4.neg_strata,
            canon_global=sp4.canon_global,
            y_canon=sp4.y_canon,
            w_canon=sp4.w_canon,
            st_canon=sp4.st_canon,
            pair_edges_canon=sp4.pair_edges_canon,
            pair_neg_weights_canon=sp4.pair_neg_weights_canon,
            oob_val_nat_global=sp4.oob_val_nat_global,
            oob_val_nat_strata=sp4.oob_val_nat_strata,
            oob_val_syn_global=sp4.oob_val_syn_global,
            oob_val_syn_cell_ids=sp4.oob_val_syn_cell_ids,
            oob_val_syn_is_hard=sp4.oob_val_syn_is_hard,
            oob_val_cell_names=sp4.oob_val_cell_names,
            oob_id_filter_stats={
                "oob_nat_before": int(len(sp4.oob_val_nat_global)),
                "oob_nat_dropped_id25": 0,
                "oob_syn_before": int(len(sp4.oob_val_syn_global)),
                "oob_syn_dropped_id25": 0,
            },
            n_matched_pairs=sp4.n_matched_pairs,
            n_matched_nat=sp4.n_matched_nat,
        )
        return split_v3_compat, nat_tr, nat_te, te_cells, te_w55_cells, eval_global

    nat_tr, nat_te = ds.nat_folds[fi]
    tr_cells = [c for c in ds.clean_names if ds.cells[c].spec.arch != exclude_arch]
    te_cells = (
        list(ds.clean_names)
        if exclude_arch is None
        else [c for c in ds.clean_names if ds.cells[c].spec.arch == exclude_arch]
    )

    rng_s = np.random.RandomState(SEED + (100 * fi if exclude_arch else 7 * fi))
    tr_sub = {c: ds.syn_folds[c][fi][0] for c in tr_cells}
    syn_tr_global = base.sample_weighted_cell_indices(
        tr_cells, ds.cells, ds.cell_global_offsets, 0, rng_s,
        subset_indices=tr_sub, sampling_mode="tiered", n_folds=N_FOLDS_BENCH,
    )
    anc_set = set(int(x) for x in syn_tr_global.tolist())
    anc_by_cell = {
        c: np.array([int(g) for g in ds.cell_global_offsets[c] if int(g) in anc_set], dtype=np.int64)
        for c in tr_cells
    }
    anc_by_cell = {c: a for c, a in anc_by_cell.items() if len(a) > 0}
    unsel_pb = {
        c: np.array([int(g) for g in ds.cell_global_offsets[c][tr_sub[c]] if int(g) not in anc_set], dtype=np.int64)
        for c in tr_cells
    }
    unsel_pb = {c: a for c, a in unsel_pb.items() if len(a) > 0}

    w55_elig = {
        c: ds.w55_mine_offsets_clean[c]
        for c in ds.w55_cell_names
        if ds.w55_pools[c].arch != exclude_arch
    }
    extra_waves_elig: Dict[str, np.ndarray] = {}
    for c in tr_cells:
        parts = [
            d_w[c]
            for d_w in (ds.wave6_offsets_clean, ds.wave7_offsets_clean, ds.wave71_offsets_clean)
            if c in d_w and len(d_w[c]) > 0
        ]
        if parts:
            extra_waves_elig[c] = parts[0] if len(parts) == 1 else np.concatenate(parts)

    syn_te_global = np.concatenate([ds.cell_global_offsets[c][ds.syn_folds[c][fi][1]] for c in te_cells])
    if exclude_arch is None:
        te_w55_cells = list(ds.w55_cell_names)
        w55_te_global = ds.w55_all_eval_global
        syn_te_crops = ds.crop_view_of[syn_te_global][ds.crop_view_of[syn_te_global] >= 0]
        nat_te_crops = ds.crop_view_of[ds.nat_global_idx[nat_te]][ds.crop_view_of[ds.nat_global_idx[nat_te]] >= 0]
        eval_global = np.concatenate(
            [syn_te_global, ds.nat_global_idx[nat_te], syn_te_crops, nat_te_crops, w55_te_global]
        )
        forb_syn_arrays = [syn_te_global, ds.w55_all_eval_global]
    else:
        te_w55_cells = [
            c for c in ds.w55_cell_names if ds.w55_pools[c].arch == exclude_arch and len(ds.w55_eval_offsets[c]) > 0
        ]
        w55_te_global = (
            np.concatenate([ds.w55_eval_offsets[c] for c in te_w55_cells])
            if te_w55_cells
            else np.empty(0, dtype=np.int64)
        )
        eval_global = np.concatenate([syn_te_global, ds.nat_global_idx[nat_te], w55_te_global])
        forb_syn_arrays = [
            np.concatenate([ds.cell_global_offsets[c] for c in te_cells]),
            ds.w55_all_eval_global,
        ]
        for c in ds.w55_cell_names:
            if ds.w55_pools[c].arch == exclude_arch:
                forb_syn_arrays.append(ds.w55_mine_offsets_clean[c])
        for d_w in (ds.wave6_offsets_clean, ds.wave7_offsets_clean, ds.wave71_offsets_clean):
            for c, arr in d_w.items():
                if ds.cells[c].spec.arch == exclude_arch:
                    forb_syn_arrays.append(arr)

    eval_parents: Set[str] = set(ds.matched_family_catalog.w55_holdout_nat_shas)
    for arr_s in forb_syn_arrays:
        for g_s in arr_s:
            s_sha = seq_sha256(ds.all_seqs[int(g_s)])
            n_sha = ds.matched_family_catalog.all_syn_sha_to_nat_sha.get(s_sha)
            if n_sha:
                eval_parents.add(n_sha)
            tk = ds.matched_family_catalog.all_syn_sha_to_tmpl.get(s_sha)
            if tk is not None:
                eval_parents.update(ds.matched_family_catalog.tmpl_to_nat_shas.get(tk, set()))

    split = build_v3_pangram_split(
        all_seqs=ds.all_seqs,
        nat_tr_global=ds.nat_global_idx[nat_tr],
        nat_tr_strata=ds.nat_strata_ids_all[nat_tr],
        anchor_syn_global=syn_tr_global,
        anchor_syn_by_cell=anc_by_cell,
        unselected_partb_tr_by_cell=unsel_pb,
        w55_elig_by_cell=w55_elig,
        extra_waves_elig_by_cell=extra_waves_elig,
        aux_elig_by_stratum=ds.aux_nat_offsets_clean,
        matched_family_catalog=ds.matched_family_catalog,
        fold_eval_parent_nat_shas=eval_parents,
        mmseqs_threads=mmseqs_threads,
        seed=SEED + seed_offset,
    )
    return split, nat_tr, nat_te, te_cells, te_w55_cells, eval_global


# =============================================================================
# 4. Single-Backbone Worker Execution (`esm2_650m` or `tranception_large`)
# =============================================================================

def build_backbone_detector(
    backbone_kind: str,
    tranception_dir: Optional[Path],
    device: str,
    lora_r: int = 16,
    lora_alpha: float = 16.0,
    attn_dropout: float = 0.10,
    readout_mode: str = "pooled_plus_eos",
    esm_loader_fn: Optional[Callable[[], Tuple[nn.Module, Any]]] = None,
) -> pld.PangramBackboneLoRADetector:
    eos_drop = 0.15 if readout_mode == "eos_only" else 0.25
    if backbone_kind == "esm2_650m":
        loader = esm_loader_fn or _default_esm_loader
        esm_model, alphabet = loader()
        esm_model = _cast_esm_backbone_cuda(esm_model, device=device)
        d_emb = int(esm_model.embed_dim)
        bc = alphabet.get_batch_converter()
        head = pld.UniversalPangramReadout(d_emb=d_emb, eos_dropout=eos_drop, readout_mode=readout_mode).to(device)
        return pld.PangramBackboneLoRADetector(
            backbone_kind="esm2_650m",
            backbone=esm_model,
            batch_converter=bc,
            head=head,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            attn_dropout=attn_dropout,
        ).to(device)

    if backbone_kind == "tranception_large":
        if tranception_dir is None:
            raise ValueError("--tranception-dir is required when --backbone tranception_large")
        tr_model, tr_bc = pld.load_tranception_pretrained(tranception_dir, device=device)
        d_emb = int(tr_model.config.hidden_size)
        head = pld.UniversalPangramReadout(d_emb=d_emb, eos_dropout=eos_drop, readout_mode=readout_mode).to(device)
        return pld.PangramBackboneLoRADetector(
            backbone_kind="tranception_large",
            backbone=tr_model,
            batch_converter=tr_bc,
            head=head,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            attn_dropout=attn_dropout,
        ).to(device)

    raise ValueError(f"Unknown backbone {backbone_kind!r}")


def oob_z_scale_params(oob_nat_logits: np.ndarray) -> Tuple[float, float]:
    """Compute leak-free `(median, q99 - q50)` scale strictly from held-out `<25%-ID` OOB naturals
    so cross-backbone or head+LoRA logit ensembles never touch evaluation natural distributions!
    """
    v = np.asarray(oob_nat_logits, dtype=np.float32)
    v = v[np.isfinite(v)]
    if len(v) < 8:
        return 0.0, 1.0
    q50, q99 = float(np.quantile(v, 0.50)), float(np.quantile(v, 0.99))
    return q50, max(0.25, q99 - q50)


def apply_oob_z(scores: np.ndarray, oob_nat_logits: np.ndarray) -> np.ndarray:
    med, sc = oob_z_scale_params(oob_nat_logits)
    return ((np.asarray(scores, dtype=np.float32) - med) / sc).astype(np.float32)


def train_frozen_hlast_pca_probe(
    cache: pld.FrozenHLastCache,
    nat_tr_local: np.ndarray,
    split: V3PangramSplit,
    eval_global: np.ndarray,
    crop_view_of: Optional[np.ndarray],
    crop_weight_share: float = 0.35,
    n_pcs: int = 128,
    seeds: int = 3,
    epochs: int = 16,
    device: str = "cuda",
    seed_base: int = SEED,
    log_prefix: str = "",
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Train a 3-seed `V27CleanPerTokenDetector` on fold-fitted `128-PC` `H_last` ONLY (zero intermediate
    layers, zero vocab logits) so we also measure nonlinear frozen `H_last` representation separability!
    Returns `(eval_logits_ens, oob_nat_logits_ens, oob_metrics_ens)`.
    """
    views_tr, y_tr, w_tr, st_tr = v27.augment_with_crop_views_weights_and_strata(
        split.canon_global, split.y_canon, split.w_canon, split.st_canon,
        crop_view_of, conserve_parent_weight=True, crop_weight_share=crop_weight_share,
    )
    union_views, inv_idx = np.unique(
        np.concatenate([views_tr, split.oob_val_nat_global, split.oob_val_syn_global, eval_global]),
        return_inverse=True,
    )
    n_tr = len(views_tr)
    n_on = len(split.oob_val_nat_global)
    n_os = len(split.oob_val_syn_global)
    tr_slots = inv_idx[:n_tr]
    on_slots = inv_idx[n_tr : n_tr + n_on]
    os_slots = inv_idx[n_tr + n_on : n_tr + n_on + n_os]
    ev_slots = inv_idx[n_tr + n_on + n_os :]

    tok_u, mask_u = pld.materialize_fold_hlast_pca_tensors(
        cache, nat_tr_local, union_views, n_pcs=n_pcs, device=device
    )

    def _oob_fn(sn: np.ndarray, ss: np.ndarray) -> Dict[str, float]:
        return v27.compute_oob_val_metrics_v27(
            sn, ss, split.oob_val_syn_cell_ids, split.oob_val_nat_strata, split.oob_val_syn_is_hard
        )

    ev_preds, on_preds, os_preds = [], [], []
    for s_i in range(max(1, seeds)):
        net_s, _ = hd27.train_v27_clean_head(
            tok_feats=tok_u,
            tok_mask=mask_u,
            labels=y_tr,
            train_slots=tr_slots,
            sample_weights=w_tr,
            stratum_ids=st_tr,
            epochs=epochs,
            batch_size=256,
            lr=1.2e-3,
            oob_nat_slots=on_slots,
            oob_syn_slots=os_slots,
            oob_score_fn=_oob_fn,
            select_mode="best_oob",
            device=device,
            seed=seed_base + 409 * s_i,
        )
        ev_preds.append(hd27.predict_v27_clean_head(net_s, tok_u, mask_u, slots=ev_slots, device=device))
        on_preds.append(hd27.predict_v27_clean_head(net_s, tok_u, mask_u, slots=on_slots, device=device))
        os_preds.append(hd27.predict_v27_clean_head(net_s, tok_u, mask_u, slots=os_slots, device=device))
        del net_s

    del tok_u, mask_u
    ev_ens = np.mean(ev_preds, axis=0).astype(np.float32)
    on_ens = np.mean(on_preds, axis=0).astype(np.float32)
    os_ens = np.mean(os_preds, axis=0).astype(np.float32)
    m_ens = _oob_fn(on_ens, os_ens)
    if log_prefix:
        print(
            f"{log_prefix} frozen H_last 128-PC head ({seeds} seeds) | "
            f"oob_cb_pauc2={m_ens['oob_cb_pauc2']:.4f} oob@1%={m_ens['oob_tpr1']*100:.2f}% "
            f"oob_q99={m_ens['oob_nat_q99']:+.2f}",
            flush=True,
        )
    return ev_ens, on_ens, m_ens


def run_single_backbone_worker(
    args: argparse.Namespace,
    esm_loader_fn: Optional[Callable[[], Tuple[nn.Module, Any]]] = None,
) -> Path:
    t0 = time.time()
    bk = str(args.backbone).strip()
    short = "esm2" if bk == "esm2_650m" else "tranception"
    dev = str(args.device)
    out_dir = Path(args.out_root) / bk
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    split_ver = str(getattr(args, "split_version", "v3")).lower()
    print(f"=== [{bk}] Loading {split_ver} dataset (Fold {args.fold}) on {dev} ===", flush=True)
    ds = load_benchmark_dataset(args)
    tr_dir = Path(args.tranception_dir) if args.tranception_dir else None
    readout_mode = str(args.tranception_readout) if bk == "tranception_large" else "pooled_plus_eos"
    rev_prob = float(args.tranception_rev_prob) if bk == "tranception_large" else 0.0
    bi_eval = bool(rev_prob > 0.0)
    det = build_backbone_detector(
        backbone_kind=bk,
        tranception_dir=tr_dir,
        device=dev,
        lora_r=int(args.lora_r),
        lora_alpha=float(args.lora_alpha),
        attn_dropout=float(args.attn_dropout),
        readout_mode=readout_mode,
        esm_loader_fn=esm_loader_fn,
    )
    print(
        f"=== [{bk}] Initialized PangramBackboneLoRADetector: layers={det.lora_start_1idx}..{det.lora_end_1idx}/{det.n_layers} "
        f"(early_cut={det.early_cutoff_1idx}), r={det.lora_r}, attn_units={len(det.lora_units)}, "
        f"readout={readout_mode}, rev_prob={rev_prob:.2f}, bi_eval={bi_eval}, "
        f"head_trainable={sum(p.numel() for p in det.head.parameters() if p.requires_grad):,} ===",
        flush=True,
    )

    ds_split_ver = ds.v4_dataset.split_version if ds.v4_dataset is not None else split_ver
    ds_split_sha = ds.v4_dataset.split_sha256 if ds.v4_dataset is not None else ""

    # Step 1: Single frozen H_last pass across all views
    t_ext = time.time()
    hlast_cache = pld.extract_frozen_hlast_cache(
        det=det,
        view_specs=ds.view_specs,
        n_naturals=len(ds.nat.seqs),
        device=dev,
        batch_size=int(args.eval_batch_size),
        k_basis=int(args.hlast_k_basis),
        samples_per_nat=int(args.hlast_samples_per_nat),
        seed=SEED,
        log_prefix=f"[{bk}]",
        split_version=ds_split_ver,
        split_sha256=ds_split_sha,
    )
    pld.verify_frozen_hlast_cache_provenance(hlast_cache, ds_split_sha)
    print(f"[{bk}] Frozen H_last cache complete in {time.time() - t_ext:.1f}s ({len(ds.view_specs):,} views).", flush=True)

    # Step 2: Fold-0 split + Stage-A frozen probes (`lp_ens`, `lp_init`, `hlast_head_ens`)
    fi = int(args.fold)
    f0_split, nat_tr, nat_te, te_cells, te_w55_cells, eval_global = prepare_fold_or_loao_split(
        ds, fi=fi, exclude_arch=None, mmseqs_threads=int(args.mmseqs_threads), seed_offset=fi
    )
    print(
        f"[{bk} Fold{fi}] pos_canon={len(f0_split.pos_canon_global):,}, neg_canon={len(f0_split.neg_canon_global):,} "
        f"(mf_pairs={f0_split.n_matched_pairs:,}), oob_val=({len(f0_split.oob_val_nat_global)} nat, "
        f"{len(f0_split.oob_val_syn_global)} syn across {len(f0_split.oob_val_cell_names)} cells)",
        flush=True,
    )

    lp_heads, lp_taus, lp_oob_ms, lp_ev_preds, lp_on_preds = [], [], [], [], []
    for s_i in range(max(1, int(args.lp_seeds))):
        hd_s, tau_s, m_s = train_pangram_lp_stage_a(
            cache=hlast_cache,
            nat_train_local=nat_tr,
            split=f0_split,
            crop_view_of=ds.crop_view_of,
            crop_weight_share=float(args.crop_jitter_prob),
            epochs=int(args.lp_epochs),
            readout_mode=readout_mode,
            device=dev,
            seed=SEED + 101 * s_i + fi,
        )
        lp_heads.append(hd_s)
        lp_taus.append(tau_s)
        lp_oob_ms.append(m_s)
        lp_ev_preds.append(predict_pangram_lp_cache(hd_s, hlast_cache, eval_global, device=dev))
        lp_on_preds.append(predict_pangram_lp_cache(hd_s, hlast_cache, f0_split.oob_val_nat_global, device=dev))

    best_lp_idx = int(np.argmax([m.get("oob_score", 0.0) for m in lp_oob_ms]))
    init_lp_head = lp_heads[best_lp_idx]
    init_lp_tau = lp_taus[best_lp_idx]
    lp_ens_ev = np.mean(lp_ev_preds, axis=0).astype(np.float32)
    lp_ens_on = np.mean(lp_on_preds, axis=0).astype(np.float32)
    print(
        f"[{bk} Fold{fi}] Stage-A Pangram LP ({len(lp_heads)} seeds, 3.8k params) | "
        f"best_seed={best_lp_idx} oob_cb_pauc2={lp_oob_ms[best_lp_idx].get('oob_cb_pauc2', float('nan')):.4f} "
        f"oob@1%={lp_oob_ms[best_lp_idx].get('oob_tpr1', 0.0)*100:.2f}%",
        flush=True,
    )

    hhead_ev, hhead_on, hhead_oob_m = train_frozen_hlast_pca_probe(
        cache=hlast_cache,
        nat_tr_local=nat_tr,
        split=f0_split,
        eval_global=eval_global,
        crop_view_of=ds.crop_view_of,
        crop_weight_share=float(args.crop_jitter_prob),
        n_pcs=min(128, int(args.hlast_k_basis)),
        seeds=int(args.lp_seeds),
        epochs=int(args.hlast_head_epochs),
        device=dev,
        seed_base=SEED + 500 + fi,
        log_prefix=f"[{bk} Fold{fi}]",
    )

    # Step 2b: Fast Frozen Stage-A (`LP` + `128-PC H_last Head`) across ALL Mini-LOAO / LOFO / LOCO protocols!
    mini_arches = [a.strip() for a in str(args.mini_loao_archs).split(",") if a.strip()]
    for gp in [p.strip() for p in str(getattr(args, "gen_protocols", "")).split(",") if p.strip()]:
        if gp not in mini_arches:
            mini_arches.append(gp)
    loao_lora_arches = {a.strip() for a in str(args.loao_lora_archs).split(",") if a.strip()}
    loao_splits_prepared: Dict[str, Any] = {}
    loao_results_by_arch: Dict[str, Dict[str, Any]] = {}

    for a_idx, arch_nm in enumerate(mini_arches):
        sp_l, n_tr_l, n_te_l, te_c_l, te_w_l, ev_g_l = prepare_fold_or_loao_split(
            ds, fi=fi, exclude_arch=arch_nm, mmseqs_threads=int(args.mmseqs_threads), seed_offset=200 + 13 * a_idx + fi
        )
        hd_l, tau_l, m_lp_l = train_pangram_lp_stage_a(
            cache=hlast_cache,
            nat_train_local=n_tr_l,
            split=sp_l,
            crop_view_of=ds.crop_view_of,
            crop_weight_share=float(args.crop_jitter_prob),
            epochs=int(args.lp_epochs),
            readout_mode=readout_mode,
            device=dev,
            seed=SEED + 700 + 13 * a_idx + fi,
        )
        ev_lp_l = predict_pangram_lp_cache(hd_l, hlast_cache, ev_g_l, device=dev)
        on_lp_l = predict_pangram_lp_cache(hd_l, hlast_cache, sp_l.oob_val_nat_global, device=dev)
        ev_hh_l, on_hh_l, _ = train_frozen_hlast_pca_probe(
            cache=hlast_cache,
            nat_tr_local=n_tr_l,
            split=sp_l,
            eval_global=ev_g_l,
            crop_view_of=ds.crop_view_of,
            crop_weight_share=float(args.crop_jitter_prob),
            n_pcs=min(128, int(args.hlast_k_basis)),
            seeds=max(1, min(2, int(args.lp_seeds))),
            epochs=int(args.hlast_head_epochs),
            device=dev,
            seed_base=SEED + 900 + 13 * a_idx + fi,
            log_prefix=f"[{bk} LOAO-{arch_nm}]",
        )
        loao_results_by_arch[arch_nm] = {
            "te_cells": te_c_l,
            "te_w55_cells": te_w_l,
            "nat_te_local": n_te_l,
            "eval_global": ev_g_l,
            "logits": {
                f"{short}_pangram_lp": ev_lp_l,
                f"{short}_hlast_head": ev_hh_l,
            },
            "oob_nat_logits": {
                f"{short}_pangram_lp": on_lp_l,
                f"{short}_hlast_head": on_hh_l,
            },
        }
        if arch_nm in loao_lora_arches:
            loao_splits_prepared[arch_nm] = (sp_l, hd_l, tau_l, ev_g_l)
        print(
            f"[{bk} LOAO-{arch_nm}] Stage-A LP oob_cb_pauc2={m_lp_l.get('oob_cb_pauc2', float('nan')):.4f}",
            flush=True,
        )

    # Free host ragged token cache before Stage-B end-to-end LoRA
    del hlast_cache
    gc.collect()
    if dev.startswith("cuda"):
        torch.cuda.empty_cache()

    # Step 3: Main Fold-0 Stage-B Pangram Attention-Only LoRA (`LP-FT`)
    wise_alphas = tuple(float(x.strip()) for x in str(args.wise_alphas).split(",") if x.strip())
    f0_lora_res = train_pangram_attn_lora(
        det=det,
        init_head=init_lp_head,
        init_tau_nat=init_lp_tau,
        view_specs=ds.view_specs,
        split=f0_split,
        crop_view_of=ds.crop_view_of,
        crop_prob=float(args.crop_jitter_prob),
        rev_prob=rev_prob,
        bidirectional_eval=bi_eval,
        epochs=int(args.lora_epochs),
        micro_batch_size=int(args.micro_batch_size),
        effective_batch_size=int(args.effective_batch_size),
        eval_batch_size=int(args.eval_batch_size),
        attn_lora_lr=float(args.attn_lora_lr),
        attn_lora_wd=float(args.attn_lora_wd),
        early_lr_mult=float(args.early_lr_mult),
        head_lr=float(args.head_lr),
        wise_alphas=wise_alphas,
        device=dev,
        seed=SEED + 1000 + fi,
        log_prefix=f"[{bk} Fold{fi} AttnLoRA]",
    )

    f0_logits: Dict[str, np.ndarray] = {
        f"{short}_pangram_lp": lp_ens_ev,
        f"{short}_hlast_head": hhead_ev,
    }
    f0_oob_nat: Dict[str, np.ndarray] = {
        f"{short}_pangram_lp": lp_ens_on,
        f"{short}_hlast_head": hhead_on,
    }

    # Evaluate live LP-init (`alpha=0.0`), every epoch (`ep1..K`), `bestep`, and full `WiSE-FT` curve on `eval_global`
    det.apply_wise_interpolation(f0_lora_res.init_head_sd, f0_lora_res.epoch_snapshots[0].stage_b_state, alpha=0.0)
    ev_init_live = predict_pangram_lora_detector(
        det, ds.view_specs, eval_global, device=dev, batch_size=int(args.eval_batch_size), bidirectional_avg=bi_eval
    )
    f0_logits[f"{short}_pangram_lp_init"] = ev_init_live
    f0_oob_nat[f"{short}_pangram_lp_init"] = f0_lora_res.live_init_oob_nat_logits

    ep_eval_map: Dict[int, np.ndarray] = {}
    for snap in f0_lora_res.epoch_snapshots:
        det.load_stage_b_state_dict(snap.stage_b_state, scale_mult=1.0)
        ev_ep = predict_pangram_lora_detector(
            det, ds.view_specs, eval_global, device=dev, batch_size=int(args.eval_batch_size), bidirectional_avg=bi_eval
        )
        ep_eval_map[snap.epoch_1idx] = ev_ep
        f0_logits[f"{short}_lora_attn_ep{snap.epoch_1idx}"] = ev_ep
        f0_oob_nat[f"{short}_lora_attn_ep{snap.epoch_1idx}"] = snap.oob_nat_logits

    best_ep = f0_lora_res.best_epoch_1idx
    best_snap = next(s for s in f0_lora_res.epoch_snapshots if s.epoch_1idx == best_ep)
    f0_logits[f"{short}_lora_attn_bestep"] = ep_eval_map[best_ep]
    f0_oob_nat[f"{short}_lora_attn_bestep"] = best_snap.oob_nat_logits

    # Evaluate WiSE-FT curve on `eval_global` for `best_ep` (plus `best_wise_spec` if from final epoch)
    wise_eval_rows: List[Dict[str, Any]] = [
        {
            "alpha_tag": "0.00 (LP-init)",
            "epoch_1idx": 0,
            "alpha": 0.0,
            "oob_metrics": f0_lora_res.live_init_oob_metrics,
            "eval_logits": ev_init_live,
        }
    ]
    for a_val in wise_alphas:
        det.apply_wise_interpolation(f0_lora_res.init_head_sd, best_snap.stage_b_state, alpha=float(a_val))
        ev_a = predict_pangram_lora_detector(
            det, ds.view_specs, eval_global, device=dev, batch_size=int(args.eval_batch_size), bidirectional_avg=bi_eval
        )
        oob_m_a = next(
            (
                w["oob_metrics"]
                for w in f0_lora_res.wise_grid_results
                if w["epoch_1idx"] == best_ep and abs(float(w["alpha"]) - float(a_val)) < 1e-6
            ),
            best_snap.oob_metrics,
        )
        wise_eval_rows.append(
            {
                "alpha_tag": f"ep{best_ep}@{a_val:.2f}",
                "epoch_1idx": best_ep,
                "alpha": float(a_val),
                "oob_metrics": oob_m_a,
                "eval_logits": ev_a,
            }
        )
    wise_eval_rows.append(
        {
            "alpha_tag": f"ep{best_ep}@1.00",
            "epoch_1idx": best_ep,
            "alpha": 1.0,
            "oob_metrics": best_snap.oob_metrics,
            "eval_logits": ep_eval_map[best_ep],
        }
    )

    bw_spec = f0_lora_res.best_wise_spec
    bw_ep = int(bw_spec["epoch_1idx"])
    bw_alpha = float(bw_spec["alpha"])
    if bw_ep == 0 or bw_alpha == 0.0:
        ev_bestwise = ev_init_live
    elif bw_alpha == 1.0 and bw_ep in ep_eval_map:
        ev_bestwise = ep_eval_map[bw_ep]
    else:
        matched_row = next(
            (r for r in wise_eval_rows if r["epoch_1idx"] == bw_ep and abs(float(r["alpha"]) - bw_alpha) < 1e-6),
            None,
        )
        if matched_row is not None:
            ev_bestwise = matched_row["eval_logits"]
        else:
            sn_bw = next(s for s in f0_lora_res.epoch_snapshots if s.epoch_1idx == bw_ep)
            det.apply_wise_interpolation(f0_lora_res.init_head_sd, sn_bw.stage_b_state, alpha=bw_alpha)
            ev_bestwise = predict_pangram_lora_detector(
                det, ds.view_specs, eval_global, device=dev, batch_size=int(args.eval_batch_size), bidirectional_avg=bi_eval
            )
    f0_logits[f"{short}_lora_attn_bestwise"] = ev_bestwise
    f0_oob_nat[f"{short}_lora_attn_bestwise"] = bw_spec["oob_nat_logits"]

    # When F+R bidirectional eval is active (Tranception), also log single-pass `fwd` and `rev` on `bestwise`
    # so the report quantifies the exact F+R ensemble gain over single-pass N->C and C->N!
    if bi_eval:
        sn_bw_ref = next(
            (s for s in f0_lora_res.epoch_snapshots if s.epoch_1idx == bw_ep),
            f0_lora_res.epoch_snapshots[0],
        )
        det.apply_wise_interpolation(f0_lora_res.init_head_sd, sn_bw_ref.stage_b_state, alpha=bw_alpha)
        f0_logits[f"{short}_lora_attn_bw_fwd"] = predict_pangram_lora_detector(
            det, ds.view_specs, eval_global, device=dev, batch_size=int(args.eval_batch_size), reverse=False
        )
        f0_oob_nat[f"{short}_lora_attn_bw_fwd"] = predict_pangram_lora_detector(
            det, ds.view_specs, f0_split.oob_val_nat_global, device=dev, batch_size=int(args.eval_batch_size), reverse=False
        )
        f0_logits[f"{short}_lora_attn_bw_rev"] = predict_pangram_lora_detector(
            det, ds.view_specs, eval_global, device=dev, batch_size=int(args.eval_batch_size), reverse=True
        )
        f0_oob_nat[f"{short}_lora_attn_bw_rev"] = predict_pangram_lora_detector(
            det, ds.view_specs, f0_split.oob_val_nat_global, device=dev, batch_size=int(args.eval_batch_size), reverse=True
        )

    # Within-backbone OOB-z ensemble (`0.5 * hlast_head + 0.5 * lora_attn_bestwise`)
    z_hh = apply_oob_z(hhead_ev, hhead_on)
    z_lw = apply_oob_z(ev_bestwise, bw_spec["oob_nat_logits"])
    f0_logits[f"{short}_ens_hlast_lora"] = (0.5 * z_hh + 0.5 * z_lw).astype(np.float32)
    f0_oob_nat[f"{short}_ens_hlast_lora"] = (
        0.5 * apply_oob_z(hhead_on, hhead_on) + 0.5 * apply_oob_z(bw_spec["oob_nat_logits"], bw_spec["oob_nat_logits"])
    ).astype(np.float32)

    # Save Fold-0 checkpoint (`bestep` + `bestwise` metadata)
    torch.save(
        {
            "backbone_kind": bk,
            "readout_mode": readout_mode,
            "fold": fi,
            "lora_start_1idx": det.lora_start_1idx,
            "lora_end_1idx": det.lora_end_1idx,
            "lora_r": det.lora_r,
            "lora_alpha": det.lora_alpha,
            "init_head_state_dict": f0_lora_res.init_head_sd,
            "bestep_epoch_1idx": best_ep,
            "bestep_state": best_snap.stage_b_state,
            "bestwise_tag": bw_spec["tag"],
            "bestwise_epoch_1idx": bw_ep,
            "bestwise_alpha": bw_alpha,
            "bestep_spectrum": f0_lora_res.bestep_spectrum,
            "split_version": ds_split_ver,
            "split_sha256": ds_split_sha,
            "v4_oob_shards": int(ds.v4_oob_shards),
        },
        ckpt_dir / f"pangram_lora_{bk}_fold{fi}.pt",
    )

    # Step 4: Unseen-Architecture Zero-Shot `Mini-LOAO` Stage-B Attention-LoRA (`PoET-2`, `EvoDiff`)
    loao_ep = int(args.loao_lora_epochs)
    if loao_ep > 0 and loao_splits_prepared:
        for a_idx, arch_nm in enumerate(mini_arches):
            if arch_nm not in loao_splits_prepared:
                continue
            sp_l, hd_l, tau_l, ev_g_l = loao_splits_prepared[arch_nm]
            res_l = train_pangram_attn_lora(
                det=det,
                init_head=hd_l,
                init_tau_nat=tau_l,
                view_specs=ds.view_specs,
                split=sp_l,
                crop_view_of=ds.crop_view_of,
                crop_prob=float(args.crop_jitter_prob),
                rev_prob=rev_prob,
                bidirectional_eval=bi_eval,
                epochs=loao_ep,
                micro_batch_size=int(args.micro_batch_size),
                effective_batch_size=int(args.effective_batch_size),
                eval_batch_size=int(args.eval_batch_size),
                attn_lora_lr=float(args.attn_lora_lr),
                attn_lora_wd=float(args.attn_lora_wd),
                early_lr_mult=float(args.early_lr_mult),
                head_lr=float(args.head_lr),
                wise_alphas=wise_alphas,
                device=dev,
                seed=SEED + 2000 + 31 * a_idx + fi,
                log_prefix=f"[{bk} LOAO-{arch_nm} AttnLoRA]",
            )
            sn_best_l = next(s for s in res_l.epoch_snapshots if s.epoch_1idx == res_l.best_epoch_1idx)
            det.load_stage_b_state_dict(sn_best_l.stage_b_state, scale_mult=1.0)
            ev_be_l = predict_pangram_lora_detector(
                det, ds.view_specs, ev_g_l, device=dev, batch_size=int(args.eval_batch_size), bidirectional_avg=bi_eval
            )
            bw_l = res_l.best_wise_spec
            sn_bw_l = next(
                (s for s in res_l.epoch_snapshots if s.epoch_1idx == int(bw_l["epoch_1idx"])),
                sn_best_l,
            )
            det.apply_wise_interpolation(res_l.init_head_sd, sn_bw_l.stage_b_state, alpha=float(bw_l["alpha"]))
            ev_bw_l = predict_pangram_lora_detector(
                det, ds.view_specs, ev_g_l, device=dev, batch_size=int(args.eval_batch_size), bidirectional_avg=bi_eval
            )
            loao_results_by_arch[arch_nm]["logits"][f"{short}_lora_attn_bestep"] = ev_be_l
            loao_results_by_arch[arch_nm]["oob_nat_logits"][f"{short}_lora_attn_bestep"] = sn_best_l.oob_nat_logits
            loao_results_by_arch[arch_nm]["logits"][f"{short}_lora_attn_bestwise"] = ev_bw_l
            loao_results_by_arch[arch_nm]["oob_nat_logits"][f"{short}_lora_attn_bestwise"] = bw_l["oob_nat_logits"]

    out_pt = out_dir / f"results_fold{fi}.pt"
    epoch_meta = [
        {
            "epoch_1idx": s.epoch_1idx,
            "is_bestep": s.epoch_1idx == best_ep,
            "train_loss": s.train_loss,
            "train_tau_obs": s.train_tau_obs,
            "eff_syn_tau": s.eff_syn_tau,
            "eff_nat_tau": s.eff_nat_tau,
            "b_attn_norm": s.b_attn_norm,
            "oob_metrics": s.oob_metrics,
        }
        for s in f0_lora_res.epoch_snapshots
    ]
    torch.save(
        {
            "backbone_kind": bk,
            "readout_mode": readout_mode,
            "short": short,
            "fold": fi,
            "elapsed_sec": float(time.time() - t0),
            "eval_global": eval_global,
            "nat_te_local": nat_te,
            "te_cells": te_cells,
            "te_w55_cells": te_w55_cells,
            "f0_logits": f0_logits,
            "f0_oob_nat": f0_oob_nat,
            "epoch_meta": epoch_meta,
            "wise_eval_rows": wise_eval_rows,
            "bestep_epoch_1idx": best_ep,
            "bestwise_tag": bw_spec["tag"],
            "bestep_spectrum": f0_lora_res.bestep_spectrum,
            "loao_results": loao_results_by_arch,
            "split_version": ds_split_ver,
            "split_sha256": ds_split_sha,
            "v4_oob_shards": int(ds.v4_oob_shards),
            "split_gate_skipped": bool(getattr(args, "skip_split_gate", False)),
            "split_summary": {
                "split_version": ds_split_ver,
                "split_sha256": ds_split_sha,
                "v4_oob_shards": int(ds.v4_oob_shards),
                "n_pos_canon": int(len(f0_split.pos_canon_global)),
                "n_neg_canon": int(len(f0_split.neg_canon_global)),
                "n_matched_pairs": int(f0_split.n_matched_pairs),
                "n_oob_nat": int(len(f0_split.oob_val_nat_global)),
                "n_oob_syn": int(len(f0_split.oob_val_syn_global)),
                "oob_id_filter_stats": getattr(f0_split, "oob_id_filter_stats", {}),
            },
        },
        out_pt,
    )
    print(f"=== [{bk}] Saved Fold-{fi} results -> {out_pt} ({time.time() - t0:.1f}s total) ===", flush=True)
    return out_pt


# =============================================================================
# 5. Unified Aggregator & Side-by-Side Comparison Report (`ESM-2` vs `Tranception` vs `v3`)
# =============================================================================

def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    tot = float(np.sum(w))
    if tot <= 0.0:
        return float(np.quantile(values, q))
    cw = np.cumsum(w) / tot
    idx = int(np.searchsorted(cw, q, side="left"))
    return float(v[min(idx, len(v) - 1)])


def _stratum_balanced_nat_weights(nst: np.ndarray) -> np.ndarray:
    """Return per-natural weights summing to 1.0 with equal mass across present natural strata."""
    strata = ("Pre2021_InDist", "Post2021_Temporal", "DarkMatter_Metagenomic", "Excised_Domains")
    present = [st for st in strata if np.any(nst == st)]
    if not present:
        return np.full(len(nst), 1.0 / max(1, len(nst)), dtype=np.float64)
    w = np.zeros(len(nst), dtype=np.float64)
    share = 1.0 / float(len(present))
    for st in present:
        m = nst == st
        w[m] = share / float(np.sum(m))
    return w


def eval_fold0_metrics(
    ds: V3BenchmarkDataset,
    fi: int,
    syn_scores_by_cell: Dict[str, np.ndarray],
    nat_scores: np.ndarray,
    w55_scores_by_cell: Dict[str, np.ndarray],
    syn_crop_scores: Optional[np.ndarray] = None,
    nat_crop_scores: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    _, nat_te = ds.nat_folds[fi]
    nst = np.array(ds.nat.strata)[nat_te]
    nat_w_bal = _stratum_balanced_nat_weights(nst)
    thr_pool = float(np.quantile(nat_scores, 0.99))
    thr_pool_bal = _weighted_quantile(nat_scores, nat_w_bal, 0.99)
    m_ind = nst == "Pre2021_InDist"
    m_post = nst == "Post2021_Temporal"
    m_dark = nst == "DarkMatter_Metagenomic"
    m_dom = nst == "Excised_Domains"

    thr_ind = float(np.quantile(nat_scores[m_ind], 0.99)) if np.any(m_ind) else thr_pool
    thr_post = float(np.quantile(nat_scores[m_post], 0.99)) if np.any(m_post) else thr_pool
    thr_dark = float(np.quantile(nat_scores[m_dark], 0.99)) if np.any(m_dark) else thr_pool
    thr_dom = float(np.quantile(nat_scores[m_dom], 0.99)) if np.any(m_dom) else thr_pool
    thr_max_stratum = max(thr_ind, thr_post, thr_dark, thr_dom)

    c_p2, c_p2_bal, lgn_p2, c_auc, c_tp, c_tp_bal, lgn_tp, c_ti, c_tpost, c_td, c_tdom, c_tmax = (
        [], [], [], [], [], [], [], [], [], [], [], []
    )
    cond_p2: Dict[str, List[float]] = defaultdict(list)
    cond_p2_bal: Dict[str, List[float]] = defaultdict(list)
    cond_tp: Dict[str, List[float]] = defaultdict(list)
    cond_tp_bal: Dict[str, List[float]] = defaultdict(list)
    per_cell: Dict[str, Dict[str, float]] = {}

    for cname in ds.clean_names:
        ss = syn_scores_by_cell.get(cname)
        if ss is None or len(ss) == 0:
            continue
        y = np.r_[np.ones(len(ss), dtype=np.int32), np.zeros(len(nat_scores), dtype=np.int32)]
        sc = np.r_[ss, nat_scores]
        w_bal_all = np.r_[np.full(len(ss), 1.0 / len(ss), dtype=np.float64), nat_w_bal]
        p2 = float(roc_auc_score(y, sc, max_fpr=0.02))
        p2_bal = float(roc_auc_score(y, sc, max_fpr=0.02, sample_weight=w_bal_all))
        auc = float(roc_auc_score(y, sc))
        tp = float(np.mean(ss > thr_pool))
        tp_bal = float(np.mean(ss > thr_pool_bal))
        ti = float(np.mean(ss > thr_ind))
        c_p2.append(p2)
        c_p2_bal.append(p2_bal)
        c_auc.append(auc)
        c_tp.append(tp)
        c_tp_bal.append(tp_bal)
        c_ti.append(ti)
        c_tpost.append(float(np.mean(ss > thr_post)))
        c_td.append(float(np.mean(ss > thr_dark)))
        c_tdom.append(float(np.mean(ss > thr_dom)))
        c_tmax.append(float(np.mean(ss > thr_max_stratum)))
        if len(ss) >= 80:
            lgn_p2.append(p2)
            lgn_tp.append(tp)
        cond = ds.cells[cname].spec.conditioning
        cond_p2[cond].append(p2)
        cond_p2_bal[cond].append(p2_bal)
        cond_tp[cond].append(tp)
        cond_tp_bal[cond].append(tp_bal)
        per_cell[cname] = {
            "pauc2": p2,
            "pauc2_bal": p2_bal,
            "auroc": auc,
            "tpr1_pool": tp,
            "tpr1_pool_bal": tp_bal,
            "tpr1_ind": ti,
            "n": len(ss),
        }

    # Wave-5.5 clean (<25%-ID) & all metrics
    w_cln_p2, w_cln_auc, w_cln_tp, w_cln_ti = [], [], [], []
    w_all_p2, w_all_auc, w_all_tp = [], [], []
    w_off = 0
    for cname in ds.w55_cell_names:
        n_w = len(ds.w55_eval_offsets[cname])
        cm = ds.w55_clean_mask_cov80[w_off : w_off + n_w]
        w_off += n_w
        sw = w55_scores_by_cell.get(cname)
        if sw is None or len(sw) == 0:
            continue
        ya = np.r_[np.ones(len(sw), dtype=np.int32), np.zeros(len(nat_scores), dtype=np.int32)]
        w_all_p2.append(float(roc_auc_score(ya, np.r_[sw, nat_scores], max_fpr=0.02)))
        w_all_auc.append(float(roc_auc_score(ya, np.r_[sw, nat_scores])))
        w_all_tp.append(float(np.mean(sw > thr_pool)))
        sc_c = sw[cm]
        if len(sc_c) > 0:
            yc = np.r_[np.ones(len(sc_c), dtype=np.int32), np.zeros(len(nat_scores), dtype=np.int32)]
            w_cln_p2.append(float(roc_auc_score(yc, np.r_[sc_c, nat_scores], max_fpr=0.02)))
            w_cln_auc.append(float(roc_auc_score(yc, np.r_[sc_c, nat_scores])))
            w_cln_tp.append(float(np.mean(sc_c > thr_pool)))
            w_cln_ti.append(float(np.mean(sc_c > thr_ind)))

    all_syn = np.concatenate([syn_scores_by_cell[c] for c in ds.clean_names if c in syn_scores_by_cell])
    nq50, nq95, nq99, nmax = np.quantile(nat_scores, [0.50, 0.95, 0.99, 1.0])
    sq25, sq50, sq75, smax = np.quantile(all_syn, [0.25, 0.50, 0.75, 1.0])

    family_slice_metrics: Dict[str, Dict[str, float]] = {}
    if ds.v4_dataset is not None:
        for sl_name, sl_cells in ds.v4_dataset.family_slices.items():
            sl_p2 = [per_cell[c]["pauc2"] for c in sl_cells if c in per_cell]
            sl_p2b = [per_cell[c]["pauc2_bal"] for c in sl_cells if c in per_cell]
            sl_tp = [per_cell[c]["tpr1_pool"] for c in sl_cells if c in per_cell]
            sl_tpb = [per_cell[c]["tpr1_pool_bal"] for c in sl_cells if c in per_cell]
            if sl_p2:
                # Conditioning-macro average within slice (corrects AR/SSM skew in neutral_19)
                by_cond_p2b: Dict[str, List[float]] = defaultdict(list)
                by_cond_tpb: Dict[str, List[float]] = defaultdict(list)
                for c in sl_cells:
                    if c in per_cell:
                        cd = ds.cells[c].spec.conditioning
                        by_cond_p2b[cd].append(per_cell[c]["pauc2_bal"])
                        by_cond_tpb[cd].append(per_cell[c]["tpr1_pool_bal"])
                cond_macro_p2b = float(np.mean([float(np.mean(v)) for v in by_cond_p2b.values()]))
                cond_macro_tpb = float(np.mean([float(np.mean(v)) for v in by_cond_tpb.values()]))
                family_slice_metrics[sl_name] = {
                    "cb_pauc2": float(np.mean(sl_p2)),
                    "cb_pauc2_bal": float(np.mean(sl_p2b)),
                    "cb_tpr1_pool": float(np.mean(sl_tp)),
                    "cb_tpr1_pool_bal": float(np.mean(sl_tpb)),
                    "cond_macro_pauc2_bal": cond_macro_p2b,
                    "cond_macro_tpr1_bal": cond_macro_tpb,
                    "n_cells": len(sl_p2),
                }

    # Stratum-level & Nat12k-vs-AuxV26 FPR diagnostics at balanced 1% threshold
    fpr_st_bal: Dict[str, float] = {}
    fpr_n12_vs_a26: Dict[str, Dict[str, float]] = {}
    te_waves = (
        np.array([ds.v4_dataset.waves[int(g)] for g in ds.nat_global_idx[nat_te]])
        if ds.v4_dataset is not None
        else None
    )
    for st_nm, m_st in (
        ("Pre2021_InDist", m_ind),
        ("Post2021_Temporal", m_post),
        ("DarkMatter_Metagenomic", m_dark),
        ("Excised_Domains", m_dom),
    ):
        fpr_st_bal[st_nm] = float(np.mean(nat_scores[m_st] > thr_pool_bal)) if np.any(m_st) else float("nan")
        if te_waves is not None and np.any(m_st):
            m_n12 = m_st & (te_waves == "nat12k")
            m_a26 = m_st & (te_waves == "aux26")
            fpr_n12_vs_a26[st_nm] = {
                "nat12k": float(np.mean(nat_scores[m_n12] > thr_pool_bal)) if np.any(m_n12) else float("nan"),
                "aux26": float(np.mean(nat_scores[m_a26] > thr_pool_bal)) if np.any(m_a26) else float("nan"),
            }

    return {
        "pb_cb_pauc2": float(np.mean(c_p2)),
        "pb_cb_pauc2_bal": float(np.mean(c_p2_bal)),
        "pb_lgn_pauc2": float(np.mean(lgn_p2)) if lgn_p2 else float("nan"),
        "pb_cb_auroc": float(np.mean(c_auc)),
        "pb_tpr1_pool": float(np.mean(c_tp)),
        "pb_tpr1_pool_bal": float(np.mean(c_tp_bal)),
        "pb_tpr1_max_stratum": float(np.mean(c_tmax)),
        "pb_lgn_tpr1_pool": float(np.mean(lgn_tp)) if lgn_tp else float("nan"),
        "pb_tpr1_ind": float(np.mean(c_ti)),
        "pb_tpr1_post": float(np.mean(c_tpost)),
        "pb_tpr1_dark": float(np.mean(c_td)),
        "pb_tpr1_dom": float(np.mean(c_tdom)),
        "family_slices": family_slice_metrics,
        "fpr_stratum_at_bal1": fpr_st_bal,
        "fpr_nat12k_vs_aux26_at_bal1": fpr_n12_vs_a26,
        "w55_cln_pauc2": float(np.mean(w_cln_p2)) if w_cln_p2 else float("nan"),
        "w55_cln_auroc": float(np.mean(w_cln_auc)) if w_cln_auc else float("nan"),
        "w55_cln_tpr1_pool": float(np.mean(w_cln_tp)) if w_cln_tp else float("nan"),
        "w55_cln_tpr1_ind": float(np.mean(w_cln_ti)) if w_cln_ti else float("nan"),
        "w55_all_pauc2": float(np.mean(w_all_p2)) if w_all_p2 else float("nan"),
        "w55_all_auroc": float(np.mean(w_all_auc)) if w_all_auc else float("nan"),
        "w55_all_tpr1_pool": float(np.mean(w_all_tp)) if w_all_tp else float("nan"),
        "fpr_dark_at_ind1": float(np.mean(nat_scores[m_dark] > thr_ind)) if np.any(m_dark) else float("nan"),
        "fpr_post_at_ind1": float(np.mean(nat_scores[m_post] > thr_ind)) if np.any(m_post) else float("nan"),
        "fpr_dom_at_ind1": float(np.mean(nat_scores[m_dom] > thr_ind)) if np.any(m_dom) else float("nan"),
        "fpr_dom_at_pool1": float(np.mean(nat_scores[m_dom] > thr_pool)) if np.any(m_dom) else float("nan"),
        "crop_nat_fpr": float(np.mean(nat_crop_scores > thr_pool)) if (nat_crop_scores is not None and len(nat_crop_scores) > 0) else float("nan"),
        "crop_syn_tpr": float(np.mean(syn_crop_scores > thr_pool)) if (syn_crop_scores is not None and len(syn_crop_scores) > 0) else float("nan"),
        "nat_q50": float(nq50),
        "nat_q95": float(nq95),
        "nat_q99": float(nq99),
        "nat_max": float(nmax),
        "syn_q25": float(sq25),
        "syn_q50": float(sq50),
        "syn_q75": float(sq75),
        "syn_max": float(smax),
        "cond_pauc2": {k: float(np.mean(v)) for k, v in cond_p2.items()},
        "cond_pauc2_bal": {k: float(np.mean(v)) for k, v in cond_p2_bal.items()},
        "cond_tpr1": {k: float(np.mean(v)) for k, v in cond_tp.items()},
        "cond_tpr1_bal": {k: float(np.mean(v)) for k, v in cond_tp_bal.items()},
        "per_cell": per_cell,
    }


def unpack_eval_vector(
    ds: V3BenchmarkDataset,
    fi: int,
    lg_vec: np.ndarray,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    _, nat_te = ds.nat_folds[fi]
    syn_te_by_cell: Dict[str, np.ndarray] = {}
    cur = 0
    syn_te_all_parts: List[np.ndarray] = []
    for cname in ds.clean_names:
        idx_c = ds.cell_global_offsets[cname][ds.syn_folds[cname][fi][1]]
        n_c = len(idx_c)
        syn_te_by_cell[cname] = lg_vec[cur : cur + n_c]
        syn_te_all_parts.append(idx_c)
        cur += n_c
    syn_te_all = np.concatenate(syn_te_all_parts)

    n_nat = len(nat_te)
    nat_scores = lg_vec[cur : cur + n_nat]
    cur += n_nat

    n_sc = int(np.sum(ds.crop_view_of[syn_te_all] >= 0))
    syn_crop_scores = lg_vec[cur : cur + n_sc]
    cur += n_sc

    n_nc = int(np.sum(ds.crop_view_of[ds.nat_global_idx[nat_te]] >= 0))
    nat_crop_scores = lg_vec[cur : cur + n_nc]
    cur += n_nc

    w55_by_cell: Dict[str, np.ndarray] = {}
    for cname in ds.w55_cell_names:
        nw = len(ds.w55_eval_offsets[cname])
        w55_by_cell[cname] = lg_vec[cur : cur + nw]
        cur += nw
    assert cur == len(lg_vec), f"Eval vector length mismatch: expected {cur}, got {len(lg_vec)}"
    return syn_te_by_cell, nat_scores, w55_by_cell, syn_crop_scores, nat_crop_scores


def load_reference_fold0_from_tsvs(
    ds: V3BenchmarkDataset,
    fi: int,
    oof_path: Path,
    w55_path: Path,
    col_map: Dict[str, str],
) -> Dict[str, Tuple[Dict[str, np.ndarray], np.ndarray, Dict[str, np.ndarray]]]:
    """Load exact `global_idx`-verified Fold-`fi` Part-B + W5.5 predictions from existing `v3`/`v2.7` TSVs."""
    if not oof_path.is_file() or not w55_path.is_file():
        return {}
    _, nat_te = ds.nat_folds[fi]
    want_nat_g = ds.nat_global_idx[nat_te]
    want_syn_g = {c: ds.cell_global_offsets[c][ds.syn_folds[c][fi][1]] for c in ds.clean_names}

    oof_by_g: Dict[str, Dict[int, float]] = {disp: {} for disp in col_map}
    with oof_path.open("r", encoding="utf-8") as fh:
        r = csv.DictReader(fh, delimiter="\t")
        fnames = set(r.fieldnames or ())
        active = {disp: col for disp, col in col_map.items() if f"logit_{col}" in fnames}
        if not active:
            return {}
        for row in r:
            if int(row["fold"]) != fi:
                continue
            gi = int(row["global_idx"])
            for disp, col in active.items():
                v = float(row[f"logit_{col}"])
                if math.isfinite(v):
                    oof_by_g[disp][gi] = v

    w55_by_g: Dict[str, Dict[int, float]] = {disp: {} for disp in active}
    with w55_path.open("r", encoding="utf-8") as fh:
        r = csv.DictReader(fh, delimiter="\t")
        fnames_w = set(r.fieldnames or ())
        for row in r:
            gi = int(row["global_idx"])
            for disp, col in active.items():
                wcol = f"ens_logit_{col}"
                if wcol in fnames_w:
                    v = float(row[wcol])
                    if math.isfinite(v):
                        w55_by_g[disp][gi] = v

    out: Dict[str, Tuple[Dict[str, np.ndarray], np.ndarray, Dict[str, np.ndarray]]] = {}
    for disp in active:
        gmap = oof_by_g[disp]
        wmap = w55_by_g[disp]
        if not all(int(g) in gmap for g in want_nat_g):
            continue
        if not all(int(g) in gmap for c in ds.clean_names for g in want_syn_g[c]):
            continue
        if not all(int(g) in wmap for g in ds.w55_all_eval_global):
            continue
        nat_arr = np.array([gmap[int(g)] for g in want_nat_g], dtype=np.float32)
        syn_d = {c: np.array([gmap[int(g)] for g in want_syn_g[c]], dtype=np.float32) for c in ds.clean_names}
        w55_d = {
            c: np.array([wmap[int(g)] for g in ds.w55_eval_offsets[c]], dtype=np.float32)
            for c in ds.w55_cell_names
        }
        out[disp] = (syn_d, nat_arr, w55_d)
    return out


def eval_loao_arch_entry(
    ds: V3BenchmarkDataset,
    arch_entry: Dict[str, Any],
    lg_vec: np.ndarray,
    fi: int = 0,
) -> Dict[str, float]:
    te_cells: List[str] = arch_entry["te_cells"]
    te_w55_cells: List[str] = arch_entry["te_w55_cells"]
    nat_te = arch_entry["nat_te_local"]

    cur = 0
    syn_by_c: Dict[str, np.ndarray] = {}
    for c in te_cells:
        nc = len(ds.syn_folds[c][fi][1])
        syn_by_c[c] = lg_vec[cur : cur + nc]
        cur += nc
    nat_s = lg_vec[cur : cur + len(nat_te)]
    cur += len(nat_te)
    nst = np.array(ds.nat.strata)[nat_te]
    nat_w_bal = _stratum_balanced_nat_weights(nst)
    thr_pool = float(np.quantile(nat_s, 0.99))
    thr_pool_bal = _weighted_quantile(nat_s, nat_w_bal, 0.99)
    st_thrs = [
        float(np.quantile(nat_s[nst == st], 0.99))
        for st in ("Pre2021_InDist", "Post2021_Temporal", "DarkMatter_Metagenomic", "Excised_Domains")
        if np.any(nst == st)
    ]
    thr_max_st = max(st_thrs) if st_thrs else thr_pool

    p2_l, p2_bal_l, tp_l, tp_bal_l, tp_max_l = [], [], [], [], []
    for c in te_cells:
        sc = syn_by_c[c]
        y = np.r_[np.ones(len(sc), dtype=np.int32), np.zeros(len(nat_s), dtype=np.int32)]
        w_bal_all = np.r_[np.full(len(sc), 1.0 / len(sc), dtype=np.float64), nat_w_bal]
        p2_l.append(float(roc_auc_score(y, np.r_[sc, nat_s], max_fpr=0.02)))
        p2_bal_l.append(float(roc_auc_score(y, np.r_[sc, nat_s], max_fpr=0.02, sample_weight=w_bal_all)))
        tp_l.append(float(np.mean(sc > thr_pool)))
        tp_bal_l.append(float(np.mean(sc > thr_pool_bal)))
        tp_max_l.append(float(np.mean(sc > thr_max_st)))

    # Map clean W5.5 mask for held-out arch cells
    w_mask_by_c: Dict[str, np.ndarray] = {}
    off_all = 0
    for c_all in ds.w55_cell_names:
        nw = len(ds.w55_eval_offsets[c_all])
        w_mask_by_c[c_all] = ds.w55_clean_mask_cov80[off_all : off_all + nw]
        off_all += nw

    wp2_l, wtp_l = [], []
    for c in te_w55_cells:
        nw = len(ds.w55_eval_offsets[c])
        sw = lg_vec[cur : cur + nw]
        cur += nw
        swc = sw[w_mask_by_c[c]]
        if len(swc) > 0:
            yw = np.r_[np.ones(len(swc), dtype=np.int32), np.zeros(len(nat_s), dtype=np.int32)]
            wp2_l.append(float(roc_auc_score(yw, np.r_[swc, nat_s], max_fpr=0.02)))
            wtp_l.append(float(np.mean(swc > thr_pool)))
    assert cur == len(lg_vec), f"LOAO eval vector length mismatch: expected {cur}, got {len(lg_vec)}"

    return {
        "pb_pauc2": float(np.mean(p2_l)) if p2_l else float("nan"),
        "pb_pauc2_bal": float(np.mean(p2_bal_l)) if p2_bal_l else float("nan"),
        "pb_tpr1": float(np.mean(tp_l)) if tp_l else float("nan"),
        "pb_tpr1_bal": float(np.mean(tp_bal_l)) if tp_bal_l else float("nan"),
        "pb_tpr1_max_stratum": float(np.mean(tp_max_l)) if tp_max_l else float("nan"),
        "w55_cln_pauc2": float(np.mean(wp2_l)) if wp2_l else float("nan"),
        "w55_cln_tpr1": float(np.mean(wtp_l)) if wtp_l else float("nan"),
    }


def aggregate_and_write_report(args: argparse.Namespace) -> Path:
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    fi = int(args.fold)

    ds = load_benchmark_dataset(args)
    _, nat_te = ds.nat_folds[fi]
    eval_nat_g = ds.nat_global_idx[nat_te]
    eval_syn_by_c = {c: ds.cell_global_offsets[c][ds.syn_folds[c][fi][1]] for c in ds.clean_names}

    ds_split_ver = ds.v4_dataset.split_version if ds.v4_dataset is not None else str(getattr(args, "split_version", "v3"))
    ds_split_sha = ds.v4_dataset.split_sha256 if ds.v4_dataset is not None else ""

    loaded_workers: Dict[str, Dict[str, Any]] = {}
    for bk in pld.SUPPORTED_PANGRAM_BACKBONES:
        pt_p = out_root / bk / f"results_fold{fi}.pt"
        if pt_p.is_file():
            w_obj = torch.load(pt_p, map_location="cpu", weights_only=False)
            w_sha = str(w_obj.get("split_sha256", "") or w_obj.get("split_summary", {}).get("split_sha256", ""))
            if (ds_split_sha and w_sha != ds_split_sha) or (not ds_split_sha and w_sha):
                raise RuntimeError(
                    f"Worker {bk} results ({pt_p}) split_sha256={w_sha!r} disagrees with active "
                    f"split {ds_split_ver} (split_sha256={ds_split_sha!r})!"
                )
            if ds.v4_dataset is not None and "v4_oob_shards" in w_obj:
                if int(w_obj["v4_oob_shards"]) != int(ds.v4_oob_shards):
                    raise RuntimeError(
                        f"Worker {bk} v4_oob_shards={w_obj['v4_oob_shards']} != active v4_oob_shards={ds.v4_oob_shards}!"
                    )
            if int(w_obj.get("fold", fi)) != fi:
                raise RuntimeError(f"Worker {bk} fold={w_obj.get('fold')} != requested fold={fi}!")
            loaded_workers[bk] = w_obj

    if not loaded_workers:
        raise FileNotFoundError(f"No worker results found under {out_root}/*/{f'results_fold{fi}.pt'}")

    # Collect all model modes (references + trained backbones + leak-free cross-backbone blends)
    model_eval_tuples: Dict[str, Tuple[Dict[str, np.ndarray], np.ndarray, Dict[str, np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]] = {}
    ordered_modes: List[str] = []

    def _add_mode(
        name: str,
        syn_d: Dict[str, np.ndarray],
        nat_a: np.ndarray,
        w55_d: Dict[str, np.ndarray],
        sc_a: Optional[np.ndarray] = None,
        nc_a: Optional[np.ndarray] = None,
    ) -> None:
        if name not in model_eval_tuples:
            ordered_modes.append(name)
        model_eval_tuples[name] = (syn_d, nat_a, w55_d, sc_a, nc_a)

    # 1. Reference models from legacy v3/v2.7 TSVs (ONLY valid for --split-version v3!)
    v3_oof_p = Path(args.v3_ref_oof)
    v3_w55_p = Path(args.v3_ref_w55)
    if ds.v4_dataset is None:
        refs_v3 = load_reference_fold0_from_tsvs(
            ds, fi, v3_oof_p, v3_w55_p,
            col_map={
                "ref_trim_esm2": "trim",
                "ref_v24_lora_r8_qkv": "v24_lora_r8_qkv",
                "ref_v26_lora_r32_qkv_ffn": "v26_r32_ffn_bestep",
                "ref_v3_esm2_188d_ens": "v27_head16_ens",
            },
        )
        for k, (sd, na, wd) in refs_v3.items():
            _add_mode(k, sd, na, wd)

        v27_oof_p = Path(args.v27_ref_oof)
        v27_w55_p = Path(args.v27_ref_w55)
        refs_v27 = load_reference_fold0_from_tsvs(
            ds, fi, v27_oof_p, v27_w55_p,
            col_map={
                "ref_v27_lora_r16_qkv": "v27_lora_r16_qkv_bestep",
                "ref_v27_lora_r16_qkv_ffn": "v27_lora_r16_qkv_ffn_bestep",
            },
        )
        for k, (sd, na, wd) in refs_v27.items():
            _add_mode(k, sd, na, wd)

    # 2. Trained Pangram-LoRA backbones
    for bk in pld.SUPPORTED_PANGRAM_BACKBONES:
        if bk not in loaded_workers:
            continue
        w = loaded_workers[bk]
        sh = w["short"]
        show_keys = [
            f"{sh}_pangram_lp",
            f"{sh}_hlast_head",
            f"{sh}_lora_attn_ep1",
            f"{sh}_lora_attn_ep2",
            f"{sh}_lora_attn_ep3",
            f"{sh}_lora_attn_bestep",
            f"{sh}_lora_attn_bestwise",
            f"{sh}_lora_attn_bw_fwd",
            f"{sh}_lora_attn_bw_rev",
            f"{sh}_ens_hlast_lora",
        ]
        for mk in show_keys:
            if mk in w["f0_logits"]:
                sd, na, wd, sca, nca = unpack_eval_vector(ds, fi, w["f0_logits"][mk])
                _add_mode(mk, sd, na, wd, sca, nca)

    # 3. Leak-free cross-backbone OOB-z ensembles (when both ESM-2 and Tranception workers are present)
    if "esm2_650m" in loaded_workers and "tranception_large" in loaded_workers:
        we = loaded_workers["esm2_650m"]
        wt = loaded_workers["tranception_large"]
        assert np.array_equal(we["eval_global"], wt["eval_global"]), "Worker eval_global mismatch!"

        for tag_out, ke, kt in (
            ("blend_pangram_lp_50_50", "esm2_pangram_lp", "tranception_pangram_lp"),
            ("blend_hlast_head_50_50", "esm2_hlast_head", "tranception_hlast_head"),
            ("blend_pangram_lora_bestep", "esm2_lora_attn_bestep", "tranception_lora_attn_bestep"),
            ("blend_pangram_lora_bestwise", "esm2_lora_attn_bestwise", "tranception_lora_attn_bestwise"),
        ):
            if ke in we["f0_logits"] and kt in wt["f0_logits"]:
                ze = apply_oob_z(we["f0_logits"][ke], we["f0_oob_nat"][ke])
                zt = apply_oob_z(wt["f0_logits"][kt], wt["f0_oob_nat"][kt])
                sd, na, wd, sca, nca = unpack_eval_vector(ds, fi, (0.5 * ze + 0.5 * zt).astype(np.float32))
                _add_mode(tag_out, sd, na, wd, sca, nca)

        # Also check Tranception Pangram-LoRA blended with existing SOTA ESM-2 v3 188d head (using Tranception OOB-z
        # and v3 Fold-1 OOF natural median/q99 scale so Fold-0 eval naturals are 100% untouched!)
        if "ref_v3_esm2_188d_ens" in model_eval_tuples and v3_oof_p.is_file():
            f1_nat_v3 = []
            with v3_oof_p.open("r", encoding="utf-8") as fh:
                for row in csv.DictReader(fh, delimiter="\t"):
                    if row["kind"] == "natural" and int(row["fold"]) != fi:
                        val = float(row.get("logit_v27_head16_ens", "nan"))
                        if math.isfinite(val):
                            f1_nat_v3.append(val)
            if len(f1_nat_v3) >= 100:
                v3_sd, v3_na, v3_wd, _, _ = model_eval_tuples["ref_v3_esm2_188d_ens"]
                kt = "tranception_lora_attn_bestwise"
                zt_full = apply_oob_z(wt["f0_logits"][kt], wt["f0_oob_nat"][kt])
                t_sd, t_na, t_wd, _, _ = unpack_eval_vector(ds, fi, zt_full)
                f1_arr = np.array(f1_nat_v3, dtype=np.float32)
                b_sd = {c: 0.5 * apply_oob_z(v3_sd[c], f1_arr) + 0.5 * t_sd[c] for c in ds.clean_names}
                b_na = 0.5 * apply_oob_z(v3_na, f1_arr) + 0.5 * t_na
                b_wd = {c: 0.5 * apply_oob_z(v3_wd[c], f1_arr) + 0.5 * t_wd[c] for c in ds.w55_cell_names}
                _add_mode("blend_v3_188d_plus_tranception", b_sd, b_na, b_wd)

    metrics_by_mode: Dict[str, Dict[str, Any]] = {}
    for m in ordered_modes:
        sd, na, wd, sca, nca = model_eval_tuples[m]
        metrics_by_mode[m] = eval_fold0_metrics(ds, fi, sd, na, wd, sca, nca)

    # Build report text
    rep: List[str] = []
    rep.append("=" * 154)
    rep.append(
        "PANGRAM-STYLE UNIVERSAL DETECTOR SHOOTOUT: ATTENTION-ONLY LoRA (q,k,v,o, r=16, 0 FFN) + H_last READOUT — ESM-2 650M vs. TRANCEPTION_LARGE (FOLD 0)"
    )
    rep.append("=" * 154)
    if ds_split_sha:
        rep.append(f"  [Split Provenance] version={ds_split_ver} | split_sha256={ds_split_sha}")
    for bk, w in loaded_workers.items():
        sp_s = w["split_summary"]
        rm_s = w.get("readout_mode", "pooled_plus_eos")
        rep.append(
            f"  [{bk}] readout={rm_s} | elapsed={w['elapsed_sec']/60.0:.1f}m | pos_canon={sp_s['n_pos_canon']:,}, neg_canon={sp_s['n_neg_canon']:,} "
            f"(mf_pairs={sp_s['n_matched_pairs']:,}), oob_val=({sp_s['n_oob_nat']} nat, {sp_s['n_oob_syn']} syn) | "
            f"bestep=ep{w['bestep_epoch_1idx']} | bestwise={w['bestwise_tag']}"
        )

    has_w55 = len(ds.w55_cell_names) > 0
    n_te_syn_tot = sum(len(ds.syn_folds[c][fi][1]) for c in ds.clean_names)
    n_te_nat_tot = len(nat_te)
    rep.append("")
    if has_w55:
        rep.append(
            f"1. HEADLINE FOLD-{fi} PART B ({len(ds.clean_names)} CELLS, {n_te_syn_tot:,} SYN + {n_te_nat_tot:,} NAT; "
            f"PRIMARY = STRATUM-BALANCED CB pAUC@2%) & CLEAN WAVE-5.5:"
        )
        rep.append(
            f"  {'Mode':<32} | {'pA2_Bal':>8} | {'pA2_Unw':>8} | {'PB AUC':>6} | {'@1%Bal':>7} | {'@1%MaxS':>7} | "
            f"{'@1%InD':>7} | {'@1%Dk':>7} | {'@1%Dm':>7} || {'W55ClnpA2':>9} | {'W55Cln@1%':>9}"
        )
        rep.append("  " + "-" * 144)
        for m in ordered_modes:
            md = metrics_by_mode[m]
            rep.append(
                f"  {m:<32} | {md['pb_cb_pauc2_bal']:8.4f} | {md['pb_cb_pauc2']:8.4f} | {md['pb_cb_auroc']:6.3f} | "
                f"{md['pb_tpr1_pool_bal']*100:6.2f}% | {md['pb_tpr1_max_stratum']*100:6.2f}% | "
                f"{md['pb_tpr1_ind']*100:6.2f}% | {md['pb_tpr1_dark']*100:6.2f}% | {md['pb_tpr1_dom']*100:6.2f}% || "
                f"{md['w55_cln_pauc2']:9.4f} | {md['w55_cln_tpr1_pool']*100:8.2f}%"
            )
    else:
        v_tag = ds.v4_dataset.metadata.get("version", "v4") if ds.v4_dataset is not None else "v4"
        rep.append(
            f"1. HEADLINE FOLD-{fi} {v_tag.upper()} ({len(ds.clean_names)} CELLS, {n_te_syn_tot:,} SYN + {n_te_nat_tot:,} NAT; "
            f"PRIMARY = STRATUM-BALANCED CB pAUC@2% [25/25/25/25]):"
        )
        rep.append(
            f"  {'Mode':<32} | {'pA2_Bal':>8} | {'pA2_Unw':>8} | {'PB AUC':>6} | {'@1%Bal':>7} | {'@1%MaxS':>7} | "
            f"{'@1%InD':>7} | {'@1%Post':>7} | {'@1%Dk':>7} | {'@1%Dm':>7}"
        )
        rep.append("  " + "-" * 124)
        for m in ordered_modes:
            md = metrics_by_mode[m]
            rep.append(
                f"  {m:<32} | {md['pb_cb_pauc2_bal']:8.4f} | {md['pb_cb_pauc2']:8.4f} | {md['pb_cb_auroc']:6.3f} | "
                f"{md['pb_tpr1_pool_bal']*100:6.2f}% | {md['pb_tpr1_max_stratum']*100:6.2f}% | "
                f"{md['pb_tpr1_ind']*100:6.2f}% | {md['pb_tpr1_post']*100:6.2f}% | "
                f"{md['pb_tpr1_dark']*100:6.2f}% | {md['pb_tpr1_dom']*100:6.2f}%"
            )

    rep.append("")
    rep.append("1b. LOGIT CALIBRATION & LORA SINGULAR-VALUE SPECTRUM:")
    rep.append(
        f"  {'Mode':<32} | {'Nat q50':>8} | {'Nat q95':>8} | {'Nat q99':>8} | {'Nat Max':>8} | "
        f"{'Syn q50':>8} | {'Syn q75':>8} | {'Syn Max':>8} | {'q50-q99':>8}"
    )
    rep.append("  " + "-" * 116)
    for m in ordered_modes:
        md = metrics_by_mode[m]
        rep.append(
            f"  {m:<32} | {md['nat_q50']:+8.2f} | {md['nat_q95']:+8.2f} | {md['nat_q99']:+8.2f} | {md['nat_max']:+8.2f} | "
            f"{md['syn_q50']:+8.2f} | {md['syn_q75']:+8.2f} | {md['syn_max']:+8.2f} | {md['syn_q50'] - md['nat_q99']:+8.2f}"
        )
    for bk, w in loaded_workers.items():
        sp = w["bestep_spectrum"]
        rep.append(
            f"  Spectrum [{bk} bestep=ep{w['bestep_epoch_1idx']}]: r={int(sp['r'])}, erank={sp['erank']:.2f}, "
            f"S_8/S_1={sp['s8_over_s1']:.3f}, S_r/S_1={sp['send_over_s1']:.3f}, "
            f"mean||dW_attn||={sp['mean_frob_attn']:.3f}, ||dW_ffn||={sp['mean_frob_ffn']:.3f}"
        )

    rep.append("")
    rep.append("1c. EPOCH-BY-EPOCH & WiSE-FT TRAJECTORY (* = LEAK-FREE OOB BALANCED cb_pAUC@2% SELECTED):")
    rep.append(
        f"  {'Backbone / Step':<32} | {'TrLoss':>7} | {'tauNat':>7} | {'OOBq99':>7} | {'OOBpA2':>7} | "
        f"{'pA2_Bal':>8} | {'@1%Bal':>7} | {'pA2_Unw':>8} | {'@1%MaxS':>7}"
    )
    rep.append("  " + "-" * 112)
    for bk in pld.SUPPORTED_PANGRAM_BACKBONES:
        if bk not in loaded_workers:
            continue
        w = loaded_workers[bk]
        sh = w["short"]
        for em in w["epoch_meta"]:
            ep_i = em["epoch_1idx"]
            mk = f"{sh}_lora_attn_ep{ep_i}"
            md = metrics_by_mode[mk]
            om = em["oob_metrics"]
            mark = "*" if em["is_bestep"] else " "
            rep.append(
                f"  {f'{sh} ep{ep_i}{mark}':<32} | {em['train_loss']:7.4f} | {em['eff_nat_tau']:+7.2f} | "
                f"{om['oob_nat_q99']:+7.2f} | {om['oob_cb_pauc2']:7.4f} | {md['pb_cb_pauc2_bal']:8.4f} | "
                f"{md['pb_tpr1_pool_bal']*100:6.2f}% | {md['pb_cb_pauc2']:8.4f} | {md['pb_tpr1_max_stratum']*100:6.2f}%"
            )
        for wr in w["wise_eval_rows"]:
            sd_w, na_w, wd_w, _, _ = unpack_eval_vector(ds, fi, wr["eval_logits"])
            md_w = eval_fold0_metrics(ds, fi, sd_w, na_w, wd_w)
            om_w = wr["oob_metrics"]
            mark = "*" if wr["alpha_tag"] == w["bestwise_tag"] else " "
            a_tag_s = wr["alpha_tag"]
            w_lbl = f"{sh} wise {a_tag_s}{mark}"
            rep.append(
                f"  {w_lbl:<32} | {'   wise':>7} | {'    n/a':>7} | "
                f"{om_w['oob_nat_q99']:+7.2f} | {om_w['oob_cb_pauc2']:7.4f} | {md_w['pb_cb_pauc2_bal']:8.4f} | "
                f"{md_w['pb_tpr1_pool_bal']*100:6.2f}% | {md_w['pb_cb_pauc2']:8.4f} | {md_w['pb_tpr1_max_stratum']*100:6.2f}%"
            )

    if ds.v4_dataset is not None:
        rep.append("")
        rep.append("1d. FAMILY-SLICE BACKBONE FAIRNESS (BALANCED pAUC@2% / TPR@1% Bal; COMPARE BACKBONES WITHIN SAME SLICE):")
        rep.append(
            f"  {'Mode':<32} | {'all_31':>15} | {'non_esm_23':>15} | {'non_progen_27':>15} | {'neutral_19':>15} | {'neut19(cMacro)':>15}"
        )
        rep.append("  " + "-" * 124)
        for m in ordered_modes:
            fs = metrics_by_mode[m].get("family_slices", {})
            def _fmt_sl(k: str, macro: bool = False) -> str:
                d = fs.get(k)
                if not d:
                    return "            n/a"
                p = d["cond_macro_pauc2_bal"] if macro else d["cb_pauc2_bal"]
                t = d["cond_macro_tpr1_bal"] if macro else d["cb_tpr1_pool_bal"]
                return f"{p:.4f} ({t*100:4.1f}%)"
            rep.append(
                f"  {m:<32} | {_fmt_sl('all_31'):>15} | {_fmt_sl('non_esm_23'):>15} | "
                f"{_fmt_sl('non_progen_27'):>15} | {_fmt_sl('neutral_19'):>15} | {_fmt_sl('neutral_19', True):>15}"
            )

    rep.append("")
    rep.append("2. NATURAL SUBGROUP FALSE-POSITIVE & CONSTRUCT-CROP CALIBRATION AUDIT (FOLD 0):")
    rep.append(
        f"  {'Mode':<32} | {'Dark@InD1%':>10} | {'Post@InD1%':>10} | {'ExDom@InD1%':>11} | "
        f"{'ExDom@Pool1%':>12} | {'CropNatFPR':>10} | {'CropSynTPR':>10} | {'Nat q99':>8}"
    )
    rep.append("  " + "-" * 120)
    for m in ordered_modes:
        md = metrics_by_mode[m]
        cnf = f"{md['crop_nat_fpr']*100:9.2f}%" if math.isfinite(md["crop_nat_fpr"]) else "       n/a"
        cst = f"{md['crop_syn_tpr']*100:9.2f}%" if math.isfinite(md["crop_syn_tpr"]) else "       n/a"
        rep.append(
            f"  {m:<32} | {md['fpr_dark_at_ind1']*100:9.2f}% | {md['fpr_post_at_ind1']*100:9.2f}% | "
            f"{md['fpr_dom_at_ind1']*100:10.2f}% | {md['fpr_dom_at_pool1']*100:11.2f}% | {cnf} | {cst} | {md['nat_q99']:+8.2f}"
        )

    if ds.v4_dataset is not None:
        rep.append("")
        rep.append("2a. STRATUM & NAT12K-VS-AUX26 FPR AT BALANCED 1% THRESHOLD (FOLD-0 bg_nat):")
        rep.append(
            f"  {'Mode':<32} | {'Pre (n12/a26)':>15} | {'Post (n12/a26)':>15} | {'Dark (n12/a26)':>15} | {'ExDom (n12/a26)':>15}"
        )
        rep.append("  " + "-" * 106)
        for m in ordered_modes:
            fn = metrics_by_mode[m].get("fpr_nat12k_vs_aux26_at_bal1", {})
            def _fmt_na(st_k: str) -> str:
                d = fn.get(st_k, {})
                v1, v2 = d.get("nat12k", float("nan")), d.get("aux26", float("nan"))
                return f"{v1*100:5.2f}% / {v2*100:5.2f}%" if (math.isfinite(v1) and math.isfinite(v2)) else "            n/a"
            rep.append(
                f"  {m:<32} | {_fmt_na('Pre2021_InDist'):>15} | {_fmt_na('Post2021_Temporal'):>15} | "
                f"{_fmt_na('DarkMatter_Metagenomic'):>15} | {_fmt_na('Excised_Domains'):>15}"
            )

    # Section 2b: MMseqs2 >=25%-ID synthetic-homolog natural FP ratio audit
    try:
        mm_bin = find_mmseqs_binary(None)
    except FileNotFoundError:
        mm_bin = None
    syn_hom_audit: Dict[str, Dict[str, float]] = {}
    if mm_bin is not None:
        q_nat_seqs = [ds.all_seqs[int(g)] for g in eval_nat_g]
        t_syn_seqs: List[str] = []
        if ds.v4_dataset is not None:
            sp_tr_audit, _, _, _, _, _ = prepare_fold_or_loao_split(ds, fi=fi, exclude_arch=None)
            t_syn_seqs = [ds.all_seqs[int(g)] for g in sp_tr_audit.pos_canon_global]
        else:
            for cname in ds.clean_names:
                t_syn_seqs.extend(ds.all_seqs[int(g)] for g in ds.cell_global_offsets[cname][ds.syn_folds[cname][fi][0]])
            for d_w in (ds.w55_mine_offsets_clean, ds.wave6_offsets_clean, ds.wave7_offsets_clean, ds.wave71_offsets_clean):
                for offs in d_w.values():
                    t_syn_seqs.extend(ds.all_seqs[int(g)] for g in offs)
        with tempfile.TemporaryDirectory(prefix="pangram_s3b_") as td:
            best_fid, _, _ = run_mmseqs_hits(
                mm_bin, q_nat_seqs, t_syn_seqs, ["train_syn"] * len(t_syn_seqs),
                Path(td), "nat_vs_syn", min_id=0.25, evalue="5e-2", cov=0.50,
                cov_mode=0 if ds.v4_dataset is not None else 2,
                max_seqs=200, threads=int(args.mmseqs_threads), alignment_mode=3,
            )
        hit_m = best_fid >= 0.25
        nst_te = np.array(ds.nat.strata)[nat_te]
        ind_m = nst_te == "Pre2021_InDist"
        rep.append("")
        rep.append(
            f"2b. SYNTHETIC-HOMOLOG NATURAL FP AUDIT (MMseqs2 >=25%-ID, cov>=50% to Fold-{fi} train syn: "
            f"{int(np.sum(hit_m))}/{len(eval_nat_g)} all nat, {int(np.sum(hit_m & ind_m))}/{int(np.sum(ind_m))} Pre2021_InDist):"
        )
        rep.append(
            f"  {'Mode':<32} | {'FPR(hit)':>8} | {'FPR(noh)':>8} | {'Ratio':>7} | {'InD FPR(h/n)':>14}"
        )
        rep.append("  " + "-" * 82)
        for m in ordered_modes:
            _, na, _, _, _ = model_eval_tuples[m]
            thr = float(np.quantile(na, 0.99))
            fh_v = float(np.mean(na[hit_m] > thr)) if np.any(hit_m) else float("nan")
            fn_v = float(np.mean(na[~hit_m] > thr)) if np.any(~hit_m) else float("nan")
            rat = (fh_v / fn_v) if (math.isfinite(fh_v) and math.isfinite(fn_v) and fn_v > 1e-6) else float("nan")
            ifh = float(np.mean(na[ind_m & hit_m] > thr)) if np.any(ind_m & hit_m) else float("nan")
            ifn = float(np.mean(na[ind_m & ~hit_m] > thr)) if np.any(ind_m & ~hit_m) else float("nan")
            syn_hom_audit[m] = {"fpr_hit": fh_v, "fpr_nohit": fn_v, "ratio": rat}
            rat_s = f"{rat:6.2f}x" if math.isfinite(rat) else "    n/a"
            rep.append(
                f"  {m:<32} | {fh_v*100:7.2f}% | {fn_v*100:7.2f}% | {rat_s} | {ifh*100:5.1f}% / {ifn*100:4.1f}%"
            )

    # Section 3: Unseen-Architecture Zero-Shot Mini-LOAO
    loao_summary: Dict[str, Dict[str, Dict[str, float]]] = defaultdict(dict)
    all_loao_modes: List[str] = []
    for bk in pld.SUPPORTED_PANGRAM_BACKBONES:
        if bk not in loaded_workers:
            continue
        for arch_nm, a_ent in loaded_workers[bk]["loao_results"].items():
            for mk, lg_l in a_ent["logits"].items():
                if mk not in all_loao_modes:
                    all_loao_modes.append(mk)
                loao_summary[arch_nm][mk] = eval_loao_arch_entry(ds, a_ent, lg_l, fi=fi)

    if "esm2_650m" in loaded_workers and "tranception_large" in loaded_workers:
        we_l = loaded_workers["esm2_650m"]["loao_results"]
        wt_l = loaded_workers["tranception_large"]["loao_results"]
        for arch_nm in we_l:
            if arch_nm not in wt_l:
                continue
            for b_nm, ke, kt in (
                ("blend_lp", "esm2_pangram_lp", "tranception_pangram_lp"),
                ("blend_lora_bw", "esm2_lora_attn_bestwise", "tranception_lora_attn_bestwise"),
            ):
                if ke in we_l[arch_nm]["logits"] and kt in wt_l[arch_nm]["logits"]:
                    ze = apply_oob_z(we_l[arch_nm]["logits"][ke], we_l[arch_nm]["oob_nat_logits"][ke])
                    zt = apply_oob_z(wt_l[arch_nm]["logits"][kt], wt_l[arch_nm]["oob_nat_logits"][kt])
                    if b_nm not in all_loao_modes:
                        all_loao_modes.append(b_nm)
                    loao_summary[arch_nm][b_nm] = eval_loao_arch_entry(ds, we_l[arch_nm], 0.5 * ze + 0.5 * zt, fi=fi)

    if loao_summary:
        rep.append("")
        rep.append(f"3. UNSEEN-ARCHITECTURE / LOFO / LOCO ZERO-SHOT GENERALIZATION (FOLD {fi} — BALANCED pAUC@2% (TPR@1% Bal)):")
        hdr = f"  {'Protocol/Arch':<26} | " + " | ".join(f"{m[-22:]:>22}" for m in all_loao_modes)
        rep.append(hdr)
        rep.append("  " + "-" * (len(hdr) - 2))
        for arch_nm in loao_summary:
            cols = []
            for mk in all_loao_modes:
                if mk in loao_summary[arch_nm]:
                    d_l = loao_summary[arch_nm][mk]
                    p2_l = d_l.get("pb_pauc2_bal", d_l["pb_pauc2"])
                    tp_l = d_l.get("pb_tpr1_bal", d_l["pb_tpr1"])
                    cols.append(f"{p2_l:.4f} ({tp_l*100:4.1f}%)")
                else:
                    cols.append("                   n/a")
            rep.append(f"  {arch_nm:<26} | " + " | ".join(f"{c:>22}" for c in cols))

    # Section 4: Conditioning Breakdown & Cross-Backbone Error Orthogonality
    rep.append("")
    rep.append(f"4. CONDITIONING REGIME BREAKDOWN (FOLD-{fi} BALANCED pAUC@2% / TPR@1% Bal):")
    rep.append(
        f"  {'Mode':<32} | {'uncond':>15} | {'structure':>15} | {'homolog':>15} | {'ec_tag':>15}"
    )
    rep.append("  " + "-" * 104)
    for m in ordered_modes:
        md = metrics_by_mode[m]
        cols_c = []
        for ck in ("uncond", "structure", "homolog", "ec_tag"):
            p2c = md.get("cond_pauc2_bal", md["cond_pauc2"]).get(ck, float("nan"))
            tpc = md.get("cond_tpr1_bal", md["cond_tpr1"]).get(ck, float("nan"))
            cols_c.append(f"{p2c:.4f} ({tpc*100:4.1f}%)" if math.isfinite(p2c) else "            n/a")
        rep.append(f"  {m:<32} | " + " | ".join(f"{c:>15}" for c in cols_c))

    # Per-cell comparison between ESM-2 Pangram-LoRA, Tranception Pangram-LoRA, and v3 188d
    key_cmp = [
        m for m in (
            "ref_v3_esm2_188d_ens",
            "esm2_pangram_lp",
            "tranception_pangram_lp",
            "esm2_lora_attn_bestwise",
            "tranception_lora_attn_bestwise",
            "blend_pangram_lora_bestwise",
        )
        if m in metrics_by_mode
    ]
    if len(key_cmp) >= 2:
        rep.append("")
        rep.append(f"5. PER-CELL FOLD-{fi} BREAKDOWN (BALANCED pAUC@2% / TPR@1% Bal):")
        chdr = f"  {'Cell':<24} | {'Cond':<9} | " + " | ".join(f"{m[-18:]:>18}" for m in key_cmp)
        rep.append(chdr)
        rep.append("  " + "-" * (len(chdr) - 2))
        for cname in ds.clean_names:
            cond_s = ds.cells[cname].spec.conditioning[:9]
            ccols = []
            for m in key_cmp:
                pc = metrics_by_mode[m]["per_cell"].get(cname)
                if pc:
                    p2_v = pc.get("pauc2_bal", pc["pauc2"])
                    tp_v = pc.get("tpr1_pool_bal", pc["tpr1_pool"])
                    ccols.append(f"{p2_v:.4f} ({tp_v*100:4.1f}%)")
                else:
                    ccols.append("               n/a")
            rep.append(f"  {cname:<24} | {cond_s:<9} | " + " | ".join(f"{c:>18}" for c in ccols))

    # Pairwise correlation audit across synthetics & naturals
    corr_pairs: Dict[str, Dict[str, float]] = {}
    corr_cands = [
        m for m in (
            "ref_v3_esm2_188d_ens",
            "esm2_pangram_lp",
            "tranception_pangram_lp",
            "esm2_lora_attn_bestwise",
            "tranception_lora_attn_bestwise",
        )
        if m in model_eval_tuples
    ]
    if len(corr_cands) >= 2:
        rep.append("")
        rep.append("6. CROSS-BACKBONE LOGIT CORRELATION AUDIT (FOLD-0 PART-B SYNTHETICS / NATURALS):")
        for i in range(len(corr_cands)):
            for j in range(i + 1, len(corr_cands)):
                ma, mb = corr_cands[i], corr_cands[j]
                sa = np.concatenate([model_eval_tuples[ma][0][c] for c in ds.clean_names])
                sb = np.concatenate([model_eval_tuples[mb][0][c] for c in ds.clean_names])
                na = model_eval_tuples[ma][1]
                nb = model_eval_tuples[mb][1]
                r_syn = float(pearsonr(sa, sb)[0])
                rho_syn = float(spearmanr(sa, sb)[0])
                r_nat = float(pearsonr(na, nb)[0])
                corr_pairs[f"{ma}__vs__{mb}"] = {"pearson_syn": r_syn, "spearman_syn": rho_syn, "pearson_nat": r_nat}
                rep.append(
                    f"  {ma:<30} vs {mb:<30} | syn r={r_syn:.4f} (rho={rho_syn:.4f}) | nat r={r_nat:.4f}"
                )

    rep_text = "\n".join(rep) + "\n"
    rep_path = out_root / "shootout_report.txt"
    rep_path.write_text(rep_text, encoding="utf-8")
    print(rep_text, flush=True)

    # Write Fold-0 OOF & W5.5 TSVs for downstream analyses
    oof_tsv = out_root / f"oof_predictions_pangram_f{fi}.tsv"
    with oof_tsv.open("w", encoding="utf-8", newline="") as fh:
        cols = ["kind", "source", "arch", "conditioning", "local_idx", "global_idx", "fold"] + [
            f"logit_{m}" for m in ordered_modes
        ]
        w_csv = csv.writer(fh, delimiter="\t")
        w_csv.writerow(cols)
        for pos_n, li in enumerate(nat_te.tolist()):
            gi = int(ds.nat_global_idx[li])
            st_s = str(ds.nat.strata[li])
            w_csv.writerow(
                ["natural", st_s, "Natural", "natural", li, gi, fi]
                + [f"{float(model_eval_tuples[m][1][pos_n]):.5f}" for m in ordered_modes]
            )
        for cname in ds.clean_names:
            sp = ds.cells[cname].spec
            te_loc = ds.syn_folds[cname][fi][1]
            for pos_s, li in enumerate(te_loc.tolist()):
                gi = int(ds.cell_global_offsets[cname][li])
                w_csv.writerow(
                    ["synthetic", cname, sp.arch, sp.conditioning, li, gi, fi]
                    + [f"{float(model_eval_tuples[m][0][cname][pos_s]):.5f}" for m in ordered_modes]
                )

    w55_tsv = out_root / f"wave55_predictions_pangram_f{fi}.tsv"
    with w55_tsv.open("w", encoding="utf-8", newline="") as fh:
        cols_w = ["cell", "arch", "conditioning", "local_idx", "global_idx", "is_clean_lt25_cov80"] + [
            f"ens_logit_{m}" for m in ordered_modes
        ]
        w_csv = csv.writer(fh, delimiter="\t")
        w_csv.writerow(cols_w)
        off_w = 0
        for cname in ds.w55_cell_names:
            wp = ds.w55_pools[cname]
            cond_w = ds.cells[cname].spec.conditioning if cname in ds.cells else "unknown"
            nw = len(ds.w55_eval_offsets[cname])
            cm = ds.w55_clean_mask_cov80[off_w : off_w + nw]
            off_w += nw
            for pos_w in range(nw):
                gi = int(ds.w55_eval_offsets[cname][pos_w])
                w_csv.writerow(
                    [cname, wp.arch, cond_w, pos_w, gi, int(cm[pos_w])]
                    + [f"{float(model_eval_tuples[m][2][cname][pos_w]):.5f}" for m in ordered_modes]
                )

    summary_json = out_root / "shootout_summary.json"
    summary_json.write_text(
        json.dumps(
            {
                "fold": fi,
                "split_version": ds_split_ver,
                "split_sha256": ds_split_sha,
                "ordered_modes": ordered_modes,
                "metrics_by_mode": {
                    m: {k: v for k, v in md.items() if k != "per_cell"} for m, md in metrics_by_mode.items()
                },
                "per_cell_key_modes": {
                    m: metrics_by_mode[m]["per_cell"] for m in key_cmp
                },
                "syn_homolog_fp_audit": syn_hom_audit,
                "loao_summary": loao_summary,
                "correlations": corr_pairs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[written] {rep_path}\n[written] {summary_json}\n[written] {oof_tsv}\n[written] {w55_tsv}", flush=True)
    return rep_path


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Pangram Attention-Only LoRA + H_last Readout Shootout (ESM-2 vs Tranception).")
    ap.add_argument("--backbone", type=str, default="", choices=("", "esm2_650m", "tranception_large"))
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--split-version", type=str, default="v3", choices=("v3", "v4"),
                    help="Use legacy `v3` split or unified jointly <25%-ID-clustered `v4` split (`round2/v4_split/`).")
    ap.add_argument("--v4-split-dir", type=str, default=str(ROUND2_DIR / "v4_split"))
    ap.add_argument("--v4-oob-shards", type=int, default=1, choices=(1, 2))
    ap.add_argument("--skip-split-gate", action="store_true",
                    help="Bypass pre_gpu_split_gate on v4 load (strictly for unit-testing synthetic fixtures; keep False in runs).")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-root", type=str, default=str(ROUND2_DIR / "pangram_lora_v3"))
    ap.add_argument("--tranception-dir", type=str, default="")

    # Dataset inputs (defaulting to exact local/remote v3 paths)
    ap.add_argument("--natural-fasta", type=str, default=str(ROUND2_DIR / "natural_strata_12k.fasta"))
    ap.add_argument("--aux-natural-fasta", type=str, default=str(ROUND2_DIR / "natural_aux_hardmine_v26.fasta"))
    ap.add_argument("--wave5-dir", type=str, default=str(REPO_ROOT / "sequences_wave5_filtered"))
    ap.add_argument("--wave55-dir", type=str, default=str(REPO_ROOT / "sequences_wave55_filtered"))
    ap.add_argument("--wave6-dir", type=str, default=str(REPO_ROOT / "sequences_wave6_filtered"))
    ap.add_argument("--wave7-dir", type=str, default=str(REPO_ROOT / "sequences_wave7_filtered"))
    ap.add_argument("--wave71-dir", type=str, default=str(REPO_ROOT / "sequences_wave71_filtered"))
    ap.add_argument("--w7-protmamba-keep-manifest", type=str, default=str(ROUND2_DIR / "w7_protmamba_ql_keep_manifest.tsv"))
    ap.add_argument("--w71-zymctrl-keep-manifest", type=str, default=str(ROUND2_DIR / "w71_zymctrl_ql_keep_manifest.tsv"))
    ap.add_argument("--aux-v26-strict-excl-tsv", type=str, default=str(ROUND2_DIR / "aux_v26_strict_exclusions.tsv"))
    ap.add_argument("--w55-clean-manifest", type=str, default=str(ROUND2_DIR / "w55_holdout_clean_manifest.tsv"))
    ap.add_argument("--w55-train-excl-tsv", type=str, default=str(ROUND2_DIR / "w55_train_leak_exclusions_v3.tsv"))
    ap.add_argument("--matched-family-pairs-tsv", type=str, default=str(ROUND2_DIR / "matched_family_pairs_v3_w71.tsv"))
    ap.add_argument("--matched-family-nat-fasta", type=str, default=str(ROUND2_DIR / "natural_matched_family_v3_w71.fasta"))

    # Reference TSVs for side-by-side comparison
    ap.add_argument("--v3-ref-oof", type=str, default=str(ROUND2_DIR / "v3_run5_backup" / "oof_predictions_v3.tsv"))
    ap.add_argument("--v3-ref-w55", type=str, default=str(ROUND2_DIR / "v3_run5_backup" / "wave55_stress_predictions_v3.tsv"))
    ap.add_argument("--v27-ref-oof", type=str, default=str(ROUND2_DIR / "oof_predictions_v2_7.tsv"))
    ap.add_argument("--v27-ref-w55", type=str, default=str(ROUND2_DIR / "wave55_stress_predictions_v2_7.tsv"))

    # Pangram LoRA & H_last training hyperparameters
    ap.add_argument("--tranception-readout", type=str, default="eos_only", choices=("eos_only", "pooled_plus_eos"))
    ap.add_argument("--tranception-rev-prob", type=float, default=0.50)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=16.0)
    ap.add_argument("--attn-dropout", type=float, default=0.10)
    ap.add_argument("--lora-epochs", type=int, default=3)
    ap.add_argument("--micro-batch-size", type=int, default=40)
    ap.add_argument("--effective-batch-size", type=int, default=256)
    ap.add_argument("--eval-batch-size", type=int, default=72)
    ap.add_argument("--attn-lora-lr", type=float, default=1.2e-4)
    ap.add_argument("--attn-lora-wd", type=float, default=0.05)
    ap.add_argument("--early-lr-mult", type=float, default=0.50)
    ap.add_argument("--head-lr", type=float, default=2.5e-5)
    ap.add_argument("--wise-alphas", type=str, default="0.35,0.50,0.65,0.80")
    ap.add_argument("--crop-jitter-prob", type=float, default=0.35)
    ap.add_argument("--lp-seeds", type=int, default=3)
    ap.add_argument("--lp-epochs", type=int, default=24)
    ap.add_argument("--hlast-head-epochs", type=int, default=16)
    ap.add_argument("--hlast-k-basis", type=int, default=160)
    ap.add_argument("--hlast-samples-per-nat", type=int, default=16)
    ap.add_argument("--mini-loao-archs", type=str, default="PoET-2,EvoDiff,Dayhoff,ProtMamba")
    ap.add_argument("--gen-protocols", type=str, default="",
                    help="Optional comma-separated v4 generalization protocol names (e.g. lofo_structure_strict,lofo_ssm_strict,loco_homolog_strict) run alongside --mini-loao-archs.")
    ap.add_argument("--loao-lora-archs", type=str, default="PoET-2,EvoDiff")
    ap.add_argument("--loao-lora-epochs", type=int, default=2)
    ap.add_argument("--mmseqs-threads", type=int, default=12)
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.aggregate_only:
        aggregate_and_write_report(args)
    elif args.backbone:
        run_single_backbone_worker(args)
    else:
        raise SystemExit("Specify either `--backbone {esm2_650m,tranception_large}` or `--aggregate-only`.")


if __name__ == "__main__":
    main()
