#!/usr/bin/env python3
"""Pinned-shard, append-only `v4.2 -> v4.3` split ingester (`round2/v4_split/`).

Ingests Wave-7.2 targeted synthetic sequences (`sequences_wave72_filtered/`) plus the newly
Q(L)-unlocked `>=200 aa` Wave-7.1 ZymCTRL pool (`sequences_wave71_filtered/w71_zymctrl_*.fasta`)
onto the frozen `v4.2` base split while guaranteeing:
  1. 100% Pinned Base Invariant: Every existing `v4.2` row (`v4_idx = 0 .. 104,473`, including
     contiguous `bg_nat` `0 .. 33,696`) preserves its exact `v4_idx`, `seq`, `role`, `shard`,
     `fold`, and `subfold` byte-for-byte. Zero reshuffling of Train / OOB / Test!
  2. Symmetric `--alignment-mode 3` Viral Scrubbing: Screens all new candidates (and Wave-7.2
     homolog prompt siblings) bidirectionally (`q->t` and `t->q`) against BOTH
     `viral_ref_sprot_clean.fasta` (`-s 7.5`) and `viral_ref_large_nr90.fasta` (`-s 5.7`, exact
     `v4.2` natural-scrub symmetry) at `>=25%-ID, max(qcov,tcov)>=0.30, e<=5e-2`.
  3. Bidirectional `--alignment-mode 3` Zero-Bridging Gate (Sequence + Exact Template + Matched
     Parent + Homolog Prompt Siblings):
     - Links any pair hitting:
         (a) `fid >= 0.25 and min(qcov, tcov) >= 0.50` (bidirectional homolog)
         (b) `fid >= 0.48 and max(qcov, tcov) >= 0.50` (1-sided truncated/excised copy + SW margin)
         (c) `fid >= 0.35 and max(qcov, tcov) >= 0.80 and e <= 1e-10` (single-domain containment)
         (d) Exact `(pdb, ctx, ec, acc)` template / natural accession ID
         (e) Matched-family `(syn, target bg_nat)` pair
         (f) Homolog conditioning prompt siblings (`inputs_cache/wave72/clusters_*_w72_*.json`)
     - Any candidate (or candidate-to-candidate connected component) touching >=2 distinct
       pinned `v4.2` shards is strictly DROPPED so zero cross-shard bridges ever enter `v4.3`.
  4. Leak-Free Pure-SHA Q(L) Balancing for `zymctrl_base` & `zymctrl_fulldist`:
     - Uses Wave 7.2's new `<200 aa` ZymCTRL sequences to unlock existing viral-clean, bridge-free
       `>=200 aa` Wave-7.1 ZymCTRL sequences under pure deterministic SHA sorting (`KS <= 0.045`
       vs stratum-balanced `bg_nat`).
  5. Residual Deficit Packing for Disconnected New Components + Cryptographic Provenance Stamp:
     - Anchored new components inherit their unique touched `v4.2` shard; disconnected net-new
       components (`DPLM-2` uncond, fresh-EC `ZymCTRL`) pack across shards `0..9` optimizing
       residual per-cell, `(cell, wave)`, and quadratic `N_eff` loads.
     - Records cryptographic `provenance` (`split_sha256` + `base_split_sha256`) in
       `v4_split_metadata.json`.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

ROUND2_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND2_DIR.parent
V4_DIR = ROUND2_DIR / "v4_split"
for _p in (ROUND2_DIR, V4_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import train_pertoken_detector as base  # noqa: E402
from build_clean_w55_holdout_manifest import find_mmseqs_binary  # noqa: E402
from build_v4_unified_split import (  # noqa: E402
    N_FOLDS,
    N_SHARDS,
    N_SUBFOLDS,
    NAT_STRATA_ORDER,
    SEED,
    UnionFind,
    build_natural_accession_index,
    extract_templates_from_header,
    family_group_for_arch,
    norm_trim_sha256,
    parse_fasta_records,
    run_mmseqs_search_cached,
    seq_sha256,
)
from construct_normalizer import normalize_construct_seq  # noqa: E402
from v4_split_loader import compute_v4_split_provenance  # noqa: E402

W72_STEM_TO_CELL: Dict[str, str] = {
    "w72_poet2_struct": "poet2_struct",
    "w72_esm_if1": "ESM-IF1",
    "w72_dplm2_invfold": "dplm2_650m_invfold",
    "w72_esm3": "ESM-3_Open",
    "w72_saprot": "Saprot",
    "w72_proteinmpnn": "ProteinMPNN",
    "w72_poet2_homolog": "poet2_homolog",
    "w72_dayhoff_3b_homolog": "dayhoff_3b_homolog",
    "w72_protmamba_qlfix": "protmamba_qlfix",
    "w72_dplm2_650m_uncond": "dplm2_650m_uncond",
    "w72_dplm2_650m_uncond_soft": "dplm2_650m_uncond_soft",
    "w72_zymctrl_base": "zymctrl_base",
    "w72_zymctrl_fulldist": "zymctrl_fulldist",
}


def ensure_frozen_v42_snapshot(split_dir: Path) -> Path:
    """Persist an immutable compressed snapshot of `v4.2` inside `split_dir/_pinned_v42_snapshot/`
    before updating `split_dir` in-place to `v4.3`, making re-runs 100% deterministic & idempotent."""
    snap_dir = split_dir / "_pinned_v42_snapshot"
    snap_meta_p = snap_dir / "v4_split_metadata.json"
    if snap_meta_p.is_file() and (snap_dir / "v4_sequences.tsv.gz").is_file():
        return snap_dir

    cur_meta_p = split_dir / "v4_split_metadata.json"
    if not cur_meta_p.is_file():
        raise FileNotFoundError(f"Missing base split metadata at {cur_meta_p}")
    cur_meta = json.loads(cur_meta_p.read_text(encoding="utf-8"))
    ver = str(cur_meta.get("version", ""))
    if ver != "v4.2":
        raise RuntimeError(
            f"Cannot initialize `_pinned_v42_snapshot`: current split version is {ver!r} (expected 'v4.2') "
            f"and snapshot {snap_dir} does not exist."
        )

    prov_v42 = compute_v4_split_provenance(split_dir, version="v4.2")
    cur_meta["provenance"] = prov_v42
    snap_dir.mkdir(parents=True, exist_ok=True)
    snap_meta_p.write_text(json.dumps(cur_meta, indent=2) + "\n", encoding="utf-8")
    for fn in ("v4_sequences.tsv", "v4_matched_pairs.tsv", "v4_viral_exclusions.tsv"):
        src = split_dir / fn
        dst = snap_dir / f"{fn}.gz"
        with src.open("rb") as f_in, gzip.open(dst, "wb", compresslevel=6) as f_out:
            shutil.copyfileobj(f_in, f_out)
    print(f"  [Snapshot] Saved immutable v4.2 base snapshot -> {snap_dir} (sha256={prov_v42['split_sha256'][:16]}...)", flush=True)
    return snap_dir


def load_base_records_from_snapshot(snap_dir: Path) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    meta = json.loads((snap_dir / "v4_split_metadata.json").read_text(encoding="utf-8"))
    base_rows: List[Dict[str, Any]] = []
    with gzip.open(snap_dir / "v4_sequences.tsv.gz", "rt", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            base_rows.append(
                {
                    "v4_idx": int(row["v4_idx"]),
                    "seq_sha256": row["seq_sha256"],
                    "norm_trim_sha256": row["norm_trim_sha256"],
                    "seq_len": int(row["seq_len"]),
                    "label": int(row["label"]),
                    "role": row["role"],
                    "cell": row["cell"],
                    "arch": row["arch"],
                    "conditioning": row["conditioning"],
                    "family_group": row["family_group"],
                    "wave": row["wave"],
                    "nat_stratum": row["nat_stratum"],
                    "template_kind": row["template_kind"],
                    "template_id": row["template_id"],
                    "matched_nat_sha": row["matched_nat_sha"],
                    "component_id": int(row["component_id"]),
                    "component_size": int(row["component_size"]),
                    "shard": int(row["shard"]),
                    "fold": int(row["fold"]),
                    "subfold": int(row["subfold"]),
                    "seq": row["seq"],
                }
            )
    pair_rows: List[Dict[str, Any]] = []
    with gzip.open(snap_dir / "v4_matched_pairs.tsv.gz", "rt", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            pair_rows.append(dict(row))
    viral_rows: List[Dict[str, Any]] = []
    with gzip.open(snap_dir / "v4_viral_exclusions.tsv.gz", "rt", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            viral_rows.append(dict(row))
    return meta, base_rows, pair_rows, viral_rows


def _is_homology_edge(
    fid: float,
    evalue: float,
    qcov: float,
    tcov: float,
    min_id: float = 0.25,
    cov: float = 0.50,
    hi_id_1s: float = 0.48,
    dom_id: float = 0.35,
    dom_cov: float = 0.80,
    dom_eval: float = 1e-10,
) -> bool:
    if fid < min_id:
        return False
    if min(qcov, tcov) >= cov:
        return True
    if fid >= hi_id_1s and max(qcov, tcov) >= cov:
        return True
    if fid >= dom_id and max(qcov, tcov) >= dom_cov and evalue <= dom_eval:
        return True
    return False


def select_ql_balanced_zymctrl_additions(
    base_lens: np.ndarray,
    elig_items: Sequence[Tuple[str, str, int, str]],  # (wave, sha, orig_idx, seq)
    nat_cdf: np.ndarray,
    max_ks: float = 0.045,
    keep_all_short_lt: int = 225,
) -> Tuple[Set[str], float]:
    """Deterministic, zero-leakage Q(L) DP selector for ZymCTRL additions on top of pinned `v4.2` rows.

    Sorts within each length bin purely by `(0 if wave == 'wave72' else 1, sha, orig_idx)` — zero
    test-fold, natural-pool, or detector peeking! Keeps all `<225 aa` sequences (retaining Wave 7.2's
    short-tail backfill) and unlocks the exact matching count of `>=225 aa` Wave-7.2 + Wave-7.1 ECs
    such that the combined `v4.2 + additions` empirical CDF stays within `max_ks` of `nat_cdf`.
    """
    Ls = np.arange(50, 501)
    by_len: Dict[int, List[Tuple[int, str, int]]] = defaultdict(list)
    for wv, sh, oidx, seq in elig_items:
        L = len(seq)
        if 50 <= L <= 500:
            prio = 0 if wv == "wave72" else 1
            by_len[L].append((prio, sh, oidx))
    for L in by_len:
        by_len[L].sort()

    p_cum = np.array([int(np.sum(base_lens <= L)) for L in Ls], dtype=np.int32)
    w_cnt = np.array([len(by_len.get(int(L), [])) for L in Ls], dtype=np.int32)
    total_elig = int(w_cnt.sum())

    def _solve(eps: float, short_cut: int) -> Optional[Tuple[List[int], float]]:
        min_short_k = int(sum(w_cnt[i] for i in range(len(Ls)) if Ls[i] < short_cut))
        for k in range(total_elig, min_short_k - 1, -1):
            N = len(base_lens) + k
            if N <= 0:
                continue
            lo = np.ceil(N * (nat_cdf - eps) - 1e-9).astype(int) - p_cum
            hi = np.floor(N * (nat_cdf + eps) + 1e-9).astype(int) - p_cum
            cur_lo, cur_hi = 0, 0
            bounds: List[Tuple[int, int]] = []
            ok = True
            for i in range(len(Ls)):
                step_lo = cur_lo + int(w_cnt[i]) if Ls[i] < short_cut else cur_lo
                step_hi = cur_hi + int(w_cnt[i])
                n_lo = max(step_lo, int(lo[i]))
                n_hi = min(step_hi, int(hi[i]))
                if n_lo > n_hi:
                    ok = False
                    break
                bounds.append((n_lo, n_hi))
                cur_lo, cur_hi = n_lo, n_hi
            if not ok or not (cur_lo <= k <= cur_hi):
                continue
            takes = [0] * len(Ls)
            rem = k
            for i in range(len(Ls) - 1, -1, -1):
                prev_lo, prev_hi = (0, 0) if i == 0 else bounds[i - 1]
                min_t = int(w_cnt[i]) if Ls[i] < short_cut else 0
                t_i = min(int(w_cnt[i]), max(min_t, rem - prev_hi))
                takes[i] = t_i
                rem -= t_i
            assert rem == 0
            comb_cum = p_cum + np.cumsum(takes)
            ks_val = float(np.max(np.abs(comb_cum / float(N) - nat_cdf)))
            return takes, ks_val
        return None

    sol = None
    eps_try = max_ks
    while eps_try <= 0.25 and sol is None:
        sol = _solve(eps_try, keep_all_short_lt)
        eps_try = round(eps_try + 0.002, 4)
    if sol is None:
        sol = _solve(0.25, 0)

    if sol is None:
        raise RuntimeError("Failed to find feasible ZymCTRL Q(L) solution!")
    takes, ks_val = sol
    kept_shas: Set[str] = set()
    for i, L in enumerate(Ls):
        t_i = takes[i]
        if t_i > 0:
            for _, sh, _ in by_len[int(L)][:t_i]:
                kept_shas.add(sh)
    return kept_shas, ks_val


def _pack_unpinned_with_pinned_background(
    records: List[Dict[str, Any]],
    comp_members: Dict[int, List[int]],
    pinned_comp_to_bin: Dict[int, int],
    unpinned_cids: List[int],
    cell_names: List[str],
    n_bins: int,
    seed: int,
) -> Dict[int, int]:
    """Assign `unpinned_cids` into `0 .. n_bins - 1` while accounting for exact existing loads
    from `pinned_comp_to_bin` so net-new components compensate for any residual fold/shard imbalance."""
    if not unpinned_cids:
        return {}

    def _wave_grp(w: str) -> str:
        return "w55" if w in ("w55_mine", "w55_eval") else w

    all_cids = list(pinned_comp_to_bin.keys()) + list(unpinned_cids)
    cell_to_dim = {c: i for i, c in enumerate(cell_names)}
    st_to_dim = {st: len(cell_names) + i for i, st in enumerate(NAT_STRATA_ORDER)}
    mf_dim = len(cell_names) + len(NAT_STRATA_ORDER)

    cw_counts: Counter = Counter()
    nw_counts: Counter = Counter()
    for cid in all_cids:
        for idx in comp_members[cid]:
            r = records[idx]
            if r["role"] == "syn":
                cw_counts[(r["cell"], _wave_grp(r["wave"]))] += 1
            elif r["role"] == "bg_nat":
                nw_counts[(r["nat_stratum"], r["wave"])] += 1
    active_cws = sorted(k for k, v in cw_counts.items() if v >= 15)
    cw_to_dim = {k: mf_dim + 1 + i for i, k in enumerate(active_cws)}
    active_nws = sorted(k for k, v in nw_counts.items() if v >= 15)
    nw_base = mf_dim + 1 + len(active_cws)
    nw_to_dim = {k: nw_base + i for i, k in enumerate(active_nws)}
    sq_glob_dim = nw_base + len(active_nws)
    sq_cell_base = sq_glob_dim + 1
    n_dims = sq_cell_base + len(cell_names)

    comp_vecs: Dict[int, Dict[int, float]] = {}
    totals = np.zeros(n_dims, dtype=np.float64)
    for cid in all_cids:
        vec: Dict[int, float] = defaultdict(float)
        cell_cnt_local: Counter = Counter()
        mems = comp_members[cid]
        for idx in mems:
            rec = records[idx]
            role = rec["role"]
            if role == "syn":
                c = rec["cell"]
                d_c = cell_to_dim[c]
                vec[d_c] += 1.0
                totals[d_c] += 1.0
                cell_cnt_local[c] += 1
                cw_k = (c, _wave_grp(rec["wave"]))
                if cw_k in cw_to_dim:
                    d_cw = cw_to_dim[cw_k]
                    vec[d_cw] += 1.0
                    totals[d_cw] += 1.0
            elif role == "bg_nat":
                d_s = st_to_dim[rec["nat_stratum"]]
                vec[d_s] += 1.0
                totals[d_s] += 1.0
                nw_k = (rec["nat_stratum"], rec["wave"])
                if nw_k in nw_to_dim:
                    d_nw = nw_to_dim[nw_k]
                    vec[d_nw] += 1.0
                    totals[d_nw] += 1.0
            elif role == "mf_train_only":
                vec[mf_dim] += 1.0
                totals[mf_dim] += 1.0
        s2 = float(len(mems) ** 2)
        vec[sq_glob_dim] = s2
        totals[sq_glob_dim] += s2
        for c, cnt in cell_cnt_local.items():
            if cnt >= 2:
                d_sqc = sq_cell_base + cell_to_dim[c]
                c2 = float(cnt ** 2)
                vec[d_sqc] = c2
                totals[d_sqc] += c2
        comp_vecs[cid] = dict(vec)

    dim_weights = np.full(n_dims, 2.0, dtype=np.float64)
    for i in range(len(NAT_STRATA_ORDER)):
        dim_weights[len(cell_names) + i] = 6.0
    dim_weights[mf_dim] = 1.5
    for i in range(len(active_cws)):
        dim_weights[mf_dim + 1 + i] = 0.8
    for i in range(len(active_nws)):
        dim_weights[nw_base + i] = 3.0
    dim_weights[sq_glob_dim] = 8.0
    for i in range(len(cell_names)):
        dim_weights[sq_cell_base + i] = 2.5

    targets = totals / float(n_bins)
    inv_scale = np.where(targets > 0, dim_weights / np.maximum(targets, 1.0), 0.0)

    bin_loads = np.zeros((n_bins, n_dims), dtype=np.float64)
    for cid, b_idx in pinned_comp_to_bin.items():
        vec = comp_vecs[cid]
        if vec:
            dims = np.array(list(vec.keys()), dtype=np.int64)
            vals = np.array(list(vec.values()), dtype=np.float64)
            bin_loads[int(b_idx), dims] += vals

    rng = np.random.RandomState(seed)
    tie_keys = {cid: float(rng.random()) for cid in unpinned_cids}
    unpinned_sorted = sorted(unpinned_cids, key=lambda cid: (-len(comp_members[cid]), tie_keys[cid]))

    out_map: Dict[int, int] = {}
    for cid in unpinned_sorted:
        vec = comp_vecs[cid]
        if not vec:
            best_b = int(np.argmin(bin_loads.sum(axis=1)))
            out_map[cid] = best_b
            continue
        dims = np.array(list(vec.keys()), dtype=np.int64)
        vals = np.array(list(vec.values()), dtype=np.float64)
        cur = bin_loads[:, dims]
        tgt = targets[dims]
        w_sc = inv_scale[dims]
        diff = cur - tgt[None, :]
        denom = np.maximum(tgt[None, :], 1.0)
        delta = np.sum((w_sc[None, :] / denom) * vals[None, :] * (2.0 * diff + vals[None, :]), axis=1)
        best_b = int(np.argmin(delta + rng.uniform(0.0, 1e-12, size=n_bins)))
        bin_loads[best_b, dims] += vals
        out_map[cid] = best_b
    return out_map


def main() -> None:
    ap = argparse.ArgumentParser(description="Pinned-shard append-only v4.2 -> v4.3 split ingester.")
    ap.add_argument("--split-dir", type=str, default=str(V4_DIR))
    ap.add_argument("--wave72-dir", type=str, default=str(REPO_ROOT / "sequences_wave72_filtered"))
    ap.add_argument("--wave71-dir", type=str, default=str(REPO_ROOT / "sequences_wave71_filtered"))
    ap.add_argument("--wave72-inputs-dir", type=str, default=str(ROUND2_DIR / "inputs_cache" / "wave72"))
    ap.add_argument("--viral-ref-fasta", type=str, default=str(ROUND2_DIR / ".natural_build" / "viral_ref_sprot_clean.fasta"))
    ap.add_argument("--viral-large-ref-fasta", type=str, default=str(ROUND2_DIR / ".natural_build" / "viral_ref_large_nr90.fasta"))
    ap.add_argument("--natural-fasta", type=str, default=str(ROUND2_DIR / "natural_strata_12k.fasta"))
    ap.add_argument("--aux-natural-fasta", type=str, default=str(ROUND2_DIR / "natural_aux_hardmine_v26.fasta"))
    ap.add_argument("--matched-family-nat-fasta", type=str, default=str(ROUND2_DIR / "natural_matched_family_v3_w71.fasta"))
    ap.add_argument("--matched-family-pairs-tsv", type=str, default=str(ROUND2_DIR / "matched_family_pairs_v3_w71.tsv"))
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    split_dir = Path(args.split_dir)
    cache_dir = split_dir / "_mmseqs_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    mmseqs_bin = find_mmseqs_binary()

    print("=" * 104, flush=True)
    print("STEP 1: LOAD IMMUTABLE v4.2 BASE SNAPSHOT & VERIFY PINNED INVARIANTS", flush=True)
    print("=" * 104, flush=True)
    snap_dir = ensure_frozen_v42_snapshot(split_dir)
    base_meta, base_records, _base_pair_rows, base_viral_rows = load_base_records_from_snapshot(snap_dir)
    base_prov = base_meta["provenance"]
    n_base = len(base_records)
    clean_names: List[str] = list(base_meta["cell_names"])
    cell_to_arch: Dict[str, str] = {}
    cell_to_cond: Dict[str, str] = {}
    for r in base_records:
        if r["role"] == "syn" and r["cell"] not in cell_to_arch:
            cell_to_arch[r["cell"]] = r["arch"]
            cell_to_cond[r["cell"]] = r["conditioning"]

    base_sha_to_idx: Dict[str, int] = {r["seq_sha256"]: r["v4_idx"] for r in base_records}
    base_norm_shas: Set[str] = {r["norm_trim_sha256"] for r in base_records}
    base_viral_shas: Set[str] = {r["seq_sha256"] for r in base_viral_rows}
    print(
        f"  Loaded pinned v4.2 base: N={n_base:,} rows (sha256={base_prov['split_sha256'][:16]}...), "
        f"max_comp_id={max(r['component_id'] for r in base_records):,}",
        flush=True,
    )

    # Index ALL exact templates `(pdb, ctx, ec, acc)` -> pinned `v4.2` shards & components
    nat_acc_tmpls = build_natural_accession_index(
        [Path(args.natural_fasta), Path(args.aux_natural_fasta), Path(args.matched_family_nat_fasta)]
    )
    manifest_syn_to_tmpl: Dict[str, Tuple[str, str]] = {}
    if Path(args.matched_family_pairs_tsv).is_file():
        with Path(args.matched_family_pairs_tsv).open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                s_sh = (row.get("syn_seq_sha256") or "").strip()
                tk = (row.get("template_kind") or "").strip()
                tid = (row.get("template_id") or "").strip()
                if s_sh and tk in ("pdb", "ctx", "ec") and tid:
                    manifest_syn_to_tmpl.setdefault(s_sh, (tk, tid))

    tmpl_to_base_idxs: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    for r in base_records:
        idx = r["v4_idx"]
        sh = r["seq_sha256"]
        if r["label"] == 1:
            tks: Set[Tuple[str, str]] = set()
            if r["template_kind"] and r["template_id"]:
                tks.add((r["template_kind"], r["template_id"]))
            mtk = manifest_syn_to_tmpl.get(sh)
            if mtk is not None:
                tks.add(mtk)
            for tk, tid in list(tks):
                tmpl_to_base_idxs[(tk, tid)].append(idx)
                if tk in ("pdb", "ctx") and tid:
                    tmpl_to_base_idxs[("acc", tid)].append(idx)
        else:
            for tk_acc in nat_acc_tmpls.get(sh, set()):
                tmpl_to_base_idxs[tk_acc].append(idx)

    # =========================================================================
    # STEP 2: LOAD WAVE-7.2 + UNUSED WAVE-7.1 ZYMCTRL CANDIDATE POOL
    # =========================================================================
    print("\n" + "=" * 104, flush=True)
    print("STEP 2: LOAD WAVE-7.2 (13 CELLS) + UNUSED WAVE-7.1 ZYMCTRL POOL", flush=True)
    print("=" * 104, flush=True)
    w72_dir = Path(args.wave72_dir)
    w71_dir = Path(args.wave71_dir)
    w72_inputs = Path(args.wave72_inputs_dir)

    w72_pair_by_syn_sha: Dict[str, Dict[str, str]] = {}
    w72_pairs_tsv = w72_dir / "w72_matched_pairs.tsv"
    if not w72_pairs_tsv.is_file():
        raise FileNotFoundError(f"Missing {w72_pairs_tsv}")
    with w72_pairs_tsv.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            s_sh = row["syn_seq_sha256"].strip()
            w72_pair_by_syn_sha[s_sh] = row

    # Load Wave-7.2 homolog prompt siblings per aux_id (`clusters_*_w72_*.json`)
    aux_id_to_sib_seqs: Dict[str, List[str]] = defaultdict(list)
    if w72_inputs.is_dir():
        for jf in sorted(w72_inputs.glob("clusters_*_w72_*.json")):
            entries = json.loads(jf.read_text(encoding="utf-8"))
            for ent in entries:
                aid = str(ent.get("aux_id", "")).strip()
                for hs in ent.get("homologs", []) or []:
                    su = str(hs).strip().upper()
                    if su:
                        aux_id_to_sib_seqs[aid].append(su)

    cand_list: List[Dict[str, Any]] = []
    seen_cand_sha: Set[str] = set(base_sha_to_idx.keys()) | set(base_viral_shas)
    seen_cand_norm: Set[str] = set(base_norm_shas)
    dropped_pre = Counter()

    def _register_cand(wave_tag: str, cell_name: str, orig_idx: int, hdr: str, raw_seq: str) -> None:
        seq = raw_seq.strip().upper()
        if not base.is_valid_synthetic_seq(seq) or not (50 <= len(seq) <= 500):
            dropped_pre["invalid_or_len"] += 1
            return
        ns = normalize_construct_seq(seq)
        if len(ns) < 45:
            dropped_pre["norm_len_lt45"] += 1
            return
        sh = seq_sha256(seq)
        if sh in seen_cand_sha:
            if sh in base_viral_shas and sh not in base_sha_to_idx:
                dropped_pre["prior_viral_excl"] += 1
            else:
                dropped_pre["exact_dup"] += 1
            return
        nsh = norm_trim_sha256(seq)
        if nsh in seen_cand_norm:
            dropped_pre["norm_trim_dup"] += 1
            return
        seen_cand_sha.add(sh)
        seen_cand_norm.add(nsh)

        tks: Set[Tuple[str, str]] = set(extract_templates_from_header(hdr))
        mp = w72_pair_by_syn_sha.get(sh)
        matched_nat_sha = ""
        aux_id = ""
        if mp is not None:
            matched_nat_sha = mp["nat_seq_sha256"].strip()
            aux_id = mp.get("nat_id", "").strip()
            tk_m = mp.get("template_kind", "").strip()
            tid_m = mp.get("template_id", "").strip()
            if tk_m in ("pdb", "ctx", "ec") and tid_m:
                tks.add((tk_m, tid_m))
        else:
            m_aid = re.search(r"(?:^|\s)aux_id=(\S+)", hdr)
            if m_aid:
                aux_id = m_aid.group(1)

        graph_tks: Set[Tuple[str, str]] = set(tks)
        for tk, tid in list(tks):
            if tk in ("pdb", "ctx") and tid:
                graph_tks.add(("acc", tid))
        tks_sorted = sorted(tks)
        prim_tk, prim_tid = tks_sorted[0] if tks_sorted else ("", "")

        cand_list.append(
            {
                "cand_idx": len(cand_list),
                "seq_sha256": sh,
                "norm_trim_sha256": nsh,
                "seq_len": len(seq),
                "seq": seq,
                "cell": cell_name,
                "arch": cell_to_arch[cell_name],
                "conditioning": cell_to_cond[cell_name],
                "family_group": family_group_for_arch(cell_to_arch[cell_name]),
                "wave": wave_tag,
                "orig_idx": orig_idx,
                "template_kind": prim_tk,
                "template_id": prim_tid,
                "_all_templates": sorted(graph_tks),
                "matched_nat_sha": matched_nat_sha,
                "aux_id": aux_id,
            }
        )

    for stem, cname in W72_STEM_TO_CELL.items():
        fp = w72_dir / f"{stem}.fasta"
        if not fp.is_file():
            raise FileNotFoundError(f"Missing Wave 7.2 FASTA: {fp}")
        for oidx, (hdr, s) in enumerate(parse_fasta_records(fp)):
            _register_cand("wave72", cname, oidx, hdr, s)

    for z_fn, z_cell in (("w71_zymctrl_base.fasta", "zymctrl_base"), ("w71_zymctrl_fulldist.fasta", "zymctrl_fulldist")):
        fp = w71_dir / z_fn
        if fp.is_file():
            for oidx, (hdr, s) in enumerate(parse_fasta_records(fp)):
                _register_cand("wave71", z_cell, oidx, hdr, s)

    cand_by_wave = Counter(c["wave"] for c in cand_list)
    print(f"  Registered {len(cand_list):,} unique pre-filtered candidates: {dict(cand_by_wave)} | pre-drops={dict(dropped_pre)}", flush=True)

    # =========================================================================
    # STEP 3: SYMMETRIC `--alignment-mode 3` VIRAL SCRUB (CANDS + W72 SIBLINGS)
    # =========================================================================
    print("\n" + "=" * 104, flush=True)
    print("STEP 3: BIDIRECTIONAL `--alignment-mode 3` VIRAL SCRUB (EXACT v4.2 SYMMETRY: sprot_clean -s 7.5 + large_nr90 -s 5.7, c30_e5e2)", flush=True)
    print("=" * 104, flush=True)
    cand_seqs = [c["seq"] for c in cand_list]
    cand_hash_tag = seq_sha256("\n".join(c["seq_sha256"] for c in cand_list))[:12]

    viral_sources = [
        ("sprot_clean", Path(args.viral_ref_fasta), 7.5, 500),
        ("large_nr90", Path(args.viral_large_ref_fasta), 5.7, 200),
    ]
    cand_viral_hit: Dict[int, Tuple[float, float, float, str]] = {}
    viral_hits_by_src: Dict[str, int] = {}
    for src_tag, ref_path, sens, t2q_max in viral_sources:
        sens_tag = str(sens).replace(".", "")
        v_recs = parse_fasta_records(ref_path)
        v_ids = [h.split()[0] for h, _ in v_recs]
        v_seqs = [s for _, s in v_recs]
        q2t = run_mmseqs_search_cached(
            mmseqs_bin=mmseqs_bin,
            q_seqs=cand_seqs,
            t_seqs=v_seqs,
            cache_tsv=cache_dir / f"v43_cands_{cand_hash_tag}_vs_{src_tag}_a3_s{sens_tag}_e5em2_c30_q2t.tsv",
            work_dir=cache_dir,
            tag=f"v43_cand_vs_{src_tag}_q2t",
            min_id=0.25,
            evalue="5e-2",
            cov=0.30,
            cov_mode=2,
            sensitivity=sens,
            alignment_mode=3,
            max_seqs=50,
            threads=int(args.threads),
            self_search=False,
        )
        t2q = run_mmseqs_search_cached(
            mmseqs_bin=mmseqs_bin,
            q_seqs=v_seqs,
            t_seqs=cand_seqs,
            cache_tsv=cache_dir / f"v43_{src_tag}_vs_cands_{cand_hash_tag}_a3_s{sens_tag}_e5em2_c30_t2q.tsv",
            work_dir=cache_dir,
            tag=f"v43_{src_tag}_vs_cand_t2q",
            min_id=0.25,
            evalue="5e-2",
            cov=0.30,
            cov_mode=2,
            sensitivity=sens,
            alignment_mode=3,
            max_seqs=t2q_max,
            threads=int(args.threads),
            self_search=False,
        )
        src_cands: Set[int] = set()
        for tsv_p, is_rev in ((q2t, False), (t2q, True)):
            with tsv_p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    p = line.rstrip("\n").split("\t")
                    if len(p) < 7:
                        continue
                    ci = int(p[1]) if is_rev else int(p[0])
                    vi = int(p[0]) if is_rev else int(p[1])
                    fid = float(p[2])
                    qc = float(p[6]) if is_rev else float(p[5])
                    tc = float(p[5]) if is_rev else float(p[6])
                    if fid >= 0.25 and max(qc, tc) >= 0.30:
                        src_cands.add(ci)
                        prev = cand_viral_hit.get(ci)
                        if prev is None or fid > prev[0]:
                            cand_viral_hit[ci] = (fid, qc, tc, f"{src_tag}:{v_ids[vi]}")
        viral_hits_by_src[src_tag] = len(src_cands)

    viral_by_wave_cell = Counter((cand_list[ci]["wave"], cand_list[ci]["cell"]) for ci in cand_viral_hit)
    print(f"  Viral-excluded candidates: {len(cand_viral_hit):,} | by_source={viral_hits_by_src} | breakdown={dict(viral_by_wave_cell)}", flush=True)

    new_viral_rows: List[Dict[str, Any]] = []
    for ci in sorted(cand_viral_hit.keys()):
        c = cand_list[ci]
        info = cand_viral_hit[ci]
        new_viral_rows.append(
            {
                "seq_sha256": c["seq_sha256"],
                "role": "syn",
                "cell": c["cell"],
                "wave": c["wave"],
                "nat_stratum": "",
                "seq_len": str(c["seq_len"]),
                "max_viral_fid": f"{info[0]:.4f}",
                "qcov": f"{info[1]:.3f}",
                "tcov": f"{info[2]:.3f}",
                "viral_target": info[3],
            }
        )

    # =========================================================================
    # STEP 4: BIDIRECTIONAL `--alignment-mode 3` ZERO-BRIDGING GATE AGAINST v4.2
    # =========================================================================
    print("\n" + "=" * 104, flush=True)
    print("STEP 4: BIDIRECTIONAL `--alignment-mode 3` HOMOLOGY + TEMPLATE + SIBLING ZERO-BRIDGING GATE", flush=True)
    print("=" * 104, flush=True)
    base_seqs = [r["seq"] for r in base_records]

    # 4a. Check Wave-7.2 homolog prompt siblings against viral & v4.2 shards
    uniq_sibs = sorted({s for sibs in aux_id_to_sib_seqs.values() for s in sibs})
    bad_homolog_aux_ids: Set[str] = set()
    if uniq_sibs:
        sib_idx_map = {s: i for i, s in enumerate(uniq_sibs)}
        sib_tag = seq_sha256("\n".join(uniq_sibs))[:12]
        sib_to_v4_shards: Dict[int, Set[int]] = defaultdict(set)
        for dtag, qs, ts, is_rev in (
            ("s2v", uniq_sibs, base_seqs, False),
            ("v2s", base_seqs, uniq_sibs, True),
        ):
            stsv = run_mmseqs_search_cached(
                mmseqs_bin=mmseqs_bin,
                q_seqs=qs,
                t_seqs=ts,
                cache_tsv=cache_dir / f"v43_sibs_{sib_tag}_{dtag}_n{len(base_seqs)}_a3_e5em2_c50_m2.tsv",
                work_dir=cache_dir,
                tag=f"v43_sibs_{dtag}",
                min_id=0.25,
                evalue="5e-2",
                cov=0.50,
                cov_mode=2,
                sensitivity=7.5,
                alignment_mode=3,
                max_seqs=500,
                threads=int(args.threads),
                self_search=False,
            )
            with stsv.open("r", encoding="utf-8") as fh:
                for line in fh:
                    p = line.rstrip("\n").split("\t")
                    if len(p) < 7:
                        continue
                    si = int(p[1]) if is_rev else int(p[0])
                    vi = int(p[0]) if is_rev else int(p[1])
                    fid, ev, qc, tc = float(p[2]), float(p[4]), float(p[5]), float(p[6])
                    if _is_homology_edge(fid, ev, qc, tc):
                        sib_to_v4_shards[si].add(base_records[vi]["shard"])

        for aid, sibs in aux_id_to_sib_seqs.items():
            touched_sh: Set[int] = set()
            for s in sibs:
                touched_sh.update(sib_to_v4_shards.get(sib_idx_map[s], set()))
            if len(touched_sh) >= 2:
                bad_homolog_aux_ids.add(aid)
        print(f"  Screened {len(uniq_sibs):,} unique W72 homolog prompt siblings -> {len(bad_homolog_aux_ids)} multi-shard prompt clusters.", flush=True)

    # 4b. Bidirectional cands <-> v4.2 and cands <-> cands (`--alignment-mode 3`)
    c2v_tsv = run_mmseqs_search_cached(
        mmseqs_bin=mmseqs_bin,
        q_seqs=cand_seqs,
        t_seqs=base_seqs,
        cache_tsv=cache_dir / f"v43_cands_{cand_hash_tag}_vs_v42_n{len(base_seqs)}_a3_e5em2_c50_m2.tsv",
        work_dir=cache_dir,
        tag="v43_cands_vs_v42",
        min_id=0.25,
        evalue="5e-2",
        cov=0.50,
        cov_mode=2,
        sensitivity=7.5,
        alignment_mode=3,
        max_seqs=2000,
        threads=int(args.threads),
        self_search=False,
    )
    v2c_tsv = run_mmseqs_search_cached(
        mmseqs_bin=mmseqs_bin,
        q_seqs=base_seqs,
        t_seqs=cand_seqs,
        cache_tsv=cache_dir / f"v43_v42_n{len(base_seqs)}_vs_cands_{cand_hash_tag}_a3_e5em2_c50_m2.tsv",
        work_dir=cache_dir,
        tag="v43_v42_vs_cands",
        min_id=0.25,
        evalue="5e-2",
        cov=0.50,
        cov_mode=2,
        sensitivity=7.5,
        alignment_mode=3,
        max_seqs=500,
        threads=int(args.threads),
        self_search=False,
    )
    c2c_tsv = run_mmseqs_search_cached(
        mmseqs_bin=mmseqs_bin,
        q_seqs=cand_seqs,
        t_seqs=cand_seqs,
        cache_tsv=cache_dir / f"v43_cands_{cand_hash_tag}_self_a3_e5em2_c50_m2.tsv",
        work_dir=cache_dir,
        tag="v43_cands_self",
        min_id=0.25,
        evalue="5e-2",
        cov=0.50,
        cov_mode=2,
        sensitivity=7.5,
        alignment_mode=3,
        max_seqs=1000,
        threads=int(args.threads),
        self_search=True,
    )

    # Collect direct base indices touched by each candidate (MMseqs2 + template + matched parent + homolog siblings)
    cand_base_links: Dict[int, Set[int]] = defaultdict(set)
    for tsv_p, is_rev in ((c2v_tsv, False), (v2c_tsv, True)):
        with tsv_p.open("r", encoding="utf-8") as fh:
            for line in fh:
                p = line.rstrip("\n").split("\t")
                if len(p) < 7:
                    continue
                ci = int(p[1]) if is_rev else int(p[0])
                vi = int(p[0]) if is_rev else int(p[1])
                fid, ev, qc, tc = float(p[2]), float(p[4]), float(p[5]), float(p[6])
                if _is_homology_edge(fid, ev, qc, tc):
                    cand_base_links[ci].add(vi)

    for ci, c in enumerate(cand_list):
        if c["matched_nat_sha"]:
            if c["matched_nat_sha"] not in base_sha_to_idx:
                # Target natural missing from active v4.2 -> drop!
                cand_viral_hit.setdefault(ci, (1.0, 1.0, 1.0, "missing_target_nat"))
                continue
            cand_base_links[ci].add(base_sha_to_idx[c["matched_nat_sha"]])
        for tk in c["_all_templates"]:
            for bi in tmpl_to_base_idxs.get(tk, []):
                cand_base_links[ci].add(bi)

    # Drop candidates failing viral scrub, bad homolog sibling check, or direct >=2-shard bridging!
    bridge_dropped: Dict[int, str] = {}
    for ci, c in enumerate(cand_list):
        if ci in cand_viral_hit:
            continue
        if c["aux_id"] and c["aux_id"] in bad_homolog_aux_ids:
            bridge_dropped[ci] = "homolog_prompt_bridge"
            continue
        b_shards = {base_records[bi]["shard"] for bi in cand_base_links.get(ci, set())}
        if len(b_shards) >= 2:
            bridge_dropped[ci] = f"direct_multi_shard({sorted(b_shards)})"

    # Also build cand <-> cand edges (MMseqs2 + shared exact template among non-excluded candidates)
    cand_adj: Dict[int, Set[int]] = defaultdict(set)
    with c2c_tsv.open("r", encoding="utf-8") as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) < 7:
                continue
            qi, ti = int(p[0]), int(p[1])
            if qi == ti or qi in cand_viral_hit or ti in cand_viral_hit or qi in bridge_dropped or ti in bridge_dropped:
                continue
            fid, ev, qc, tc = float(p[2]), float(p[4]), float(p[5]), float(p[6])
            if _is_homology_edge(fid, ev, qc, tc):
                cand_adj[qi].add(ti)
                cand_adj[ti].add(qi)

    tmpl_to_cands: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    for ci, c in enumerate(cand_list):
        if ci in cand_viral_hit or ci in bridge_dropped:
            continue
        for tk in c["_all_templates"]:
            tmpl_to_cands[tk].append(ci)
    for tk, cis in tmpl_to_cands.items():
        if len(cis) > 1:
            c0 = cis[0]
            for cj in cis[1:]:
                cand_adj[c0].add(cj)
                cand_adj[cj].add(c0)

    # Check transitive cand-component bridges across >=2 pinned shards & prune deterministically
    active_cands: Set[int] = {
        ci for ci in range(len(cand_list)) if ci not in cand_viral_hit and ci not in bridge_dropped
    }
    while True:
        uf_c = UnionFind(len(cand_list))
        for ci in active_cands:
            for cj in cand_adj.get(ci, set()):
                if cj in active_cands:
                    uf_c.union(ci, cj)
        comp_cands: Dict[int, List[int]] = defaultdict(list)
        for ci in active_cands:
            comp_cands[uf_c.find(ci)].append(ci)

        newly_pruned = 0
        for mems in comp_cands.values():
            sh_counts: Counter = Counter()
            for ci in mems:
                for bi in cand_base_links.get(ci, set()):
                    sh_counts[base_records[bi]["shard"]] += 1
            if len(sh_counts) >= 2:
                # Keep the majority/lowest-index shard and prune members anchored to conflicting shards
                keep_shard = sorted(sh_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
                pruned_here = [
                    ci for ci in mems
                    if {base_records[bi]["shard"] for bi in cand_base_links.get(ci, set())} - {keep_shard}
                ]
                if not pruned_here:
                    pruned_here = mems
                for ci in pruned_here:
                    active_cands.discard(ci)
                    bridge_dropped[ci] = "transitive_cand_component_bridge"
                    newly_pruned += 1
        if newly_pruned == 0:
            break

    br_by_wave_cell = Counter((cand_list[ci]["wave"], cand_list[ci]["cell"]) for ci in bridge_dropped)
    print(
        f"  Zero-bridging gate dropped {len(bridge_dropped):,} candidates -> {len(active_cands):,} clean bridge-free candidates "
        f"(drops={dict(br_by_wave_cell)})",
        flush=True,
    )

    # =========================================================================
    # STEP 5: LEAK-FREE PURE-SHA Q(L) BALANCING FOR ZYMCTRL ADDITIONS
    # =========================================================================
    print("\n" + "=" * 104, flush=True)
    print("STEP 5: LEAK-FREE PURE-SHA Q(L) BALANCING FOR ZYMCTRL (WAVE 7.2 + UNLOCKED WAVE 7.1)", flush=True)
    print("=" * 104, flush=True)
    Ls = np.arange(50, 501)
    nat_cdf_bal = np.zeros(len(Ls), dtype=np.float64)
    for st_n in NAT_STRATA_ORDER:
        arr_st = np.array([r["seq_len"] for r in base_records if r["role"] == "bg_nat" and r["nat_stratum"] == st_n], dtype=np.int32)
        nat_cdf_bal += 0.25 * np.array([float(np.mean(arr_st <= L)) for L in Ls], dtype=np.float64)

    zym_kept_shas: Dict[str, Set[str]] = {}
    zym_ql_stats: Dict[str, Any] = {}
    for zc in ("zymctrl_base", "zymctrl_fulldist"):
        base_z_lens = np.array([r["seq_len"] for r in base_records if r["role"] == "syn" and r["cell"] == zc], dtype=np.int32)
        elig_z = [
            (cand_list[ci]["wave"], cand_list[ci]["seq_sha256"], cand_list[ci]["orig_idx"], cand_list[ci]["seq"])
            for ci in sorted(active_cands)
            if cand_list[ci]["cell"] == zc
        ]
        kept_z, ks_z = select_ql_balanced_zymctrl_additions(base_z_lens, elig_z, nat_cdf_bal, max_ks=0.045)
        zym_kept_shas[zc] = kept_z
        by_wv = Counter(cand_list[ci]["wave"] for ci in active_cands if cand_list[ci]["cell"] == zc and cand_list[ci]["seq_sha256"] in kept_z)
        zym_ql_stats[zc] = {
            "v42_count": int(len(base_z_lens)),
            "added_total": int(len(kept_z)),
            "added_by_wave": dict(by_wv),
            "v43_total": int(len(base_z_lens) + len(kept_z)),
            "ks_vs_nat_bal": round(ks_z, 4),
        }
        print(
            f"  {zc:<20}: v4.2={len(base_z_lens):4d} + added={len(kept_z):4d} {dict(by_wv)} -> v4.3={len(base_z_lens)+len(kept_z):4d} (KS={ks_z:.4f})",
            flush=True,
        )

    final_cands: List[int] = [
        ci for ci in sorted(active_cands)
        if cand_list[ci]["cell"] not in zym_kept_shas or cand_list[ci]["seq_sha256"] in zym_kept_shas[cand_list[ci]["cell"]]
    ]
    final_by_wave_cell = Counter((cand_list[ci]["wave"], cand_list[ci]["cell"]) for ci in final_cands)
    print(f"  Total accepted v4.3 additions: {len(final_cands):,} sequences across {len(final_by_wave_cell)} (wave, cell) buckets.", flush=True)

    # =========================================================================
    # STEP 6: PINNED COMPONENT & SHARD ASSIGNMENT + RESIDUAL DEFICIT PACKING
    # =========================================================================
    print("\n" + "=" * 104, flush=True)
    print("STEP 6: PINNED-SHARD ATTACHMENT & RESIDUAL DEFICIT PACKING FOR NET-NEW COMPONENTS", flush=True)
    print("=" * 104, flush=True)

    # Build combined records list: exact base_records[0 .. n_base-1] followed by final_cands[n_base .. n_tot-1]
    records: List[Dict[str, Any]] = [dict(r) for r in base_records]
    cand_to_v4_idx: Dict[int, int] = {}
    for ci in final_cands:
        c = cand_list[ci]
        v4_i = len(records)
        cand_to_v4_idx[ci] = v4_i
        records.append(
            {
                "v4_idx": v4_i,
                "seq_sha256": c["seq_sha256"],
                "norm_trim_sha256": c["norm_trim_sha256"],
                "seq_len": c["seq_len"],
                "label": 1,
                "role": "syn",
                "cell": c["cell"],
                "arch": c["arch"],
                "conditioning": c["conditioning"],
                "family_group": c["family_group"],
                "wave": c["wave"],
                "nat_stratum": "",
                "template_kind": c["template_kind"],
                "template_id": c["template_id"],
                "matched_nat_sha": c["matched_nat_sha"],
                "component_id": -1,
                "component_size": 1,
                "shard": -1,
                "fold": -1,
                "subfold": -1,
                "seq": c["seq"],
            }
        )

    n_tot = len(records)
    uf_tot = UnionFind(n_tot)
    # 1. Union existing base components (strictly intra-shard!)
    base_comp_groups: Dict[int, List[int]] = defaultdict(list)
    for i in range(n_base):
        base_comp_groups[base_records[i]["component_id"]].append(i)
    for mems in base_comp_groups.values():
        for j in mems[1:]:
            uf_tot.union(mems[0], j)

    # 2. Union new <-> base links (guaranteed <=1 base shard per new component!) and new <-> new links
    final_cand_set = set(final_cands)
    for ci in final_cands:
        vi = cand_to_v4_idx[ci]
        for bi in cand_base_links.get(ci, set()):
            assert base_records[bi]["shard"] >= 0
            uf_tot.union(vi, bi)
        for cj in cand_adj.get(ci, set()):
            if cj in final_cand_set:
                uf_tot.union(vi, cand_to_v4_idx[cj])

    # Group connected components and verify ZERO cross-shard merging of base nodes!
    raw_groups: Dict[int, List[int]] = defaultdict(list)
    for i in range(n_tot):
        raw_groups[uf_tot.find(i)].append(i)

    # Assign canonical component IDs:
    # - Any component containing >=1 base node keeps the minimum base `component_id` among its base members
    #   and MUST have all base members in the exact same pinned shard!
    # - Purely net-new components get sequential `component_id`s starting at `max_base_cid + 1`.
    max_base_cid = max(r["component_id"] for r in base_records)
    next_new_cid = max_base_cid + 1
    comp_members: Dict[int, List[int]] = {}
    pinned_comp_to_shard: Dict[int, int] = {}
    unpinned_cids: List[int] = []

    for root in sorted(raw_groups.keys(), key=lambda rt: min(raw_groups[rt])):
        mems = sorted(raw_groups[root])
        base_mems = [i for i in mems if i < n_base]
        if base_mems:
            b_shards = {base_records[i]["shard"] for i in base_mems}
            assert len(b_shards) == 1, f"CRITICAL BUG: Component merged base nodes across shards {b_shards}!"
            sh_pin = next(iter(b_shards))
            cid_use = min(base_records[i]["component_id"] for i in base_mems)
            while cid_use in comp_members:
                cid_use = next_new_cid
                next_new_cid += 1
            comp_members[cid_use] = mems
            pinned_comp_to_shard[cid_use] = sh_pin
        else:
            cid_use = next_new_cid
            next_new_cid += 1
            comp_members[cid_use] = mems
            unpinned_cids.append(cid_use)

    n_anchored_new = sum(1 for cid in pinned_comp_to_shard for i in comp_members[cid] if i >= n_base)
    n_unpinned_new = sum(len(comp_members[cid]) for cid in unpinned_cids)
    print(
        f"  New sequences anchored to existing v4.2 shard: {n_anchored_new:,} | "
        f"Net-new disconnected sequences: {n_unpinned_new:,} across {len(unpinned_cids):,} components",
        flush=True,
    )

    # Hierarchical 2-stage residual deficit packing for net-new components (5 folds -> 2 subfolds)
    pinned_comp_to_fold = {cid: sh // N_SUBFOLDS for cid, sh in pinned_comp_to_shard.items()}
    unpinned_to_fold = _pack_unpinned_with_pinned_background(
        records=records,
        comp_members=comp_members,
        pinned_comp_to_bin=pinned_comp_to_fold,
        unpinned_cids=unpinned_cids,
        cell_names=clean_names,
        n_bins=N_FOLDS,
        seed=SEED + 720,
    )

    comp_to_shard: Dict[int, int] = dict(pinned_comp_to_shard)
    for f in range(N_FOLDS):
        pin_sub_f = {cid: sh % N_SUBFOLDS for cid, sh in pinned_comp_to_shard.items() if (sh // N_SUBFOLDS) == f}
        unpin_f = [cid for cid in unpinned_cids if unpinned_to_fold[cid] == f]
        sub_map = _pack_unpinned_with_pinned_background(
            records=records,
            comp_members=comp_members,
            pinned_comp_to_bin=pin_sub_f,
            unpinned_cids=unpin_f,
            cell_names=clean_names,
            n_bins=N_SUBFOLDS,
            seed=SEED + 730 + 17 * f,
        )
        for cid, sf in sub_map.items():
            comp_to_shard[cid] = f * N_SUBFOLDS + sf

    for cid, mems in comp_members.items():
        sh_id = comp_to_shard[cid]
        csz = len(mems)
        for idx in mems:
            records[idx]["component_id"] = cid
            records[idx]["component_size"] = csz
            records[idx]["shard"] = sh_id
            records[idx]["fold"] = sh_id // N_SUBFOLDS
            records[idx]["subfold"] = sh_id % N_SUBFOLDS

    # HARD VERIFICATION OF 100% PINNED BASE INVARIANT (`0 .. n_base - 1`)
    for i in range(n_base):
        br = base_records[i]
        nr = records[i]
        assert nr["v4_idx"] == br["v4_idx"] == i
        assert nr["seq"] == br["seq"] and nr["seq_sha256"] == br["seq_sha256"]
        assert nr["role"] == br["role"] and nr["cell"] == br["cell"]
        assert nr["shard"] == br["shard"], f"Base row {i} shard mutated {br['shard']} -> {nr['shard']}!"
        assert nr["fold"] == br["fold"] and nr["subfold"] == br["subfold"]

    # Summary stats
    fold_neff: Dict[str, Any] = {}
    print("\n  v4.3 Fold Kish N_eff & top-5 component sizes:", flush=True)
    for f in range(N_FOLDS):
        cs = Counter(r["component_id"] for r in records if r["fold"] == f)
        vals = np.array(list(cs.values()), dtype=np.float64)
        n_f = float(vals.sum())
        neff = float((n_f ** 2) / np.sum(vals ** 2))
        top5 = sorted((int(v) for v in vals), reverse=True)[:5]
        fold_neff[f"fold_{f}"] = {"n_total": int(n_f), "n_comps": len(vals), "n_eff": round(neff, 1), "top5": top5}
        print(f"    Fold {f}: N={int(n_f):5d} | comps={len(vals):5d} | N_eff={neff:7.1f} | top5={top5}", flush=True)

    fold_cell_matrix: Dict[str, List[int]] = {}
    min_cell_fold_n = 10**9
    for c in clean_names:
        cnts = [sum(1 for r in records if r["role"] == "syn" and r["cell"] == c and r["fold"] == f) for f in range(N_FOLDS)]
        fold_cell_matrix[c] = cnts
        min_cell_fold_n = min(min_cell_fold_n, min(cnts))

    print("\n  Updated cells in v4.3 (5-fold counts):", flush=True)
    for c in sorted({cand_list[ci]["cell"] for ci in final_cands}):
        cnts = fold_cell_matrix[c]
        old_tot = sum(base_meta["fold_syn_by_cell"][c])
        print(f"    {c:<26}: {cnts} (v4.2={old_tot:4d} -> v4.3={sum(cnts):4d}, +{sum(cnts)-old_tot:4d})", flush=True)

    if args.dry_run:
        print(f"\n[--dry-run complete in {time.time() - t0:.1f}s; no files modified]", flush=True)
        return

    # =========================================================================
    # STEP 7: WRITE v4.3 MANIFESTS + CRYPTOGRAPHIC PROVENANCE HASH
    # =========================================================================
    print("\n" + "=" * 104, flush=True)
    print("STEP 7: WRITE v4.3 MANIFESTS & PROVENANCE STAMP", flush=True)
    print("=" * 104, flush=True)

    seq_tsv = split_dir / "v4_sequences.tsv"
    seq_cols = [
        "v4_idx", "seq_sha256", "norm_trim_sha256", "seq_len", "label", "role",
        "cell", "arch", "conditioning", "family_group", "wave", "nat_stratum",
        "template_kind", "template_id", "matched_nat_sha",
        "component_id", "component_size", "shard", "fold", "subfold", "seq",
    ]
    with seq_tsv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=seq_cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(records)

    sha_to_idx_all = {r["seq_sha256"]: r["v4_idx"] for r in records}
    pair_rows_out: List[Dict[str, Any]] = []
    for r in records:
        if r["role"] == "syn" and r["matched_nat_sha"]:
            nr = records[sha_to_idx_all[r["matched_nat_sha"]]]
            assert r["component_id"] == nr["component_id"], "Matched pair split across components!"
            assert r["shard"] == nr["shard"], "Matched pair split across shards!"
            pair_rows_out.append(
                {
                    "syn_v4_idx": r["v4_idx"],
                    "nat_v4_idx": nr["v4_idx"],
                    "syn_sha256": r["seq_sha256"],
                    "nat_sha256": nr["seq_sha256"],
                    "cell": r["cell"],
                    "arch": r["arch"],
                    "conditioning": r["conditioning"],
                    "nat_role": nr["role"],
                    "nat_stratum": nr["nat_stratum"],
                    "component_id": r["component_id"],
                    "shard": r["shard"],
                    "fold": r["fold"],
                    "subfold": r["subfold"],
                }
            )

    pairs_tsv = split_dir / "v4_matched_pairs.tsv"
    with pairs_tsv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "syn_v4_idx", "nat_v4_idx", "syn_sha256", "nat_sha256", "cell", "arch",
                "conditioning", "nat_role", "nat_stratum", "component_id", "shard", "fold", "subfold",
            ],
            delimiter="\t",
        )
        w.writeheader()
        w.writerows(pair_rows_out)

    all_viral_rows = list(base_viral_rows) + new_viral_rows
    viral_tsv = split_dir / "v4_viral_exclusions.tsv"
    with viral_tsv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "seq_sha256", "role", "cell", "wave", "nat_stratum", "seq_len",
                "max_viral_fid", "qcov", "tcov", "viral_target",
            ],
            delimiter="\t",
        )
        w.writeheader()
        w.writerows(all_viral_rows)

    role_counts = Counter(r["role"] for r in records)
    st_counts = Counter(r["nat_stratum"] for r in records if r["role"] == "bg_nat")
    viral_by_role = Counter(r["role"] for r in all_viral_rows)
    syn_tot_by_fold = [sum(1 for r in records if r["role"] == "syn" and r["fold"] == f) for f in range(N_FOLDS)]

    all_sizes = sorted((len(v) for v in comp_members.values()), reverse=True)
    comp_stats_v43 = {
        "n_nodes": n_tot,
        "n_components": len(all_sizes),
        "n_singletons": sum(1 for s in all_sizes if s == 1),
        "max_component_size": all_sizes[0] if all_sizes else 0,
        "top20_sizes": all_sizes[:20],
        "n_ge10": sum(1 for s in all_sizes if s >= 10),
        "n_ge100": sum(1 for s in all_sizes if s >= 100),
        "n_ge1000": sum(1 for s in all_sizes if s >= 1000),
    }

    prov_v43 = compute_v4_split_provenance(split_dir, version="v4.3")
    prov_v43["base_version"] = "v4.2"
    prov_v43["base_split_sha256"] = str(base_prov["split_sha256"])
    prov_v43["pinned_base_rows"] = int(n_base)

    meta_out = dict(base_meta)
    meta_out["version"] = "v4.3"
    meta_out["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    meta_out["provenance"] = prov_v43
    meta_out["mmseqs_params"] = {
        **dict(base_meta.get("mmseqs_params", {})),
        "v43_ingest_mode": "pinned_shard_append_only",
        "v43_high_id_onesided_thresh": 0.48,
        "v43_domain_containment_rule": "fid>=0.35 & max_cov>=0.80 & e<=1e-10",
    }
    meta_out["v43_ingest_summary"] = {
        "base_version": "v4.2",
        "base_active_rows_pinned": n_base,
        "appended_rows": len(final_cands),
        "appended_by_wave_cell": {f"{w}:{c}": n for (w, c), n in sorted(final_by_wave_cell.items())},
        "viral_dropped_cands": len(cand_viral_hit),
        "viral_hits_by_source": viral_hits_by_src,
        "bridge_dropped_cands": len(bridge_dropped),
        "homolog_prompt_multi_shard_clusters": len(bad_homolog_aux_ids),
        "anchored_new_seqs": n_anchored_new,
        "unpinned_packed_new_seqs": n_unpinned_new,
        "zymctrl_ql_unlock": zym_ql_stats,
    }
    meta_out["fold_neff"] = fold_neff
    meta_out["corpus_totals"] = {
        **dict(base_meta.get("corpus_totals", {})),
        "total_active": len(records),
        "by_role": dict(role_counts),
        "bg_nat_by_stratum": dict(st_counts),
        "active_matched_pairs": len(pair_rows_out),
        "viral_excluded_by_role": dict(viral_by_role),
        "min_cell_fold_n": int(min_cell_fold_n),
    }
    meta_out["component_stats_m0"] = comp_stats_v43
    meta_out["fold_syn_totals"] = syn_tot_by_fold
    meta_out["fold_syn_by_cell"] = fold_cell_matrix

    meta_json = split_dir / "v4_split_metadata.json"
    meta_json.write_text(json.dumps(meta_out, indent=2) + "\n", encoding="utf-8")

    print(f"\nWrote pinned v4.3 split artifacts to {split_dir} in {time.time() - t0:.1f}s:", flush=True)
    print(f"  - {seq_tsv} ({len(records):,} rows; 0..{n_base-1} 100% pinned to v4.2)", flush=True)
    print(f"  - {pairs_tsv} ({len(pair_rows_out):,} matched pairs, 100% same-shard)", flush=True)
    print(f"  - {viral_tsv} ({len(all_viral_rows):,} symmetric viral exclusions)", flush=True)
    print(f"  - {meta_json} (split_sha256={prov_v43['split_sha256']})", flush=True)


if __name__ == "__main__":
    main()
