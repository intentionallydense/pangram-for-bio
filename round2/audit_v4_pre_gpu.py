#!/usr/bin/env python3
"""Comprehensive Pre-GPU Forensic & Baseline Audit of the `v4` Unified Split (`round2/v4_split/`).

Modules (select via `--modules 1,2,3,4,5` or `all`):
  1. Symmetric Viral Scrubbing Comparison:
     Compares `viral_ref_sprot_clean.fasta` (17.7k) vs `viral_ref_large_nr90.fasta` (368k)
     identically on `syn`, `bg_nat`, and `mf_train_only` across cutoffs (`cov>=0.50`, `cov>=0.30`,
     `local aln>=40aa`, `e<=1e-2` vs `e<=5e-2`), reporting per-role, per-cell, and per-stratum drop rates.
  2. Deep Homology, Motif, Pfam & Lockbox Leakage:
     - Root-causes Fold-0 residual MMseqs2 hits (incl. >=50%-ID hits)
     - Tests `-e 1e-1` and local-domain (`-c 0.30 -e 1e-3`) cross-fold leakage
     - Checks Pfam superfamily overlap across `pdb` templates (all 5 folds) via `pdb_chain_pfam.tsv.gz`
     - Checks exact trimmed peptide k-mer overlap (`k=8,10,12`) across folds (all 5 folds)
     - Checks sequence-level overlap against the 19 untouched `sequences_pilot/` cells
  3. Full 96-dim Confounder, Fold-Exchangeability & `Nat12k`-vs-`AuxV26` Audit:
     - All 31 cells x all 5 folds Train-vs-Test adversarial validation (96d HGB)
     - Train-vs-OOB and OOB-vs-Test adversarial validation
     - 5-way Fold-ID classifier (tests fold exchangeability across Folds 0..4)
     - `Nat12k` vs `AuxV26` adversarial validation per stratum + top shifted features
     - Construct-tag strip rate & length KS/AUC across all 31 cells vs 4 natural strata
  4. CPU Classical Shortcut Baselines & Eval Metric Sensitivity (All 5 Folds + Key Gen Protocols):
     - Length-only HGB, 20-AA LogReg, 96d Biophysical HGB, and Char 2-3-mer TF-IDF + LogReg
     - Unweighted pooled vs Stratum-balanced (25% each) vs `Nat12k`-only vs `AuxV26`-only FPR
     - OOB-to-test 1% FPR threshold calibration error (`oob_shards_count=1` vs `2`)
     - Per-cell shortcut ceiling & empirical Fold-0 vs Folds 1-4 spread
  5. Training-Weight Skew & Protocol Sanity Audit (Full + all 17 Generalization Protocols).

Outputs (merged across incremental module runs into `round2/v4_split/`):
  - `v4_pre_gpu_audit_summary.json`
  - `v4_pre_gpu_audit_report.txt`
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import argparse
import csv
import gzip
import json
import math
import shutil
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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROUND2_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND2_DIR.parent
V4_DIR = ROUND2_DIR / "v4_split"
NAT_BUILD_DIR = ROUND2_DIR / ".natural_build"

for _p in (ROUND2_DIR, V4_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audit_full_dataset_confounders as afc  # noqa: E402
from build_clean_w55_holdout_manifest import find_mmseqs_binary  # noqa: E402
from build_v4_unified_split import norm_trim_sha256, parse_fasta_records  # noqa: E402
from construct_normalizer import normalize_construct_seq, strip_construct_tags  # noqa: E402
from v4_split_loader import NAT_STRATA_ORDER, V4Dataset, build_v4_split, load_v4_dataset  # noqa: E402

SEED = 42
IDX_ALL = list(range(0, 22)) + list(range(24, 86)) + list(range(90, 102))
FEAT_NAMES_ALL = [afc.SCALAR_FEAT_NAMES[i] for i in IDX_ALL]


def run_mmseqs_bidir_full(
    mmseqs_bin: Path,
    q_seqs: Sequence[str],
    t_seqs: Sequence[str],
    cache_dir: Path,
    tag: str,
    min_id: float = 0.25,
    evalue: str = "5e-2",
    sensitivity: float = 7.5,
    cov: float = 0.0,
    cov_mode: int = 2,
    max_seqs: int = 200,
    threads: int = 8,
    bidirectional: bool = True,
) -> Path:
    """Run bidirectional MMseqs2 easy-search saving `q,t,fident,alnlen,evalue,qcov,tcov` (cached)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_tsv = cache_dir / f"{tag}.tsv"
    if out_tsv.is_file() and out_tsv.stat().st_size > 0:
        print(f"  [MMseqs2 cache hit] {out_tsv.name}", flush=True)
        return out_tsv

    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix=f"pregpu_{tag}_") as td_s:
        td = Path(td_s)
        q_fa = td / "q.fasta"
        t_fa = td / "t.fasta"
        with q_fa.open("w", encoding="utf-8") as fq:
            for i, s in enumerate(q_seqs):
                fq.write(f">{i}\n{s}\n")
        with t_fa.open("w", encoding="utf-8") as ft:
            for i, s in enumerate(t_seqs):
                ft.write(f">{i}\n{s}\n")

        def _one(src: Path, dst: Path, res: Path, scr: Path) -> None:
            cmd = [
                str(mmseqs_bin), "easy-search", str(src), str(dst), str(res), str(scr),
                "-s", str(sensitivity),
                "-e", str(evalue),
                "--min-seq-id", str(min_id),
                "--max-seqs", str(max_seqs),
                "--threads", str(threads),
                "--format-output", "query,target,fident,alnlen,evalue,qcov,tcov",
                "-v", "0",
            ]
            if cov > 0.0:
                cmd.extend(["-c", str(cov), "--cov-mode", str(cov_mode)])
            subprocess.run(cmd, check=True)

        fwd_tsv = td / "fwd.tsv"
        print(
            f"  [MMseqs2 run] {tag}: Q={len(q_seqs):,} x T={len(t_seqs):,} "
            f"(-s {sensitivity} -e {evalue} --min-seq-id {min_id} c={cov} bidir={bidirectional})...",
            flush=True,
        )
        _one(q_fa, t_fa, fwd_tsv, td / "scr_fwd")

        # Merge fwd & rev into canonical query-indexed TSV (keep all hits with max(fident) per (q,t))
        best_pair: Dict[Tuple[int, int], Tuple[float, int, float, float, float]] = {}
        if fwd_tsv.is_file():
            with fwd_tsv.open("r", encoding="utf-8") as fh:
                for line in fh:
                    p = line.rstrip("\n").split("\t")
                    if len(p) < 7:
                        continue
                    qi, ti = int(p[0]), int(p[1])
                    val = (float(p[2]), int(p[3]), float(p[4]), float(p[5]), float(p[6]))
                    prev = best_pair.get((qi, ti))
                    if prev is None or (val[0], val[1], -val[2]) > (prev[0], prev[1], -prev[2]):
                        best_pair[(qi, ti)] = val

        if bidirectional:
            rev_tsv = td / "rev.tsv"
            _one(t_fa, q_fa, rev_tsv, td / "scr_rev")
            if rev_tsv.is_file():
                with rev_tsv.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        p = line.rstrip("\n").split("\t")
                        if len(p) < 7:
                            continue
                        ti, qi = int(p[0]), int(p[1])
                        # In rev, p[5] is tcov and p[6] is qcov
                        val = (float(p[2]), int(p[3]), float(p[4]), float(p[6]), float(p[5]))
                        prev = best_pair.get((qi, ti))
                        if prev is None or (val[0], val[1], -val[2]) > (prev[0], prev[1], -prev[2]):
                            best_pair[(qi, ti)] = val

        tmp_out = out_tsv.with_suffix(".tmp.tsv")
        with tmp_out.open("w", encoding="utf-8") as fo:
            for (qi, ti), (fid, aln, ev, qc, tc) in best_pair.items():
                fo.write(f"{qi}\t{ti}\t{fid:.4f}\t{aln}\t{ev:.3e}\t{qc:.3f}\t{tc:.3f}\n")
        os.replace(tmp_out, out_tsv)
    print(f"  [MMseqs2 done] {tag} ({len(best_pair):,} pairs) in {time.time() - t0:.1f}s", flush=True)
    return out_tsv


# =============================================================================
# MODULE 1: SYMMETRIC VIRAL SCRUBBING COMPARISON (SPROT-CLEAN vs LARGE-NR90)
# =============================================================================
def run_module_1(ds: V4Dataset, mmseqs_bin: Path, threads: int, log) -> Dict[str, Any]:
    log("\n" + "=" * 116)
    log("MODULE 1: SYMMETRIC VIRAL SCRUBBING COMPARISON (CLEAN SPROT 17.7k vs LARGE REFSEQ+PDB+SPROT NR90 368k)")
    log("=" * 116)
    cache_dir = ds.split_dir / "_mmseqs_cache" / "pre_gpu_audit"
    sprot_fa = NAT_BUILD_DIR / "viral_ref_sprot_clean.fasta"
    large_fa = NAT_BUILD_DIR / "viral_ref_large_nr90.fasta"

    sprot_recs = parse_fasta_records(sprot_fa)
    large_recs = parse_fasta_records(large_fa)
    sprot_seqs = [s for _, s in sprot_recs]
    large_seqs = [s for _, s in large_recs]

    # Run symmetric searches on all 113,949 active v4 sequences
    # 1) vs SProt clean (17.7k) at -s 7.5 bidir uncapped cov
    tsv_sp = run_mmseqs_bidir_full(
        mmseqs_bin, ds.all_seqs, sprot_seqs, cache_dir,
        tag=f"v4active_n{len(ds.all_seqs)}_vs_sprot_clean_s75_e5e2_c0",
        min_id=0.25, evalue="5e-2", sensitivity=7.5, cov=0.0, max_seqs=100, threads=threads, bidirectional=True,
    )
    # 2) vs Large NR90 (368k) at -s 5.7 (MMseqs2 default) forward + reverse uncapped cov
    tsv_lg = run_mmseqs_bidir_full(
        mmseqs_bin, ds.all_seqs, large_seqs, cache_dir,
        tag=f"v4active_n{len(ds.all_seqs)}_vs_large_nr90_s57_e5e2_c0",
        min_id=0.25, evalue="5e-2", sensitivity=5.7, cov=0.0, max_seqs=50, threads=threads, bidirectional=True,
    )

    cutoffs = [
        ("c50_e1e2", 1e-2, 0.50, 0),
        ("c50_e5e2", 5e-2, 0.50, 0),
        ("c30_e1e2", 1e-2, 0.30, 0),
        ("loc40_e1e2", 1e-2, 0.0, 40),
        ("loc40_e5e2", 5e-2, 0.0, 40),
    ]

    role_totals = Counter(ds.roles)
    cell_totals = Counter(ds.cells[i] for i in range(len(ds.all_seqs)) if ds.roles[i] == "syn")
    st_totals = Counter(ds.nat_strata[i] for i in range(len(ds.all_seqs)) if ds.roles[i] == "bg_nat")

    res_mod1: Dict[str, Any] = {}
    for ref_name, tsv_p, ref_recs in (
        ("sprot_clean_17.7k", tsv_sp, sprot_recs),
        ("large_nr90_368k", tsv_lg, large_recs),
    ):
        hit_sets: Dict[str, Set[int]] = {cname: set() for cname, _, _, _ in cutoffs}
        best_hit_c50: Dict[int, Tuple[float, int, float, float, float, int]] = {}
        best_hit_loc: Dict[int, Tuple[float, int, float, float, float, int]] = {}
        with tsv_p.open("r", encoding="utf-8") as fh:
            for line in fh:
                p = line.rstrip("\n").split("\t")
                qi, ti = int(p[0]), int(p[1])
                fid, aln, ev, qc, tc = float(p[2]), int(p[3]), float(p[4]), float(p[5]), float(p[6])
                if fid < 0.25:
                    continue
                mcov = max(qc, tc)
                for cname, ev_max, cov_min, aln_min in cutoffs:
                    if ev <= ev_max and mcov >= cov_min and aln >= aln_min:
                        hit_sets[cname].add(qi)
                if ev <= 1e-2 and mcov >= 0.50:
                    prev = best_hit_c50.get(qi)
                    if prev is None or fid > prev[0]:
                        best_hit_c50[qi] = (fid, aln, ev, qc, tc, ti)
                if ev <= 5e-2 and aln >= 40:
                    prev = best_hit_loc.get(qi)
                    if prev is None or fid > prev[0]:
                        best_hit_loc[qi] = (fid, aln, ev, qc, tc, ti)

        log(f"\n  Reference: {ref_name} (N_ref={len(ref_recs):,}) — additional hits INSIDE current active v4 (N={len(ds.all_seqs):,}):")
        log(f"  {'Cutoff':<14} | {'syn hit (%)':>16} | {'bg_nat hit (%)':>16} | {'mf_only hit (%)':>16} | {'syn>=50%':>8} | {'bg>=50%':>8}")
        log("  " + "-" * 92)
        ref_out: Dict[str, Any] = {}
        for cname, ev_max, cov_min, aln_min in cutoffs:
            hs = hit_sets[cname]
            by_role = Counter(ds.roles[i] for i in hs)
            syn_n = by_role["syn"]
            bg_n = by_role["bg_nat"]
            mf_n = by_role["mf_train_only"]
            # >=50% ID count under this cutoff
            src_map = best_hit_c50 if cov_min >= 0.50 else best_hit_loc
            s50 = sum(1 for i in hs if i in src_map and src_map[i][0] >= 0.50 and ds.roles[i] == "syn")
            b50 = sum(1 for i in hs if i in src_map and src_map[i][0] >= 0.50 and ds.roles[i] == "bg_nat")
            log(
                f"  {cname:<14} | {syn_n:6d} ({100*syn_n/role_totals['syn']:5.2f}%) | "
                f"{bg_n:6d} ({100*bg_n/role_totals['bg_nat']:5.2f}%) | "
                f"{mf_n:6d} ({100*mf_n/role_totals['mf_train_only']:5.2f}%) | {s50:8d} | {b50:8d}"
            )
            by_st = Counter(ds.nat_strata[i] for i in hs if ds.roles[i] == "bg_nat")
            by_cell = Counter(ds.cells[i] for i in hs if ds.roles[i] == "syn")
            ref_out[cname] = {
                "syn": syn_n, "syn_pct": 100.0 * syn_n / role_totals["syn"],
                "bg_nat": bg_n, "bg_nat_pct": 100.0 * bg_n / role_totals["bg_nat"],
                "mf_train_only": mf_n,
                "bg_nat_by_stratum": {st: {"n": by_st[st], "pct": 100.0 * by_st[st] / st_totals[st]} for st in NAT_STRATA_ORDER},
                "top10_syn_cells": [
                    {"cell": c, "n": n, "pct": 100.0 * n / cell_totals[c]}
                    for c, n in sorted(by_cell.items(), key=lambda kv: -kv[1] / cell_totals[kv[0]])[:10]
                ],
            }
        # Show stratum breakdown & top cells for c50_e5e2 and loc40_e5e2
        for show_c in ("c50_e5e2", "c30_e1e2", "loc40_e5e2"):
            st_str = ", ".join(
                f"{st[:8]}={ref_out[show_c]['bg_nat_by_stratum'][st]['n']}({ref_out[show_c]['bg_nat_by_stratum'][st]['pct']:.1f}%)"
                for st in NAT_STRATA_ORDER
            )
            topc_str = ", ".join(f"{x['cell']}={x['pct']:.1f}%" for x in ref_out[show_c]["top10_syn_cells"][:5])
            log(f"    [{show_c}] bg_nat by stratum: {st_str}")
            log(f"    [{show_c}] top syn cells:     {topc_str}")
        # Sample top 5 bg_nat hits in large_nr90 c50_e1e2 to see whether they are genuine viruses or giant-virus stolen enzymes
        if ref_name == "large_nr90_368k":
            bg_hits_c50 = sorted(
                [(v[0], v[1], v[2], v[3], v[4], i, v[5]) for i, v in best_hit_c50.items() if ds.roles[i] == "bg_nat"],
                reverse=True,
            )
            log(f"    Sample top 8 bg_nat hits in large_nr90 (c50_e1e2, total={len(bg_hits_c50)}):")
            for fid, aln, ev, qc, tc, qi, ti in bg_hits_c50[:8]:
                log(
                    f"      v4[{qi}] ({ds.nat_strata[qi][:12]}, {ds.waves[qi]}, L={len(ds.all_seqs[qi])}) "
                    f"-> {ref_recs[ti][0][:75]} (fid={fid:.2f}, aln={aln}, qcov={qc:.2f}, tcov={tc:.2f}, e={ev:.1e})"
                )
        res_mod1[ref_name] = ref_out
    return res_mod1


# =============================================================================
# MODULE 2: DEEP HOMOLOGY, -e 1e-1, LOCAL DOMAIN, PFAM, K-MER & PILOT LOCKBOX
# =============================================================================
def run_module_2(ds: V4Dataset, mmseqs_bin: Path, threads: int, log) -> Dict[str, Any]:
    log("\n" + "=" * 116)
    log("MODULE 2: RESIDUAL HOMOLOGY ROOT-CAUSE, -e 1e-1 / LOCAL-DOMAIN, PFAM, EXACT K-MER & PILOT LOCKBOX AUDIT")
    log("=" * 116)
    cache_dir = ds.split_dir / "_mmseqs_cache" / "pre_gpu_audit"
    sp0 = build_v4_split(ds, test_fold=0, protocol="full", oob_shards_count=1)
    te_syn_idx = np.concatenate([sp0.test_syn_by_cell[c] for c in sp0.test_cells])
    tr_syn_idx = sp0.pos_canon_global
    te_nat_idx = sp0.test_nat_global
    tr_nat_idx = sp0.neg_canon_global

    res_mod2: Dict[str, Any] = {}

    # 2a. Root-cause Fold-0 cross-fold hits at -e 1e-1 uncapped cov (captures BOTH e<=1e-2 c50 AND local c30 AND e<=1e-1!)
    log("\n  2a. Fold-0 Cross-Fold Homology Anatomy (-s 7.5 -e 1e-1 >=25%-ID, uncapped cov):")
    pairs_to_check = [
        ("te_syn_vs_tr_syn", te_syn_idx, tr_syn_idx),
        ("te_nat_vs_tr_nat", te_nat_idx, tr_nat_idx),
        ("te_syn_vs_tr_nat", te_syn_idx, tr_nat_idx),
        ("te_nat_vs_tr_syn", te_nat_idx, tr_syn_idx),
    ]
    cross_stats: Dict[str, Any] = {}
    for pname, q_idx, t_idx in pairs_to_check:
        q_seqs = [ds.all_seqs[int(i)] for i in q_idx]
        t_seqs = [ds.all_seqs[int(i)] for i in t_idx]
        vtag = f"{ds.metadata.get('version', 'v4')}_n{len(ds.all_seqs)}"
        tsv = run_mmseqs_bidir_full(
            mmseqs_bin, q_seqs, t_seqs, cache_dir,
            tag=f"{vtag}_f0_{pname}_s75_e1e1_c0",
            min_id=0.25, evalue="1e-1", sensitivity=7.5, cov=0.0, max_seqs=200, threads=threads, bidirectional=True,
        )
        # Collect best hit under several regimes
        regimes = {
            "c50_e1e2": {},
            "c50_e1e1": {},
            "c30_e1e3": {},
            "loc40_e1e3": {},
            "c50_e1e2_ge50id": {},
        }
        all_ge50_details = []
        with tsv.open("r", encoding="utf-8") as fh:
            for line in fh:
                p = line.rstrip("\n").split("\t")
                qi, ti = int(p[0]), int(p[1])
                fid, aln, ev, qc, tc = float(p[2]), int(p[3]), float(p[4]), float(p[5]), float(p[6])
                mcov = max(qc, tc)
                if ev <= 1e-2 and mcov >= 0.50:
                    if qi not in regimes["c50_e1e2"] or fid > regimes["c50_e1e2"][qi][0]:
                        regimes["c50_e1e2"][qi] = (fid, aln, ev, qc, tc, ti)
                    if fid >= 0.50:
                        regimes["c50_e1e2_ge50id"][qi] = (fid, aln, ev, qc, tc, ti)
                        all_ge50_details.append((fid, aln, ev, qc, tc, int(q_idx[qi]), int(t_idx[ti])))
                if ev <= 1e-1 and mcov >= 0.50:
                    if qi not in regimes["c50_e1e1"] or fid > regimes["c50_e1e1"][qi][0]:
                        regimes["c50_e1e1"][qi] = (fid, aln, ev, qc, tc, ti)
                if ev <= 1e-3 and mcov >= 0.30:
                    if qi not in regimes["c30_e1e3"] or fid > regimes["c30_e1e3"][qi][0]:
                        regimes["c30_e1e3"][qi] = (fid, aln, ev, qc, tc, ti)
                if ev <= 1e-3 and aln >= 40:
                    if qi not in regimes["loc40_e1e3"] or fid > regimes["loc40_e1e3"][qi][0]:
                        regimes["loc40_e1e3"][qi] = (fid, aln, ev, qc, tc, ti)

        # Inspect evalue & fident distribution of c50_e1e2 hits!
        c50_vals = list(regimes["c50_e1e2"].values())
        evs = sorted(v[2] for v in c50_vals)
        fids = sorted(v[0] for v in c50_vals)
        n_strong_ev = sum(1 for e in evs if e <= 1e-4)
        n_ge35 = sum(1 for f in fids if f >= 0.35)
        cross_stats[pname] = {
            "n_q": len(q_idx),
            "c50_e1e2": len(regimes["c50_e1e2"]),
            "c50_e1e2_pct": 100.0 * len(regimes["c50_e1e2"]) / len(q_idx),
            "c50_e1e2_ev_le_1e4": n_strong_ev,
            "c50_e1e2_ge35id": n_ge35,
            "c50_e1e2_ge50id": len(regimes["c50_e1e2_ge50id"]),
            "c50_e1e1": len(regimes["c50_e1e1"]),
            "c30_e1e3": len(regimes["c30_e1e3"]),
            "loc40_e1e3": len(regimes["loc40_e1e3"]),
        }
        log(
            f"    {pname:<18}: c50_e1e2={len(regimes['c50_e1e2']):4d} ({100*len(regimes['c50_e1e2'])/len(q_idx):4.2f}%) "
            f"[e<=1e-4: {n_strong_ev:3d}, >=35%ID: {n_ge35:3d}, >=50%ID: {len(regimes['c50_e1e2_ge50id']):2d}] | "
            f"c30_e1e3={len(regimes['c30_e1e3']):4d} ({100*len(regimes['c30_e1e3'])/len(q_idx):4.2f}%) | "
            f"loc40_e1e3={len(regimes['loc40_e1e3']):4d} ({100*len(regimes['loc40_e1e3'])/len(q_idx):4.2f}%)"
        )
        # Print details of >=50%-ID or e<=1e-4 hits (top 5)
        if all_ge50_details:
            for fid, aln, ev, qc, tc, gq, gt in sorted(all_ge50_details, reverse=True)[:5]:
                q_lbl = ds.cells[gq] or ds.nat_strata[gq]
                t_lbl = ds.cells[gt] or ds.nat_strata[gt]
                log(
                    f"      [>=50%ID] q=v4[{gq}]({q_lbl},L={len(ds.all_seqs[gq])}) <-> "
                    f"t=v4[{gt}]({t_lbl},L={len(ds.all_seqs[gt])}): fid={fid:.3f}, aln={aln}, e={ev:.2e}, qcov={qc:.2f}, tcov={tc:.2f}"
                )
        elif n_strong_ev > 0:
            strong = sorted(
                [(v[2], v[0], v[1], v[3], v[4], int(q_idx[qi]), int(t_idx[v[5]])) for qi, v in regimes["c50_e1e2"].items() if v[2] <= 1e-4]
            )[:3]
            for ev, fid, aln, qc, tc, gq, gt in strong:
                q_lbl = ds.cells[gq] or ds.nat_strata[gq]
                t_lbl = ds.cells[gt] or ds.nat_strata[gt]
                log(
                    f"      [e<=1e-4] q=v4[{gq}]({q_lbl},L={len(ds.all_seqs[gq])}) <-> "
                    f"t=v4[{gt}]({t_lbl},L={len(ds.all_seqs[gt])}): fid={fid:.3f}, aln={aln}, e={ev:.2e}, qcov={qc:.2f}, tcov={tc:.2f}"
                )
    res_mod2["cross_fold_f0"] = cross_stats

    # 2b. Pfam superfamily overlap across folds for `pdb`-templated sequences (ALL 5 FOLDS)
    log("\n  2b. Pfam Superfamily Overlap Across Folds (via pdb_chain_pfam.tsv.gz, All 5 Folds):")
    pfam_by_sp: Dict[str, Set[str]] = defaultdict(set)
    pfam_by_pdb: Dict[str, Set[str]] = defaultdict(set)
    with gzip.open(NAT_BUILD_DIR / "pdb_chain_pfam.tsv.gz", "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line or line.startswith("#") or line.startswith("PDB\t"):
                continue
            p = line.rstrip("\r\n").split("\t")
            if len(p) < 4:
                continue
            pdb_c = f"{p[0].lower()}_{p[1]}"
            sp_acc = p[2].strip()
            pf = p[3].strip()
            if pf:
                pfam_by_sp[sp_acc].add(pf)
                pfam_by_pdb[pdb_c].add(pf)
                pfam_by_pdb[p[0].lower()].add(pf)

    idx_pfams: Dict[int, Set[str]] = {}
    for i in range(len(ds.all_seqs)):
        if ds.roles[i] == "syn" and ds.template_kinds[i] == "pdb" and ds.template_ids[i]:
            tid = ds.template_ids[i]
            pfs = pfam_by_sp.get(tid) or pfam_by_pdb.get(tid.lower()) or pfam_by_pdb.get(tid.lower()[:4])
            if pfs:
                idx_pfams[i] = pfs

    pfam_fold_res = {}
    for fi in range(5):
        sp = build_v4_split(ds, test_fold=fi, protocol="full", oob_shards_count=1)
        tr_pfs = {pf for i in sp.pos_canon_global.tolist() for pf in idx_pfams.get(i, ())}
        te_s = np.concatenate([sp.test_syn_by_cell[c] for c in sp.test_cells])
        te_mapped = [i for i in te_s.tolist() if i in idx_pfams]
        te_hit = [i for i in te_mapped if idx_pfams[i] & tr_pfs]
        pfam_fold_res[fi] = {
            "te_pdb_mapped": len(te_mapped),
            "hit_tr_pfam": len(te_hit),
            "pct": 100.0 * len(te_hit) / max(1, len(te_mapped)),
        }
    avg_pf = float(np.mean([v["pct"] for v in pfam_fold_res.values()]))
    log(f"    PDB-templated syn mapped to Pfam: {len(idx_pfams):,} total | Mean cross-fold shared-Pfam rate: {avg_pf:.1f}% (by fold: {pfam_fold_res})")
    res_mod2["pfam_overlap_5fold"] = pfam_fold_res

    # 2c. Exact trimmed peptide k-mer overlap (k = 8, 10, 12) across Train vs Test (Fold 0)
    log("\n  2c. Exact Trimmed Peptide k-mer Overlap (Fold 0, construct-normalized [10:-5]):")
    trimmed = [normalize_construct_seq(s)[10:-5] if len(normalize_construct_seq(s)) > 25 else normalize_construct_seq(s) for s in ds.all_seqs]
    kmer_res: Dict[str, Any] = {}
    tr_all_idx = sp0.canon_global.tolist()
    te_syn_list = te_syn_idx.tolist()
    te_nat_list = te_nat_idx.tolist()
    for k in (8, 10, 12):
        tr_syn_km = {trimmed[i][j : j + k] for i in tr_syn_idx.tolist() for j in range(max(0, len(trimmed[i]) - k + 1))}
        tr_nat_km = {trimmed[i][j : j + k] for i in tr_nat_idx.tolist() for j in range(max(0, len(trimmed[i]) - k + 1))}
        tr_any_km = tr_syn_km | tr_nat_km
        syn_hit_syn = sum(1 for i in te_syn_list if any(trimmed[i][j : j + k] in tr_syn_km for j in range(max(0, len(trimmed[i]) - k + 1))))
        syn_hit_nat = sum(1 for i in te_syn_list if any(trimmed[i][j : j + k] in tr_nat_km for j in range(max(0, len(trimmed[i]) - k + 1))))
        nat_hit_nat = sum(1 for i in te_nat_list if any(trimmed[i][j : j + k] in tr_nat_km for j in range(max(0, len(trimmed[i]) - k + 1))))
        nat_hit_syn = sum(1 for i in te_nat_list if any(trimmed[i][j : j + k] in tr_syn_km for j in range(max(0, len(trimmed[i]) - k + 1))))
        kmer_res[f"k{k}"] = {
            "te_syn_in_tr_syn_pct": 100.0 * syn_hit_syn / len(te_syn_list),
            "te_syn_in_tr_nat_pct": 100.0 * syn_hit_nat / len(te_syn_list),
            "te_nat_in_tr_nat_pct": 100.0 * nat_hit_nat / len(te_nat_list),
            "te_nat_in_tr_syn_pct": 100.0 * nat_hit_syn / len(te_nat_list),
        }
        log(
            f"    k={k:2d}: te_syn∩tr_syn={syn_hit_syn:4d} ({100*syn_hit_syn/len(te_syn_list):5.2f}%) | "
            f"te_syn∩tr_nat={syn_hit_nat:4d} ({100*syn_hit_nat/len(te_syn_list):5.2f}%) | "
            f"te_nat∩tr_nat={nat_hit_nat:4d} ({100*nat_hit_nat/len(te_nat_list):5.2f}%) | "
            f"te_nat∩tr_syn={nat_hit_syn:4d} ({100*nat_hit_syn/len(te_nat_list):5.2f}%)"
        )
    res_mod2["kmer_overlap_f0"] = kmer_res

    # 2d. Untouched 19-cell `sequences_pilot/` lockbox overlap check (sequence-level only!)
    log("\n  2d. Untouched 19-Cell `sequences_pilot/` Lockbox Overlap vs v4 Active Corpus (Sequence-Only):")
    pilot_dir = ROUND2_DIR / "sequences_pilot"
    pilot_seqs: List[str] = []
    pilot_cells: List[str] = []
    for fp in sorted(pilot_dir.glob("*.fasta")):
        if fp.stem == "pg2_fulldist":
            continue  # retired into Wave-5 Part-B
        for _h, s in parse_fasta_records(fp):
            pilot_seqs.append(s)
            pilot_cells.append(fp.stem)
    v4_exact_set = set(ds.all_seqs)
    v4_norm_set = {norm_trim_sha256(s) for s in ds.all_seqs}
    p_exact = sum(1 for s in pilot_seqs if s in v4_exact_set)
    p_norm = sum(1 for s in pilot_seqs if norm_trim_sha256(s) in v4_norm_set)
    vtag = f"{ds.metadata.get('version', 'v4')}_n{len(ds.all_seqs)}"
    tsv_pil = run_mmseqs_bidir_full(
        mmseqs_bin, pilot_seqs, ds.all_seqs, cache_dir,
        tag=f"pilot19_n{len(pilot_seqs)}_vs_{vtag}_s75_e1e2_c50",
        min_id=0.25, evalue="1e-2", sensitivity=7.5, cov=0.50, cov_mode=2, max_seqs=100, threads=threads, bidirectional=True,
    )
    pil_best: Dict[int, Tuple[float, str]] = {}
    with tsv_pil.open("r", encoding="utf-8") as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            qi, ti, fid, qc, tc = int(p[0]), int(p[1]), float(p[2]), float(p[5]), float(p[6])
            if fid >= 0.25 and max(qc, tc) >= 0.50:
                if qi not in pil_best or fid > pil_best[qi][0]:
                    pil_best[qi] = (fid, ds.roles[ti])
    pil_ge50 = sum(1 for v in pil_best.values() if v[0] >= 0.50)
    pil_by_cell = Counter(pilot_cells[qi] for qi in pil_best)
    log(
        f"    19 untouched pilot cells (N={len(pilot_seqs):,}): exact={p_exact}, norm_trim={p_norm}, "
        f">=25%-ID c50={len(pil_best)} ({100*len(pil_best)/max(1,len(pilot_seqs)):.1f}%), >=50%-ID={pil_ge50}"
    )
    log(f"    Top pilot cells overlapping v4 (>=25%-ID c50): {pil_by_cell.most_common(8)}")
    res_mod2["pilot19_overlap"] = {
        "n_pilot": len(pilot_seqs), "exact": p_exact, "norm_trim": p_norm,
        "ge25_c50": len(pil_best), "ge50_c50": pil_ge50, "by_cell": dict(pil_by_cell),
    }
    return res_mod2


# =============================================================================
# MODULE 3: FULL 96-DIM CONFOUNDER, FOLD-EXCHANGEABILITY & NAT12K-VS-AUX26
# =============================================================================
def _adv_hgb_auc(
    X0: np.ndarray,
    X1: np.ndarray,
    seed: int = SEED,
    g0: Optional[np.ndarray] = None,
    g1: Optional[np.ndarray] = None,
) -> float:
    X = np.vstack([X0, X1])
    y = np.r_[np.zeros(len(X0), dtype=np.int32), np.ones(len(X1), dtype=np.int32)]
    oof = np.zeros(len(y), dtype=np.float64)
    if g0 is not None and g1 is not None:
        groups = np.r_[g0, g1]
        if len(np.unique(groups)) >= 5:
            gkf = GroupKFold(n_splits=5)
            for tr, va in gkf.split(X, y, groups):
                if len(np.unique(y[tr])) < 2:
                    oof[va] = float(np.mean(y[tr]))
                    continue
                clf = HistGradientBoostingClassifier(max_iter=80, max_depth=4, min_samples_leaf=20, random_state=seed)
                clf.fit(X[tr], y[tr])
                oof[va] = clf.predict_proba(X[va])[:, 1]
            return float(roc_auc_score(y, oof))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr, va in skf.split(X, y):
        clf = HistGradientBoostingClassifier(max_iter=80, max_depth=4, min_samples_leaf=20, random_state=seed)
        clf.fit(X[tr], y[tr])
        oof[va] = clf.predict_proba(X[va])[:, 1]
    return float(roc_auc_score(y, oof))


def run_module_3(ds: V4Dataset, X96: np.ndarray, Xraw: np.ndarray, log) -> Dict[str, Any]:
    log("\n" + "=" * 116)
    log("MODULE 3: ALL-31-CELL x 5-FOLD ADVERSARIAL VALIDATION, FOLD EXCHANGEABILITY, NAT12K-VS-AUX26 & TAG SYMMETRY")
    log("=" * 116)
    res_mod3: Dict[str, Any] = {}
    rng = np.random.RandomState(SEED)

    # 3a. All 31 cells x All 5 folds Train-vs-Test adversarial AUC (96d HGB)
    log("\n  3a. All-31-Cells x All-5-Folds Train-vs-Test Adversarial Validation (96d Trimmed HGB AUC):")
    cell_adv: Dict[str, Dict[str, float]] = {}
    for c in ds.cell_names:
        aucs = []
        for fi in range(5):
            # Train shards = all except test_fold (and oob? use exact sp.pos_canon_global vs test_syn_by_cell!)
            sp = build_v4_split(ds, test_fold=fi, protocol="full", oob_shards_count=1)
            tr_idx = np.array([int(i) for i, cn in zip(sp.pos_canon_global, sp.pos_cnames) if cn == c], dtype=np.int64)
            te_idx = sp.test_syn_by_cell[c]
            aucs.append(
                _adv_hgb_auc(
                    X96[tr_idx], X96[te_idx], seed=SEED + fi,
                    g0=ds.component_ids[tr_idx], g1=ds.component_ids[te_idx],
                )
            )
        cell_adv[c] = {
            "mean": float(np.mean(aucs)),
            "max": float(np.max(aucs)),
            "min": float(np.min(aucs)),
            "f0": float(aucs[0]),
            "folds": [round(a, 4) for a in aucs],
        }
    ranked_adv = sorted(cell_adv.items(), key=lambda kv: -kv[1]["max"])
    log(f"    Top 12 highest Train-vs-Test adversarial AUC cells (chance = 0.500):")
    for c, v in ranked_adv[:12]:
        log(f"      {c:<25}: max={v['max']:.3f} | mean={v['mean']:.3f} | F0={v['f0']:.3f} | folds={v['folds']}")
    n_gt55 = sum(1 for v in cell_adv.values() if v["max"] > 0.55)
    n_gt58 = sum(1 for v in cell_adv.values() if v["max"] > 0.58)
    log(f"    Summary across 31 cells: max(AUC)>0.55 in {n_gt55}/31 cells, >0.58 in {n_gt58}/31 cells")
    res_mod3["cell_adv_5fold"] = cell_adv

    # 3b. 5-way Fold-ID Classifier (tests whether Fold 0 is distinguishable from Folds 1..4!)
    log("\n  3b. 5-Way Fold-ID Classifier (Tests Fold Exchangeability; chance = 0.500):")
    fold_exch: Dict[str, Any] = {}
    for role_tag, mask in (
        ("syn_all", np.array([r == "syn" for r in ds.roles])),
        ("bg_nat_all", np.array([r == "bg_nat" for r in ds.roles])),
    ):
        idx = np.where(mask)[0]
        if len(idx) > 25000:
            idx = rng.choice(idx, 25000, replace=False)
        Xf = X96[idx]
        yf = ds.folds[idx]
        gf = ds.component_ids[idx]
        gkf = GroupKFold(n_splits=5)
        oof = np.zeros((len(yf), 5), dtype=np.float64)
        for tr, va in gkf.split(Xf, yf, gf):
            clf = HistGradientBoostingClassifier(max_iter=80, max_depth=4, min_samples_leaf=25, random_state=SEED)
            clf.fit(Xf[tr], yf[tr])
            oof[va] = clf.predict_proba(Xf[va])
        ovr = [float(roc_auc_score((yf == f).astype(int), oof[:, f])) for f in range(5)]
        fold_exch[role_tag] = {"macro_ovr": float(np.mean(ovr)), "per_fold_ovr": [round(x, 4) for x in ovr]}
        log(f"    {role_tag:<12}: macro OvR AUC = {np.mean(ovr):.4f} | per-fold OvR = {[round(x, 4) for x in ovr]}")
    res_mod3["fold_exchangeability"] = fold_exch

    # 3c. Train-vs-OOB and OOB-vs-Test adversarial validation (Fold 0)
    sp0 = build_v4_split(ds, test_fold=0, protocol="full", oob_shards_count=1)
    te_syn0 = np.concatenate([sp0.test_syn_by_cell[c] for c in sp0.test_cells])
    tr_syn_sub = rng.choice(sp0.pos_canon_global, min(15000, len(sp0.pos_canon_global)), replace=False)
    tr_bg_nat = np.array([int(g) for g in sp0.neg_canon_global if ds.roles[int(g)] == "bg_nat"], dtype=np.int64)
    oob_checks = {
        "oob_vs_test_syn": _adv_hgb_auc(
            X96[sp0.oob_val_syn_global], X96[te_syn0],
            g0=ds.component_ids[sp0.oob_val_syn_global], g1=ds.component_ids[te_syn0],
        ),
        "oob_vs_test_bgnat": _adv_hgb_auc(
            X96[sp0.oob_val_nat_global], X96[sp0.test_nat_global],
            g0=ds.component_ids[sp0.oob_val_nat_global], g1=ds.component_ids[sp0.test_nat_global],
        ),
        "train_vs_oob_syn": _adv_hgb_auc(
            X96[tr_syn_sub], X96[sp0.oob_val_syn_global],
            g0=ds.component_ids[tr_syn_sub], g1=ds.component_ids[sp0.oob_val_syn_global],
        ),
        "train_vs_oob_bgnat": _adv_hgb_auc(
            X96[tr_bg_nat], X96[sp0.oob_val_nat_global],
            g0=ds.component_ids[tr_bg_nat], g1=ds.component_ids[sp0.oob_val_nat_global],
        ),
    }
    log(f"\n  3c. OOB Validation Exchangeability (Fold 0, 96d HGB AUC): { {k: round(v, 4) for k, v in oob_checks.items()} }")
    res_mod3["oob_exchangeability_f0"] = oob_checks

    # 3d. Nat12k vs AuxV26 adversarial validation within each natural stratum
    log("\n  3d. `Nat12k` vs `AuxV26` Adversarial Validation Inside `bg_nat` (96d Trimmed HGB):")
    n12_a26: Dict[str, Any] = {}
    for st in NAT_STRATA_ORDER:
        i_n12 = np.array([i for i in range(len(ds.all_seqs)) if ds.roles[i] == "bg_nat" and ds.nat_strata[i] == st and ds.waves[i] == "nat12k"])
        i_a26 = np.array([i for i in range(len(ds.all_seqs)) if ds.roles[i] == "bg_nat" and ds.nat_strata[i] == st and ds.waves[i] == "aux26"])
        auc = _adv_hgb_auc(X96[i_n12], X96[i_a26])
        # Compute standardized mean differences (Cohen's d)
        mu0, sd0 = X96[i_n12].mean(axis=0), X96[i_n12].std(axis=0)
        mu1, sd1 = X96[i_a26].mean(axis=0), X96[i_a26].std(axis=0)
        pooled_sd = np.sqrt(0.5 * (sd0**2 + sd1**2)) + 1e-8
        d = (mu1 - mu0) / pooled_sd
        top_idx = np.argsort(-np.abs(d))[:5]
        top_feats = [(FEAT_NAMES_ALL[j], round(float(d[j]), 3)) for j in top_idx]
        n12_a26[st] = {"n_nat12k": len(i_n12), "n_aux26": len(i_a26), "hgb_auc": round(auc, 4), "top_d": top_feats}
        log(f"    {st:<25}: N={len(i_n12):4d} vs {len(i_a26):5d} | HGB AUC={auc:.3f} | top Δ(aux-n12) d={top_feats}")
    res_mod3["nat12k_vs_aux26"] = n12_a26

    # 3e. Construct-tag strip rate symmetry
    log("\n  3e. Construct-Tag Strip Rate Symmetry (`strip_construct_tags`):")
    stripped_n = Xraw[:, 22] > 0
    stripped_c = Xraw[:, 23] > 0
    stripped_any = stripped_n | stripped_c
    syn_m = np.array([r == "syn" for r in ds.roles])
    bg_m = np.array([r == "bg_nat" for r in ds.roles])
    mf_m = np.array([r == "mf_train_only" for r in ds.roles])
    log(
        f"    Overall strip rate: syn={100*stripped_any[syn_m].mean():.2f}% (N={100*stripped_n[syn_m].mean():.2f}%, C={100*stripped_c[syn_m].mean():.2f}%) | "
        f"bg_nat={100*stripped_any[bg_m].mean():.2f}% | mf_only={100*stripped_any[mf_m].mean():.2f}%"
    )
    st_strip = {st: round(float(100 * stripped_any[np.array([r == "bg_nat" and s == st for r, s in zip(ds.roles, ds.nat_strata)])].mean()), 2) for st in NAT_STRATA_ORDER}
    cell_strip = sorted(
        [(float(100 * stripped_any[np.array([r == "syn" and cc == c for r, cc in zip(ds.roles, ds.cells)])].mean()), c) for c in ds.cell_names],
        reverse=True,
    )
    log(f"    bg_nat by stratum: {st_strip} | top 5 syn cells: {[(c, round(p, 2)) for p, c in cell_strip[:5]]}")
    res_mod3["construct_strip_pct"] = {"syn": float(100 * stripped_any[syn_m].mean()), "bg_nat": float(100 * stripped_any[bg_m].mean()), "by_stratum": st_strip, "top5_cells": [(c, round(p, 2)) for p, c in cell_strip[:5]]}
    return res_mod3


# =============================================================================
# MODULE 4: CPU CLASSICAL SHORTCUT BASELINES & EVAL SENSITIVITY (ALL 5 FOLDS)
# =============================================================================
def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cw = np.cumsum(w) / np.sum(w)
    idx = int(np.searchsorted(cw, q, side="left"))
    return float(v[min(idx, len(v) - 1)])


def eval_scores_v4(
    ds: V4Dataset,
    sp,
    nat_scores: np.ndarray,
    syn_scores_by_cell: Dict[str, np.ndarray],
    oob_nat_scores: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    st_ids = sp.test_nat_strata
    # Stratum-balanced weights (each of the 4 strata gets exact total weight 0.25)
    nat_w_bal = np.zeros(len(nat_scores), dtype=np.float64)
    for sid in range(4):
        m = st_ids == sid
        if np.any(m):
            nat_w_bal[m] = 0.25 / float(np.sum(m))

    thr_pool = float(np.quantile(nat_scores, 0.99))
    thr_bal = weighted_quantile(nat_scores, nat_w_bal, 0.99)
    thr_by_st = [float(np.quantile(nat_scores[st_ids == sid], 0.99)) for sid in range(4)]
    thr_max_st = max(thr_by_st)

    p2_unw, p2_bal, tp_unw, tp_bal, tp_max = [], [], [], [], []
    per_cell: Dict[str, Dict[str, float]] = {}
    for c in sp.test_cells:
        ss = syn_scores_by_cell[c]
        y = np.r_[np.ones(len(ss), dtype=np.int32), np.zeros(len(nat_scores), dtype=np.int32)]
        sc = np.r_[ss, nat_scores]
        w_bal_all = np.r_[np.full(len(ss), 1.0 / len(ss)), nat_w_bal]
        p2u = float(roc_auc_score(y, sc, max_fpr=0.02))
        p2b = float(roc_auc_score(y, sc, max_fpr=0.02, sample_weight=w_bal_all))
        tpu = float(np.mean(ss > thr_pool))
        tpb = float(np.mean(ss > thr_bal))
        tpm = float(np.mean(ss > thr_max_st))
        p2_unw.append(p2u)
        p2_bal.append(p2b)
        tp_unw.append(tpu)
        tp_bal.append(tpb)
        tp_max.append(tpm)
        per_cell[c] = {"pauc2_unw": p2u, "pauc2_bal": p2b, "tpr1_unw": tpu, "tpr1_bal": tpb, "tpr1_maxst": tpm}

    # Per-stratum FPR at unweighted pooled thr and balanced thr, plus Nat12k vs AuxV26 split!
    fpr_st_unw = {}
    fpr_st_bal = {}
    fpr_n12_vs_a26 = {}
    te_waves = np.array([ds.waves[int(i)] for i in sp.test_nat_global])
    for sid, st in enumerate(NAT_STRATA_ORDER):
        m = st_ids == sid
        fpr_st_unw[st] = float(np.mean(nat_scores[m] > thr_pool) * 100.0)
        fpr_st_bal[st] = float(np.mean(nat_scores[m] > thr_bal) * 100.0)
        m_n12 = m & (te_waves == "nat12k")
        m_a26 = m & (te_waves == "aux26")
        fpr_n12_vs_a26[st] = {
            "nat12k_fpr_pct": float(np.mean(nat_scores[m_n12] > thr_pool) * 100.0) if np.any(m_n12) else float("nan"),
            "aux26_fpr_pct": float(np.mean(nat_scores[m_a26] > thr_pool) * 100.0) if np.any(m_a26) else float("nan"),
        }

    oob_cal = {}
    if oob_nat_scores is not None:
        thr_oob = float(np.quantile(oob_nat_scores, 0.99))
        oob_cal["realized_test_fpr_at_oob1pct"] = float(np.mean(nat_scores > thr_oob) * 100.0)
        oob_cal["realized_st_fpr_at_oob1pct"] = {
            st: float(np.mean(nat_scores[st_ids == sid] > thr_oob) * 100.0)
            for sid, st in enumerate(NAT_STRATA_ORDER)
        }
        # Stratum-calibrated OOB thr
        oob_st = sp.oob_val_nat_strata
        oob_w_bal = np.zeros(len(oob_nat_scores), dtype=np.float64)
        for sid in range(4):
            m = oob_st == sid
            if np.any(m):
                oob_w_bal[m] = 0.25 / float(np.sum(m))
        thr_oob_bal = weighted_quantile(oob_nat_scores, oob_w_bal, 0.99)
        oob_cal["realized_bal_fpr_at_oob_bal1pct"] = float(np.sum(nat_w_bal[nat_scores > thr_oob_bal]) * 100.0)

    return {
        "cb_pauc2_unw": float(np.mean(p2_unw)),
        "cb_pauc2_bal": float(np.mean(p2_bal)),
        "cb_tpr1_unw": float(np.mean(tp_unw) * 100.0),
        "cb_tpr1_bal": float(np.mean(tp_bal) * 100.0),
        "cb_tpr1_maxst": float(np.mean(tp_max) * 100.0),
        "fpr_st_unw": fpr_st_unw,
        "fpr_st_bal": fpr_st_bal,
        "fpr_n12_vs_a26": fpr_n12_vs_a26,
        "oob_cal": oob_cal,
        "per_cell": per_cell,
    }


def run_module_4(ds: V4Dataset, X96: np.ndarray, log) -> Dict[str, Any]:
    log("\n" + "=" * 116)
    log("MODULE 4: CPU CLASSICAL SHORTCUT BASELINES, 5-FOLD VARIANCE, OOB CALIBRATION & STRATUM-BALANCED EVAL SENSITIVITY")
    log("=" * 116)
    res_mod4: Dict[str, Any] = {}

    # Precompute trimmed sequences & 2-3-mer TF-IDF once (char n-grams on trimmed interior)
    trimmed = [normalize_construct_seq(s)[10:-5] if len(normalize_construct_seq(s)) > 25 else normalize_construct_seq(s) for s in ds.all_seqs]
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), sublinear_tf=True, min_df=5, dtype=np.float32)
    X_tfidf = vec.fit_transform(trimmed)
    X_len = X96[:, [20, 21]]  # raw_len, trim_len
    X_aa = X96[:, :20]

    models = ("len_only_hgb", "aa20_logreg", "biophys96_hgb", "kmer23_tfidf_lr")
    all_model_folds: Dict[str, List[Dict[str, Any]]] = {m: [] for m in models}
    oob2_cal_f0: Dict[str, Any] = {}

    for fi in range(5):
        sp = build_v4_split(ds, test_fold=fi, protocol="full", oob_shards_count=1)
        tr_idx = sp.canon_global
        y_tr = sp.y_canon.astype(np.int32)
        w_tr = sp.w_canon.astype(np.float64)
        te_nat = sp.test_nat_global
        oob_nat = sp.oob_val_nat_global

        # 1. Length-only HGB
        clf_len = HistGradientBoostingClassifier(max_iter=80, max_depth=4, random_state=SEED + fi)
        clf_len.fit(X_len[tr_idx], y_tr, sample_weight=w_tr)
        ns = clf_len.decision_function(X_len[te_nat])
        ons = clf_len.decision_function(X_len[oob_nat])
        ss = {c: clf_len.decision_function(X_len[sp.test_syn_by_cell[c]]) for c in sp.test_cells}
        all_model_folds["len_only_hgb"].append(eval_scores_v4(ds, sp, ns, ss, ons))

        # 2. 20-AA LogReg
        sc = StandardScaler().fit(X_aa[tr_idx])
        clf_aa = LogisticRegression(C=1.0, max_iter=500, random_state=SEED + fi)
        clf_aa.fit(sc.transform(X_aa[tr_idx]), y_tr, sample_weight=w_tr)
        ns = clf_aa.decision_function(sc.transform(X_aa[te_nat]))
        ons = clf_aa.decision_function(sc.transform(X_aa[oob_nat]))
        ss = {c: clf_aa.decision_function(sc.transform(X_aa[sp.test_syn_by_cell[c]])) for c in sp.test_cells}
        all_model_folds["aa20_logreg"].append(eval_scores_v4(ds, sp, ns, ss, ons))

        # 3. 96-dim Biophysical HGB
        clf_96 = HistGradientBoostingClassifier(max_iter=150, max_depth=5, learning_rate=0.06, min_samples_leaf=25, random_state=SEED + fi)
        clf_96.fit(X96[tr_idx], y_tr, sample_weight=w_tr)
        ns = clf_96.decision_function(X96[te_nat])
        ons = clf_96.decision_function(X96[oob_nat])
        ss = {c: clf_96.decision_function(X96[sp.test_syn_by_cell[c]]) for c in sp.test_cells}
        all_model_folds["biophys96_hgb"].append(eval_scores_v4(ds, sp, ns, ss, ons))

        # Also test oob_shards_count=2 calibration on Fold 0 for biophys96_hgb
        if fi == 0:
            sp2 = build_v4_split(ds, test_fold=0, protocol="full", oob_shards_count=2)
            clf_96_2 = HistGradientBoostingClassifier(max_iter=150, max_depth=5, learning_rate=0.06, min_samples_leaf=25, random_state=SEED)
            clf_96_2.fit(X96[sp2.canon_global], sp2.y_canon.astype(np.int32), sample_weight=sp2.w_canon.astype(np.float64))
            ns2 = clf_96_2.decision_function(X96[sp2.test_nat_global])
            ons2 = clf_96_2.decision_function(X96[sp2.oob_val_nat_global])
            ss2 = {c: clf_96_2.decision_function(X96[sp2.test_syn_by_cell[c]]) for c in sp2.test_cells}
            oob2_cal_f0 = eval_scores_v4(ds, sp2, ns2, ss2, ons2)["oob_cal"]

        # 4. Char 2-3-mer TF-IDF + LogReg
        clf_tf = LogisticRegression(C=2.0, max_iter=300, solver="lbfgs", random_state=SEED + fi)
        clf_tf.fit(X_tfidf[tr_idx], y_tr, sample_weight=w_tr)
        ns = clf_tf.decision_function(X_tfidf[te_nat])
        ons = clf_tf.decision_function(X_tfidf[oob_nat])
        ss = {c: clf_tf.decision_function(X_tfidf[sp.test_syn_by_cell[c]]) for c in sp.test_cells}
        all_model_folds["kmer23_tfidf_lr"].append(eval_scores_v4(ds, sp, ns, ss, ons))

    log("\n  4a. 5-Fold Classical Shortcut Ceilings (Unweighted Pooled vs Stratum-Balanced 25% vs Max-Stratum):")
    log(f"  {'Baseline':<18} | {'pAUC2(unw)':>12} | {'pAUC2(bal)':>12} | {'TPR@1(unw)':>12} | {'TPR@1(bal)':>12} | {'TPR@1(maxS)':>12} | {'F0-F14 ΔpA2':>11}")
    log("  " + "-" * 105)
    summary_models: Dict[str, Any] = {}
    for m in models:
        fl = all_model_folds[m]
        p2u = [x["cb_pauc2_unw"] for x in fl]
        p2b = [x["cb_pauc2_bal"] for x in fl]
        tpu = [x["cb_tpr1_unw"] for x in fl]
        tpb = [x["cb_tpr1_bal"] for x in fl]
        tpm = [x["cb_tpr1_maxst"] for x in fl]
        f0_gap = p2u[0] - float(np.mean(p2u[1:]))
        log(
            f"  {m:<18} | {np.mean(p2u):.4f}±{np.std(p2u):.4f} | {np.mean(p2b):.4f}±{np.std(p2b):.4f} | "
            f"{np.mean(tpu):5.1f}±{np.std(tpu):4.1f}% | {np.mean(tpb):5.1f}±{np.std(tpb):4.1f}% | "
            f"{np.mean(tpm):5.1f}±{np.std(tpm):4.1f}% | {f0_gap:+11.4f}"
        )
        summary_models[m] = {
            "pauc2_unw_mean": float(np.mean(p2u)), "pauc2_unw_std": float(np.std(p2u)), "pauc2_unw_folds": [round(x, 4) for x in p2u],
            "pauc2_bal_mean": float(np.mean(p2b)), "pauc2_bal_std": float(np.std(p2b)),
            "tpr1_unw_mean": float(np.mean(tpu)), "tpr1_bal_mean": float(np.mean(tpb)), "tpr1_maxst_mean": float(np.mean(tpm)),
            "f0_vs_f14_pauc2_gap": f0_gap,
        }

    # Show biophys96_hgb detailed per-stratum FPR, Nat12k vs AuxV26 FPR, and OOB calibration
    fl96 = all_model_folds["biophys96_hgb"]
    log("\n  4b. `biophys96_hgb` 5-Fold Mean Stratum FPR (@1% Pooled Unw vs Bal) & `Nat12k` vs `AuxV26` FPR:")
    for st in NAT_STRATA_ORDER:
        fu = float(np.mean([x["fpr_st_unw"][st] for x in fl96]))
        fb = float(np.mean([x["fpr_st_bal"][st] for x in fl96]))
        fn12 = float(np.mean([x["fpr_n12_vs_a26"][st]["nat12k_fpr_pct"] for x in fl96]))
        fa26 = float(np.mean([x["fpr_n12_vs_a26"][st]["aux26_fpr_pct"] for x in fl96]))
        log(f"    {st:<25}: FPR@1%unw={fu:5.2f}% | FPR@1%bal={fb:5.2f}% | Nat12k={fn12:5.2f}% vs AuxV26={fa26:5.2f}%")

    oob_errs = [x["oob_cal"]["realized_test_fpr_at_oob1pct"] for x in fl96]
    oob_bal_errs = [x["oob_cal"]["realized_bal_fpr_at_oob_bal1pct"] for x in fl96]
    log(
        f"\n  4c. OOB->Test 1% FPR Calibration (`biophys96_hgb`, 5 folds): "
        f"1-shard realized test FPR={[round(e, 2) for e in oob_errs]}% (mean={np.mean(oob_errs):.2f}%, std={np.std(oob_errs):.2f}%) | "
        f"bal={[round(e, 2) for e in oob_bal_errs]}% | F0 2-shard={oob2_cal_f0.get('realized_test_fpr_at_oob1pct', 0):.2f}%"
    )

    # Top 10 easiest & hardest cells for biophys96_hgb + kmer23_tfidf_lr (mean across 5 folds + F0 vs F1-4 gap)
    log("\n  4d. Per-Cell Surface Shortcut Ceilings (`biophys96_hgb` & `kmer23_tfidf_lr`, 5-Fold Mean TPR@1%bal & F0-F14 Δ):")
    cell_sc = []
    for c in ds.cell_names:
        t96 = [x["per_cell"][c]["tpr1_bal"] * 100.0 for x in fl96]
        tk = [x["per_cell"][c]["tpr1_bal"] * 100.0 for x in all_model_folds["kmer23_tfidf_lr"]]
        p96 = [x["per_cell"][c]["pauc2_bal"] for x in fl96]
        cell_sc.append((float(np.mean(t96)), c, float(np.std(t96)), t96[0] - float(np.mean(t96[1:])), float(np.mean(tk)), float(np.mean(p96))))
    log("    Top 10 HIGHEST surface-shortcut cells:")
    for m96, c, s96, gap0, mk, p96 in sorted(cell_sc, reverse=True)[:10]:
        log(f"      {c:<25}: biophys96 TPR@1%={m96:5.1f}±{s96:4.1f}% (F0-F14={gap0:+5.1f}pp, pA2={p96:.3f}) | kmer23={mk:5.1f}%")
    log("    Top 8 LOWEST surface-shortcut (hardest) cells:")
    for m96, c, s96, gap0, mk, p96 in sorted(cell_sc)[:8]:
        log(f"      {c:<25}: biophys96 TPR@1%={m96:5.1f}±{s96:4.1f}% (F0-F14={gap0:+5.1f}pp, pA2={p96:.3f}) | kmer23={mk:5.1f}%")

    # 4e. Zero-shot Generalization Protocols (Fold 0, biophys96_hgb)
    log("\n  4e. Zero-Shot Generalization Surface Floor (Fold 0, `biophys96_hgb`):")
    gen_res: Dict[str, Any] = {}
    for proto in ("loao_PoET-2", "loao_Dayhoff", "loao_ProtMamba", "lofo_structure_strict", "lofo_ssm_strict", "lofo_diffusion_strict", "loco_homolog_strict"):
        sp_p = build_v4_split(ds, test_fold=0, protocol=proto, oob_shards_count=1)
        clf = HistGradientBoostingClassifier(max_iter=150, max_depth=5, learning_rate=0.06, min_samples_leaf=25, random_state=SEED)
        clf.fit(X96[sp_p.canon_global], sp_p.y_canon.astype(np.int32), sample_weight=sp_p.w_canon.astype(np.float64))
        ns = clf.decision_function(X96[sp_p.test_nat_global])
        ss = {c: clf.decision_function(X96[sp_p.test_syn_by_cell[c]]) for c in sp_p.test_cells}
        ev = eval_scores_v4(ds, sp_p, ns, ss)
        gen_res[proto] = {"pauc2_unw": ev["cb_pauc2_unw"], "pauc2_bal": ev["cb_pauc2_bal"], "tpr1_unw": ev["cb_tpr1_unw"], "tpr1_bal": ev["cb_tpr1_bal"]}
        log(f"    {proto:<25}: pAUC2(unw/bal)={ev['cb_pauc2_unw']:.4f}/{ev['cb_pauc2_bal']:.4f} | TPR@1%(unw/bal)={ev['cb_tpr1_unw']:5.1f}%/{ev['cb_tpr1_bal']:5.1f}%")

    res_mod4["models_5fold"] = summary_models
    res_mod4["biophys96_oob_1shard_fprs"] = oob_errs
    res_mod4["biophys96_oob_2shard_f0"] = oob2_cal_f0
    res_mod4["biophys96_per_cell"] = {c: {"tpr1_bal_mean": m96, "tpr1_bal_std": s96, "f0_gap_pp": gap0, "kmer23_tpr1_bal": mk, "pauc2_bal": p96} for m96, c, s96, gap0, mk, p96 in cell_sc}
    res_mod4["gen_protocols_f0_biophys96"] = gen_res
    return res_mod4


# =============================================================================
# MODULE 5: TRAINING-WEIGHT SKEW & PROTOCOL SANITY AUDIT
# =============================================================================
def run_module_5(ds: V4Dataset, log) -> Dict[str, Any]:
    log("\n" + "=" * 116)
    log("MODULE 5: TRAINING-WEIGHT SKEW, EFFECTIVE SAMPLE SIZE (ESS) & PROTOCOL SANITY (FULL + ALL 17 PROTOCOLS)")
    log("=" * 116)
    protos = ["full"] + sorted(ds.metadata["generalization_protocols"].keys())
    res_mod5: Dict[str, Any] = {}

    log(f"  {'Protocol':<28} | {'posN':>6} | {'wPos max/min':>12} | {'posESS%':>7} | {'negESS%':>7} | {'wMF/wNeg':>8} | {'Pre/Post/Dk/Ex wt%':>22}")
    log("  " + "-" * 108)
    for proto in protos:
        sp = build_v4_split(ds, test_fold=0, protocol=proto, oob_shards_count=1)
        n_pos = len(sp.pos_canon_global)
        wp = sp.w_canon[:n_pos].astype(np.float64)
        wn = sp.w_canon[n_pos:].astype(np.float64)
        pos_ess = float((wp.sum() ** 2) / np.sum(wp**2))
        neg_ess = float((wn.sum() ** 2) / np.sum(wn**2))
        pos_ratio = float(wp.max() / max(1e-12, wp.min()))
        w_mf_only = float(wn[sp.n_bg_nat_train:].sum())
        w_mf_pairs = float(sp.pair_neg_weights_canon.sum()) if sp.pair_neg_weights_canon is not None else 0.0
        st_w = [100.0 * float(wn[sp.neg_strata == sid].sum()) / float(wn.sum()) for sid in range(4)]
        log(
            f"  {proto:<28} | {n_pos:6d} | {pos_ratio:12.2f} | {100*pos_ess/n_pos:6.1f}% | "
            f"{100*neg_ess/len(wn):6.1f}% | {100*w_mf_pairs/wn.sum():7.1f}% | "
            f"{st_w[0]:4.1f}/{st_w[1]:4.1f}/{st_w[2]:4.1f}/{st_w[3]:4.1f}"
        )
        res_mod5[proto] = {
            "n_pos": n_pos, "n_neg": len(wn), "pos_w_max_min": round(pos_ratio, 3),
            "pos_ess_pct": round(100 * pos_ess / n_pos, 2), "neg_ess_pct": round(100 * neg_ess / len(wn), 2),
            "w_mf_share_pct": round(100 * w_mf_pairs / float(wn.sum()), 2),
            "neg_stratum_wt_pct": {st: round(st_w[i], 2) for i, st in enumerate(NAT_STRATA_ORDER)},
        }

    # Print per-cell effective gradient share & per-sample weight on `full` Fold 0
    sp0 = build_v4_split(ds, test_fold=0, protocol="full", oob_shards_count=1)
    n_pos = len(sp0.pos_canon_global)
    wp = sp0.w_canon[:n_pos].astype(np.float64)
    cell_w: Dict[str, List[float]] = defaultdict(list)
    for c, w in zip(sp0.pos_cnames, wp.tolist()):
        cell_w[c].append(w)
    rows = sorted(
        [(float(np.mean(ws)), len(ws), 100.0 * float(np.sum(ws)) / float(wp.sum()), c) for c, ws in cell_w.items()],
        reverse=True,
    )
    log("\n  Full Fold-0 per-cell sample weights (top 6 highest & bottom 6 lowest per-sample weight):")
    for mw, n, sh, c in rows[:6] + rows[-6:]:
        log(f"    {c:<25}: trN={n:4d} | per-seq w={mw:5.2f} | grad_share={sh:4.2f}%")
    return res_mod5


def main() -> None:
    ap = argparse.ArgumentParser(description="Pre-GPU forensic & classical baseline audit of v4 split.")
    ap.add_argument("--modules", type=str, default="1,2,3,4,5", help="Comma-separated modules to run (1..5 or all).")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    mods = {1, 2, 3, 4, 5} if args.modules.strip().lower() == "all" else {int(x) for x in args.modules.split(",") if x.strip()}
    t0 = time.time()
    ds = load_v4_dataset(V4_DIR, prepare_views=False)
    mmseqs_bin = find_mmseqs_binary()

    sum_p = V4_DIR / "v4_pre_gpu_audit_summary.json"
    rep_p = V4_DIR / "v4_pre_gpu_audit_report.txt"
    summary: Dict[str, Any] = json.loads(sum_p.read_text(encoding="utf-8")) if sum_p.is_file() else {}
    lines: List[str] = []

    def log(msg: str = "") -> None:
        print(msg, flush=True)
        lines.append(msg)

    log("=" * 116)
    log(f"PANGRAM-BIO {ds.split_version} PRE-GPU AUDIT (modules={sorted(mods)}, N_active={len(ds.all_seqs):,}, sha256={ds.split_sha256[:16]}...)")
    log("=" * 116)
    summary["split_version"] = ds.split_version
    summary["split_sha256"] = ds.split_sha256

    if 1 in mods:
        summary["module1_viral_symmetry"] = run_module_1(ds, mmseqs_bin, args.threads, log)
    if 2 in mods:
        summary["module2_deep_leakage"] = run_module_2(ds, mmseqs_bin, args.threads, log)

    X96 = Xraw = None
    if (3 in mods) or (4 in mods):
        t_f = time.time()
        print(f"\n[Features] Extracting 102-dim biophysical features across {len(ds.all_seqs):,} sequences...", flush=True)
        Xraw, _, _, _, _, _, _ = afc.extract_features_parallel(ds.all_seqs)
        X96 = np.nan_to_num(Xraw[:, IDX_ALL].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        print(f"[Features] Extracted X96 shape={X96.shape} in {time.time() - t_f:.1f}s", flush=True)

    if 3 in mods:
        assert X96 is not None and Xraw is not None
        summary["module3_confounders_exchangeability"] = run_module_3(ds, X96, Xraw, log)
    if 4 in mods:
        assert X96 is not None
        summary["module4_classical_baselines"] = run_module_4(ds, X96, log)
    if 5 in mods:
        summary["module5_weight_sanity"] = run_module_5(ds, log)

    log(f"\nCompleted modules {sorted(mods)} in {time.time() - t0:.1f}s.")
    sum_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    # Append/write report per module tag or full report
    if mods == {1, 2, 3, 4, 5}:
        rep_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        part_p = V4_DIR / f"v4_pre_gpu_audit_m{''.join(str(m) for m in sorted(mods))}.txt"
        part_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        # Also keep combined report updated
        with rep_p.open("a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
    print(f"Saved summary -> {sum_p}", flush=True)


if __name__ == "__main__":
    main()
