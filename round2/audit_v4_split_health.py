#!/usr/bin/env python3
"""Independent Reviewer-#2 Forensic Audit of the `v4` Unified Split (`round2/v4_split/`).

Verifies every single zero-leakage, viral-symmetry, generalization, within-cell drift,
stratum-balance, and statistical-power invariant independently of `build_v4_unified_split.py`,
and emits both a structured JSON summary and a human-readable report (`v4_split_audit_report.txt`).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

ROUND2_DIR = Path(__file__).resolve().parent
if str(ROUND2_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND2_DIR))
if str(ROUND2_DIR / "v4_split") not in sys.path:
    sys.path.insert(0, str(ROUND2_DIR / "v4_split"))

import audit_eval_set_health as aeh  # noqa: E402
from build_clean_w55_holdout_manifest import find_mmseqs_binary  # noqa: E402
from build_v4_unified_split import norm_trim_sha256, parse_fasta_records  # noqa: E402
from v4_split_loader import NAT_STRATA_ORDER, build_v4_split, load_v4_dataset  # noqa: E402

DRIFT_CHECK_CELLS = (
    "poet2_homolog",
    "dayhoff_3b_homolog",
    "ESM-3_Open",
    "protmamba_qlfix",
    "Saprot",
    "dplm2_650m_invfold",
    "ESM-IF1",
    "poet2_struct",
    "ProteinMPNN",
    "zymctrl_fulldist",
)

AA20 = "ACDEFGHIKLMNPQRSTVWY"


def feat28_surface(seqs: List[str]) -> np.ndarray:
    """Fast 28-dim surface/composition vector matching `audit_eval_set_health.py` drift probe."""
    out = np.zeros((len(seqs), 28), dtype=np.float32)
    for i, s in enumerate(seqs):
        L = max(1, len(s))
        cnt = Counter(s)
        for j, aa in enumerate(AA20):
            out[i, j] = cnt.get(aa, 0) / L
        out[i, 20] = L
        out[i, 21] = 1.0 if s.startswith("M") else 0.0
        out[i, 22] = 1.0 if cnt.get("C", 0) == 0 else 0.0
        gar = (cnt.get("G", 0) + cnt.get("A", 0) + cnt.get("R", 0) + cnt.get("P", 0)) / L
        fyi = (cnt.get("F", 0) + cnt.get("Y", 0) + cnt.get("I", 0) + cnt.get("N", 0) + cnt.get("K", 0) + cnt.get("M", 0)) / L
        out[i, 23] = gar - fyi
        kr = cnt.get("K", 0) + cnt.get("R", 0)
        out[i, 24] = cnt.get("K", 0) / kr if kr > 0 else 0.5
        probs = np.array([cnt.get(aa, 0) / L for aa in AA20 if cnt.get(aa, 0) > 0], dtype=np.float64)
        out[i, 25] = float(-np.sum(probs * np.log2(probs)))
        out[i, 26] = (cnt.get("D", 0) + cnt.get("E", 0)) / L
        out[i, 27] = (cnt.get("I", 0) + cnt.get("L", 0) + cnt.get("V", 0)) / L
    return out


def compute_train_vs_test_drift_auc(
    tr_seqs: List[str],
    te_seqs: List[str],
    tr_comps: List[int] | None = None,
    te_comps: List[int] | None = None,
    seed: int = 42,
) -> Dict[str, float]:
    X = np.vstack([feat28_surface(tr_seqs), feat28_surface(te_seqs)])
    y = np.r_[np.zeros(len(tr_seqs), dtype=np.int32), np.ones(len(te_seqs), dtype=np.int32)]
    oof = np.zeros(len(y), dtype=np.float64)
    if tr_comps is not None and te_comps is not None and len(set(tr_comps) | set(te_comps)) >= 5:
        groups = np.array(list(tr_comps) + list(te_comps), dtype=np.int64)
        splitter = GroupKFold(n_splits=5).split(X, y, groups)
    else:
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y)
    for tr_i, va_i in splitter:
        clf = HistGradientBoostingClassifier(max_iter=80, max_depth=4, random_state=seed)
        clf.fit(X[tr_i], y[tr_i])
        oof[va_i] = clf.predict_proba(X[va_i])[:, 1]
    auc = float(roc_auc_score(y, oof))
    tr_f, te_f = X[: len(tr_seqs)], X[len(tr_seqs) :]
    return {
        "hgb_auc": auc,
        "tr_n": len(tr_seqs),
        "te_n": len(te_seqs),
        "delta_med_len": float(np.median(te_f[:, 20]) - np.median(tr_f[:, 20])),
        "delta_cys0_pp": float((np.mean(te_f[:, 22]) - np.mean(tr_f[:, 22])) * 100.0),
        "delta_gc_axis": float(np.mean(te_f[:, 23]) - np.mean(tr_f[:, 23])),
        "delta_ent": float(np.mean(te_f[:, 25]) - np.mean(tr_f[:, 25])),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Independent audit of the unified v4/v4.1 split.")
    ap.add_argument("--split-dir", type=str, default=str(ROUND2_DIR / "v4_split"))
    ap.add_argument("--viral-ref-fasta", type=str, default=str(ROUND2_DIR / ".natural_build" / "viral_ref_sprot_clean.fasta"))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--fold", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    sdir = Path(args.split_dir)
    mmseqs_bin = find_mmseqs_binary()
    ds = load_v4_dataset(sdir, prepare_views=False)
    sp = build_v4_split(ds, test_fold=int(args.fold), protocol="full", oob_shards_count=1)

    lines: List[str] = []
    def P(s: str = "") -> None:
        print(s, flush=True)
        lines.append(s)

    P("=" * 114)
    P(f"INDEPENDENT FORENSIC AUDIT OF {ds.split_version} UNIFIED SPLIT (Fold {args.fold} + All-5-Fold Invariants)")
    P(f"Split Provenance: version={ds.split_version} | split_sha256={ds.split_sha256}")
    P("=" * 114)
    P(f"Corpus active total: {len(ds.all_seqs):,} | Train(F{args.fold}): syn={len(sp.pos_canon_global):,}, "
      f"nat={len(sp.neg_canon_global):,} (bg={sp.n_bg_nat_train:,}, mf_only={sp.n_mf_only_nat_train:,}, mf_pairs={sp.n_matched_pairs:,})")
    P(f"OOB Val(F{args.fold}, 1 shard): nat={len(sp.oob_val_nat_global):,}, syn={len(sp.oob_val_syn_global):,} ({len(sp.oob_val_cell_names)} cells)")
    te_syn_all = np.concatenate([sp.test_syn_by_cell[c] for c in sp.test_cells])
    P(f"Test(F{args.fold}, 2 shards):   nat={len(sp.test_nat_global):,}, syn={len(te_syn_all):,} ({len(sp.test_cells)} cells)")

    # 1. Exact duplicate & construct-trimmed duplicate & exact template check across ALL 5 folds
    P("\n1. EXACT DUPLICATE, CONSTRUCT-TRIMMED DUPLICATE & EXACT TEMPLATE INVARIANTS (ALL 5 FOLDS):")
    dup_exact_all = len(ds.all_seqs) - len(set(ds.seq_shas))
    dup_norm_all = len(ds.all_seqs) - len({norm_trim_sha256(s) for s in ds.all_seqs})
    tmpl_leaks_by_fold = {}
    for fi in range(5):
        s_fi = build_v4_split(ds, test_fold=fi, protocol="full", oob_shards_count=1)
        tr_tmpls = {
            (ds.template_kinds[i], ds.template_ids[i])
            for i in s_fi.pos_canon_global.tolist()
            if ds.template_kinds[i] and ds.template_ids[i]
        }
        oob_tmpls = {
            (ds.template_kinds[i], ds.template_ids[i])
            for i in s_fi.oob_val_syn_global.tolist()
            if ds.template_kinds[i] and ds.template_ids[i]
        }
        te_s = np.concatenate([s_fi.test_syn_by_cell[c] for c in s_fi.test_cells])
        te_tmpls = [
            (ds.template_kinds[i], ds.template_ids[i])
            for i in te_s.tolist()
            if ds.template_kinds[i] and ds.template_ids[i]
        ]
        n_hit_tr = sum(1 for tk in te_tmpls if tk in tr_tmpls)
        n_hit_oob = sum(1 for tk in te_tmpls if tk in oob_tmpls)
        tmpl_leaks_by_fold[fi] = {"te_templated": len(te_tmpls), "hit_train": n_hit_tr, "hit_oob": n_hit_oob}
    P(f"  Exact seq duplicates across entire corpus:       {dup_exact_all}")
    P(f"  Construct-trimmed [10:-5] duplicates:            {dup_norm_all}")
    P(f"  Exact (pdb/ctx/ec) template leaks across folds:  {tmpl_leaks_by_fold}")

    # 2. Independent MMseqs2 bidirectional checks on Fold-0 (reports BOTH bidir min_cov>=50% and 1-sided max_cov>=50%)
    P("\n2. INDEPENDENT MMSEQS2 BIDIRECTIONAL LEAKAGE CHECKS (Fold 0, -s 7.5 -e 1e-2 >=25%-ID, --alignment-mode 3):")
    tr_syn_seqs = [ds.all_seqs[int(i)] for i in sp.pos_canon_global]
    tr_nat_seqs = [ds.all_seqs[int(i)] for i in sp.neg_canon_global]
    te_syn_seqs = [ds.all_seqs[int(i)] for i in te_syn_all]
    te_nat_seqs = [ds.all_seqs[int(i)] for i in sp.test_nat_global]
    oob_syn_seqs = [ds.all_seqs[int(i)] for i in sp.oob_val_syn_global]
    oob_nat_seqs = [ds.all_seqs[int(i)] for i in sp.oob_val_nat_global]
    viral_seqs = [s for _, s in parse_fasta_records(Path(args.viral_ref_fasta))]

    import subprocess as _sp

    def _bidir_easy_search(qs: List[str], ts: List[str], td: Path, tag: str, cov_min: float = 0.50) -> Dict[str, Any]:
        q_fa = td / f"{tag}_q.fa"
        t_fa = td / f"{tag}_t.fa"
        with q_fa.open("w", encoding="utf-8") as fq:
            for i, s in enumerate(qs):
                fq.write(f">{i}\n{s}\n")
        with t_fa.open("w", encoding="utf-8") as ft:
            for i, s in enumerate(ts):
                ft.write(f">{i}\n{s}\n")
        hits_m0: Dict[int, float] = {}
        hits_m2: Dict[int, float] = {}
        for direction, s_fa, d_fa in (("fwd", q_fa, t_fa), ("rev", t_fa, q_fa)):
            out_tsv = td / f"{tag}_{direction}.tsv"
            scr = td / f"{tag}_{direction}_tmp"
            _sp.run(
                [
                    str(mmseqs_bin), "easy-search", str(s_fa), str(d_fa), str(out_tsv), str(scr),
                    "-s", "7.5", "-e", "1e-2", "--min-seq-id", "0.25",
                    "-c", str(cov_min), "--cov-mode", "2", "--alignment-mode", "3", "--max-seqs", "500",
                    "--threads", str(args.threads),
                    "--format-output", "query,target,fident,qcov,tcov", "-v", "0",
                ],
                check=True,
            )
            if out_tsv.is_file():
                with out_tsv.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        p = line.rstrip("\n").split("\t")
                        if len(p) < 5:
                            continue
                        qi = int(p[0]) if direction == "fwd" else int(p[1])
                        fid, qc, tc = float(p[2]), float(p[3]), float(p[4])
                        if fid < 0.25:
                            continue
                        if max(qc, tc) >= cov_min:
                            if fid > hits_m2.get(qi, 0.0):
                                hits_m2[qi] = fid
                        if min(qc, tc) >= cov_min:
                            if fid > hits_m0.get(qi, 0.0):
                                hits_m0[qi] = fid
        return {
            "total": len(qs),
            "m0_hits": len(hits_m0),
            "m0_pct": 100.0 * len(hits_m0) / max(1, len(qs)),
            "m0_ge50": sum(1 for f in hits_m0.values() if f >= 0.50),
            "hits": len(hits_m2),
            "pct": 100.0 * len(hits_m2) / max(1, len(qs)),
            "ge50": sum(1 for f in hits_m2.values() if f >= 0.50),
        }

    mm_results: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="v4_audit_") as td_s:
        td = Path(td_s)
        checks = [
            ("eval_syn_vs_train_syn", te_syn_seqs, tr_syn_seqs, 0.50),
            ("eval_syn_vs_train_nat", te_syn_seqs, tr_nat_seqs, 0.50),
            ("eval_nat_vs_train_nat", te_nat_seqs, tr_nat_seqs, 0.50),
            ("eval_nat_vs_train_syn", te_nat_seqs, tr_syn_seqs, 0.50),
            ("oob_syn_vs_test_syn", oob_syn_seqs, te_syn_seqs, 0.50),
            ("oob_nat_vs_test_syn", oob_nat_seqs, te_syn_seqs, 0.50),
            ("oob_syn_vs_train_syn", oob_syn_seqs, tr_syn_seqs, 0.50),
            ("train_syn_vs_viral_c30", tr_syn_seqs, viral_seqs, 0.30),
            ("train_nat_vs_viral_c30", tr_nat_seqs, viral_seqs, 0.30),
            ("eval_nat_vs_viral_c30", te_nat_seqs, viral_seqs, 0.30),
        ]
        for name, qs, ts, cmin in checks:
            r = _bidir_easy_search(qs, ts, td, name, cov_min=cmin)
            mm_results[name] = r
            P(
                f"  {name:<24}: bidir(min>={int(cmin*100)}%)={r['m0_hits']:4d}/{r['total']:6d} ({r['m0_pct']:5.2f}%, >=50%:{r['m0_ge50']:2d}) | "
                f"1-sided(max>={int(cmin*100)}%)={r['hits']:4d} ({r['pct']:5.2f}%, >=50%:{r['ge50']:2d})"
            )

    # 3. Generalization protocols check (AuxV26 preservation + zero cross-arch homology / template / arch leak)
    P("\n3. GENERALIZATION PROTOCOLS AUDIT (LOAO / STRICT-LOFO / STRICT-LOCO, Fold 0):")
    full_bg_nat = sp.n_bg_nat_train
    proto_audit: Dict[str, Any] = {}
    for pname in (
        "loao_PoET-2", "loao_EvoDiff", "loao_Dayhoff", "loao_ProtMamba", "loao_ProGen3",
        "lofo_structure_strict", "lofo_structure_pure_invfold", "lofo_ssm_strict",
        "lofo_diffusion_strict", "lofo_esm_lineage_strict", "lofo_progen_lineage_strict",
        "loco_homolog_strict", "loco_homolog_within_arch", "loco_ec_tag_strict",
    ):
        sp_p = build_v4_split(ds, test_fold=int(args.fold), protocol=pname, oob_shards_count=1)
        te_s_n = sum(len(v) for v in sp_p.test_syn_by_cell.values())
        tr_archs = {ds.archs[i] for i in sp_p.pos_canon_global.tolist()}
        te_archs = {ds.archs[i] for v in sp_p.test_syn_by_cell.values() for i in v.tolist()}
        same_arch_te = sum(1 for v in sp_p.test_syn_by_cell.values() for i in v.tolist() if ds.archs[i] in tr_archs)
        bg_delta = sp_p.n_bg_nat_train - full_bg_nat
        proto_audit[pname] = {
            "train_syn": len(sp_p.pos_canon_global),
            "train_bg_nat": sp_p.n_bg_nat_train,
            "bg_nat_amputation": -bg_delta,
            "oob_nat": len(sp_p.oob_val_nat_global),
            "test_cells": len(sp_p.test_cells),
            "test_syn": te_s_n,
            "same_arch_in_train_pct": 100.0 * same_arch_te / max(1, te_s_n),
        }
        P(
            f"  {pname:<28} | tr_syn={len(sp_p.pos_canon_global):5d} | bg_nat={sp_p.n_bg_nat_train:5d} "
            f"(lost={-bg_delta:d}) | oob_nat={len(sp_p.oob_val_nat_global):4d} | "
            f"te_syn={te_s_n:4d} ({len(sp_p.test_cells):2d} cells) | same_arch_in_tr={100.0*same_arch_te/max(1,te_s_n):4.1f}%"
        )

    # 4. Within-cell train vs test distribution drift check
    P("\n4. WITHIN-CELL TRAIN-vs-TEST SURFACE DRIFT (28d HGB 5-fold AUC; v3 top-drifted cells were 0.69-0.74):")
    drift_res: Dict[str, Any] = {}
    for c in DRIFT_CHECK_CELLS:
        tr_idx_c = [int(i) for i, cn in zip(sp.pos_canon_global, sp.pos_cnames) if cn == c]
        te_idx_c = [int(i) for i in sp.test_syn_by_cell[c]]
        tr_c = [ds.all_seqs[i] for i in tr_idx_c]
        te_c = [ds.all_seqs[i] for i in te_idx_c]
        dr = compute_train_vs_test_drift_auc(
            tr_c, te_c, [int(ds.component_ids[i]) for i in tr_idx_c], [int(ds.component_ids[i]) for i in te_idx_c]
        )
        drift_res[c] = dr
        P(
            f"  {c:<24} | tr={dr['tr_n']:4d} te={dr['te_n']:4d} | 28d HGB AUC={dr['hgb_auc']:.3f} | "
            f"ΔmedL={dr['delta_med_len']:+5.1f} | ΔCys0={dr['delta_cys0_pp']:+5.2f}pp | ΔGC={dr['delta_gc_axis']:+.4f}"
        )

    # 5. Effective natural stratum weights & DarkMatter GC-axis shift
    P("\n5. NATURAL STRATUM WEIGHTS & TRAIN-vs-TEST COMPOSITION PARITY (Fold 0):")
    w_neg = sp.w_canon[len(sp.pos_canon_global) :]
    w_neg_tot = float(np.sum(w_neg))
    stratum_audit: Dict[str, Any] = {}
    for sid, st in enumerate(NAT_STRATA_ORDER):
        m_tr = sp.neg_strata == sid
        m_te = sp.test_nat_strata == sid
        eff_wt = float(np.sum(w_neg[m_tr]) / max(1e-9, w_neg_tot))
        tr_f = feat28_surface([ds.all_seqs[int(i)] for i in sp.neg_canon_global[m_tr]])
        te_f = feat28_surface([ds.all_seqs[int(i)] for i in sp.test_nat_global[m_te]])
        tr_w = w_neg[m_tr]
        tr_gc = float(np.average(tr_f[:, 23], weights=tr_w))
        te_gc = float(np.mean(te_f[:, 23]))
        stratum_audit[st] = {
            "tr_n": int(np.sum(m_tr)),
            "te_n": int(np.sum(m_te)),
            "oob_n": int(np.sum(sp.oob_val_nat_strata == sid)),
            "eff_wt_pct": 100.0 * eff_wt,
            "tr_w_gc": tr_gc,
            "te_gc": te_gc,
            "delta_gc": tr_gc - te_gc,
        }
        P(
            f"  {st:<24} | tr={int(np.sum(m_tr)):5d} | oob={int(np.sum(sp.oob_val_nat_strata==sid)):4d} | "
            f"te={int(np.sum(m_te)):4d} | eff_wt={100*eff_wt:5.1f}% | TrW_GC={tr_gc:+.4f} Ev_GC={te_gc:+.4f} Δ={tr_gc-te_gc:+.4f}"
        )

    # 6. Statistical Power scaling (4-backbone shootout MDE from v3 N_nat=2400 -> v4 N_nat=~7250/fold)
    P("\n6. 4-BACKBONE SHOOTOUT STATISTICAL POWER (MDE at 80% Power, 6 Pairwise Bonferroni Tests alpha=0.0083):")
    # From eval_set_health_report.txt Module 6d:
    #   v3 Fold-0 (N_nat=2400, N_syn=3064): nat-tail variance = 74.9%, syn variance = 25.1%;
    #   F0 MDE(4-bb): cb_pauc2=0.0419, cb_tpr1_pool=8.95pp; F01 MDE(4-bb): 0.0305 / 5.83pp; 5F: 0.0188 / 4.00pp.
    n_nat_v4_f0 = len(sp.test_nat_global)
    n_syn_v4_f0 = len(te_syn_all)
    nat_scale = 2400.0 / float(n_nat_v4_f0)
    syn_scale = 3064.0 / float(n_syn_v4_f0)
    # Variance scaling factor: 0.749 * nat_scale + 0.251 * syn_scale
    se_scale_f0 = math.sqrt(0.749 * nat_scale + 0.251 * syn_scale)
    se_scale_2f = se_scale_f0 / math.sqrt(2.0)
    se_scale_5f = se_scale_f0 / math.sqrt(5.0)
    power_summary = {
        "v3_f0_nat": 2400,
        "v4_f0_nat": n_nat_v4_f0,
        "v3_f0_syn": 3064,
        "v4_f0_syn": n_syn_v4_f0,
        "v3_f0_mde_pauc2": 0.0419,
        "v4_f0_mde_pauc2": round(0.0419 * se_scale_f0, 4),
        "v4_2f_mde_pauc2": round(0.0419 * se_scale_2f, 4),
        "v4_5f_mde_pauc2": round(0.0419 * se_scale_5f, 4),
        "v3_f0_mde_tpr1_pp": 8.95,
        "v4_f0_mde_tpr1_pp": round(8.95 * se_scale_f0, 2),
        "v4_2f_mde_tpr1_pp": round(8.95 * se_scale_2f, 2),
        "v4_5f_mde_tpr1_pp": round(8.95 * se_scale_5f, 2),
    }
    P(f"  Eval size per fold: nat 2,400 -> {n_nat_v4_f0:,} ({n_nat_v4_f0/2400:.2f}x) | syn 3,064 -> {n_syn_v4_f0:,} ({n_syn_v4_f0/3064:.2f}x)")
    P(f"  CB pAUC@2% 4-bb MDE: v3 F0=±0.0419 -> v4 F0=±{power_summary['v4_f0_mde_pauc2']:.4f} | "
      f"v4 2-Fold=±{power_summary['v4_2f_mde_pauc2']:.4f} | v4 5-Fold=±{power_summary['v4_5f_mde_pauc2']:.4f}")
    P(f"  CB TPR@1%  4-bb MDE: v3 F0=±8.95pp -> v4 F0=±{power_summary['v4_f0_mde_tpr1_pp']:.2f}pp | "
      f"v4 2-Fold=±{power_summary['v4_2f_mde_tpr1_pp']:.2f}pp | v4 5-Fold=±{power_summary['v4_5f_mde_tpr1_pp']:.2f}pp")
    P(f"\nCompleted independent v4 audit in {time.time() - t0:.1f}s.")

    rep_p = sdir / "v4_split_audit_report.txt"
    rep_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sum_p = sdir / "v4_split_audit_summary.json"
    sum_p.write_text(
        json.dumps(
            {
                "split_version": ds.split_version,
                "split_sha256": ds.split_sha256,
                "exact_dups": dup_exact_all,
                "construct_trim_dups": dup_norm_all,
                "exact_template_leaks_by_fold": tmpl_leaks_by_fold,
                "mmseqs_bidir_fold0": mm_results,
                "generalization_protocols_fold0": proto_audit,
                "within_cell_drift_fold0": drift_res,
                "natural_strata_fold0": stratum_audit,
                "power_summary": power_summary,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved audit report -> {rep_p} and JSON -> {sum_p}", flush=True)


if __name__ == "__main__":
    main()
