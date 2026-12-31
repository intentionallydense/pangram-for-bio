#!/usr/bin/env python3
"""Evaluate frozen ProteinLens v4.4 5-Way SOTA on wet-lab LLM-orchestrated & BDT proteins.

Scores all sequences in `round2/eval_wetlab_llm_v44/wetlab_llm_manifest.tsv` (5,718 seqs:
1,440 Anthropic Claude autonomous binders + 4,278 Adaptyv Proteinbase proteins, incl. 255
LLM-agent designs and 2,556 human-run BDT designs) across all 5 SOTA arms × 5 folds:
  - esm2_3b_fr (20%) + esm2_3b_lora4 (25%) + progen3_3b_fr (15%)
  - esmc_600m_fr (20%) + esmc_600m_lora8 (20%)

Reuses the precomputed 3,000 fresh lockbox naturals (`nat_inrange_sota_5fold.npz`) and
frozen v4.4 OOF balanced thresholds (`q99 = +2.116277`, `q98 = +1.823502`), plus computes:
  - Full 3-stratum natural controls (N=3,000)
  - Length-matched 50..120 aa natural controls (N=1,409)
  - Swiss-Prot-only natural controls (N=2,000, no DarkMatter)
  - Stratified slices by agent, wet-lab binding status, Kd tier, backbone BDT,
    sequence-writing BDT, LLM optimization rounds, final sequence step, and Proteinbase method.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

ROUND2_DIR = Path(__file__).resolve().parent
PROJECT_DIR = ROUND2_DIR.parent
sys.path.insert(0, str(ROUND2_DIR))
import eval_lockbox_v44_regimes as ev  # noqa: E402

SOTA_ARMS = [
    "progen3_3b_fr",
    "esmc_600m_fr",
    "esmc_600m_lora8",
    "esm2_3b_fr",
    "esm2_3b_lora4",
    "sota_5way",
]

FROZEN_V44_Q99 = {
    "progen3_3b_fr": 2.577725,
    "esmc_600m_fr": 2.937049,
    "esmc_600m_lora8": 2.358734,
    "esm2_3b_fr": 2.898394,
    "esm2_3b_lora4": 2.304401,
    "sota_5way": 2.116277,
}

# Frozen v4.4 OOF multi-FPR thresholds for sota_5way (from cpu_analysis_summary.txt)
FROZEN_SOTA_THRS = {
    "v44_q999": 2.8239,  # 0.1% target FPR (LB bal FPR = 0.17%)
    "v44_q995": 2.3893,  # 0.5% target FPR (LB bal FPR = 0.40%)
    "v44_q99": 2.116277,  # 1.0% target FPR (LB bal FPR = 0.97%)
    "v44_q98": 1.823502,  # 2.0% target FPR (LB bal FPR = 2.27%)
}


def combine_sota(arm_z: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    out = dict(arm_z)
    out["sota_5way"] = (
        0.20 * out["esm2_3b_fr"]
        + 0.25 * out["esm2_3b_lora4"]
        + 0.15 * out["progen3_3b_fr"]
        + 0.20 * out["esmc_600m_fr"]
        + 0.20 * out["esmc_600m_lora8"]
    )
    return out


def load_manifest(manifest_path: Path) -> List[Dict[str, str]]:
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def score_all_sota(
    rows: Sequence[Dict[str, str]],
    releases_dir: Path,
    cache_dir: Path,
    device: str,
    report_only: bool = False,
) -> Dict[str, np.ndarray]:
    records = [(r["seq_id"], r["sequence"]) for r in rows]
    expected_msha = ev._manifest_sha256(records)
    arm_z: Dict[str, np.ndarray] = {}

    def _validate(d: Dict[str, np.ndarray], keys: Sequence[str], path: Path) -> None:
        cached_sha = str(d["manifest_sha256"].item()) if "manifest_sha256" in d else ""
        if cached_sha != expected_msha:
            raise RuntimeError(f"Cache sha mismatch in {path}: {cached_sha} != {expected_msha}")
        for k in keys:
            if d[k].shape != (5, len(records)):
                raise RuntimeError(f"Cache shape mismatch for {k} in {path}: {d[k].shape}")

    for btag, rdir, sname, cname, lrank, lstate, afr, alo, bs in [
        ("esm2_3b", releases_dir / "proteinlens-esm2-3b-v44", "infer_proteinlens_esm2_3b.py", "ProteinLensESM2_3B", 4, "bestep", "esm2_3b_fr", "esm2_3b_lora4", 32),
        ("esmc_600m", releases_dir / "proteinlens-esmc-600m-v44", "infer_proteinlens_esmc.py", "ProteinLensESMC", 8, "bestep", "esmc_600m_fr", "esmc_600m_lora8", 64),
    ]:
        cpath = cache_dir / f"{btag}_wetlab_llm_len512.npz"
        if report_only:
            d = dict(np.load(cpath, allow_pickle=False))
            _validate(d, (f"{afr}_z", f"{alo}_z"), cpath)
        else:
            d = ev.score_esm_or_esmc_backbone(
                btag, rdir, sname, cname, lrank, lstate, afr, alo, records, 512, bs, device, cpath
            )
        arm_z[afr] = d[f"{afr}_z"]
        arm_z[alo] = d[f"{alo}_z"]

    p3_cache = cache_dir / "progen3_3b_wetlab_llm_len512.npz"
    if report_only:
        d_p3 = dict(np.load(p3_cache, allow_pickle=False))
        _validate(d_p3, ("progen3_3b_fr_z",), p3_cache)
    else:
        d_p3 = ev.score_progen3_backbone(
            releases_dir / "proteinlens-progen3-3b-v44", records, 512, 32, device, p3_cache
        )
    arm_z["progen3_3b_fr"] = d_p3["progen3_3b_fr_z"]
    return combine_sota(arm_z)


def eval_slice(
    idx: np.ndarray,
    syn_z_5f: Dict[str, np.ndarray],
    nat_views: Dict[str, Tuple[Dict[str, np.ndarray], np.ndarray]],
) -> Dict[str, Any]:
    n = int(len(idx))
    if n == 0:
        return {"n": 0}
    res: Dict[str, Any] = {"n": n}

    sz_sota = syn_z_5f["sota_5way"].mean(axis=0)[idx]
    res["sota_z_mean"] = round(float(np.mean(sz_sota)), 4)
    res["sota_z_median"] = round(float(np.median(sz_sota)), 4)
    res["sota_z_q10"] = round(float(np.quantile(sz_sota, 0.10)), 4)
    res["sota_z_q90"] = round(float(np.quantile(sz_sota, 0.90)), 4)
    for tname, tval in FROZEN_SOTA_THRS.items():
        res[f"tpr_{tname}"] = round(float((sz_sota >= tval).mean()), 6)

    res["views"] = {}
    for vname, (nz_dict, nw) in nat_views.items():
        pa, t1, _ = ev.weighted_pauc_and_tpr(nz_dict["sota_5way"], nw, sz_sota)
        res["views"][vname] = {
            "pauc2": round(float(pa), 6),
            "tpr1_lb": round(float(t1), 6),
        }

    # Per-arm TPR@v44_q99 and full-natural pAUC@2%
    nz_full, nw_full = nat_views["full_3k"]
    res["per_arm"] = {}
    for arm in SOTA_ARMS:
        sz_a = syn_z_5f[arm].mean(axis=0)[idx]
        pa, t1, _ = ev.weighted_pauc_and_tpr(nz_full[arm], nw_full, sz_a)
        res["per_arm"][arm] = {
            "pauc2": round(float(pa), 6),
            "tpr_v44_q99": round(float((sz_a >= FROZEN_V44_Q99[arm]).mean()), 6),
        }
    return res


def opt_round_bucket(v: str) -> str:
    if not v:
        return "unknown"
    r = int(v)
    if r == 0:
        return "0_rounds"
    if r <= 2:
        return "1_2_rounds"
    if r <= 5:
        return "3_5_rounds"
    if r <= 10:
        return "6_10_rounds"
    return "11_26_rounds"


def kd_bucket(binding: str, kd_str: str) -> str:
    if binding != "True":
        return "non_binder" if binding == "False" else "inconclusive"
    if not kd_str:
        return "binder_no_kd"
    try:
        kd = float(kd_str)
    except Exception:
        return "binder_no_kd"
    if kd < 10.0:
        return "binder_lt10nM"
    if kd < 100.0:
        return "binder_10_100nM"
    if kd < 1000.0:
        return "binder_100_1000nM"
    return "binder_ge1000nM"


def group_indices(rows: Sequence[Dict[str, str]], key_fn, min_n: int = 1) -> Dict[str, np.ndarray]:
    buckets: Dict[str, List[int]] = collections.defaultdict(list)
    for i, r in enumerate(rows):
        k = key_fn(r)
        if k is not None:
            buckets[k].append(i)
    return {
        k: np.array(v, dtype=np.int64)
        for k, v in sorted(buckets.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        if len(v) >= min_n
    }


def fmt_table(title: str, group_metrics: Dict[str, Dict[str, Any]], show_arms: bool = False) -> List[str]:
    lines = [f"\n{title}"]
    hdr = (
        f"  {'Group':42s} {'N':>5s} | {'MedZ':>6s} | "
        f"{'@0.1%':>6s} {'@0.5%':>6s} {'@1%q99':>7s} {'@2%q98':>7s} | "
        f"{'pA2(3k)':>7s} {'pA2(50-120)':>11s} {'pA2(SP)':>7s}"
    )
    lines.append(hdr)
    lines.append("  " + "-" * (len(hdr) - 2))
    for k, m in group_metrics.items():
        if m.get("n", 0) == 0:
            continue
        v = m["views"]
        lines.append(
            f"  {k[:42]:42s} {m['n']:5d} | {m['sota_z_median']:6.2f} | "
            f"{100*m['tpr_v44_q999']:5.1f}% {100*m['tpr_v44_q995']:5.1f}% "
            f"{100*m['tpr_v44_q99']:6.1f}% {100*m['tpr_v44_q98']:6.1f}% | "
            f"{v['full_3k']['pauc2']:7.4f} {v['len_50_120']['pauc2']:11.4f} {v['sprot_only']['pauc2']:7.4f}"
        )
    if show_arms:
        lines.append("\n  Per-Arm TPR@v44_q99 (full_3k pAUC@2%):")
        ahdr = f"  {'Group':32s} {'N':>5s} | " + " | ".join(f"{a:>14s}" for a in SOTA_ARMS)
        lines.append(ahdr)
        lines.append("  " + "-" * (len(ahdr) - 2))
        for k, m in group_metrics.items():
            if m.get("n", 0) == 0:
                continue
            vals = [
                f"{100*m['per_arm'][a]['tpr_v44_q99']:5.1f}%({m['per_arm'][a]['pauc2']:.3f})"
                for a in SOTA_ARMS
            ]
            lines.append(f"  {k[:32]:32s} {m['n']:5d} | " + " | ".join(f"{x:>14s}" for x in vals))
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=PROJECT_DIR / "round2" / "eval_wetlab_llm_v44")
    ap.add_argument("--releases-dir", type=Path, default=PROJECT_DIR / "releases")
    ap.add_argument("--nat-npz", type=Path, default=PROJECT_DIR / "round2" / "lockbox_v44_unseen_gen" / "nat_inrange_sota_5fold.npz")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    work_dir = args.work_dir.resolve()
    manifest_path = work_dir / "wetlab_llm_manifest.tsv"
    cache_dir = work_dir / "scores_cache"
    rows = load_manifest(manifest_path)
    print(f"[eval-wetlab] loaded {len(rows):,} sequences from {manifest_path}", flush=True)

    # Load precomputed 3,000 fresh lockbox naturals
    nd = dict(np.load(args.nat_npz, allow_pickle=False))
    nat_strata = [str(x) for x in nd["strata"].tolist()]
    nat_lens = nd["seq_lens"].astype(int)
    nat_arm_5f = combine_sota({
        "esm2_3b_fr": nd["esm2_3b_fr_z"],
        "esm2_3b_lora4": nd["esm2_3b_lora4_z"],
        "esmc_600m_fr": nd["esmc_600m_fr_z"],
        "esmc_600m_lora8": nd["esmc_600m_lora8_z"],
        "progen3_3b_fr": nd["progen3_3b_fr_z"],
    })
    nat_arm_m = {k: v.mean(axis=0) for k, v in nat_arm_5f.items()}

    def _make_view(mask: np.ndarray) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        idx = np.where(mask)[0]
        sub_s = [nat_strata[i] for i in idx]
        nw = ev.build_balanced_neg_weights(sub_s)
        return ({k: v[idx] for k, v in nat_arm_m.items()}, nw)

    mask_all = np.ones(len(nat_strata), dtype=bool)
    mask_short = (nat_lens >= 50) & (nat_lens <= 120)
    mask_sprot = np.array([s != "DarkMatter_Metagenomic" for s in nat_strata], dtype=bool)
    nat_views = {
        "full_3k": _make_view(mask_all),
        "len_50_120": _make_view(mask_short),
        "sprot_only": _make_view(mask_sprot),
    }

    # Check natural FPR at frozen v4.4 thresholds on each natural view
    nat_fpr_check = {}
    for vname, (nz_dict, nw) in nat_views.items():
        z = nz_dict["sota_5way"]
        nat_fpr_check[vname] = {
            "n_nat": int(len(z)),
            **{tname: round(float(nw[z >= tval].sum()), 6) for tname, tval in FROZEN_SOTA_THRS.items()},
        }

    # Score all sequences
    syn_z_5f = score_all_sota(rows, args.releases_dir, cache_dir, args.device, report_only=args.report_only)
    syn_z_m = {k: v.mean(axis=0) for k, v in syn_z_5f.items()}

    # Write per-sequence scores TSV (no raw sequence to stay lightweight, joins cleanly on seq_id)
    scores_tsv = work_dir / "wetlab_llm_scores.tsv"
    meta_cols = [c for c in rows[0].keys() if c != "sequence"]
    score_cols = [f"{a}_z" for a in SOTA_ARMS]
    with scores_tsv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(meta_cols + score_cols)
        for i, r in enumerate(rows):
            w.writerow(
                [r[c] for c in meta_cols]
                + [f"{float(syn_z_m[a][i]):.6f}" for a in SOTA_ARMS]
            )

    # Helper to evaluate a dict of group -> idx
    def eval_groups(gmap: Dict[str, np.ndarray]) -> Dict[str, Dict[str, Any]]:
        return {k: eval_slice(idx, syn_z_5f, nat_views) for k, idx in gmap.items()}

    # 1. Top-level cohorts
    cohorts = eval_groups(group_indices(rows, lambda r: r["cohort"]))
    cohorts["ALL_LLM_ORCHESTRATED"] = eval_slice(
        np.array([i for i, r in enumerate(rows) if r["is_llm_orchestrated"] == "1"], dtype=np.int64),
        syn_z_5f,
        nat_views,
    )

    # 2. Anthropic deep-dive slices
    anth_idx_fn = lambda pred: np.array(
        [i for i, r in enumerate(rows) if r["cohort"] == "anthropic_claude_binders" and pred(r)],
        dtype=np.int64,
    )
    anth_by_agent = eval_groups(group_indices(rows, lambda r: r["llm_agent"] if r["cohort"] == "anthropic_claude_binders" else None))
    anth_by_binding = eval_groups(group_indices(
        rows,
        lambda r: ("confirmed_binder" if r["wetlab_binding"] == "True" else ("non_binder" if r["wetlab_binding"] == "False" else "inconclusive_gdf8"))
        if r["cohort"] == "anthropic_claude_binders" else None,
    ))
    anth_by_kd = eval_groups(group_indices(
        rows,
        lambda r: kd_bucket(r["wetlab_binding"], r["wetlab_kd_nM"]) if r["cohort"] == "anthropic_claude_binders" else None,
    ))
    anth_by_vendor = eval_groups(group_indices(
        rows,
        lambda r: (r["wetlab_strength"] or "none") if r["cohort"] == "anthropic_claude_binders" else None,
    ))
    anth_by_backbone = eval_groups(group_indices(
        rows,
        lambda r: r["backbone_method"] if r["cohort"] == "anthropic_claude_binders" else None,
    ))
    anth_by_seq_method = eval_groups(group_indices(
        rows,
        lambda r: r["seq_design_method"] if r["cohort"] == "anthropic_claude_binders" else None,
    ))
    anth_by_opt_rounds = eval_groups(group_indices(
        rows,
        lambda r: opt_round_bucket(r["opt_rounds"]) if r["cohort"] == "anthropic_claude_binders" else None,
    ))
    anth_by_opt_strat = eval_groups(group_indices(
        rows,
        lambda r: r["opt_strategy"] if r["cohort"] == "anthropic_claude_binders" else None,
    ))
    anth_by_final_step = eval_groups(group_indices(
        rows,
        lambda r: r["final_seq_step"] if r["cohort"] == "anthropic_claude_binders" else None,
    ))
    anth_by_target = eval_groups(group_indices(
        rows,
        lambda r: r["target"] if r["cohort"] == "anthropic_claude_binders" else None,
    ))

    # 3. Proteinbase LLM agents breakdown
    pb_llm_by_agent = eval_groups(group_indices(
        rows,
        lambda r: r["llm_agent"] if r["cohort"].startswith("pb_llm_") else None,
    ))
    pb_llm_by_binding = eval_groups(group_indices(
        rows,
        lambda r: (f"pb_llm__binding_{r['wetlab_binding'] or 'untested'}") if r["cohort"].startswith("pb_llm_") else None,
    ))

    # 4. Proteinbase human BDT top methods (n >= 10) + wet-lab binding split
    pb_human_by_method = eval_groups(group_indices(
        rows,
        lambda r: r["backbone_method"] if r["cohort"] == "pb_human_bdt" else None,
        min_n=10,
    ))
    pb_human_by_binding = eval_groups(group_indices(
        rows,
        lambda r: (f"pb_human_bdt__binding_{r['wetlab_binding'] or 'untested'}") if r["cohort"] == "pb_human_bdt" else None,
    ))
    pb_untagged_by_binding = eval_groups(group_indices(
        rows,
        lambda r: (f"pb_untagged__binding_{r['wetlab_binding'] or 'untested'}") if r["cohort"] == "pb_untagged_or_control" else None,
    ))
    pb_by_len = eval_groups(group_indices(
        rows,
        lambda r: ("pb_lt50aa" if int(r["seq_len"]) < 50 else ("pb_50_120aa" if int(r["seq_len"]) <= 120 else "pb_121_500aa"))
        if r["source_dataset"] == "adaptyv_proteinbase" else None,
    ))

    # Correlation between opt_rounds / esmc_ll / log10(kd) and sota_5way_z inside Anthropic
    def _corr(xs: List[float], ys: List[float]) -> Dict[str, Any]:
        if len(xs) < 5:
            return {"n": len(xs), "pearson": None}
        x, y = np.array(xs, dtype=np.float64), np.array(ys, dtype=np.float64)
        if np.std(x) < 1e-12 or np.std(y) < 1e-12:
            return {"n": len(xs), "pearson": None}
        return {"n": len(xs), "pearson": round(float(np.corrcoef(x, y)[0, 1]), 4)}

    anth_opt_x, anth_opt_y = [], []
    anth_kd_x, anth_kd_y = [], []
    anth_ll_x, anth_ll_y = [], []
    for i, r in enumerate(rows):
        if r["cohort"] != "anthropic_claude_binders":
            continue
        z = float(syn_z_m["sota_5way"][i])
        if r["opt_rounds"]:
            anth_opt_x.append(float(r["opt_rounds"]))
            anth_opt_y.append(z)
        if r["wetlab_binding"] == "True" and r["wetlab_kd_nM"]:
            try:
                kd = float(r["wetlab_kd_nM"])
                if kd > 0:
                    anth_kd_x.append(math.log10(kd))
                    anth_kd_y.append(z)
            except Exception:
                pass
        if r["esmc_ll_at_selection"]:
            try:
                anth_ll_x.append(float(r["esmc_ll_at_selection"]))
                anth_ll_y.append(z)
            except Exception:
                pass

    correlations = {
        "anthropic_opt_rounds_vs_sota_z": _corr(anth_opt_x, anth_opt_y),
        "anthropic_log10_kd_nM_vs_sota_z": _corr(anth_kd_x, anth_kd_y),
        "anthropic_esmc_ll_vs_sota_z": _corr(anth_ll_x, anth_ll_y),
    }

    summary = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_total_scored": len(rows),
        "frozen_sota_thresholds": FROZEN_SOTA_THRS,
        "natural_control_fpr_check": nat_fpr_check,
        "cohorts": cohorts,
        "anthropic": {
            "by_agent": anth_by_agent,
            "by_binding": anth_by_binding,
            "by_kd_tier": anth_by_kd,
            "by_vendor_agreement": anth_by_vendor,
            "by_backbone_bdt": anth_by_backbone,
            "by_seq_design_method": anth_by_seq_method,
            "by_opt_rounds": anth_by_opt_rounds,
            "by_opt_strategy": anth_by_opt_strat,
            "by_final_seq_step": anth_by_final_step,
            "by_target": anth_by_target,
            "correlations": correlations,
        },
        "proteinbase": {
            "llm_by_agent": pb_llm_by_agent,
            "llm_by_binding": pb_llm_by_binding,
            "human_bdt_by_method": pb_human_by_method,
            "human_bdt_by_binding": pb_human_by_binding,
            "untagged_by_binding": pb_untagged_by_binding,
            "by_length": pb_by_len,
        },
    }
    (work_dir / "wetlab_llm_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Build readable report
    lines: List[str] = []
    lines.append("=" * 118)
    lines.append(f"PROTEINLENS v4.4 — WET-LAB LLM-ORCHESTRATED & PROTEINBASE BENCHMARK ({summary['created_utc']})")
    lines.append(f"Scored N = {len(rows):,} sequences (5-Way SOTA: 20% ESM2-3B Fr + 25% ESM2-3B LoRA4 + 15% ProGen3-3B + 20% ESMC Fr + 20% ESMC LoRA8)")
    lines.append("=" * 118)
    lines.append("\n0. FROZEN NATURAL CONTROL FPR CHECK (at frozen v4.4 OOF thresholds):")
    for vname, fc in nat_fpr_check.items():
        lines.append(
            f"  {vname:14s} (N={fc['n_nat']:4d}): "
            f"@0.1%(+2.82)={100*fc['v44_q999']:5.2f}%  "
            f"@0.5%(+2.39)={100*fc['v44_q995']:5.2f}%  "
            f"@1.0%(+2.12)={100*fc['v44_q99']:5.2f}%  "
            f"@2.0%(+1.82)={100*fc['v44_q98']:5.2f}%"
        )

    lines += fmt_table("1. TOP-LEVEL COHORTS (LLM-ORCHESTRATED vs HUMAN BDT)", cohorts, show_arms=True)
    lines += fmt_table("2A. ANTHROPIC CLAUDE BINDERS — BY AGENT MODEL", anth_by_agent)
    lines += fmt_table("2B. ANTHROPIC CLAUDE BINDERS — WET-LAB BINDERS vs NON-BINDERS", anth_by_binding)
    lines += fmt_table("2C. ANTHROPIC CLAUDE BINDERS — BY AFFINITY (Kd TIER)", anth_by_kd)
    lines += fmt_table("2D. ANTHROPIC CLAUDE BINDERS — BY VENDOR AGREEMENT", anth_by_vendor)
    lines += fmt_table("2E. ANTHROPIC CLAUDE BINDERS — BY BACKBONE BDT", anth_by_backbone)
    lines += fmt_table("2F. ANTHROPIC CLAUDE BINDERS — BY SEQUENCE-WRITING BDT", anth_by_seq_method, show_arms=True)
    lines += fmt_table("2G. ANTHROPIC CLAUDE BINDERS — BY LLM OPTIMIZATION ROUNDS", anth_by_opt_rounds)
    lines += fmt_table("2H. ANTHROPIC CLAUDE BINDERS — BY OPTIMIZATION STRATEGY", anth_by_opt_strat)
    lines += fmt_table("2I. ANTHROPIC CLAUDE BINDERS — BY FINAL SEQUENCE STEP", anth_by_final_step)
    lines += fmt_table("2J. ANTHROPIC CLAUDE BINDERS — BY TARGET", anth_by_target)
    lines.append("\n2K. ANTHROPIC CORRELATIONS WITH SOTA_5WAY_Z:")
    for ck, cv in correlations.items():
        lines.append(f"  {ck:40s}: r={cv['pearson']} (n={cv['n']})")

    lines += fmt_table("3A. PROTEINBASE LLM-AGENT COHORT — BY AGENT", pb_llm_by_agent)
    lines += fmt_table("3B. PROTEINBASE LLM-AGENT COHORT — BY WET-LAB BINDING", pb_llm_by_binding)
    lines += fmt_table("4A. PROTEINBASE HUMAN-RUN BDTs — BY METHOD (N >= 10)", pb_human_by_method)
    lines += fmt_table("4B. PROTEINBASE HUMAN-RUN BDTs & UNTAGGED — BY WET-LAB BINDING", {**pb_human_by_binding, **pb_untagged_by_binding})
    lines += fmt_table("4C. PROTEINBASE — BY LENGTH BUCKET", pb_by_len)

    report_txt = "\n".join(lines) + "\n"
    (work_dir / "wetlab_llm_report.txt").write_text(report_txt, encoding="utf-8")
    print(report_txt)
    print(f"[eval-wetlab] saved scores -> {scores_tsv}")
    print(f"[eval-wetlab] saved report -> {work_dir / 'wetlab_llm_report.txt'}")


if __name__ == "__main__":
    main()
