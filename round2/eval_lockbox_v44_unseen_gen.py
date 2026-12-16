#!/usr/bin/env python3
"""Pre-registered dual-view SOTA 5-Way evaluator for Option-1 Unseen-Generator Lockbox.

Reuses the verified precomputed 3,000 `nat_inrange_50_500.fasta` 5-fold SOTA scores
(`nat_inrange_sota_5fold.npz`) and scores ALL generated non-viral unseen-generator sequences
(`generated_raw_nonviral/*.fasta`) in a single fast GPU pass (~5 min on 1x H100) across:
  - `esm2_3b_fr`, `esm2_3b_lora4`, `esmc_600m_fr`, `esmc_600m_lora8`, `progen3_3b_fr`
  - Frozen `sota_5way` (20/25/15/20/20) & frozen `v4.4` OOF balanced `q99 = +2.116277`

Reports BOTH evaluation views side-by-side for every unseen generator (eliminating hidden
survivorship bias):
  1. `RAW_NONVIRAL` (all valid non-viral generated sequences; zero <25%-ID survivorship bias)
  2. `CLEAN_LT25`   (strictly <25%-ID to all 107,331 v4.4 sequences; zero remote-homolog overlap)
  3. Exact survivorship delta (`CLEAN - RAW`) + Swiss-Prot-only sensitivity check
"""
from __future__ import annotations

import argparse
import collections
import json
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

ARM_TO_SPEC_KEY = {
    "progen3_3b_fr": "progen3_3b_fr_z",
    "esmc_600m_fr": "esmc_600m_fr_z",
    "esmc_600m_lora8": "esmc_600m_lora8_z",
    "esm2_3b_fr": "esm2_3b_fr_z",
    "esm2_3b_lora4": "esm2_3b_lora4_z",
    "sota_5way": "sota_5way_z",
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


def assemble_syn_manifest(unseen_dir: Path, spec: Dict[str, Any]) -> List[Dict[str, Any]]:
    raw_nv_dir = unseen_dir / "generated_raw_nonviral"
    rows: List[Dict[str, Any]] = []
    seen_ids = set()
    for cell_entry in spec["unseen_generators"]:
        cell = cell_entry["cell"]
        fa = raw_nv_dir / f"{cell}.fasta"
        if not fa.is_file():
            continue
        for idx, (hdr, seq) in enumerate(ev.parse_fasta_full(fa)):
            tok0 = hdr.split()[0]
            sid = f"unseen__{cell}__{tok0}"
            if sid in seen_ids:
                sid = f"{sid}_{idx}"
            seen_ids.add(sid)
            kv = {}
            for tok in hdr.split()[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    kv[k] = v
            rows.append({
                "seq_id": sid,
                "cell": cell,
                "paradigm": cell_entry["paradigm"],
                "seq_len": len(seq),
                "seq": seq,
                "v44_lt25": kv.get("v44_lt25", "1") == "1",
                "v44_hit": kv.get("v44_hit", "none"),
            })
    return rows


def score_syn_sota(
    syn_rows: Sequence[Dict[str, Any]],
    releases_dir: Path,
    cache_dir: Path,
    device: str,
    report_only: bool = False,
) -> Dict[str, np.ndarray]:
    records = [(r["seq_id"], r["seq"]) for r in syn_rows]
    expected_msha = ev._manifest_sha256(records)
    arm_z: Dict[str, np.ndarray] = {}

    def _validate_cache(d: Dict[str, np.ndarray], keys: Sequence[str], path: Path) -> None:
        cached_sha = str(d["manifest_sha256"].item()) if "manifest_sha256" in d else ""
        if cached_sha != expected_msha:
            raise RuntimeError(f"Cache manifest_sha256 mismatch in {path}: {cached_sha} != {expected_msha}")
        for k in keys:
            if d[k].shape != (5, len(records)):
                raise RuntimeError(f"Cache shape mismatch for {k} in {path}: {d[k].shape} != {(5, len(records))}")

    for btag, rdir, sname, cname, lrank, lstate, afr, alo, bs in [
        ("esm2_3b", releases_dir / "proteinlens-esm2-3b-v44", "infer_proteinlens_esm2_3b.py", "ProteinLensESM2_3B", 4, "bestep", "esm2_3b_fr", "esm2_3b_lora4", 16),
        ("esmc_600m", releases_dir / "proteinlens-esmc-600m-v44", "infer_proteinlens_esmc.py", "ProteinLensESMC", 8, "bestep", "esmc_600m_fr", "esmc_600m_lora8", 32),
    ]:
        cpath = cache_dir / f"{btag}_unseen_len512.npz"
        if report_only:
            d = dict(np.load(cpath, allow_pickle=False))
            _validate_cache(d, (f"{afr}_z", f"{alo}_z"), cpath)
        else:
            d = ev.score_esm_or_esmc_backbone(btag, rdir, sname, cname, lrank, lstate, afr, alo, records, 512, bs, device, cpath)
        arm_z[afr] = d[f"{afr}_z"]
        arm_z[alo] = d[f"{alo}_z"]

    p3_cache = cache_dir / "progen3_3b_unseen_len512.npz"
    if report_only:
        d_p3 = dict(np.load(p3_cache, allow_pickle=False))
        _validate_cache(d_p3, ("progen3_3b_fr_z",), p3_cache)
    else:
        d_p3 = ev.score_progen3_backbone(releases_dir / "proteinlens-progen3-3b-v44", records, 512, 16, device, p3_cache)
    arm_z["progen3_3b_fr"] = d_p3["progen3_3b_fr_z"]
    return combine_sota(arm_z)


def eval_view(
    nat_strata: Sequence[str],
    nat_z_5f: Dict[str, np.ndarray],
    syn_rows: Sequence[Dict[str, Any]],
    syn_z_5f: Dict[str, np.ndarray],
    spec: Dict[str, Any],
    only_lt25: bool,
    drop_dark_matter: bool = False,
) -> Dict[str, Any]:
    if drop_dark_matter:
        nat_mask = np.array([s != "DarkMatter_Metagenomic" for s in nat_strata], dtype=bool)
    else:
        nat_mask = np.ones(len(nat_strata), dtype=bool)
    nat_idx = np.where(nat_mask)[0]
    sub_strata = [nat_strata[i] for i in nat_idx]
    nat_w = ev.build_balanced_neg_weights(sub_strata)

    cells = sorted({r["cell"] for r in syn_rows})
    frozen_thrs = spec["frozen_v44_oof_thresholds"]

    out: Dict[str, Any] = {"n_nat": int(len(nat_idx)), "arms": {}}
    for arm in SOTA_ARMS:
        nz_5f = nat_z_5f[arm][:, nat_idx]
        nz_m = nz_5f.mean(axis=0)
        sz_5f = syn_z_5f[arm]
        sz_m = sz_5f.mean(axis=0)
        thr_q99 = float(frozen_thrs[ARM_TO_SPEC_KEY[arm]]["v44_oof_bal_q99"])

        per_cell = {}
        paucs, paucs_1f, tprs1, tprs_q99 = [], [], [], []
        for cell in cells:
            c_idx = np.array(
                [i for i, r in enumerate(syn_rows) if r["cell"] == cell and (not only_lt25 or r["v44_lt25"])],
                dtype=np.int64,
            )
            if len(c_idx) == 0:
                continue
            pa, t1, _ = ev.weighted_pauc_and_tpr(nz_m, nat_w, sz_m[c_idx])
            tq99 = float((sz_m[c_idx] >= thr_q99).mean())
            pa_f = [ev.weighted_pauc_and_tpr(nz_5f[fi], nat_w, sz_5f[fi, c_idx])[0] for fi in range(5)]
            per_cell[cell] = {
                "n": int(len(c_idx)),
                "pauc2_ens5": round(pa, 6),
                "tpr1_lockbox_ens5": round(t1, 6),
                "tpr_at_v44_q99_ens5": round(tq99, 6),
                "pauc2_1fold_mean": round(float(np.mean(pa_f)), 6),
                "pauc2_1fold_std": round(float(np.std(pa_f)), 6),
            }
            paucs.append(pa)
            paucs_1f.append(float(np.mean(pa_f)))
            tprs1.append(t1)
            tprs_q99.append(tq99)

        out["arms"][arm] = {
            "n_cells": len(per_cell),
            "macro_pauc2_ens5": round(float(np.mean(paucs)), 6) if paucs else None,
            "macro_pauc2_1fold_mean": round(float(np.mean(paucs_1f)), 6) if paucs_1f else None,
            "macro_tpr1_lockbox_ens5": round(float(np.mean(tprs1)), 6) if tprs1 else None,
            "macro_tpr_at_v44_q99_ens5": round(float(np.mean(tprs_q99)), 6) if tprs_q99 else None,
            "per_cell": per_cell,
        }
    return out


def format_report(summary: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("=" * 124)
    lines.append(f"PROTEINLENS v4.4 OPTION-1 UNSEEN-GENERATOR LOCKBOX REPORT ({summary['created_utc']})")
    lines.append(f"v4.4 split_sha256: {summary['v44_split_sha256']}  |  spec: {summary['spec_version']}")
    lines.append("=" * 124)

    def add_view(title: str, vw: Dict[str, Any]):
        lines.append(f"\n{title} (N_nat={vw['n_nat']:,}):")
        lines.append(f"  {'Arm':18s} | {'Macro pA2(5F)':>13s} | {'Macro pA2(1F)':>13s} | {'TPR@1%(LB)':>10s} | {'TPR@v44q99':>10s}")
        lines.append("  " + "-" * 76)
        for arm in SOTA_ARMS:
            m = vw["arms"][arm]
            if m["macro_pauc2_ens5"] is None:
                continue
            lines.append(
                f"  {arm:18s} | {m['macro_pauc2_ens5']:13.4f} | {m['macro_pauc2_1fold_mean']:13.4f} | "
                f"{100*m['macro_tpr1_lockbox_ens5']:9.2f}% | {100*m['macro_tpr_at_v44_q99_ens5']:9.2f}%"
            )
        cells = sorted(vw["arms"]["sota_5way"]["per_cell"].keys())
        lines.append("\n  Per-Generator Breakdown (5-Fold Ensemble pAUC@2% / TPR@1% Lockbox):")
        chdr = f"  {'Cell':20s} {'N':>4s} | " + " | ".join(f"{c:>13s}" for c in SOTA_ARMS)
        lines.append(chdr)
        lines.append("  " + "-" * (len(chdr) - 2))
        for cell in cells:
            n_c = vw["arms"]["sota_5way"]["per_cell"][cell]["n"]
            vals = []
            for a in SOTA_ARMS:
                cm = vw["arms"][a]["per_cell"][cell]
                vals.append(f"{cm['pauc2_ens5']:.4f}({100*cm['tpr1_lockbox_ens5']:4.1f}%)")
            lines.append(f"  {cell:20s} {n_c:4d} | " + " | ".join(f"{v:>13s}" for v in vals))

    add_view("1. VIEW A — RAW NON-VIRAL (ZERO <25%-ID SURVIVORSHIP BIAS, 3-STRATUM NATURALS)", summary["view_raw_nonviral"])
    add_view("2. VIEW B — STRICT <25%-ID CLEAN vs ALL 107,331 v4.4 SEQS (3-STRATUM NATURALS)", summary["view_clean_lt25"])
    add_view("3. VIEW A (SWISS-PROT-ONLY NATURALS, NO DARKMATTER)", summary["view_raw_sprot_only"])

    # Survivorship delta summary table
    lines.append("\n4. DIRECT SURVIVORSHIP BIAS CHECK (SOTA 5-WAY: CLEAN_LT25 minus RAW_NONVIRAL):")
    lines.append(f"  {'Cell':20s} | {'N_raw':>5s} -> {'N_cln':>5s} ({'Drop%':>6s}) | {'RAW pA2':>8s} | {'CLN pA2':>8s} | {'Delta':>8s} | {'RAW TPR99':>9s} | {'CLN TPR99':>9s}")
    lines.append("  " + "-" * 96)
    raw_pc = summary["view_raw_nonviral"]["arms"]["sota_5way"]["per_cell"]
    cln_pc = summary["view_clean_lt25"]["arms"]["sota_5way"]["per_cell"]
    for cell in sorted(raw_pc.keys()):
        rm = raw_pc[cell]
        cm = cln_pc.get(cell)
        if not cm:
            lines.append(f"  {cell:20s} | {rm['n']:5d} -> {0:5d} (100.0%) | {rm['pauc2_ens5']:8.4f} | {'N/A':>8s} | {'N/A':>8s} | {100*rm['tpr_at_v44_q99_ens5']:8.2f}% | {'N/A':>9s}")
            continue
        drop_pct = 100.0 * (1.0 - cm["n"] / max(1, rm["n"]))
        delta = cm["pauc2_ens5"] - rm["pauc2_ens5"]
        lines.append(
            f"  {cell:20s} | {rm['n']:5d} -> {cm['n']:5d} ({drop_pct:5.1f}%) | {rm['pauc2_ens5']:8.4f} | "
            f"{cm['pauc2_ens5']:8.4f} | {delta:+8.4f} | {100*rm['tpr_at_v44_q99_ens5']:8.2f}% | {100*cm['tpr_at_v44_q99_ens5']:8.2f}%"
        )

    return "\n".join(lines) + "\n"


def write_scores_tsv(path: Path, syn_rows: Sequence[Dict[str, Any]], syn_z_5f: Dict[str, np.ndarray]) -> None:
    cols = ["seq_id", "cell", "paradigm", "seq_len", "v44_lt25", "v44_hit"] + [f"{a}_z_ens5" for a in SOTA_ARMS] + [
        f"sota_5way_z_f{fi}" for fi in range(5)
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\t".join(cols) + "\n")
        for i, r in enumerate(syn_rows):
            vals = [r["seq_id"], r["cell"], r["paradigm"], str(r["seq_len"]), "1" if r["v44_lt25"] else "0", r["v44_hit"]]
            for a in SOTA_ARMS:
                vals.append(f"{float(syn_z_5f[a][:, i].mean()):.6f}")
            for fi in range(5):
                vals.append(f"{float(syn_z_5f['sota_5way'][fi, i]):.6f}")
            f.write("\t".join(vals) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--unseen-dir", type=Path, required=True)
    ap.add_argument("--releases-dir", type=Path, default=PROJECT_DIR / "releases")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    spec = json.loads((args.unseen_dir / "preregistered_spec.json").read_text())
    nat_npz_path = args.unseen_dir / "nat_inrange_sota_5fold.npz"
    if ev.sha256_file(nat_npz_path) != spec["input_sha256"]["nat_inrange_sota_5fold.npz"]:
        raise RuntimeError("SHA-256 mismatch on nat_inrange_sota_5fold.npz!")

    nat_d = dict(np.load(nat_npz_path, allow_pickle=False))
    nat_strata = [str(s) for s in nat_d["strata"].tolist()]
    nat_z_5f = combine_sota({
        "esm2_3b_fr": nat_d["esm2_3b_fr_z"],
        "esm2_3b_lora4": nat_d["esm2_3b_lora4_z"],
        "esmc_600m_fr": nat_d["esmc_600m_fr_z"],
        "esmc_600m_lora8": nat_d["esmc_600m_lora8_z"],
        "progen3_3b_fr": nat_d["progen3_3b_fr_z"],
    })
    print(f"[eval-unseen] Loaded verified precomputed nat_inrange scores (N={len(nat_strata):,})", flush=True)

    syn_rows = assemble_syn_manifest(args.unseen_dir, spec)
    if not syn_rows:
        raise RuntimeError("No unseen-generator FASTAs found in generated_raw_nonviral/!")
    print(f"[eval-unseen] Assembled {len(syn_rows):,} unseen-generator sequences across {len({r['cell'] for r in syn_rows})} cells", flush=True)

    cache_dir = args.unseen_dir / "scores_cache"
    syn_z_5f = score_syn_sota(syn_rows, args.releases_dir, cache_dir, args.device, args.report_only)
    write_scores_tsv(args.unseen_dir / "unseen_gen_scores.tsv", syn_rows, syn_z_5f)

    summary = {
        "spec_version": spec["spec_version"],
        "v44_split_sha256": spec["v44_split_sha256"],
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "view_raw_nonviral": eval_view(nat_strata, nat_z_5f, syn_rows, syn_z_5f, spec, only_lt25=False, drop_dark_matter=False),
        "view_clean_lt25": eval_view(nat_strata, nat_z_5f, syn_rows, syn_z_5f, spec, only_lt25=True, drop_dark_matter=False),
        "view_raw_sprot_only": eval_view(nat_strata, nat_z_5f, syn_rows, syn_z_5f, spec, only_lt25=False, drop_dark_matter=True),
    }

    (args.unseen_dir / "unseen_gen_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    report = format_report(summary)
    (args.unseen_dir / "unseen_gen_report.txt").write_text(report)
    print("\n" + report, flush=True)


if __name__ == "__main__":
    main()
