#!/usr/bin/env python3
"""Audit Emma's matched-target dataset on origin/synthetic-natural/which-plm/matched-dataset.

Reads the CSV directly from git without touching the working tree, inspects per-PLM
sequence quality, artifacts (mode collapse, homopolymers, length, prefix leakage,
duplicates, ESMFold/TM-score quality subsets), and checks exact overlap against v4.4.
"""

from __future__ import annotations

import csv
import io
import json
import math
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
BRANCH = "origin/synthetic-natural/which-plm/matched-dataset"
CSV_PATH = "models/protein-origin-cascade-existing-data/dataset_refinement_20261206/matched_dataset_enriched.csv"
OOF_PATH = "models/protein-origin-cascade-existing-data/evaluation/oof_predictions.csv"
V4_TSV = REPO_ROOT / "round2/v4_split/v4_sequences.tsv"
OUT_JSON = REPO_ROOT / "report/data/emma_dataset_audit.json"
OUT_TXT = REPO_ROOT / "report/data/emma_dataset_audit.txt"

AA20 = set("ACDEFGHIKLMNPQRSTVWY")


def seq_entropy(seq: str) -> float:
    if not seq:
        return 0.0
    n = len(seq)
    counts = Counter(seq)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def max_homopolymer(seq: str) -> int:
    if not seq:
        return 0
    best = cur = 1
    for i in range(1, len(seq)):
        if seq[i] == seq[i - 1]:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 1
    return best


def max_aa_frac(seq: str) -> tuple[float, str]:
    if not seq:
        return 0.0, ""
    aa, c = Counter(seq).most_common(1)[0]
    return c / len(seq), aa


def git_show(path: str) -> str:
    return subprocess.check_output(
        ["git", "show", f"{BRANCH}:{path}"],
        cwd=REPO_ROOT,
        text=True,
    )


def load_v4_exact_seqs() -> tuple[set[str], set[str]]:
    seqs = set()
    accs = set()
    if not V4_TSV.exists():
        return seqs, accs
    with V4_TSV.open() as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            s = row.get("seq", "").strip().upper()
            if s:
                seqs.add(s)
            sid = row.get("seq_id", "")
            for tok in sid.replace("|", "_").split("_"):
                if len(tok) in (6, 10) and tok.isalnum():
                    accs.add(tok)
    return seqs, accs


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    raw = git_show(CSV_PATH)
    rows = list(csv.DictReader(io.StringIO(raw)))

    v4_seqs, v4_accs = load_v4_exact_seqs()

    by_model: dict[str, list[dict[str, str]]] = defaultdict(list)
    nat_by_target: dict[str, str] = {}
    for r in rows:
        by_model[r["model"]].append(r)
        if r["origin"] == "natural":
            nat_by_target[r["target_id"]] = r["sequence"].strip().upper()

    summary: dict[str, object] = {
        "n_rows": len(rows),
        "n_models": len(by_model),
        "models": {},
    }

    lines = [
        f"EMMA MATCHED DATASET AUDIT ({len(rows)} rows, {len(by_model)} classes)",
        "=" * 100,
    ]

    # Global natural target stats
    nat_rows = by_model["natural"]
    nat_accs = {r["target_accession"] for r in nat_rows}
    nat_seqs = {r["sequence"].strip().upper() for r in nat_rows}
    nat_exact_v4 = sum(1 for s in nat_seqs if s in v4_seqs)
    nat_acc_v4 = sum(1 for a in nat_accs if a in v4_accs)
    nat_orgs = Counter(r["organism"] for r in nat_rows).most_common(8)
    nat_clusters = len({r["homology_cluster_id"] for r in nat_rows})
    summary["natural_targets"] = {
        "n": len(nat_rows),
        "n_unique_seqs": len(nat_seqs),
        "n_homology_clusters": nat_clusters,
        "exact_seq_overlap_with_v44": nat_exact_v4,
        "accession_overlap_with_v44": nat_acc_v4,
        "top_organisms": nat_orgs,
    }
    lines.append(
        f"Natural targets: {len(nat_rows)} rows, {len(nat_seqs)} unique seqs, "
        f"{nat_clusters} homology clusters, exact seq overlap w/ v4.4={nat_exact_v4}, "
        f"acc overlap w/ v4.4={nat_acc_v4}"
    )
    lines.append(f"Top target organisms: {nat_orgs[:5]}")
    lines.append("-" * 100)
    lines.append(
        f"{'Model':<26} {'N':>5} {'Uniq':>5} {'LenMed':>6} {'LenMatch':>8} {'PrefMed':>7} "
        f"{'EntMed':>6} {'MaxAA>30%':>9} {'HPoly>=8':>8} {'pLDDT':>6} {'TM':>6} {'Qual%':>6} {'v4Exact':>7} {'NonCan':>6}"
    )

    for model in sorted(by_model.keys()):
        mrows = by_model[model]
        seqs = [r["sequence"].strip().upper() for r in mrows]
        lens = [len(s) for s in seqs]
        ents = [seq_entropy(s) for s in seqs]
        hpolys = [max_homopolymer(s) for s in seqs]
        max_aas = [max_aa_frac(s)[0] for s in seqs]
        non_can = sum(1 for s in seqs if any(c not in AA20 for c in s))
        len_match = sum(1 for r in mrows if r.get("output_matches_target_length") == "True")
        pref_lens = [int(float(r["prefix_length"])) for r in mrows if r.get("prefix_length")]
        plddts = [float(r["esmfold_mean_plddt"]) for r in mrows if r.get("esmfold_mean_plddt")]
        tms = [float(r["tm_score_target_normalized"]) for r in mrows if r.get("tm_score_target_normalized")]
        qual_pass = sum(1 for r in mrows if r.get("quality_subset_pass") == "True")
        v4_exact = sum(1 for s in seqs if s in v4_seqs)
        # Check exact prefix match with natural target (first 20 aa) and exact identity to target
        exact_wt = 0
        same_first20 = 0
        starts_with_M = sum(1 for s in seqs if s.startswith("M"))
        cond_protos = Counter(r.get("conditioning_protocol", "") for r in mrows).most_common(2)
        gen_classes = Counter(r.get("generation_class", "") for r in mrows).most_common(2)
        samplings = Counter(r.get("sampling", "") for r in mrows).most_common(2)

        for r, s in zip(mrows, seqs):
            nat_s = nat_by_target.get(r["target_id"], "")
            if nat_s:
                if s == nat_s:
                    exact_wt += 1
                if len(s) >= 20 and len(nat_s) >= 20 and s[:20] == nat_s[:20]:
                    same_first20 += 1

        # Top amino acids across all residues in this model
        aa_counts = Counter("".join(seqs))
        tot_aa = sum(aa_counts.values()) or 1
        top3_aa = [(a, round(c / tot_aa, 3)) for a, c in aa_counts.most_common(3)]

        # Sequence identity to target (when same length)
        same_len_ids = []
        for r, s in zip(mrows, seqs):
            nat_s = nat_by_target.get(r["target_id"], "")
            if nat_s and len(s) == len(nat_s):
                same_len_ids.append(sum(a == b for a, b in zip(s, nat_s)) / len(s))

        mstat = {
            "n": len(mrows),
            "n_unique": len(set(seqs)),
            "len_min": int(min(lens)),
            "len_med": float(np.median(lens)),
            "len_max": int(max(lens)),
            "len_match_frac": round(len_match / len(mrows), 4),
            "prefix_len_med": float(np.median(pref_lens)) if pref_lens else 0.0,
            "starts_with_M_frac": round(starts_with_M / len(mrows), 4),
            "same_first20_as_target_frac": round(same_first20 / len(mrows), 4),
            "exact_wt_copy": exact_wt,
            "same_len_wt_id_med": round(float(np.median(same_len_ids)), 4) if same_len_ids else None,
            "entropy_med": round(float(np.median(ents)), 3),
            "entropy_p10": round(float(np.percentile(ents, 10)), 3),
            "max_aa_gt30_frac": round(sum(x > 0.30 for x in max_aas) / len(mrows), 4),
            "max_aa_gt50_frac": round(sum(x > 0.50 for x in max_aas) / len(mrows), 4),
            "hpoly_ge8_frac": round(sum(x >= 8 for x in hpolys) / len(mrows), 4),
            "hpoly_max": int(max(hpolys)),
            "non_canonical_seqs": non_can,
            "esmfold_plddt_med": round(float(np.median(plddts)), 2) if plddts else None,
            "tm_med": round(float(np.median(tms)), 3) if tms else None,
            "quality_subset_pass_frac": round(qual_pass / len(mrows), 4),
            "v44_exact_seq_overlap": v4_exact,
            "top3_aa": top3_aa,
            "conditioning_protocol": cond_protos,
            "generation_class": gen_classes,
            "sampling": samplings,
        }
        summary["models"][model] = mstat

        plddt_str = f"{mstat['esmfold_plddt_med']:.1f}" if mstat["esmfold_plddt_med"] is not None else "  -  "
        tm_str = f"{mstat['tm_med']:.3f}" if mstat["tm_med"] is not None else "  -  "
        lines.append(
            f"{model:<26} {len(mrows):>5} {len(set(seqs)):>5} {mstat['len_med']:>6.0f} "
            f"{mstat['len_match_frac']*100:>7.1f}% {mstat['prefix_len_med']:>7.0f} "
            f"{mstat['entropy_med']:>6.2f} {mstat['max_aa_gt30_frac']*100:>8.1f}% "
            f"{mstat['hpoly_ge8_frac']*100:>7.1f}% {plddt_str:>6} {tm_str:>6} "
            f"{mstat['quality_subset_pass_frac']*100:>5.1f}% {v4_exact:>7} {non_can:>6}"
        )

    lines.append("-" * 100)
    lines.append("POTENTIAL CONFOUNDERS / ANOMALIES:")
    for model, mstat in summary["models"].items():
        flags = []
        if mstat["starts_with_M_frac"] in (0.0, 1.0) or abs(mstat["starts_with_M_frac"] - summary["models"]["natural"]["starts_with_M_frac"]) > 0.25:
            flags.append(f"starts_M={mstat['starts_with_M_frac']:.2f} (nat={summary['models']['natural']['starts_with_M_frac']:.2f})")
        if mstat["same_first20_as_target_frac"] > 0.05 and model != "natural":
            flags.append(f"same_first20={mstat['same_first20_as_target_frac']:.2f}")
        if mstat["max_aa_gt30_frac"] > 0.10:
            flags.append(f"maxAA>30%={mstat['max_aa_gt30_frac']:.2f} topAA={mstat['top3_aa']}")
        if mstat["hpoly_ge8_frac"] > 0.10:
            flags.append(f"hpoly>=8={mstat['hpoly_ge8_frac']:.2f} (max={mstat['hpoly_max']})")
        if mstat["entropy_med"] < 3.5:
            flags.append(f"low_entropy_med={mstat['entropy_med']}")
        if mstat["len_match_frac"] < 0.90:
            flags.append(f"len_match={mstat['len_match_frac']:.2f} (len_med={mstat['len_med']:.0f})")
        if mstat["quality_subset_pass_frac"] < 0.30 and model != "natural":
            flags.append(f"low_qual_pass={mstat['quality_subset_pass_frac']:.2f}")
        if mstat["same_len_wt_id_med"] is not None and model != "natural":
            flags.append(f"wt_id_med={mstat['same_len_wt_id_med']:.3f}")
        if flags:
            lines.append(f"  {model:<26}: " + "; ".join(flags))

    # Also check quality-subset evaluation metrics on Emma's branch if present
    try:
        qual_metrics = json.loads(
            git_show("models/protein-origin-cascade-existing-data/dataset_refinement_20261206/evaluation/quality_subset/homology_cluster_heldout/metrics.json")
        )
        summary["quality_subset_eval"] = {
            "n_rows": qual_metrics.get("n_rows"),
            "stage1_bal_acc": qual_metrics.get("stage1_natural_vs_ai", {}).get("balanced_accuracy"),
            "stage2_bal_acc": qual_metrics.get("stage2_plm_given_true_ai", {}).get("balanced_accuracy"),
            "cascade_bal_acc": qual_metrics.get("full_cascade", {}).get("balanced_accuracy"),
        }
        lines.append("-" * 100)
        lines.append(f"Quality-subset eval found in git: {summary['quality_subset_eval']}")
    except Exception:
        pass

    # Compute ROC/FPR stats from Emma's OOF predictions if probability columns exist
    try:
        oof_raw = git_show(OOF_PATH)
        oof_rows = list(csv.DictReader(io.StringIO(oof_raw)))
        summary["oof_columns"] = list(oof_rows[0].keys()) if oof_rows else []
        lines.append(f"Emma OOF columns ({len(oof_rows)} rows): {summary['oof_columns']}")
    except Exception as e:
        lines.append(f"Could not read Emma OOF: {e}")

    report_str = "\n".join(lines) + "\n"
    OUT_TXT.write_text(report_str)
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")
    print(report_str)


if __name__ == "__main__":
    main()
