#!/usr/bin/env python3
"""Max-identity-to-natural filter for synthetic protein sequences (de-novo labelling guard).

Purpose
-------
For the de-novo detection task we do NOT want synthetic sequences that are really a
natural protein with a handful of substitutions (even if technically model-generated):
they are effectively mislabelled, they poison classifier specificity, and if a near
twin sits in the natural negative pool they leak across the decision boundary.

This script searches every synthetic sequence (MMseqs2 easy-search) against a natural
reference DB and, per sequence, reports the best near-full-length identity to any
natural protein. It flags anything whose identity exceeds a ceiling.

Metrics (per synthetic query, best hit):
  near_nat_id   = max fident over hits with query-coverage >= --min-cov   (lead metric:
                  "this synthetic is ~the same protein as a real one over its whole length")
  global_id     = max over all hits of (fident * qcov)                    (coverage-weighted
                  lower bound on the identical fraction of the query; needs no cov threshold)

Both ignore self-trivial issues because the reference is natural-only.

Usage
-----
  nix-shell -p mmseqs2 --run \
    'python3 -I identity_filter.py \
        --synthetic-dir ../sequences_round2 \
        --natural-ref .natural_build/sprot_nonviral_50_500.fasta \
        --out ../sequences_round2/identity_filter_report.txt'

Outputs
-------
  <out>                        human-readable report (per-model counts over ceilings)
  <out>.flagged.tsv            every synthetic seq with near_nat_id >= lowest ceiling,
                               with its best natural hit (model, header, target, id, qcov)
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def parse_fasta(path: Path) -> List[Tuple[str, str]]:
    records: List[Tuple[str, str]] = []
    header: Optional[str] = None
    chunks: List[str] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(chunks)))
                header = line[1:].strip()
                chunks = []
            else:
                chunks.append(line)
    if header is not None:
        records.append((header, "".join(chunks)))
    return records


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic-dir", default="../sequences_round2")
    ap.add_argument("--natural-ref", required=True,
                    help="FASTA of natural proteins to search against (e.g. Swiss-Prot).")
    ap.add_argument("--mmseqs", default=shutil.which("mmseqs") or "mmseqs")
    ap.add_argument("--out", default=None)
    ap.add_argument("--min-cov", type=float, default=0.80,
                    help="Query-coverage floor for the lead near_nat_id metric.")
    ap.add_argument("--ceilings", default="0.95,0.90,0.80,0.70,0.50",
                    help="Comma-separated identity ceilings to tabulate.")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--sensitivity", type=float, default=6.0)
    ap.add_argument("--keep-tmp", action="store_true")
    args = ap.parse_args()

    syn_dir = Path(args.synthetic_dir)
    ref = Path(args.natural_ref)
    ceilings = sorted((float(x) for x in args.ceilings.split(",")), reverse=True)
    out_path = Path(args.out) if args.out else syn_dir / "identity_filter_report.txt"

    fasta_files = sorted(syn_dir.glob("*.fasta"))
    if not fasta_files:
        sys.exit(f"No .fasta files in {syn_dir}")

    # Build one query FASTA with globally-unique ids q{n}; remember (model, header, length)
    qmeta: Dict[str, Tuple[str, str, int]] = {}
    tmp_root = Path(tempfile.mkdtemp(prefix="idfilter_"))
    query_fa = tmp_root / "queries.fasta"
    n = 0
    per_model_total: Dict[str, int] = defaultdict(int)
    with open(query_fa, "w", encoding="utf-8") as out:
        for f in fasta_files:
            model = f.stem
            for hdr, seq in parse_fasta(f):
                qid = f"q{n}"
                qmeta[qid] = (model, hdr, len(seq))
                per_model_total[model] += 1
                out.write(f">{qid}\n{seq}\n")
                n += 1
    print(f"Prepared {n} synthetic queries from {len(fasta_files)} models.")

    # MMseqs easy-search: keep hits covering >=50% of the query (cov-mode 2), id >= lowest ceiling.
    hits_tsv = tmp_root / "hits.tsv"
    scratch = tmp_root / "scratch"
    min_id_prefilter = max(0.3, min(ceilings) - 0.1)
    cmd = [
        args.mmseqs, "easy-search",
        str(query_fa), str(ref), str(hits_tsv), str(scratch),
        "--min-seq-id", f"{min_id_prefilter:.2f}",
        "-c", "0.5", "--cov-mode", "2",
        "-s", f"{args.sensitivity}",
        "-e", "1e-3",
        "--max-seqs", "300",
        "--threads", str(args.threads),
        "--format-output", "query,target,fident,qcov,tcov,alnlen,evalue",
        "-v", "1",
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    # Reduce to best metrics per query
    near_nat_id: Dict[str, float] = defaultdict(float)
    near_nat_hit: Dict[str, Tuple[str, float, float]] = {}
    global_id: Dict[str, float] = defaultdict(float)
    if hits_tsv.exists():
        with open(hits_tsv, encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 5:
                    continue
                q, tgt = parts[0], parts[1]
                fident, qcov, tcov = float(parts[2]), float(parts[3]), float(parts[4])
                g = fident * qcov
                if g > global_id[q]:
                    global_id[q] = g
                if qcov >= args.min_cov and fident > near_nat_id[q]:
                    near_nat_id[q] = fident
                    near_nat_hit[q] = (tgt, fident, qcov)

    # Tabulate
    models = sorted(per_model_total)
    lines: List[str] = []
    p = lines.append
    p("=" * 96)
    p("MAX-IDENTITY-TO-NATURAL FILTER  (de-novo labelling guard)")
    p("=" * 96)
    p(f"Natural reference : {ref.name}  ({sum(1 for _ in open(ref) if _.startswith('>')):,} seqs)")
    p(f"Lead metric       : near_nat_id = best % identity to a natural protein over >= {args.min_cov:.0%} of the synthetic length")
    p(f"Aux metric        : global_id   = best (identity x query-coverage), coverage-weighted")
    p(f"MMseqs            : easy-search -s {args.sensitivity}, prefilter min-seq-id {min_id_prefilter:.2f}, cov-mode 2 -c 0.5")
    p("")
    header = f"{'Model':<15} {'N':>5} | " + " | ".join(f">={c:.2f}" for c in ceilings) + "   (near_nat_id)"
    p(header)
    p("-" * len(header))
    flagged_rows: List[str] = []
    lowest = min(ceilings)
    for model in models:
        qids = [q for q, (m, _, _) in qmeta.items() if m == model]
        counts = []
        for c in ceilings:
            counts.append(sum(1 for q in qids if near_nat_id.get(q, 0.0) >= c))
        cells = " | ".join(f"{cnt:>5}" for cnt in counts)
        p(f"{model:<15} {per_model_total[model]:>5} | {cells}")
        for q in qids:
            v = near_nat_id.get(q, 0.0)
            if v >= lowest:
                m, hdr, L = qmeta[q]
                tgt, fid, qc = near_nat_hit.get(q, ("-", v, 0.0))
                flagged_rows.append(f"{m}\t{L}\t{v:.3f}\t{qc:.2f}\t{tgt}\t{hdr}")

    # Distribution summary (global_id) per model
    p("")
    p("Distribution of near_nat_id per model (percentiles):")
    p(f"{'Model':<15} {'median':>8} {'p90':>8} {'p99':>8} {'max':>8}")
    for model in models:
        qids = [q for q, (m, _, _) in qmeta.items() if m == model]
        vals = sorted(near_nat_id.get(q, 0.0) for q in qids)
        if not vals:
            continue
        def pct(fr: float) -> float:
            return vals[min(len(vals) - 1, int(fr * len(vals)))]
        p(f"{model:<15} {pct(0.5):>8.3f} {pct(0.9):>8.3f} {pct(0.99):>8.3f} {vals[-1]:>8.3f}")

    p("")
    p(f"Flagged (near_nat_id >= {lowest:.2f}): {len(flagged_rows)} sequences -> see {out_path.name}.flagged.tsv")

    report = "\n".join(lines) + "\n"
    print("\n" + report)
    out_path.write_text(report, encoding="utf-8")
    flagged_path = Path(str(out_path) + ".flagged.tsv")
    with open(flagged_path, "w", encoding="utf-8") as fh:
        fh.write("model\tlength\tnear_nat_id\tqcov\tbest_natural_target\tsynthetic_header\n")
        for row in sorted(flagged_rows, key=lambda r: -float(r.split('\t')[2])):
            fh.write(row + "\n")
    print(f"Report  -> {out_path}")
    print(f"Flagged -> {flagged_path}")

    if not args.keep_tmp:
        shutil.rmtree(tmp_root, ignore_errors=True)
    else:
        print(f"Tmp kept at {tmp_root}")


if __name__ == "__main__":
    main()
