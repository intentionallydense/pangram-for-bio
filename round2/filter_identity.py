#!/usr/bin/env python3
"""Drop near-natural synthetic sequences and emit a filtered copy of a sequence
directory *plus* ESM-2 embedding caches subset from the originals (no GPU needed).

Motivation
----------
Homolog-prompted cells (poet2_homolog, dayhoff_3b_homolog, protmamba_qlfix) and,
to a lesser degree, dplm2_650m_uncond generate sequences with high identity to
real proteins (see identity_filter_report.txt). The inverse-folding cells already
reject recovery >= 0.90 at generation time; this applies the analogous cut on
`near_nat_id` (MMseqs best identity to any natural over >=80% length) post hoc so
the detector trains/tests on de-novo-passing positives only.

It matches esm2_probe.py's load pipeline exactly (parse_fasta -> is_valid_synthetic_seq
-> preprocess_seq(force_m_start=False)) so the subset .npz caches hash-match and the
probe gets a cache hit on CPU. Originals are never modified.

Usage
-----
    .venv/bin/python round2/filter_identity.py \
        --syn-dir sequences_wave4 \
        --flagged sequences_wave4/identity_filter_report.txt.flagged.tsv \
        --out-dir sequences_wave4_filtered \
        --max-near-nat-id 0.90
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import is_valid_synthetic_seq, parse_fasta  # noqa: E402
from esm2_probe import preprocess_seq  # noqa: E402


def first_token(header: str) -> str:
    return header.split()[0] if header else header


def load_removal_map(flagged_tsv: Path, threshold: float) -> dict[str, set[str]]:
    """model -> set of synthetic-sequence ids (first header token) with near_nat_id >= threshold."""
    removal: dict[str, set[str]] = {}
    with open(flagged_tsv, newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if float(row["near_nat_id"]) >= threshold:
                removal.setdefault(row["model"], set()).add(first_token(row["synthetic_header"]))
    return removal


def seq_hash(seqs: list[str]) -> str:
    return hashlib.sha256("\n".join(seqs).encode("utf-8")).hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--syn-dir", required=True)
    ap.add_argument("--flagged", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-near-nat-id", type=float, default=0.90)
    ap.add_argument("--model-name", default="esm2_t33_650M_UR50D")
    ap.add_argument("--m-tag", default="raw", choices=["raw", "mstart"])
    ap.add_argument("--trim-nterm", type=int, default=10)
    ap.add_argument("--trim-cterm", type=int, default=5)
    args = ap.parse_args()

    syn_dir = Path(args.syn_dir)
    out_dir = Path(args.out_dir)
    out_cache = out_dir / ".emb_cache"
    out_cache.mkdir(parents=True, exist_ok=True)
    src_cache = syn_dir / ".emb_cache"
    force_m_start = args.m_tag == "mstart"

    removal = load_removal_map(Path(args.flagged), args.max_near_nat_id)
    print(f"Filtering {syn_dir} -> {out_dir} at near_nat_id >= {args.max_near_nat_id}\n")
    print(f"{'cell':24s} {'kept':>5} {'dropped':>7}  cache")

    for f in sorted(syn_dir.glob("*.fasta")):
        cell = f.stem
        recs = parse_fasta(f)
        valid_records = [(h, s) for h, s in recs if is_valid_synthetic_seq(s)]
        remove_ids = removal.get(cell, set())

        keep_rows = [i for i, (h, _) in enumerate(valid_records) if first_token(h) not in remove_ids]
        kept = [valid_records[i] for i in keep_rows]
        dropped = len(valid_records) - len(kept)

        # Write filtered FASTA verbatim (headers already carry provenance + len=).
        with open(out_dir / f.name, "w", encoding="utf-8") as out:
            for h, s in kept:
                out.write(f">{h}\n{s}\n")

        # Subset the embedding cache if present, recomputing the hash the probe checks.
        cache_note = "no src cache"
        src_npz = src_cache / f"{cell}_{args.model_name}_{args.m_tag}.npz"
        if src_npz.exists():
            d = np.load(src_npz)
            if d["embs_full"].shape[0] != len(valid_records):
                raise SystemExit(
                    f"[FATAL] {cell}: cache rows {d['embs_full'].shape[0]} != valid recs "
                    f"{len(valid_records)} — cache is stale, re-embed before filtering."
                )
            idx = np.array(keep_rows, dtype=int)
            kept_seqs_pp = [preprocess_seq(s, force_m_start=force_m_start) for _, s in kept]
            np.savez_compressed(
                out_cache / src_npz.name,
                embs_full=d["embs_full"][idx],
                embs_trimmed=d["embs_trimmed"][idx],
                seq_hash=seq_hash(kept_seqs_pp),
                trim_nterm=args.trim_nterm,
                trim_cterm=args.trim_cterm,
            )
            cache_note = f"cache {len(idx)} rows"
        print(f"{cell:24s} {len(kept):>5} {dropped:>7}  {cache_note}")

    # Natural cache(s) are unchanged — copy so the probe hits them in the filtered dir.
    for nat_npz in src_cache.glob("Natural_*.npz"):
        shutil.copy2(nat_npz, out_cache / nat_npz.name)
        print(f"copied natural cache: {nat_npz.name}")

    print(f"\nDone. Filtered sequences + caches in {out_dir}")


if __name__ == "__main__":
    main()
