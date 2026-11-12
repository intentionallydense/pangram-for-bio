#!/usr/bin/env python3
"""Apply one sequence-based GFP similarity and chromophore screen.

Input: outputs/gfp_native_models/<Model>.fasta plus P42212.fasta.
Output: per-sequence scores, pass FASTA, model summary, and method note.
"""

import csv
from pathlib import Path

from Bio.Align import PairwiseAligner


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "outputs" / "gfp_native_models"
REFERENCE = DATA / "P42212.fasta"
MIN_IDENTITY = 0.25
MIN_REFERENCE_COVERAGE = 0.80
MIN_LENGTH = 180
MAX_LENGTH = 280
CHROMOPHORE_START = 64  # zero-based P42212 positions 65–67
VALID_MOTIFS = {"SYG", "TYG"}


def read_fasta(path: Path):
    header = None
    chunks = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(chunks).upper()
                header, chunks = line[1:], []
            else:
                chunks.append("".join(line.split()))
    if header is not None:
        yield header, "".join(chunks).upper()


def screen_one(aligner, reference, candidate):
    alignment = aligner.align(reference, candidate)[0]
    ref_idx, cand_idx = alignment.indices
    paired = [(int(r), int(c)) for r, c in zip(ref_idx, cand_idx) if r >= 0 and c >= 0]
    matches = sum(reference[r] == candidate[c] for r, c in paired)
    identity = matches / len(paired) if paired else 0.0
    ref_covered = len({r for r, _ in paired}) / len(reference)
    mapping = {r: c for r, c in paired}
    motif_positions = [mapping.get(i) for i in range(CHROMOPHORE_START, CHROMOPHORE_START + 3)]
    motif = ""
    motif_at_site = False
    if all(pos is not None for pos in motif_positions):
        motif = "".join(candidate[pos] for pos in motif_positions)
        motif_at_site = motif in VALID_MOTIFS and motif_positions == list(
            range(motif_positions[0], motif_positions[0] + 3)
        )

    reasons = []
    if not MIN_LENGTH <= len(candidate) <= MAX_LENGTH:
        reasons.append("length_outside_180_280")
    if identity < MIN_IDENTITY:
        reasons.append("identity_below_25pct")
    if ref_covered < MIN_REFERENCE_COVERAGE:
        reasons.append("reference_coverage_below_80pct")
    if not motif_at_site:
        reasons.append("SYG_or_TYG_missing_at_aligned_chromophore_site")

    return {
        "length": len(candidate),
        "identity_pct": round(identity * 100, 3),
        "reference_coverage_pct": round(ref_covered * 100, 3),
        "aligned_chromophore_triplet": motif,
        "chromophore_at_aligned_site": motif_at_site,
        "predicted_fold_similarity": "not_run",
        "screen_pass": not reasons,
        "failure_reason": ";".join(reasons),
    }


def main():
    reference_records = list(read_fasta(REFERENCE))
    if len(reference_records) != 1:
        raise ValueError(f"Expected one GFP reference in {REFERENCE}")
    reference = reference_records[0][1]

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -0.5

    fastas = sorted(p for p in DATA.glob("*.fasta") if p.name != REFERENCE.name)
    if not fastas:
        raise FileNotFoundError(f"No model FASTA files found in {DATA}")

    result_path = DATA / "shared_gfp_screen.csv"
    pass_path = DATA / "shared_gfp_screen_pass.fasta"
    summary_path = DATA / "shared_gfp_screen_summary.csv"
    summary = []
    total_passed = 0

    with result_path.open("w", newline="") as results, pass_path.open("w") as passed:
        fields = [
            "model", "sequence_id", "sequence", "length", "identity_pct",
            "reference_coverage_pct", "aligned_chromophore_triplet",
            "chromophore_at_aligned_site", "predicted_fold_similarity",
            "screen_pass", "failure_reason",
        ]
        writer = csv.DictWriter(results, fieldnames=fields)
        writer.writeheader()
        for fasta in fastas:
            model = fasta.stem
            seen = accepted = 0
            for header, sequence in read_fasta(fasta):
                seen += 1
                values = screen_one(aligner, reference, sequence)
                record = {
                    "model": model,
                    "sequence_id": header.split()[0],
                    "sequence": sequence,
                    **values,
                }
                writer.writerow(record)
                if values["screen_pass"]:
                    accepted += 1
                    passed.write(f">{model}|{header}\n{sequence}\n")
            total_passed += accepted
            summary.append({
                "model": model,
                "sequences_screened": seen,
                "sequences_passed": accepted,
                "pass_fraction": round(accepted / seen, 4) if seen else 0,
            })

    with summary_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "model", "sequences_screened", "sequences_passed", "pass_fraction"
        ])
        writer.writeheader()
        writer.writerows(summary)

    (DATA / "shared_gfp_screen_method.md").write_text(
        "# Shared GFP-like sequence screen\n\n"
        f"Reference: UniProt P42212 ({len(reference)} aa).\n\n"
        "A candidate passes when its global alignment has at least 25% identity, "
        "covers at least 80% of the reference, is 180–280 aa long, and has SYG or "
        "TYG at the candidate positions aligned to P42212 residues 65–67. The same "
        "cutoffs are applied to every model.\n\n"
        "Predicted fold similarity was not run: no ESMFold checkpoint was cached "
        "on the Runpod Pod. The passing set is therefore a sequence-and-motif "
        "screen, not a structural validation or evidence of fluorescence.\n"
    )
    print(f"screened_models={len(summary)} passed={total_passed}")


if __name__ == "__main__":
    main()
