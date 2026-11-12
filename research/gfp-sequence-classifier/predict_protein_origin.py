#!/usr/bin/env python3
"""Predict the generating model for protein sequences using the saved classifier."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import joblib


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "outputs" / "gfp_native_models" / "classifier" / "protein_language_source_classifier.joblib"
ALLOWED = set("ACDEFGHIKLMNPQRSTVWYBXZJUO")


def normalize(sequence: str) -> str:
    result = "".join(sequence.split()).upper()
    if not result:
        raise ValueError("Sequence is empty")
    invalid = sorted(set(result) - ALLOWED)
    if invalid:
        raise ValueError(f"Unsupported sequence characters: {''.join(invalid)}")
    return result


def read_fasta(path: Path):
    header = None
    chunks: list[str] = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield header, normalize("".join(chunks))
                header, chunks = line[1:], []
            else:
                chunks.append(line)
    if header is not None:
        yield header, normalize("".join(chunks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--sequence", help="One amino-acid sequence")
    source.add_argument("--fasta", type=Path, help="FASTA file to classify")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to the saved joblib model")
    parser.add_argument("--output", type=Path, help="CSV output path when using --fasta")
    parser.add_argument("--top", type=int, default=3, help="Number of ranked labels to include (default: 3)")
    args = parser.parse_args()
    if args.top < 1:
        parser.error("--top must be at least 1")
    if not args.model.exists():
        parser.error(f"Model artifact not found: {args.model}")

    model = joblib.load(args.model)
    classes = list(model.named_steps["classifier"].classes_)
    top_n = min(args.top, len(classes))

    if args.sequence is not None:
        sequences = [("sequence", normalize(args.sequence))]
    else:
        sequences = list(read_fasta(args.fasta))
        if not sequences:
            parser.error(f"No FASTA records found in {args.fasta}")

    probabilities = model.predict_proba([sequence for _, sequence in sequences])
    rows = []
    for (sequence_id, sequence), probability in zip(sequences, probabilities):
        ranked = sorted(zip(classes, probability), key=lambda item: item[1], reverse=True)[:top_n]
        rows.append({
            "sequence_id": sequence_id,
            "predicted_model": ranked[0][0],
            "top_probability": float(ranked[0][1]),
            "ranked_predictions": ranked,
            "length": len(sequence),
        })

    if args.sequence is not None:
        print(json.dumps(rows[0], indent=2))
        return

    output_handle = args.output.open("w", newline="") if args.output else None
    try:
        handle = output_handle or __import__("sys").stdout
        fields = ["sequence_id", "predicted_model", "top_probability", "ranked_predictions", "length"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            row["top_probability"] = f"{row['top_probability']:.6f}"
            row["ranked_predictions"] = json.dumps(row["ranked_predictions"])
            writer.writerow(row)
    finally:
        if output_handle:
            output_handle.close()


if __name__ == "__main__":
    main()
