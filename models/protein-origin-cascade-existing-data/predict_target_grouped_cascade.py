#!/usr/bin/env python3
"""Run the retrained two-stage cascade on a CSV containing amino-acid sequences."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
VENDOR = HERE.parents[1] / "length_matched_953" / "evaluation" / "vendor"
sys.path.insert(0, str(VENDOR))
import esm  # noqa: E402


def embed(sequences, batch_size=4, threads=6):
    torch.set_num_threads(threads)
    model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
    model.eval()
    converter = alphabet.get_batch_converter()
    order = np.argsort([len(s) for s in sequences], kind="stable")
    X = np.zeros((len(sequences), 320), dtype=np.float32)
    for start in range(0, len(order), batch_size):
        ix = order[start:start + batch_size].tolist()
        _, _, tokens = converter([(str(i), sequences[i]) for i in ix])
        with torch.inference_mode():
            reps = model(tokens, repr_layers=[6], return_contacts=False)["representations"][6]
        for j, i in enumerate(ix):
            X[i] = reps[j, 1:len(sequences[i]) + 1].mean(0).cpu().numpy()
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=HERE / "retrained_target_grouped" / "target_grouped_cascade.joblib")
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--sequence-column", default="sequence")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()

    data = pd.read_csv(args.input, low_memory=False).fillna("")
    sequences = data[args.sequence_column].astype(str).str.strip().str.upper().tolist()
    aa = set("ACDEFGHIKLMNPQRSTVWY")
    if any(not s or set(s) - aa for s in sequences):
        raise ValueError("Sequences must be nonempty strings of canonical amino acids")
    X = embed(sequences, args.batch_size, args.threads)
    lengths = np.asarray([len(s) for s in sequences], dtype=float)

    bundle = joblib.load(args.model)
    s1 = bundle["stage1"]
    x1 = X - s1["length_adjuster"].predict(np.log1p(lengths).reshape(-1, 1))
    p_ai = s1["classifier"].predict_proba(x1)[:, list(s1["classifier"].classes_).index("AI-generated")]
    origin = np.where(p_ai >= 0.5, "AI-generated", "natural")

    s2 = bundle["stage2"]
    x2 = X - s2["length_adjuster"].predict(np.log1p(lengths).reshape(-1, 1))
    source = s2["classifier"].predict(x2).astype(str)
    data["length"] = lengths.astype(int)
    data["stage1_p_ai"] = p_ai
    data["stage1_prediction"] = origin
    data["stage2_plm_prediction"] = source
    data["cascade_prediction"] = np.where(origin == "natural", "natural", source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output, index=False)
    print(f"Wrote {len(data)} predictions to {args.output}")


if __name__ == "__main__":
    main()
