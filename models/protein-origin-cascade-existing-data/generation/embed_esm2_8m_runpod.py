#!/usr/bin/env python3
"""Create ESM-2 8M layer-6 mean-residue embeddings on a CUDA GPU."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import esm
import numpy as np
import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this embedding run")
    with args.input.open(newline="") as f:
        rows = list(csv.DictReader(f))
    seqs = [r["sequence"].strip().upper() for r in rows]
    aa = set("ACDEFGHIKLMNPQRSTVWY")
    if not seqs or any(not s or set(s) - aa for s in seqs):
        raise ValueError("Sequences must be nonempty canonical amino-acid strings")

    model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
    model = model.eval().cuda()
    converter = alphabet.get_batch_converter()
    order = np.argsort([len(s) for s in seqs], kind="stable")
    X = np.empty((len(seqs), 320), dtype=np.float32)
    for start in range(0, len(order), args.batch_size):
        ix = order[start:start + args.batch_size].tolist()
        batch = [(str(i), seqs[i]) for i in ix]
        _, _, tokens = converter(batch)
        with torch.inference_mode():
            reps = model(tokens.cuda(), repr_layers=[6], return_contacts=False)["representations"][6]
        for j, i in enumerate(ix):
            X[i] = reps[j, 1:len(seqs[i]) + 1].mean(0).float().cpu().numpy()
        if (start + len(ix)) % 100 < args.batch_size:
            print(f"embedded {min(start + len(ix), len(order))}/{len(order)}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, X)
    print(f"SAVED embeddings shape={X.shape} -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
