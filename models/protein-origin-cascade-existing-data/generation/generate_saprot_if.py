#!/usr/bin/env python3
"""Generate one SaProt-IF sequence per paired natural-target AFDB backbone."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import requests
import torch
import random
import numpy as np
from huggingface_hub import snapshot_download

MODEL = "SaProt-IF-650M"
CHECKPOINT = "westlake-repl/SaProt_650M_AF2_inverse_folding"
CHECKPOINT_REVISION = "ba725f3e95436505db599bfa9efe3913916af34a"
CODE_REPO = "https://github.com/westlake-repl/SaProt.git"
SEED = 20261213


def download_pdb(url: str, path: Path) -> None:
    """Fetch AFDB structures politely, retrying transient throttling/errors."""
    last_error = None
    for attempt in range(9):
        try:
            response = requests.get(
                url, timeout=90,
                headers={"User-Agent": "protein-origin-benchmark/1.0 (research dataset retrieval)"},
            )
            if response.status_code == 429 or response.status_code >= 500:
                wait = min(120, 5 * (2 ** min(attempt, 4)))
                retry_after = response.headers.get("Retry-After")
                if retry_after:
                    try:
                        wait = max(wait, float(retry_after))
                    except ValueError:
                        pass
                last_error = RuntimeError(f"HTTP {response.status_code} for {url}")
                time.sleep(wait)
                continue
            response.raise_for_status()
            path.write_bytes(response.content)
            time.sleep(0.5)
            return
        except requests.RequestException as exc:
            last_error = exc
            time.sleep(min(120, 5 * (2 ** min(attempt, 4))))
    raise RuntimeError(f"AFDB download failed after retries: {url}") from last_error


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--repo", type=Path, default=Path("/workspace/SaProt"))
    ap.add_argument("--checkpoint-dir", type=Path, default=Path("/workspace/SaProt_650M_AF2_inverse_folding"))
    ap.add_argument("--limit", type=int, default=0, help="debug only; 0 means all targets")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("SaProt-IF generation requires a CUDA GPU")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    targets = pd.read_csv(args.targets).fillna("")
    if args.limit:
        targets = targets.head(args.limit).copy()
    if targets.target_id.duplicated().any():
        raise ValueError("target_id must be unique")
    args.work.mkdir(parents=True, exist_ok=True)
    pdb_dir = args.work / "pdb"
    pdb_dir.mkdir(parents=True, exist_ok=True)
    if not args.repo.exists():
        subprocess.run(["git", "clone", CODE_REPO, str(args.repo)], check=True)
    code_revision = subprocess.check_output(
        ["git", "-C", str(args.repo), "rev-parse", "HEAD"], text=True).strip()

    pdb_paths = {}
    for r in targets.itertuples(index=False):
        pdb = pdb_dir / f"{r.target_id}.pdb"
        if not pdb.exists():
            download_pdb(str(r.backbone_pdb_url), pdb)
        pdb_paths[r.target_id] = pdb

    ckpt = args.checkpoint_dir
    if not (ckpt / "config.json").exists():
        ckpt = Path(snapshot_download(CHECKPOINT, revision=CHECKPOINT_REVISION,
                                     local_dir=str(ckpt)))
    sys.path.insert(0, str(args.repo))
    from model.saprot.saprot_if_model import SaProtIFModel
    from utils.foldseek_util import get_struc_seq

    # The task is inference only. This bypasses optional training-metric and
    # optimizer setup while preserving the checkpoint/model forward path.
    SaProtIFModel.initialize_metrics = lambda self, stage: {}
    SaProtIFModel.init_optimizers = lambda self: None
    model = SaProtIFModel(config_path=str(ckpt), load_pretrained=True).to("cuda").eval()
    foldseek = str(args.repo / "bin/foldseek")
    if not Path(foldseek).exists():
        raise FileNotFoundError(f"Foldseek executable missing: {foldseek}")

    records = []
    for target_index, r in enumerate(targets.itertuples(index=False)):
        parsed = get_struc_seq(foldseek, str(pdb_paths[r.target_id]), ["A"], plddt_mask=True)
        if "A" not in parsed:
            raise ValueError(f"No chain A structure tokens for {r.target_id}")
        structure_aa, foldseek_seq, _ = parsed["A"]
        expected = int(r.sequence_length)
        if len(structure_aa) != expected or len(foldseek_seq) != expected:
            raise ValueError(
                f"{r.target_id}: expected {expected} structure tokens, got aa={len(structure_aa)}, 3Di={len(foldseek_seq)}")
        # A deterministic independent RNG stream per target makes output
        # invariant to how the manifest is divided across workers.
        sample_seed = int(getattr(r, "sample_seed", SEED + target_index))
        random.seed(sample_seed)
        np.random.seed(sample_seed)
        torch.manual_seed(sample_seed)
        torch.cuda.manual_seed_all(sample_seed)
        with torch.inference_mode():
            # Mask the full amino-acid track. Only the paired backbone-derived
            # Foldseek 3Di track (with pLDDT masking) conditions generation.
            seqs = model.predict("#" * expected, foldseek_seq,
                                 method="multinomial", num_samples=1)
        seq = str(seqs[0]).replace(" ", "").upper()
        if len(seq) != expected or any(c not in "ACDEFGHIKLMNPQRSTVWY" for c in seq):
            raise ValueError(f"{r.target_id}: invalid generated sequence length/content")
        records.append({
            "target_id": r.target_id, "target_accession": r.target_accession,
            "model": MODEL, "checkpoint": CHECKPOINT,
            "checkpoint_revision": CHECKPOINT_REVISION, "sequence": seq,
            "sequence_length": len(seq), "target_length": expected,
            "origin": "AI-generated", "condition_type": "inverse-folding sequence",
            "seed": sample_seed,
            "sampling": "independent masked-residue multinomial sampling; one sample",
            "backbone_pdb_url": r.backbone_pdb_url,
            "conditioning_protocol": "Paired natural target AlphaFold DB backbone, chain A; Foldseek 3Di track; pLDDT masking enabled; full amino-acid track masked with #. Python, NumPy, PyTorch, and CUDA RNGs reset to the recorded target-specific seed.",
            "foldseek_3di": foldseek_seq,
            "run_timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "weights_sha256": hashlib.sha256((ckpt / "pytorch_model.bin").read_bytes()).hexdigest()
                if (ckpt / "pytorch_model.bin").exists() else "recorded-by-huggingface-revision",
            "code_revision": code_revision,
        })
        if len(records) % 25 == 0:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(records).to_csv(args.output, index=False)
            print(f"saved {len(records)}/{len(targets)}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(args.output, index=False)
    print(f"SAVED {len(records)} sequences -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
