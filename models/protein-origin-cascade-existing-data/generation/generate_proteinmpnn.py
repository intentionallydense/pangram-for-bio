#!/usr/bin/env python3
"""Generate one ProteinMPNN sequence per paired natural-target AFDB backbone.

Run in a CUDA environment after cloning ProteinMPNN at the revision recorded in
checkpoint_lock.json. The native sequence is not used as a sequence prompt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import requests

SEED = 20261213
MODEL = "ProteinMPNN-v_48_020"
REPO = "https://github.com/dauparas/ProteinMPNN.git"
REVISION = "8907e6671bfbfc92303b5f79c4b5e6ce47cdef57"
CHECKPOINT = "vanilla_model_weights/v_48_020.pt"
TEMP = 0.1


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


def read_fasta(path: Path) -> list[tuple[str, str]]:
    rows, header, seq = [], None, []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if header is not None:
                rows.append((header, "".join(seq)))
            header, seq = line[1:].strip(), []
        elif header is not None:
            seq.append(line.strip())
    if header is not None:
        rows.append((header, "".join(seq)))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--repo", type=Path, default=Path("/workspace/ProteinMPNN"))
    ap.add_argument("--limit", type=int, default=0, help="debug only; 0 means all targets")
    args = ap.parse_args()

    # The official helpers run with cwd=repo, so resolve user paths first.
    args.targets = args.targets.resolve()
    args.output = args.output.resolve()
    args.work = args.work.resolve()
    args.repo = args.repo.resolve()

    random.seed(SEED)
    targets = pd.read_csv(args.targets).fillna("")
    if args.limit:
        targets = targets.head(args.limit).copy()
    if targets.target_id.duplicated().any():
        raise ValueError("target_id must be unique")
    if not args.repo.exists():
        subprocess.run(["git", "clone", REPO, str(args.repo)], check=True)
    subprocess.run(["git", "-C", str(args.repo), "checkout", REVISION], check=True)
    weight = args.repo / CHECKPOINT
    if not weight.exists():
        raise FileNotFoundError(f"Pinned ProteinMPNN weights missing: {weight}")
    weight_sha256 = hashlib.sha256(weight.read_bytes()).hexdigest()

    pdb_dir = args.work / "pdb"
    out_dir = args.work / "mpnn"
    pdb_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    mapping = {}
    for r in targets.itertuples(index=False):
        pdb = pdb_dir / f"{r.target_id}.pdb"
        if not pdb.exists():
            url = str(r.backbone_pdb_url)
            download_pdb(url, pdb)
        mapping[r.target_id] = pdb

    parsed = args.work / "parsed_backbones.jsonl"
    parser = args.repo / "helper_scripts/parse_multiple_chains.py"
    parser_text = parser.read_text()
    upstream_chain_scan = "chain_alphabet = init_alphabet + extra_alphabet"
    upstream_filter = "if s < len(chain_alphabet):"
    # The benchmark uses chain A for every paired target. Restricting the
    # official helper's chain scan avoids rereading each PDB hundreds of times.
    if upstream_chain_scan in parser_text:
        parser_text = parser_text.replace(upstream_chain_scan, "chain_alphabet = ['A']")
    if upstream_filter in parser_text:
        parser_text = parser_text.replace(upstream_filter, "if s > 0:")
    if "chain_alphabet = ['A']" not in parser_text or "if s > 0:" not in parser_text:
        raise RuntimeError("Pinned ProteinMPNN parser changed; review the chain-A optimization")
    parser.write_text(parser_text)
    subprocess.run([
        sys.executable, str(parser),
        "--input_path", str(pdb_dir), "--output_path", str(parsed),
    ], check=True, cwd=args.repo)
    if not parsed.exists() or parsed.stat().st_size == 0:
        raise RuntimeError("ProteinMPNN parser returned no chain-A structures")
    output = out_dir / "samples"
    cmd = [
        sys.executable, str(args.repo / "protein_mpnn_run.py"),
        "--jsonl_path", str(parsed), "--out_folder", str(output),
        "--model_name", "v_48_020", "--num_seq_per_target", "1",
        "--sampling_temp", str(TEMP), "--batch_size", "1",
        "--seed", str(SEED), "--max_length", "2000", "--suppress_print", "1",
    ]
    subprocess.run(cmd, check=True, cwd=args.repo)

    seq_root = output / "seqs"
    records = []
    for r in targets.itertuples(index=False):
        fasta = seq_root / f"{r.target_id}.fa"
        if not fasta.exists():
            raise FileNotFoundError(f"Expected ProteinMPNN FASTA not found: {fasta}")
        parsed_fasta = read_fasta(fasta)
        # ProteinMPNN writes its parsed native sequence first; the first sample
        # after it is the one requested with num_seq_per_target=1.
        design = parsed_fasta[1][1] if len(parsed_fasta) > 1 else ""
        expected = int(r.sequence_length)
        if len(design) != expected:
            raise ValueError(f"{r.target_id}: expected {expected} residues, got {len(design)}")
        records.append({
            "target_id": r.target_id, "target_accession": r.target_accession,
            "model": MODEL, "checkpoint": "dauparas/ProteinMPNN vanilla_model_weights/v_48_020.pt",
            "checkpoint_revision": REVISION, "sequence": design,
            "sequence_length": len(design), "target_length": expected,
            "origin": "AI-generated", "condition_type": "inverse-folding sequence",
            "seed": SEED, "sampling": f"temperature={TEMP}; one sample; chain A",
            "backbone_pdb_url": r.backbone_pdb_url,
            "conditioning_protocol": "One sequence designed from the paired natural target's AlphaFold DB backbone (chain A); native amino-acid sequence not supplied as an input prompt.",
            "run_timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "weights_sha256": weight_sha256,
        })
        if len(records) % 100 == 0:
            pd.DataFrame(records).to_csv(args.output, index=False)
            print(f"saved {len(records)}/{len(targets)}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(args.output, index=False)
    print(f"SAVED {len(records)} sequences -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
