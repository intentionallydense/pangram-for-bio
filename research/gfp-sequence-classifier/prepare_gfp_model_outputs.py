#!/usr/bin/env python3
"""Normalize the eight Runpod GFP-conditioned model batches for Codex."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "outputs" / "gfp_native_models"
RAW = DATA / "raw"

MODELS = {
    "DPLM": {
        "source": "DPLM_corrected/iter_500_L_238.fasta",
        "checkpoint": "airkingbd/dplm_150m",
        "condition_type": "sequence inpainting with a fixed GFP chromophore motif",
        "condition": "length 238; SYG fixed at zero-based positions 64-66 (P42212 residues 65-67)",
        "sampling": {"temperature": 1.0, "strategy": "gumbel_argmax", "max_iter": 500},
        "seed": 20261127,
        "seed_detail": "batch seed",
    },
    "ESM-3-Open": {
        "source": "ESM-3-Open-corrected/ESM-3-Open-corrected.fasta",
        "checkpoint": "esm3_sm_open_v1",
        "condition_type": "sequence-track inpainting",
        "condition": "GFP sequence scaffold based on 1EMA; every third residue and SYG at zero-based positions 64-66 fixed",
        "sampling": {"num_steps": 8, "temperature": 1.0, "fixed_positions_pattern": "every third residue plus 64-66"},
        "seed": 20261121,
        "seed_detail": "seed_start from Runpod manifest; sample seed mapping was not provided",
        "metadata_note": "The downloaded source manifest lists TYG, but the generated sequences and corrected run used SYG at positions 65-67; this normalized condition records the observed SYG condition.",
    },
    "ESM-IF1": {
        "source": "ESM-IF1/ESM-IF1.fasta",
        "checkpoint": "esm_if1_gvp4_t16_142M_UR50",
        "condition_type": "inverse folding from GFP backbone coordinates",
        "condition": "RCSB PDB 1EMA chain A; coordinate sequence lacks the chromophore residues",
        "sampling": {"temperature": 1.0},
        "seed": 20261112,
        "seed_detail": "seed_start; per-sample seed is encoded in FASTA headers and CSV",
        "screen_note": "No chromophore triplet is present at the aligned GFP chromophore site in this batch.",
    },
    "EvoDiff": {
        "source": "generated_samples_string.fasta",
        "checkpoint": "oa_dm_640M",
        "condition_type": "scaffold-conditioned generation",
        "condition": "PDB 1GFL chain A scaffold; supplied positions 64-66; target length 238",
        "sampling": {"num_seqs": 1000, "scaffold_min": 235, "scaffold_max": 235, "max_seq_length": 238, "chain": "A"},
        "seed": 20261125,
        "seed_detail": "batch seed",
        "metadata_note": "Generation produced 1,000 sequences. EvoDiff's optional post-generation OmegaFold step failed because the 'omegafold' executable is not installed; raw sequences were saved before that step.",
    },
    "ProGen2": {
        "source": "ProGen2/ProGen2.fasta",
        "checkpoint": "progen2-small",
        "condition_type": "causal N-terminal GFP prefix",
        "condition": "UniProt P42212 residues 1-67, ending in SYG",
        "sampling": {"temperature": 0.8, "top_p": 0.9, "max_length": 238, "batch_size": 4},
        "seed": 20261123,
        "seed_detail": "batch seed",
    },
    "ProtMamba": {
        "source": "ProtMamba/ProtMamba.fasta",
        "checkpoint": "ProtMamba-Long-foundation (official release)",
        "condition_type": "autoregressive continuation from a GFP N-terminal prefix",
        "condition": "UniProt P42212 residues 1-67, including SYG at positions 65-67",
        "sampling": {"temperature": 1.0, "top_p": 0.9, "top_k": 10, "max_length": 239, "eos_token_id": 1000},
        "seed": 20261129,
        "seed_detail": "seed_start; sample seed = seed_start + zero-based sample index",
    },
    "ProteinMPNN": {
        "source": "ProteinMPNN_GFP1GFL_corrected/run/seqs/1GFL.fa",
        "checkpoint": "ProteinMPNN v_48_020",
        "condition_type": "structure-conditioned inverse folding",
        "condition": "PDB 1GFL chain A; SYG at positions 65-67 held fixed (native reference record excluded)",
        "sampling": {"temperature": 0.2, "chain": "A", "fixed_positions_1_based": [65, 66, 67]},
        "seed": 20261126,
        "seed_detail": "batch seed",
    },
    "SaProt": {
        "source": "SaProt_1GFL_corrected/SaProt.fasta",
        "checkpoint": "SaProt_650M_AF2_inverse_folding",
        "condition_type": "structure-conditioned inverse folding with Foldseek 3Di scaffold",
        "condition": "PDB 1GFL chain A; all sequence positions masked for inverse folding",
        "sampling": {"method": "multinomial", "batch_size": 25},
        "seed": 20261128,
        "seed_detail": "batch seed",
        "screen_note": "The chromophore was not fixed by this run; screen eligibility is decided by the shared aligned-site motif check.",
    },
}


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
                    yield header, "".join(chunks).upper()
                header, chunks = line[1:], []
            else:
                chunks.append("".join(line.split()))
    if header is not None:
        yield header, "".join(chunks).upper()


def per_sample_seed(header: str, model: str, index: int):
    match = re.search(r"(?:^|[|, ])seed=(\d+)", header)
    if match:
        return int(match.group(1))
    if model == "ProtMamba":
        return MODELS[model]["seed"] + index
    return MODELS[model]["seed"]


def main():
    reference = RAW / "P42212.fasta"
    if not reference.exists():
        raise FileNotFoundError(reference)

    all_rows = []
    for model, info in MODELS.items():
        source = RAW / info["source"]
        records = list(read_fasta(source))
        if model == "ProteinMPNN":
            records = [(h, s) for h, s in records if "sample=" in h]
        if len(records) != 1000:
            raise ValueError(f"{model}: expected 1,000 generated records, found {len(records)}")

        fasta_path = DATA / f"{model}.fasta"
        csv_path = DATA / f"{model}.csv"
        manifest_path = DATA / f"{model}.manifest.json"
        model_rows = []
        with fasta_path.open("w") as fasta_handle, csv_path.open("w", newline="") as csv_handle:
            fields = ["model", "sequence_id", "sequence", "length", "checkpoint", "condition_type", "condition", "sampling_settings", "seed", "source_header"]
            writer = csv.DictWriter(csv_handle, fieldnames=fields)
            writer.writeheader()
            for index, (header, sequence) in enumerate(records, start=1):
                sequence_id = header.split()[0].replace(",", "_")
                fasta_handle.write(f">{model}|{sequence_id}\n{sequence}\n")
                row = {
                    "model": model,
                    "sequence_id": sequence_id,
                    "sequence": sequence,
                    "length": len(sequence),
                    "checkpoint": info["checkpoint"],
                    "condition_type": info["condition_type"],
                    "condition": info["condition"],
                    "sampling_settings": json.dumps(info["sampling"], sort_keys=True),
                    "seed": per_sample_seed(header, model, index - 1),
                    "source_header": header,
                }
                writer.writerow(row)
                model_rows.append(row)
                all_rows.append(row)

        raw_manifest = None
        manifest_candidates = [source.parent / "manifest.json", RAW / model / "manifest.json"]
        for candidate in manifest_candidates:
            if candidate.exists():
                raw_manifest = json.loads(candidate.read_text())
                break
        manifest = {
            "model": model,
            "checkpoint": info["checkpoint"],
            "condition_type": info["condition_type"],
            "condition": info["condition"],
            "sampling": info["sampling"],
            "seed": info["seed"],
            "seed_detail": info["seed_detail"],
            "requested": 1000,
            "sequences_written": len(model_rows),
            "status": "complete",
            "source_fasta": str(source.relative_to(RAW)),
            "source_manifest": raw_manifest,
        }
        for key in ("metadata_note", "screen_note"):
            if key in info:
                manifest[key] = info[key]
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"{model}: {len(model_rows)} sequences -> {fasta_path.name}, {csv_path.name}")

    print(f"total_sequences={len(all_rows)}")


if __name__ == "__main__":
    main()
