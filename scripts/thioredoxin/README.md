# Thioredoxin generation runners

Target: UniProt P0AA25, 109 residues. All models receive residues 1–34 as a sequence prefix or fixed sequence positions. The prefix ends in **CG**, the first two residues of the CGPC active site at positions 33–36. P35 and C36 are generated, then screened.

The experimental backbone is PDB 2TRX chain A, which matches reference residues 2–109 exactly. Structure-conditioned models fix coordinate positions 1–33 and receive a fixed initiating M during output normalization. No missing coordinate is invented.

## Runpod layout

Scripts run under `/workspace/thioredoxin/scripts`, with checkpoints and cloned repositories under `/workspace/thioredoxin`. `THIO_ROOT` overrides the root and `THIO_N` overrides the requested count for small trials. Outputs are written to `ROOT/outputs/MODEL/`.

Use `hf_env` for RITA, ProtGPT2, ZymCTRL, ProGen2, DPLM, SaProt, ProteinMPNN, and ProtMamba. Use `legacy_env` for EvoDiff, ESM-IF1 and analysis. Use `esm3_env` for ESM-3. Exact installed packages and repository/checkpoint revisions are exported in the result provenance directory.

`prepare_reference.py` validates the coordinate-to-sequence mapping. The `run_*.py` scripts generate samples; `run_hf.py` takes RITA, ProtGPT2 or ZymCTRL as its model argument. `fetch_natural.py` downloads annotated natural controls. `analyze.py` produces sequence screens, similarities and exploratory classifiers. `provenance.py` requires exactly 1,000 canonical, length-109, prefix-preserving sequences from each model and hashes the outputs.

## Sampling distinctions

- Prefix continuation: RITA Large, ProtGPT2, ProGen2-small, ProtMamba Long foundation; temperature 1 except ProGen2 at 0.8. Most use top-p 0.9/top-k 10; ProGen2 uses top-k 0.
- ZymCTRL: prefix continuation without an EC tag. This is outside its usual enzyme-class-conditioned setting and is explicitly retained as such.
- DPLM: 150M checkpoint, 500-step Gumbel sampling, fixed prefix, no resampling heuristic.
- EvoDiff: OA-DM-640M, random-order unmasking of the suffix, fixed prefix.
- ESM-3 Open: sequence inpainting, 8 steps, temperature 1. Nine initially ambiguous sequences were archived and replaced with fresh canonical samples; all raw attempts are retained.
- ESM-IF1: official GVP encoder and incremental decoder, batched on GPU at temperature 1, with a warmed prefix cache.
- ProteinMPNN: v_48_020, backbone-conditioned, temperature 0.2.
- SaProt: official 650M AF2 inverse-folding checkpoint, Foldseek 3Di backbone tokens and multinomial sequence-token sampling.

These generation procedures differ. A classifier may identify the procedure or sampling distribution as well as the checkpoint. This is a single-reference exploratory benchmark, not evidence of universal AI-protein detection.

All raw outputs and superseded implementation-check batches are retained. Superseded batches are excluded from every comparison. Prefix residues are excluded from classifier inputs and reported suffix similarities. A sequence screen is not a fold or activity assay.
