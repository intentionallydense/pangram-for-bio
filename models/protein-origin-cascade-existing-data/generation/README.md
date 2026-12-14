# Protein generation procedures

These scripts document the paired inverse-folding generation procedures for the same 1,000 natural target structures used by the benchmark.

- ProteinMPNN `v_48_020`, pinned code revision in `generate_proteinmpnn.py`, one chain-A design per AlphaFold DB backbone at temperature 0.1.
- SaProt-IF 650M, pinned Hugging Face checkpoint revision in `generate_saprot_if.py`, one sample per backbone using Foldseek 3Di tokens, pLDDT masking, a fully masked amino-acid track, and a deterministic per-target seed.
- `setup_runpod.sh` prepares the GPU environment; `prepare_new_dataset.py` joins outputs to target metadata; `embed_esm2_8m_runpod.py` creates ESM-2 8M layer-6 embeddings.

The active cascade checkpoint at the root of this package uses the existing ProteinMPNN and SaProt-IF benchmark rows. These generation scripts are the reproducible procedures; outputs from a new run should be treated as new samples until deliberately added to a new evaluation.
