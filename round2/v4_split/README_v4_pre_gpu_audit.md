# `v4` Pre-GPU Forensic & Classical Baseline Audit (`audit_v4_pre_gpu.py`)

Comprehensive pure-CPU pre-GPU audit of `round2/v4_split/` run prior to finalizing `v4.1` and launching GPU shootouts.

## Reproduction

```bash
# 1. Build clean large natural viral reference (Swiss-Prot clean + PDB viral + NCBI RefSeq Viral)
/home/iodide/projects/pangram-bio/.venv/bin/python -u /home/iodide/projects/pangram-bio/round2/build_viral_natural_reference.py --threads 8

# 2. Run all 5 pre-GPU audit modules
/home/iodide/projects/pangram-bio/.venv/bin/python -u /home/iodide/projects/pangram-bio/round2/audit_v4_pre_gpu.py --modules 1 --threads 8
/home/iodide/projects/pangram-bio/.venv/bin/python -u /home/iodide/projects/pangram-bio/round2/audit_v4_pre_gpu.py --modules 2 --threads 8
/home/iodide/projects/pangram-bio/.venv/bin/python -u /home/iodide/projects/pangram-bio/round2/audit_v4_pre_gpu.py --modules 3,4,5 --threads 8
```

## Inputs
- `round2/v4_split/v4_sequences.tsv`, `v4_matched_pairs.tsv`, `v4_split_metadata.json`, `v4_split_loader.py`
- `round2/.natural_build/viral_ref_sprot_clean.fasta` (`17,695` seqs)
- `round2/.natural_build/viral_ref_large_nr90.fasta` (`367,757` NR90 clusters)
- `round2/.natural_build/pdb_chain_pfam.tsv.gz`
- `round2/sequences_pilot/` (19 untouched pilot FASTAs; sequence-level overlap check only, zero model evaluation)

## Outputs (`round2/v4_split/`)
- `v4_pre_gpu_audit_summary.json` — structured results across Modules 1–5
- `v4_pre_gpu_audit_report.txt` (and per-run `v4_pre_gpu_audit_m1.txt`, `m2.txt`, `m345.txt`)
- `v4_pre_gpu_audit_visual.html` — summary charts of viral scrub rates, fold `N_eff`, and classical baselines
- `_mmseqs_cache/pre_gpu_audit/` — cached MMseqs2 alignment TSVs
