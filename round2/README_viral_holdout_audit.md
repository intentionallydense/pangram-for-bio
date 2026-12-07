# Viral Natural Holdout Validity Audit (`audit_viral_holdout_validity.py`)

Forensic, strictly read-only audit of the held-out viral natural pool (`round2/.natural_build/sprot_viral_holdout_ref.fasta`) against every natural pool, synthetic pool (Waves 1–7.1 + pilot), conditioning template/homolog pool, and the exact active `v3 + add_bg` / Pangram-LoRA Fold-0 training mix on disk. **Zero trained detectors were evaluated on viral sequences** (lockbox remains un-evaluated).

## Reproduction

```bash
/home/iodide/projects/pangram-bio/.venv/bin/python -u /home/iodide/projects/pangram-bio/round2/audit_viral_holdout_validity.py --threads 16
```

## Inputs (Read-Only)
- `round2/.natural_build/uniprot_sprot.fasta.gz` (575,748 Swiss-Prot entries)
- `round2/.natural_build/sprot_viral_holdout_ref.fasta` (17,932 held-out viral reference entries)
- All natural pools: `round2/natural_strata_12k.fasta`, `round2/natural_aux_hardmine_v26.fasta` (+ `round2/aux_v26_strict_exclusions.tsv`), `round2/natural_matched_family_v3_w71.fasta`, `round2/natural_aux_hardmine_pool.fasta`, `round2/inputs_cache/Natural_SwissProt_Disjoint.fasta`
- Active Fold-0 training & eval split via `round2/train_pangram_lora_shootout.py` (`load_v3_dataset`, `prepare_fold_or_loao_split(fi=0)`) + `round2/matched_family_pairs_v3_w71.tsv`
- Legacy & pilot synthetics: `sequences/` (Wave 1), `round2/sequences_pilot/`
- Conditioning templates & homolog clusters: `round2/inputs_cache/manifest.json`, `protmamba_clusters.json`, `wave5/`–`wave71/`, `round2/.natural_build/external_templates_only.fasta`
- MMseqs2 binary: `round2/.natural_build/bin_x86_64/mmseqs/bin/mmseqs`

## Outputs
- [`round2/viral_holdout_audit_report.txt`](/home/iodide/projects/pangram-bio/round2/viral_holdout_audit_report.txt) — Full 5-module report (Swiss-Prot taxonomy purity & clean viral capacity, all natural pools vs viral, active Fold-0 training synthetics vs viral, conditioning templates vs viral, and lockbox hygiene verification).
