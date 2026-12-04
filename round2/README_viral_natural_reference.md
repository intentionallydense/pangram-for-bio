# Large Clean Natural Viral Reference (`build_viral_natural_reference.py`)

Reproducible natural viral proteome reference for symmetric viral lockbox scrubbing of `v4` / `v4.1` (zero cellular-host false positives; zero model evaluation on lockbox).

## Reproduction

```bash
/home/iodide/projects/pangram-bio/.venv/bin/python -u /home/iodide/projects/pangram-bio/round2/build_viral_natural_reference.py --threads 8
```

## Inputs
- `round2/.natural_build/uniprot_sprot.fasta.gz` (Swiss-Prot)
- `round2/.natural_build/sprot_viral_holdout_ref.fasta` (legacy viral reference used to identify the 247 cellular-host FPs to exclude)
- `round2/.natural_build/pdb_seqres.txt.gz` & `round2/.natural_build/pdb_chain_uniprot.tsv.gz` (SIFTS-verified PDB viral protein chains)
- `https://ftp.ncbi.nlm.nih.gov/refseq/release/viral/viral.1.protein.faa.gz` (cached to `round2/.natural_build/refseq_viral_1.protein.faa.gz`)
- MMseqs2 binary: `round2/.natural_build/bin_x86_64/mmseqs/bin/mmseqs`

## Outputs (`round2/.natural_build/`)
- `viral_ref_sprot_true_only.fasta` (`17,294` clean Swiss-Prot true-viral entries: `17,284` original + `10` recovered alphasatellites; `247` cellular-host FPs removed)
- `viral_ref_sprot_clean.fasta` (`17,695` = true-viral + `290` prophage + `111` ERV/retrotransposon)
- `viral_ref_pdb_chains.fasta` (`8,048` unique SIFTS-verified PDB viral protein chains)
- `viral_ref_large_nr90.fasta` (`367,757` 90%-ID MMseqs2 `linclust` representatives from `584,863` exact-unique combined Swiss-Prot + PDB + NCBI RefSeq Viral sequences; `308,324` in `[50, 500]` aa)
- `viral_ref_large_summary.json` (machine-readable provenance and counts)
