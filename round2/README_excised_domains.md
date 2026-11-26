# Excised Natural Domains Stratum (`Excised_Domains`, n=3,000)

## Purpose
`Excised_Domains` adds 3,000 genuine natural excised protein domains (`[50, 500]` aa, matched to the Swiss-Prot cluster length distribution $Q(L)$) to `natural_strata_9k.fasta`, producing `natural_strata_12k.fasta` (12,000 total natural sequences across 4 balanced strata of 3,000 each).

## Sources
1. **`PDB_Crystal` (target 1,500):**
   - Inputs: `pdb_seqres.txt.gz` (`https://files.wwpdb.org/pub/pdb/derived_data/pdb_seqres.txt.gz`) chain-mapped via official EBI SIFTS (`pdb_chain_uniprot.tsv.gz`) onto non-viral, non-fragment wild-type Swiss-Prot ORFs (`uniprot_sprot.fasta.gz`).
   - Tag & Scar Stripping: Each `mol:protein` chain is stripped of terminal expression/purification tags via `construct_normalizer.normalize_construct_seq`, with up to $\le 6$ residual cloning-scar residues trimmed if needed to locate a **100% exact wild-type substring** of the parent Swiss-Prot ORF.
   - Excision criteria: $50 \le L_{\text{core}} \le 500$, $L_{\text{core}} \le L_{\text{parent}} - 25$, and 1-indexed start position $\ge 12$ (native `Met1` / N-terminal leader absent).
   - At most 1 construct per parent UniProt accession and at most 1 chain per 4-character PDB entry.

2. **`UniProt_Domain` (target 1,500):**
   - Inputs: Non-viral, non-fragment Swiss-Prot multidomain proteins with $L_{\text{parent}} > 500$ aa (`uniprot_sprot.fasta.gz` + `sprot_gt500_ft_domain.tsv.gz`).
   - Coordinates: Curated single or consecutive multi-domain `FT DOMAIN` cassettes (`DOMAIN <start>..<end>`, $50 \le L_{\text{dom}} \le 500$, $L_{\text{dom}} \le L_{\text{parent}} - 25$, and $\text{start} \ge 15$) so the $[350, 500]$ aa tail matches $Q(L)$.
   - At most 1 domain slice per parent UniProt accession.

## Quality & Zero-Leakage Filtering
- **Sequence quality & strip-invariance:** All candidates contain only canonical 20 amino acids, pass `common.is_valid_synthetic_seq`, and are strictly invariant (`stripped == seq`) under `construct_normalizer.normalize_construct_seq`.
- **Forbidden accessions & clusters:** Excludes all synthetic template/AFDB/homolog/donor accessions and PDB entries across Waves 1–5 (`collect_synthetic_templates`), all viral/phage/fragment Swiss-Prot entries (`VIRAL_KEYWORDS` / `(fragment)`), all existing accessions in `natural_strata_9k.fasta` and `natural_strata_combined.fasta`, and their `<30%`-ID Swiss-Prot clusters (`sprot30_cluster.tsv`).
- **MMseqs2 `<25%` ID screen:** `mmseqs easy-search --min-seq-id 0.25 -s 6.0 -e 1e-2` run both against the combined reference FASTA (`natural_strata_9k.fasta` + `natural_strata_combined.fasta` + Waves 1–5 templates/homologs/donors/full ORFs + `sprot_viral_holdout_ref.fasta`) and separately against `natural_strata_9k.fasta` + `natural_strata_combined.fasta` (avoiding target-DB E-value dilution). Any hit is dropped.
- **MMseqs2 `<30%` intra-stratum clustering & pairwise verification:** `mmseqs easy-cluster --min-seq-id 0.3 -c 0.8 --cov-mode 0` followed by strict self-vs-self `mmseqs easy-search --min-seq-id 0.30 -s 6.0 -e 1e-3` independent-set filtering (`alnlen >= 30`) across all surviving candidates, enforcing $\le 1$ representative per parent UniProt accession.
- **Length matching:** Sampled to match $Q(L)$ (`build_smooth_length_pmf` on `sprot30_cluster.tsv` representatives).

## Reproducibility
Run from `/home/iodide/projects/pangram-bio`:
```bash
/home/iodide/projects/pangram-bio/.venv/bin/python round2/build_excised_domains_pool.py
```
Outputs:
- `round2/natural_stratum_excised_domains_3k.fasta`
- `round2/natural_strata_12k.fasta`
