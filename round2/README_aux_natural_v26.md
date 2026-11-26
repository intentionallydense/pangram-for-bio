# v2.6 4-Stratum Disjoint Auxiliary Natural Hard-Mining Pool (`round2/natural_aux_hardmine_v26.fasta`)

Built deterministically by `round2/build_aux_natural_pool_v26.py` from cached inputs in
`round2/.natural_build/`, leaving `round2/natural_strata_12k.fasta`, `round2/build_aux_natural_pool.py`,
and `round2/natural_aux_hardmine_pool.fasta` (`v2.2`–`v2.5`) completely untouched.

## Motivation & Matched-Family Design (`v2.5` -> `v2.6`)
In `v2.5` (`round2/train_lora_detector_v2_5_report.txt`), raw `lora_r32_qkv_ffn` (14.66M LoRA params)
overfit the natural right tail (`Nat q99 = +5.60`), and even after WiSE-FT (`alpha=0.5`),
`DarkMatter_Metagenomic` lagged (`CB@1%Dark = 38.7%`, `Dark@InD1% = 1.50%`) because auxiliary
hard-negative mining only covered `4,500` `Pre2021_InDist` + `4,500` `DarkMatter_Metagenomic`
sequences (`0` `Post2021_Temporal`, `0` `Excised_Domains`).

`natural_aux_hardmine_v26.fasta` expands the auxiliary natural pool to **`24,478`**
sequences across **all 4 benchmark natural strata** (strictly `<25%-ID` disjoint from all evaluation
holdouts: `natural_strata_12k.fasta` and `sprot_viral_holdout_ref.fasta`). Conditioning templates/homologs
from Waves 1–6 are **intentionally allowed** to share protein families with `natural_aux_hardmine_v26.fasta`
so the detector cannot exploit a protein-family shortcut between synthetic templates and training naturals
(`1,883` `Pre2021_InDist` sequences share `<30%`-ID Swiss-Prot families with W1–5.5 templates).

## Stratum Counts & Length Statistics (`[50, 500]` aa)

| Stratum | Count | Median Length (aa) | IQR (`Q25 – Q75`) | Mean Length (aa) |
| :--- | ---: | ---: | ---: | ---: |
| `DarkMatter_Metagenomic` | `11,843` | `235.0` | `144.0 – 346.0` (`202.0`) | `249.2` |
| `Pre2021_InDist` | `7,357` | `238.0` | `144.0 – 350.0` (`206.0`) | `250.5` |
| `Post2021_Temporal` | `2,673` | `216.0` | `134.0 – 328.0` (`194.0`) | `236.3` |
| `Excised_Domains` | `2,605` | `216.0` | `132.0 – 337.0` (`205.0`) | `238.6` |
| **Total (`All 4 Strata`)** | **`24,478`** | **`232.0`** | **`141.0 – 344.0` (`203.0`)** | **`247.1`** |

- **`Excised_Domains` sub-source breakdown:** `1,239` `PDB_Crystal` (wild-type-verified SIFTS + `pdb_seqres` excised constructs, `<= 1` per 4-char PDB entry & parent ORF, `start >= 12`, `len <= parent_len - 25`) + `850` `UniProt_Domain` (`>500` aa Swiss-Prot `FT DOMAIN`) + `516` `TrEMBL_Domain` (`>500` aa TrEMBL `FT DOMAIN`, `start >= 15`, `len <= parent_len - 25`, `<= 1` per parent ORF).
- **`DarkMatter_Metagenomic` $Q(L)$ coverage (`100%` post-2022, length-invariant Euk/Prok split):** Combined existing post-2022 environmental/MAG reps with `48,699` net-new `<25%`-ID-cleaned post-2022 DarkMatter supplement reps (`date_created:[2022-01-01 TO *]`, `NOT pfam NOT interpro`, explicitly partitioned into Prokaryota [`env/MAG` + `taxonomy_id:2/2157`] and Eukaryota [`taxonomy_id:2759`] and matched independently to $Q(L)$ within `$|\Delta L| \le 25$` aa), achieving `11,843` clean sequences (`Prokaryota=9,443` [`env/MAG=7,074`, `prok-TrEMBL=2,369`], `Eukaryota=2,400`, `20.3%` Euk / `79.7%` Prok).

## FASTA Header Format & Parser Compatibility
- Monomer strata (`Pre2021_InDist`, `DarkMatter_Metagenomic`, `Post2021_Temporal`):
  `>AuxNatV26_00001 stratum=<StratumName> acc=<ACC> len=<L>`
- `Excised_Domains` stratum:
  `>AuxNatV26_00002 stratum=Excised_Domains source=<PDB_Crystal|UniProt_Domain|TrEMBL_Domain> acc=<ACC> [pdb=<PDB_CHAIN>] span=<S>..<E> parent_len=<PL> len=<L>`
- Verified 100% compatible with `grand_pooled_benchmark.extract_stratum` and `train_pertoken_detector.load_aux_natural_mining_pool(..., cap_per_stratum=20000)` (`0` `'Natural_All'` / `'other'` / `'unknown'` keys).

## Strict Zero-Leakage & MMseqs2 Verification Results
- **Sequence quality & strip-invariance:** `100%` (`24,478/24,478`) pass `common.is_valid_synthetic_seq` (`50 <= L <= 500`, canonical 20 AAs, `entropy >= 2.85`, `max_run <= 9`, `max_single_aa_frac <= 0.35`); `100%` of `Excised_Domains` pass `construct_normalizer.normalize_construct_seq(seq) == seq`.
- **Zero accession / `<30%` Swiss-Prot cluster / PDB4 / parent ORF / exact-sequence overlap** against `natural_strata_12k.fasta` and `sprot_viral_holdout_ref.fasta`, plus zero exact-sequence overlap against all emitted synthetic FASTAs across Waves 1–5.5.
- **Post-write MMseqs2 `-s 7.5 -e 1e-2 --min-seq-id 0.25 --max-seqs 1000` verification (`OUT_FASTA` audited directly):**
  - vs `natural_strata_12k.fasta` (12,000 benchmark naturals, undiluted, bidirectional): **`0` hits at `fident >= 0.25`**
  - vs `sprot_viral_holdout_ref.fasta` (17,932 viral/phage/capsid seqs, undiluted, bidirectional): **`0` hits at `fident >= 0.25`**
  - Self-vs-self across all `24,478` sequences (`query != target`): **`0` pairs at `fident >= 0.30`** (`0` duplicate sequences, `0` shared parent accessions or `<30%` clusters).

## Reproduction Command
```bash
/home/iodide/projects/pangram-bio/.venv/bin/python /home/iodide/projects/pangram-bio/round2/build_aux_natural_pool_v26.py
```
