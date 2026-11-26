# sequences_wave4_filtered

De-novo-cleaned copy of `sequences_wave4/`: synthetic sequences with high identity
to natural proteins removed, so the detector trains/tests on de-novo-passing
positives only. Analogous to the `rec >= 0.90` recovery reject the inverse-folding
cells already apply at generation time, but applied post hoc on `near_nat_id`.

## How it was built (2026-11-14)

    .venv/bin/python round2/filter_identity.py \
        --syn-dir sequences_wave4 \
        --flagged sequences_wave4/identity_filter_report.txt.flagged.tsv \
        --out-dir sequences_wave4_filtered \
        --max-near-nat-id 0.90

Drops any sequence with `near_nat_id >= 0.90` (MMseqs best identity to any natural
over >=80% length, from `sequences_wave4/identity_filter_report.txt`). It also
subsets the ESM-2 650M embedding caches from `sequences_wave4/.emb_cache/` into
`.emb_cache/` here (hash-matched to the filtered FASTAs), so every eval below ran
CPU-only with zero re-embedding. Originals in `sequences_wave4/` are untouched.

Dropped per cell: poet2_homolog 15, dayhoff_3b_homolog 14, dplm2_650m_uncond 3,
protmamba_qlfix 1; other 6 cells unchanged (0 at >=0.90).

## Reports here

- `composition_detectability_report.txt` — natural_vs_synthetic.py (KS(len) stays
  0.043-0.093, Len-Bin coin-flip: filtering added no length skew).
- `esm2_probe_wave4_internal.txt` — within-Wave4 5-fold CV. De-confounded trimmed
  AUROC rose on the cleaned cells (poet2_homolog 0.661->0.765, dayhoff_3b
  0.688->0.788, protmamba 0.789->0.811); clean cells unchanged.
- `esm2_transfer_from_round2.txt` — Round2(6 models)->Wave4 transfer. Changed
  <=0.015 vs unfiltered: the homolog-SSM blind spot (poet2_homolog 0.57,
  dayhoff_3b 0.63, protmamba 0.70) is robust to the filter, i.e. a real
  cross-architecture generalization failure, not a contamination artifact.

## Caveats

- 0.90 removes the regurgitation tail only; homolog cells still have median
  near_nat_id ~0.69-0.74, so they are "family redesign," not strictly de novo.
  A stricter cut (e.g. 0.50) makes them de novo but guts them to 23-52 seqs.
  Re-run with `--max-near-nat-id 0.50` to regenerate at that threshold.
- Dropping the most natural-like positives raises apparent within-model AUROC
  partly by deleting the hardest cases; read these as "detectability among
  near_nat_id<0.90 sequences."
