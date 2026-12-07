# Homolog-Conditioned Detection Ceiling (4) & Exact Sequence-Identity Stratification (5) — `v4.4`

## Provenance & Inputs
- **Dataset / Split:** [`round2/v4_split/`](/home/iodide/projects/pangram-bio/round2/v4_split/) (`v4.4`, `107,331` active sequences; `v4_sequences.tsv`, `v4_matched_pairs.tsv`).
- **OOF Predictions:** [`round2/esm2_v44_sweep/oof_predictions_esm2_v44.tsv`](/home/iodide/projects/pangram-bio/round2/esm2_v44_sweep/oof_predictions_esm2_v44.tsv) (`99,543` OOF rows across 5 folds; currently all frozen Phase-1 heads + `pangram_lp_ens3`).
- **Analysis Script:** [`round2/analyze_homolog_ceiling_v44.py`](/home/iodide/projects/pangram-bio/round2/analyze_homolog_ceiling_v44.py)
- **Aligner:** Local MMseqs2 (`round2/.natural_build/bin_x86_64/mmseqs/bin/mmseqs`), exact SIMD BLOSUM62 Smith-Waterman (`mmseqs align -a --alignment-mode 3 --min-seq-id 0.0 -e 1e9 --comp-bias-corr 0`) via custom prefilter tables for 100% pair coverage (`21,251/21,251` matched pairs, `13,003` within-component `bg_nat` pairs), plus non-oracle `mmseqs easy-search -a -s 7.5 -e 1e-2` against all `33,712` `bg_nat` sequences.

## Outputs
- [`homolog_ceiling_report.txt`](/home/iodide/projects/pangram-bio/round2/homolog_ceiling_v44/homolog_ceiling_report.txt) — Full tables for (4) Retrieval/Family-Normalized Ceiling and (5) Exact Sequence-Identity Stratification.
- [`homolog_ceiling_summary.json`](/home/iodide/projects/pangram-bio/round2/homolog_ceiling_v44/homolog_ceiling_summary.json) — Structured metrics, 95% cluster-bootstrap CIs, natural–natural correlation curves, ANOVA/ICC, and cross-model comparisons.
- [`homolog_ceiling_visual.html`](/home/iodide/projects/pangram-bio/round2/homolog_ceiling_v44/homolog_ceiling_visual.html) — Self-contained visual summary (identity-stratified detectability curves + matched-identity retrieval ceilings).
- Cached MMseqs alignment tables (reusable across future OOF files):
  - `matched_pair_alignments.tsv` (`21,251` exact `(syn, nat_template)` alignments)
  - `nat_nat_homolog_pairs.tsv` (`3,856` `bg_nat` nearest non-identical siblings; `2,220` with `min_cov >= 0.70`)
  - `syn_retrieval_homologs.tsv` (`11,006/15,208` non-oracle MMseqs retrieval hits of homolog synthetics against `bg_nat`)

## Rerunning (e.g., After Phase-2 LoRA Finishes)
The script automatically detects all score columns in `oof_predictions_esm2_v44.tsv` (including `lora_r{2,4,8}_*` once Phase-2 finishes) and reuses the cached alignments in ~20 seconds:

```bash
.venv/bin/python round2/analyze_homolog_ceiling_v44.py --reuse-alignments
```

To set a LoRA condition as primary in the printed report:

```bash
.venv/bin/python round2/analyze_homolog_ceiling_v44.py --reuse-alignments --primary-model lora_r4_bestwise
```

## Key Methodological Notes
1. **Global Sequence Identity:** Primary identity axis is `pid_global = nident / max(qlen, tlen)` from exact BLOSUM62 Smith-Waterman alignment (penalizing length mismatches/overhangs so short motifs cannot inflate identity); `pid_local` (`fident`) and `min_cov` are also logged per bin.
2. **All Matched Pairs vs `bg_nat`-Paired Subset:** Global AUROC and TPR@1% across identity bins are evaluated on **all matched pairs** (`bg_nat` + `mf_train_only`, covering ~88–90% of each homolog cell) plus the remaining ~10% `unpaired` synthetics, avoiding `bg_nat`-only stratum bias. Paired accuracy and family-normalized scores use the `bg_nat`-paired subset where both `syn` and `template` have OOF logits.
3. **Why Unmatched-ID Subtraction Fails vs Matched-ID Retrieval:** Because `bg_nat` was pre-clustered near ~30% identity, 91% of empirical `bg_nat–bg_nat` sibling pairs sit below 30% global ID (`SD(s1-s2) = 2.28`, `p99 = +6.41`), whereas 85% of homolog synthetics sit above 35% global ID (`median 50–56%`). Evaluating `s(syn) - s(template)` against natural–natural pairs **at the same sequence identity** (both empirical `p99_nn` and conservative heavy-tail `2.65 * SD_nn` per monotonic ID bin) isolates the true UniRef-like retrieval ceiling.
