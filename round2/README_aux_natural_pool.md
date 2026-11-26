# Auxiliary Disjoint Natural Hard-Mining Pool (`round2/natural_aux_hardmine_pool.fasta`)

Built deterministically by `round2/build_aux_natural_pool.py` from unused `<30%`-ID cluster
representatives in `round2/.natural_build/`.

## Purpose
Provides strictly out-of-benchmark natural negatives for the `v2.2` **Pos-Only vs. Pos+Neg**
hard-mining comparison (`v22_mined_{scr,wrm}` vs. `v22_posneg_{scr,wrm}`) in `round2/train_pertoken_detector.py`,
covering the two highest-scoring natural strata (`Pre2021_InDist` and `DarkMatter_Metagenomic`) while
keeping `natural_strata_12k.fasta` 100% untouched for fold-local preprocessing and OOF 1% FPR evaluation.

## Zero-Leakage & Quality Guarantees
- **Strata (`9,000` total):** `4,500` `Pre2021_InDist` (median length `235.0` aa) + `4,500` `DarkMatter_Metagenomic` (median length `237.0` aa), matched to $Q(L)$ over `[50, 500]` aa.
- **Quality filter:** 100% pass `common.is_valid_synthetic_seq` (`entropy >= 2.85`, `max_run <= 9`, `max_single_aa_frac <= 0.35`).
- **Strict `<25%` MMseqs2 sequence identity (`-s 7.5 -e 1e-2 --max-seqs 1000`):** Zero hits at `fident >= 0.25` against `natural_strata_12k.fasta` (all 12,000 benchmark naturals across all 4 strata, undiluted), `natural_strata_9k.fasta`, `natural_strata_combined.fasta`, `Natural_SwissProt_Disjoint.fasta`, and all Wave 1–5.5 conditioning templates (`manifest.json`, `protmamba_clusters.json`, `inputs_cache/wave5/*.json`, `inputs_cache/wave55/*.json`).
- **Artifact-guarded mining band in `train_pertoken_detector.py`:** Mined strictly from `[thr_oob_q85, thr_oob_q995]` (excluding the extreme top `0.5%` `> q99.5` unannotated MAG/frameshift outlier tail).
