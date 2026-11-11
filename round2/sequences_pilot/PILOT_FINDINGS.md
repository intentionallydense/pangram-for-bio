# Round-2 generation pilot — findings

**Date:** 2026-11-09. **Inputs:** 20 cells × 200 seqs (`sequences_pilot/`).
**Analyses:** `identity_filter_report.txt` (max-identity-to-natural vs 430,760
Swiss-Prot non-viral) and `composition_detectability_report.txt` (composition
divergence + cheap-classifier separability vs 3,000 length-matched naturals).

> **Read the columns correctly.** The `NB-Full` classifier and the report's
> overall ranking are **confounded by two construct/sampling artifacts**:
> - **M-start**: natural Swiss-Prot seqs nearly all begin with `M`; several
>   generators (inverse-fold, scaffold) don't. Feature importance shows M_start
>   contributing +0.07–0.17 AUROC in sap/if1/mpnn_partial/evo_scaffold cells.
> - **Length**: EvoDiff's length draw (my `Q(L)`) doesn't match the natural
>   pool (KS 0.81), inflating its apparent detectability via the Len-Bin path.
>
> Both are removable (trim termini / match length / let the detector ignore
> them). The **generator-intrinsic** signal is the composition-only **NB-AA**
> and dipeptide **NC-DP** AUROCs. Rank by those, not by NB-Full.

## Per-cell summary (sorted by NB-AA, the clean composition signal)

| cell | near_nat_id med | NB-AA | NC-DP | JSD(AA) | KS(len) | note |
|---|---|---|---|---|---|---|
| evo_scaffold      | 0.000 | 0.502 | 0.512 | 0.0004 | 0.04  | donor-inherited comp+len; M-start is its only tell |
| pg2_fulldist      | 0.000 | 0.573 | 0.581 | 0.0012 | 0.09  | **top-k=0 ⇒ most natural unconditional** |
| pg2_primed        | 0.000 | 0.629 | 0.595 | 0.0022 | 0.12  | 15% natural seed |
| pg2_reppen_off    | 0.000 | 0.716 | 0.681 | 0.0052 | 0.09  | ≈ base; rep-penalty not the lever |
| pg2_base          | 0.000 | 0.716 | 0.649 | 0.0032 | 0.09  | reference |
| if1_partial       | 0.716 | 0.730 | 0.702 | 0.0029 | 0.64* | 50% pinned → comp pulled natural |
| evo_order_entropy | 0.000 | 0.736 | 0.630 | 0.0020 | 0.81* | comp ≈ evo_base; length is the tell |
| evo_base          | 0.000 | 0.746 | 0.573 | 0.0019 | 0.81* | **tiny JSD; detectability is length, not comp** |
| sap_t68           | 0.000 | 0.762 | 0.766 | 0.0057 | 0.07  | M-start dominates NB-Full (+0.17) |
| sap_iter          | 0.000 | 0.762 | 0.776 | 0.0068 | 0.07  | ≈ sap_t68; iteration doesn't move comp |
| mpnn_partial      | 0.707 | 0.783 | 0.792 | 0.0047 | 0.07  | 50% pinned → less detectable than mpnn base |
| evo_temp08        | 0.000 | 0.858 | 0.760 | 0.0128 | 0.81* | **lower T ⇒ sharper, more detectable comp** |
| if1_t68           | 0.414 | 0.841 | 0.847 | 0.0081 | 0.61* | E/A/V enriched |
| esm3_t710         | 0.474 | 0.945 | 0.918 | 0.0179 | 0.41* | E/K/S signature, temp-robust |
| esm3_fewsteps     | 0.477 | 0.942 | 0.925 | 0.0198 | 0.45* | 8 steps ≈ default; no evasion gain |
| esm3_condtrack    | 0.488 | 0.955 | 0.935 | 0.0192 | 0.45* | SS8 conditioning doesn't hide comp |
| mpnn_t35          | 0.000 | 0.957 | 0.911 | 0.0239 | 0.07  | charged (E/K) + P enrichment |
| mpnn_v002         | 0.438 | 0.959 | 0.912 | 0.0276 | 0.07  | low train-noise |
| mpnn_bbnoise      | 0.000 | 0.957 | 0.915 | 0.0229 | 0.07  | inference bb_noise=0.2 ≈ base |
| mpnn_v030         | 0.000 | 0.985 | 0.948 | 0.0378 | 0.07  | **high train-noise ⇒ most detectable** |

`*` = length distribution significantly ≠ natural (KS p<0.01).

## Identity-to-natural (de-novo labelling guard) — CLEAN

- **Zero sequences, any cell, exceed 0.90 identity** to any of 430,760 natural
  proteins. No "natural-with-a-few-substitutions" contamination anywhere.
- De-novo/unconditional cells (all ProtGPT2, all EvoDiff) sit at **median
  near_nat_id = 0.000** — no natural homolog over ≥80% length. Cleanest.
- Inverse-fold-native (esm3, if1_t68, mpnn_v002, sap) land mid-band (~0.41–0.49
  median, max ≤0.79) — plausible homologs, not copies.
- Partial-redesign cells high *as designed*: if1_partial 0.716 / mpnn_partial
  0.707 median, capping 0.86/0.83 — still below the copy threshold.

## Dial / protocol conclusions

1. **ProtGPT2 `top-k=0` (full distribution) is the most natural unconditional
   setting** (NB-AA 0.573 vs 0.716 base). The top-k truncation itself is a
   detectable fingerprint. Repetition penalty is *not* a lever (reppen_off ≈ base).
2. **EvoDiff composition is essentially natural** (JSD 0.0019, smallest of all
   cells). Its apparent detectability is almost entirely the **length draw** —
   fix `Q(L)` to match natural and EvoDiff should become very hard. Lowering
   temperature (0.8) *hurts* — sharper sampling → more model-characteristic comp.
3. **ProteinMPNN is the most detectable family**, driven by charged-residue
   (E/K) over-enrichment, and it scales with **training noise**: v030 (0.20 Å)
   worst (NB-AA 0.985, JSD 0.038) > v002/v020 (~0.959). Inference-time
   `backbone_noise` (0.2) does not help. → prefer low-noise weights; MPNN comp
   needs correction regardless.
4. **ESM-3 has a robust E/K/S composition signature** (~0.95 AUROC) that
   survives temperature, step-count, and SS8 conditioning changes. No knob
   tested hides it. → ESM-3 either needs comp post-correction or is a
   low-priority generator for evasion-hardening.
5. **Partial redesign (50% pinned) lowers detectability** (mpnn 0.957→0.783,
   if1 0.841→0.730) **at the cost of raising identity-to-natural to ~0.71** —
   the direct composition/identity tradeoff. Useful as a tunable "difficulty"
   axis, not as a de-novo source.
6. **SaProt** iterate-vs-single-pass makes no composition difference; its main
   tell is M-start (construct artifact, removable).

## Caveats / what this is NOT

- These are **cheap statistical baselines**, not the production detector. They
  establish composition-level separability and the dial ordering, not the
  ceiling. Cells that look natural here (pg2_fulldist, evo_scaffold, EvoDiff
  after a length fix) still need an **embedding-space** check — a generator can
  match composition yet carry higher-order fingerprints.
- M-start and length confounds inflate NB-Full/ranking; see the box up top.

## ESM-2 650M embedding probe (authoritative detectability)

Run 2026-11-09 on the Spark, `esm2_t33_650M_UR50D`, logistic probe, 5-fold CV,
symmetric trim N-10/C-5, vs 3,000 naturals across 3 strata. Report:
`esm2_probe_report.txt`.

**Headline: no cell is natural in embedding space.** Every cell is
≥0.86 AUROC trimmed; the most natural-like is pg2_primed at 0.861, the worst
mpnn_v030 at 0.999. Trimming barely moves any number vs full-length, so the
signal is genuine sequence content, not the M-start/terminal shortcut.

**The decisive column is "Trim + AA/Norm-Residualized"** — it projects out
20-AA composition + length + L2-norm, leaving only *higher-order* structure. It
splits the generators into two kinds, and this **reverses the cheap-classifier
story**:

| cell | trimmed AUROC | residualized AUROC | signal type |
|---|---|---|---|
| evo_temp08    | 0.917 | **0.564** | almost purely composition |
| esm3_fewsteps | 0.979 | 0.601 | almost purely composition |
| esm3_condtrack| 0.992 | 0.616 | almost purely composition |
| mpnn_v030     | 0.999 | 0.622 | composition (bulk) |
| evo_base      | 0.967 | 0.635 | mostly composition |
| mpnn_v002     | 0.989 | 0.647 | mostly composition |
| if1_t68       | 0.930 | 0.622 | mostly composition |
| mpnn_t35      | 0.996 | 0.694 | composition + some order |
| mpnn_partial  | 0.933 | 0.759 | mixed |
| pg2_fulldist  | 0.872 | 0.759 | **higher-order** |
| pg2_primed    | 0.861 | 0.785 | **higher-order** |
| sap_iter      | 0.925 | 0.788 | **higher-order** |
| pg2_base      | 0.900 | 0.799 | **higher-order** |
| sap_t68       | 0.951 | 0.805 | **higher-order** |
| evo_scaffold  | 0.882 | **0.837** | **higher-order (strongest)** |
| pg2_reppen_off| 0.934 | 0.845 | **higher-order (strongest)** |

**Interpretation — this is the key insight of the pilot:**
- **The cheap-detector "winners" are the embedding-detector problems.**
  pg2_fulldist and evo_scaffold looked most natural to composition classifiers
  (NB-AA ~0.50–0.57), yet they carry the *strongest* composition-independent
  ESM-2 signal (residualized 0.76 / 0.84). ProtGPT2 (AR LM) and the scaffold
  protocol hide their fingerprint from composition but wear it plainly in
  sequence-order statistics ESM-2 reads.
- **MPNN and ESM-3 are the mirror image:** trivially caught on composition
  (E/K enrichment), but once composition is removed they fall toward coin-flip
  (0.60–0.65). An adversary who composition-corrects MPNN/ESM-3 output would
  beat a cheap detector and substantially weaken an embedding one; the same
  trick does little for ProtGPT2/scaffold.

**Generalization (Leave-One-Model-Out, train on the others, test held-out):**
hardest-to-catch-when-unseen are evo_scaffold (0.766), if1_partial (0.783),
pg2_fulldist (0.792), pg2_primed (0.795); residualized LOMO worst are
if1_partial (0.659), mpnn_partial (0.694), evo_temp08 (0.699). → these cells
most need explicit coverage in the production training set; a detector not
trained on them generalizes there worst.

**Specificity risk (real, flag for detector design):** §2b trains the probe on
Pre-2021 in-dist natural only, then scores *unseen natural* strata. Natural
specificity on **DarkMatter metagenomic** drops to 67–73% for the ProtGPT2 /
EvoDiff cells (pg2_fulldist 66.9%, pg2_base 68.1%, evo_scaffold 72.5%) — i.e. a
Swiss-Prot-anchored detector wrongly flags ~1/3 of genuine dark-matter proteins
as synthetic. The production detector **must** carry temporal + dark-matter
naturals in its natural class or its real-world false-positive rate will be
poor. (The §2b AUROC column is `nan` — single-class test set, a script
artifact; the specificity percentages are the usable signal.)

## Bottom line for the production grid

1. **Build the detector on ESM-2 (or better) embeddings, not composition.** A
   composition detector is fooled by exactly the de-novo cells we care about
   (ProtGPT2, scaffold).
2. **Two adversary axes to harden against:** composition skew (MPNN/ESM-3) and
   sequence-order fingerprints (ProtGPT2/scaffold/SaProt). The residualized
   column is the composition-corrected-adversary floor; keep it as the metric.
3. **Prioritize coverage** of evo_scaffold / if1_partial / pg2 cells in training
   (worst LOMO generalization).
4. **Natural class must span strata** (in-dist + temporal + dark-matter) to fix
   the specificity hole.
5. **Prune candidates:** evo_temp08, esm3 (all three), mpnn (all variants) are
   composition-redundant with each other and trivially caught — keep one
   representative each rather than the full sweep. The information-rich,
   hard-detection cells to carry forward are the ProtGPT2 family, evo_base,
   evo_scaffold, if1/mpnn_partial, and SaProt.
