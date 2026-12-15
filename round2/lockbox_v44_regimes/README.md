# ProteinLens v4.4 Option-3 Held-Out Regimes & Length-Extrapolation Lockbox

## Purpose & Pre-Registration
Prospective, strictly leak-free held-out benchmark evaluating all frozen `v4.4` classifiers (all 7 five-fold arms + the **`0.7972` 5-Way SOTA** and legacy 5-Way ensembles) under **unseen decoding regimes, partial-redesign / infilling hybrids, and `>500 aa` length extrapolation** (`[501..1000]` aa).

All natural controls, templates, ensemble weights (`20% ESM2_3B_Fr + 25% ESM2_3B_LoRA_r4 + 15% ProGen3_3B_Fr + 20% ESMC_600M_Fr + 20% ESMC_600M_LoRA_r8`), and operating-point thresholds (`v4.4` OOF balanced `q99`/`q98`) are cryptographically frozen in [`preregistered_spec.json`](preregistered_spec.json) **before** generating or scoring any fresh synthetic sequence.

## Hygiene & Zero-Leakage Guarantees
Every natural control, clean pilot sequence, AFDB template, infill donor, and freshly generated synthetic sequence is screened via MMseqs2 (`--alignment-mode 3`, `fident >= 0.25`, `max(qcov, tcov) >= 0.30`, `e <= 5e-2`) against:
1. All `107,331` active `v4.4` sequences (`split_sha256 = cbdd01a5dedb3ea1...`, `-s 7.5`)
2. Symmetrically against `viral_ref_sprot_clean.fasta` (`-s 7.5`) and `viral_ref_large_nr90.fasta` (`-s 5.7`)

Natural evaluation sets and structure/infill template pools are internally `<30%`-ID clustered and strictly disjoint from one another.

## Contents
- **Natural controls:**
  - `nat_inrange_50_500.fasta` (`3,000`: `1,000` each `Pre2021_InDist`, `Post2021_Temporal`, `DarkMatter_Metagenomic`)
  - `nat_long_501_1000.fasta` (`1,500` Swiss-Prot: `500` each `501–650`, `651–800`, `801–1000` aa)
- **Track 1 (`$0` existing):** `pilot_clean_lt25.fasta` — strict `<25%`-ID non-viral subset of the 19 untouched Round-2 `sequences_pilot/` ablation cells
- **Track 2 (10 fresh `[50..500]` aa regime cells, `N=300`/cell):**
  - Unseen decoding (`8`): `progen3_762m_{lowT,highT}`, `progen2_large_{lowT,highT}`, `rita_xl_lowT`, `dplm_650m_fewsteps`, `mpnn_fresh_t01`, `esm_if1_fresh_t02`
  - 50% hybrid / partial redesign (`2`): `progen3_762m_prefix50`, `mpnn_fresh_partial50`
- **Track 3 (6 fresh `>500 aa` cells in `[501..950]` aa, `N=300`/cell):**
  - `long_progen3_762m`, `long_progen2_large`, `long_protgpt2`, `long_dplm_650m`, `long_mpnn_struct`, `long_esm_if1_struct`
  - Evaluated under BOTH shipped **`MAX_LEN=512`** truncation AND un-truncated **`MAX_LEN=1022`** full-length RoPE pooling

## Reproduction
```bash
# 1. Local CPU inputs & pre-registered spec (0 GPU, 0 secrets)
.venv/bin/python -u round2/build_lockbox_v44_regimes_inputs.py --threads 16
.venv/bin/python -u round2/test_lockbox_v44_regimes.py

# 2. Vast.ai 1x H100 generation + post-gen hygiene + full 7-arm/5-Way evaluation (~1.5h)
with-secret vastai_api_key -- vast/lockbox_v44_regimes_run.sh
```
