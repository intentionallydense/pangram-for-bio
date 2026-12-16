# ProteinLens v4.4 Option-1 Unseen-Generator Lockbox

## Purpose & Pre-Registration
Prospective zero-shot evaluation of our frozen **5-Way SOTA (`0.7972` 5-fold CV)** across **8 high-impact, open-weight unseen protein generators** (zero overlap with all 31 `v4.4` training cells), spanning 6 distinct generative paradigms:
1. `boltzgen_denovo` (`boltzgen/boltzgen-1`: MIT all-atom co-diffusion + BoltzIF Pairformer inverse folding)
2. `soluble_mpnn` (`dauparas/LigandMPNN` `solublempnn_v_48_020`: Baker Lab *Nature Methods* 2025 wet-lab standard)
3. `ligand_mpnn` (`dauparas/LigandMPNN` `ligandmpnn_v_32_010_25`: all-atom context-aware inverse folding)
4. `frame2seq` (`dakpinaroglu/Frame2seq`: Kortemme Lab one-shot invariant-point MLM inverse folding)
5. `prostt5_invfold` (`Rostlab/ProstT5`: bilingual T5 encoder-decoder translating Foldseek 3Di -> AA)
6. `proteinglm_3b_clm` (`proteinglm/proteinglm-3b-clm`: Tsinghua/BioMap *Nature Methods* 2025 3B GLM-AR)
7. `profam_1_homolog` (`judewells/ProFam-1`: Basecamp Research 2025 Llama family LM on 320 held-out `<25%`-ID Swiss-Prot families)
8. `progen3_3b` (`Profluent-Bio/progen3-3b`: 4x unseen scale + self-family stress test vs our `ProGen3-3B` detector arm)

## Dual Reporting (Zero Hidden Survivorship Bias)
Every generator is evaluated against the sealed `3,000` `<25%`-ID natural controls (`nat_inrange_50_500.fasta`) under **both**:
- **`RAW_NONVIRAL`:** all valid non-viral generated sequences (exact-deduped; measures true unfiltered generator detectability without `<25%`-ID survivorship bias)
- **`CLEAN_LT25`:** strictly `<25%`-ID to all `107,331` `v4.4` sequences (zero remote-homolog overlap with training)
