# v2.7 Cross-Fit Dual-Head Ensemble LoRA Shootout (`188d logit2` vs `192d all6`, Fold 0)

## Motivation
Diagnosis of `round2/ablation_v2_7_fullhead/` identified 4 concrete root causes behind Stage-B LoRA losing to frozen 3-seed `192d head16_ens` (`0.7300` CB / `0.7141` LgN / `0.6604` Clean W5.5):
1. **Same-data dead zone:** Stage A and Stage B trained on identical naturals, leaving natural-tail gradients dead in Stage B.
2. **Single-seed handicap (`-0.0196`):** Stage-B LoRA started from 1 Stage-A seed (`0.7104`) and climbed `+0.0135` to `0.7239`, while `head16_ens` got `+0.0196` from 3-seed ensembling.
3. **Asymmetric `oob_anchor` `tau_syn` ratchet:** Ratcheting `tau_syn` up (`+4.09 -> +5.68`) each epoch while locking `tau_nat` at `+4.09` inflated `Nat q99` to `+6.55` and drove `TrLoss` upward.
4. **Unsigned-norm homolog shortcut (`7.31x`):** Inspection of `192d` Stage-A `in_proj` weights showed `margin_lp` (`2.60`) and `rank_mass` (`2.53`) are the #2 and #3 strongest features overall, while the 4 unsigned hidden norms (`off24=0.49`, `norm24=0.46`, `off33=0.82`, `norm33=0.99`) are weak in Stage A yet blew up Sec 3b Homolog FP ratio to `7.31x` under LoRA.

## Experimental Design (2 Parallel Arms on 2× A100, Shared Raw+L12 Cache)
- **Full natural pool (`--use-all-aux-nat`):** Preserves identical balanced `oob_val` carving (~2,604 before `<25%-ID` filter), unlocking all ~6k remaining aux naturals (~31.5k Fold-0 naturals + 40.1k synthetics).
- **2-way cluster-aware cross-fit (`--stage-b-crossfit`):** Partitions canonical naturals and synthetics (`mmseqs easy-linclust 30%-ID`, stratified 50/50 per stratum & cell, parents+crops together) into `S0` and `S1`. Trains 3-seed frozen `Head_A` on `S0` and 3-seed frozen `Head_B` on `S1`, then trains ONE shared `r=16 QKV+FFN` ESM-2 LoRA backbone across 100% of `S0 ∪ S1` routing `S1 -> Head_A` and `S0 -> Head_B`. Eval averages all 6 frozen heads (`0.5 * Head_A + 0.5 * Head_B`).
- **Locked threshold (`--stage-b-tau-mode frozen`):** Anchors `tau_syn == tau_nat == live_init_oob_q985` before epoch 1 with zero upward ratchet.
- **Arm 1 (`logit2_188d/`, GPU 0):** `--legacy-scalar-mode logit2` (`188d`: L12+L24+L33 + `margin_lp/3` + `rank_mass`, zero unsigned norms).
- **Arm 2 (`all6_192d/`, GPU 1):** `--legacy-scalar-mode all6` (`192d`: L12+L24+L33 + all 6 legacy scalars).

## Provenance & Scripts
- Launcher: `vast/v27_crossfit_run.sh`
- Remote worker: `vast/v27_crossfit_remote.sh`
- Core code: `round2/detector_head_v2_7.py`, `round2/l12_cache_v2_7.py`, `round2/train_lora_detector_v2_7.py`
- Run command: `with-secret vastai_api_key -- /home/iodide/projects/pangram-bio/vast/v27_crossfit_run.sh`
