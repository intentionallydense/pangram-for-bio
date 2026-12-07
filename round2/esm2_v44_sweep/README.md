# ESM-2 650M `v4.4` Architecture & Rank Sweep (`round2/esm2_v44_sweep/`)

## Provenance & Inputs
- **Dataset / Split:** `round2/v4_split/` (`version = v4.4`, `split_sha256 = cbdd01a5dedb3ea1af9c770485ee83ab41ca97f992ef5ba0ae4eac469720715d`, `107,331` active rows, `oob_shards = 1`).
- **Training & Aggregation Script:** [`round2/train_esm2_v44_sweep.py`](/home/iodide/projects/pangram-bio/round2/train_esm2_v44_sweep.py)
- **Unit & End-to-End Parity Tests:** [`round2/test_esm2_v44_sweep.py`](/home/iodide/projects/pangram-bio/round2/test_esm2_v44_sweep.py)
- **Vast.ai 4-GPU Runner:** [`vast/esm2_v44_sweep_run.sh`](/home/iodide/projects/pangram-bio/vast/esm2_v44_sweep_run.sh) (config: [`vast/esm2_v44_sweep_config.sh`](/home/iodide/projects/pangram-bio/vast/esm2_v44_sweep_config.sh), remote: [`vast/esm2_v44_sweep_remote.sh`](/home/iodide/projects/pangram-bio/vast/esm2_v44_sweep_remote.sh), teardown: [`vast/esm2_v44_sweep_teardown.sh`](/home/iodide/projects/pangram-bio/vast/esm2_v44_sweep_teardown.sh))

## Conditions (Pass 1)
1. **Frozen multi-layer `188d` (`L12 + L24 + L33 + logit2`, 0 `x_global`, 0 unsigned norms) `V27CleanPerTokenDetector` heads:**
   - `d_model=128`: single seeds (`s0..s2`) + 3-seed ensemble (`head188_d128_ens3`)
   - `d_model=256`: single seeds (`s0..s2`) + 3-seed ensemble (`head188_d256_ens3`)
   - Scope: **All 5 folds (`0..4`)** + **9 Fold-0 generalization protocols** (`loao_PoET-2`, `loao_EvoDiff`, `loao_Dayhoff`, `loao_ProtMamba`, `lofo_esm_lineage_strict`, `lofo_structure_strict`, `lofo_ssm_strict`, `lofo_diffusion_strict`, `loco_homolog_strict`).
2. **Frozen `H_last` (`L33`) `UniversalPangramReadout` (`3.8k` params, `pooled_plus_eos`):**
   - `pangram_lp_ens3` baseline + OOB-selected LP-init checkpoints saved under `lp_inits/` for all 5 folds and Fold-0 gen protocols.
3. **Pangram-style Attention-Only LoRA (`q_proj, k_proj, v_proj, out_proj`, 0 FFN, upper layers `12..33`, `alpha = r` so `scaling = 1.0`, LP-FT + OOB-anchored `StratumNatQuantileTracker` + WiSE-FT grid):**
   - Ranks: `r = 2, 4, 8` (`lora_r{2,4,8}_{bestep,bestwise}`)
   - Scope (Pass 1): **Folds `0, 1`** (3 epochs) + **Fold-0 4-arch LOAO (`PoET-2, EvoDiff, Dayhoff, ProtMamba`) + `lofo_esm_lineage_strict`** (2 epochs).
   - Pass 2 extension command (reuses saved `lp_inits/` and merges into the same report):
     ```bash
     with-secret vastai_api_key -- /home/iodide/projects/pangram-bio/vast/esm2_v44_sweep_run.sh \
       --phase lora --lora-folds 2,3,4 --lora-gen-protocols "" --lora-ranks 2,4,8
     ```

## Expected Outputs
- `sweep_report.txt` — Human-readable full 5-fold, matched Fold 0+1, single-seed vs 3-seed, LoRA spectrum/WiSE-FT, Fold-0 generalization, and subgroup/Nat12k-vs-Aux26/crop audit tables.
- `sweep_summary.json` — Structured metrics, config, provenance, per-cell scores, and WiSE-FT curves.
- `oof_predictions_esm2_v44.tsv` — Per-sequence OOF test logits across all evaluated folds and conditions.
- `heads/`, `lp_inits/`, `lora/`, `checkpoints/` — Resumable per-job artifacts stamped with `split_sha256`.
