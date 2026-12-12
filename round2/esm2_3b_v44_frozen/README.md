# ESM-2 3B (`esm2_t36_3B_UR50D`) `v4.4` Frozen Multi-Layer Detector (`round2/esm2_3b_v44_frozen/`)

## Provenance & Inputs
- **Dataset / Split:** `round2/v4_split/` (`version = v4.4`, `split_sha256 = cbdd01a5dedb3ea1af9c770485ee83ab41ca97f992ef5ba0ae4eac469720715d`, `oob_shards = 1`).
- **Backbone:** Official `fair-esm` `esm2_t36_3B_UR50D` (`36` layers, `d_model = 2560`, `40` heads, SDPA-patched, `bf16` CUDA with FP32 RoPE `inv_freq`, MLM `lm_head`).
- **Training & Aggregation Script:** [`round2/train_esm2_3b_v44_frozen.py`](/home/iodide/projects/pangram-bio/round2/train_esm2_3b_v44_frozen.py)
- **Unit & Parity Tests:** [`round2/test_esm2_3b_v44.py`](/home/iodide/projects/pangram-bio/round2/test_esm2_3b_v44.py)
- **Vast.ai Runner (`plm-esm2-3b-v44`):** [`vast/esm2_3b_v44_run.sh`](/home/iodide/projects/pangram-bio/vast/esm2_3b_v44_run.sh) (config: [`vast/esm2_3b_v44_config.sh`](/home/iodide/projects/pangram-bio/vast/esm2_3b_v44_config.sh), remote: [`vast/esm2_3b_v44_remote.sh`](/home/iodide/projects/pangram-bio/vast/esm2_3b_v44_remote.sh), teardown: [`vast/esm2_3b_v44_teardown.sh`](/home/iodide/projects/pangram-bio/vast/esm2_3b_v44_teardown.sh))

## Configuration (Apples-to-Apples with `esm2_v44_head_export`, `progen3_3b_v44_frozen`, & `esmc_600m_v44_frozen`)
- **Stage 1 (Fold 0):** Greedy 1→2→3 layer selection over 8 fractional depths `L6, L13, L20, L26, L30, L33, L35, L36` (`raw_pcs`, 32 PCs/layer, 2 seeds, `stage1_k_basis = 72`, `basis_n_nat = 1200` `Pre2021_InDist` naturals matching ESMC-600M's protocol, `basis_exclude_folds = (0,)`).
- **Stage 2:** Strict fold-local `basis_exclude_folds = (fi,)` `pc64__logit2` (`d_in = 222`, `d_model = 128`, `146,693` trainable params, 3 seeds/fold) + self-contained checkpoints (`preprocessor` + `oob_calibration` + `seed_state_dicts`).
- **Pilot scope:** Fold `0` main + `loao_Dayhoff,loao_EvoDiff` anti-overfit gate.

## Outputs
- `stage1_greedy/stage1_greedy_summary.json`, `factorial_report.txt`, `factorial_summary.json`, `oof_predictions_head_2x2.tsv` (tracked); `main/`, `gen/`, `checkpoints/` (gitignored).
