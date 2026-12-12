# ESMC-600M (`biohub/ESMC-600M`) `v4.4` Frozen Multi-Layer Detector (`round2/esmc_600m_v44_frozen/`)

## Provenance & Inputs
- **Dataset / Split:** `round2/v4_split/` (`version = v4.4`, `split_sha256 = cbdd01a5dedb3ea1af9c770485ee83ab41ca97f992ef5ba0ae4eac469720715d`, `oob_shards = 1`).
- **Backbone:** Pure-PyTorch `ESMCBackbone` loading `biohub/ESMC-600M/model.safetensors` (`strict=True`, 476 tensors; 36 layers, `d_model = 1152`, 18 heads, QK-LayerNorm, RoPE, SwiGLU, MLM `lm_head`).
- **Training & Aggregation Script:** [`round2/train_esmc_v44_frozen.py`](/home/iodide/projects/pangram-bio/round2/train_esmc_v44_frozen.py)
- **Unit & Parity Tests:** [`round2/test_esmc_v44.py`](/home/iodide/projects/pangram-bio/round2/test_esmc_v44.py)
- **Vast.ai Runner (`plm-esmc-v44`):** [`vast/esmc_v44_run.sh`](/home/iodide/projects/pangram-bio/vast/esmc_v44_run.sh) (config: [`vast/esmc_v44_config.sh`](/home/iodide/projects/pangram-bio/vast/esmc_v44_config.sh), remote: [`vast/esmc_v44_remote.sh`](/home/iodide/projects/pangram-bio/vast/esmc_v44_remote.sh), teardown: [`vast/esmc_v44_teardown.sh`](/home/iodide/projects/pangram-bio/vast/esmc_v44_teardown.sh))

## Configuration (Apples-to-Apples with `esm2_v44_head_export` & `progen3_3b_v44_frozen`)
- **Stage 1 (Fold 0):** Greedy 1→2→3 layer selection over 8 fractional depths `L6, L13, L20, L26, L30, L33, L35, L36` (`raw_pcs`, 32 PCs/layer, 2 seeds, `stage1_k_basis = 72`, `basis_exclude_folds = (0,)`).
- **Stage 2:** Strict fold-local `basis_exclude_folds = (fi,)` `pc64__logit2` (`d_in = 222`, `d_model = 128`, 3 seeds/fold) + self-contained checkpoints (`preprocessor` + `oob_calibration` + `seed_state_dicts`).
- **Completed scope:** Full 5-fold CV (`Folds 0..4`, winning triplet `L6+L35+L36_pc64__logit2`: `0.7449 ± 0.0071` CB pAUC@2%, `52.01%` TPR@1%, `2.08%` DarkFPR) + all 7 Fold-0 generalization protocols (`LOAO-4 = 0.6287`, `lofo_esm_lineage_strict = 0.6507`, `lofo_progen_lineage_strict = 0.7282`, `loco_homolog_strict = 0.5422`). Preset launcher: [`vast/esmc_v44_opt1_run1.sh`](/home/iodide/projects/pangram-bio/vast/esmc_v44_opt1_run1.sh).

## Outputs
- `stage1_greedy/stage1_greedy_summary.json`, `factorial_report.txt`, `factorial_summary.json`, `oof_predictions_head_2x2.tsv` (tracked); `main/`, `gen/`, `checkpoints/` (gitignored).
