# ESMC-600M (`biohub/ESMC-600M`) `v4.4` All-Layer (`L1..36`) Attention-Only rsLoRA (`round2/esmc_600m_v44_lora/`)

## Provenance & Inputs
- **Dataset / Split:** `round2/v4_split/` (`version = v4.4`, `split_sha256 = cbdd01a5dedb3ea1af9c770485ee83ab41ca97f992ef5ba0ae4eac469720715d`, `oob_shards = 1`).
- **Backbone:** Pure-PyTorch `ESMCBackbone` loading `biohub/ESMC-600M/model.safetensors` (`strict=True`; 36 layers, `d_model = 1152`, 18 heads, QK-LayerNorm, RoPE, SwiGLU).
- **Training & Aggregation Script:** [`round2/train_esmc_v44_lora.py`](/home/iodide/projects/pangram-bio/round2/train_esmc_v44_lora.py)
- **Unit & Parity Tests:** [`round2/test_esmc_v44.py`](/home/iodide/projects/pangram-bio/round2/test_esmc_v44.py)
- **Vast.ai Runner (`plm-esmc-v44`):** [`vast/esmc_v44_run.sh`](/home/iodide/projects/pangram-bio/vast/esmc_v44_run.sh)

## Configuration (Apples-to-Apples with `round2/esm2_v44_lora_all33/`)
- **Stage A:** Single-pass length-sorted frozen `H_last` (`L36`) summary extraction + 3-seed `UniversalPangramReadout` (`d_emb = 1152`, `lp_epochs = 24`, `lp_wd = 0.03`, `eos_weight = 0.35`, exact `w_gate == 0` LP-FT equivalence).
- **Stage B:** Attention-only (`q_proj, k_proj, v_proj, o_proj`, strictly zero SwiGLU/FFN/LayerNorm adapters) rsLoRA across **all 36 layers (`L1..36`)**, `r = 8` (`alpha = 4√8 = 11.314`, `2,654,208` trainable LoRA params), `lr = 2.8e-4` (`0.75×` on bottom-1/3 `L1..12`, `head_lr = 5.0e-5`, `head_wd = 0.03`, `wd = 0.05`), `effective_batch_size = 256` (`micro_bs = 16`, `ckpt_every_n = 0`), `4` epochs main (`3` gen), WiSE-FT grid, self-contained checkpoint export (`oob_calibration` embedded), and full 4-way/5-way cross-paradigm OOB-Z comparison against `ESM2_Fr`, `ESM2_LoRA_r8`, `ProGen3_Fr`, and `ESMC_Fr`.
- **Completed scope:**
  - **Fold-0 Rank Sweep (`r = 4, 8, 16, 32` + `loao_Dayhoff`, `loao_EvoDiff`)** via [`vast/esmc_v44_opt1_run1.sh`](/home/iodide/projects/pangram-bio/vast/esmc_v44_opt1_run1.sh).
  - **Full 5-Fold CV (`Folds 0..4`) + all 6 Fold-0 generalization protocols** (`LOAO-4` + `lofo_esm_lineage_strict` + `lofo_progen_lineage_strict`) for both **`r = 8`** (`0.7472 ± 0.0054`, `LOAO-4 = 0.6412`) and **`r = 16`** (`0.7449 ± 0.0039`, `LOAO-4 = 0.6433`) via [`vast/esmc_v44_opt1_run2.sh`](/home/iodide/projects/pangram-bio/vast/esmc_v44_opt1_run2.sh).
  - **Full 5-Fold 5-Way SOTA (`5Way_20_25_15_20_20`):** `0.7823` All-31 CB pAUC@2%, `0.7546` Neutral-19, `0.7617` Non-ESM-23, `59.49%` TPR@1%(bal), `50.97%` TPR@1%(maxS), `2.57%` DarkFPR.

## Outputs
- `sweep_report.txt`, `sweep_summary.json`, `oof_predictions_esmc_lora_v44.tsv` (tracked); `lp_inits/`, `lp/`, `lora/`, `checkpoints/` (gitignored).
