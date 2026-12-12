# ESM-2 3B (`esm2_t36_3B_UR50D`) `v4.4` All-Layer (`L1..36`) Attention-Only rsLoRA (`round2/esm2_3b_v44_lora/`)

## Provenance & Inputs
- **Dataset / Split:** `round2/v4_split/` (`version = v4.4`, `split_sha256 = cbdd01a5dedb3ea1af9c770485ee83ab41ca97f992ef5ba0ae4eac469720715d`, `oob_shards = 1`).
- **Backbone:** Official `fair-esm` `esm2_t36_3B_UR50D` (`36` layers, `d_model = 2560`, `40` heads, SDPA-patched, `bf16` CUDA with FP32 RoPE `inv_freq`).
- **Training & Aggregation Script:** [`round2/train_esm2_3b_v44_lora.py`](/home/iodide/projects/pangram-bio/round2/train_esm2_3b_v44_lora.py)
- **Unit & Parity Tests:** [`round2/test_esm2_3b_v44.py`](/home/iodide/projects/pangram-bio/round2/test_esm2_3b_v44.py)
- **Vast.ai Runner (`plm-esm2-3b-v44`):** [`vast/esm2_3b_v44_run.sh`](/home/iodide/projects/pangram-bio/vast/esm2_3b_v44_run.sh)

## Configuration (Apples-to-Apples with `esm2_v44_lora_all33` & `esmc_600m_v44_lora`)
- **Stage A:** Multi-GPU frozen `H_last` (`L36`) summary extraction + 3-seed `UniversalPangramReadout` (`d_emb = 2560`, `7,680` params, `lp_epochs = 24`, `lp_wd = 0.03`, `eos_weight = 0.35`, exact `w_gate == 0` LP-FT equivalence).
- **Stage B:** Attention-only (`q_proj, k_proj, v_proj, out_proj`, strictly zero FFN `fc1/fc2` or LayerNorm adapters) rsLoRA across **all 36 layers (`L1..36`)**, comparing **`r = 4`** (`2.95M` params, param-matched to `ESM-2 650M r=8`) and **`r = 8`** (`5.90M` params, param-matched to `ESMC-600M r=16`), `alpha = 4√r`, `lr = 2.8e-4` (`0.75×` on bottom-1/3 `L1..12`), `head_lr = 5.0e-5`, `wd = 0.05`, `effective_batch_size = 256` (`micro_bs = 16`, `ckpt_every_n = 4`), `4` epochs main / `3` gen, WiSE-FT grid, self-contained checkpoints, and full 5-way SOTA vs replacement vs 6-way/7-way OOB-Z comparison.
- **Pilot scope:** 1-wave 4-GPU Fold `0` pilot (`main_r8`, `main_r4`, `gen_r8_loao_Dayhoff`, `gen_r8_loao_EvoDiff`).

## Outputs
- `sweep_report.txt`, `sweep_summary.json`, `oof_predictions_esm2_3b_lora_v44.tsv` (tracked); `lp_inits/`, `lp/`, `lora/`, `checkpoints/` (gitignored).
