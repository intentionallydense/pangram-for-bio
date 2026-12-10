# ProGen3-3B (`Profluent-Bio/progen3-3b`) `v4.4` All-Layer (`L1..24`) Attention-Only rsLoRA (`round2/progen3_3b_v44_lora/`)

## Provenance & Inputs
- **Dataset / Split:** `round2/v4_split/` (`version = v4.4`, `split_sha256 = cbdd01a5dedb3ea1af9c770485ee83ab41ca97f992ef5ba0ae4eac469720715d`, `oob_shards = 1`).
- **Backbone:** `Profluent-Bio/progen3-3b` (3B total / ~800M active Sparse-MoE causal AR, 24 layers, `d_model = 1280`, 16 heads, RoPE, native `1...2` / `2...1` bidirectional orientation).
- **Training & Aggregation Script:** [`round2/train_progen3_v44_lora.py`](/home/iodide/projects/pangram-bio/round2/train_progen3_v44_lora.py)
- **Unit & Parity Tests:** [`round2/test_progen3_v44_lora.py`](/home/iodide/projects/pangram-bio/round2/test_progen3_v44_lora.py)
- **Vast.ai Runner (`plm-progen3-v44-lora`):** [`vast/progen3_v44_lora_run.sh`](/home/iodide/projects/pangram-bio/vast/progen3_v44_lora_run.sh)

## Configuration (Apples-to-Apples with `round2/esm2_v44_lora_all33/`)
- **Stage A:** Bidirectional frozen `H_last` summary extraction (`0.5*(N->C + C->N)` with pooled bidirectional natural AA stats) + 3-seed `UniversalPangramReadout` (`lp_epochs = 24`, `lp_wd = 0.03`, `eos_weight = 0.35`, exact `w_gate == 0` LP-FT equivalence).
- **Stage B:** Attention-only (`q_proj, k_proj, v_proj, o_proj`, strictly zero MoE/FFN/router adapters) rsLoRA across **all 24 layers (`L1..24`)**, `r = 8` (`alpha = 4√8 = 11.314`, `1,966,080` trainable LoRA params), `lr = 2.8e-4` (`0.75×` on bottom-1/3 `L1..8`, `head_lr = 5.0e-5`, `head_wd = 0.03`, `wd = 0.05`), `rev_prob = 0.5` (pair-synced `N->C` / `C->N` per epoch), `bidirectional_eval = True`, `effective_batch_size = 256` (`micro_bs = 16`), `4` epochs main (`3` gen), WiSE-FT grid, and self-contained checkpoint export (`oob_calibration` embedded).

## Outputs
- `sweep_report.txt`, `sweep_summary.json`, `oof_predictions_progen3_lora_v44.tsv` (tracked); `lp_inits/`, `lp/`, `lora/`, `checkpoints/` (gitignored).

## Fold-0 Pilot Results (1× H200 NVL, 1h 10m, ~$3.95)
- **Pre-flight parity:** Exact `N→C` / `C→N` token parity with `ProGen3BatchPreparer`, `0.00e+00` hidden-state diff vs `ProGen3ForCausalLM`, `26.73 GB` peak VRAM, finite LoRA grads `L1..24`, zero MoE grads.
- **Standalone Fold 0 (`CB pA2(bal)` / `TPR@1(bal)` / `TPR@1(maxS)` / `DarkFPR`):**
  - `pangram_lp_ens3` (`L24` bidir): `0.6446` / `31.53%` / `26.16%` / `1.81%`
  - `lora_r8_bestep` (`ep4`): `0.6640` / `36.33%` / `31.71%` / `2.09%` (`+0.0194` over LP)
  - `lora_r8_bestwise` (`ep4@0.80`): `0.6628` / `35.53%` / `31.29%` / `1.91%`
  - `2Way_P3_50_50` (`ProGen3_Fr` + `ProGen3_LoRA_bestep`): `0.6961` / `41.75%` / `37.27%` / `1.88%` (`+0.0156` over `ProGen3_Fr = 0.6805`)
- **Cross-paradigm Fold 0 (OOB-Z calibrated):** `r_nat = 0.4824` vs `ESM2_Fr`, `0.4659` vs `ESM2_LoRA`, `0.8001` vs `ProGen3_Fr`.
  - `3Way_P3Fr_40_40_20`: `0.7582` (`Neut19 0.7351`, `NonESM 0.7381`, `TPR1(b) 55.00%`)
  - `3Way_P3Fr_30_40_30`: `0.7611` (`Neut19 0.7356`, `NonESM 0.7395`, `TPR1(b) 55.61%`)
  - `4Way_30_35_15_20` (`bestwise`): `0.7616` (`Neut19 0.7357`, `NonESM 0.7397`, `TPR1(b) 55.55%`)
  - `4Way_25_40_20_15` (`bestep`): `0.7627` (`Neut19 0.7361`, `NonESM 0.7405`, `TPR1(b) 55.59%`)
