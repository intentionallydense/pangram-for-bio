# Ankh3-Large (`ElnaggarLab/ankh3-large`) `v4.4` All-Layer (`L1..48`) Attention-Only rsLoRA (`round2/ankh3_v44_lora/`)

## Provenance & Inputs
- **Dataset / Split:** `round2/v4_split/` (`version = v4.4`, `split_sha256 = cbdd01a5dedb3ea1af9c770485ee83ab41ca97f992ef5ba0ae4eac469720715d`, `oob_shards = 1`).
- **Backbone:** `ElnaggarLab/ankh3-large` encoder (`1.15B` params, 48 layers, `d_model = 1536`, `num_heads = 16`, `d_kv = 64`, gated-SiLU FFN, T5 64-bucket relative position bias, `[NLU]` prefix).
- **Training & Aggregation Script:** [`round2/train_ankh3_v44_lora.py`](/home/iodide/projects/pangram-bio/round2/train_ankh3_v44_lora.py)
- **Unit & Parity Tests:** [`round2/test_ankh3_v44_lora.py`](/home/iodide/projects/pangram-bio/round2/test_ankh3_v44_lora.py)
- **Vast.ai Runner (`plm-ankh3-v44-lora`):** [`vast/ankh3_v44_lora_run.sh`](/home/iodide/projects/pangram-bio/vast/ankh3_v44_lora_run.sh) (config: [`vast/ankh3_v44_lora_config.sh`](/home/iodide/projects/pangram-bio/vast/ankh3_v44_lora_config.sh), remote: [`vast/ankh3_v44_lora_remote.sh`](/home/iodide/projects/pangram-bio/vast/ankh3_v44_lora_remote.sh), teardown: [`vast/ankh3_v44_lora_teardown.sh`](/home/iodide/projects/pangram-bio/vast/ankh3_v44_lora_teardown.sh))

## Configuration (Apples-to-Apples with `round2/esm2_v44_lora_all33/`)
- **Stage A:** Single-pass frozen `H_last` summary extraction + 3-seed `UniversalPangramReadout` (`pooled_plus_eos`, `d_emb = 1536`, `w_gate == 0` exact LP-FT equivalence).
- **Stage B:** Attention-only (`q, k, v, o`, zero FFN) rsLoRA across **all 48 layers (`L1..48`)**, `r = 8` (`alpha = 4√8 = 11.314`, `3,932,160` trainable LoRA params), `lr = 2.8e-4` (`0.75×` on bottom-1/3 `L1..16`, `head_lr = 5.0e-5`, `wd = 0.05`), `effective_batch_size = 256` (`micro_bs = 16`, `ckpt_every_n = 2`), `4` epochs main (`3` epochs gen), OOB-anchored `StratumNatQuantileTracker`, WiSE-FT grid, and self-contained checkpoint export (`oob_calibration` embedded).
- **Pilot scope:** Fold `0` main (`--folds 0 --gen-protocols ""`). Expandable to full 5-fold + Fold-0 generalization via `VAST_NUM_GPUS=4 VAST_MAX_DPH=10.50` and `--folds 0,1,2,3,4 --gen-protocols loao_PoET-2,loao_EvoDiff,loao_Dayhoff,loao_ProtMamba,lofo_esm_lineage_strict`.

## Outputs
- `sweep_report.txt`, `sweep_summary.json`, `oof_predictions_ankh3_v44.tsv`, `lp_inits/`, `lp/`, `lora/`, `checkpoints/`.
