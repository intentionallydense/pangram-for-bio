# ESM-2 650M `v4.4` Pure Pangram All-Layer (`L1..33`) Attention-LoRA (`round2/esm2_v44_lora_all33/`)

## Provenance & Inputs
- **Dataset / Split:** `round2/v4_split/` (`version = v4.4`, `split_sha256 = cbdd01a5dedb3ea1af9c770485ee83ab41ca97f992ef5ba0ae4eac469720715d`, `oob_shards = 1`).
- **LP Inits:** Reuses Stage-A `UniversalPangramReadout` (`3.8k` `L33`) checkpoints from `round2/esm2_v44_sweep/lp_inits/`.
- **Script:** [`round2/train_esm2_v44_sweep.py`](/home/iodide/projects/pangram-bio/round2/train_esm2_v44_sweep.py) (`--lora-start-layer 1 --lora-early-cutoff 11`)
- **Vast.ai Runner (`plm-esm2-v44-lora-all33`):** [`vast/esm2_v44_lora_all33_run.sh`](/home/iodide/projects/pangram-bio/vast/esm2_v44_lora_all33_run.sh)

## Configuration
- **Readout:** Pure Pangram `UniversalPangramReadout` (`pooled_plus_eos`, `3.8k` params on `H_last`).
- **LoRA:** Attention-only (`q, k, v, o`, 0 FFN) across **all 33 layers (`L1..33`)**, ranks `r = 2, 4, 8`, `rslora` (`alpha = 4√r`), `lr = 2.8e-4` (`0.75×` on `L1..11`, `head_lr = 5.0e-5`, `wd = 0.05`), `4` epochs main (`Folds 0, 1`), `3` epochs gen (`4-arch LOAO + lofo_esm_lineage_strict`), full `bestep` + WiSE-FT (`bestwise`) reporting.

## Outputs
- `sweep_report.txt`, `sweep_summary.json`, `oof_predictions_esm2_v44.tsv`, `lora/`, `checkpoints/`.
