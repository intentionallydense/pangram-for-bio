# ESM-2 650M `v4.4` 2×2 Frozen-Head Factorial (`round2/esm2_v44_head_2x2/`)

## Provenance & Inputs
- **Dataset / Split:** `round2/v4_split/` (`version = v4.4`, `split_sha256 = cbdd01a5dedb3ea1af9c770485ee83ab41ca97f992ef5ba0ae4eac469720715d`, `oob_shards = 1`).
- **Script:** [`round2/train_esm2_v44_head_2x2.py`](/home/iodide/projects/pangram-bio/round2/train_esm2_v44_head_2x2.py)
- **Vast.ai Runner (`plm-esm2-v44-head-2x2`):** [`vast/esm2_v44_head_2x2_run.sh`](/home/iodide/projects/pangram-bio/vast/esm2_v44_head_2x2_run.sh)

## Experimental Design
- **2×2 Factorial (`d_model=128`, 3 seeds/split):**
  - Layer sets: `L6 + L32 + L33` (3-layer greedy winner) vs. `L6 + L12 + L32 + L33` (4-layer with `L12`)
  - PC width: `32` PCs/layer vs. `64` PCs/layer (`k_basis = 128`)
  - Stats mode: winning calculated-stats configuration from `round2/esm2_v44_layer_ablation/`
- **Scope:** All 5 folds (`0..4`) + Fold-0 4-arch LOAO (`PoET-2, EvoDiff, Dayhoff, ProtMamba`) + `lofo_esm_lineage_strict`.

## Outputs
- `factorial_report.txt`, `factorial_summary.json`, `oof_predictions_head_2x2.tsv`, `main/`, `gen/`, `checkpoints/`.
