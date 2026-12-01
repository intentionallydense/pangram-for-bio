# v2.7 Converged-Head + 6-Scalar Ablation Study

Controlled 2-arm ablation isolating the two primary suspects behind v2.7's Fold-0 gap vs v2.6:

1. **`clean_186d/` (WITHOUT the 6 legacy scalars):** Exact v2.7 `186d` (`L12+L24+L33`, zero `x_global`), except Stage-B LoRA initializes directly from the converged OOB-selected Stage-A `v27_head16_best` (`--epochs 16 --stage-b-init-from-head16`) instead of the 5-epoch `head5_init`.
2. **`scalars_192d/` (WITH the 6 legacy scalars):** Identical to Arm 1 plus `--include-legacy-scalars` (`margin_lp/3`, `rank_mass`, `off24`, `off33`, `norm24`, `norm33`; still zero `x_global`, `192d` total), reusing the exact same ESM-2 raw+L12 cache from Arm 1.

Both arms use identical v2.7 Stage-B LoRA hyperparameters (`--lora-r 16 --lora-start-layer 12 --proj-adapter-r 8 --proj-adapter-lr 1.2e-4`, 3 epochs, `qkv` + `qkv_ffn` arms) and import `v2.4`, `v2.5`, `v2.6`, and baseline `v2.7` (`oof_predictions_v2_7.tsv`) side-by-side.

## Runner
- Local orchestrator: `vast/v27_ablation_run.sh`
- Remote worker script: `vast/v27_ablation_remote.sh`
- Invocation: `with-secret vastai_api_key -- /home/iodide/projects/pangram-bio/vast/v27_ablation_run.sh` (defaults to `--folds 0`; pass `--folds 0,1` for 2-fold coverage)
