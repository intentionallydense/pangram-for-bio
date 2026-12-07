# ESM-2 650M `v4.4` 8-Layer Greedy Depth Search & Calculated-Stats Ablation

## Provenance & Inputs
- **Dataset / Split:** `round2/v4_split/` (`version = v4.4`, `split_sha256 = cbdd01a5dedb3ea1af9c770485ee83ab41ca97f992ef5ba0ae4eac469720715d`, `oob_shards = 1`).
- **Script:** [`round2/train_esm2_v44_layer_ablation.py`](/home/iodide/projects/pangram-bio/round2/train_esm2_v44_layer_ablation.py)
- **Tests:** [`round2/test_esm2_v44_layer_ablation.py`](/home/iodide/projects/pangram-bio/round2/test_esm2_v44_layer_ablation.py)
- **Vast.ai Runner (isolated label `plm-esm2-v44-layer-ablation`):** [`vast/esm2_v44_layer_ablation_run.sh`](/home/iodide/projects/pangram-bio/vast/esm2_v44_layer_ablation_run.sh)

## Protocol
1. **Candidate Layers (`32` PCs/layer, `k_basis=72`):** `L6, L12, L18, L24, L27, L30, L32, L33` (densely resolving the `L24 → L33` transition while preserving `L12, L24, L33` anchors).
2. **Stage 1 — Greedy Forward Layer Selection (`1 → 2 → 3` layers, `raw_pcs` only):**
   - Screened with the actual `d_model=128` `V27CleanPerTokenDetector` head (2 seeds/candidate on Fold 0), strictly selected by leak-free Fold-0 OOB `oob_cb_pauc2`.
3. **Stage 2 — Calculated-Stats Ablation (`d_model=128`, 3 seeds on Folds `0, 1` + 2 seeds on Fold-0 4-arch LOAO):**
   - Evaluates the winning `1L`, `2L`, `3L` sets + `L12+L24+L33` anchor + `L24+L33` (`raw_pcs`/`logit2`) + `lm_head_only` across:
     - `raw_pcs` (`32*|S|`)
     - `geom` (`+ delta + pairwise cos`)
     - `lm_head` (`+ lp20 + act_lp + ent_lp`)
     - `logit2` (`+ margin_lp + rank_mass`)
     - `all6` (`+ unsigned norm + off-PCA residual norm` per layer)

## Outputs
- `greedy_selection.json` — Full Round 1–3 OOB & test depth tables and winners.
- `ablation_report.txt` — Human-readable summary tables (Stage-1 depth curve, Stage-2 stats ladder, Fold-0 4-arch LOAO).
- `ablation_summary.json` — Structured metrics and provenance.
- `oof_predictions_layer_ablation.tsv` — Per-sequence OOF logits across all evaluated configs.
