# Full cascade with EvoDiff OA_DM_640M excluded

## Change made

All **400** `EvoDiff_OA_DM_640M` records were removed before training and evaluation: 200 GFP and 200 thioredoxin sequences. The filtered dataset contains **26,663 rows**: 22,798 AI-generated sequences from 12 PLM/checkpoint classes and 3,865 natural controls. No OA_DM_640M examples are present in `training_sequences_no_evodiff640m.csv`, the out-of-fold predictions, or the fitted checkpoint.

The 400 removed records are kept separately in `excluded_evodiff640m_sequences_audit.csv` to document the exclusion; that file was not used by either model stage or for scoring.

The separate earlier 1,000-sequence GFP set generated with EvoDiff OA_DM_38M was **not substituted** in this run: it is not part of this 12-family pilot input. This is an exclusion-only update, not a replacement generation.

## Split and training

The evaluation uses five-fold stratified group cross-validation with every family and each of the 12 remaining source classes in both train and test. Sequence clusters were calculated from the original pilot, then filtered to retain only included sequences; this preserves conservative cluster groupings. Stage 1 predicts natural versus AI-generated. Stage 2 predicts source for AI-generated sequences. Both use cached ESM-2 8M layer-6 mean embeddings, per-fold Ridge residualization on log1p(length), StandardScaler, and balanced logistic regression (`C=1.0`).

## Results

| Evaluation | Accuracy | Balanced accuracy | Macro-F1 |
|---|---:|---:|---:|
| Stage 1: natural vs AI | 91.5% | 91.5% | 85.3% |
| Stage 2: source on true AI | 80.4% | 80.8% | 80.3% |
| End-to-end cascade: natural + 12 sources | 76.7% | 76.3% | 76.7% |

For comparison, the preceding all-family run with OA_DM_640M had Stage 2 balanced accuracy 78.8% and end-to-end balanced accuracy 74.0%. Removing that class changes the class set and cohort composition, so this difference is descriptive; it does not establish that deleting the checkpoint caused the score increase.

ESM-IF1 recall by held-out sequence condition was 95.5% for GFP/1EMA, 85.5% for Lysozyme-C/1LYZ, 98.2% across the nine predicted-backbone families, and 97.5% for thioredoxin/2TRX. As before, the families and their backbone conditions appear in both train and test; this is not an unseen-family or unseen-scaffold evaluation.

## Final model

`all_families_cascade_no_evodiff640m.joblib` is refit on all filtered examples and is for later inference. It contains Stage 1 and Stage 2, including their length residualizers. It expects precomputed ESM-2 embeddings. Use the out-of-fold results in `metrics.json` for performance reporting; do not score the final refit on its own training data.

## Files

- `training_sequences_no_evodiff640m.csv` — filtered 26,663-row input used by the run.
- `excluded_evodiff640m_sequences_audit.csv` — 400 excluded sequences, retained only for traceability.
- `cascade_oof_predictions.csv`, `metrics.json` — cluster-held-out results.
- `all_families_cascade_no_evodiff640m.joblib` — final full-data two-stage model.
- `evaluate_full_cascade_excluding_640m.py` — reproducible filtering, evaluation, and refit.
- `per_plm_stage2_and_cascade_metrics.csv`, `per_plm_by_family.csv`, `per_plm_by_family_stage2_recall_matrix.csv` — per-source and per-family results.
- `stage1_performance_by_family.png`, `stage2_performance_by_family.png`, `stage2_source_confusion_matrix.png`, `full_cascade_confusion_matrix.png`, `per_plm_results.png`, `per_plm_family_recall_heatmap.png`, `esm_if1_recall_by_backbone_group.png` — visual summaries.
