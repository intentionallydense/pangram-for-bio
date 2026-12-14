# Replacement using existing ProteinMPNN and SaProt-IF data

This bundle supersedes the two newly generated refresh sets for the active classifier. It uses the original matched benchmark rows already present in `dataset_refinement_20261206`: exactly 1,000 ProteinMPNN-v_48_020 and 1,000 SaProt-IF-650M sequences, paired with the existing natural-target panel.

The active training data are the original 12,280-row dataset (1,000 natural and 11,280 AI-generated sequences). The original checkpoint was already trained on these source rows, so no refit is necessary. The newly generated refresh samples are not appended or counted again.

## Original homology-cluster held-out results

- Stage 1 natural-vs-AI balanced accuracy: 71.1%
- Stage 2 source attribution balanced accuracy, conditional on true AI: 52.6%
- Full-cascade balanced accuracy: 47.5%
- Full-cascade macro-F1: 46.7%

Use `cascade_full_matched_dataset.joblib` with `predict_target_grouped_cascade.py` for inference. The retained metrics and out-of-fold predictions correspond to this existing-data checkpoint, not to the separate fresh-sequence refresh evaluation.
