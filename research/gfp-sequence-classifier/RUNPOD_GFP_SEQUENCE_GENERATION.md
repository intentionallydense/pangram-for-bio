# GFP-conditioned protein sequence comparison

## Eight requested model batches

The Runpod RTX PRO 6000 Blackwell Server Edition MIG Pod generated 1,000 sequences for each of these eight models: DPLM, ESM-3 Open, ESM-IF1, EvoDiff, ProGen2, ProtMamba, ProteinMPNN, and SaProt. The batch FASTA, CSV, and per-model manifest files are saved in [`outputs/gfp_native_models/`](outputs/gfp_native_models/). The original Runpod files are retained in `outputs/gfp_native_models/raw/` and in `raw/gfp_native_final.tar.gz`.

Each CSV row contains the model label, sequence ID, amino-acid sequence, length, checkpoint, condition, sampling settings, seed, and original FASTA header. Each manifest records the model-specific condition and sampling provenance. `prepare_gfp_model_outputs.py` documents how the Runpod outputs were normalized.

## Shared GFP-like sequence screen

`screen_gfp_candidates.py` compared every sequence with UniProt GFP P42212 (238 aa). The common sequence-level acceptance rule was: global alignment identity at least 25%, at least 80% reference coverage, length 180–280 aa, and SYG or TYG at the candidate positions aligned to the GFP chromophore residues 65–67. This screen accepted 3,904 of 8,000 sequences:

| Model | Screened | Passed |
|---|---:|---:|
| DPLM | 1,000 | 0 |
| ESM-3 Open | 1,000 | 1,000 |
| ESM-IF1 | 1,000 | 0 |
| EvoDiff | 1,000 | 0 |
| ProGen2 | 1,000 | 956 |
| ProtMamba | 1,000 | 948 |
| ProteinMPNN | 1,000 | 1,000 |
| SaProt | 1,000 | 0 |

Per-sequence decisions are in `shared_gfp_screen.csv`; accepted sequences are in `shared_gfp_screen_pass.fasta`; counts are in `shared_gfp_screen_summary.csv`.

## Screening limits and run notes

The structural part of the proposed shared screen could not be run. The Pod had no ESMFold or other structure-prediction checkpoint cached, its 50 GB overlay had 6.1 GB free, and EvoDiff's optional OmegaFold step ended with `FileNotFoundError` because the `omegafold` executable was not installed. Therefore `predicted_fold_similarity` is recorded as `not_run` for every sequence. The pass set is a sequence-identity, reference-coverage, length, and chromophore-motif screen; it is not a beta-barrel fold check and does not establish fluorescence.

ESM-IF1 used the 1EMA GFP backbone, whose coordinate sequence omits the chromophore; its generated batch has no SYG/TYG at the aligned chromophore site. SaProt's inverse-folding setup masked all sequence positions rather than fixing the chromophore. EvoDiff generated all 1,000 sequences and saved them before its optional OmegaFold post-processing failed. These limitations are recorded in the model manifests.

## Reproducibility files

- [`outputs/gfp_native_models/`](outputs/gfp_native_models/) — normalized per-model FASTA, CSV, manifests, and shared-screen outputs.
- [`screen_gfp_candidates.py`](screen_gfp_candidates.py) — shared sequence-level screen.
- [`prepare_gfp_model_outputs.py`](prepare_gfp_model_outputs.py) — input normalization and metadata capture.
- [`outputs/gfp_native_models/shared_gfp_screen_method.md`](outputs/gfp_native_models/shared_gfp_screen_method.md) — screen criteria and structural-screen limitation.

These sequences are computational candidates only. Fluorescence, expression, folding, and chromophore maturation require experimental validation.

## Sequence-origin classifier

A sequence-only classifier is saved in `outputs/gfp_native_models/classifier/`. It predicts one of the eight model labels using amino-acid 2–4-mer TF-IDF features and multinomial logistic regression. On a stratified 20% holdout from the same 8,000 generated sequences, it reached 95.31% accuracy and 95.32% macro F1 (12.5% balanced-class chance accuracy); the delivered model was then refit on all 8,000 sequences. The model, metrics, confusion matrix, and holdout predictions are in that folder. See `train_protein_origin_classifier.py` and `predict_protein_origin.py` for training and prediction commands. This score describes recognition within these generation runs, not reliability on new prompts, checkpoints, sampling settings, or natural proteins. Earlier batches for other model names were not present among the Codex project files and are not part of this model.
