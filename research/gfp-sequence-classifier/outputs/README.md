# GFP-conditioned model outputs

Eight model batches are included, each with 1,000 generated sequences. Per-model `.fasta`, `.csv`, and `.manifest.json` files contain the normalized results and generation provenance.

The shared sequence screen results are:

| Model | Screened | Passed |
|---|---:|---:|
| DPLM | 1,000 | 0 |
| ESM-3-Open | 1,000 | 1,000 |
| ESM-IF1 | 1,000 | 0 |
| EvoDiff | 1,000 | 0 |
| ProGen2 | 1,000 | 956 |
| ProtMamba | 1,000 | 948 |
| ProteinMPNN | 1,000 | 1,000 |
| SaProt | 1,000 | 0 |

See `shared_gfp_screen_method.md` for criteria and the unrun structural-fold component. The original Runpod source files are retained under `raw/`.

## Sequence-origin classifier

The `classifier/` folder contains a sequence-only classifier trained on all 8,000 sequences above. Its stratified held-out accuracy is 95.31% and macro F1 is 95.32% (balanced-class chance accuracy: 12.5%). It distinguishes samples from these same eight generation runs; it has not been validated on new prompts, checkpoints, or natural proteins. Earlier model batches were not present in this project and are not included.

See `classifier/README.md` for usage. From this project directory, classify a sequence with `python3 predict_protein_origin.py --sequence MAA...`; classify a FASTA with `python3 predict_protein_origin.py --fasta input.fasta --output predictions.csv`.
