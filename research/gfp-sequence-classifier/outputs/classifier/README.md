# Protein sequence source classifier

This model predicts which of the eight language/model pipelines in the accompanying generated dataset produced a protein sequence. It uses amino-acid sequence only: character n-gram TF-IDF features (2–4 residues) and multinomial logistic regression.

Run `python3 predict_protein_origin.py --sequence MAA...` for one sequence, or pass `--fasta input.fasta --output predictions.csv`. The saved artifact is `protein_language_source_classifier.joblib`; evaluation details are in `metrics.json`, the holdout predictions in `holdout_predictions.csv`, and the confusion matrix in `confusion_matrix.csv`.

The reported evaluation used an 80/20 stratified random split of the 8,000 sequences (seed 20261112); Accuracy was 95.31%, macro F1 was 95.32%, and weighted F1 was 95.32%; balanced eight-class chance accuracy is 12.5%. After evaluation, the delivered predictor was refit on all 8,000 sequences. The holdout score measures recognition of held-out samples from these same generation runs. It does not establish performance on other prompts, checkpoints, sampling settings, or natural proteins; generator-specific conditioning and sequence lengths may be learned as source signals. Earlier batches for other model names were not present in this Codex project and are not included.
