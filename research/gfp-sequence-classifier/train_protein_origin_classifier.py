#!/usr/bin/env python3
"""Train a sequence-only classifier for the eight generated GFP sequence sources."""

from __future__ import annotations

import csv
import json
import platform
from collections import Counter
from pathlib import Path

import joblib
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "outputs" / "gfp_native_models"
ARTIFACTS = DATA / "classifier"
SEED = 20261112
TEST_FRACTION = 0.20


def load_dataset():
    sequences: list[str] = []
    labels: list[str] = []
    ids: list[str] = []
    expected_models = sorted(p.name.removesuffix(".manifest.json") for p in DATA.glob("*.manifest.json"))
    if len(expected_models) != 8:
        raise ValueError(f"Expected eight per-model manifests in {DATA}; found {len(expected_models)}")

    counts = Counter()
    for model in expected_models:
        path = DATA / f"{model}.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            required = {"model", "sequence_id", "sequence"}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"{path} must contain columns {sorted(required)}")
            for row in reader:
                sequence = "".join(row["sequence"].split()).upper()
                if not sequence or any(aa not in "ACDEFGHIKLMNPQRSTVWYBXZJUO" for aa in sequence):
                    raise ValueError(f"Invalid amino-acid sequence in {path}: {row['sequence_id']}")
                if row["model"] != model:
                    raise ValueError(f"Label mismatch in {path}: {row['model']} != {model}")
                sequences.append(sequence)
                labels.append(model)
                ids.append(row["sequence_id"])
                counts[model] += 1

    if len(set(sequences)) != len(sequences):
        raise ValueError("Duplicate sequences found; deduplicate or group them before splitting to avoid leakage")
    if any(n != 1000 for n in counts.values()):
        raise ValueError(f"Expected 1,000 sequences per model; found {dict(counts)}")
    return sequences, labels, ids, dict(sorted(counts.items()))


def main():
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    sequences, labels, ids, counts = load_dataset()
    indexes = list(range(len(sequences)))
    train_idx, test_idx = train_test_split(
        indexes,
        test_size=TEST_FRACTION,
        random_state=SEED,
        stratify=labels,
    )
    x_train = [sequences[i] for i in train_idx]
    x_test = [sequences[i] for i in test_idx]
    y_train = [labels[i] for i in train_idx]
    y_test = [labels[i] for i in test_idx]

    pipeline = Pipeline([
        ("kmer_tfidf", TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 4),
            min_df=2,
            max_features=200_000,
            sublinear_tf=True,
            lowercase=False,
            norm="l2",
        )),
        ("classifier", LogisticRegression(
            C=4.0,
            class_weight="balanced",
            max_iter=1000,
            solver="lbfgs",
            random_state=SEED,
        )),
    ])
    pipeline.fit(x_train, y_train)
    predicted = pipeline.predict(x_test)
    probabilities = pipeline.predict_proba(x_test)
    classes = list(pipeline.named_steps["classifier"].classes_)
    report = classification_report(y_test, predicted, labels=classes, output_dict=True, zero_division=0)
    metrics = {
        "dataset": "all generated GFP-conditioned sequences saved in this project",
        "sequence_count": len(sequences),
        "class_counts": counts,
        "features": "character-level amino-acid n-gram TF-IDF (n=2..4), sequence only",
        "classifier": "multinomial logistic regression",
        "split": {"method": "stratified random holdout", "test_fraction": TEST_FRACTION, "random_state": SEED},
        "chance_accuracy_balanced_8_classes": 1 / len(classes),
        "accuracy": accuracy_score(y_test, predicted),
        "macro_f1": f1_score(y_test, predicted, average="macro"),
        "weighted_f1": f1_score(y_test, predicted, average="weighted"),
        "classification_report": report,
        "train_sequences": len(train_idx),
        "test_sequences": len(test_idx),
        "holdout_model_feature_count": len(pipeline.named_steps["kmer_tfidf"].vocabulary_),
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "joblib_version": joblib.__version__,
    }

    # Keep the holdout score from the untouched split, then train the delivered
    # predictor on every labeled sequence as requested.
    final_pipeline = clone(pipeline)
    final_pipeline.fit(sequences, labels)
    metrics["deployed_model_training_sequences"] = len(sequences)
    metrics["deployed_model_feature_count"] = len(final_pipeline.named_steps["kmer_tfidf"].vocabulary_)
    model_path = ARTIFACTS / "protein_language_source_classifier.joblib"
    joblib.dump(final_pipeline, model_path, compress=3)
    (ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    with (ARTIFACTS / "confusion_matrix.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true_model", *classes])
        matrix = confusion_matrix(y_test, predicted, labels=classes)
        for label, row in zip(classes, matrix):
            writer.writerow([label, *row.tolist()])

    with (ARTIFACTS / "holdout_predictions.csv").open("w", newline="") as handle:
        fields = ["sequence_id", "true_model", "predicted_model", "top_probability", "correct"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for i, truth, guess, probs in zip(test_idx, y_test, predicted, probabilities):
            best = int(probs.argmax())
            writer.writerow({
                "sequence_id": ids[i],
                "true_model": truth,
                "predicted_model": guess,
                "top_probability": f"{probs[best]:.6f}",
                "correct": guess == truth,
            })

    (ARTIFACTS / "README.md").write_text(
        "# Protein sequence source classifier\n\n"
        "This model predicts which of the eight language/model pipelines in the accompanying generated dataset produced a protein sequence. "
        "It uses amino-acid sequence only: character n-gram TF-IDF features (2–4 residues) and multinomial logistic regression.\n\n"
        "Run `python3 predict_protein_origin.py --sequence MAA...` for one sequence, or pass `--fasta input.fasta --output predictions.csv`. "
        "The saved artifact is `protein_language_source_classifier.joblib`; evaluation details are in `metrics.json`, "
        "the holdout predictions in `holdout_predictions.csv`, and the confusion matrix in `confusion_matrix.csv`.\n\n"
        f"The reported evaluation used an 80/20 stratified random split of the 8,000 sequences (seed {SEED}); "
        f"Accuracy was {metrics['accuracy']:.2%}, macro F1 was {metrics['macro_f1']:.2%}, and weighted F1 was {metrics['weighted_f1']:.2%}; balanced eight-class chance accuracy is 12.5%. "
        "After evaluation, the delivered predictor was refit on all 8,000 sequences. The holdout score measures recognition of held-out samples from these same generation runs. "
        "It does not establish performance on other prompts, checkpoints, sampling settings, or natural proteins; "
        "generator-specific conditioning and sequence lengths may be learned as source signals. Earlier batches for other model names were not present in this Codex project and are not included.\n"
    )

    print(json.dumps({
        "model_path": str(model_path),
        "sequence_count": len(sequences),
        "classes": classes,
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "weighted_f1": metrics["weighted_f1"],
        "features": metrics["deployed_model_feature_count"],
    }, indent=2))


if __name__ == "__main__":
    main()
