#!/usr/bin/env python3
"""Compare target-held-out and sequence-homology-held-out cascade evaluations."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
DATA_FILE = HERE / "matched_dataset_enriched.csv"
EMBED_FILE = BASE / "esm2_8m_layer6_mean.npy"
SEED = 42028
AI = "AI-generated"
NATURAL = "natural"


def score(y, p, labels):
    return {
        "n": int(len(y)), "accuracy": float(accuracy_score(y, p)),
        "balanced_accuracy": float(balanced_accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, labels=labels, average="macro", zero_division=0)),
        "per_class": {k: {m: float(v) for m, v in row.items()}
                      for k, row in classification_report(y, p, labels=labels,
                          output_dict=True, zero_division=0).items() if isinstance(row, dict)},
        "labels": list(labels), "confusion_matrix": confusion_matrix(y, p, labels=labels).tolist(),
    }


def adjuster(lengths, x):
    z = np.log1p(np.asarray(lengths, dtype=float)).reshape(-1, 1)
    return LinearRegression().fit(z, x)


def residual(model, lengths, x):
    z = np.log1p(np.asarray(lengths, dtype=float)).reshape(-1, 1)
    return x - model.predict(z)


def classifier():
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=1.0, max_iter=3000, class_weight="balanced", random_state=SEED))


def evaluate(data_all, X_all, cohort_name, group_col, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    data = data_all.copy()
    row_ix = np.flatnonzero(data.quality_subset_pass.astype(bool).to_numpy()) if cohort_name == "quality_filtered" else np.arange(len(data))
    data = data.iloc[row_ix].reset_index(drop=True)
    X = X_all[row_ix]
    y_origin = data.origin.astype(str).to_numpy()
    y_source = data.model.astype(str).to_numpy()
    lengths = pd.to_numeric(data.sequence_length, errors="raise").to_numpy(float)
    ai_mask = y_origin == AI
    nat_mask = y_origin == NATURAL
    source_labels = sorted(set(y_source[ai_mask]))
    cascade_truth = np.where(ai_mask, y_source, NATURAL)
    all_labels = [NATURAL] + source_labels
    groups = data[group_col].astype(str).to_numpy()
    if np.any(pd.isna(groups)) or np.any(groups == ""):
        raise ValueError(f"Missing split group {group_col}")

    target_ec = data.groupby("target_id").target_ec_number.apply(
        lambda s: bool(s.astype(str).str.strip().ne("").any()))
    strata = data.target_id.map(target_ec).astype(int).to_numpy()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_ids = np.full(len(data), -1, dtype=np.int8)
    for f, (_, te) in enumerate(splitter.split(X, strata, groups), 1):
        fold_ids[te] = f
    if np.any(fold_ids < 0):
        raise RuntimeError("Not all rows received a fold")

    origin_pred = np.empty(len(data), dtype=object)
    source_pred = np.empty(len(data), dtype=object)
    p_ai = np.zeros(len(data), dtype=np.float32)
    fold_summaries = []
    for fold in range(1, 6):
        te = np.flatnonzero(fold_ids == fold)
        tr = np.flatnonzero(fold_ids != fold)
        if set(groups[tr]) & set(groups[te]):
            raise RuntimeError(f"Split group leakage in fold {fold}")
        if set(data.target_id.iloc[tr]) & set(data.target_id.iloc[te]):
            raise RuntimeError(f"Target leakage in fold {fold}")
        adj1 = adjuster(lengths[tr], X[tr])
        clf1 = classifier().fit(residual(adj1, lengths[tr], X[tr]), y_origin[tr])
        x1 = residual(adj1, lengths[te], X[te])
        origin_pred[te] = clf1.predict(x1)
        p_ai[te] = clf1.predict_proba(x1)[:, list(clf1.classes_).index(AI)]

        tr_ai = tr[ai_mask[tr]]
        adj2 = adjuster(lengths[tr_ai], X[tr_ai])
        clf2 = classifier().fit(residual(adj2, lengths[tr_ai], X[tr_ai]), y_source[tr_ai])
        source_pred[te] = clf2.predict(residual(adj2, lengths[te], X[te]))
        fold_summaries.append({
            "fold": fold, "test_rows": int(len(te)), "test_targets": int(data.target_id.iloc[te].nunique()),
            "test_groups": int(pd.Series(groups[te]).nunique()), "test_natural": int(nat_mask[te].sum()),
            "test_ai": int(ai_mask[te].sum()), "target_overlap": 0, "group_overlap": 0,
        })
        print(f"{cohort_name}/{group_col} fold {fold}/5: {len(te)} rows; {data.target_id.iloc[te].nunique()} targets", flush=True)

    origin_pred = origin_pred.astype(str)
    source_pred = source_pred.astype(str)
    end_pred = np.where(origin_pred == NATURAL, NATURAL, source_pred)
    data["outer_fold"] = fold_ids
    data["stage1_p_ai_oof"] = p_ai
    data["stage1_prediction_oof"] = origin_pred
    data["stage2_source_prediction_oof"] = source_pred
    data["cascade_prediction_oof"] = end_pred
    data["stage1_correct_oof"] = y_origin == origin_pred
    data["stage2_correct_given_ai_oof"] = np.where(ai_mask, y_source == source_pred, "")
    data["cascade_correct_oof"] = cascade_truth == end_pred
    data.to_csv(output_dir / "oof_predictions.csv", index=False)

    stage2 = score(y_source[ai_mask], source_pred[ai_mask], source_labels)
    per_plm = []
    for plm in source_labels:
        ix = ai_mask & (y_source == plm)
        per_plm.append({"plm": plm, "n": int(ix.sum()),
                        "stage1_ai_recall": float(np.mean(origin_pred[ix] == AI)),
                        "stage2_source_recall": float(np.mean(source_pred[ix] == plm)),
                        "cascade_correct_source_rate": float(np.mean(end_pred[ix] == plm))})
    pd.DataFrame(per_plm).to_csv(output_dir / "per_plm_metrics.csv", index=False)
    result = {
        "cohort": cohort_name, "split_group": group_col, "seed": SEED,
        "evaluation": "5-fold out-of-fold; all target-derived rows remain in one split group",
        "n_rows": int(len(data)), "n_targets": int(data.target_id.nunique()),
        "n_groups": int(pd.Series(groups).nunique()), "n_natural": int(nat_mask.sum()), "n_ai": int(ai_mask.sum()),
        "counts_by_plm": data.loc[ai_mask].model.value_counts().sort_index().to_dict(),
        "quality_rule": "Natural target mean AFDB pLDDT >=70; AI generated sequence target-normalized TM-score >=0.5 AND ESMFold mean pLDDT >=70" if cohort_name == "quality_filtered" else "all rows",
        "embedding": "ESM-2 esm2_t6_8M_UR50D layer 6, 320-dimensional mean residue pooling",
        "length_adjustment": "Within each training fold, regress each embedding dimension on log1p(sequence_length); subtract fitted prediction before standardization and balanced logistic regression. Separate fits for Stage 1 and Stage 2.",
        "stage1_natural_vs_ai": score(y_origin, origin_pred, [AI, NATURAL]),
        "stage2_plm_given_true_ai": stage2,
        "full_cascade_natural_plus_plm": score(cascade_truth, end_pred, all_labels),
        "per_plm": per_plm, "folds": fold_summaries,
        "interpretation_limits": [
            "Homology-cluster split is a sequence-similarity transfer test, not a curated family-held-out benchmark.",
            "Generated rows are target-conditioned; scores apply to these specific checkpoints and procedures.",
            "Quality subset selection is based on predicted structure similarity/confidence and is not functional validation.",
            "ZymCTRL is available only for enzyme-annotated targets; its estimates have lower support.",
        ],
    }
    (output_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    data = pd.read_csv(DATA_FILE, low_memory=False).fillna("")
    original = pd.read_csv(BASE / "broad_conditioned_sequences.csv", low_memory=False).fillna("")
    if not np.array_equal(data.sequence.astype(str).to_numpy(), original.sequence.astype(str).to_numpy()):
        raise ValueError("Enriched dataset changed sequence row order; embeddings cannot be safely reused")
    X = np.load(EMBED_FILE).astype(np.float32)
    if X.shape != (len(data), 320):
        raise ValueError(f"Unexpected embedding shape: {X.shape}")
    results = []
    for cohort in ["full", "quality_filtered"]:
        for split_group, subdir in [("target_group_id", "target_grouped"), ("homology_cluster_id", "homology_cluster_heldout")]:
            res = evaluate(data, X, cohort, split_group, HERE / "evaluation" / cohort / subdir)
            results.append(res)
    comp = []
    for r in results:
        comp.append({"cohort": r["cohort"], "split": r["split_group"],
                     "stage1_balanced_accuracy": r["stage1_natural_vs_ai"]["balanced_accuracy"],
                     "stage1_macro_f1": r["stage1_natural_vs_ai"]["macro_f1"],
                     "stage2_balanced_accuracy": r["stage2_plm_given_true_ai"]["balanced_accuracy"],
                     "stage2_macro_f1": r["stage2_plm_given_true_ai"]["macro_f1"],
                     "cascade_balanced_accuracy": r["full_cascade_natural_plus_plm"]["balanced_accuracy"],
                     "cascade_macro_f1": r["full_cascade_natural_plus_plm"]["macro_f1"],
                     "n_rows": r["n_rows"], "n_targets": r["n_targets"], "n_groups": r["n_groups"]})
    comp_df = pd.DataFrame(comp)
    comp_df.to_csv(HERE / "evaluation_comparison.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    metrics = [("stage1_balanced_accuracy", "Stage 1 balanced accuracy"),
               ("stage2_balanced_accuracy", "Stage 2 balanced accuracy"),
               ("cascade_balanced_accuracy", "Full cascade balanced accuracy")]
    xlabels = [f"{r.cohort}\n{('target' if r.split == 'target_group_id' else 'homology cluster')} split" for r in comp_df.itertuples()]
    for ax, (col, title) in zip(axes, metrics):
        vals = comp_df[col].to_numpy() * 100
        bars = ax.bar(np.arange(len(vals)), vals, color=["#4472C4", "#70AD47", "#A5A5A5", "#ED7D31"])
        ax.set_xticks(np.arange(len(vals)), xlabels, rotation=25, ha="right")
        ax.set_ylim(0, 100)
        ax.set_ylabel("Balanced accuracy (%)")
        ax.set_title(title)
        ax.grid(axis="y", alpha=.2)
        for b, v in zip(bars, vals): ax.text(b.get_x()+b.get_width()/2, v+1, f"{v:.1f}%", ha="center", fontsize=9)
    fig.suptitle("Matched PLM benchmark: split and fold-quality sensitivity", y=1.02)
    fig.tight_layout()
    fig.savefig(HERE / "evaluation_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    (HERE / "evaluation_summary.json").write_text(json.dumps(comp, indent=2) + "\n")
    print(comp_df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
