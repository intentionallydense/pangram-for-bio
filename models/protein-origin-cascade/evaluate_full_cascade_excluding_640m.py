#!/usr/bin/env python3
"""Retrain/evaluate full cascade after excluding all EvoDiff OA_DM_640M rows."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[7]
PILOT = ROOT / "outputs/protein-origin-classifier/length_matched_953/refined_inverse_folding/natural_ai_cascade/length_controlled_multifamily/multi_family_pilot_sequences_corrected_labels.csv"
EMBED = ROOT / "outputs/protein-origin-classifier/multi_family_pilot_12/multi_family_pilot_esm2_8m_layer6_mean_natural_expanded.npy"
ALIGNMENT_CSV = ROOT / "outputs/protein-origin-classifier/multi_family_pilot_12/multi_family_pilot_sequences_natural_expanded.csv"
PREVIOUS = ROOT / "outputs/protein-origin-classifier/length_matched_953/refined_inverse_folding/natural_ai_cascade/esm_if1_backbone_holdout/all_families_full_cascade_cluster_split"
OUT = Path(__file__).resolve().parent
SEED = 20261123
EXCLUDED_LABEL = "EvoDiff_OA_DM_640M"


def length_adjust(x, lengths, train_idx):
    loglen = np.log1p(lengths).reshape(-1, 1)
    reg = Ridge(alpha=1.0).fit(loglen[train_idx], x[train_idx])
    return x - reg.predict(loglen), reg


def classifier():
    return make_pipeline(StandardScaler(), LogisticRegression(
        max_iter=3000, class_weight="balanced", C=1.0, random_state=SEED))


def summarize(y, pred, labels):
    return {
        "n": int(len(y)), "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1_present_classes": float(f1_score(y, pred, labels=sorted(set(y)), average="macro", zero_division=0)),
        "per_class": classification_report(y, pred, labels=labels, output_dict=True, zero_division=0),
    }


def backbone_group(row):
    cond, family = str(row.conditioning), str(row.family)
    if "1EMA" in cond: return "PDB 1EMA"
    if "1LYZ" in cond: return "PDB 1LYZ"
    if "alphafold" in cond.lower(): return "Predicted backbone"
    if family == "Thioredoxin" and "2TRX" in cond: return "PDB 2TRX (legacy thioredoxin)"
    if family == "Thioredoxin": return "Thioredoxin condition (metadata incomplete)"
    return "Other/undocumented backbone"


def main():
    original = pd.read_csv(PILOT).fillna("")
    alignment = pd.read_csv(ALIGNMENT_CSV).fillna("")
    x_original = np.load(EMBED).astype(np.float32)
    if len(original) != len(alignment) or len(original) != len(x_original):
        raise ValueError("CSV/embedding row counts differ")
    if not original.sequence.astype(str).equals(alignment.sequence.astype(str)):
        raise ValueError("Labels are not aligned to the cached embedding rows")

    excluded = original.origin.eq("AI-generated") & original.model.eq(EXCLUDED_LABEL)
    excluded_data = original.loc[excluded].copy()
    d = original.loc[~excluded].copy().reset_index(drop=True)
    x = x_original[(~excluded).to_numpy()]
    d["sequence_length"] = d.sequence.astype(str).str.len()
    d["backbone_group"] = d.apply(backbone_group, axis=1)
    d.to_csv(OUT / "training_sequences_no_evodiff640m.csv", index=False)
    excluded_data.to_csv(OUT / "excluded_evodiff640m_sequences_audit.csv", index=False)

    # Reuse cluster IDs built over the unfiltered cohort, then drop excluded
    # records. This is conservative if an excluded row connected two clusters.
    old_clusters = pd.read_csv(PREVIOUS / "sequence_cluster_assignments.csv").fillna("")
    if not old_clusters.sequence.astype(str).equals(original.sequence.astype(str)):
        raise ValueError("Saved cluster assignments do not align with source sequences")
    groups = old_clusters.loc[~excluded, "sequence_cluster"].astype(str).to_numpy()
    pd.DataFrame({"sequence": d.sequence.astype(str), "sequence_cluster": groups}).to_csv(
        OUT / "sequence_cluster_assignments.csv", index=False)

    if (d.origin.eq("AI-generated") & d.model.eq(EXCLUDED_LABEL)).any():
        raise AssertionError("Excluded EvoDiff 640M examples remain in training subset")
    ai = d.origin.eq("AI-generated").to_numpy()
    origin = d.origin.astype(str).to_numpy()
    source = d.model.astype(str).to_numpy()
    families = d.family.astype(str).to_numpy()
    lengths = d.sequence_length.to_numpy(dtype=float)
    source_classes = sorted(set(source[ai]))
    target = np.where(ai, source, "natural")
    ai_strata = np.asarray([f"AI::{fam}::{label}" for fam, label in zip(families, source)], dtype=object)
    strata = np.where(ai, ai_strata, np.char.add("NATURAL::", families))
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    stage1_pred = np.full(len(d), "", dtype=object)
    stage1_p_ai = np.zeros(len(d), dtype=np.float32)
    stage2_pred = np.full(len(d), "", dtype=object)
    fold_num = np.zeros(len(d), dtype=np.int8)
    fold_stats = []

    for fold, (train, test) in enumerate(cv.split(x, strata, groups), 1):
        if set(groups[train]) & set(groups[test]):
            raise RuntimeError(f"Cluster leakage in fold {fold}")
        if set(families[train]) != set(families[test]):
            raise RuntimeError(f"Family missing from train/test in fold {fold}")
        train_ai = train[ai[train]]
        test_ai = test[ai[test]]
        x1, _ = length_adjust(x, lengths, train)
        s1 = classifier().fit(x1[train], origin[train])
        p1 = s1.predict_proba(x1[test])
        stage1_pred[test] = s1.classes_[p1.argmax(axis=1)]
        stage1_p_ai[test] = p1[:, list(s1.classes_).index("AI-generated")]
        x2, _ = length_adjust(x, lengths, train_ai)
        s2 = classifier().fit(x2[train_ai], source[train_ai])
        stage2_pred[test] = s2.predict(x2[test])
        fold_num[test] = fold
        if set(source[test_ai]) != set(source_classes) or set(source[train_ai]) != set(source_classes):
            raise RuntimeError(f"Source class absent from train or test in fold {fold}")
        fold_stats.append({
            "fold": fold, "train_n": int(len(train)), "test_n": int(len(test)),
            "train_ai_n": int(len(train_ai)), "test_ai_n": int(len(test_ai)),
            "train_clusters": int(len(set(groups[train]))), "test_clusters": int(len(set(groups[test]))),
            "all_families_in_train_and_test": True,
            "test_origin_counts": pd.Series(origin[test]).value_counts().to_dict(),
            "test_source_counts": pd.Series(source[test_ai]).value_counts().sort_index().to_dict(),
        })

    if np.any(fold_num == 0) or np.any(stage1_pred == "") or np.any(stage2_pred[ai] == ""):
        raise RuntimeError("Incomplete out-of-fold predictions")
    cascade_pred = np.where(stage1_pred == "natural", "natural", stage2_pred.astype(str))
    out = d[["sequence_id", "family", "origin", "model", "sequence", "sequence_length", "backbone_group", "conditioning"]].copy()
    out["sequence_cluster"] = groups; out["fold"] = fold_num
    out["stage1_p_ai"] = stage1_p_ai; out["stage1_prediction"] = stage1_pred.astype(str)
    out["stage2_source_prediction"] = stage2_pred.astype(str)
    out["cascade_prediction"] = cascade_pred.astype(str)
    out.to_csv(OUT / "cascade_oof_predictions.csv", index=False)

    stage1 = summarize(origin, stage1_pred.astype(str), ["AI-generated", "natural"])
    ai_out = out[out.origin.eq("AI-generated")]
    stage2 = summarize(ai_out.model.astype(str).tolist(), ai_out.stage2_source_prediction.astype(str).tolist(), source_classes)
    cascade = summarize(target.tolist(), cascade_pred.astype(str), ["natural"] + source_classes)
    s1_by_family = []
    for family, g in out.groupby("family", sort=True):
        s1_by_family.append({"family": family, **summarize(g.origin.astype(str).tolist(), g.stage1_prediction.astype(str).tolist(), ["AI-generated", "natural"])})
    esm = ai_out[ai_out.model.eq("ESM-IF1")]
    esm_by_group=[]; esm_by_family=[]
    for group,g in esm.groupby("backbone_group",sort=True):
        esm_by_group.append({"backbone_group":group,"n":int(len(g)),"correct":int((g.stage2_source_prediction=="ESM-IF1").sum()),
                             "recall":float((g.stage2_source_prediction=="ESM-IF1").mean()),"families":sorted(g.family.unique().tolist())})
    for family,g in esm.groupby("family",sort=True):
        esm_by_family.append({"family":family,"backbone_group":g.backbone_group.iloc[0],"n":int(len(g)),
                              "recall":float((g.stage2_source_prediction=="ESM-IF1").mean()),
                              "predicted_as":{str(k):int(v) for k,v in g.stage2_source_prediction.value_counts().items()}})
    pd.DataFrame(s1_by_family).to_csv(OUT/"stage1_by_family.csv",index=False)
    pd.DataFrame(esm_by_group).to_csv(OUT/"esm_if1_recall_by_backbone_group.csv",index=False)
    pd.DataFrame(esm_by_family).to_csv(OUT/"esm_if1_recall_by_family.csv",index=False)

    # Final deployment refit on filtered full data; all reported test scores are OOF.
    all_idx=np.arange(len(d)); x1_all,adj1=length_adjust(x,lengths,all_idx)
    s1_all=classifier().fit(x1_all,origin)
    ai_idx=np.flatnonzero(ai); x2_all,adj2=length_adjust(x,lengths,ai_idx)
    s2_all=classifier().fit(x2_all[ai_idx],source[ai_idx])
    joblib.dump({
        "stage1":{"length_adjuster":adj1,"classifier":s1_all,"classes":s1_all.classes_.tolist()},
        "stage2":{"length_adjuster":adj2,"classifier":s2_all,"classes":s2_all.classes_.astype(str).tolist()},
        "embedding":"ESM-2 esm2_t6_8M_UR50D layer-6 mean, 320 dimensions",
        "training_rows":int(len(d)),"training_ai_rows":int(ai.sum()),"families":sorted(set(families)),
        "source_classes":source_classes,"excluded_source_class":EXCLUDED_LABEL,"excluded_rows":int(excluded.sum()),
        "cluster_count":int(len(set(groups))),"requires_precomputed_embeddings":True,
        "evaluation_metrics_file":"metrics.json; report cross-validated OOF metrics only",
    },OUT/"all_families_cascade_no_evodiff640m.joblib",compress=3)

    metrics={
        "evaluation":"5-fold stratified group CV by >=90% identity clusters; every family and remaining source class represented in each train/test fold",
        "seed":SEED,"original_rows":int(len(original)),"excluded_evodiff640m_rows":int(excluded.sum()),
        "excluded_evodiff640m_family_counts":excluded_data.family.value_counts().to_dict(),
        "rows_after_exclusion":int(len(d)),"ai_rows_after_exclusion":int(ai.sum()),"natural_rows":int((~ai).sum()),
        "families":sorted(set(families)),"source_classes":source_classes,
        "embedding":"Cached ESM-2 8M layer-6 mean, 320 dimensions",
        "classifier":"Per-stage, per-fold Ridge length residualization on log1p(length), StandardScaler, balanced logistic regression C=1",
        "cluster_method":"Reuse sequence clusters computed over original full pilot cohort, then filter excluded rows. This retains conservative cluster connections; no excluded sequences are fit or scored.",
        "cluster_count_remaining":int(len(set(groups))),
        "stage1_natural_vs_ai":stage1,"stage1_by_family":s1_by_family,
        "stage2_source_given_true_ai":stage2,"end_to_end_cascade_13_way":cascade,
        "esm_if1_recall_by_backbone_group":esm_by_group,"esm_if1_recall_by_family":esm_by_family,
        "folds":fold_stats,
        "all_data_refit":{"checkpoint":"all_families_cascade_no_evodiff640m.joblib","training_rows":int(len(d)),"not_test_scored":True},
        "limitations":[
            "All families and their known conditions appear in both train and test; this evaluates held-out clusters within known families, not transfer to unseen families/backbones.",
            "The 1,000 OA_DM_38M GFP cohort from the separate earlier three-family evaluation is not in this 12-family pilot input.",
            "PDB 1EMA is only GFP and PDB 1LYZ only lysozyme, so family/scaffold effects remain confounded.",
            "Stage 2 is conditional on true AI origin; end-to-end metrics include Stage 1 routing errors.",
        ],
    }
    (OUT/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    print(json.dumps({"excluded":int(excluded.sum()),"rows":len(d),"source_classes":source_classes,
                      "stage1":{k:v for k,v in stage1.items() if k!="per_class"},
                      "stage2":{k:v for k,v in stage2.items() if k!="per_class"},
                      "cascade":{k:v for k,v in cascade.items() if k!="per_class"},
                      "esm_if1_by_backbone":esm_by_group},indent=2))


if __name__=="__main__":
    main()
