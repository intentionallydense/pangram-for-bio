#!/usr/bin/env python3
"""Analyze Emma's Stage-2 attribution OOF predictions on full vs quality-passing / non-collapsed subsets."""

from __future__ import annotations

import csv
import io
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.metrics import balanced_accuracy_score, f1_score

REPO_ROOT = Path(__file__).resolve().parents[2]
BRANCH = "origin/synthetic-natural/which-plm/matched-dataset"
OOF_PATH = "models/protein-origin-cascade-existing-data/evaluation/oof_predictions.csv"
OUT_JSON = REPO_ROOT / "report/data/emma_attribution_clean_audit.json"


def main() -> None:
    raw = subprocess.check_output(["git", "show", f"{BRANCH}:{OOF_PATH}"], cwd=REPO_ROOT, text=True)
    rows = list(csv.DictReader(io.StringIO(raw)))
    ai_rows = [r for r in rows if r["origin"] != "natural"]

    def summarize(sub: list[dict[str, str]], label: str) -> dict[str, object]:
        y_true = [r["model"] for r in sub]
        y_pred = [r["stage2_source_prediction_oof"] for r in sub]
        classes = sorted(set(y_true))
        per_cls = {}
        for c in classes:
            c_rows = [r for r in sub if r["model"] == c]
            per_cls[c] = {
                "n": len(c_rows),
                "recall": round(sum(r["stage2_source_prediction_oof"] == c for r in c_rows) / len(c_rows), 4),
            }
        # Restrict predictions to valid classes when computing balanced acc / macro-F1 on subset
        acc = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)
        bal_acc = sum(v["recall"] for v in per_cls.values()) / len(per_cls)
        return {
            "label": label,
            "n_rows": len(sub),
            "n_classes": len(classes),
            "chance": round(1.0 / len(classes), 4),
            "accuracy": round(acc, 4),
            "mean_class_recall": round(bal_acc, 4),
            "per_class": per_cls,
        }

    # 1. Full 12-class AI
    s_full = summarize(ai_rows, "full_12_plms")
    # 2. Excluding broken SaProt (0% quality pass) & mode-collapsed ESM3-open (86% maxAA>30%)
    clean10 = [r for r in ai_rows if r["model"] not in ("SaProt-IF-650M", "ESM3-open")]
    s_clean10 = summarize(clean10, "excl_saprot_esm3_10_plms")
    # 3. Quality-subset pass only (TM>=0.5 & pLDDT>=70), classes with N>=50
    qual_rows = [r for r in ai_rows if r.get("quality_subset_pass") == "True"]
    q_counts = Counter(r["model"] for r in qual_rows)
    qual_major = [r for r in qual_rows if q_counts[r["model"]] >= 50 and r["model"] != "ESM3-open"]
    s_qual = summarize(qual_major, "quality_pass_ge50_excl_esm3")

    # 4. Also check Stage-1 AUROC and TPR@1% FPR from Emma's stage1_p_ai_oof!
    import numpy as np
    from sklearn.metrics import roc_auc_score
    y1 = np.array([0 if r["origin"] == "natural" else 1 for r in rows])
    p1 = np.array([float(r["stage1_p_ai_oof"]) for r in rows])
    nat_p = p1[y1 == 0]
    ai_p = p1[y1 == 1]
    thr1 = float(np.quantile(nat_p, 0.99))
    stage1_stats = {
        "auroc_all": round(float(roc_auc_score(y1, p1)), 4),
        "tpr@1%fpr_all": round(float(np.mean(ai_p >= thr1)), 4),
        "tpr@1%fpr_clean10": round(float(np.mean([float(r["stage1_p_ai_oof"]) >= thr1 for r in clean10])), 4),
    }

    out = {
        "stage1_8m_baseline": stage1_stats,
        "full_12_plms": s_full,
        "excl_saprot_esm3_10_plms": s_clean10,
        "quality_pass_ge50_excl_esm3": s_qual,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
