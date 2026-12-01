#!/usr/bin/env python3
"""Depth-profile & subspace forensics for Pangram-Bio Round-2 hard synthetic cells.

Analyzes `/home/iodide/projects/pangram-bio/round2/checkpoints/v2_6_eval_L6_L12_activations.pt`,
`oof_predictions_v2_6.tsv`, `wave55_stress_predictions_v2_6.tsv`, and v2.4-v2.6 LoRA checkpoints to
quantify:
  1. Single-layer & cumulative multi-layer separability (`L6`, `L12`, `L24`, `L33`) across Hard vs.
     Mid vs. Easy cells on Fold-0 Part-B and unseen `<25%-ID` Wave-5.5 stress evaders.
  2. Skip-connection ablation (`L24+33` vs. `L12+24+33` vs. `L6+12+24+33` and `v26_winner` + `L6/L12`)
     isolated on Hard Cells vs. Structure/Easy Cells.
  3. In-manifold (`64-PC`) vs. Off-manifold (`1,216-dim` residual) vs. Inter-layer cosine trajectory
     across depth for Homolog-conditioned vs. Unconditional AR/Diffusion hard evaders.
  4. Frozen vs. LoRA-adapted representation shift at `L24` (`L16-24` LoRA effect) vs. `L33` (`L25-32`
     LoRA effect) vs. full per-token `lm_head` surprise readout (`v26_winner`).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROUND2_DIR = Path(__file__).resolve().parent
ACT_PATH = ROUND2_DIR / "checkpoints" / "v2_6_eval_L6_L12_activations.pt"
OOF_TSV = ROUND2_DIR / "oof_predictions_v2_6.tsv"
W55_TSV = ROUND2_DIR / "wave55_stress_predictions_v2_6.tsv"
OUT_JSON = ROUND2_DIR / "hard_cell_depth_profile_summary.json"

HOMOLOG_HARD = ["poet2_homolog", "dayhoff_3b_homolog", "protmamba_qlfix"]
UNCOND_HARD = [
    "EvoDiff",
    "evo_640m_qlfix",
    "poet2_fulldist",
    "dayhoff_170m_fulldist",
    "pg2_fulldist_clean",
]
HARD12_PB = [
    "poet2_homolog",
    "EvoDiff",
    "dayhoff_3b_homolog",
    "poet2_fulldist",
    "pg2_fulldist_clean",
    "evo_640m_qlfix",
    "dayhoff_170m_fulldist",
    "evo_38m_base",
    "progen2_xlarge_base",
    "protmamba_qlfix",
    "dplm2_650m_uncond_soft",
    "progen2_large_fulldist",
]
STRUCT_EASY = ["ProteinMPNN", "ESM-3_Open", "dplm2_650m_invfold", "Saprot", "ESM-IF1"]


def main() -> None:
    d = torch.load(ACT_PATH, map_location="cpu", weights_only=False)
    roles = np.array(d["split_role"])
    sources = np.array(d["source"])
    conds = np.array(d["conditioning"])
    f0_tr = np.asarray(d["fold0_is_train"], dtype=bool)
    oof_fold = np.asarray(d["oof_fold"])
    w_logit = np.asarray(d["winner_logit"], dtype=np.float64)
    ev_idx = np.asarray(d["eval_row_indices"], dtype=np.int64)

    tr_mask = f0_tr & np.isin(roles, ["partb_natural", "partb_synthetic"])
    pb_nat_eval = (~f0_tr) & (roles == "partb_natural") & (oof_fold == 0)
    pb_syn_eval = (~f0_tr) & (roles == "partb_synthetic") & (oof_fold == 0)
    w55_eval = roles == "w55_stress_synthetic"
    y_tr = (roles[tr_mask] == "partb_synthetic").astype(int)

    tm_names = list(d["token_manifold_feature_names"])
    tm = d["token_manifold_scalars"].float().numpy()

    def tm_cols(prefixes: list[str]) -> np.ndarray:
        idx = [i for i, nm in enumerate(tm_names) if any(nm.startswith(px) for px in prefixes)]
        return tm[:, idx]

    layer_blocks = {
        "L6": np.hstack([d["L6_mean"].float().numpy(), d["pca64_q90"]["L6"].float().numpy(), tm_cols(["off6_", "norm6_", "step6_"])]),
        "L12": np.hstack([d["L12_mean"].float().numpy(), d["pca64_q90"]["L12"].float().numpy(), tm_cols(["off12_", "norm12_", "step12_"])]),
        "L24": np.hstack([d["L24_frozen_mean"].float().numpy(), d["pca64_q90"]["L24"].float().numpy(), tm_cols(["off24_", "norm24_", "step24_"])]),
        "L33": np.hstack([d["L33_frozen_mean"].float().numpy(), d["pca64_q90"]["L33"].float().numpy(), tm_cols(["off33_", "norm33_", "step33_"])]),
    }

    combos = {
        "L6": ["L6"],
        "L12": ["L12"],
        "L24": ["L24"],
        "L33": ["L33"],
        "L24+33": ["L24", "L33"],
        "L12+24+33": ["L12", "L24", "L33"],
        "L6+12+24+33": ["L6", "L12", "L24", "L33"],
    }
    scores: dict[str, np.ndarray] = {}
    for name, keys in combos.items():
        X = np.hstack([layer_blocks[k] for k in keys])
        sc = StandardScaler().fit(X[tr_mask])
        clf = LogisticRegression(C=0.02, max_iter=1000).fit(sc.transform(X[tr_mask]), y_tr)
        scores[name] = clf.decision_function(sc.transform(X))
    scores["v26_winner"] = w_logit

    # Blended skip ablation on top of v26_winner: fit L6 only vs L12 only vs L6+L12 probe on tr_mask
    for tag, keys in [("L6_only_mid", ["L6"]), ("L12_only_mid", ["L12"]), ("L6_12_mid", ["L6", "L12"])]:
        s_mid = scores[keys[0]] if len(keys) == 1 else None
        if s_mid is None:
            X = np.hstack([layer_blocks[k] for k in keys])
            sc = StandardScaler().fit(X[tr_mask])
            clf = LogisticRegression(C=0.02, max_iter=1000).fit(sc.transform(X[tr_mask]), y_tr)
            s_mid = clf.decision_function(sc.transform(X))
        scores[f"v26+0.20*{tag}"] = 0.80 * w_logit + 0.20 * s_mid

    def summarize_group(cell_list: list[str] | None, syn_mask: np.ndarray) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        active_cells = sorted(np.unique(sources[syn_mask])) if cell_list is None else cell_list
        for mname, s in scores.items():
            thr = float(np.quantile(s[pb_nat_eval], 0.99))
            s_nat = s[pb_nat_eval]
            tprs, aucs = [], []
            for c in active_cells:
                cm = syn_mask & (sources == c)
                if not cm.any():
                    continue
                sc_c = s[cm]
                tprs.append(float((sc_c > thr).mean() * 100.0))
                aucs.append(
                    float(
                        roc_auc_score(
                            np.concatenate([np.zeros(len(s_nat)), np.ones(len(sc_c))]),
                            np.concatenate([s_nat, sc_c]),
                        )
                    )
                )
            out[mname] = {"tpr1_pool": round(float(np.mean(tprs)), 2), "auroc": round(float(np.mean(aucs)), 4)}
        return out

    summary = {
        "pb_homolog_3": summarize_group(HOMOLOG_HARD, pb_syn_eval),
        "pb_uncond_hard_5": summarize_group(UNCOND_HARD, pb_syn_eval),
        "pb_hard_12": summarize_group(HARD12_PB, pb_syn_eval),
        "w55_hard_13": summarize_group(None, w55_eval),
        "pb_struct_easy_5": summarize_group(STRUCT_EASY, pb_syn_eval),
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"[saved] {OUT_JSON}")
    for gname, gdict in summary.items():
        print(f"\n[{gname}]")
        for mname, vals in gdict.items():
            print(f"  {mname:22s}: TPR@1%Pool = {vals['tpr1_pool']:5.2f}% | AUROC = {vals['auroc']:.4f}")


if __name__ == "__main__":
    main()
