#!/usr/bin/env python3
"""Comprehensive apples-to-apples verification & 5-fold comparison of
ProGen3-3B Frozen (L4+L20+L23 pc64 logit2, strict fold-local) vs
ESM-2 650M Frozen (L6+L32+L33 pc64 logit2, strict fold-local head_export) and
ESM-2 650M LoRA all33 r=8, including 2-way & 3-way OOB-Z blends, Fold-0 LOAO-4
blends, paired-template homolog win rates, natural-stratum recency check, and
full checkpoint integrity audit.

Outputs:
  round2/progen3_3b_v44_frozen/comparison_vs_esm2_report.txt
  round2/progen3_3b_v44_frozen/comparison_vs_esm2_summary.json
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

ROUND2_DIR = Path(__file__).resolve().parent
V4_DIR = ROUND2_DIR / "v4_split"
for _p in (str(ROUND2_DIR), str(V4_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import detector_head_v2_7 as hd27
import train_esm2_v44_sweep as sw
from v4_split_loader import NAT_STRATA_ORDER, V4Dataset, V4Split, build_v4_split, load_v4_dataset

P3_DIR = ROUND2_DIR / "progen3_3b_v44_frozen"
ESM_FR_DIR = ROUND2_DIR / "esm2_v44_head_export"
ESM_FR_GEN_DIR = ROUND2_DIR / "esm2_v44_head_2x2" / "gen"
ESM_LORA_DIR = ROUND2_DIR / "esm2_v44_lora_all33" / "lora"
PAIRS_ALIGN_TSV = ROUND2_DIR / "homolog_ceiling_v44" / "matched_pair_alignments.tsv"

FOLDS = [0, 1, 2, 3, 4]
HOMOLOG_CELLS = ("poet2_homolog", "dayhoff_3b_homolog", "protmamba_qlfix")
STRUCT_CELLS = ("ESM-3_Open", "ESM-IF1", "ProteinMPNN", "Saprot", "dplm2_650m_invfold", "poet2_struct")
PROGEN_LINEAGE_EXTRA = {"pg2_fulldist_clean"}  # caught in prior audit: ProGen2 cell sitting in neutral_19


def oob_z_stats(oob_nat_logits: np.ndarray, oob_nat_strata: Optional[np.ndarray] = None) -> Tuple[float, float]:
    """Unweighted OOB natural mean & std (exact match to ProteinLens `compute_oob_calibration`)."""
    del oob_nat_strata
    x = np.asarray(oob_nat_logits, dtype=np.float64)
    return float(x.mean()), float(max(x.std(), 1e-12))


def z_transform(arr: np.ndarray, mu: float, sd: float) -> np.ndarray:
    return (np.asarray(arr, dtype=np.float64) - mu) / sd


def eval_arm_logits(
    ds: V4Dataset,
    sp: V4Split,
    eval_layout: Dict[str, Any],
    eval_logits: np.ndarray,
    oob_nat_logits: np.ndarray,
) -> Dict[str, Any]:
    syn_d, nat_s, syn_crop, nat_crop = sw.unpack_eval_logits(eval_logits, eval_layout)
    m = sw.eval_fold_metrics_v4(
        ds=ds,
        sp=sp,
        syn_by_cell=syn_d,
        nat_scores=nat_s,
        syn_crop_scores=syn_crop,
        nat_crop_scores=nat_crop,
        oob_nat_scores=oob_nat_logits,
    )
    # Add strict Neutral-18 (neutral_19 minus pg2_fulldist_clean)
    per_cell = m["per_cell"]
    neut19_cells = [c for c in ds.family_slices.get("neutral_19", []) if c in per_cell]
    neut18_cells = [c for c in neut19_cells if c not in PROGEN_LINEAGE_EXTRA]
    nonesm_cells = [c for c in per_cell if per_cell[c]["family_group"] != "esm_lineage"]
    nonprogen_cells = [
        c for c in per_cell
        if per_cell[c]["family_group"] != "progen_lineage" and c not in PROGEN_LINEAGE_EXTRA
    ]
    homol_cells = [c for c in HOMOLOG_CELLS if c in per_cell]
    struct_cells = [c for c in STRUCT_CELLS if c in per_cell]
    m["custom_slices"] = {
        "neutral_18_pauc2": float(np.mean([per_cell[c]["pauc2_bal"] for c in neut18_cells])) if neut18_cells else float("nan"),
        "neutral_18_tpr1": float(np.mean([per_cell[c]["tpr1_bal"] for c in neut18_cells])) if neut18_cells else float("nan"),
        "nonesm_pauc2": float(np.mean([per_cell[c]["pauc2_bal"] for c in nonesm_cells])) if nonesm_cells else float("nan"),
        "nonprogen_pauc2": float(np.mean([per_cell[c]["pauc2_bal"] for c in nonprogen_cells])) if nonprogen_cells else float("nan"),
        "homol_pauc2": float(np.mean([per_cell[c]["pauc2_bal"] for c in homol_cells])) if homol_cells else float("nan"),
        "homol_tpr1": float(np.mean([per_cell[c]["tpr1_bal"] for c in homol_cells])) if homol_cells else float("nan"),
        "struct_pauc2": float(np.mean([per_cell[c]["pauc2_bal"] for c in struct_cells])) if struct_cells else float("nan"),
    }
    return m


def audit_progen3_checkpoints(expected_sha: str) -> List[Dict[str, Any]]:
    rows = []
    for fi in FOLDS:
        ckpt_p = P3_DIR / "checkpoints" / f"fold{fi}__L4+L20+L23_pc64__logit2_ckpt.pt"
        main_p = P3_DIR / "main" / f"fold{fi}__L4+L20+L23_pc64__logit2.pt"
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        mn = torch.load(main_p, map_location="cpu", weights_only=False)

        assert ck["split_version"] == "v4.4", f"fold {fi} bad split_version"
        assert ck["split_sha256"] == expected_sha, f"fold {fi} split_sha256 mismatch"
        assert ck["basis_exclude_folds"] == [fi], f"fold {fi} basis_exclude_folds={ck['basis_exclude_folds']}"
        assert ck["layers"] == [4, 20, 23], f"fold {fi} layers={ck['layers']}"
        assert ck["d_in"] == 222 and ck["d_model"] == 128, f"fold {fi} dims mismatch"
        assert ck["direction_mode"] == "bidir", f"fold {fi} direction_mode={ck['direction_mode']}"

        # Verify strict=True model loading and finite dummy forward pass for all 3 seeds
        n_seeds = len(ck["seed_state_dicts"])
        assert n_seeds == 3, f"fold {fi} n_seeds={n_seeds}"
        x_dummy = torch.randn(2, 32, ck["d_in"])
        m_dummy = torch.ones(2, 32, dtype=torch.bool)
        for s_idx, sd_dict in enumerate(ck["seed_state_dicts"]):
            model = hd27.V27CleanPerTokenDetector(
                d_in=ck["d_in"],
                d_model=ck["d_model"],
                n_heads=ck["head_n_heads"],
                conv_kernel=ck["head_conv_kernel"],
                dropout=ck["head_dropout"],
            )
            model.load_state_dict(sd_dict, strict=True)
            model.eval()
            with torch.no_grad():
                out, _, _ = model(x_dummy, m_dummy)
            assert torch.isfinite(out).all(), f"fold {fi} seed {s_idx} non-finite forward"

        # Verify OOB calibration matches main artifact
        mu_m, sd_m = oob_z_stats(mn["ens_oob_nat_logits"], mn["oob_nat_strata"])
        oob_cal = ck["oob_calibration"]
        assert abs(oob_cal["oob_nat_mean"] - mu_m) < 1e-4, f"fold {fi} oob mean mismatch"
        assert abs(oob_cal["oob_nat_std"] - sd_m) < 1e-4, f"fold {fi} oob std mismatch"
        pre = ck["preprocessor"]
        assert set(pre["B_by_layer"].keys()) == {4, 20, 23}
        assert pre["mu_f_tok_selected"].shape == (20, 222)

        rows.append({
            "fold": fi,
            "size_mb": ckpt_p.stat().st_size / (1024 * 1024),
            "basis_exclude_folds": ck["basis_exclude_folds"],
            "n_seeds": n_seeds,
            "oob_mean": round(oob_cal["oob_nat_mean"], 5),
            "oob_std": round(oob_cal["oob_nat_std"], 5),
            "oob_thr_1pct_bal": round(oob_cal["oob_thr_1pct_bal"], 5),
            "ok": True,
        })
    return rows


def load_stage1_greedy() -> List[Dict[str, Any]]:
    st_dir = P3_DIR / "stage1_greedy"
    out = []
    for p in sorted(st_dir.glob("*.pt")):
        d = torch.load(p, map_location="cpu", weights_only=False)
        seeds = d.get("seeds", [])
        oob_vals = [s["oob_metrics"]["oob_cb_pauc2"] for s in seeds if "oob_metrics" in s]
        out.append({
            "file": p.name,
            "layers": d.get("layers"),
            "stats_mode": d.get("stats_mode"),
            "oob_mean": float(np.mean(oob_vals)) if oob_vals else float("nan"),
            "test_pauc2": float(d["ens_test_metrics"]["cb_pauc2_bal"]),
            "test_tpr1": float(d["ens_test_metrics"]["cb_tpr1_bal"]),
        })
    return out


def summarize_folds(fold_map: Dict[int, Dict[str, Any]], folds: Sequence[int]) -> Dict[str, float]:
    def _arr(fn):
        return np.array([fn(fold_map[f]) for f in folds], dtype=np.float64)

    out = {}
    specs = {
        "pauc2": lambda m: m["cb_pauc2_bal"],
        "neut18": lambda m: m["custom_slices"]["neutral_18_pauc2"],
        "nonesm": lambda m: m["custom_slices"]["nonesm_pauc2"],
        "nonprogen": lambda m: m["custom_slices"]["nonprogen_pauc2"],
        "struct": lambda m: m["custom_slices"]["struct_pauc2"],
        "homol": lambda m: m["custom_slices"]["homol_pauc2"],
        "homol_tpr1": lambda m: m["custom_slices"]["homol_tpr1"],
        "tpr1_bal": lambda m: m["cb_tpr1_bal"],
        "tpr1_maxst": lambda m: m["cb_tpr1_maxst"],
        "auroc": lambda m: m["cb_auroc_bal"],
        "dark_fpr": lambda m: m["fpr_stratum_at_bal1"].get("DarkMatter_Metagenomic", float("nan")),
        "post21_fpr": lambda m: m["fpr_stratum_at_bal1"].get("Post2021_Temporal", float("nan")),
        "pre21_fpr": lambda m: m["fpr_stratum_at_bal1"].get("Pre2021_InDist", float("nan")),
        "excised_fpr": lambda m: m["fpr_stratum_at_bal1"].get("Excised_Domains", float("nan")),
        "crop_nat": lambda m: m["crop_nat_fpr_at_bal1"],
        "oob_te_fpr": lambda m: m["oob_calibration"].get("test_fpr_bal_at_oob_bal1", float("nan")),
    }
    for k, fn in specs.items():
        a = _arr(fn)
        out[f"{k}_mean"] = float(np.nanmean(a))
        out[f"{k}_std"] = float(np.nanstd(a))
    return out


def compute_paired_homolog_stats(
    oof_scores_by_arm: Dict[str, Dict[int, float]],
) -> Dict[str, Any]:
    """Compute paired-template win rate P(s(syn) > s(template)) on bg_nat-paired homolog sequences."""
    pairs = []
    with open(PAIRS_ALIGN_TSV) as f:
        r = csv.DictReader(f, delimiter="\t")
        for row in r:
            if row["cell"] in HOMOLOG_CELLS and row["nat_role"] == "bg_nat":
                pairs.append({
                    "syn_idx": int(row["syn_v4_idx"]),
                    "nat_idx": int(row["nat_v4_idx"]),
                    "cell": row["cell"],
                    "pid": float(row["pid_global"]),
                })

    bins = [("<35%", 0.0, 0.35), ("35-55%", 0.35, 0.55), ("55-70%", 0.55, 0.70), (">=70%", 0.70, 1.01)]
    res: Dict[str, Any] = {}
    for arm, sc_map in oof_scores_by_arm.items():
        arm_res: Dict[str, Any] = {"by_cell": {}, "by_pid": {}}
        for cell in HOMOLOG_CELLS:
            wins = []
            for p in pairs:
                if p["cell"] != cell:
                    continue
                if p["syn_idx"] in sc_map and p["nat_idx"] in sc_map:
                    wins.append(1.0 if sc_map[p["syn_idx"]] > sc_map[p["nat_idx"]] else 0.0)
            arm_res["by_cell"][cell] = {"n": len(wins), "win_rate": float(np.mean(wins)) if wins else float("nan")}
        for bname, lo, hi in bins:
            wins = []
            for p in pairs:
                if lo <= p["pid"] < hi and p["syn_idx"] in sc_map and p["nat_idx"] in sc_map:
                    wins.append(1.0 if sc_map[p["syn_idx"]] > sc_map[p["nat_idx"]] else 0.0)
            arm_res["by_pid"][bname] = {"n": len(wins), "win_rate": float(np.mean(wins)) if wins else float("nan")}
        res[arm] = arm_res
    return res


def main() -> None:
    ds = load_v4_dataset(V4_DIR)
    expected_sha = ds.split_sha256

    # 1. Audit ProGen3 checkpoints
    ckpt_audit = audit_progen3_checkpoints(expected_sha)
    stage1_rows = load_stage1_greedy()

    # 2. Load all 5 folds for the 3 core arms
    arms_raw: Dict[str, Dict[int, Dict[str, Any]]] = {"esm2_fr": {}, "esm2_lora": {}, "progen3_fr": {}}
    splits: Dict[int, V4Split] = {}

    for fi in FOLDS:
        sp = build_v4_split(ds, test_fold=fi, protocol="full", oob_shards_count=1)
        splits[fi] = sp

        p3 = torch.load(P3_DIR / "main" / f"fold{fi}__L4+L20+L23_pc64__logit2.pt", map_location="cpu", weights_only=False)
        ef = torch.load(ESM_FR_DIR / "main" / f"fold{fi}__L6+L32+L33_pc64__logit2.pt", map_location="cpu", weights_only=False)
        el = torch.load(ESM_LORA_DIR / f"main_r8_fold{fi}.pt", map_location="cpu", weights_only=False)

        assert p3["split_sha256"] == ef["split_sha256"] == el["split_sha256"] == expected_sha
        assert np.array_equal(p3["eval_global"], ef["eval_global"])
        assert np.array_equal(p3["eval_global"], el["eval_global"])
        assert np.array_equal(p3["oob_nat_strata"], ef["oob_nat_strata"])
        assert np.array_equal(p3["oob_nat_strata"], el["oob_nat_strata"])

        arms_raw["progen3_fr"][fi] = {
            "eval_logits": np.asarray(p3["ens_eval_logits"], dtype=np.float64),
            "oob_nat_logits": np.asarray(p3["ens_oob_nat_logits"], dtype=np.float64),
            "oob_nat_strata": np.asarray(p3["oob_nat_strata"], dtype=np.int64),
            "eval_layout": p3["eval_layout"],
            "eval_global": np.asarray(p3["eval_global"], dtype=np.int64),
        }
        arms_raw["esm2_fr"][fi] = {
            "eval_logits": np.asarray(ef["ens_eval_logits"], dtype=np.float64),
            "oob_nat_logits": np.asarray(ef["ens_oob_nat_logits"], dtype=np.float64),
            "oob_nat_strata": np.asarray(ef["oob_nat_strata"], dtype=np.int64),
            "eval_layout": ef["eval_layout"],
            "eval_global": np.asarray(ef["eval_global"], dtype=np.int64),
        }
        arms_raw["esm2_lora"][fi] = {
            "eval_logits": np.asarray(el["logits"]["bestwise"], dtype=np.float64),
            "oob_nat_logits": np.asarray(el["oob_nat_logits"]["bestwise"], dtype=np.float64),
            "oob_nat_strata": np.asarray(el["oob_nat_strata"], dtype=np.int64),
            "eval_layout": el["eval_layout"],
            "eval_global": np.asarray(el["eval_global"], dtype=np.int64),
        }

    # Precompute OOB-Z normalized logits per arm & fold
    z_eval: Dict[str, Dict[int, np.ndarray]] = defaultdict(dict)
    z_oob: Dict[str, Dict[int, np.ndarray]] = defaultdict(dict)
    for arm in ("esm2_fr", "esm2_lora", "progen3_fr"):
        for fi in FOLDS:
            d = arms_raw[arm][fi]
            mu, sd = oob_z_stats(d["oob_nat_logits"], d["oob_nat_strata"])
            z_eval[arm][fi] = z_transform(d["eval_logits"], mu, sd)
            z_oob[arm][fi] = z_transform(d["oob_nat_logits"], mu, sd)

    # Define models & blends (all strictly OOB-Z standardized!)
    configs: List[Tuple[str, Tuple[float, float, float]]] = [
        ("ProGen3-3B Frozen (fold-local)", (0.0, 0.0, 1.0)),
        ("ESM-2 650M Frozen (fold-local)", (1.0, 0.0, 0.0)),
        ("ESM-2 650M LoRA all33 r=8", (0.0, 1.0, 0.0)),
        ("2-Way Frozen (50 ESM2-Fr / 50 P3-Fr)", (0.5, 0.0, 0.5)),
        ("2-Way Cross-Par (50 LoRA / 50 P3-Fr)", (0.0, 0.5, 0.5)),
        ("2-Way ESM-2 Blend (50 Fr / 50 LoRA)", (0.5, 0.5, 0.0)),
        ("3-Way Equal (33.3 / 33.3 / 33.3)", (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)),
        ("3-Way (40 ESM2-Fr / 40 LoRA / 20 P3)", (0.4, 0.4, 0.2)),
        ("3-Way (35 ESM2-Fr / 45 LoRA / 20 P3)", (0.35, 0.45, 0.20)),
        ("3-Way (40 ESM2-Fr / 45 LoRA / 15 P3)", (0.40, 0.45, 0.15)),
    ]

    metrics_by_cfg: Dict[str, Dict[int, Dict[str, Any]]] = defaultdict(dict)
    oof_scores_by_arm: Dict[str, Dict[int, float]] = defaultdict(dict)

    for cname, (w_fr, w_lo, w_p3) in configs:
        for fi in FOLDS:
            ev = w_fr * z_eval["esm2_fr"][fi] + w_lo * z_eval["esm2_lora"][fi] + w_p3 * z_eval["progen3_fr"][fi]
            ob = w_fr * z_oob["esm2_fr"][fi] + w_lo * z_oob["esm2_lora"][fi] + w_p3 * z_oob["progen3_fr"][fi]
            # For single arms, raw logits vs OOB-Z logits are strictly monotone, identical ROC/FPR
            m = eval_arm_logits(ds, splits[fi], arms_raw["progen3_fr"][fi]["eval_layout"], ev, ob)
            metrics_by_cfg[cname][fi] = m
            if cname in (
                "ProGen3-3B Frozen (fold-local)",
                "ESM-2 650M Frozen (fold-local)",
                "ESM-2 650M LoRA all33 r=8",
                "2-Way ESM-2 Blend (50 Fr / 50 LoRA)",
                "3-Way Equal (33.3 / 33.3 / 33.3)",
                "3-Way (40 ESM2-Fr / 40 LoRA / 20 P3)",
            ):
                # Record non-crop test sequences (syn cells + nat_slice) keyed by v4 global idx
                lay = arms_raw["progen3_fr"][fi]["eval_layout"]
                gids = arms_raw["progen3_fr"][fi]["eval_global"]
                end_nat = lay["nat_slice"][1]
                for i in range(end_nat):
                    oof_scores_by_arm[cname][int(gids[i])] = float(ev[i])

    # Nested-CV 3-way simplex weight selection (strictly out-of-fold, uniform 0.05-step simplex!)
    from sklearn.metrics import roc_auc_score as _roc_auc

    def _fast_cb_pauc2_bal(ev: np.ndarray, sp: V4Split, lay: Dict[str, Any]) -> float:
        ns0, ns1 = lay["nat_slice"]
        ns = ev[ns0:ns1]
        st_ids = np.asarray(sp.test_nat_strata, dtype=np.int64)
        valid_sids = [int(s) for s in range(len(NAT_STRATA_ORDER)) if int(np.sum(st_ids == s)) > 0]
        nat_w_bal = np.zeros(len(ns), dtype=np.float64)
        for s in valid_sids:
            m = st_ids == s
            nat_w_bal[m] = (1.0 / float(len(valid_sids))) / float(np.sum(m))
        vals = []
        for c in sp.test_cells:
            c0, c1 = lay["cell_slices"][c]
            sc = ev[c0:c1]
            if len(sc) == 0:
                continue
            y = np.r_[np.ones(len(sc), dtype=np.int32), np.zeros(len(ns), dtype=np.int32)]
            scores = np.r_[sc, ns]
            w_bal = np.r_[np.full(len(sc), 1.0 / float(len(sc)), dtype=np.float64), nat_w_bal]
            vals.append(float(_roc_auc(y, scores, max_fpr=0.02, sample_weight=w_bal)))
        return float(np.mean(vals))

    grid = []
    for a in range(0, 11):
        for b in range(0, 11 - a):
            c = 10 - a - b
            grid.append((a / 10.0, b / 10.0, c / 10.0))
    for extra in [(0.35, 0.45, 0.20), (0.40, 0.45, 0.15), (0.45, 0.40, 0.15), (0.35, 0.40, 0.25), (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)]:
        if extra not in grid:
            grid.append(extra)
    grid_pauc2: Dict[Tuple[float, float, float], Dict[int, float]] = {w: {} for w in grid}
    for w in grid:
        w_fr, w_lo, w_p3 = w
        for fi in FOLDS:
            ev = w_fr * z_eval["esm2_fr"][fi] + w_lo * z_eval["esm2_lora"][fi] + w_p3 * z_eval["progen3_fr"][fi]
            grid_pauc2[w][fi] = _fast_cb_pauc2_bal(ev, splits[fi], arms_raw["progen3_fr"][fi]["eval_layout"])

    nested_weights = {}
    nested_fold_metrics = {}
    for fi in FOLDS:
        train_f = [f for f in FOLDS if f != fi]
        best_w = max(grid, key=lambda w: float(np.mean([grid_pauc2[w][f] for f in train_f])))
        nested_weights[fi] = best_w
        w_fr, w_lo, w_p3 = best_w
        ev = w_fr * z_eval["esm2_fr"][fi] + w_lo * z_eval["esm2_lora"][fi] + w_p3 * z_eval["progen3_fr"][fi]
        ob = w_fr * z_oob["esm2_fr"][fi] + w_lo * z_oob["esm2_lora"][fi] + w_p3 * z_oob["progen3_fr"][fi]
        nested_fold_metrics[fi] = eval_arm_logits(ds, splits[fi], arms_raw["progen3_fr"][fi]["eval_layout"], ev, ob)
    metrics_by_cfg["3-Way Nested-CV Opt"] = nested_fold_metrics

    # 3. Correlation matrix across arms (natural & synthetic, 5-fold mean)
    corr_nat = defaultdict(list)
    corr_syn = defaultdict(list)
    pairs_arms = [("esm2_fr", "esm2_lora"), ("esm2_fr", "progen3_fr"), ("esm2_lora", "progen3_fr")]
    for fi in FOLDS:
        lay = arms_raw["progen3_fr"][fi]["eval_layout"]
        ns0, ns1 = lay["nat_slice"]
        for a, b in pairs_arms:
            va = z_eval[a][fi]
            vb = z_eval[b][fi]
            corr_nat[(a, b)].append(float(np.corrcoef(va[ns0:ns1], vb[ns0:ns1])[0, 1]))
            corr_syn[(a, b)].append(float(np.corrcoef(va[:ns0], vb[:ns0])[0, 1]))

    # 4. Fold-0 Generalization protocols (individual + 2-way + 3-way blends)
    gen_protocols = [
        "loao_Dayhoff",
        "loao_EvoDiff",
        "loao_PoET-2",
        "loao_ProtMamba",
        "lofo_esm_lineage_strict",
        "lofo_progen_lineage_strict",
        "loco_homolog_strict",
    ]
    gen_results: Dict[str, Dict[str, Any]] = {}
    for proto in gen_protocols:
        sp_g = build_v4_split(ds, test_fold=0, protocol=proto, oob_shards_count=1)
        p3_p = P3_DIR / "gen" / f"{proto}__L4+L20+L23_pc64__logit2.pt"
        p3_g = torch.load(p3_p, map_location="cpu", weights_only=False)
        lay_g = p3_g["eval_layout"]
        mu_p3, sd_p3 = oob_z_stats(p3_g["ens_oob_nat_logits"], p3_g["oob_nat_strata"])
        z_p3_ev = z_transform(p3_g["ens_eval_logits"], mu_p3, sd_p3)
        z_p3_ob = z_transform(p3_g["ens_oob_nat_logits"], mu_p3, sd_p3)
        entry: Dict[str, Any] = {
            "progen3_fr": eval_arm_logits(ds, sp_g, lay_g, z_p3_ev, z_p3_ob),
        }

        ef_p = ESM_FR_GEN_DIR / f"{proto}__L6+L32+L33_pc64__logit2.pt"
        el_p = ESM_LORA_DIR / f"gen_r8_{proto}_fold0.pt"
        if ef_p.exists() and el_p.exists():
            ef_g = torch.load(ef_p, map_location="cpu", weights_only=False)
            el_g = torch.load(el_p, map_location="cpu", weights_only=False)
            assert np.array_equal(p3_g["eval_global"], ef_g["eval_global"])
            assert np.array_equal(p3_g["eval_global"], el_g["eval_global"])
            mu_ef, sd_ef = oob_z_stats(ef_g["ens_oob_nat_logits"], ef_g["oob_nat_strata"])
            z_ef_ev = z_transform(ef_g["ens_eval_logits"], mu_ef, sd_ef)
            z_ef_ob = z_transform(ef_g["ens_oob_nat_logits"], mu_ef, sd_ef)
            mu_el, sd_el = oob_z_stats(el_g["oob_nat_logits"]["bestwise"], el_g["oob_nat_strata"])
            z_el_ev = z_transform(el_g["logits"]["bestwise"], mu_el, sd_el)
            z_el_ob = z_transform(el_g["oob_nat_logits"]["bestwise"], mu_el, sd_el)

            entry["esm2_fr"] = eval_arm_logits(ds, sp_g, lay_g, z_ef_ev, z_ef_ob)
            entry["esm2_lora"] = eval_arm_logits(ds, sp_g, lay_g, z_el_ev, z_el_ob)
            entry["blend2_esm2"] = eval_arm_logits(ds, sp_g, lay_g, 0.5 * z_ef_ev + 0.5 * z_el_ev, 0.5 * z_ef_ob + 0.5 * z_el_ob)
            entry["blend3_eq"] = eval_arm_logits(
                ds, sp_g, lay_g,
                (z_ef_ev + z_el_ev + z_p3_ev) / 3.0,
                (z_ef_ob + z_el_ob + z_p3_ob) / 3.0,
            )
            entry["blend3_404020"] = eval_arm_logits(
                ds, sp_g, lay_g,
                0.4 * z_ef_ev + 0.4 * z_el_ev + 0.2 * z_p3_ev,
                0.4 * z_ef_ob + 0.4 * z_el_ob + 0.2 * z_p3_ob,
            )
        gen_results[proto] = entry

    # 5. Paired-template homolog win rates
    paired_homolog = compute_paired_homolog_stats(oof_scores_by_arm)

    # 6. Per-cell 5-fold mean pAUC2 across key models
    all_cells = sorted(metrics_by_cfg["ProGen3-3B Frozen (fold-local)"][0]["per_cell"].keys())
    per_cell_table = []
    for c in all_cells:
        row = {"cell": c, "family": ds.cell_to_family[c], "cond": ds.cell_to_cond[c]}
        for tag, cname in [
            ("p3", "ProGen3-3B Frozen (fold-local)"),
            ("ef", "ESM-2 650M Frozen (fold-local)"),
            ("el", "ESM-2 650M LoRA all33 r=8"),
            ("b2", "2-Way ESM-2 Blend (50 Fr / 50 LoRA)"),
            ("b3eq", "3-Way Equal (33.3 / 33.3 / 33.3)"),
            ("b3_404020", "3-Way (40 ESM2-Fr / 40 LoRA / 20 P3)"),
        ]:
            row[tag] = float(np.mean([metrics_by_cfg[cname][fi]["per_cell"][c]["pauc2_bal"] for fi in FOLDS]))
        row["delta_b3eq_vs_b2"] = row["b3eq"] - row["b2"]
        row["delta_p3_vs_ef"] = row["p3"] - row["ef"]
        per_cell_table.append(row)

    # Build human-readable report
    lines: List[str] = []
    lines.append("=" * 132)
    lines.append("PROGEN3-3B FROZEN vs ESM-2 650M (FROZEN + LoRA r=8) — FULL 5-FOLD v4.4 COMPARISON & 3-WAY BLEND REPORT")
    lines.append("=" * 132)

    lines.append("\n1. CHECKPOINT INTEGRITY AUDIT (progen3_3b_v44_frozen/checkpoints/fold{0..4}, strict=True + finite forward + OOB match):")
    for r in ckpt_audit:
        lines.append(
            f"   Fold {r['fold']}: OK | size={r['size_mb']:.2f} MB | basis_exclude_folds={r['basis_exclude_folds']} | "
            f"seeds={r['n_seeds']} | oob_mu={r['oob_mean']:+.4f} sd={r['oob_std']:.4f} thr1%_bal={r['oob_thr_1pct_bal']:+.4f}"
        )

    lines.append("\n2. STAGE-1 FOLD-0 GREEDY LAYER SELECTION TRACE (ProGen3-3B, 24 layers, raw_pcs):")
    for r in stage1_rows:
        lines.append(f"   {r['file']:<38s} | layers={str(r['layers']):<14s} | OOB={r['oob_mean']:.4f} | Te pA2={r['test_pauc2']:.4f} | Te TPR1={r['test_tpr1']*100:5.2f}%")

    lines.append("\n3. FULL 5-FOLD CV COMPARISON (Matched Folds=[0..4], exact v4.4 evaluator, strict fold-local PCA bases):")
    hdr = (
        f"  {'Model / Blend':<38s} | {'All31 pA2':>13s} | {'Neut18':>7s} | {'NonESM':>7s} | {'NonPG':>7s} | "
        f"{'Struct':>7s} | {'Homol':>7s} | {'TPR1(b)':>7s} | {'TPR1(mS)':>8s} | {'DarkFPR':>7s} | {'OOB->Te':>7s}"
    )
    lines.append(hdr)
    lines.append("  " + "-" * (len(hdr) - 2))
    ordered_names = [c[0] for c in configs] + ["3-Way Nested-CV Opt"]
    summary_json: Dict[str, Any] = {
        "checkpoint_audit": ckpt_audit,
        "stage1_greedy": stage1_rows,
        "main_5fold": {},
        "dev_f01_vs_untouched_f234": {},
        "per_fold_pauc2": {},
        "nested_weights": {str(k): list(v) for k, v in nested_weights.items()},
        "correlations": {},
        "gen_fold0": {},
        "paired_homolog": paired_homolog,
        "per_cell": per_cell_table,
    }
    for cname in ordered_names:
        s5 = summarize_folds(metrics_by_cfg[cname], FOLDS)
        s01 = summarize_folds(metrics_by_cfg[cname], [0, 1])
        s234 = summarize_folds(metrics_by_cfg[cname], [2, 3, 4])
        summary_json["main_5fold"][cname] = s5
        summary_json["dev_f01_vs_untouched_f234"][cname] = {"F01": s01["pauc2_mean"], "F234": s234["pauc2_mean"]}
        summary_json["per_fold_pauc2"][cname] = [round(metrics_by_cfg[cname][f]["cb_pauc2_bal"], 5) for f in FOLDS]
        lines.append(
            f"  {cname:<38s} | {s5['pauc2_mean']:.4f}±{s5['pauc2_std']:.4f} | {s5['neut18_mean']:.4f} | "
            f"{s5['nonesm_mean']:.4f} | {s5['nonprogen_mean']:.4f} | {s5['struct_mean']:.4f} | {s5['homol_mean']:.4f} | "
            f"{s5['tpr1_bal_mean']*100:6.2f}% | {s5['tpr1_maxst_mean']*100:7.2f}% | {s5['dark_fpr_mean']*100:6.2f}% | {s5['oob_te_fpr_mean']*100:6.2f}%"
        )

    lines.append("\n4. FOLD-BY-FOLD BREAKDOWN & DEV [0,1] vs UNTOUCHED [2,3,4] GENERALIZATION CHECK:")
    lines.append(f"  {'Model / Blend':<38s} |    F0     F1     F2     F3     F4  |  F01    F234   (F234-F01)")
    lines.append("  " + "-" * 100)
    for cname in [
        "ProGen3-3B Frozen (fold-local)",
        "ESM-2 650M Frozen (fold-local)",
        "ESM-2 650M LoRA all33 r=8",
        "2-Way ESM-2 Blend (50 Fr / 50 LoRA)",
        "3-Way Equal (33.3 / 33.3 / 33.3)",
        "3-Way (40 ESM2-Fr / 40 LoRA / 20 P3)",
        "3-Way Nested-CV Opt",
    ]:
        vals = [metrics_by_cfg[cname][f]["cb_pauc2_bal"] for f in FOLDS]
        f01 = float(np.mean(vals[:2]))
        f234 = float(np.mean(vals[2:]))
        vstr = " ".join(f"{v:.4f}" for v in vals)
        lines.append(f"  {cname:<38s} | {vstr} | {f01:.4f} {f234:.4f} ({f234 - f01:+.4f})")

    b2_vals = np.array([metrics_by_cfg["2-Way ESM-2 Blend (50 Fr / 50 LoRA)"][f]["cb_pauc2_bal"] for f in FOLDS])
    b3_eq_vals = np.array([metrics_by_cfg["3-Way Equal (33.3 / 33.3 / 33.3)"][f]["cb_pauc2_bal"] for f in FOLDS])
    b3_40_vals = np.array([metrics_by_cfg["3-Way (40 ESM2-Fr / 40 LoRA / 20 P3)"][f]["cb_pauc2_bal"] for f in FOLDS])
    b3_nest_vals = np.array([metrics_by_cfg["3-Way Nested-CV Opt"][f]["cb_pauc2_bal"] for f in FOLDS])
    lines.append(f"\n  Paired fold-by-fold lift over 2-Way ESM-2 Blend:")
    lines.append(f"    3-Way Equal (33/33/33):  mean={np.mean(b3_eq_vals - b2_vals):+.4f}  per-fold={[round(float(x), 4) for x in (b3_eq_vals - b2_vals)]}  wins={int(np.sum(b3_eq_vals > b2_vals))}/5")
    lines.append(f"    3-Way (40/40/20):        mean={np.mean(b3_40_vals - b2_vals):+.4f}  per-fold={[round(float(x), 4) for x in (b3_40_vals - b2_vals)]}  wins={int(np.sum(b3_40_vals > b2_vals))}/5")
    lines.append(f"    3-Way Nested-CV Opt:     mean={np.mean(b3_nest_vals - b2_vals):+.4f}  per-fold={[round(float(x), 4) for x in (b3_nest_vals - b2_vals)]}  wins={int(np.sum(b3_nest_vals > b2_vals))}/5")
    lines.append(f"    Nested-CV chosen weights (Fr, LoRA, P3): { {f: [round(x,2) for x in w] for f, w in nested_weights.items()} }")

    lines.append("\n5. CROSS-PARADIGM LOGIT CORRELATION MATRIX (5-Fold Mean ± Std):")
    for a, b in pairs_arms:
        rn_m, rn_s = float(np.mean(corr_nat[(a, b)])), float(np.std(corr_nat[(a, b)]))
        rs_m, rs_s = float(np.mean(corr_syn[(a, b)])), float(np.std(corr_syn[(a, b)]))
        summary_json["correlations"][f"{a}_vs_{b}"] = {"r_nat_mean": rn_m, "r_nat_std": rn_s, "r_syn_mean": rs_m, "r_syn_std": rs_s}
        lines.append(f"   {a:<12s} vs {b:<12s} | r_nat = {rn_m:.4f} ± {rn_s:.4f} | r_syn = {rs_m:.4f} ± {rs_s:.4f}")

    lines.append("\n6. NATURAL STRATUM FPR AT BALANCED 1% THRESHOLD (Corpus-Recency / DarkMatter Audit, 5-Fold Mean):")
    lines.append(f"  {'Model / Blend':<38s} | {'Pre2021':>8s} | {'Post2021':>8s} | {'DarkMat':>8s} | {'Excised':>8s} | {'CropNat':>8s}")
    lines.append("  " + "-" * 92)
    for cname in [
        "ProGen3-3B Frozen (fold-local)",
        "ESM-2 650M Frozen (fold-local)",
        "ESM-2 650M LoRA all33 r=8",
        "2-Way ESM-2 Blend (50 Fr / 50 LoRA)",
        "3-Way Equal (33.3 / 33.3 / 33.3)",
        "3-Way (40 ESM2-Fr / 40 LoRA / 20 P3)",
    ]:
        s5 = summarize_folds(metrics_by_cfg[cname], FOLDS)
        lines.append(
            f"  {cname:<38s} | {s5['pre21_fpr_mean']*100:7.2f}% | {s5['post21_fpr_mean']*100:7.2f}% | "
            f"{s5['dark_fpr_mean']*100:7.2f}% | {s5['excised_fpr_mean']*100:7.2f}% | {s5['crop_nat_mean']*100:7.2f}%"
        )

    lines.append("\n7. FOLD-0 GENERALIZATION PROTOCOLS (LOAO-4 + STRICT LOFO/LOCO — STANDALONE & BLENDS):")
    lines.append(f"  {'Protocol':<28s} | {'P3-Fr':>13s} | {'ESM2-Fr*':>13s} | {'ESM2-LoRA':>13s} | {'2W-ESM2':>13s} | {'3W-Eq':>13s} | {'3W-40/40/20':>13s}")
    lines.append("  " + "-" * 124)
    loao_protos = ["loao_Dayhoff", "loao_EvoDiff", "loao_PoET-2", "loao_ProtMamba"]
    for proto in gen_protocols:
        e = gen_results[proto]
        summary_json["gen_fold0"][proto] = {
            k: {"pauc2": v["cb_pauc2_bal"], "tpr1": v["cb_tpr1_bal"], "dark_fpr": v["fpr_stratum_at_bal1"].get("DarkMatter_Metagenomic", float("nan"))}
            for k, v in e.items()
        }
        def _fmt(k):
            if k not in e:
                return f"{'-':>13s}"
            return f"{e[k]['cb_pauc2_bal']:.4f}({e[k]['cb_tpr1_bal']*100:4.1f}%)"
        lines.append(
            f"  {proto:<28s} | {_fmt('progen3_fr')} | {_fmt('esm2_fr')} | {_fmt('esm2_lora')} | "
            f"{_fmt('blend2_esm2')} | {_fmt('blend3_eq')} | {_fmt('blend3_404020')}"
        )
    # LOAO-4 macro mean row
    def _loao_mean(k):
        p = float(np.mean([gen_results[pr][k]["cb_pauc2_bal"] for pr in loao_protos]))
        t = float(np.mean([gen_results[pr][k]["cb_tpr1_bal"] for pr in loao_protos]))
        return f"{p:.4f}({t*100:4.1f}%)"
    lines.append("  " + "-" * 124)
    lines.append(
        f"  {'LOAO-4 Mean':<28s} | {_loao_mean('progen3_fr')} | {_loao_mean('esm2_fr')} | {_loao_mean('esm2_lora')} | "
        f"{_loao_mean('blend2_esm2')} | {_loao_mean('blend3_eq')} | {_loao_mean('blend3_404020')}"
    )
    lines.append("  (*Note: ESM2-Fr Fold-0 gen files come from esm2_v44_head_2x2/gen [all-fold PCA basis]; ProGen3-Fr gen uses Fold-0 basis.)")

    lines.append("\n8. PAIRED-TEMPLATE HOMOLOG WIN RATES P(s(syn) > s(template)) (5-Fold OOF, bg_nat-paired):")
    lines.append(f"  {'Model / Blend':<38s} | {'poet2_h':>8s} | {'dayh_h':>8s} | {'pmamba':>8s} || {'<35%ID':>8s} | {'35-55%':>8s} | {'55-70%':>8s} | {'>=70%':>8s}")
    lines.append("  " + "-" * 112)
    for cname in [
        "ProGen3-3B Frozen (fold-local)",
        "ESM-2 650M Frozen (fold-local)",
        "ESM-2 650M LoRA all33 r=8",
        "2-Way ESM-2 Blend (50 Fr / 50 LoRA)",
        "3-Way Equal (33.3 / 33.3 / 33.3)",
        "3-Way (40 ESM2-Fr / 40 LoRA / 20 P3)",
    ]:
        ph = paired_homolog[cname]
        lines.append(
            f"  {cname:<38s} | {ph['by_cell']['poet2_homolog']['win_rate']*100:7.2f}% | "
            f"{ph['by_cell']['dayhoff_3b_homolog']['win_rate']*100:7.2f}% | "
            f"{ph['by_cell']['protmamba_qlfix']['win_rate']*100:7.2f}% || "
            f"{ph['by_pid']['<35%']['win_rate']*100:7.2f}% | {ph['by_pid']['35-55%']['win_rate']*100:7.2f}% | "
            f"{ph['by_pid']['55-70%']['win_rate']*100:7.2f}% | {ph['by_pid']['>=70%']['win_rate']*100:7.2f}%"
        )

    lines.append("\n9. PER-CELL 5-FOLD MEAN pAUC2(bal) — ALL 31 CELLS (Sorted by 3-Way Equal Lift vs 2-Way ESM-2 Blend):")
    lines.append(f"  {'Cell':<26s} | {'Family':<14s} | {'Cond':<8s} | {'P3-Fr':>7s} | {'ESM2-Fr':>7s} | {'LoRA-r8':>7s} | {'2W-ESM2':>7s} | {'3W-Eq':>7s} | {'3W-40/20':>8s} | {'d(3Weq-2W)':>10s}")
    lines.append("  " + "-" * 124)
    for r in sorted(per_cell_table, key=lambda x: x["delta_b3eq_vs_b2"], reverse=True):
        lines.append(
            f"  {r['cell']:<26s} | {r['family']:<14s} | {r['cond']:<8s} | {r['p3']:.4f} | {r['ef']:.4f} | "
            f"{r['el']:.4f} | {r['b2']:.4f} | {r['b3eq']:.4f} | {r['b3_404020']:8.4f} | {r['delta_b3eq_vs_b2']:+10.4f}"
        )

    report_text = "\n".join(lines) + "\n"
    rep_path = P3_DIR / "comparison_vs_esm2_report.txt"
    json_path = P3_DIR / "comparison_vs_esm2_summary.json"
    rep_path.write_text(report_text)
    json_path.write_text(json.dumps(summary_json, indent=2))
    print(report_text)
    print(f"Saved report -> {rep_path}")
    print(f"Saved summary -> {json_path}")


if __name__ == "__main__":
    main()
