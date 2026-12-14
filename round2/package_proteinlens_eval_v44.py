#!/usr/bin/env python3
"""Package unified ProteinLens v4.4 evaluation scores across ALL classifiers for HuggingFace Datasets."""
from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

ROOT = Path("/home/iodide/projects/pangram-bio")
ROUND2 = ROOT / "round2"
REL_DIR = ROOT / "releases" / "proteinlens-v44-eval"

sys.path.insert(0, str(ROUND2))
import train_esm2_3b_v44_lora as e3l


ARM_5F_SPECS = [
    ("esm2_650m_fr",    "esm2_v44_head_export/oof_predictions_head_2x2.tsv",    "L6+L32+L33_pc64__logit2", "esm2_v44_head_export/checkpoints/fold{f}__L6+L32+L33_pc64__logit2_ckpt.pt", None),
    ("esm2_650m_lora",  "esm2_v44_lora_all33/oof_predictions_esm2_v44.tsv",     "lora_r8_bestwise",        "esm2_v44_lora_all33/lora/main_r8_fold{f}.pt", "bestwise"),
    ("progen3_3b_fr",   "progen3_3b_v44_frozen/oof_predictions_head_2x2.tsv",   "L4+L20+L23_pc64__logit2", "progen3_3b_v44_frozen/checkpoints/fold{f}__L4+L20+L23_pc64__logit2_ckpt.pt", None),
    ("esmc_600m_fr",    "esmc_600m_v44_frozen/oof_predictions_head_2x2.tsv",    "L6+L35+L36_pc64__logit2", "esmc_600m_v44_frozen/checkpoints/fold{f}__L6+L35+L36_pc64__logit2_ckpt.pt", None),
    ("esmc_600m_lora8", "esmc_600m_v44_lora/oof_predictions_esmc_lora_v44.tsv", "lora_r8_bestwise",        "esmc_600m_v44_lora/lora/main_r8_fold{f}.pt", "bestwise"),
    ("esmc_600m_lora16","esmc_600m_v44_lora/oof_predictions_esmc_lora_v44.tsv", "lora_r16_bestwise",       "esmc_600m_v44_lora/lora/main_r16_fold{f}.pt", "bestwise"),
    ("esm2_3b_fr",      "esm2_3b_v44_frozen/oof_predictions_head_2x2.tsv",      "L13+L35+L36_pc64__logit2","esm2_3b_v44_frozen/checkpoints/fold{f}__L13+L35+L36_pc64__logit2_ckpt.pt", None),
    ("esm2_3b_lora4",   "esm2_3b_v44_lora/oof_predictions_esm2_3b_lora_v44.tsv","lora_r4_bestep",          "esm2_3b_v44_lora/lora/main_r4_fold{f}.pt", "bestep"),
]

RAW_ARM_DIRS = {
    "esm2_650m_frozen":   ("esm2_v44_head_export",  ["factorial_report.txt", "factorial_summary.json", "oof_predictions_head_2x2.tsv"]),
    "esm2_650m_lora":     ("esm2_v44_lora_all33",   ["sweep_report.txt", "sweep_summary.json", "oof_predictions_esm2_v44.tsv"]),
    "progen3_3b_frozen":  ("progen3_3b_v44_frozen", ["factorial_report.txt", "factorial_summary.json", "oof_predictions_head_2x2.tsv", "comparison_vs_esm2_report.txt", "comparison_vs_esm2_summary.json"]),
    "esmc_600m_frozen":   ("esmc_600m_v44_frozen",  ["factorial_report.txt", "factorial_summary.json", "oof_predictions_head_2x2.tsv"]),
    "esmc_600m_lora":     ("esmc_600m_v44_lora",    ["sweep_report.txt", "sweep_summary.json", "oof_predictions_esmc_lora_v44.tsv"]),
    "esm2_3b_frozen":     ("esm2_3b_v44_frozen",    ["factorial_report.txt", "factorial_summary.json", "oof_predictions_head_2x2.tsv"]),
    "esm2_3b_lora":       ("esm2_3b_v44_lora",      ["sweep_report.txt", "sweep_summary.json", "oof_predictions_esm2_3b_lora_v44.tsv"]),
    "ankh3_lora_pilot":   ("ankh3_v44_lora",        ["sweep_report.txt", "sweep_summary.json", "oof_predictions_ankh3_v44.tsv"]),
    "progen3_lora_pilot": ("progen3_3b_v44_lora",   ["sweep_report.txt", "sweep_summary.json", "oof_predictions_progen3_lora_v44.tsv"]),
}


def load_gen_z(pt_path: Path, is_lora: bool = False, tag: str = "bestep") -> Optional[Tuple[np.ndarray, Dict[str, np.ndarray]]]:
    if not pt_path.is_file():
        return None
    obj = torch.load(pt_path, map_location="cpu", weights_only=False)
    layout = obj["eval_layout"]
    if is_lora:
        logits = obj["logits"][tag]
        oob_nat = np.asarray(obj["oob_nat_logits"][tag], dtype=np.float64)
    else:
        logits = obj["ens_eval_logits"]
        oob_nat = np.asarray(obj["ens_oob_nat_logits"], dtype=np.float64)
    mu, sd = float(np.mean(oob_nat)), max(1e-8, float(np.std(oob_nat)))
    syn_d, nat_s, _, _ = e3l.sw.unpack_eval_logits(logits, layout)
    z_nat = (np.asarray(nat_s, dtype=np.float64) - mu) / sd
    z_syn = {c: (np.asarray(v, dtype=np.float64) - mu) / sd for c, v in syn_d.items()}
    return z_nat, z_syn


def main() -> None:
    arms_out = REL_DIR / "arms"
    REL_DIR.mkdir(parents=True, exist_ok=True)
    arms_out.mkdir(parents=True, exist_ok=True)

    # 1. Copy every classifier's raw OOF TSVs, summaries, and text reports
    copied_manifest: Dict[str, List[str]] = {}
    for arm_key, (src_sub, files) in RAW_ARM_DIRS.items():
        dst_dir = arms_out / arm_key
        dst_dir.mkdir(parents=True, exist_ok=True)
        copied: List[str] = []
        for fname in files:
            src_p = ROUND2 / src_sub / fname
            if src_p.is_file():
                dst_p = dst_dir / fname
                if src_p.suffix == ".json":
                    txt = src_p.read_text(encoding="utf-8").replace("/home/iodide/projects/pangram-bio/", "")
                    dst_p.write_text(txt, encoding="utf-8")
                else:
                    shutil.copy2(src_p, dst_p)
                copied.append(f"arms/{arm_key}/{fname}")
        copied_manifest[arm_key] = copied

    # 2. Build unified 99,543-row 5-fold OOF table with raw logits + strict OOB-Z + 5-Way SOTA
    ds = e3l.load_v4_dataset(ROUND2 / "v4_split")
    unified_rows: List[List[Any]] = []
    header = ["v4_idx", "fold", "role", "cell_or_stratum", "arch", "conditioning", "wave"]
    for arm_name, *_ in ARM_5F_SPECS:
        header.extend([f"{arm_name}_logit", f"{arm_name}_z"])
    header.extend(["sota_5way_z", "old_5way_z"])

    # Load base metadata columns from esm2_3b_lora TSV
    meta_by_fold_idx: Dict[Tuple[int, int], Tuple[str, str, str, str, str]] = {}
    with (ROUND2 / "esm2_3b_v44_lora/oof_predictions_esm2_3b_lora_v44.tsv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            meta_by_fold_idx[(int(row["fold"]), int(row["v4_idx"]))] = (
                row["role"], row["cell_or_stratum"], row["arch"], row["conditioning"], row["wave"]
            )

    five_fold_metrics: Dict[str, List[Dict[str, Any]]] = {name: [] for name, *_ in ARM_5F_SPECS}
    five_fold_metrics["old_5way_sota"] = []
    five_fold_metrics["sota_5way_esm2_3b"] = []

    for fi in range(5):
        sp = e3l.build_v4_split(ds, test_fold=fi, protocol="full", oob_shards_count=1)
        nat_ids = sp.test_nat_global.tolist()
        all_syn_ids = [gi for c in sp.test_cells for gi in sp.test_syn_by_cell[c].tolist()]
        all_ids = nat_ids + all_syn_ids

        raw_map: Dict[str, Dict[int, float]] = {}
        z_map: Dict[str, Dict[int, float]] = {}
        for arm_name, tsv, col, pt_tmpl, tag in ARM_5F_SPECS:
            raw = e3l._load_oof_tsv_column(ROUND2 / tsv, col, fi)
            cal = e3l._oob_cal_from_pt(ROUND2 / pt_tmpl.format(f=fi), tag_key=tag)
            assert cal is not None, f"Missing cal for {arm_name} fold {fi}"
            mu, sd = cal
            raw_map[arm_name] = raw
            z_map[arm_name] = {k: (raw[k] - mu) / sd for k in all_ids}

        sota_z = {
            k: 0.20 * z_map["esm2_3b_fr"][k]
             + 0.25 * z_map["esm2_3b_lora4"][k]
             + 0.15 * z_map["progen3_3b_fr"][k]
             + 0.20 * z_map["esmc_600m_fr"][k]
             + 0.20 * z_map["esmc_600m_lora8"][k]
            for k in all_ids
        }
        old_z = {
            k: 0.20 * z_map["esm2_650m_fr"][k]
             + 0.25 * z_map["esm2_650m_lora"][k]
             + 0.15 * z_map["progen3_3b_fr"][k]
             + 0.20 * z_map["esmc_600m_fr"][k]
             + 0.20 * z_map["esmc_600m_lora8"][k]
            for k in all_ids
        }

        for gi in sorted(all_ids):
            role, cos, arch, cond, wave = meta_by_fold_idx[(fi, gi)]
            row_out: List[Any] = [gi, fi, role, cos, arch, cond, wave]
            for arm_name, *_ in ARM_5F_SPECS:
                row_out.append(f"{raw_map[arm_name][gi]:.6f}")
                row_out.append(f"{z_map[arm_name][gi]:.6f}")
            row_out.append(f"{sota_z[gi]:.6f}")
            row_out.append(f"{old_z[gi]:.6f}")
            unified_rows.append(row_out)

        def _eval(d_map: Dict[int, float]) -> Dict[str, Any]:
            nat_s = np.array([d_map[i] for i in nat_ids], dtype=np.float32)
            syn_d = {c: np.array([d_map[i] for i in sp.test_syn_by_cell[c].tolist()], dtype=np.float32) for c in sp.test_cells}
            return e3l.sw.eval_fold_metrics_v4(ds, sp, syn_d, nat_s)

        for arm_name, *_ in ARM_5F_SPECS:
            five_fold_metrics[arm_name].append(_eval(z_map[arm_name]))
        five_fold_metrics["old_5way_sota"].append(_eval(old_z))
        five_fold_metrics["sota_5way_esm2_3b"].append(_eval(sota_z))

    with (REL_DIR / "all_arms_oof_v44.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(header)
        w.writerows(unified_rows)

    def _agg(ms: List[Dict[str, Any]]) -> Dict[str, Any]:
        pa2 = [float(m["cb_pauc2_bal"]) for m in ms]
        tpr = [float(m["cb_tpr1_bal"]) for m in ms]
        return {
            "cb_pauc2_bal_mean": round(float(np.mean(pa2)), 6),
            "cb_pauc2_bal_std": round(float(np.std(pa2)), 6),
            "per_fold_pauc2_bal": [round(v, 6) for v in pa2],
            "cb_tpr1_bal_mean": round(float(np.mean(tpr)), 6),
            "cb_tpr1_maxst_mean": round(float(np.mean([m["cb_tpr1_maxst"] for m in ms])), 6),
            "neutral_19_mean": round(float(np.mean([m["family_slices"]["neutral_19"]["cb_pauc2_bal"] for m in ms])), 6),
            "non_esm_23_mean": round(float(np.mean([m["family_slices"]["non_esm_23"]["cb_pauc2_bal"] for m in ms])), 6),
            "struct_pauc2_mean": round(float(np.mean([m["cond_pauc2_bal"]["structure"] for m in ms])), 6),
            "homol_pauc2_mean": round(float(np.mean([m["cond_pauc2_bal"]["homolog"] for m in ms])), 6),
            "dark_fpr_mean": round(float(np.mean([m["fpr_stratum_at_bal1"]["DarkMatter_Metagenomic"] for m in ms])), 6),
            "per_cell_pauc2_bal_mean": {
                c: round(float(np.mean([m["per_cell"][c]["pauc2_bal"] for m in ms])), 6)
                for c in sorted(ms[0]["per_cell"].keys())
            },
            "per_stratum_fpr_at_bal1_mean": {
                s: round(float(np.mean([m["fpr_stratum_at_bal1"][s] for m in ms])), 6)
                for s in sorted(ms[0]["fpr_stratum_at_bal1"].keys())
            },
        }

    # 3. Compute complete 7-protocol Fold-0 generalization across all 5 SOTA arms + 5-Way SOTA
    gen_protos = [
        "loao_Dayhoff", "loao_EvoDiff", "loao_PoET-2", "loao_ProtMamba",
        "lofo_esm_lineage_strict", "lofo_progen_lineage_strict", "loco_homolog_strict",
    ]
    gen7_summary: Dict[str, Any] = {}
    w_sota = {"esm2_3b_fr": 0.20, "esm2_3b_lora4": 0.25, "progen3_3b_fr": 0.15, "esmc_600m_fr": 0.20, "esmc_600m_lora8": 0.20}
    for p in gen_protos:
        sp = e3l.build_v4_split(ds, test_fold=0, protocol=p, oob_shards_count=1)
        g_arms = {
            "progen3_3b_fr":   load_gen_z(ROUND2 / f"progen3_3b_v44_frozen/gen/{p}__L4+L20+L23_pc64__logit2.pt", False),
            "esmc_600m_fr":    load_gen_z(ROUND2 / f"esmc_600m_v44_frozen/gen/{p}__L6+L35+L36_pc64__logit2.pt", False),
            "esmc_600m_lora8": load_gen_z(ROUND2 / f"esmc_600m_v44_lora/lora/gen_r8_{p}_fold0.pt", True, "bestwise"),
            "esm2_3b_fr":      load_gen_z(ROUND2 / f"esm2_3b_v44_frozen/gen/{p}__L13+L35+L36_pc64__logit2.pt", False),
            "esm2_3b_lora4":   load_gen_z(ROUND2 / f"esm2_3b_v44_lora/lora/gen_r4_{p}_fold0.pt", True, "bestep"),
        }
        entry: Dict[str, Any] = {}
        for k, v in g_arms.items():
            if v is None:
                continue
            m = e3l.sw.eval_fold_metrics_v4(ds, sp, {c: v[1][c].astype(np.float32) for c in sp.test_cells}, v[0].astype(np.float32))
            entry[k] = {"cb_pauc2_bal": round(float(m["cb_pauc2_bal"]), 6), "cb_tpr1_bal": round(float(m["cb_tpr1_bal"]), 6)}
        avail = {k: v for k, v in g_arms.items() if v is not None}
        tw = sum(w_sota[k] for k in avail)
        ens_nat = (sum(w_sota[k] * avail[k][0] for k in avail) / tw).astype(np.float32)
        ens_syn = {c: (sum(w_sota[k] * avail[k][1][c] for k in avail) / tw).astype(np.float32) for c in sp.test_cells}
        me = e3l.sw.eval_fold_metrics_v4(ds, sp, ens_syn, ens_nat)
        entry["sota_5way"] = {
            "n_arms": len(avail),
            "cb_pauc2_bal": round(float(me["cb_pauc2_bal"]), 6),
            "cb_tpr1_bal": round(float(me["cb_tpr1_bal"]), 6),
            "cb_tpr1_maxst": round(float(me["cb_tpr1_maxst"]), 6),
            "dark_fpr": round(float(me["fpr_stratum_at_bal1"]["DarkMatter_Metagenomic"]), 6),
        }
        gen7_summary[p] = entry

    master = {
        "dataset_name": "proteinlens-v44-eval",
        "split_version": ds.split_version,
        "split_sha256": ds.split_sha256,
        "n_oof_rows": len(unified_rows),
        "five_fold_cv": {k: _agg(v) for k, v in five_fold_metrics.items()},
        "fold0_generalization_7proto": gen7_summary,
        "arm_files": copied_manifest,
    }
    (REL_DIR / "summary_5fold_and_gen7.json").write_text(json.dumps(master, indent=2) + "\n", encoding="utf-8")

    s5 = master["five_fold_cv"]
    readme = f"""---
license: mit
tags:
  - protein-language-model
  - biosecurity
  - synthetic-protein-detection
  - benchmark
  - evaluation
---

# ProteinLens `v4.4` — Complete Evaluation Scores & Out-of-Fold Predictions

Unified, zero-leakage evaluation archive for the **ProteinLens `v4.4`** synthetic-vs-natural protein detection suite (`split_sha256 = {ds.split_sha256}`, `5` `<25%`-ID homology-clustered CV folds, `99,543` out-of-fold evaluation rows across `31` generative model cells × `4` natural protein strata — **numeric scores & metadata only, no raw sequences**).

### Companion Model Repositories
* Flagship ESM-2 3B: [`sylvestris/proteinlens-esm2-3b-v44`](https://huggingface.co/sylvestris/proteinlens-esm2-3b-v44)
* Flagship ESMC-600M: [`sylvestris/proteinlens-esmc-600m-v44`](https://huggingface.co/sylvestris/proteinlens-esmc-600m-v44)
* Causal ProGen3-3B: [`sylvestris/proteinlens-progen3-3b-v44`](https://huggingface.co/sylvestris/proteinlens-progen3-3b-v44)
* Baseline ESM-2 650M: [`sylvestris/proteinlens-esm2-650m-v44`](https://huggingface.co/sylvestris/proteinlens-esm2-650m-v44)

---

## 5-Fold Cross-Validation Master Leaderboard (`v4.4`, Strict Unweighted OOB-Z)

| Model / Ensemble | 5-Fold `CB pAUC@2%(bal)` | `TPR@1%(bal)` | `TPR@1%(maxS)` | `Neut-19` | `NonESM` | `Struct` | `Homol` | `DarkFPR` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ProGen3-3B Frozen` | `{s5['progen3_3b_fr']['cb_pauc2_bal_mean']:.4f} ± {s5['progen3_3b_fr']['cb_pauc2_bal_std']:.4f}` | `{s5['progen3_3b_fr']['cb_tpr1_bal_mean']*100:.2f}%` | `{s5['progen3_3b_fr']['cb_tpr1_maxst_mean']*100:.2f}%` | `{s5['progen3_3b_fr']['neutral_19_mean']:.4f}` | `{s5['progen3_3b_fr']['non_esm_23_mean']:.4f}` | `{s5['progen3_3b_fr']['struct_pauc2_mean']:.4f}` | `{s5['progen3_3b_fr']['homol_pauc2_mean']:.4f}` | `{s5['progen3_3b_fr']['dark_fpr_mean']*100:.2f}%` |
| `ESM-2 650M Frozen` | `{s5['esm2_650m_fr']['cb_pauc2_bal_mean']:.4f} ± {s5['esm2_650m_fr']['cb_pauc2_bal_std']:.4f}` | `{s5['esm2_650m_fr']['cb_tpr1_bal_mean']*100:.2f}%` | `{s5['esm2_650m_fr']['cb_tpr1_maxst_mean']*100:.2f}%` | `{s5['esm2_650m_fr']['neutral_19_mean']:.4f}` | `{s5['esm2_650m_fr']['non_esm_23_mean']:.4f}` | `{s5['esm2_650m_fr']['struct_pauc2_mean']:.4f}` | `{s5['esm2_650m_fr']['homol_pauc2_mean']:.4f}` | `{s5['esm2_650m_fr']['dark_fpr_mean']*100:.2f}%` |
| `ESM-2 650M LoRA r=8` | `{s5['esm2_650m_lora']['cb_pauc2_bal_mean']:.4f} ± {s5['esm2_650m_lora']['cb_pauc2_bal_std']:.4f}` | `{s5['esm2_650m_lora']['cb_tpr1_bal_mean']*100:.2f}%` | `{s5['esm2_650m_lora']['cb_tpr1_maxst_mean']*100:.2f}%` | `{s5['esm2_650m_lora']['neutral_19_mean']:.4f}` | `{s5['esm2_650m_lora']['non_esm_23_mean']:.4f}` | `{s5['esm2_650m_lora']['struct_pauc2_mean']:.4f}` | `{s5['esm2_650m_lora']['homol_pauc2_mean']:.4f}` | `{s5['esm2_650m_lora']['dark_fpr_mean']*100:.2f}%` |
| `ESM-2 3B Frozen` | `{s5['esm2_3b_fr']['cb_pauc2_bal_mean']:.4f} ± {s5['esm2_3b_fr']['cb_pauc2_bal_std']:.4f}` | `{s5['esm2_3b_fr']['cb_tpr1_bal_mean']*100:.2f}%` | `{s5['esm2_3b_fr']['cb_tpr1_maxst_mean']*100:.2f}%` | `{s5['esm2_3b_fr']['neutral_19_mean']:.4f}` | `{s5['esm2_3b_fr']['non_esm_23_mean']:.4f}` | `{s5['esm2_3b_fr']['struct_pauc2_mean']:.4f}` | `{s5['esm2_3b_fr']['homol_pauc2_mean']:.4f}` | `{s5['esm2_3b_fr']['dark_fpr_mean']*100:.2f}%` |
| `ESMC-600M Frozen` | `{s5['esmc_600m_fr']['cb_pauc2_bal_mean']:.4f} ± {s5['esmc_600m_fr']['cb_pauc2_bal_std']:.4f}` | `{s5['esmc_600m_fr']['cb_tpr1_bal_mean']*100:.2f}%` | `{s5['esmc_600m_fr']['cb_tpr1_maxst_mean']*100:.2f}%` | `{s5['esmc_600m_fr']['neutral_19_mean']:.4f}` | `{s5['esmc_600m_fr']['non_esm_23_mean']:.4f}` | `{s5['esmc_600m_fr']['struct_pauc2_mean']:.4f}` | `{s5['esmc_600m_fr']['homol_pauc2_mean']:.4f}` | `{s5['esmc_600m_fr']['dark_fpr_mean']*100:.2f}%` |
| `ESMC-600M LoRA r=8` | `{s5['esmc_600m_lora8']['cb_pauc2_bal_mean']:.4f} ± {s5['esmc_600m_lora8']['cb_pauc2_bal_std']:.4f}` | `{s5['esmc_600m_lora8']['cb_tpr1_bal_mean']*100:.2f}%` | `{s5['esmc_600m_lora8']['cb_tpr1_maxst_mean']*100:.2f}%` | `{s5['esmc_600m_lora8']['neutral_19_mean']:.4f}` | `{s5['esmc_600m_lora8']['non_esm_23_mean']:.4f}` | `{s5['esmc_600m_lora8']['struct_pauc2_mean']:.4f}` | `{s5['esmc_600m_lora8']['homol_pauc2_mean']:.4f}` | `{s5['esmc_600m_lora8']['dark_fpr_mean']*100:.2f}%` |
| **`ESM-2 3B LoRA r=4`** | **`{s5['esm2_3b_lora4']['cb_pauc2_bal_mean']:.4f} ± {s5['esm2_3b_lora4']['cb_pauc2_bal_std']:.4f}`** | **`{s5['esm2_3b_lora4']['cb_tpr1_bal_mean']*100:.2f}%`** | `{s5['esm2_3b_lora4']['cb_tpr1_maxst_mean']*100:.2f}%` | **`{s5['esm2_3b_lora4']['neutral_19_mean']:.4f}`** | **`{s5['esm2_3b_lora4']['non_esm_23_mean']:.4f}`** | `{s5['esm2_3b_lora4']['struct_pauc2_mean']:.4f}` | **`{s5['esm2_3b_lora4']['homol_pauc2_mean']:.4f}`** | `{s5['esm2_3b_lora4']['dark_fpr_mean']*100:.2f}%` |
| Prior 5-Way SOTA *(650M+P3+ESMC)* | `{s5['old_5way_sota']['cb_pauc2_bal_mean']:.4f} ± {s5['old_5way_sota']['cb_pauc2_bal_std']:.4f}` | `{s5['old_5way_sota']['cb_tpr1_bal_mean']*100:.2f}%` | `{s5['old_5way_sota']['cb_tpr1_maxst_mean']*100:.2f}%` | `{s5['old_5way_sota']['neutral_19_mean']:.4f}` | `{s5['old_5way_sota']['non_esm_23_mean']:.4f}` | `{s5['old_5way_sota']['struct_pauc2_mean']:.4f}` | `{s5['old_5way_sota']['homol_pauc2_mean']:.4f}` | `{s5['old_5way_sota']['dark_fpr_mean']*100:.2f}%` |
| **`5-Way SOTA (ESM-2 3B+P3+ESMC)`** | **`{s5['sota_5way_esm2_3b']['cb_pauc2_bal_mean']:.4f} ± {s5['sota_5way_esm2_3b']['cb_pauc2_bal_std']:.4f}`** | **`{s5['sota_5way_esm2_3b']['cb_tpr1_bal_mean']*100:.2f}%`** | **`{s5['sota_5way_esm2_3b']['cb_tpr1_maxst_mean']*100:.2f}%`** | **`{s5['sota_5way_esm2_3b']['neutral_19_mean']:.4f}`** | **`{s5['sota_5way_esm2_3b']['non_esm_23_mean']:.4f}`** | **`{s5['sota_5way_esm2_3b']['struct_pauc2_mean']:.4f}`** | **`{s5['sota_5way_esm2_3b']['homol_pauc2_mean']:.4f}`** | **`{s5['sota_5way_esm2_3b']['dark_fpr_mean']*100:.2f}%`** |

## Contents
* `all_arms_oof_v44.tsv` — Single aligned `{len(unified_rows):,}`-row TSV across all 5 folds with raw logits and strict OOB-Z scores for all 8 five-fold arms plus `sota_5way_z` and `old_5way_z`.
* `summary_5fold_and_gen7.json` — Complete 5-fold metrics (including 31 per-cell scores and 4 per-stratum natural FPRs) plus all 7 Fold-0 zero-shot generalization protocols across every arm and the 5-Way SOTA.
* `arms/<model>/` — Original per-arm OOF prediction TSVs, text reports, and JSON summaries for all 7 five-fold arms plus the Fold-0 `ankh3_lora` and `progen3_lora` pilots.
"""
    (REL_DIR / "README.md").write_text(readme, encoding="utf-8")
    print(f"Packaged unified ProteinLens v4.4 evaluation dataset -> {REL_DIR} ({len(unified_rows):,} unified OOF rows)")


if __name__ == "__main__":
    main()
