#!/usr/bin/env python3
"""v2.7 Detector Training & Benchmark: Clean 152d Vector Head + OOB-Anchored tau_nat + Leak-Free pAUC@2% OOB Selection + Rebalanced Hard-Cell Budgets + Multi-Seed Ensemble.

Directly implements all pipeline, selection, and data-hygiene fixes identified in the v2.6 post-mortem:
  1. Stage-B `tau_nat` collapse fix + FFN regularization:
     - Uses `V27CleanTokenPreprocessor` (`152d` clean L24+L33, zero-init `LowRankProjAdapter(r=16)`),
       `V27CleanPerTokenDetector` (`136.7k` params, `x_global` / fragile norms / v2.4 scaffolding deleted),
       and `ESM2LoRADetectorV27` (`detector_head_v2_7.py`).
     - `StratumNatQuantileTracker` runs in Stage B with `freeze_train_updates=True`: training naturals are
       observed for diagnostics (`tr_tau`) but NEVER collapse `tau_nat` or `tau_syn`! Instead, `tau_nat` is
       anchored per-stratum to the initial held-out `oob_val_nat` `q98.5`, while `tau_syn` stays `>= max(init, cur)`
       held-out `oob_val_nat` `q98.5`.
     - Lower default Stage-B schedule (`lora_epochs=3`, `attn_lora_lr=1.2e-4`, `ffn_lora_lr=6.0e-5`,
       `ffn_lora_wd=0.12`, `proj_adapter_lr=3.0e-4`, layerwise `0.5x` early-layer taper).
  2. Leak-free, deduplicated `oob_val` + smooth `cb_pAUC@2%` checkpoint & all-epoch `bestwise` selection:
     - Canonical cell-name deduplication across unselected Part-B, W5.5, and W6 (eliminates v2.6's 57 double/triple-
       counted cell IDs and excludes tiny noisy Part-B-only leftovers `< oob_val_min_cell_n`).
     - Fast MMseqs2 `<25%-ID` isolation dropping `oob_val_syn` hitting training synthetics and `oob_val_nat`
       hitting training naturals (`--oob-val-mmseqs-filter`, default True).
     - Smooth cell-balanced `pAUC@2%` primary OOB score (`0.65 * cb_pauc2 + 0.35 * hard_cb_pauc2 + 0.15 * cb_tpr1
       + 0.05 * cb_tpr2 - runaway_pen - stratum_skew_pen`).
     - Full all-epoch `bestwise` grid (`ep in 1..epochs` x `wise_alphas + [1.0]`, plus `alpha=0.0` baseline)
       with synchronized WiSE-FT scaling of BOTH ESM-2 LoRA AND `LowRankProjAdapter`.
  3. Rebalanced hard-cell budgets + bidirectional `<25%-ID` W5.5 hold-out hygiene:
     - `DEFAULT_V27_SYN_CELL_TOTAL_CAPS_FULL` restores starved hard generators (`EvoDiff 1375 -> 2500`,
       `poet2_fulldist 1875 -> 2500`, `poet2_homolog/dayhoff_3b_homolog/protmamba_qlfix/pg2/dayhoff_170m -> 2250`),
       paired with `DEFAULT_V27_AUX_NAT_CAPS_STR` (`DarkMatter:9000,Pre2021_InDist:6250,Post2021:2250,Excised:2250`)
       for ~50:50 Nat:Syn parity and stronger `Pre2021_InDist` family-FP suppression.
     - Automatically excludes W5.5-mine & Wave-6 candidates listed in `round2/w55_train_leak_exclusions.tsv`
       (hitting W5.5 hold-out at `>=25%-ID`) without shifting `global_idx`.
  4. Variance reduction & honest multi-slice reporting:
     - Multi-seed Stage-A ensemble (`--stage-a-seeds 3` -> `v27_head16_ens` + OOB-best `v27_head5_init` warmup).
     - Leak-free `v27_ens_head_lora` (`0.5 * v27_head16_ens + 0.5 * best_oob_lora`, selected purely on OOB).
     - Side-by-side reference import of `v24_lora_r8_qkv`, `v25_r32_ffn_wise`, AND `v26_lora_r32_qkv_ffn_bestep`.
     - Reports `pAUC@2%` alongside `@1%`, BOTH `PB All (31 cells)` AND `PB Large-N (>=80 eval seqs/fold)`,
       and BOTH `W5.5 Clean (<25%-ID, 2,522 seqs)` AND `W5.5 All (2,682 seqs)`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import csv
import gc
import hashlib
import io as _io
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
ROUND2_DIR = Path(__file__).resolve().parent
if str(ROUND2_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND2_DIR))

import detector_head_v2_7 as hd27  # noqa: E402
import l12_cache_v2_7 as l12c  # noqa: E402
import train_lora_detector_v2_6 as v26  # noqa: E402
import train_pertoken_detector as base  # noqa: E402
from build_clean_w55_holdout_manifest import find_mmseqs_binary, run_mmseqs_hits, seq_sha256  # noqa: E402
from common import CANONICAL_AA_STR, parse_fasta  # noqa: E402
from construct_normalizer import sanitize_aa_seq  # noqa: E402
from train_lora_detector_v2_3 import (  # noqa: E402
    _cast_esm_backbone_cuda,
    _default_esm_loader,
    patch_esm2_sdpa,
)
from train_lora_detector_v2_4 import (  # noqa: E402
    _resolve_visible_gpu_id,
    extract_v24_raw_cache,
)
from train_lora_detector_v2_5 import ALL_V25_PROJS, summarize_lora_spectrum  # noqa: E402

D_EMB = base.D_EMB
D_TOK_V27 = hd27.D_TOK_V27_BASE  # 152
SEED = base.SEED
ROPE_BUF_N = base.ROPE_BUF_N
ROPE_BUF_C = base.ROPE_BUF_C
ALL_V27_PROJS: Tuple[str, ...] = ALL_V25_PROJS

V27_AUX_NAT_STRATA_ORDER: Tuple[str, ...] = v26.V26_AUX_NAT_STRATA_ORDER
V27_STRATUM_TO_ID: Dict[str, int] = {st: i for i, st in enumerate(V27_AUX_NAT_STRATA_ORDER)}

# Target stratum shares for UNPAIRED background negatives when matched-family pairs are active
# (`--matched-family-bg-mode decoupled`). Because 1:1 matched negatives cancel their paired
# positives inside each family (`+w` syn vs `-w` nat), the unpaired background pool opposes the
# unpaired de-novo orphan synthetics (~56% of positive weight). Allocating background weight
# directly by these shares (instead of subtracting `mf_w` per stratum) prevents draining
# DarkMatter/Pre2021 background into Excised_Domains/Post2021 and eliminates DarkMatter upward drift.
DEFAULT_V3_UNPAIRED_BG_STRATUM_SHARES: Dict[str, float] = {
    "DarkMatter_Metagenomic": 0.45,
    "Pre2021_InDist": 0.21,
    "Post2021_Temporal": 0.17,
    "Excised_Domains": 0.17,
}


def parse_bg_stratum_shares(spec: Optional[str]) -> Dict[int, float]:
    """Parse optional `'Stratum:weight,...'` string into `{stratum_id: positive_weight}`."""
    raw = str(spec or "").strip()
    if not raw:
        return {V27_STRATUM_TO_ID[k]: float(v) for k, v in DEFAULT_V3_UNPAIRED_BG_STRATUM_SHARES.items()}
    out: Dict[int, float] = {}
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" not in tok:
            raise ValueError(f"Invalid --matched-family-bg-stratum-shares entry {tok!r}; expected 'Stratum:weight'")
        k, v_str = tok.split(":", 1)
        k = k.strip()
        if k not in V27_STRATUM_TO_ID:
            raise ValueError(
                f"Unknown stratum {k!r} in --matched-family-bg-stratum-shares; "
                f"expected one of {tuple(V27_STRATUM_TO_ID.keys())}"
            )
        val = float(v_str.strip())
        if val <= 0.0:
            raise ValueError(f"Non-positive share {val} for stratum {k!r}")
        out[V27_STRATUM_TO_ID[k]] = val
    if not out:
        return {V27_STRATUM_TO_ID[k]: float(v) for k, v in DEFAULT_V3_UNPAIRED_BG_STRATUM_SHARES.items()}
    return out

# Boosted DarkMatter + Pre2021_InDist aux natural budgets (~25.4k Fold-0 naturals to match ~27k rebalanced synthetics)
DEFAULT_V27_AUX_NAT_CAPS_STR = (
    "DarkMatter_Metagenomic:9000,Pre2021_InDist:6250,Post2021_Temporal:2250,Excised_Domains:2250"
)

# Rebalanced difficulty-tiered full-scale per-cell total canonical synthetic budgets (Part-B anchor + W5.5 + W6).
# Fixes v2.6's EvoDiff / PoET-2 / PG2 / Dayhoff starvation while keeping ~50:50 Nat:Syn balance and preventing
# tiny N=40 eval cells (dplm_650m_base) from out-budgeting core hard generators.
DEFAULT_V27_SYN_CELL_TOTAL_CAPS_FULL: Dict[str, int] = {
    # Hardest W5.5+W6 tier (Fold-0: 1,800-2,000)
    "EvoDiff": 2500,
    "poet2_fulldist": 2500,
    "poet2_homolog": 2250,
    "dayhoff_3b_homolog": 2250,
    "protmamba_qlfix": 2250,
    "pg2_fulldist_clean": 2250,
    "dayhoff_170m_fulldist": 2250,
    # Mid / fulldist / structure hard tier (Fold-0: 1,200-1,400)
    "evo_640m_qlfix": 1750,
    "poet2_struct": 1750,
    "progen2_large_fulldist": 1750,
    "progen3_762m_fulldist": 1750,
    "rita_xl_fulldist": 1750,
    "ESM-IF1": 1750,
    "dplm_650m_base": 1500,
    "zymctrl_fulldist": 1500,
    # Starved-N=200 W6-only tier (Fold-0: 1,000)
    "dplm_150m_base": 1250,
    "progen2_xlarge_base": 1250,
    "evo_38m_base": 1250,
}

# Decoupled per-cell target positive gradient budgets (`w_pos` reweighting on uncapped clean pools).
# Lets hard fulldist/diffusion pools (`EvoDiff` ~4.6k, `poet2_fulldist` ~4.2k, `pg2` ~3.5k, `dayhoff_170m` ~3.3k)
# contribute 100% of their unique sequence diversity without diluting data-limited `poet2_homolog` / `dayhoff_3b_homolog`,
# unstarves large-N Part-B structure/uncond cells (`ProteinMPNN`, `Saprot`, `ESM-3_Open`, `ProtGPT2`: 0.43% -> ~2.7% each),
# and trims easy N=40 Wave-6 cells (`dplm_150m_base`: 3.6% -> ~1.15%).
DEFAULT_V27_SYN_CELL_GRAD_BUDGETS: Dict[str, float] = {
    # Tier 1: Hardest homolog / diffusion / fulldist evaders (~6.0-6.9% of pos grad each)
    "poet2_homolog": 2400.0,
    "dayhoff_3b_homolog": 2400.0,
    "poet2_fulldist": 2400.0,
    "EvoDiff": 2400.0,
    "protmamba_qlfix": 2100.0,
    "pg2_fulldist_clean": 2100.0,
    "dayhoff_170m_fulldist": 2100.0,
    # Tier 2: Hard structure & fulldist W5.5 cells (~3.5-4.8% each)
    "poet2_struct": 1650.0,
    "ESM-IF1": 1650.0,
    "progen2_large_fulldist": 1500.0,
    "progen3_762m_fulldist": 1400.0,
    "rita_xl_fulldist": 1400.0,
    "zymctrl_fulldist": 1200.0,
    # Tier 3: Large-N Part-B structure & uncond cells (~1.9-2.7% each)
    "ProtGPT2": 950.0,
    "Saprot": 950.0,
    "ESM-3_Open": 950.0,
    "ProteinMPNN": 950.0,
    "dplm2_650m_uncond_soft": 650.0,
    # Tier 4: Wave-6 reinforced N=40 cells (~1.15-2.6% each)
    "evo_640m_qlfix": 900.0,
    "progen2_xlarge_base": 750.0,
    "evo_38m_base": 550.0,
    "dplm_650m_base": 550.0,
    "dplm_150m_base": 400.0,
}
DEFAULT_V27_FALLBACK_CELL_GRAD_BUDGET: float = 300.0  # N=40 Part-B-only base cells (~0.86% each)

# v3 per-cell target positive gradient budgets (covers all 31 canonical cells explicitly; zero fallback hits).
# Keeps Tier-1 hard homolog/fulldist/diffusion evaders at 2100-2400 and Tier-2 at 1200-1650 while lifting
# Wave-7 / Wave-7.1 backfilled cells off the legacy 300.0 fallback into Tier 3/4.
DEFAULT_V3_SYN_CELL_GRAD_BUDGETS: Dict[str, float] = {
    # Tier 1: Hardest homolog / fulldist / diffusion evaders
    "poet2_homolog": 2400.0,
    "dayhoff_3b_homolog": 2400.0,
    "poet2_fulldist": 2400.0,
    "EvoDiff": 2400.0,
    "protmamba_qlfix": 2100.0,
    "pg2_fulldist_clean": 2100.0,
    "dayhoff_170m_fulldist": 2100.0,
    # Tier 2: Hard structure & fulldist W5.5/W7 cells
    "poet2_struct": 1650.0,
    "ESM-IF1": 1650.0,
    "progen2_large_fulldist": 1500.0,
    "progen3_762m_fulldist": 1400.0,
    "rita_xl_fulldist": 1400.0,
    "zymctrl_fulldist": 1200.0,
    # Tier 3/4: Backfilled W7 + W7.1 structure, uncond, and base cells
    "progen2_xlarge_base": 1000.0,
    "ProtGPT2": 950.0,
    "Saprot": 950.0,
    "ESM-3_Open": 950.0,
    "ProteinMPNN": 950.0,
    "evo_640m_qlfix": 900.0,
    "dplm2_650m_invfold": 850.0,
    "dplm2_650m_uncond_soft": 750.0,
    "dplm2_650m_uncond": 600.0,
    "zymctrl_base": 600.0,
    "poet2_uncond": 550.0,
    "dayhoff_170m_uncond": 550.0,
    "progen3_762m_uncond": 550.0,
    "rita_m_base": 550.0,
    "rita_xl_base": 550.0,
    "evo_38m_base": 550.0,
    "dplm_650m_base": 550.0,
    "dplm_150m_base": 450.0,
}

SYN_GRAD_BUDGET_PROFILES: Dict[str, Dict[str, float]] = {
    "v27": DEFAULT_V27_SYN_CELL_GRAD_BUDGETS,
    "v3": DEFAULT_V3_SYN_CELL_GRAD_BUDGETS,
}


def resolve_syn_grad_budgets(profile: str = "v27") -> Dict[str, float]:
    key = str(profile or "v27").strip().lower()
    if key not in SYN_GRAD_BUDGET_PROFILES:
        raise ValueError(
            f"Unknown --syn-grad-budget-profile {profile!r}; choose from {tuple(SYN_GRAD_BUDGET_PROFILES.keys())}"
        )
    return SYN_GRAD_BUDGET_PROFILES[key]


DEFAULT_WISE_ALPHAS_STR = "0.35,0.50,0.65,0.80"


def compute_v27_pos_cell_weights(
    pos_cell_names: Sequence[str],
    grad_budgets: Dict[str, float] = DEFAULT_V27_SYN_CELL_GRAD_BUDGETS,
    fallback_budget: float = DEFAULT_V27_FALLBACK_CELL_GRAD_BUDGET,
    max_rel_weight: float = 4.0,
    min_rel_weight: float = 0.25,
) -> np.ndarray:
    """Compute per-sequence `w_pos` so each active cell `c` receives gradient share proportional to
    `grad_budgets.get(c, fallback_budget)` regardless of its raw sequence count, normalized to `mean(w_pos) == 1.0`.
    Unmapped sequences (`""`) default to `1.0`.
    """
    n_pos = len(pos_cell_names)
    if n_pos == 0:
        return np.empty(0, dtype=np.float32)
    counts: Dict[str, int] = defaultdict(int)
    for cn in pos_cell_names:
        if cn:
            counts[cn] += 1
    if not counts:
        return np.ones(n_pos, dtype=np.float32)

    n_mapped = sum(counts.values())
    tot_g = sum(float(grad_budgets.get(c, fallback_budget)) for c in counts)
    if tot_g <= 0.0:
        return np.ones(n_pos, dtype=np.float32)

    w_by_cell: Dict[str, float] = {}
    for c, cnt in counts.items():
        g_c = float(grad_budgets.get(c, fallback_budget))
        raw_rel = (g_c / tot_g) * (float(n_mapped) / float(cnt))
        w_by_cell[c] = float(np.clip(raw_rel, min_rel_weight, max_rel_weight))

    out = np.array([w_by_cell.get(cn, 1.0) for cn in pos_cell_names], dtype=np.float32)
    out *= float(n_pos) / max(1e-6, float(np.sum(out)))
    return out

# Re-export aliases so `diagnose_run.py --budgets-module train_lora_detector_v2_7` works seamlessly
load_wave6_training_pool = v26.load_wave6_training_pool
DEFAULT_V26_SYN_CELL_TOTAL_CAPS_FULL = DEFAULT_V27_SYN_CELL_TOTAL_CAPS_FULL


def compute_v27_syn_cell_budgets(
    w55_avail_by_cell: Dict[str, int],
    w6_avail_by_cell: Dict[str, int],
    anchor_counts_by_cell: Dict[str, int],
    fold_scale: float,
    total_caps_full: Dict[str, int] = DEFAULT_V27_SYN_CELL_TOTAL_CAPS_FULL,
    w55_oob_frac: float = 0.06,
    w6_oob_frac: float = 0.05,
    w6_oob_cap: int = 60,
    w6_cli_cap_per_cell: int = 0,
) -> Tuple[Dict[str, int], Dict[str, int]]:
    return v26.compute_v26_syn_cell_budgets(
        w55_avail_by_cell=w55_avail_by_cell,
        w6_avail_by_cell=w6_avail_by_cell,
        anchor_counts_by_cell=anchor_counts_by_cell,
        fold_scale=fold_scale,
        total_caps_full=total_caps_full,
        w55_oob_frac=w55_oob_frac,
        w6_oob_frac=w6_oob_frac,
        w6_oob_cap=w6_oob_cap,
        w6_cli_cap_per_cell=w6_cli_cap_per_cell,
    )


compute_v26_syn_cell_budgets = compute_v27_syn_cell_budgets


# =============================================================================
# 1. Clean W5.5 Manifest / Train-Exclusion / Wave-7 & Wave-7.1 Loaders
# =============================================================================

WAVE7_STEM_ALIASES: Dict[str, str] = {
    **v26.WAVE6_STEM_ALIASES,
    "esm3": "ESM-3_Open",
    "esm_if1": "ESM-IF1",
    "proteinmpnn": "ProteinMPNN",
    "saprot": "Saprot",
    "dplm2_invfold": "dplm2_650m_invfold",
}


def resolve_extra_wave_cell_name(raw_tag: str, cells: Dict[str, base.CellSeqData]) -> Optional[str]:
    """Map `w7_<stem>` / `w71_<stem>` / `w6_<stem>` / `w55_<stem>` tags to exact canonical cell names in `cells`."""
    t = raw_tag.strip()
    t_low = t.lower()
    for pref in ("w71_", "w7_", "w6_", "w55_"):
        if t_low.startswith(pref):
            t = t[len(pref) :]
            t_low = t.lower()
            break
    if t in cells:
        return t
    if t in WAVE7_STEM_ALIASES and WAVE7_STEM_ALIASES[t] in cells:
        return WAVE7_STEM_ALIASES[t]
    low_map = {k.lower(): k for k in cells}
    if t_low in low_map:
        return low_map[t_low]
    if t_low in WAVE7_STEM_ALIASES and WAVE7_STEM_ALIASES[t_low] in cells:
        return WAVE7_STEM_ALIASES[t_low]
    return None


def load_ql_keep_manifest(
    manifest_path: Optional[Path],
    default_cells: Sequence[str] = (),
) -> Dict[str, set[str]]:
    """Load a Q(L)-balanced keep manifest (`syn_seq_sha256`, `keep_ql_balanced`, optional `cell`)
    into `{cell_name: set(keep_shas)}`. Raises `FileNotFoundError` if an explicit path is missing.
    """
    if manifest_path is None:
        return {}
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Q(L) keep manifest not found: {manifest_path}")
    out: Dict[str, set[str]] = {c: set() for c in default_cells}
    with manifest_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            sha = row.get("syn_seq_sha256", "").strip()
            keep = int(row.get("keep_ql_balanced", "0") or "0")
            raw_cell = row.get("cell", "").strip()
            if raw_cell:
                s_cell = out.setdefault(raw_cell, set())
                if keep == 1 and sha:
                    s_cell.add(sha)
            else:
                for c in default_cells:
                    if keep == 1 and sha:
                        out[c].add(sha)
    return out


def load_extra_wave_training_pool(
    wave_dir: Optional[Path],
    cells: Dict[str, base.CellSeqData],
    wave_tag: str = "Wave7",
    cap_per_cell: int = 0,
    extra_seen: Optional[Iterable[str]] = None,
    keep_shas_by_cell: Optional[Dict[str, set[str]]] = None,
) -> Dict[str, v26.Wave6CellPool]:
    """Load optional Wave-7 / Wave-7.1 training-only synthetic FASTAs (`w7_*.fasta` / `w71_*.fasta`),
    mapping filenames cleanly to canonical Part-B cell names, enforcing optional Q(L) keep manifests
    by `syn_seq_sha256`, and deduplicating against `extra_seen`.
    """
    if wave_dir is None or not wave_dir.is_dir():
        return {}
    fasta_files = sorted(f for f in wave_dir.glob("*.fasta") if f.is_file())
    if not fasta_files:
        return {}

    seen_global: set[str] = set(extra_seen) if extra_seen is not None else set()
    for cd in cells.values():
        seen_global.update(cd.seqs)

    keep_canon: Dict[str, set[str]] = {}
    if keep_shas_by_cell:
        for raw_c, sha_set in keep_shas_by_cell.items():
            resolved_c = resolve_extra_wave_cell_name(raw_c, cells) or raw_c
            if resolved_c in keep_canon:
                keep_canon[resolved_c] |= set(sha_set)
            else:
                keep_canon[resolved_c] = set(sha_set)

    cell_tag_re = re.compile(r"(?:^|\s)cell=([^\s]+)")
    by_cname: Dict[str, List[str]] = defaultdict(list)
    dropped_ql_by_cell: Dict[str, int] = defaultdict(int)

    for fpath in fasta_files:
        stem_cname = resolve_extra_wave_cell_name(fpath.stem, cells)
        for hdr, seq in parse_fasta(fpath):
            if not v26.is_valid_synthetic_seq(seq):
                continue
            cname = stem_cname
            if cname is None:
                m = cell_tag_re.search(hdr)
                if m:
                    cname = resolve_extra_wave_cell_name(m.group(1), cells)
            if cname is None:
                raise ValueError(
                    f"{wave_tag} FASTA {fpath.name} could not be mapped to any canonical Part-B cell; "
                    f"expected canonical stem/alias or cell=<name> in {sorted(cells.keys())}"
                )
            if cname in keep_canon and seq_sha256(seq) not in keep_canon[cname]:
                dropped_ql_by_cell[cname] += 1
                continue
            if seq in seen_global:
                continue
            seen_global.add(seq)
            by_cname[cname].append(seq)

    out: Dict[str, v26.Wave6CellPool] = {}
    for cname in [c for c in cells if c in by_cname]:
        s_list = by_cname[cname]
        if not s_list:
            continue
        sp = cells[cname].spec
        full_cap = len(s_list) if cap_per_cell <= 0 else min(len(s_list), int(cap_per_cell))
        out[cname] = v26.Wave6CellPool(
            cname=cname,
            arch=sp.arch,
            conditioning=sp.conditioning,
            mined_cap_full=full_cap,
            mine_seqs=s_list,
        )
        ql_msg = f", dropped_ql={dropped_ql_by_cell[cname]}" if dropped_ql_by_cell.get(cname, 0) > 0 else ""
        print(
            f"  [{wave_tag}Train] {cname:<24} ({sp.arch}): {len(s_list)} fresh seqs (cap={full_cap}{ql_msg})",
            flush=True,
        )
    return out


DEFAULT_GENERALIZATION_HOLDOUTS: Tuple[str, ...] = (
    "LOFO_SSM=arch:Dayhoff+ProtMamba",
    "LOFO_Diffusion=arch:EvoDiff+DPLM+DPLM-2",
    "LOFO_Structure=cond:structure",
    "LOCO_Homolog=cond:homolog",
)


def parse_generalization_holdouts(spec: str) -> List[Dict[str, Any]]:
    """Parse `--generalization-holdouts` into structured LOFO / Leave-Condition-Out specs.

    Syntax: comma-separated entries, each either the preset `lofo_default` or
    `Name=arch:A+B` / `Name=cond:C+D` / `Name=arch:A+B|cond:C`.
    Example: `lofo_default` expands to:
      - LOFO_SSM=arch:Dayhoff+ProtMamba
      - LOFO_Diffusion=arch:EvoDiff+DPLM+DPLM-2
      - LOFO_Structure=cond:structure
      - LOCO_Homolog=cond:homolog
    """
    raw = (spec or "").strip()
    if not raw:
        return []
    tokens: List[str] = []
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        if tok.lower() in ("lofo_default", "default", "all"):
            tokens.extend(DEFAULT_GENERALIZATION_HOLDOUTS)
        else:
            tokens.append(tok)

    out: List[Dict[str, Any]] = []
    seen_names: set[str] = set()
    for tok in tokens:
        if "=" not in tok:
            raise ValueError(f"Invalid --generalization-holdouts entry (expected Name=rule): {tok!r}")
        name, rule = tok.split("=", 1)
        name = name.strip()
        if not name:
            raise ValueError(f"Empty holdout name in {tok!r}")
        if name in seen_names:
            continue
        ex_arches: set[str] = set()
        ex_conds: set[str] = set()
        for clause in rule.split("|"):
            clause = clause.strip()
            if not clause:
                continue
            if ":" not in clause:
                raise ValueError(f"Invalid holdout clause (expected arch:... or cond:...): {clause!r}")
            kind_k, vals_s = clause.split(":", 1)
            kind_k = kind_k.strip().lower()
            vals = [v.strip() for v in vals_s.split("+") if v.strip()]
            if kind_k in ("arch", "arches"):
                ex_arches.update(vals)
            elif kind_k in ("cond", "conds", "conditioning"):
                ex_conds.update(vals)
            else:
                raise ValueError(f"Unknown holdout filter key {kind_k!r} in {tok!r} (expected 'arch' or 'cond')")
        if not ex_arches and not ex_conds:
            raise ValueError(f"Empty holdout filter in {tok!r}")
        seen_names.add(name)
        out.append(
            {
                "name": name,
                "exclude_arches": sorted(ex_arches),
                "exclude_conds": sorted(ex_conds),
            }
        )
    return out


def cell_matches_holdout(
    arch: str,
    conditioning: str,
    exclude_arches: set[str],
    exclude_conds: set[str],
) -> bool:
    """Return True iff a cell belongs to the held-out group (excluded from training, evaluated zero-shot)."""
    return (arch in exclude_arches) or (conditioning in exclude_conds)


def load_w55_train_leak_exclusions(excl_path: Optional[Path]) -> set[str]:
    """Load `seq_sha256` exclusions for W5.5-mine / Wave-6 sequences hitting W5.5 hold-out at >=25%-ID."""
    if excl_path is None or not excl_path.is_file():
        return set()
    out: set[str] = set()
    with excl_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            sha = row.get("seq_sha256", "").strip()
            if sha:
                out.add(sha)
    return out


def load_aux_v26_strict_exclusion_shas(
    excl_path: Optional[Path],
    aux_nat_fasta: Optional[Path],
) -> set[str]:
    """Load `seq_sha256` exclusions for borderline `AuxNatV26_*` records flagged at `--max-seqs 5000`."""
    if excl_path is None or not excl_path.is_file() or aux_nat_fasta is None or not aux_nat_fasta.is_file():
        return set()
    excl_ids: set[str] = set()
    with excl_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            aid = row.get("aux26_id", "").strip()
            if aid:
                excl_ids.add(aid)
    if not excl_ids:
        return set()
    out_shas: set[str] = set()
    for hdr, seq in parse_fasta(aux_nat_fasta):
        rec_id = hdr.split()[0] if hdr else ""
        if rec_id in excl_ids:
            out_shas.add(seq_sha256(seq))
    return out_shas


@dataclass
class MatchedFamilyCatalog:
    """Fold-safe 1:1 matched-family natural catalog built from `matched_family_pairs_v27.tsv`
    and `natural_matched_family_v27.fasta`.
    """

    syn_sha_to_nat_sha: Dict[str, str]
    nat_sha_to_seq: Dict[str, str]
    nat_sha_to_stratum: Dict[str, str]
    all_syn_sha_to_nat_sha: Dict[str, str]
    w55_holdout_nat_shas: set[str]
    colliding_syn_shas: set[str]
    nat_sha_to_global: Dict[str, int]
    all_syn_sha_to_tmpl: Dict[str, Tuple[str, str]]
    tmpl_to_nat_shas: Dict[Tuple[str, str], set[str]]


def load_matched_family_catalog(
    pairs_tsv: Optional[Path],
    nat_fasta: Optional[Path] = None,
) -> Optional[MatchedFamilyCatalog]:
    """Load matched-family manifest + clean natural FASTA for fold-safe, pair-coupled training.

    Rules enforced at load time:
      - Only rows with `clean_all_folds_pair == 1`, `hits_syn_nat12k_ge25 == 0`,
        `is_w55_holdout == 0`, and `is_train_excluded == 0` enter `syn_sha_to_nat_sha`.
      - All rows with a resolved `nat_seq_sha256` enter `all_syn_sha_to_nat_sha` (and
        `w55_holdout_nat_shas` when `is_w55_holdout == 1`) plus `(template_kind, template_id)`
        sibling indices (`pdb`/`ctx`) so per-fold training blocks BOTH exact eval WT parents
        and cluster siblings (`HOM_{tid}_s*`) from entering matched naturals or `aux_v26`/OOB.
      - Conditioned train-eligible rows whose synthetic or natural hit `nat12k`, `viral`,
        or `w55_holdout` at `>=25%-ID` enter `colliding_syn_shas` (optionally dropped via
        `--matched-family-drop-colliding-syn` while retaining `<20%-ID` clean `no_nat` ZymCTRL).
    """
    if pairs_tsv is None:
        return None
    if not pairs_tsv.is_file():
        raise FileNotFoundError(f"--matched-family-pairs-tsv not found: {pairs_tsv}")
    if nat_fasta is None:
        cand = pairs_tsv.parent / "natural_matched_family_v27.fasta"
        if pairs_tsv.name.startswith("matched_family_pairs_") and pairs_tsv.name.endswith(".tsv"):
            suf = pairs_tsv.name[len("matched_family_pairs_") : -len(".tsv")]
            cand_suf = pairs_tsv.parent / f"natural_matched_family_{suf}.fasta"
            if cand_suf.is_file():
                cand = cand_suf
        nat_fasta = cand
    if not nat_fasta.is_file():
        raise FileNotFoundError(f"--matched-family-nat-fasta not found: {nat_fasta}")

    from grand_pooled_benchmark import extract_stratum

    nat_sha_to_seq: Dict[str, str] = {}
    nat_sha_to_stratum: Dict[str, str] = {}
    for hdr, seq in parse_fasta(nat_fasta):
        s_clean = sanitize_aa_seq(seq)
        if not s_clean:
            continue
        sha = seq_sha256(s_clean)
        if sha not in nat_sha_to_seq:
            nat_sha_to_seq[sha] = s_clean
            st = extract_stratum(hdr)
            nat_sha_to_stratum[sha] = st if st in V27_STRATUM_TO_ID else "Pre2021_InDist"

    syn_sha_to_nat_sha: Dict[str, str] = {}
    all_syn_sha_to_nat_sha: Dict[str, str] = {}
    all_syn_sha_to_tmpl: Dict[str, Tuple[str, str]] = {}
    tmpl_to_nat_shas: Dict[Tuple[str, str], set[str]] = defaultdict(set)
    w55_holdout_nat_shas: set[str] = set()
    w55_holdout_tmpls: set[Tuple[str, str]] = set()
    colliding_syn_shas: set[str] = set()

    with pairs_tsv.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            s_sha = row.get("syn_seq_sha256", "").strip()
            n_sha = row.get("nat_seq_sha256", "").strip()
            if not s_sha:
                continue
            is_w55h = int(row.get("is_w55_holdout", "0") or "0")
            is_excl = int(row.get("is_train_excluded", "0") or "0")
            hits_syn12k = int(row.get("hits_syn_nat12k_ge25", "0") or "0")
            hits_nat12k = int(row.get("hits_nat12k_ge25", "0") or "0")
            hits_viral = int(row.get("hits_viral_ge25", "0") or "0")
            hits_w55h = int(row.get("hits_w55_holdout_ge25", "0") or "0")
            clean_flag = int(row.get("clean_all_folds_pair", "0") or "0")
            tkind = row.get("template_kind", "").strip()
            tid = row.get("template_id", "").strip()
            t_key = (tkind, tid) if (tkind in ("pdb", "ctx") and tid) else None

            if t_key is not None:
                all_syn_sha_to_tmpl.setdefault(s_sha, t_key)
                if is_w55h:
                    w55_holdout_tmpls.add(t_key)
            if n_sha:
                all_syn_sha_to_nat_sha.setdefault(s_sha, n_sha)
                if t_key is not None:
                    tmpl_to_nat_shas[t_key].add(n_sha)
                if is_w55h:
                    w55_holdout_nat_shas.add(n_sha)

            cond_row = row.get("conditioning", "").strip().lower()
            if is_w55h == 0 and is_excl == 0:
                if clean_flag == 1 and hits_syn12k == 0 and n_sha and (n_sha in nat_sha_to_seq):
                    if s_sha not in syn_sha_to_nat_sha:
                        syn_sha_to_nat_sha[s_sha] = n_sha
                        st_row = row.get("nat_stratum", "").strip()
                        if st_row in V27_STRATUM_TO_ID:
                            nat_sha_to_stratum[n_sha] = st_row
                elif (cond_row != "uncond") and (hits_syn12k or hits_nat12k or hits_viral or hits_w55h):
                    # Only flag conditioned synthetics (never censor natural-like unconditional outputs!)
                    colliding_syn_shas.add(s_sha)

    # Expand W5.5 holdout blocked naturals to include any cluster sibling sharing a W5.5 holdout template
    for tk in w55_holdout_tmpls:
        w55_holdout_nat_shas.update(tmpl_to_nat_shas.get(tk, set()))

    # Never mark a clean-paired synthetic as colliding (e.g., if duplicate rows existed across waves)
    colliding_syn_shas.difference_update(syn_sha_to_nat_sha.keys())

    return MatchedFamilyCatalog(
        syn_sha_to_nat_sha=syn_sha_to_nat_sha,
        nat_sha_to_seq=nat_sha_to_seq,
        nat_sha_to_stratum=nat_sha_to_stratum,
        all_syn_sha_to_nat_sha=all_syn_sha_to_nat_sha,
        w55_holdout_nat_shas=w55_holdout_nat_shas,
        colliding_syn_shas=colliding_syn_shas,
        nat_sha_to_global={},
        all_syn_sha_to_tmpl=all_syn_sha_to_tmpl,
        tmpl_to_nat_shas=dict(tmpl_to_nat_shas),
    )


def load_w55_holdout_clean_masks(
    manifest_path: Optional[Path],
    all_seqs: Sequence[str],
    w55_all_eval_global: np.ndarray,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Return `(clean_cov80_mask, clean_cov50_mask)` aligned to `w55_all_eval_global` via `seq_sha256`."""
    if manifest_path is None or not manifest_path.is_file() or len(w55_all_eval_global) == 0:
        return None, None
    by_sha: Dict[str, Tuple[bool, bool]] = {}
    with manifest_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            sha = row.get("seq_sha256", "").strip()
            if sha:
                by_sha[sha] = (
                    bool(int(row.get("is_clean_lt25_cov80", "1"))),
                    bool(int(row.get("is_clean_lt25_cov50", "1"))),
                )
    m80 = np.ones(len(w55_all_eval_global), dtype=bool)
    m50 = np.ones(len(w55_all_eval_global), dtype=bool)
    matched = 0
    for i, gi in enumerate(w55_all_eval_global):
        sha = seq_sha256(all_seqs[int(gi)])
        if sha in by_sha:
            m80[i], m50[i] = by_sha[sha]
            matched += 1
    if matched < len(w55_all_eval_global):
        return None, None
    return m80, m50


def augment_with_crop_views_weights_and_strata(
    canon_indices: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    stratum_ids: np.ndarray,
    crop_view_of: Optional[np.ndarray],
    conserve_parent_weight: bool = True,
    crop_weight_share: float = 0.35,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mirror `base.augment_with_crop_views_and_weights` while propagating per-sequence natural `stratum_ids`.
    When `conserve_parent_weight=True`, a sequence with a crop view splits its weight `(1 - crop_weight_share)` parent
    + `crop_weight_share` crop so long proteins do not get 2x gradient over short proteins and exact per-cell /
    50:50 Nat:Syn gradient shares are preserved.
    """
    if crop_view_of is None or len(canon_indices) == 0:
        return (
            canon_indices.astype(np.int64),
            labels.astype(np.float32),
            weights.astype(np.float32),
            stratum_ids.astype(np.int64),
        )
    crops = crop_view_of[canon_indices]
    has_crop = crops >= 0
    if not np.any(has_crop):
        return (
            canon_indices.astype(np.int64),
            labels.astype(np.float32),
            weights.astype(np.float32),
            stratum_ids.astype(np.int64),
        )
    out_idx = np.concatenate([canon_indices, crops[has_crop]]).astype(np.int64)
    out_y = np.concatenate([labels, labels[has_crop]]).astype(np.float32)
    if conserve_parent_weight:
        c_sh = float(np.clip(crop_weight_share, 0.05, 0.50))
        parent_w = np.where(has_crop, weights * (1.0 - c_sh), weights).astype(np.float32)
        crop_w = (weights[has_crop] * c_sh).astype(np.float32)
        out_w = np.concatenate([parent_w, crop_w]).astype(np.float32)
        out_w *= float(len(out_w)) / max(1e-6, float(np.sum(out_w)))
    else:
        out_w = np.concatenate([weights, weights[has_crop]]).astype(np.float32)
    out_st = np.concatenate([stratum_ids, stratum_ids[has_crop]]).astype(np.int64)
    return out_idx, out_y, out_w, out_st


def filter_oob_val_identity_25(
    oob_val_nat_global: np.ndarray,
    oob_val_nat_strata: np.ndarray,
    oob_val_syn_global: np.ndarray,
    oob_val_syn_cell_ids: np.ndarray,
    oob_val_syn_is_hard: np.ndarray,
    train_nat_global: np.ndarray,
    train_syn_global: np.ndarray,
    all_seqs: Sequence[str],
    min_id: float = 0.25,
    cov: float = 0.50,
    cov_mode: int = 2,
    threads: int = 16,
    mmseqs_bin: Optional[Path] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
    """Filter `oob_val_nat` AND `oob_val_syn` against BOTH `train_nat_global` and `train_syn_global`
    at `>=25%-ID` via MMseqs2 so OOB validation cannot reward same-class OR cross-class training-family memorization!
    """
    stats = {
        "oob_nat_before": int(len(oob_val_nat_global)),
        "oob_nat_dropped_id25": 0,
        "oob_nat_dropped_vs_nat": 0,
        "oob_nat_dropped_vs_syn": 0,
        "oob_syn_before": int(len(oob_val_syn_global)),
        "oob_syn_dropped_id25": 0,
        "oob_syn_dropped_vs_syn": 0,
        "oob_syn_dropped_vs_nat": 0,
    }
    if mmseqs_bin is None:
        try:
            mmseqs_bin = find_mmseqs_binary(None)
        except FileNotFoundError:
            return (
                oob_val_nat_global,
                oob_val_nat_strata,
                oob_val_syn_global,
                oob_val_syn_cell_ids,
                oob_val_syn_is_hard,
                stats,
            )

    t_all_seqs: List[str] = []
    t_all_tags: List[str] = []
    for g in train_nat_global:
        t_all_seqs.append(all_seqs[int(g)])
        t_all_tags.append("tr_nat")
    for g in train_syn_global:
        t_all_seqs.append(all_seqs[int(g)])
        t_all_tags.append("tr_syn")

    with tempfile.TemporaryDirectory(prefix="v27_oob_id25_") as td_s:
        td = Path(td_s)
        # 1) Filter OOB naturals against BOTH training naturals AND training synthetics
        if len(oob_val_nat_global) > 0 and len(t_all_seqs) > 0:
            qn = [all_seqs[int(g)] for g in oob_val_nat_global]
            best_n, best_pool_n, _ = run_mmseqs_hits(
                mmseqs_bin, qn, t_all_seqs, t_all_tags, td, "oob_nat",
                min_id=min_id, evalue="1e-2", cov=cov, cov_mode=cov_mode, max_seqs=200, threads=threads,
            )
            keep_n = best_n < min_id
            # Safety guard: only drop if at least 200 (or 50% in tiny tests) naturals remain
            min_keep_n = min(200, max(4, len(oob_val_nat_global) // 2))
            if int(np.sum(keep_n)) >= min_keep_n:
                stats["oob_nat_dropped_id25"] = int(np.sum(~keep_n))
                stats["oob_nat_dropped_vs_nat"] = int(
                    sum(1 for i in range(len(keep_n)) if (not keep_n[i]) and best_pool_n[i] == "tr_nat")
                )
                stats["oob_nat_dropped_vs_syn"] = int(
                    sum(1 for i in range(len(keep_n)) if (not keep_n[i]) and best_pool_n[i] == "tr_syn")
                )
                oob_val_nat_global = oob_val_nat_global[keep_n]
                oob_val_nat_strata = oob_val_nat_strata[keep_n]

        # 2) Filter OOB synthetics against BOTH training synthetics AND training naturals
        if len(oob_val_syn_global) > 0 and len(t_all_seqs) > 0:
            qs = [all_seqs[int(g)] for g in oob_val_syn_global]
            best_s, best_pool_s, _ = run_mmseqs_hits(
                mmseqs_bin, qs, t_all_seqs, t_all_tags, td, "oob_syn",
                min_id=min_id, evalue="1e-2", cov=cov, cov_mode=cov_mode, max_seqs=200, threads=threads,
            )
            keep_s = best_s < min_id
            min_keep_s = min(100, max(4, len(oob_val_syn_global) // 2))
            if int(np.sum(keep_s)) >= min_keep_s:
                stats["oob_syn_dropped_id25"] = int(np.sum(~keep_s))
                stats["oob_syn_dropped_vs_syn"] = int(
                    sum(1 for i in range(len(keep_s)) if (not keep_s[i]) and best_pool_s[i] == "tr_syn")
                )
                stats["oob_syn_dropped_vs_nat"] = int(
                    sum(1 for i in range(len(keep_s)) if (not keep_s[i]) and best_pool_s[i] == "tr_nat")
                )
                oob_val_syn_global = oob_val_syn_global[keep_s]
                oob_val_syn_cell_ids = oob_val_syn_cell_ids[keep_s]
                oob_val_syn_is_hard = oob_val_syn_is_hard[keep_s]

    return (
        oob_val_nat_global,
        oob_val_nat_strata,
        oob_val_syn_global,
        oob_val_syn_cell_ids,
        oob_val_syn_is_hard,
        stats,
    )


def assign_crossfit_halves(
    canon_indices: np.ndarray,
    group_keys: Sequence[str],
    all_seqs: Sequence[str],
    min_id: float = 0.30,
    cov: float = 0.50,
    threads: int = 16,
    seed: int = SEED,
    mmseqs_bin: Optional[Path] = None,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Assign each canonical sequence in `canon_indices` to half `0` (`S0`) or `1` (`S1`) with:
      1. Cluster-aware isolation (`mmseqs easy-linclust` at `min_id=0.30, cov=0.50`) so `>=30%-ID` homologs
         never straddle `S0` and `S1` (falling back to singletons if `mmseqs` is unavailable or `N < 40`).
      2. Exact 50/50 balance within every `group_key` (natural stratum or synthetic cell) via greedy
         descending cluster bin-packing.
    """
    N = len(canon_indices)
    stats = {"n_seqs": int(N), "n_clusters": int(N), "used_mmseqs": 0}
    if N == 0:
        return np.empty(0, dtype=np.int64), stats

    rng = np.random.RandomState(seed)
    cluster_of = np.arange(N, dtype=np.int64)

    if N >= 40:
        if mmseqs_bin is None:
            try:
                mmseqs_bin = find_mmseqs_binary(None)
            except FileNotFoundError:
                mmseqs_bin = None
        if mmseqs_bin is not None:
            try:
                with tempfile.TemporaryDirectory(prefix="v27_cf_clust_") as td_s:
                    td = Path(td_s)
                    in_fa = td / "in.fasta"
                    pref = td / "cl"
                    tmp_d = td / "tmp"
                    tmp_d.mkdir(parents=True, exist_ok=True)
                    with in_fa.open("w", encoding="utf-8") as fh:
                        for i, gi in enumerate(canon_indices):
                            s = all_seqs[int(gi)]
                            if s:
                                fh.write(f">s{i}\n{s}\n")
                    cmd = [
                        str(mmseqs_bin),
                        "easy-linclust",
                        str(in_fa),
                        str(pref),
                        str(tmp_d),
                        "--min-seq-id",
                        f"{min_id:.2f}",
                        "-c",
                        f"{cov:.2f}",
                        "--cov-mode",
                        "0",
                        "--threads",
                        str(max(1, int(threads))),
                        "-v",
                        "0",
                    ]
                    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
                    tsv_p = td / "cl_cluster.tsv"
                    if res.returncode == 0 and tsv_p.is_file():
                        rep_to_cid: Dict[str, int] = {}
                        with tsv_p.open("r", encoding="utf-8") as fh:
                            for line in fh:
                                parts = line.strip().split("\t")
                                if len(parts) < 2:
                                    continue
                                rep, mem = parts[0], parts[1]
                                if mem.startswith("s") and mem[1:].isdigit():
                                    cid = rep_to_cid.setdefault(rep, len(rep_to_cid))
                                    cluster_of[int(mem[1:])] = cid
                        stats["n_clusters"] = int(len(np.unique(cluster_of)))
                        stats["used_mmseqs"] = 1
            except Exception:
                pass

    # Group members by cluster, determine each cluster's dominant group_key (stratum or cell),
    # and greedily bin-pack clusters descending by size into S0 (0) vs S1 (1) per group_key!
    cl_members: Dict[int, List[int]] = defaultdict(list)
    for i in range(N):
        cl_members[int(cluster_of[i])].append(i)

    clusters_by_group: Dict[str, List[List[int]]] = defaultdict(list)
    for _cid, mems in cl_members.items():
        if len(mems) == 1:
            g_dom = str(group_keys[mems[0]])
        else:
            cnt_g: Dict[str, int] = defaultdict(int)
            for mi in mems:
                cnt_g[str(group_keys[mi])] += 1
            g_dom = max(cnt_g.items(), key=lambda kv: (kv[1], kv[0]))[0]
        clusters_by_group[g_dom].append(mems)

    half_ids = np.zeros(N, dtype=np.int64)
    for g_key in sorted(clusters_by_group.keys()):
        cl_list = clusters_by_group[g_key]
        # Random tie-break among same-size clusters, then descending by cluster size
        tie_order = rng.permutation(len(cl_list))
        cl_sorted = [cl_list[i] for i in sorted(range(len(cl_list)), key=lambda idx: (-len(cl_list[idx]), int(tie_order[idx])))]
        cnt0 = 0
        cnt1 = 0
        for mems in cl_sorted:
            if cnt0 < cnt1:
                h_pick = 0
            elif cnt1 < cnt0:
                h_pick = 1
            else:
                h_pick = int(rng.randint(0, 2))
            for mi in mems:
                half_ids[mi] = h_pick
            if h_pick == 0:
                cnt0 += len(mems)
            else:
                cnt1 += len(mems)

    return half_ids, stats


def assign_joint_crossfit_halves(
    pos_canon: np.ndarray,
    pos_groups: Sequence[str],
    neg_canon: np.ndarray,
    neg_groups: Sequence[str],
    paired_pos_neg_edges: Sequence[Tuple[int, int]],
    all_seqs: Sequence[str],
    min_id: float = 0.30,
    cov: float = 0.50,
    threads: int = 16,
    seed: int = SEED,
    mmseqs_bin: Optional[Path] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Jointly assign `(pos_canon, neg_canon)` to `S0` (0) vs `S1` (1) while keeping:
      1. 100% of declared matched-family `(i_pos, j_neg)` pairs in the SAME half (`S0` or `S1`).
      2. 100% of `>=min_id` (`mmseqs easy-linclust`) homolog clusters — across BOTH positives and
         negatives — in the SAME half via Union-Find.
      3. Balanced 50/50 packing per dominant group key (`pair:<cell>`, `pos:<cell>`, `neg:<stratum>`).
    """
    n_pos = len(pos_canon)
    n_neg = len(neg_canon)
    n_tot = n_pos + n_neg
    stats: Dict[str, Any] = {
        "n_pos": int(n_pos),
        "n_neg": int(n_neg),
        "n_paired_edges": int(len(paired_pos_neg_edges)),
        "n_paired_split": 0,
        "n_components": int(n_tot),
        "used_mmseqs": 0,
    }
    if n_tot == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), stats

    parent = list(range(n_tot))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for i_p, j_n in paired_pos_neg_edges:
        if 0 <= i_p < n_pos and 0 <= j_n < n_neg:
            _union(int(i_p), n_pos + int(j_n))

    combined_canon = np.concatenate([pos_canon, neg_canon]).astype(np.int64)
    if n_tot >= 40:
        if mmseqs_bin is None:
            try:
                mmseqs_bin = find_mmseqs_binary(None)
            except FileNotFoundError:
                mmseqs_bin = None
        if mmseqs_bin is not None:
            try:
                with tempfile.TemporaryDirectory(prefix="v27_jcf_clust_") as td_s:
                    td = Path(td_s)
                    in_fa = td / "in.fasta"
                    pref = td / "cl"
                    tmp_d = td / "tmp"
                    tmp_d.mkdir(parents=True, exist_ok=True)
                    with in_fa.open("w", encoding="utf-8") as fh:
                        for idx_c, gi in enumerate(combined_canon):
                            s = all_seqs[int(gi)]
                            if s:
                                fh.write(f">s{idx_c}\n{s}\n")
                    cmd = [
                        str(mmseqs_bin),
                        "easy-linclust",
                        str(in_fa),
                        str(pref),
                        str(tmp_d),
                        "--min-seq-id",
                        f"{min_id:.2f}",
                        "-c",
                        f"{cov:.2f}",
                        "--cov-mode",
                        "0",
                        "--threads",
                        str(max(1, int(threads))),
                        "-v",
                        "0",
                    ]
                    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
                    tsv_p = td / "cl_cluster.tsv"
                    if res.returncode == 0 and tsv_p.is_file():
                        rep_first: Dict[str, int] = {}
                        with tsv_p.open("r", encoding="utf-8") as fh:
                            for line in fh:
                                parts = line.strip().split("\t")
                                if len(parts) < 2:
                                    continue
                                rep, mem = parts[0], parts[1]
                                if mem.startswith("s") and mem[1:].isdigit():
                                    mi = int(mem[1:])
                                    if rep in rep_first:
                                        _union(rep_first[rep], mi)
                                    else:
                                        rep_first[rep] = mi
                        stats["used_mmseqs"] = 1
            except Exception:
                pass

    comp_members: Dict[int, List[int]] = defaultdict(list)
    for idx_c in range(n_tot):
        comp_members[_find(idx_c)].append(idx_c)
    stats["n_components"] = int(len(comp_members))

    comps_by_group: Dict[str, List[List[int]]] = defaultdict(list)
    for _root, mems in comp_members.items():
        pos_m = [m for m in mems if m < n_pos]
        neg_m = [m - n_pos for m in mems if m >= n_pos]
        if pos_m and neg_m:
            cnt_p: Dict[str, int] = defaultdict(int)
            for pi in pos_m:
                cnt_p[str(pos_groups[pi])] += 1
            g_dom = "pair:" + max(cnt_p.items(), key=lambda kv: (kv[1], kv[0]))[0]
        elif pos_m:
            cnt_p = defaultdict(int)
            for pi in pos_m:
                cnt_p[str(pos_groups[pi])] += 1
            g_dom = "pos:" + max(cnt_p.items(), key=lambda kv: (kv[1], kv[0]))[0]
        else:
            cnt_n: Dict[str, int] = defaultdict(int)
            for ni in neg_m:
                cnt_n[str(neg_groups[ni])] += 1
            g_dom = "neg:" + max(cnt_n.items(), key=lambda kv: (kv[1], kv[0]))[0]
        comps_by_group[g_dom].append(mems)

    rng = np.random.RandomState(seed)
    half_all = np.zeros(n_tot, dtype=np.int64)
    for g_key in sorted(comps_by_group.keys()):
        cl_list = comps_by_group[g_key]
        tie_order = rng.permutation(len(cl_list))
        cl_sorted = [
            cl_list[i]
            for i in sorted(range(len(cl_list)), key=lambda idx: (-len(cl_list[idx]), int(tie_order[idx])))
        ]
        cnt0 = 0
        cnt1 = 0
        for mems in cl_sorted:
            if cnt0 < cnt1:
                h_pick = 0
            elif cnt1 < cnt0:
                h_pick = 1
            else:
                h_pick = int(rng.randint(0, 2))
            for mi in mems:
                half_all[mi] = h_pick
            if h_pick == 0:
                cnt0 += len(mems)
            else:
                cnt1 += len(mems)

    pos_half = half_all[:n_pos].copy()
    neg_half = half_all[n_pos:].copy()
    n_split = sum(1 for i_p, j_n in paired_pos_neg_edges if int(pos_half[i_p]) != int(neg_half[j_n]))
    stats["n_paired_split"] = int(n_split)
    assert n_split == 0, f"Joint cross-fit split {n_split} matched-family pairs across S0/S1!"
    return pos_half, neg_half, stats


# =============================================================================
# 2. v2.7 Leak-Free Deduplicated OOB-Val & Expanded Pos/Neg Split Builder
# =============================================================================

@dataclass
class V27ExpandedSplitBundle:
    v22_pn_slots: np.ndarray
    v22_pn_labels: np.ndarray
    v22_pn_weights: np.ndarray
    v27_pn_slots: np.ndarray
    v27_pn_labels: np.ndarray
    v27_pn_weights: np.ndarray
    v27_pn_strata: np.ndarray
    v27_pn_half_ids: Optional[np.ndarray]
    crossfit_split_stats: Dict[str, Any]
    oob_val_nat_global: np.ndarray
    oob_val_nat_strata: np.ndarray
    oob_val_syn_global: np.ndarray
    oob_val_syn_cell_ids: np.ndarray
    oob_val_syn_is_hard: np.ndarray
    oob_val_cell_names: List[str]
    oob_id_filter_stats: Dict[str, int]
    n_mined_w55_v22: int
    n_mined_aux_nat_v22: int
    n_mined_w55_v27: int
    n_mined_w6_v27: int
    n_mined_aux_nat_v27: int
    n_total_pos_canon_v27: int
    n_total_neg_canon_v27: int
    n_neg_above_q985_v27: int
    per_stratum_mined_nat_v27: Dict[str, int]
    per_cell_mined_w55_v27: Dict[str, int]
    per_cell_mined_w6_v27: Dict[str, int]
    n_extra_partb_v27: int
    thr_oob_q75: float
    thr_oob_q985: float
    thr_oob_q99: float
    thr_oob_q997: float
    n_matched_family_nat_v27: int = 0
    n_matched_family_pairs_v27: int = 0
    n_dropped_colliding_syn_v27: int = 0
    n_dropped_oob_nat_paired_syn_v27: int = 0
    n_dropped_unpaired_syn_v27: int = 0
    n_aux_blocked_eval_parents_v27: int = 0
    v27_pn_pairs: Optional[np.ndarray] = None
    v27_pn_pair_neg_weights: Optional[np.ndarray] = None


def build_v27_expanded_posneg_and_oob_split(
    union_tok_cpu: torch.Tensor,
    union_mask_cpu: torch.Tensor,
    emb_u_cpu: torch.Tensor,
    slot_of_global: np.ndarray,
    all_seqs: Sequence[str],
    nat_tr_global: np.ndarray,
    nat_tr_strata: np.ndarray,
    anchor_syn_global: np.ndarray,
    unselected_partb_tr_by_cell: Dict[str, np.ndarray],
    net_teacher: base.PerTokenDetector,
    w55_elig_v22: Dict[str, Tuple[np.ndarray, int]],
    aux_elig_v22: Optional[Dict[str, Tuple[np.ndarray, int]]],
    w55_elig_v27: Dict[str, Tuple[np.ndarray, int]],
    wave6_elig_v27: Dict[str, Tuple[np.ndarray, int]],
    aux_elig_v27: Optional[Dict[str, Tuple[np.ndarray, int]]],
    crop_view_of: Optional[np.ndarray],
    args: argparse.Namespace,
    device: str = "cuda",
    seed: int = SEED,
    anchor_syn_by_cell: Optional[Dict[str, np.ndarray]] = None,
    matched_family_catalog: Optional[MatchedFamilyCatalog] = None,
    fold_eval_parent_nat_shas: Optional[set[str]] = None,
) -> V27ExpandedSplitBundle:
    """Build v2.7 expanded training split + leak-free, canonical-cell-deduplicated, `<25%-ID` OOB val."""
    rng_val = np.random.RandomState(seed + 1777)
    rng_v27 = np.random.RandomState(seed + 1901)

    eval_parent_forb: set[str] = set(fold_eval_parent_nat_shas) if fold_eval_parent_nat_shas else set()
    n_aux_blocked_eval_parents_v27 = 0
    oob_carve_before_matched = bool(getattr(args, "oob_carve_before_matched", False))
    additive_bg = bool(getattr(args, "matched_family_additive_bg", False))
    keep_mf_in_pre_oob = oob_carve_before_matched or additive_bg
    use_all_aux_nat = bool(getattr(args, "use_all_aux_nat", False))
    cand_mf_nat_shas: set[str] = set()

    # 0. When matched-family mode is active, always exclude Fold-f eval WT parents & W5.5 hold-out WT parents
    #    from `aux_elig_v27` BEFORE OOB carving (strict leak safety).
    #    Legacy default (`oob_carve_before_matched=False` and `additive_bg=False`) also strips
    #    `cand_mf_nat_shas` pre-carve; when `--oob-carve-before-matched` is set, `cand_mf_nat_shas` is
    #    stripped AFTER OOB carving; when `--matched-family-additive-bg` is set, paired `AuxV26` naturals
    #    are NEVER stripped from background negatives (avoiding pairing selection bias in `neg_bg_canon`)
    #    and instead receive additive weights `w_total = w_bg + w_mf` on their single deduplicated row.
    if matched_family_catalog is not None and aux_elig_v27:
        cand_syn_arrays: List[np.ndarray] = [anchor_syn_global]
        for arr_u in unselected_partb_tr_by_cell.values():
            if len(arr_u) > 0:
                cand_syn_arrays.append(arr_u)
        for arr_w, _ in w55_elig_v27.values():
            if len(arr_w) > 0:
                cand_syn_arrays.append(arr_w)
        for arr_6, _ in wave6_elig_v27.values():
            if len(arr_6) > 0:
                cand_syn_arrays.append(arr_6)
        for arr_s in cand_syn_arrays:
            for g_s in arr_s:
                n_sha = matched_family_catalog.syn_sha_to_nat_sha.get(seq_sha256(all_seqs[int(g_s)]))
                if n_sha and n_sha not in eval_parent_forb:
                    cand_mf_nat_shas.add(n_sha)

        blocked_aux_shas = eval_parent_forb if keep_mf_in_pre_oob else (eval_parent_forb | cand_mf_nat_shas)
        if blocked_aux_shas:
            filtered_aux_v27: Dict[str, Tuple[np.ndarray, int]] = {}
            for st, (g_n, cap_n) in aux_elig_v27.items():
                if len(g_n) == 0:
                    filtered_aux_v27[st] = (g_n, cap_n)
                    continue
                keep_m = np.ones(len(g_n), dtype=bool)
                for idx_a, g_val in enumerate(g_n):
                    sha_a = seq_sha256(all_seqs[int(g_val)])
                    if sha_a in blocked_aux_shas:
                        keep_m[idx_a] = False
                        if sha_a in eval_parent_forb:
                            n_aux_blocked_eval_parents_v27 += 1
                filtered_aux_v27[st] = (g_n[keep_m], cap_n)
            aux_elig_v27 = filtered_aux_v27

    # 1. Pre-carve stratum-balanced disjoint OOB validation naturals across all 4 strata
    val_nat_parts: List[np.ndarray] = []
    val_nat_st_parts: List[np.ndarray] = []
    aux_mine_candidates_v27: Dict[str, Tuple[np.ndarray, int]] = {}
    if aux_elig_v27:
        nonempty_st = [st for st, (g_n, cap_n) in aux_elig_v27.items() if len(g_n) > 0 and cap_n > 0]
        want_per_st = max(1, int(round(float(args.oob_val_nat_size) / max(1, len(nonempty_st)))))
        avail_val_by_st: Dict[str, int] = {}
        for st, (g_n, cap_n) in aux_elig_v27.items():
            M_st = len(g_n)
            if M_st == 0 or cap_n <= 0:
                avail_val_by_st[st] = 0
            elif use_all_aux_nat:
                # Carve identical balanced OOB val (`<= 25%` of stratum), then unlock 100% of remaining aux naturals!
                avail_val_by_st[st] = min(want_per_st, max(1, int(round(0.25 * M_st)))) if M_st >= 5 else 0
            elif M_st > cap_n:
                avail_val_by_st[st] = min(want_per_st, M_st - cap_n, max(1, int(round(0.25 * M_st))))
            elif M_st >= 5:
                avail_val_by_st[st] = max(1, M_st // 5)
            else:
                avail_val_by_st[st] = 0

        pos_avails = [avail_val_by_st[st] for st in nonempty_st if avail_val_by_st.get(st, 0) > 0]
        balanced_cap = min(pos_avails) if (len(pos_avails) == len(nonempty_st) >= 2 and min(pos_avails) >= 250) else None

        for st, (g_n, cap_n) in aux_elig_v27.items():
            M_st = len(g_n)
            if M_st == 0 or cap_n <= 0:
                aux_mine_candidates_v27[st] = (np.empty(0, dtype=np.int64), 0)
                continue
            n_val_st = avail_val_by_st[st]
            if balanced_cap is not None:
                n_val_st = min(n_val_st, balanced_cap)
            if n_val_st > 0:
                perm_st = rng_val.permutation(M_st)
                val_g = g_n[np.sort(perm_st[:n_val_st])]
                val_nat_parts.append(val_g)
                val_nat_st_parts.append(np.full(len(val_g), V27_STRATUM_TO_ID.get(st, -1), dtype=np.int64))
                rem_g = g_n[np.sort(perm_st[n_val_st:])]
            else:
                rem_g = g_n
            eff_cap_n = len(rem_g) if use_all_aux_nat else cap_n
            aux_mine_candidates_v27[st] = (rem_g, eff_cap_n)

        # Post-carve matched-family deduplication from background negatives when `--oob-carve-before-matched` is active
        # (skipped when `--matched-family-additive-bg` is active so paired aux naturals remain in the unbiased bg pool)
        if oob_carve_before_matched and (not additive_bg) and matched_family_catalog is not None and cand_mf_nat_shas:
            stripped_aux_mine: Dict[str, Tuple[np.ndarray, int]] = {}
            for st, (rem_g, eff_cap_n) in aux_mine_candidates_v27.items():
                if len(rem_g) == 0:
                    stripped_aux_mine[st] = (rem_g, eff_cap_n)
                    continue
                keep_bg = np.array(
                    [seq_sha256(all_seqs[int(g_val)]) not in cand_mf_nat_shas for g_val in rem_g],
                    dtype=bool,
                )
                rem_filt = rem_g[keep_bg]
                new_cap = len(rem_filt) if use_all_aux_nat else min(eff_cap_n, len(rem_filt))
                stripped_aux_mine[st] = (rem_filt, new_cap)
            aux_mine_candidates_v27 = stripped_aux_mine

    nat_tr_for_v27 = nat_tr_global
    nat_tr_st_for_v27 = nat_tr_strata
    if val_nat_parts:
        oob_val_nat_global = np.concatenate(val_nat_parts)
        oob_val_nat_strata = np.concatenate(val_nat_st_parts)
    else:
        n_fb = min(400, max(1, len(nat_tr_global) // 10)) if len(nat_tr_global) >= 4 else 0
        if n_fb > 0:
            p_fb = rng_val.permutation(len(nat_tr_global))
            vi = np.sort(p_fb[:n_fb])
            ti = np.sort(p_fb[n_fb:])
            oob_val_nat_global = nat_tr_global[vi]
            oob_val_nat_strata = nat_tr_strata[vi]
            nat_tr_for_v27 = nat_tr_global[ti]
            nat_tr_st_for_v27 = nat_tr_strata[ti]
        else:
            oob_val_nat_global = np.empty(0, dtype=np.int64)
            oob_val_nat_strata = np.empty(0, dtype=np.int64)

    oob_val_nat_shas: set[str] = (
        {seq_sha256(all_seqs[int(g)]) for g in oob_val_nat_global}
        if (keep_mf_in_pre_oob and len(oob_val_nat_global) > 0)
        else set()
    )

    # 2. Pre-carve disjoint OOB validation synthetics with CANONICAL cell-name deduplication!
    #    Every sequence from cell `cname` (unselected Part-B, W5.5, W6) gets the SAME `cid`.
    #    Also drops tiny Part-B-only leftover slices (`< oob_val_min_cell_n`) that have no W5.5/W6 reinforcement.
    w55_val_frac = float(args.oob_val_w55_frac)
    w55_mine_candidates_v27: Dict[str, Tuple[np.ndarray, int]] = {}
    w55_val_by_cell: Dict[str, np.ndarray] = {}
    for cname, (g_w, cap_w) in w55_elig_v27.items():
        M_w = len(g_w)
        if M_w >= 5 and w55_val_frac > 0.0:
            n_vw = min(max(1, int(round(w55_val_frac * M_w))), M_w - 1)
            perm_w = rng_val.permutation(M_w)
            w55_val_by_cell[cname] = g_w[np.sort(perm_w[:n_vw])]
            w55_mine_candidates_v27[cname] = (g_w[np.sort(perm_w[n_vw:])], cap_w)
        else:
            w55_mine_candidates_v27[cname] = (g_w, cap_w)

    wave6_mine_candidates_v27: Dict[str, Tuple[np.ndarray, int]] = {}
    w6_val_by_cell: Dict[str, np.ndarray] = {}
    for cname, (g_6, cap_6) in wave6_elig_v27.items():
        M_6 = len(g_6)
        if M_6 >= 10 and w55_val_frac > 0.0:
            n_v6 = min(60, max(1, int(round(0.05 * M_6))), M_6 - 1)
            perm_6 = rng_val.permutation(M_6)
            w6_val_by_cell[cname] = g_6[np.sort(perm_6[:n_v6])]
            wave6_mine_candidates_v27[cname] = (g_6[np.sort(perm_6[n_v6:])], cap_6)
        else:
            wave6_mine_candidates_v27[cname] = (g_6, cap_6)

    pb_val_by_cell: Dict[str, np.ndarray] = {}
    pb_extra_by_cell: Dict[str, np.ndarray] = {}
    for cname in sorted(unselected_partb_tr_by_cell.keys()):
        rem_pb = unselected_partb_tr_by_cell[cname]
        if len(rem_pb) == 0:
            continue
        take_pb = min(len(rem_pb), max(1, int(args.oob_val_partb_per_cell)))
        perm_pb = rng_val.choice(len(rem_pb), size=take_pb, replace=False)
        val_mask_pb = np.zeros(len(rem_pb), dtype=bool)
        val_mask_pb[perm_pb] = True
        pb_val_by_cell[cname] = rem_pb[val_mask_pb]
        if np.any(~val_mask_pb):
            pb_extra_by_cell[cname] = rem_pb[~val_mask_pb]

    all_oob_cells = sorted(set(pb_val_by_cell.keys()) | set(w55_val_by_cell.keys()) | set(w6_val_by_cell.keys()))
    min_cell_n = max(1, int(getattr(args, "oob_val_min_cell_n", 20)))
    # Filter tiny noisy cells unless doing so would leave fewer than 2 cells (e.g. tiny unit tests)
    kept_oob_cells = [
        c for c in all_oob_cells
        if (len(pb_val_by_cell.get(c, ())) + len(w55_val_by_cell.get(c, ())) + len(w6_val_by_cell.get(c, ()))) >= min_cell_n
    ]
    if len(kept_oob_cells) < 2:
        kept_oob_cells = all_oob_cells

    val_syn_parts: List[np.ndarray] = []
    val_syn_cids: List[np.ndarray] = []
    val_syn_hard_parts: List[np.ndarray] = []
    oob_cell_names: List[str] = []
    for cid, cname in enumerate(kept_oob_cells):
        c_parts: List[np.ndarray] = []
        c_hard: List[np.ndarray] = []
        if cname in pb_val_by_cell and len(pb_val_by_cell[cname]) > 0:
            arr = pb_val_by_cell[cname]
            c_parts.append(arr)
            c_hard.append(np.zeros(len(arr), dtype=bool))
        if cname in w55_val_by_cell and len(w55_val_by_cell[cname]) > 0:
            arr = w55_val_by_cell[cname]
            c_parts.append(arr)
            c_hard.append(np.ones(len(arr), dtype=bool))
        if cname in w6_val_by_cell and len(w6_val_by_cell[cname]) > 0:
            arr = w6_val_by_cell[cname]
            c_parts.append(arr)
            c_hard.append(np.ones(len(arr), dtype=bool))
        if c_parts:
            cat_c = np.concatenate(c_parts)
            val_syn_parts.append(cat_c)
            val_syn_cids.append(np.full(len(cat_c), cid, dtype=np.int32))
            val_syn_hard_parts.append(np.concatenate(c_hard))
            oob_cell_names.append(cname)

    if val_syn_parts:
        oob_val_syn_global = np.concatenate(val_syn_parts)
        oob_val_syn_cell_ids = np.concatenate(val_syn_cids)
        oob_val_syn_is_hard = np.concatenate(val_syn_hard_parts)
    else:
        oob_val_syn_global = np.empty(0, dtype=np.int64)
        oob_val_syn_cell_ids = np.empty(0, dtype=np.int32)
        oob_val_syn_is_hard = np.empty(0, dtype=bool)

    # 3. Single shared 2-split leak-free OOB teacher pass (identical protocol to v2.6)
    all_w55_full: Dict[str, np.ndarray] = {}
    for d_w in (w55_elig_v22, w55_elig_v27):
        for c, (g_arr, _) in d_w.items():
            if len(g_arr) > 0 and c not in all_w55_full:
                all_w55_full[c] = g_arr

    all_aux_full: Dict[str, np.ndarray] = {}
    for d_a in (aux_elig_v22 or {}, aux_elig_v27 or {}):
        for st, (g_arr, _) in d_a.items():
            if len(g_arr) > 0 and st not in all_aux_full:
                all_aux_full[st] = g_arr

    all_w6_full: Dict[str, np.ndarray] = {
        c: g_arr for c, (g_arr, cap_6) in wave6_mine_candidates_v27.items() if len(g_arr) > 0 and cap_6 > 0
    }

    s_nat_oob_full = np.zeros(len(nat_tr_global), dtype=np.float32)
    oob_w55_scores: Dict[str, np.ndarray] = {c: np.zeros(len(g), dtype=np.float32) for c, g in all_w55_full.items()}
    oob_aux_scores: Dict[str, np.ndarray] = {st: np.zeros(len(g), dtype=np.float32) for st, g in all_aux_full.items()}
    oob_w6_scores: Dict[str, np.ndarray] = {c: np.zeros(len(g), dtype=np.float32) for c, g in all_w6_full.items()}

    if len(nat_tr_global) >= 10 and len(anchor_syn_global) >= 10:
        base_c = np.concatenate([anchor_syn_global, nat_tr_global])
        base_y = np.r_[np.ones(len(anchor_syn_global), dtype=np.int64), np.zeros(len(nat_tr_global), dtype=np.int64)]
        skf2 = StratifiedKFold(n_splits=2, shuffle=True, random_state=seed + 19)
        n_pos_c = len(anchor_syn_global)
        for sp_i, (sub_tr, sub_va) in enumerate(skf2.split(np.zeros(len(base_c)), base_y)):
            tr_v, y_v = base.augment_with_crop_views(base_c[sub_tr], base_y[sub_tr].astype(np.float32), crop_view_of)
            net_oob = v26.train_pertoken_detector_cpu_stream(
                union_tok_cpu,
                union_mask_cpu,
                emb_u_cpu,
                y_v,
                epochs=args.oob_epochs,
                batch_size=args.train_batch_size,
                global_drop_prob=args.v22_global_drop_prob,
                seed=seed + 71 + sp_i,
                train_slots=slot_of_global[tr_v],
                device=device,
            )
            va_nat_pos = sub_va[sub_va >= n_pos_c] - n_pos_c
            if len(va_nat_pos) > 0:
                s_nat_oob_full[va_nat_pos] = v26.predict_logits_cpu_stream(
                    net_oob, union_tok_cpu, union_mask_cpu, emb_u_cpu,
                    slots=slot_of_global[nat_tr_global[va_nat_pos]], device=device,
                )
            for c, g_arr in all_w55_full.items():
                oob_w55_scores[c] += 0.5 * v26.predict_logits_cpu_stream(
                    net_oob, union_tok_cpu, union_mask_cpu, emb_u_cpu,
                    slots=slot_of_global[g_arr], device=device,
                )
            for st, g_arr in all_aux_full.items():
                oob_aux_scores[st] += 0.5 * v26.predict_logits_cpu_stream(
                    net_oob, union_tok_cpu, union_mask_cpu, emb_u_cpu,
                    slots=slot_of_global[g_arr], device=device,
                )
            for c, g_arr in all_w6_full.items():
                oob_w6_scores[c] += 0.5 * v26.predict_logits_cpu_stream(
                    net_oob, union_tok_cpu, union_mask_cpu, emb_u_cpu,
                    slots=slot_of_global[g_arr], device=device,
                )
            del net_oob
    else:
        s_nat_oob_full = v26.predict_logits_cpu_stream(
            net_teacher, union_tok_cpu, union_mask_cpu, emb_u_cpu,
            slots=slot_of_global[nat_tr_global], device=device,
        )
        for c, g_arr in all_w55_full.items():
            oob_w55_scores[c] = v26.predict_logits_cpu_stream(
                net_teacher, union_tok_cpu, union_mask_cpu, emb_u_cpu,
                slots=slot_of_global[g_arr], device=device,
            )
        for st, g_arr in all_aux_full.items():
            oob_aux_scores[st] = v26.predict_logits_cpu_stream(
                net_teacher, union_tok_cpu, union_mask_cpu, emb_u_cpu,
                slots=slot_of_global[g_arr], device=device,
            )
        for c, g_arr in all_w6_full.items():
            oob_w6_scores[c] = v26.predict_logits_cpu_stream(
                net_teacher, union_tok_cpu, union_mask_cpu, emb_u_cpu,
                slots=slot_of_global[g_arr], device=device,
            )

    # 4. Exact legacy `v22_posneg_scr` split (preserves baseline verification for reference TSV imports)
    v22_split = base.mine_wave55_and_build_v22_split(
        union_tok=union_tok_cpu[:1],
        union_mask=union_mask_cpu[:1],
        union_glob=emb_u_cpu[:1],
        slot_of_global=slot_of_global,
        nat_tr_global=nat_tr_global,
        anchor_syn_global=anchor_syn_global,
        net_teacher=net_teacher,
        w55_elig_by_cell=w55_elig_v22,
        crop_view_of=crop_view_of,
        mine_margin=args.wave55_mine_margin,
        oob_epochs=args.oob_epochs,
        batch_size=args.train_batch_size,
        global_drop_prob=args.v22_global_drop_prob,
        hard_nat_top_frac=args.hard_nat_top_frac,
        hard_nat_rel_weight=args.hard_nat_weight,
        precomputed_nat_oob=s_nat_oob_full,
        precomputed_w55_oob=oob_w55_scores,
        aux_nat_elig_by_stratum=aux_elig_v22,
        precomputed_aux_nat_oob=oob_aux_scores if aux_elig_v22 else None,
        posneg_rel_weight=args.posneg_nat_weight,
        seed=seed,
    )
    if v22_split.posneg_slots is not None and v22_split.posneg_labels is not None and v22_split.posneg_weights is not None:
        v22_slots, v22_labels, v22_weights = v22_split.posneg_slots, v22_split.posneg_labels, v22_split.posneg_weights
    else:
        v22_slots, v22_labels, v22_weights = v22_split.slots, v22_split.labels, v22_split.weights

    # 5. Build v2.7 expanded 4-stratum + rebalanced W5.5 + Wave-6 split
    if len(nat_tr_for_v27) == len(nat_tr_global):
        s_nat_v27_tr = s_nat_oob_full
    else:
        pos_map_nat = {int(g): i for i, g in enumerate(nat_tr_global)}
        s_nat_v27_tr = np.array([s_nat_oob_full[pos_map_nat[int(g)]] for g in nat_tr_for_v27], dtype=np.float32)

    thr_q997 = float(np.quantile(s_nat_v27_tr, float(args.v27_nat_upper_q)))
    thr_q99 = float(np.quantile(s_nat_v27_tr, 0.99))
    thr_q985 = float(np.quantile(s_nat_v27_tr, 0.985))
    thr_q90 = float(np.quantile(s_nat_v27_tr, 0.90))
    thr_q75 = float(np.quantile(s_nat_v27_tr, float(args.v27_nat_bnd_lo_q)))
    thr_q50 = float(np.quantile(s_nat_v27_tr, 0.50))

    # 5a. Non-holdout W5.5 mining
    upper_w55_v27 = thr_q99 + float(args.v27_w55_mine_margin)
    w55_v27_parts: List[np.ndarray] = []
    w55_picked_by_cell: Dict[str, np.ndarray] = {}
    per_cell_w55_v27: Dict[str, int] = {}
    for cname, (rem_w, cap_w) in w55_mine_candidates_v27.items():
        if len(rem_w) == 0 or cap_w <= 0:
            per_cell_w55_v27[cname] = 0
            continue
        full_g = all_w55_full[cname]
        pos_of_w = {int(g): i for i, g in enumerate(full_g)}
        s_w = np.array([oob_w55_scores[cname][pos_of_w[int(g)]] for g in rem_w], dtype=np.float32)

        ev_idx = np.flatnonzero(s_w <= upper_w55_v27)
        min_fl = min(len(rem_w), max(1, cap_w // 4))
        if len(ev_idx) < min_fl:
            ev_idx = np.argsort(s_w)[:min_fl]

        if len(ev_idx) <= cap_w:
            picked_l = ev_idx
        else:
            ev_s = s_w[ev_idx]
            bnd_p = ev_idx[ev_s >= thr_q50]
            deep_p = ev_idx[ev_s < thr_q50]
            want_b = int(round(0.70 * cap_w))
            want_d = cap_w - want_b
            if len(bnd_p) < want_b:
                t_b = bnd_p
                t_d = rng_v27.choice(deep_p, size=min(len(deep_p), cap_w - len(t_b)), replace=False)
            elif len(deep_p) < want_d:
                t_d = deep_p
                t_b = rng_v27.choice(bnd_p, size=min(len(bnd_p), cap_w - len(t_d)), replace=False)
            else:
                t_b = rng_v27.choice(bnd_p, size=want_b, replace=False)
                t_d = rng_v27.choice(deep_p, size=want_d, replace=False)
            picked_l = np.concatenate([t_b, t_d])
        picked_gw = rem_w[np.sort(picked_l)]
        w55_v27_parts.append(picked_gw)
        w55_picked_by_cell[cname] = picked_gw
        per_cell_w55_v27[cname] = int(len(picked_gw))

    # 5b. Wave-6 training-only synthetic mining
    upper_w6_v27 = thr_q99 + float(args.wave6_mine_margin)
    w6_v27_parts: List[np.ndarray] = []
    w6_picked_by_cell: Dict[str, np.ndarray] = {}
    per_cell_w6_v27: Dict[str, int] = {}
    for cname, (rem_6, cap_6) in wave6_mine_candidates_v27.items():
        if len(rem_6) == 0 or cap_6 <= 0:
            per_cell_w6_v27[cname] = 0
            continue
        s_6 = oob_w6_scores[cname]
        ev_idx6 = np.flatnonzero(s_6 <= upper_w6_v27)
        min_fl6 = min(len(rem_6), max(1, cap_6 // 2))
        if len(ev_idx6) < min_fl6:
            ev_idx6 = np.argsort(s_6)[:min_fl6]
        if len(ev_idx6) <= cap_6:
            picked_6 = ev_idx6
        else:
            picked_6 = rng_v27.choice(ev_idx6, size=cap_6, replace=False)
        picked_g6 = rem_6[np.sort(picked_6)]
        w6_v27_parts.append(picked_g6)
        w6_picked_by_cell[cname] = picked_g6
        per_cell_w6_v27[cname] = int(len(picked_g6))

    decouple_grad = bool(getattr(args, "v27_decouple_caps_and_grad", True))
    pb_extra_parts: List[np.ndarray] = []
    if decouple_grad and pb_extra_by_cell:
        for cname in sorted(pb_extra_by_cell.keys()):
            if len(pb_extra_by_cell[cname]) > 0:
                pb_extra_parts.append(pb_extra_by_cell[cname])
    pb_extra_v27 = np.concatenate(pb_extra_parts) if pb_extra_parts else np.empty(0, dtype=np.int64)

    w55_mined_v27 = np.concatenate(w55_v27_parts) if w55_v27_parts else np.empty(0, dtype=np.int64)
    w6_mined_v27 = np.concatenate(w6_v27_parts) if w6_v27_parts else np.empty(0, dtype=np.int64)
    pos_canon_v27 = np.concatenate([anchor_syn_global, pb_extra_v27, w55_mined_v27, w6_mined_v27])

    pos_cnames: List[str] = [""] * len(pos_canon_v27)
    if len(pos_canon_v27) > 0:
        cell_of_g: Dict[int, str] = {}
        if anchor_syn_by_cell:
            for cname, g_arr in anchor_syn_by_cell.items():
                for g_i in g_arr:
                    cell_of_g[int(g_i)] = cname
        for cname, g_arr in pb_extra_by_cell.items():
            for g_i in g_arr:
                cell_of_g[int(g_i)] = cname
        for cname, g_arr in w55_picked_by_cell.items():
            for g_i in g_arr:
                cell_of_g[int(g_i)] = cname
        for cname, g_arr in w6_picked_by_cell.items():
            for g_i in g_arr:
                cell_of_g[int(g_i)] = cname
        pos_cnames = [cell_of_g.get(int(g_i), "") for g_i in pos_canon_v27]

    # Optional: drop conditioned training synthetics that collided with nat12k/viral/w55h OR whose
    # matched natural was blocked by Fold-f eval/W5.5-holdout parent exclusion (cannot receive a clean
    # matched natural in this fold), while keeping all unconditioned synthetics and clean `no_nat` ZymCTRL!
    n_dropped_colliding_syn_v27 = 0
    if (
        matched_family_catalog is not None
        and bool(getattr(args, "matched_family_drop_colliding_syn", False))
        and len(pos_canon_v27) > 0
        and (matched_family_catalog.colliding_syn_shas or eval_parent_forb)
    ):
        keep_syn_list: List[bool] = []
        for g_i in pos_canon_v27:
            s_sha_i = seq_sha256(all_seqs[int(g_i)])
            if s_sha_i in matched_family_catalog.colliding_syn_shas:
                keep_syn_list.append(False)
            else:
                n_sha_i = matched_family_catalog.syn_sha_to_nat_sha.get(s_sha_i)
                keep_syn_list.append(not (n_sha_i is not None and n_sha_i in eval_parent_forb))
        keep_syn = np.array(keep_syn_list, dtype=bool)
        if np.any(keep_syn):
            n_dropped_colliding_syn_v27 = int(np.sum(~keep_syn))
            pos_canon_v27 = pos_canon_v27[keep_syn]
            pos_cnames = [cn for cn, k in zip(pos_cnames, keep_syn) if k]

    # When `--oob-carve-before-matched` or `--matched-family-additive-bg` is active, exclude any synthetic
    # whose 1:1 matched natural landed in `oob_val_nat_global` so (a) `oob_val_nat` is never shrunk by
    # cross-class <25%-ID filtering against its own paired synthetics, and (b) no orphan paired synthetic
    # enters without its matched natural.
    n_dropped_oob_nat_paired_syn_v27 = 0
    if (
        keep_mf_in_pre_oob
        and matched_family_catalog is not None
        and len(pos_canon_v27) > 0
        and oob_val_nat_shas
    ):
        keep_not_oob_paired = np.array(
            [
                matched_family_catalog.syn_sha_to_nat_sha.get(seq_sha256(all_seqs[int(g_i)]), "")
                not in oob_val_nat_shas
                for g_i in pos_canon_v27
            ],
            dtype=bool,
        )
        if np.any(keep_not_oob_paired):
            n_dropped_oob_nat_paired_syn_v27 = int(np.sum(~keep_not_oob_paired))
            pos_canon_v27 = pos_canon_v27[keep_not_oob_paired]
            pos_cnames = [cn for cn, k in zip(pos_cnames, keep_not_oob_paired) if k]

    syn_grad_budgets = resolve_syn_grad_budgets(getattr(args, "syn_grad_budget_profile", "v27"))
    if decouple_grad and len(pos_canon_v27) > 0:
        w_pos_v27 = compute_v27_pos_cell_weights(pos_cnames, grad_budgets=syn_grad_budgets)
    else:
        w_pos_v27 = np.ones(len(pos_canon_v27), dtype=np.float32)
    st_pos_v27 = np.full(len(pos_canon_v27), -1, dtype=np.int64)

    # 5c. 4-Stratum Aux Natural Mining (preserving per-stratum IDs for StratumNatQuantileTracker!)
    aux_v27_parts: List[np.ndarray] = []
    aux_v27_score_parts: List[np.ndarray] = []
    aux_v27_st_parts: List[np.ndarray] = []
    per_stratum_nat_v27: Dict[str, int] = {}

    for st, (rem_n, cap_n) in aux_mine_candidates_v27.items():
        if len(rem_n) == 0 or cap_n <= 0:
            per_stratum_nat_v27[st] = 0
            continue
        full_gn = all_aux_full[st]
        pos_of_n = {int(g): i for i, g in enumerate(full_gn)}
        s_n = np.array([oob_aux_scores[st][pos_of_n[int(g)]] for g in rem_n], dtype=np.float32)

        bnd_all = np.flatnonzero((s_n >= thr_q75) & (s_n <= thr_q997))
        clean_all = np.flatnonzero(s_n < thr_q75)
        safe_total = len(bnd_all) + len(clean_all)

        if safe_total == 0:
            picked_nl = np.argsort(s_n)[: min(len(rem_n), cap_n)]
        elif safe_total <= cap_n:
            picked_nl = np.concatenate([bnd_all, clean_all])
        else:
            want_bnd = min(len(bnd_all), int(round(0.70 * cap_n)))
            want_clean = min(len(clean_all), cap_n - want_bnd)
            if want_bnd + want_clean < cap_n:
                extra_bnd = min(len(bnd_all) - want_bnd, cap_n - (want_bnd + want_clean))
                want_bnd += extra_bnd
                extra_clean = min(len(clean_all) - want_clean, cap_n - (want_bnd + want_clean))
                want_clean += extra_clean

            if want_bnd >= len(bnd_all):
                take_bnd = bnd_all
            elif want_bnd > 0:
                hi_b = bnd_all[s_n[bnd_all] >= thr_q90]
                lo_b = bnd_all[s_n[bnd_all] < thr_q90]
                want_hi = int(round(0.50 * want_bnd))
                want_lo = want_bnd - want_hi
                if len(hi_b) < want_hi:
                    t_hi = hi_b
                    t_lo = rng_v27.choice(lo_b, size=min(len(lo_b), want_bnd - len(t_hi)), replace=False)
                elif len(lo_b) < want_lo:
                    t_lo = lo_b
                    t_hi = rng_v27.choice(hi_b, size=min(len(hi_b), want_bnd - len(t_lo)), replace=False)
                else:
                    t_hi = rng_v27.choice(hi_b, size=want_hi, replace=False)
                    t_lo = rng_v27.choice(lo_b, size=want_lo, replace=False)
                take_bnd = np.concatenate([t_hi, t_lo])
            else:
                take_bnd = np.empty(0, dtype=np.int64)

            if want_clean >= len(clean_all):
                take_clean = clean_all
            elif want_clean > 0:
                take_clean = rng_v27.choice(clean_all, size=want_clean, replace=False)
            else:
                take_clean = np.empty(0, dtype=np.int64)

            picked_nl = np.concatenate([take_bnd, take_clean])

        picked_nl = np.sort(picked_nl)
        picked_gn = rem_n[picked_nl]
        aux_v27_parts.append(picked_gn)
        aux_v27_score_parts.append(s_n[picked_nl])
        aux_v27_st_parts.append(np.full(len(picked_gn), V27_STRATUM_TO_ID.get(st, -1), dtype=np.int64))
        per_stratum_nat_v27[st] = int(len(picked_gn))

    aux_mined_v27 = np.concatenate(aux_v27_parts) if aux_v27_parts else np.empty(0, dtype=np.int64)
    aux_scores_v27 = np.concatenate(aux_v27_score_parts) if aux_v27_score_parts else np.empty(0, dtype=np.float32)
    aux_st_v27 = np.concatenate(aux_v27_st_parts) if aux_v27_st_parts else np.empty(0, dtype=np.int64)

    neg_bg_canon = np.concatenate([nat_tr_for_v27, aux_mined_v27])
    s_neg_bg = np.concatenate([s_nat_v27_tr, aux_scores_v27])
    st_neg_bg = np.concatenate([nat_tr_st_for_v27, aux_st_v27])
    n_above_q985 = int(np.sum(s_neg_bg >= thr_q985))

    # 5d. Fold-safe 1:1 matched-family natural admission with exact dynamic 50:50 within-family weights!
    #     Bypasses `--aux-nat-caps`, OOB carving, and `thr_q997` pruning; never admits Fold-f eval parents.
    paired_mode = str(getattr(args, "paired_training_mode", "off") or "off")
    n_dropped_unpaired_syn_v27 = 0
    neg_bg_g_to_idx: Dict[int, int] = {int(g): idx for idx, g in enumerate(neg_bg_canon.tolist())}
    neg_bg_set = set(neg_bg_g_to_idx.keys())
    oob_nat_set_pre = set(int(x) for x in oob_val_nat_global.tolist())

    if paired_mode == "matched_syn_only" and matched_family_catalog is not None and len(pos_canon_v27) > 0:
        keep_paired_syn: List[bool] = []
        for g_syn in pos_canon_v27:
            n_sha = matched_family_catalog.syn_sha_to_nat_sha.get(seq_sha256(all_seqs[int(g_syn)]))
            g_nat = matched_family_catalog.nat_sha_to_global.get(n_sha) if (n_sha and n_sha not in eval_parent_forb) else None
            in_bg_blocked = (not additive_bg) and (g_nat in neg_bg_set)
            keep_paired_syn.append(g_nat is not None and (not in_bg_blocked) and g_nat not in oob_nat_set_pre)
        keep_p_arr = np.array(keep_paired_syn, dtype=bool)
        if np.any(keep_p_arr):
            n_dropped_unpaired_syn_v27 = int(np.sum(~keep_p_arr))
            pos_canon_v27 = pos_canon_v27[keep_p_arr]
            pos_cnames = [cn for cn, k in zip(pos_cnames, keep_p_arr) if k]
            if decouple_grad:
                w_pos_v27 = compute_v27_pos_cell_weights(pos_cnames, grad_budgets=syn_grad_budgets)
            else:
                w_pos_v27 = np.ones(len(pos_canon_v27), dtype=np.float32)
            st_pos_v27 = np.full(len(pos_canon_v27), -1, dtype=np.int64)

    matched_nat_weight_by_g: Dict[int, float] = defaultdict(float)
    matched_nat_st_by_g: Dict[int, int] = {}
    paired_pos_to_nat_g: List[Tuple[int, int]] = []
    pos_is_matched = np.zeros(len(pos_canon_v27), dtype=bool)
    n_matched_family_pairs_v27 = 0
    pair_weight_mult = float(getattr(args, "matched_family_pair_weight_mult", 1.0))

    if matched_family_catalog is not None and len(pos_canon_v27) > 0:
        for i_p, g_syn in enumerate(pos_canon_v27):
            n_sha = matched_family_catalog.syn_sha_to_nat_sha.get(seq_sha256(all_seqs[int(g_syn)]))
            if not n_sha or n_sha in eval_parent_forb:
                continue
            g_nat = matched_family_catalog.nat_sha_to_global.get(n_sha)
            if g_nat is None or g_nat in oob_nat_set_pre or ((not additive_bg) and g_nat in neg_bg_set):
                continue
            matched_nat_weight_by_g[g_nat] += float(w_pos_v27[i_p]) * pair_weight_mult
            if g_nat not in matched_nat_st_by_g:
                st_name_m = matched_family_catalog.nat_sha_to_stratum.get(n_sha, "Pre2021_InDist")
                matched_nat_st_by_g[g_nat] = V27_STRATUM_TO_ID.get(st_name_m, V27_STRATUM_TO_ID["Pre2021_InDist"])
            paired_pos_to_nat_g.append((i_p, g_nat))
            pos_is_matched[i_p] = True
            n_matched_family_pairs_v27 += 1

    matched_nat_sorted_g = sorted(matched_nat_weight_by_g.keys())
    n_matched_family_nat_v27 = len(matched_nat_sorted_g)
    paired_pos_neg_local_edges: List[Tuple[int, int]] = []
    w_mf_on_neg: Optional[np.ndarray] = None

    if n_matched_family_nat_v27 > 0:
        w_matched_nat = np.array([matched_nat_weight_by_g[g] for g in matched_nat_sorted_g], dtype=np.float32)
        st_matched_nat = np.array([matched_nat_st_by_g[g] for g in matched_nat_sorted_g], dtype=np.int64)

        # Separate matched naturals already present in `neg_bg_canon` (when `--matched-family-additive-bg` is on)
        # from extra matched-only naturals appended after `neg_bg_canon`, guaranteeing 0 duplicate rows.
        bg_n = len(neg_bg_canon)
        extra_mf_nat_g: List[int] = []
        extra_mf_nat_st: List[int] = []
        nat_g_to_neg_idx: Dict[int, int] = {}
        for g in matched_nat_sorted_g:
            if g in neg_bg_g_to_idx:
                nat_g_to_neg_idx[g] = neg_bg_g_to_idx[g]
            else:
                nat_g_to_neg_idx[g] = bg_n + len(extra_mf_nat_g)
                extra_mf_nat_g.append(g)
                extra_mf_nat_st.append(matched_nat_st_by_g[g])
        paired_pos_neg_local_edges = [(i_p, nat_g_to_neg_idx[g_nat]) for i_p, g_nat in paired_pos_to_nat_g]

        # Scale background negatives per stratum so exact 50:50 within-family weight
        # (`w_nat(F) == sum(w_syn, F) * mult`) holds AND exact 50:50 global pos:neg balance
        # holds whenever `w_matched_sum <= 0.75 * w_pos_total`, while keeping a `0.25 * w_pos_total`
        # floor on background strata in high-match or `matched_syn_only` runs.
        #
        # Two background stratum allocation modes (`--matched-family-bg-mode`):
        #   - `decoupled` (default, v3 fix): matched pairs cancel each other 1:1 inside each family,
        #     so `target_bg_w` (which opposes unpaired de-novo synthetics) is allocated directly by
        #     target stratum shares (`DEFAULT_V3_UNPAIRED_BG_STRATUM_SHARES` or CLI override) WITHOUT
        #     subtracting `mf_s`. This prevents draining DarkMatter/Pre2021 background into
        #     Excised_Domains/Post2021 and eliminates the +0.72-logit DarkMatter upward drift.
        #     With `--matched-family-additive-bg`, paired `AuxV26` naturals remain in `neg_bg_canon`
        #     so `target_bg_w` is spread over the full unbiased stratum pool (`w_total = w_bg + w_mf`)
        #     instead of concentrating solely on unpaired pairing rejects.
        #   - `subtract_mf` (legacy): subtracts `mf_s` from each stratum's total share target with a
        #     20% floor (retained for exact reproduction / ablation of the first v3 run).
        w_pos_total = float(np.sum(w_pos_v27))
        w_matched_sum = float(np.sum(w_matched_nat))
        min_bg_w = 0.25 * w_pos_total if len(neg_bg_canon) > 0 else 1e-6
        target_bg_w = max(min_bg_w, w_pos_total - w_matched_sum)

        w_bg_raw = np.where(s_neg_bg >= thr_q75, float(args.posneg_nat_weight), 1.0).astype(np.float32)
        bg_strata_uniq = [int(sid) for sid in np.unique(st_neg_bg) if int(sid) >= 0]
        bg_mode = str(getattr(args, "matched_family_bg_mode", "decoupled") or "decoupled").strip().lower()
        if len(bg_strata_uniq) >= 2:
            if bg_mode == "subtract_mf":
                tot_bg_raw = max(1e-6, float(np.sum(w_bg_raw)))
                w_neg_target_tot = w_matched_sum + target_bg_w
                des_bg_by_st: Dict[int, float] = {}
                for sid in bg_strata_uniq:
                    m_bg_s = st_neg_bg == sid
                    base_share_s = float(np.sum(w_bg_raw[m_bg_s])) / tot_bg_raw
                    target_tot_s = w_neg_target_tot * base_share_s
                    mf_s = float(np.sum(w_matched_nat[st_matched_nat == sid]))
                    floor_s = 0.20 * target_tot_s
                    des_bg_by_st[sid] = max(floor_s, target_tot_s - mf_s)
            elif bg_mode == "decoupled":
                target_shares = parse_bg_stratum_shares(getattr(args, "matched_family_bg_stratum_shares", ""))
                des_bg_by_st = {}
                for sid in bg_strata_uniq:
                    des_bg_by_st[sid] = float(target_shares.get(sid, 0.25))
            else:
                raise ValueError(
                    f"Unknown --matched-family-bg-mode {bg_mode!r}; choose from ('decoupled', 'subtract_mf')"
                )
            sum_des = max(1e-6, sum(des_bg_by_st.values()))
            w_bg_v27 = np.empty_like(w_bg_raw)
            for sid in bg_strata_uniq:
                m_bg_s = st_neg_bg == sid
                alloc_s = target_bg_w * (des_bg_by_st[sid] / sum_des)
                w_bg_v27[m_bg_s] = w_bg_raw[m_bg_s] * (alloc_s / max(1e-6, float(np.sum(w_bg_raw[m_bg_s]))))
            m_unk = st_neg_bg < 0
            if np.any(m_unk):
                tot_bg_raw = max(1e-6, float(np.sum(w_bg_raw)))
                w_bg_v27[m_unk] = w_bg_raw[m_unk] * (target_bg_w / tot_bg_raw)
                w_bg_v27 *= target_bg_w / max(1e-6, float(np.sum(w_bg_v27)))
        else:
            w_bg_v27 = w_bg_raw * (target_bg_w / max(1e-6, float(np.sum(w_bg_raw))))

        if extra_mf_nat_g:
            extra_mf_canon = np.array(extra_mf_nat_g, dtype=np.int64)
            extra_mf_st_arr = np.array(extra_mf_nat_st, dtype=np.int64)
            neg_canon_v27 = np.concatenate([neg_bg_canon, extra_mf_canon])
            st_neg_v27 = np.concatenate([st_neg_bg, extra_mf_st_arr])
            w_bg_on_neg = np.concatenate([w_bg_v27, np.zeros(len(extra_mf_nat_g), dtype=np.float32)])
        else:
            neg_canon_v27 = neg_bg_canon.copy()
            st_neg_v27 = st_neg_bg.copy()
            w_bg_on_neg = w_bg_v27.copy()

        w_mf_on_neg = np.zeros(len(neg_canon_v27), dtype=np.float32)
        for g in matched_nat_sorted_g:
            w_mf_on_neg[nat_g_to_neg_idx[g]] = float(matched_nat_weight_by_g[g])
        w_neg_v27 = (w_bg_on_neg + w_mf_on_neg).astype(np.float32)
    else:
        neg_canon_v27 = neg_bg_canon
        st_neg_v27 = st_neg_bg
        w_neg_raw_v27 = np.where(s_neg_bg >= thr_q75, float(args.posneg_nat_weight), 1.0).astype(np.float32)
        neg_scale_v27 = float(np.sum(w_pos_v27)) / max(1e-6, float(np.sum(w_neg_raw_v27)))
        w_neg_v27 = (w_neg_raw_v27 * neg_scale_v27).astype(np.float32)

    canon_v27 = np.concatenate([pos_canon_v27, neg_canon_v27])
    y_canon_v27 = np.r_[np.ones(len(pos_canon_v27), dtype=np.float32), np.zeros(len(neg_canon_v27), dtype=np.float32)]
    w_canon_v27 = np.concatenate([w_pos_v27, w_neg_v27])
    st_canon_v27 = np.concatenate([st_pos_v27, st_neg_v27])

    half_v27: Optional[np.ndarray] = None
    cf_stats: Dict[str, Any] = {}
    if bool(getattr(args, "stage_b_crossfit", False)):
        cf_threads = int(getattr(args, "mmseqs_threads", 16))
        neg_groups = [str(int(s)) for s in st_neg_v27]
        if paired_pos_neg_local_edges:
            pos_half, neg_half, joint_cf_st = assign_joint_crossfit_halves(
                pos_canon=pos_canon_v27,
                pos_groups=pos_cnames,
                neg_canon=neg_canon_v27,
                neg_groups=neg_groups,
                paired_pos_neg_edges=paired_pos_neg_local_edges,
                all_seqs=all_seqs,
                min_id=0.30,
                cov=0.50,
                threads=cf_threads,
                seed=seed + 3101,
            )
            half_canon_v27 = np.concatenate([pos_half, neg_half]).astype(np.int64)
            cf_stats = {
                "joint": joint_cf_st,
                "s0_pos": int(np.sum(pos_half == 0)),
                "s1_pos": int(np.sum(pos_half == 1)),
                "s0_neg": int(np.sum(neg_half == 0)),
                "s1_neg": int(np.sum(neg_half == 1)),
            }
        else:
            pos_half, pos_cf_st = assign_crossfit_halves(
                pos_canon_v27,
                pos_cnames,
                all_seqs,
                min_id=0.30,
                cov=0.50,
                threads=cf_threads,
                seed=seed + 3101,
            )
            neg_half, neg_cf_st = assign_crossfit_halves(
                neg_canon_v27,
                neg_groups,
                all_seqs,
                min_id=0.30,
                cov=0.50,
                threads=cf_threads,
                seed=seed + 3107,
            )
            half_canon_v27 = np.concatenate([pos_half, neg_half]).astype(np.int64)
            cf_stats = {
                "pos": pos_cf_st,
                "neg": neg_cf_st,
                "s0_pos": int(np.sum(pos_half == 0)),
                "s1_pos": int(np.sum(pos_half == 1)),
                "s0_neg": int(np.sum(neg_half == 0)),
                "s1_neg": int(np.sum(neg_half == 1)),
            }
    else:
        half_canon_v27 = None

    views_v27, y_v27, w_v27, st_v27 = augment_with_crop_views_weights_and_strata(
        canon_v27,
        y_canon_v27,
        w_canon_v27,
        st_canon_v27,
        crop_view_of,
        conserve_parent_weight=decouple_grad,
        crop_weight_share=float(getattr(args, "crop_jitter_prob", 0.35)),
    )
    if half_canon_v27 is not None:
        if crop_view_of is not None and len(canon_v27) > 0:
            has_crop_cf = crop_view_of[canon_v27] >= 0
            half_v27 = (
                np.concatenate([half_canon_v27, half_canon_v27[has_crop_cf]]).astype(np.int64)
                if np.any(has_crop_cf)
                else half_canon_v27.astype(np.int64)
            )
        else:
            half_v27 = half_canon_v27.astype(np.int64)
        assert len(half_v27) == len(views_v27), "Cross-fit half_ids length mismatch with views!"

    v27_slots = slot_of_global[views_v27]
    if np.any(v27_slots < 0):
        raise RuntimeError("Unmaterialized global view encountered in build_v27_expanded_posneg_and_oob_split.")

    # Build exact weight-conserving view-level matched pairs `(row_pos, row_neg)` + per-visit `pair_neg_weights`
    v27_pn_pairs: Optional[np.ndarray] = None
    v27_pn_pair_neg_weights: Optional[np.ndarray] = None
    if paired_pos_neg_local_edges:
        n_canon_tot = len(canon_v27)
        n_pos_canon = len(pos_canon_v27)
        canon_to_crop_row: Dict[int, int] = {}
        if crop_view_of is not None and len(views_v27) > n_canon_tot:
            crop_canon_positions = np.flatnonzero(crop_view_of[canon_v27] >= 0)
            for offset_c, canon_row in enumerate(crop_canon_positions.tolist()):
                canon_to_crop_row[int(canon_row)] = n_canon_tot + offset_c

        # Compute each paired positive's exact share of its matched natural's total weight
        pos_w_tot_by_p: Dict[int, float] = {}
        sum_pos_w_by_n: Dict[int, float] = defaultdict(float)
        for i_p, j_n in paired_pos_neg_local_edges:
            r_p = int(i_p)
            r_n = n_pos_canon + int(j_n)
            wp_tot = float(w_v27[r_p]) + (float(w_v27[canon_to_crop_row[r_p]]) if r_p in canon_to_crop_row else 0.0)
            pos_w_tot_by_p[r_p] = wp_tot
            sum_pos_w_by_n[r_n] += wp_tot

        pair_rows_list: List[Tuple[int, int]] = []
        pair_neg_w_list: List[float] = []
        for i_p, j_n in paired_pos_neg_local_edges:
            r_p = int(i_p)
            r_n = n_pos_canon + int(j_n)
            wp_tot = pos_w_tot_by_p[r_p]
            share_p = wp_tot / max(1e-12, sum_pos_w_by_n[r_n])
            r_p_c = canon_to_crop_row.get(r_p)
            r_n_c = canon_to_crop_row.get(r_n)
            # Only the matched-family weight component (`w_mf_on_neg[j_n]`) goes into co-batched pairs;
            # any additive background weight (`w_bg`) stays as `rem_w` for unpaired background updates!
            mf_frac = (
                float(w_mf_on_neg[int(j_n)]) / max(1e-12, float(w_neg_v27[int(j_n)]))
                if w_mf_on_neg is not None
                else 1.0
            )
            wn_canon = float(w_v27[r_n]) * mf_frac
            if r_p_c is not None and r_n_c is not None:
                pair_rows_list.append((r_p, r_n))
                pair_neg_w_list.append(share_p * wn_canon)
                pair_rows_list.append((r_p_c, r_n_c))
                pair_neg_w_list.append(share_p * float(w_v27[r_n_c]) * mf_frac)
            elif r_p_c is not None:
                frac_c = float(w_v27[r_p]) / max(1e-12, wp_tot)
                frac_cr = float(w_v27[r_p_c]) / max(1e-12, wp_tot)
                pair_rows_list.append((r_p, r_n))
                pair_neg_w_list.append(share_p * wn_canon * frac_c)
                pair_rows_list.append((r_p_c, r_n))
                pair_neg_w_list.append(share_p * wn_canon * frac_cr)
            else:
                pair_rows_list.append((r_p, r_n))
                pair_neg_w_list.append(share_p * wn_canon)
        if pair_rows_list:
            v27_pn_pairs = np.array(pair_rows_list, dtype=np.int64)
            v27_pn_pair_neg_weights = np.array(pair_neg_w_list, dtype=np.float32)

    # 6. Fast MMseqs2 `<25%-ID` isolation on OOB validation against actual training sets!
    oob_id_stats = {
        "oob_nat_before": int(len(oob_val_nat_global)),
        "oob_nat_dropped_id25": 0,
        "oob_nat_dropped_vs_nat": 0,
        "oob_nat_dropped_vs_syn": 0,
        "oob_syn_before": int(len(oob_val_syn_global)),
        "oob_syn_dropped_id25": 0,
        "oob_syn_dropped_vs_syn": 0,
        "oob_syn_dropped_vs_nat": 0,
    }
    if bool(getattr(args, "oob_val_mmseqs_filter", True)) and (len(oob_val_nat_global) > 0 or len(oob_val_syn_global) > 0):
        (
            oob_val_nat_global,
            oob_val_nat_strata,
            oob_val_syn_global,
            oob_val_syn_cell_ids,
            oob_val_syn_is_hard,
            oob_id_stats,
        ) = filter_oob_val_identity_25(
            oob_val_nat_global=oob_val_nat_global,
            oob_val_nat_strata=oob_val_nat_strata,
            oob_val_syn_global=oob_val_syn_global,
            oob_val_syn_cell_ids=oob_val_syn_cell_ids,
            oob_val_syn_is_hard=oob_val_syn_is_hard,
            train_nat_global=neg_canon_v27,
            train_syn_global=pos_canon_v27,
            all_seqs=all_seqs,
            threads=int(getattr(args, "mmseqs_threads", 16)),
        )

    # Strict disjointness check between v2.7 training parents/views and OOB validation mini-set!
    oob_canon_set = set(int(x) for x in oob_val_nat_global.tolist()) | set(int(x) for x in oob_val_syn_global.tolist())
    assert oob_canon_set.isdisjoint(canon_v27.tolist()), "OOB validation parent sequence leaked into v2.7 training!"
    if crop_view_of is not None and oob_canon_set:
        oob_arr = np.array(sorted(oob_canon_set), dtype=np.int64)
        oob_crops = crop_view_of[oob_arr][crop_view_of[oob_arr] >= 0]
        assert set(int(x) for x in oob_crops.tolist()).isdisjoint(views_v27.tolist()), (
            "OOB validation crop view leaked into v2.7 training!"
        )

    return V27ExpandedSplitBundle(
        v22_pn_slots=v22_slots,
        v22_pn_labels=v22_labels,
        v22_pn_weights=v22_weights,
        v27_pn_slots=v27_slots,
        v27_pn_labels=y_v27,
        v27_pn_weights=w_v27,
        v27_pn_strata=st_v27,
        v27_pn_half_ids=half_v27,
        crossfit_split_stats=cf_stats,
        oob_val_nat_global=oob_val_nat_global,
        oob_val_nat_strata=oob_val_nat_strata,
        oob_val_syn_global=oob_val_syn_global,
        oob_val_syn_cell_ids=oob_val_syn_cell_ids,
        oob_val_syn_is_hard=oob_val_syn_is_hard,
        oob_val_cell_names=oob_cell_names,
        oob_id_filter_stats=oob_id_stats,
        n_mined_w55_v22=int(v22_split.n_mined_syn_canon),
        n_mined_aux_nat_v22=int(v22_split.n_mined_aux_nat_canon),
        n_mined_w55_v27=int(len(w55_mined_v27)),
        n_mined_w6_v27=int(len(w6_mined_v27)),
        n_mined_aux_nat_v27=int(len(aux_mined_v27)),
        n_total_pos_canon_v27=int(len(pos_canon_v27)),
        n_total_neg_canon_v27=int(len(neg_canon_v27)),
        n_neg_above_q985_v27=n_above_q985,
        per_stratum_mined_nat_v27=per_stratum_nat_v27,
        per_cell_mined_w55_v27=per_cell_w55_v27,
        per_cell_mined_w6_v27=per_cell_w6_v27,
        n_extra_partb_v27=int(len(pb_extra_v27)),
        thr_oob_q75=thr_q75,
        thr_oob_q985=thr_q985,
        thr_oob_q99=thr_q99,
        thr_oob_q997=thr_q997,
        n_matched_family_nat_v27=int(n_matched_family_nat_v27),
        n_matched_family_pairs_v27=int(n_matched_family_pairs_v27),
        n_dropped_colliding_syn_v27=int(n_dropped_colliding_syn_v27),
        n_dropped_oob_nat_paired_syn_v27=int(n_dropped_oob_nat_paired_syn_v27),
        n_dropped_unpaired_syn_v27=int(n_dropped_unpaired_syn_v27),
        n_aux_blocked_eval_parents_v27=int(n_aux_blocked_eval_parents_v27),
        v27_pn_pairs=v27_pn_pairs,
        v27_pn_pair_neg_weights=v27_pn_pair_neg_weights,
    )


# =============================================================================
# 3. Smooth `cb_pAUC@2%`-Primary OOB Validation Metrics & Stage-B v2.7 LoRA Trainer
# =============================================================================

def _weighted_quantile_v27(vals: np.ndarray, q: float, weights: Optional[np.ndarray] = None) -> float:
    """Exact weighted quantile on sorted CDF (falls back to `np.quantile` when weights is None)."""
    v = np.asarray(vals, dtype=np.float64)
    if v.size == 0:
        return float("nan")
    if weights is None:
        return float(np.quantile(v, q))
    w = np.asarray(weights, dtype=np.float64)
    w_tot = float(np.sum(w))
    if w_tot <= 0.0:
        return float(np.quantile(v, q))
    order = np.argsort(v, kind="mergesort")
    v_s = v[order]
    cdf = np.cumsum(w[order]) / w_tot
    return float(np.interp(float(q), cdf, v_s))


def compute_oob_val_metrics_v27(
    s_nat: np.ndarray,
    s_syn: np.ndarray,
    syn_cell_ids: Optional[np.ndarray] = None,
    nat_stratum_ids: Optional[np.ndarray] = None,
    syn_is_hard: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute leak-free smooth `cb_pAUC@2%`-primary OOB validation metrics.

    Eliminates v2.6's noisy single-rank `q99` dominance by making cell-balanced `pAUC@2%`
    (integrating smoothly over `[0%, 2%]` FPR across active cells) the primary checkpoint & WiSE-FT
    selection objective, with guardrails against logit runaway and single-stratum right-tail blowup.
    When `nat_stratum_ids` provides >=2 valid strata, natural weights are stratum-balanced (`1 / n_strata`
    per stratum) so DarkMatter-heavy OOB shards do not skew checkpoint selection away from `cb_pauc2_bal`.
    """
    if len(s_nat) == 0 or len(s_syn) == 0:
        return {
            "oob_nat_q50": float("nan"),
            "oob_nat_q985": float("nan"),
            "oob_nat_q99": float("nan"),
            "oob_nat_q99_unw": float("nan"),
            "oob_worst_stratum_q99": float("nan"),
            "oob_tpr1": 0.0,
            "oob_tpr2": 0.0,
            "oob_pooled_tpr1": 0.0,
            "oob_pauc2": 0.5,
            "oob_cb_pauc2": 0.5,
            "oob_cb_pauc2_unw": 0.5,
            "oob_hard_cb_pauc2": float("nan"),
            "oob_auroc": 0.5,
            "oob_score": 0.0,
        }

    # Build equal-stratum natural weights when >=2 valid strata are present
    nat_w_bal: Optional[np.ndarray] = None
    if nat_stratum_ids is not None and len(nat_stratum_ids) == len(s_nat):
        st_arr = np.asarray(nat_stratum_ids, dtype=np.int64)
        valid_sids = [int(sid) for sid in np.unique(st_arr) if int(sid) >= 0 and int(np.sum(st_arr == sid)) > 0]
        if len(valid_sids) >= 2:
            nat_w_bal = np.zeros(len(s_nat), dtype=np.float64)
            per_st = 1.0 / float(len(valid_sids))
            for sid in valid_sids:
                m_s = st_arr == sid
                nat_w_bal[m_s] = per_st / float(np.sum(m_s))
            unassigned = st_arr < 0
            if np.any(unassigned):
                nat_w_bal[unassigned] = 1.0 / float(len(s_nat))
                nat_w_bal /= float(np.sum(nat_w_bal))

    q50 = _weighted_quantile_v27(s_nat, 0.50, nat_w_bal)
    q98 = _weighted_quantile_v27(s_nat, 0.98, nat_w_bal)
    q985 = _weighted_quantile_v27(s_nat, 0.985, nat_w_bal)
    q99 = _weighted_quantile_v27(s_nat, 0.99, nat_w_bal)
    q99_unw = float(np.quantile(s_nat, 0.99))
    pooled_tpr1 = float(np.mean(s_syn > q99))
    pooled_tpr2 = float(np.mean(s_syn > q98))

    worst_st_q99 = q99
    if nat_stratum_ids is not None and len(nat_stratum_ids) == len(s_nat):
        st_q99s = []
        for sid in np.unique(nat_stratum_ids):
            if int(sid) < 0:
                continue
            sub = s_nat[nat_stratum_ids == sid]
            if len(sub) >= 25:
                st_q99s.append(float(np.quantile(sub, 0.99)))
        if st_q99s:
            worst_st_q99 = float(max(st_q99s))

    y_all = np.r_[np.ones(len(s_syn), dtype=np.int32), np.zeros(len(s_nat), dtype=np.int32)]
    s_all = np.r_[s_syn, s_nat]
    w_all = (
        np.r_[np.full(len(s_syn), 1.0 / float(len(s_syn)), dtype=np.float64), nat_w_bal]
        if nat_w_bal is not None
        else None
    )
    try:
        auroc = float(roc_auc_score(y_all, s_all, sample_weight=w_all))
        pooled_pauc2 = float(roc_auc_score(y_all, s_all, max_fpr=0.02, sample_weight=w_all))
    except ValueError:
        auroc, pooled_pauc2 = 0.5, 0.5

    cb_tpr1 = pooled_tpr1
    cb_tpr2 = pooled_tpr2
    cb_pauc2 = pooled_pauc2
    cb_pauc2_unw = pooled_pauc2
    hard_cb_pauc2 = float("nan")

    if syn_cell_ids is not None and len(syn_cell_ids) == len(s_syn):
        uniq_c = np.unique(syn_cell_ids)
        # Skip ultra-tiny slices (<5) if >=2 decent cells exist
        good_c = [c for c in uniq_c if int(np.sum(syn_cell_ids == c)) >= 5]
        use_c = good_c if len(good_c) >= 2 else list(uniq_c)
        if len(use_c) >= 1:
            t1_list, t2_list, pa_list, pa_unw_list = [], [], [], []
            for c in use_c:
                sc = s_syn[syn_cell_ids == c]
                t1_list.append(float(np.mean(sc > q99)))
                t2_list.append(float(np.mean(sc > q98)))
                yc = np.r_[np.ones(len(sc), dtype=np.int32), np.zeros(len(s_nat), dtype=np.int32)]
                scc = np.r_[sc, s_nat]
                wc = (
                    np.r_[np.full(len(sc), 1.0 / float(len(sc)), dtype=np.float64), nat_w_bal]
                    if nat_w_bal is not None
                    else None
                )
                try:
                    pa_list.append(float(roc_auc_score(yc, scc, max_fpr=0.02, sample_weight=wc)))
                    pa_unw_list.append(float(roc_auc_score(yc, scc, max_fpr=0.02)))
                except ValueError:
                    pa_list.append(0.5)
                    pa_unw_list.append(0.5)
            cb_tpr1 = float(np.mean(t1_list))
            cb_tpr2 = float(np.mean(t2_list))
            cb_pauc2 = float(np.mean(pa_list))
            cb_pauc2_unw = float(np.mean(pa_unw_list))

        if syn_is_hard is not None and len(syn_is_hard) == len(s_syn) and bool(np.any(syn_is_hard)):
            hard_pa = []
            for c in np.unique(syn_cell_ids[syn_is_hard]):
                sc = s_syn[(syn_cell_ids == c) & syn_is_hard]
                if len(sc) < 3:
                    continue
                yc = np.r_[np.ones(len(sc), dtype=np.int32), np.zeros(len(s_nat), dtype=np.int32)]
                scc = np.r_[sc, s_nat]
                wc = (
                    np.r_[np.full(len(sc), 1.0 / float(len(sc)), dtype=np.float64), nat_w_bal]
                    if nat_w_bal is not None
                    else None
                )
                try:
                    hard_pa.append(float(roc_auc_score(yc, scc, max_fpr=0.02, sample_weight=wc)))
                except ValueError:
                    hard_pa.append(0.5)
            if hard_pa:
                hard_cb_pauc2 = float(np.mean(hard_pa))

    runaway_pen = 1.0 if (not math.isfinite(q99) or abs(q99) > 15.0) else 0.0
    skew_pen = 0.03 * max(0.0, (worst_st_q99 - q99) - 1.5) if (math.isfinite(worst_st_q99) and math.isfinite(q99)) else 0.0
    pauc_blend = (0.65 * cb_pauc2 + 0.35 * hard_cb_pauc2) if math.isfinite(hard_cb_pauc2) else cb_pauc2
    sel_score = pauc_blend + 0.15 * cb_tpr1 + 0.05 * cb_tpr2 - runaway_pen - skew_pen

    return {
        "oob_nat_q50": q50,
        "oob_nat_q985": q985,
        "oob_nat_q99": q99,
        "oob_nat_q99_unw": q99_unw,
        "oob_worst_stratum_q99": worst_st_q99,
        "oob_tpr1": cb_tpr1,
        "oob_tpr2": cb_tpr2,
        "oob_pooled_tpr1": pooled_tpr1,
        "oob_pauc2": pooled_pauc2,
        "oob_cb_pauc2": cb_pauc2,
        "oob_cb_pauc2_unw": cb_pauc2_unw,
        "oob_hard_cb_pauc2": hard_cb_pauc2,
        "oob_auroc": auroc,
        "oob_score": float(sel_score),
    }


@torch.no_grad()
def predict_esm2_lora_v27(
    lora_det: hd27.ESM2LoRADetectorV27,
    view_specs: Sequence[Tuple[str, str, int]],
    eval_view_indices: np.ndarray,
    device: str = "cuda",
    batch_size: int = 80,
) -> np.ndarray:
    lora_det.set_mode_train(False)
    N = len(eval_view_indices)
    if N == 0:
        return np.empty(0, dtype=np.float32)
    out = np.zeros(N, dtype=np.float32)
    order = np.argsort([len(view_specs[int(eval_view_indices[i])][0]) for i in range(N)])[::-1]
    bc = lora_det.alphabet.get_batch_converter()

    for st in range(0, N, batch_size):
        ord_sel = order[st : st + batch_size]
        b_specs = [view_specs[int(eval_view_indices[i])] for i in ord_sel]
        s_seq = lora_det.forward_batch_specs(b_specs, bc, device)
        out[ord_sel] = s_seq.float().cpu().numpy()
    return out


@dataclass
class V27EpochSnapshot:
    epoch_1idx: int
    train_loss: float
    train_tau_obs: float
    eff_syn_tau: float
    eff_nat_tau: float
    b_attn_norm: float
    b_ffn_norm: float
    proj_adapter_norm: float
    oob_metrics: Dict[str, float]
    stage_b_state: Dict[str, Any]


@dataclass
class V27LoRATrainResult:
    detector: hd27.ESM2LoRADetectorV27
    best_epoch_1idx: int
    epoch_snapshots: List[V27EpochSnapshot]
    live_init_oob_metrics: Optional[Dict[str, float]] = None


def train_esm2_lora_v27(
    esm_model: nn.Module,
    alphabet: Any,
    prep: hd27.V27CleanTokenPreprocessor,
    init_head_sd: Dict[str, torch.Tensor],
    init_tau_nat: float,
    view_specs: Sequence[Tuple[str, str, int]],
    train_view_indices: np.ndarray,
    labels: np.ndarray,
    sample_weights: Optional[np.ndarray] = None,
    stratum_ids: Optional[np.ndarray] = None,
    train_half_ids: Optional[np.ndarray] = None,
    train_pair_edges: Optional[np.ndarray] = None,
    train_pair_neg_weights: Optional[np.ndarray] = None,
    paired_co_batch: bool = False,
    paired_loss_weight: float = 0.0,
    paired_margin: float = 2.5,
    paired_beta: float = 1.5,
    oob_val_nat_idx: Optional[np.ndarray] = None,
    oob_val_nat_strata: Optional[np.ndarray] = None,
    oob_val_syn_idx: Optional[np.ndarray] = None,
    oob_val_syn_cell_ids: Optional[np.ndarray] = None,
    oob_val_syn_is_hard: Optional[np.ndarray] = None,
    init_oob_nat_logits: Optional[np.ndarray] = None,
    stage_b_tau_mode: str = "oob_anchor",
    freeze_head: bool = False,
    lora_start_1idx: int = 16,
    lora_end_1idx: int = 32,
    lora_r: int = 32,
    lora_alpha: float = 32.0,
    attn_dropout: float = 0.10,
    ffn_dropout: float = 0.15,
    target_projs: Sequence[str] = ALL_V27_PROJS,
    train_proj_adapters: bool = True,
    epochs: int = 3,
    micro_batch_size: int = 32,
    effective_batch_size: int = 256,
    eval_batch_size: int = 80,
    attn_lora_lr: float = 1.2e-4,
    ffn_lora_lr: float = 6.0e-5,
    proj_adapter_lr: float = 3.0e-4,
    head_lr: float = 2.0e-5,
    attn_lora_wd: float = 0.05,
    ffn_lora_wd: float = 0.12,
    proj_adapter_wd: float = 0.08,
    head_wd: float = 0.03,
    early_cutoff_1idx: int = 15,
    early_lr_mult: float = 0.50,
    tail_weight: float = 0.60,
    label_smooth: float = 0.02,
    nat_quantile: float = 0.985,
    syn_margin: float = 0.80,
    nat_buf: float = 0.60,
    nat_tail_mult: float = 3.5,
    ckpt_every_n: int = 2,
    device: str = "cuda",
    seed: int = SEED,
    log_prefix: str = "",
) -> V27LoRATrainResult:
    """Train `ESM2LoRADetectorV27` with OOB-anchored `StratumNatQuantileTracker` (zero `tau_nat` collapse),
    clean `152d` vector head, `LowRankProjAdapter`, and leak-free `cb_pAUC@2%` per-epoch snapshots.
    """
    torch.manual_seed(seed)
    if str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    rng = np.random.RandomState(seed)

    is_crossfit_head = hd27.CrossFitEnsembleHead.is_crossfit_state_dict(init_head_sd)
    if is_crossfit_head:
        head_copy: nn.Module = hd27.CrossFitEnsembleHead.from_state_dict(
            {k: v.to(device).clone() for k, v in init_head_sd.items()},
            d_in=prep.d_tok,
            d_model=128,
            n_heads=4,
            conv_kernel=5,
            dropout=0.25,
        ).to(device)
        freeze_head = True
    else:
        head_copy = hd27.V27CleanPerTokenDetector(
            d_in=prep.d_tok,
            d_model=128,
            n_heads=4,
            conv_kernel=5,
            dropout=0.25,
        ).to(device)
        head_copy.load_state_dict({k: v.to(device).clone() for k, v in init_head_sd.items()}, strict=True)
    if freeze_head:
        for p in head_copy.parameters():
            p.requires_grad_(False)

    lora_det = hd27.ESM2LoRADetectorV27(
        esm_model=esm_model,
        alphabet=alphabet,
        prep=prep,
        head=head_copy,
        lora_start_1idx=lora_start_1idx,
        lora_end_1idx=lora_end_1idx,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        attn_dropout=attn_dropout,
        ffn_dropout=ffn_dropout,
        target_projs=target_projs,
        train_proj_adapters=train_proj_adapters,
        freeze_head_completely=freeze_head,
        ckpt_every_n=ckpt_every_n,
    ).to(device)

    param_groups = lora_det.build_layerwise_lora_param_groups(
        attn_lr=attn_lora_lr,
        ffn_lr=ffn_lora_lr,
        attn_wd=attn_lora_wd,
        ffn_wd=ffn_lora_wd,
        early_cutoff_1idx=early_cutoff_1idx,
        early_lr_mult=early_lr_mult,
    )
    adapter_params = lora_det.prep.adapter_parameters() if train_proj_adapters else []
    if adapter_params:
        param_groups.append({"params": adapter_params, "lr": proj_adapter_lr, "weight_decay": proj_adapter_wd})
    head_params = [p for p in lora_det.head.parameters() if p.requires_grad]
    if head_params:
        param_groups.append({"params": head_params, "lr": head_lr, "weight_decay": head_wd})

    all_trainable = [p for g in param_groups for p in g["params"]]
    assert len(all_trainable) > 0, "No trainable parameters in ESM2LoRADetectorV27!"
    opt = torch.optim.AdamW(param_groups)

    N = len(train_view_indices)
    y_arr = np.asarray(labels, dtype=np.float32)
    w_arr = np.asarray(sample_weights, dtype=np.float32) if sample_weights is not None else None
    st_arr = np.asarray(stratum_ids, dtype=np.int64) if stratum_ids is not None else None
    half_arr = np.asarray(train_half_ids, dtype=np.int64) if train_half_ids is not None else None
    use_paired = bool(paired_co_batch) and (train_pair_edges is not None) and (len(train_pair_edges) > 0)
    if use_paired:
        assert train_pair_edges is not None
        p_r0, _, _, _, u_r0, _ = hd27._prepare_paired_units(N, train_pair_edges, train_pair_neg_weights, w_arr)
        n_eff_ep = max(1, 2 * len(p_r0) + len(u_r0))
    else:
        n_eff_ep = N

    grad_accum = max(1, (effective_batch_size + micro_batch_size - 1) // micro_batch_size)
    micro_steps_per_ep = max(1, (n_eff_ep + micro_batch_size - 1) // micro_batch_size)
    opt_steps_per_ep = max(1, (micro_steps_per_ep + grad_accum - 1) // grad_accum)
    total_opt_steps = max(2, epochs * opt_steps_per_ep)
    warmup_steps = max(1, int(round(0.14 * total_opt_steps)))

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return 0.12 + 0.88 * float(step_idx + 1) / float(warmup_steps)
        prog = float(step_idx - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    batch_converter = alphabet.get_batch_converter()

    freeze_tau = stage_b_tau_mode in ("oob_anchor", "frozen")
    tracker = hd27.StratumNatQuantileTracker(
        maxlen_per_stratum=1024,
        quantile=nat_quantile,
        init_tau=float(init_tau_nat),
        tau_floor=float(init_tau_nat) if stage_b_tau_mode == "oob_anchor" else None,
        nat_tau_floor=float(init_tau_nat) if stage_b_tau_mode == "oob_anchor" else None,
        freeze_train_updates=freeze_tau,
    )

    has_oob_val = (
        oob_val_nat_idx is not None
        and oob_val_syn_idx is not None
        and len(oob_val_nat_idx) > 0
        and len(oob_val_syn_idx) > 0
    )
    oob_cat_idx = (
        np.concatenate([oob_val_syn_idx, oob_val_nat_idx])
        if has_oob_val and oob_val_syn_idx is not None and oob_val_nat_idx is not None
        else np.empty(0, dtype=np.int64)
    )
    n_oob_syn = len(oob_val_syn_idx) if (has_oob_val and oob_val_syn_idx is not None) else 0

    # Anchor tracker & alpha=0.0 WiSE baseline BEFORE Epoch 1 on live frozen ESM-2 OOB logits!
    live_init_oob_m: Optional[Dict[str, float]] = None
    if has_oob_val and len(oob_cat_idx) > 0:
        s_oob_init_all = predict_esm2_lora_v27(lora_det, view_specs, oob_cat_idx, device=device, batch_size=eval_batch_size)
        s_oob_s0 = s_oob_init_all[:n_oob_syn]
        s_oob_n0 = s_oob_init_all[n_oob_syn:]
        live_init_oob_m = compute_oob_val_metrics_v27(
            s_oob_n0, s_oob_s0, oob_val_syn_cell_ids, oob_val_nat_strata, oob_val_syn_is_hard
        )
        if stage_b_tau_mode in ("oob_anchor", "frozen"):
            tracker.update_from_oob_nat(s_oob_n0, oob_val_nat_strata, lock_nat_anchor=True)
            if stage_b_tau_mode == "frozen" and tracker.nat_anchor is not None:
                # Lock BOTH tau_syn == tau_nat == exact live init OOB q98.5 (zero upward ratchet!)
                tracker.tau_floor = float(tracker.nat_anchor)
                tracker.nat_tau_floor = float(tracker.nat_anchor)
    elif stage_b_tau_mode in ("oob_anchor", "frozen"):
        if init_oob_nat_logits is not None and len(init_oob_nat_logits) > 0:
            tracker.update_from_oob_nat(init_oob_nat_logits, oob_val_nat_strata, lock_nat_anchor=True)
        elif oob_val_nat_idx is not None and len(oob_val_nat_idx) > 0:
            s_oob_n0 = predict_esm2_lora_v27(lora_det, view_specs, oob_val_nat_idx, device=device, batch_size=eval_batch_size)
            tracker.update_from_oob_nat(s_oob_n0, oob_val_nat_strata, lock_nat_anchor=True)
        if stage_b_tau_mode == "frozen" and tracker.nat_anchor is not None:
            tracker.tau_floor = float(tracker.nat_anchor)
            tracker.nat_tau_floor = float(tracker.nat_anchor)

    mega_size = micro_batch_size * 8
    esm_lens = np.array([len(view_specs[int(vi)][0]) for vi in train_view_indices], dtype=np.int32)
    dev_t = torch.device(device)

    snapshots: List[V27EpochSnapshot] = []
    best_ep_1idx = epochs
    best_oob_score = -1e9

    for ep in range(epochs):
        t_ep = time.time()
        lora_det.set_mode_train(True)
        if use_paired:
            assert train_pair_edges is not None
            mb_schedule: List[Tuple[np.ndarray, Optional[np.ndarray], int, Optional[np.ndarray]]] = [
                (sel_b, bw_b, m_b, wp_b)
                for sel_b, bw_b, m_b, wp_b in hd27.build_paired_length_bucketed_microbatches(
                    n_samples=N,
                    pair_edges=train_pair_edges,
                    pair_neg_weights=train_pair_neg_weights,
                    sample_weights=w_arr,
                    seq_lens=esm_lens,
                    micro_batch_size=micro_batch_size,
                    rng=rng,
                    mega_mult=8,
                )
            ]
        else:
            perm_raw = rng.permutation(N)
            mb_schedule = []
            for m_st in range(0, N, mega_size):
                ch = perm_raw[m_st : m_st + mega_size]
                ch_sorted = ch[np.argsort(esm_lens[ch])[::-1]]
                mb_blocks = [ch_sorted[k : k + micro_batch_size] for k in range(0, len(ch_sorted), micro_batch_size)]
                rng.shuffle(mb_blocks)
                for blk in mb_blocks:
                    mb_schedule.append((blk, w_arr[blk] if w_arr is not None else None, 0, None))

        opt.zero_grad(set_to_none=True)
        ep_loss_sum = 0.0
        n_mb = len(mb_schedule)
        for mb_i, (sel, bw_np, n_pairs_b, wp_np) in enumerate(mb_schedule):
            b_specs = [view_specs[int(train_view_indices[j])] for j in sel]
            b_half = torch.from_numpy(half_arr[sel]).to(device=dev_t, dtype=torch.long) if half_arr is not None else None
            s_seq = lora_det.forward_batch_specs(b_specs, batch_converter, device, half_ids=b_half)
            by = torch.from_numpy(y_arr[sel]).to(device=dev_t, dtype=torch.float32)
            bw = torch.from_numpy(bw_np).to(device=dev_t, dtype=torch.float32) if bw_np is not None else None
            bst = torch.from_numpy(st_arr[sel]).to(device=dev_t, dtype=torch.long) if st_arr is not None else None

            tracker.record_microbatch_detached(s_seq, by, bst)
            tau_nat_b = tracker.nat_tau_tensor(bst, dev_t)
            loss = hd27.compute_v27_tail_loss(
                s_seq,
                by,
                tau_syn_base=tracker.effective_syn_tau(),
                tau_nat_base=tau_nat_b,
                sample_weights=bw,
                label_smooth=label_smooth,
                tail_weight=tail_weight,
                syn_margin=syn_margin,
                nat_buf=nat_buf,
                nat_tail_mult=nat_tail_mult,
            )
            if use_paired and float(paired_loss_weight) > 0.0 and n_pairs_b > 0:
                wp_t = torch.from_numpy(wp_np).to(device=dev_t, dtype=torch.float32) if wp_np is not None else None
                loss_pair = hd27.compute_v27_paired_margin_loss(
                    s_seq[:n_pairs_b],
                    s_seq[n_pairs_b : 2 * n_pairs_b],
                    pair_weights=wp_t,
                    paired_margin=paired_margin,
                    paired_beta=paired_beta,
                )
                loss = loss + float(paired_loss_weight) * loss_pair
            ep_loss_sum += float(loss.detach().item())
            is_step_end = ((mb_i + 1) % grad_accum == 0) or (mb_i + 1 == n_mb)
            win_start = (mb_i // grad_accum) * grad_accum
            denom_acc = min(grad_accum, n_mb - win_start)
            (loss / float(denom_acc)).backward()

            if is_step_end:
                nn.utils.clip_grad_norm_(all_trainable, 1.5)
                opt.step()
                sched.step()
                tracker.step_update()
                opt.zero_grad(set_to_none=True)

        ep_loss = ep_loss_sum / max(1, n_mb)
        tr_tau_obs = float(tracker.train_tau_obs)
        eff_syn_tau = float(tracker.effective_syn_tau())
        eff_nat_tau = float(tracker.effective_nat_tau())
        b_attn = float(sum(m.lora_B.detach().norm().item() for m in lora_det.attn_lora_modules))
        b_ffn = float(sum(m.lora_B.detach().norm().item() for m in lora_det.ffn_lora_modules))
        p_adp = float(
            sum(
                m.proj_B.detach().norm().item()
                for m in (lora_det.prep.adapter24, lora_det.prep.adapter33, lora_det.prep.adapter12)
                if m is not None
            )
        )

        lora_det.set_mode_train(False)
        if has_oob_val:
            s_oob_all = predict_esm2_lora_v27(lora_det, view_specs, oob_cat_idx, device=device, batch_size=eval_batch_size)
            s_oob_syn = s_oob_all[:n_oob_syn]
            s_oob_nat = s_oob_all[n_oob_syn:]
            oob_m = compute_oob_val_metrics_v27(
                s_oob_nat, s_oob_syn, oob_val_syn_cell_ids, oob_val_nat_strata, oob_val_syn_is_hard
            )
            if stage_b_tau_mode == "oob_anchor":
                # Raise `tau_syn` floor if held-out OOB q98.5 drifted up, while keeping `tau_nat` anchor locked!
                tracker.update_from_oob_nat(s_oob_nat, oob_val_nat_strata, lock_nat_anchor=True)
        else:
            oob_m = compute_oob_val_metrics_v27(np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32))

        ep_1idx = ep + 1
        snap = V27EpochSnapshot(
            epoch_1idx=ep_1idx,
            train_loss=ep_loss,
            train_tau_obs=tr_tau_obs,
            eff_syn_tau=eff_syn_tau,
            eff_nat_tau=eff_nat_tau,
            b_attn_norm=b_attn,
            b_ffn_norm=b_ffn,
            proj_adapter_norm=p_adp,
            oob_metrics=oob_m,
            stage_b_state=lora_det.extract_stage_b_state_dict(),
        )
        snapshots.append(snap)
        if not has_oob_val or oob_m["oob_score"] >= best_oob_score:
            best_oob_score = oob_m["oob_score"]
            best_ep_1idx = ep_1idx

        if log_prefix:
            oob_str = (
                f"oob_q99={oob_m['oob_nat_q99']:+.2f} cb_pauc2={oob_m['oob_cb_pauc2']:.4f} "
                f"oob@1%={oob_m['oob_tpr1']*100:5.2f}% score={oob_m['oob_score']:.4f}"
                if has_oob_val
                else "oob=n/a"
            )
            star = "*" if ep_1idx == best_ep_1idx else " "
            print(
                f"    {log_prefix} ep {ep_1idx}/{epochs}{star} | loss={ep_loss:.4f} "
                f"| tau(syn={eff_syn_tau:+.2f},nat={eff_nat_tau:+.2f},tr={tr_tau_obs:+.2f}) "
                f"| {oob_str} | ||B_a||={b_attn:.2f} ||B_f||={b_ffn:.2f} ||P_b||={p_adp:.2f} | {time.time() - t_ep:.1f}s",
                flush=True,
            )

    lora_det.set_mode_train(False)
    return V27LoRATrainResult(
        detector=lora_det,
        best_epoch_1idx=best_ep_1idx,
        epoch_snapshots=snapshots,
        live_init_oob_metrics=live_init_oob_m,
    )


# =============================================================================
# 4. Checkpoint Serialization & Sliding-Window `--predict-fasta` Inference
# =============================================================================

def save_v27_checkpoint(
    out_path: Path,
    variant: str,
    prep_sd: Dict[str, torch.Tensor],
    head_sd: Optional[Dict[str, torch.Tensor]],
    thresholds: Dict[str, float],
    metadata: Dict[str, Any],
    head_state_dicts: Optional[List[Dict[str, torch.Tensor]]] = None,
    lora_state_dict: Optional[Dict[str, torch.Tensor]] = None,
    lora_config: Optional[Dict[str, Any]] = None,
    wise_scale_mult: float = 1.0,
    adapter_r: int = 16,
    ensemble_components: Optional[Dict[str, Any]] = None,
) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_pcs_l12 = int(prep_sd["W12_scaled"].size(1)) if "W12_scaled" in prep_sd else 0
    legacy_scalar_mode = hd27.infer_legacy_scalar_mode_from_prep_sd(prep_sd)
    include_legacy_scalars = legacy_scalar_mode == "all6"
    d_tok_ckpt = int(prep_sd["mu_f_tok"].size(1)) if "mu_f_tok" in prep_sd else D_TOK_V27
    payload: Dict[str, Any] = {
        "format_version": "v2.7",
        "variant": variant,
        "esm_model_name": "esm2_t33_650M_UR50D",
        "max_len": base.MAX_LEN,
        "trim_n": base.TRIM_N,
        "trim_c": base.TRIM_C,
        "trim_mode": "pre_esm",
        "strip_tags": True,
        "rope_buf_n": ROPE_BUF_N,
        "rope_buf_c": ROPE_BUF_C,
        "d_tok": d_tok_ckpt,
        "n_pcs_l12": n_pcs_l12,
        "include_legacy_scalars": include_legacy_scalars,
        "legacy_scalar_mode": legacy_scalar_mode,
        "d_global": 0,
        "d_model": 128,
        "n_heads": 4,
        "adapter_r": int(adapter_r),
        "preprocessor_state_dict": {k: v.detach().cpu().clone() for k, v in prep_sd.items()},
        "head_state_dict": ({k: v.detach().cpu().clone() for k, v in head_sd.items()} if head_sd is not None else None),
        "head_state_dicts": (
            [{k: v.detach().cpu().clone() for k, v in sd.items()} for sd in head_state_dicts]
            if head_state_dicts is not None
            else None
        ),
        "lora_config": lora_config,
        "lora_state_dict": lora_state_dict,
        "wise_scale_mult": float(wise_scale_mult),
        "ensemble_components": ensemble_components,
        "thresholds": dict(thresholds),
        "metadata": dict(metadata),
    }
    torch.save(payload, out_path)
    print(f"[saved] v2.7 checkpoint ({variant}, d_tok={d_tok_ckpt}) -> {out_path}", flush=True)


def _score_flat_specs_single_v27(
    esm_m: nn.Module,
    alphabet: Any,
    prep_sd: Dict[str, torch.Tensor],
    head_sds: Sequence[Dict[str, torch.Tensor]],
    adapter_r: int,
    lora_cfg: Optional[Dict[str, Any]],
    lora_sd: Optional[Dict[str, torch.Tensor]],
    wise_scale_mult: float,
    flat_specs: Sequence[Tuple[str, str, int]],
    device: str,
    batch_size: int,
) -> np.ndarray:
    n_pcs_l12 = int(prep_sd["W12_scaled"].size(1)) if "W12_scaled" in prep_sd else 0
    legacy_scalar_mode = hd27.infer_legacy_scalar_mode_from_prep_sd(prep_sd)
    prep = hd27.V27CleanTokenPreprocessor(
        n_pcs=64,
        n_pcs_l12=n_pcs_l12,
        d_emb=D_EMB,
        adapter_r=adapter_r,
        legacy_scalar_mode=legacy_scalar_mode,
    ).to(device)
    prep.load_state_dict({k: v.to(device) for k, v in prep_sd.items()}, strict=True)
    prep.eval()

    heads: List[nn.Module] = []
    for hsd in head_sds:
        if hd27.CrossFitEnsembleHead.is_crossfit_state_dict(hsd):
            h: nn.Module = hd27.CrossFitEnsembleHead.from_state_dict(
                {k: v.to(device) for k, v in hsd.items()},
                d_in=prep.d_tok, d_model=128, n_heads=4, conv_kernel=5, dropout=0.25,
            ).to(device)
        else:
            has_pre_bn = "pre_bn_norm.weight" in hsd
            h = hd27.V27CleanPerTokenDetector(
                d_in=prep.d_tok, d_model=128, n_heads=4, conv_kernel=5, dropout=0.25, use_pre_bn_norm=has_pre_bn
            ).to(device)
            h.load_state_dict({k: v.to(device) for k, v in hsd.items()}, strict=True)
        h.eval()
        heads.append(h)

    if lora_sd is not None and lora_cfg is not None:
        det = hd27.ESM2LoRADetectorV27(
            esm_model=esm_m,
            alphabet=alphabet,
            prep=prep,
            head=heads[0],
            lora_start_1idx=int(lora_cfg["start_layer_1idx"]),
            lora_end_1idx=int(lora_cfg["end_layer_1idx"]),
            lora_r=int(lora_cfg["r"]),
            lora_alpha=float(lora_cfg["alpha"]),
            attn_dropout=float(lora_cfg.get("attn_dropout", 0.10)),
            ffn_dropout=float(lora_cfg.get("ffn_dropout", 0.15)),
            target_projs=tuple(lora_cfg["target_projs"]),
            train_proj_adapters=False,
            freeze_head_completely=True,
        ).to(device)
        det.load_stage_b_state_dict(
            {"lora_state_dict": lora_sd, "prep_state_dict": prep_sd, "head_state_dict": head_sds[0]},
            scale_mult=wise_scale_mult,
        )
        return predict_esm2_lora_v27(det, flat_specs, np.arange(len(flat_specs), dtype=np.int64), device=device, batch_size=batch_size)

    # Frozen ESM-2 path (supports K-seed Stage-A head ensemble & both 152d/186d in a single backbone pass!)
    prep.set_adapter_scale_mult(0.0)
    esm_m.eval()
    n_layers = len(esm_m.layers)
    l12_0idx = min(n_layers - 1, max(0, (n_layers * 12) // 33 - 1))
    l24_0idx = min(n_layers - 1, max(0, (n_layers * 24) // 33 - 1))
    aa_tok_ids = torch.tensor([alphabet.get_idx(aa) for aa in CANONICAL_AA_STR], dtype=torch.long, device=device)
    bc = alphabet.get_batch_converter()
    N = len(flat_specs)
    out = np.zeros(N, dtype=np.float32)
    order = np.argsort([len(sp[0]) for sp in flat_specs])[::-1]
    amp_enabled = bool(str(device).startswith("cuda") and torch.cuda.is_bf16_supported())

    with torch.no_grad():
        for st in range(0, N, batch_size):
            ord_sel = order[st : st + batch_size]
            b_specs = [flat_specs[int(i)] for i in ord_sel]
            _, _, b_toks = bc([(f"x_{i}", sp[0]) for i, sp in enumerate(b_specs)])
            b_toks = b_toks.to(device, non_blocking=True)
            padding_mask = b_toks.eq(esm_m.padding_idx)
            attn_pad_mask = padding_mask if bool(padding_mask.any().item()) else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                x = esm_m.embed_scale * esm_m.embed_tokens(b_toks)
                if esm_m.token_dropout:
                    x = x.masked_fill((b_toks == esm_m.mask_idx).unsqueeze(-1), 0.0)
                    mask_ratio_train = 0.15 * 0.8
                    src_lengths = (~padding_mask).sum(-1).clamp(min=1)
                    mask_ratio_obs = (b_toks == esm_m.mask_idx).sum(-1).to(x.dtype) / src_lengths
                    x = x * ((1.0 - mask_ratio_train) / (1.0 - mask_ratio_obs)[:, None, None]).to(x.dtype)
                if attn_pad_mask is not None:
                    x = x * (1 - padding_mask.unsqueeze(-1).type_as(x))
                x = x.transpose(0, 1)
                r12_tbe = None
                r24_tbe = None
                for li, layer_mod in enumerate(esm_m.layers):
                    x, _ = layer_mod(x, self_attn_padding_mask=attn_pad_mask, need_head_weights=False)
                    if prep.use_l12 and li == l12_0idx:
                        r12_tbe = x
                    if li == l24_0idx:
                        r24_tbe = x
                assert r24_tbe is not None
                r24_full = r24_tbe.transpose(0, 1)
                r12_full = r12_tbe.transpose(0, 1) if r12_tbe is not None else None
                x_ln = esm_m.emb_layer_norm_after(x).transpose(0, 1)
                logits_aa = esm_m.lm_head(x_ln).index_select(-1, aa_tok_ids)
            lp20_full = torch.log_softmax(logits_aa.float(), dim=-1)
            r24_f = r24_full.float()
            r33_f = x_ln.float()
            r12_f = r12_full.float() if r12_full is not None else None
            L_max = max(1, max(len(sp[1]) for sp in b_specs))
            T_tot = r33_f.size(1)
            B = len(b_specs)
            g_idx = torch.zeros((B, L_max), dtype=torch.long)
            aa_mat = torch.zeros((B, L_max), dtype=torch.long)
            m_mat = torch.zeros((B, L_max), dtype=torch.bool)
            for i, (_s_esm, s_int, tok_off) in enumerate(b_specs):
                L_i = len(s_int)
                if L_i > 0:
                    g_idx[i, :L_i] = torch.arange(tok_off, tok_off + L_i, dtype=torch.long).clamp(max=T_tot - 1)
                    aa_mat[i, :L_i] = torch.tensor([base.AA_TO_ID[ch] for ch in s_int], dtype=torch.long)
                    m_mat[i, :L_i] = True
            g_dev = g_idx.to(device)
            aa_dev = aa_mat.to(device)
            m_dev = m_mat.to(device)
            t24_t = torch.gather(r24_f, 1, g_dev.unsqueeze(-1).expand(-1, -1, r24_f.size(-1)))
            t33_t = torch.gather(r33_f, 1, g_dev.unsqueeze(-1).expand(-1, -1, r33_f.size(-1)))
            lp20_t = torch.gather(lp20_full, 1, g_dev.unsqueeze(-1).expand(-1, -1, 20))
            t12_t = torch.gather(r12_f, 1, g_dev.unsqueeze(-1).expand(-1, -1, r12_f.size(-1))) if r12_f is not None else None
            x_tok, _ = prep(t24_t, t33_t, lp20_t, aa_dev, m_dev, t12=t12_t)
            preds_b = np.mean([h(x_tok, m_dev, None)[0].float().cpu().numpy() for h in heads], axis=0)
            out[ord_sel] = preds_b
    return out


@torch.no_grad()
def score_fasta_with_v27_checkpoint(
    checkpoint_path: Path,
    fasta_path: Path,
    out_tsv: Optional[Path] = None,
    device: str = "cuda",
    batch_size: int = 80,
    window: int = base.MAX_LEN,
    stride: int = 256,
    agg: str = "max",
    esm_loader_fn: Any = None,
) -> List[Dict[str, Any]]:
    """Deployment sliding-window inference supporting single v2.7 LoRA/WiSE, multi-seed Stage-A ensemble,
    and `v27_ens_head_lora` hybrid checkpoints.
    """
    ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    loader = esm_loader_fn if esm_loader_fn is not None else _default_esm_loader
    recs = [(hdr, sanitize_aa_seq(seq)) for hdr, seq in parse_fasta(Path(fasta_path))]
    flat_specs: List[Tuple[str, str, int]] = []
    seq_win_ranges: List[Tuple[int, int]] = []
    for _hdr, seq in recs:
        st_w = len(flat_specs)
        if seq:
            w_specs = v26.plan_sliding_window_specs(
                seq,
                window=window,
                stride=stride,
                trim_n=int(ckpt.get("trim_n", base.TRIM_N)),
                trim_c=int(ckpt.get("trim_c", base.TRIM_C)),
                rope_buf_n=int(ckpt.get("rope_buf_n", ROPE_BUF_N)),
                rope_buf_c=int(ckpt.get("rope_buf_c", ROPE_BUF_C)),
                strip_tags=bool(ckpt.get("strip_tags", True)),
            )
            flat_specs.extend(w_specs)
        seq_win_ranges.append((st_w, len(flat_specs)))

    if not flat_specs:
        flat_logits = np.empty(0, dtype=np.float32)
    elif ckpt.get("ensemble_components") is not None:
        comp = ckpt["ensemble_components"]
        esm_a, alpha_a = loader()
        esm_a = _cast_esm_backbone_cuda(patch_esm2_sdpa(esm_a), device)
        lg_frz = _score_flat_specs_single_v27(
            esm_a, alpha_a, comp["frozen_prep_sd"], comp["frozen_head_sds"],
            int(ckpt.get("adapter_r", 16)), None, None, 0.0, flat_specs, device, batch_size,
        )
        del esm_a
        esm_b, alpha_b = loader()
        esm_b = _cast_esm_backbone_cuda(patch_esm2_sdpa(esm_b), device)
        lg_lora = _score_flat_specs_single_v27(
            esm_b, alpha_b, comp["lora_prep_sd"], [comp["lora_head_sd"]],
            int(ckpt.get("adapter_r", 16)), comp["lora_config"], comp["lora_state_dict"],
            float(comp["wise_scale_mult"]), flat_specs, device, batch_size,
        )
        del esm_b
        w_frz = float(comp.get("w_frozen", 0.5))
        flat_logits = w_frz * lg_frz + (1.0 - w_frz) * lg_lora
    else:
        esm_m, alphabet = loader()
        esm_m = _cast_esm_backbone_cuda(patch_esm2_sdpa(esm_m), device)
        head_sds = ckpt["head_state_dicts"] if ckpt.get("head_state_dicts") else [ckpt["head_state_dict"]]
        flat_logits = _score_flat_specs_single_v27(
            esm_m, alphabet, ckpt["preprocessor_state_dict"], head_sds,
            int(ckpt.get("adapter_r", 16)), ckpt.get("lora_config"), ckpt.get("lora_state_dict"),
            float(ckpt.get("wise_scale_mult", 1.0)), flat_specs, device, batch_size,
        )
        del esm_m

    thr1 = float(ckpt.get("thresholds", {}).get("logit_1pct_fpr", 0.0))
    rows: List[Dict[str, Any]] = []
    for (hdr, seq), (st_w, en_w) in zip(recs, seq_win_ranges):
        n_win = en_w - st_w
        if n_win <= 0:
            lg = float("nan")
        elif agg == "max":
            lg = float(np.max(flat_logits[st_w:en_w]))
        elif agg == "mean":
            lg = float(np.mean(flat_logits[st_w:en_w]))
        else:
            ws = flat_logits[st_w:en_w].astype(np.float64)
            m = float(np.max(ws))
            lg = float(m + math.log(float(np.mean(np.exp(ws - m)))))
        prob = float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, lg))))) if math.isfinite(lg) else float("nan")
        rows.append(
            {
                "id": hdr.split()[0],
                "len": len(seq),
                "n_windows": int(n_win),
                "logit": lg,
                "prob": prob,
                "pred_1pct_fpr": int(math.isfinite(lg) and lg > thr1),
            }
        )
    if out_tsv is not None:
        out_p = Path(out_tsv)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        lines = ["id\tlen\tn_windows\tlogit\tprob\tpred_1pct_fpr"] + [
            f"{r['id']}\t{r['len']}\t{r['n_windows']}\t{r['logit']:.5f}\t{r['prob']:.6f}\t{r['pred_1pct_fpr']}"
            for r in rows
        ]
        out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


# =============================================================================
# 5. Single-Wave 2-GPU Arm Specs (`qkv`, `ffn`) & All-Epoch WiSE-FT Job Runner
# =============================================================================

@dataclass(frozen=True)
class V27ArmSpec:
    arm_key: str
    mode_name: str
    bestep_mode_name: str
    wise_mode_name: str
    bestwise_mode_name: str
    init_head_key: str
    start_layer_1idx: int
    end_layer_1idx: int
    target_projs: Tuple[str, ...]
    lora_r: int
    lora_alpha: float
    epochs: int
    attn_lr: float
    ffn_lr: float
    proj_adapter_lr: float
    head_lr: float
    attn_wd: float
    ffn_wd: float
    proj_adapter_wd: float
    nat_quantile: float
    syn_margin: float
    nat_tail_mult: float
    seed_base: int


def build_v27_arm_specs(args: argparse.Namespace) -> List[V27ArmSpec]:
    if bool(getattr(args, "skip_lora", False)):
        return []
    wanted = [x.strip() for x in args.lora_arms.split(",") if x.strip()]
    st_l = int(args.lora_start_layer)
    en_l = int(args.lora_end_layer)
    r_val = int(args.lora_r)
    raw_alpha = getattr(args, "lora_alpha", None)
    alpha_val = float(raw_alpha) if raw_alpha is not None else float(r_val)

    catalog: Dict[str, V27ArmSpec] = {
        "qkv": V27ArmSpec(
            arm_key="qkv",
            mode_name=f"v27_lora_r{r_val}_qkv",
            bestep_mode_name=f"v27_lora_r{r_val}_qkv_bestep",
            wise_mode_name=f"v27_lora_r{r_val}_qkv_wise",
            bestwise_mode_name=f"v27_lora_r{r_val}_qkv_bestwise",
            init_head_key="v27_head5_init",
            start_layer_1idx=st_l,
            end_layer_1idx=en_l,
            target_projs=("q_proj", "k_proj", "v_proj"),
            lora_r=r_val,
            lora_alpha=alpha_val,
            epochs=int(args.lora_epochs),
            attn_lr=float(args.attn_lora_lr),
            ffn_lr=float(args.ffn_lora_lr),
            proj_adapter_lr=float(args.proj_adapter_lr),
            head_lr=float(args.lora_head_lr),
            attn_wd=float(args.attn_lora_wd),
            ffn_wd=float(args.ffn_lora_wd),
            proj_adapter_wd=float(args.proj_adapter_wd),
            nat_quantile=0.985,
            syn_margin=0.80,
            nat_tail_mult=3.5,
            seed_base=3110,
        ),
        "ffn": V27ArmSpec(
            arm_key="ffn",
            mode_name=f"v27_lora_r{r_val}_qkv_ffn",
            bestep_mode_name=f"v27_lora_r{r_val}_qkv_ffn_bestep",
            wise_mode_name=f"v27_lora_r{r_val}_qkv_ffn_wise",
            bestwise_mode_name=f"v27_lora_r{r_val}_qkv_ffn_bestwise",
            init_head_key="v27_head5_init",
            start_layer_1idx=st_l,
            end_layer_1idx=en_l,
            target_projs=ALL_V27_PROJS,
            lora_r=r_val,
            lora_alpha=alpha_val,
            epochs=int(args.lora_epochs),
            attn_lr=float(args.attn_lora_lr),
            ffn_lr=float(args.ffn_lora_lr),
            proj_adapter_lr=float(args.proj_adapter_lr),
            head_lr=float(args.lora_head_lr),
            attn_wd=float(args.attn_lora_wd),
            ffn_wd=float(args.ffn_lora_wd),
            proj_adapter_wd=float(args.proj_adapter_wd),
            nat_quantile=0.985,
            syn_margin=0.80,
            nat_tail_mult=3.5,
            seed_base=3310,
        ),
        "qkv_l12": V27ArmSpec(
            arm_key="qkv_l12",
            mode_name=f"v27_lora_r{r_val}_qkv_l12",
            bestep_mode_name=f"v27_lora_r{r_val}_qkv_l12_bestep",
            wise_mode_name=f"v27_lora_r{r_val}_qkv_l12_wise",
            bestwise_mode_name=f"v27_lora_r{r_val}_qkv_l12_bestwise",
            init_head_key="v27_head5_init",
            start_layer_1idx=min(12, en_l),
            end_layer_1idx=en_l,
            target_projs=("q_proj", "k_proj", "v_proj"),
            lora_r=r_val,
            lora_alpha=alpha_val,
            epochs=int(args.lora_epochs),
            attn_lr=float(args.attn_lora_lr),
            ffn_lr=float(args.ffn_lora_lr),
            proj_adapter_lr=float(args.proj_adapter_lr),
            head_lr=float(args.lora_head_lr),
            attn_wd=float(args.attn_lora_wd),
            ffn_wd=float(args.ffn_lora_wd),
            proj_adapter_wd=float(args.proj_adapter_wd),
            nat_quantile=0.985,
            syn_margin=0.80,
            nat_tail_mult=3.5,
            seed_base=3510,
        ),
    }
    specs: List[V27ArmSpec] = []
    for k in wanted:
        if k not in catalog:
            raise ValueError(f"Unknown --lora-arms entry {k!r}; choose from {list(catalog.keys())}")
        specs.append(catalog[k])
    if not specs:
        raise ValueError("--lora-arms must specify at least one arm")
    return specs


def _run_v27_arm_job(
    arm_dict: Dict[str, Any],
    prep_sd: Dict[str, torch.Tensor],
    init_head_sd: Dict[str, torch.Tensor],
    init_tau_nat: float,
    init_oob_nat_logits: Optional[np.ndarray],
    init_oob_metrics: Dict[str, float],
    view_specs: Sequence[Tuple[str, str, int]],
    pn_view_indices: np.ndarray,
    pn_labels: np.ndarray,
    pn_weights: Optional[np.ndarray],
    pn_strata: Optional[np.ndarray],
    oob_val_nat_idx: np.ndarray,
    oob_val_nat_strata: np.ndarray,
    oob_val_syn_idx: np.ndarray,
    oob_val_syn_cell_ids: np.ndarray,
    oob_val_syn_is_hard: np.ndarray,
    eval_global: np.ndarray,
    args: argparse.Namespace,
    device: str,
    disp_dev: str,
    seed_offset: int,
    label_tag: str,
    esm_loader_fn: Any = None,
    pn_half_ids: Optional[np.ndarray] = None,
    pn_pairs: Optional[np.ndarray] = None,
    pn_pair_neg_weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    if esm_loader_fn is None:
        esm_loader_fn = _default_esm_loader

    arm = V27ArmSpec(**arm_dict)
    wise_alphas = v26.parse_wise_alphas(args.wise_alphas)
    default_wise_a = float(args.wise_alpha)
    if all(abs(default_wise_a - x) > 1e-6 for x in wise_alphas):
        wise_alphas = sorted(wise_alphas + [default_wise_a])

    n_pcs_l12 = int(prep_sd["W12_scaled"].size(1)) if "W12_scaled" in prep_sd else 0
    legacy_scalar_mode = hd27.infer_legacy_scalar_mode_from_prep_sd(prep_sd)
    prep = hd27.V27CleanTokenPreprocessor(
        n_pcs=64,
        n_pcs_l12=n_pcs_l12,
        d_emb=D_EMB,
        adapter_r=int(args.proj_adapter_r),
        adapter_dropout=float(args.proj_adapter_dropout),
        legacy_scalar_mode=legacy_scalar_mode,
    ).to(device)
    prep.load_state_dict({k: v.to(device) for k, v in prep_sd.items()}, strict=True)

    esm_m, alphabet = esm_loader_fn()
    esm_m = _cast_esm_backbone_cuda(patch_esm2_sdpa(esm_m), device)

    paired_mode_a = str(getattr(args, "paired_training_mode", "off") or "off")
    paired_active_a = (paired_mode_a != "off") and (pn_pairs is not None) and (len(pn_pairs) > 0)
    tr_res = train_esm2_lora_v27(
        esm_model=esm_m,
        alphabet=alphabet,
        prep=prep,
        init_head_sd=init_head_sd,
        init_tau_nat=init_tau_nat,
        view_specs=view_specs,
        train_view_indices=pn_view_indices,
        labels=pn_labels,
        sample_weights=pn_weights,
        stratum_ids=pn_strata,
        train_half_ids=pn_half_ids,
        train_pair_edges=pn_pairs if paired_active_a else None,
        train_pair_neg_weights=pn_pair_neg_weights if paired_active_a else None,
        paired_co_batch=paired_active_a,
        paired_loss_weight=float(getattr(args, "paired_loss_weight", 0.50)) if paired_active_a else 0.0,
        paired_margin=float(getattr(args, "paired_margin", 2.5)),
        paired_beta=float(getattr(args, "paired_beta", 1.5)),
        oob_val_nat_idx=oob_val_nat_idx,
        oob_val_nat_strata=oob_val_nat_strata,
        oob_val_syn_idx=oob_val_syn_idx,
        oob_val_syn_cell_ids=oob_val_syn_cell_ids,
        oob_val_syn_is_hard=oob_val_syn_is_hard,
        init_oob_nat_logits=init_oob_nat_logits,
        stage_b_tau_mode=str(args.stage_b_tau_mode),
        freeze_head=False,
        lora_start_1idx=arm.start_layer_1idx,
        lora_end_1idx=arm.end_layer_1idx,
        lora_r=arm.lora_r,
        lora_alpha=arm.lora_alpha,
        attn_dropout=args.attn_lora_dropout,
        ffn_dropout=args.ffn_lora_dropout,
        target_projs=arm.target_projs,
        train_proj_adapters=bool(args.proj_adapter_r > 0),
        epochs=arm.epochs,
        micro_batch_size=args.lora_micro_batch,
        effective_batch_size=args.train_batch_size,
        eval_batch_size=args.eval_batch_size,
        attn_lora_lr=arm.attn_lr,
        ffn_lora_lr=arm.ffn_lr,
        proj_adapter_lr=arm.proj_adapter_lr,
        head_lr=arm.head_lr,
        attn_lora_wd=arm.attn_wd,
        ffn_lora_wd=arm.ffn_wd,
        proj_adapter_wd=arm.proj_adapter_wd,
        early_cutoff_1idx=int(getattr(args, "early_cutoff_layer", 15)),
        early_lr_mult=float(getattr(args, "early_lr_mult", 0.50)),
        tail_weight=args.tail_loss_weight,
        label_smooth=args.label_smooth,
        nat_quantile=arm.nat_quantile,
        syn_margin=arm.syn_margin,
        nat_tail_mult=arm.nat_tail_mult,
        ckpt_every_n=args.ckpt_every_n,
        device=device,
        seed=SEED + arm.seed_base + seed_offset,
        log_prefix=f"[{label_tag} {arm.mode_name} {disp_dev}]",
    )

    lora_det = tr_res.detector
    snaps = tr_res.epoch_snapshots
    best_ep = tr_res.best_epoch_1idx
    snap_by_ep = {s.epoch_1idx: s for s in snaps}
    final_snap = snap_by_ep[arm.epochs]
    best_snap = snap_by_ep[best_ep]

    spec_final = summarize_lora_spectrum(final_snap.stage_b_state["lora_state_dict"], scale=arm.lora_alpha / max(1, arm.lora_r))
    spec_bestep = summarize_lora_spectrum(best_snap.stage_b_state["lora_state_dict"], scale=arm.lora_alpha / max(1, arm.lora_r))

    has_oob = len(oob_val_nat_idx) > 0 and len(oob_val_syn_idx) > 0
    oob_cat = np.concatenate([oob_val_syn_idx, oob_val_nat_idx]) if has_oob else np.empty(0, dtype=np.int64)
    n_oob_syn = len(oob_val_syn_idx)

    # 1. Score eval_global for EVERY epoch snapshot (ep 1..epochs)
    epoch_records: List[Dict[str, Any]] = []
    ep_eval_logits: Dict[int, np.ndarray] = {}
    for s in snaps:
        ev_lg_ep = np.empty(0, dtype=np.float32)
        if len(eval_global) > 0:
            lora_det.load_stage_b_state_dict(s.stage_b_state, scale_mult=1.0)
            ev_lg_ep = predict_esm2_lora_v27(lora_det, view_specs, eval_global, device=device, batch_size=args.eval_batch_size)
            ep_eval_logits[s.epoch_1idx] = ev_lg_ep
        epoch_records.append(
            {
                "epoch": s.epoch_1idx,
                "is_bestep": bool(s.epoch_1idx == best_ep),
                "train_loss": s.train_loss,
                "train_tau_obs": s.train_tau_obs,
                "eff_syn_tau": s.eff_syn_tau,
                "eff_nat_tau": s.eff_nat_tau,
                "b_attn_norm": s.b_attn_norm,
                "b_ffn_norm": s.b_ffn_norm,
                "proj_adapter_norm": s.proj_adapter_norm,
                "oob_metrics": dict(s.oob_metrics),
                "eval_logits": ev_lg_ep,
            }
        )

    # 2. Full ALL-EPOCH x ALL-ALPHA WiSE-FT sweep on OOB validation!
    #    Because epochs=3 (not 5), sweeping every (ep, alpha) pair is fast AND guarantees `bestwise`
    #    never misses an earlier epoch + WiSE sweet spot (fixing v2.6's ep5-only bias).
    wise_records: List[Dict[str, Any]] = []
    wise_eval_by_ep_alpha: Dict[Tuple[int, float], np.ndarray] = {}

    bestwise_src_ep = best_ep
    bestwise_alpha = 1.0
    bestwise_oob = float(best_snap.oob_metrics["oob_score"])
    bestwise_oob_metrics: Dict[str, float] = dict(best_snap.oob_metrics)

    # Also allow alpha=0.0 fallback if LoRA genuinely degraded OOB below live Stage-A init
    eff_init_oob = tr_res.live_init_oob_metrics if tr_res.live_init_oob_metrics is not None else init_oob_metrics
    if has_oob and float(eff_init_oob.get("oob_score", -1e9)) > bestwise_oob:
        bestwise_src_ep = best_ep
        bestwise_alpha = 0.0
        bestwise_oob = float(eff_init_oob["oob_score"])
        bestwise_oob_metrics = dict(eff_init_oob)

    for s in snaps:
        for a in wise_alphas:
            if abs(a - 1.0) < 1e-6:
                oob_a = dict(s.oob_metrics)
                ev_a = ep_eval_logits.get(s.epoch_1idx, np.empty(0, dtype=np.float32))
            else:
                lora_det.apply_wise_interpolation(init_head_sd, s.stage_b_state, alpha=a)
                if has_oob:
                    s_oob_a = predict_esm2_lora_v27(lora_det, view_specs, oob_cat, device=device, batch_size=args.eval_batch_size)
                    oob_a = compute_oob_val_metrics_v27(
                        s_oob_a[n_oob_syn:], s_oob_a[:n_oob_syn], oob_val_syn_cell_ids, oob_val_nat_strata, oob_val_syn_is_hard
                    )
                else:
                    oob_a = compute_oob_val_metrics_v27(np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32))
                # Record full eval curve on endpoint epoch (and default_wise_a) right away
                if len(eval_global) > 0 and s.epoch_1idx == arm.epochs:
                    ev_a = predict_esm2_lora_v27(lora_det, view_specs, eval_global, device=device, batch_size=args.eval_batch_size)
                    wise_eval_by_ep_alpha[(s.epoch_1idx, float(a))] = ev_a
                else:
                    ev_a = np.empty(0, dtype=np.float32)

            if s.epoch_1idx == arm.epochs:
                wise_records.append(
                    {
                        "alpha": float(a),
                        "src_epoch": s.epoch_1idx,
                        "oob_metrics": oob_a,
                        "eval_logits": ev_a,
                    }
                )
            if has_oob and oob_a["oob_score"] > bestwise_oob:
                bestwise_oob = float(oob_a["oob_score"])
                bestwise_src_ep = s.epoch_1idx
                bestwise_alpha = float(a)
                bestwise_oob_metrics = dict(oob_a)

    # Materialize `bestwise` weights & eval logits (preserving exact `prep_state_dict` for `LowRankProjAdapter`!)
    bw_snap = snap_by_ep[bestwise_src_ep]
    bestwise_head_sd = {
        k: ((1.0 - bestwise_alpha) * init_head_sd[k] + bestwise_alpha * bw_snap.stage_b_state["head_state_dict"][k]).clone()
        for k in bw_snap.stage_b_state["head_state_dict"]
    }
    bestwise_prep_sd = bw_snap.stage_b_state["prep_state_dict"]
    bestwise_lora_sd = bw_snap.stage_b_state["lora_state_dict"]

    out_lg: Dict[str, np.ndarray] = {}
    if len(eval_global) > 0:
        out_lg[arm.mode_name] = ep_eval_logits[arm.epochs]
        out_lg[arm.bestep_mode_name] = ep_eval_logits[best_ep]
        ep_end_keys = [a for (e, a) in wise_eval_by_ep_alpha if e == arm.epochs]
        matched_a = min(ep_end_keys, key=lambda x: abs(x - default_wise_a)) if ep_end_keys else 1.0
        out_lg[arm.wise_mode_name] = wise_eval_by_ep_alpha.get((arm.epochs, matched_a), ep_eval_logits[arm.epochs])

        if abs(bestwise_alpha - 1.0) < 1e-6:
            out_lg[arm.bestwise_mode_name] = ep_eval_logits[bestwise_src_ep]
        elif (bestwise_src_ep, bestwise_alpha) in wise_eval_by_ep_alpha:
            out_lg[arm.bestwise_mode_name] = wise_eval_by_ep_alpha[(bestwise_src_ep, bestwise_alpha)]
        else:
            lora_det.apply_wise_interpolation(init_head_sd, bw_snap.stage_b_state, alpha=bestwise_alpha)
            out_lg[arm.bestwise_mode_name] = predict_esm2_lora_v27(
                lora_det, view_specs, eval_global, device=device, batch_size=args.eval_batch_size
            )

    print(
        f"    [{label_tag} {arm.mode_name} {disp_dev}] OOB summary: bestep={best_ep}/{arm.epochs} "
        f"(cb_pauc2={best_snap.oob_metrics['oob_cb_pauc2']:.4f}, oob@1%={best_snap.oob_metrics['oob_tpr1']*100:.2f}%, "
        f"oob_q99={best_snap.oob_metrics['oob_nat_q99']:+.2f}) "
        f"| bestwise=(ep={bestwise_src_ep}, alpha={bestwise_alpha:.2f}, score={bestwise_oob:.4f})",
        flush=True,
    )

    lora_cfg = {
        "start_layer_1idx": arm.start_layer_1idx,
        "end_layer_1idx": arm.end_layer_1idx,
        "r": arm.lora_r,
        "alpha": arm.lora_alpha,
        "attn_dropout": float(args.attn_lora_dropout),
        "ffn_dropout": float(args.ffn_lora_dropout),
        "target_projs": list(arm.target_projs),
        "adapter_r": int(args.proj_adapter_r),
    }

    del lora_det, esm_m, tr_res, snaps
    gc.collect()
    if str(device).startswith("cuda"):
        with torch.cuda.device(device):
            torch.cuda.empty_cache()

    return {
        "arm_key": arm.arm_key,
        "mode_name": arm.mode_name,
        "bestep_mode_name": arm.bestep_mode_name,
        "wise_mode_name": arm.wise_mode_name,
        "bestwise_mode_name": arm.bestwise_mode_name,
        "init_head_key": arm.init_head_key,
        "best_epoch": int(best_ep),
        "bestep_oob_score": float(best_snap.oob_metrics["oob_score"]),
        "bestwise_epoch": int(bestwise_src_ep),
        "bestwise_alpha": float(bestwise_alpha),
        "bestwise_oob_score": float(bestwise_oob),
        "bestwise_oob_metrics": bestwise_oob_metrics,
        "logits": out_lg,
        "head_sd": final_snap.stage_b_state["head_state_dict"],
        "prep_sd": final_snap.stage_b_state["prep_state_dict"],
        "lora_sd": final_snap.stage_b_state["lora_state_dict"],
        "bestep_head_sd": best_snap.stage_b_state["head_state_dict"],
        "bestep_prep_sd": best_snap.stage_b_state["prep_state_dict"],
        "bestep_lora_sd": best_snap.stage_b_state["lora_state_dict"],
        "bestwise_head_sd": bestwise_head_sd,
        "bestwise_prep_sd": bestwise_prep_sd,
        "bestwise_lora_sd": bestwise_lora_sd,
        "lora_cfg": lora_cfg,
        "spectrum": spec_final,
        "spectrum_bestep": spec_bestep,
        "epoch_records": epoch_records,
        "wise_records": wise_records,
    }


def fit_and_eval_v27_split(
    raw_cache: base.RawTokenCache,
    embs_trim_all: np.ndarray,
    all_seqs: Sequence[str],
    view_specs: Sequence[Tuple[str, str, int]],
    nat_global_idx: np.ndarray,
    nat_strata_ids_all: np.ndarray,
    nat_tr_local: np.ndarray,
    tr_global_base: np.ndarray,
    y_tr_base: np.ndarray,
    anchor_syn_global: np.ndarray,
    unselected_partb_tr_by_cell: Dict[str, np.ndarray],
    eval_global: np.ndarray,
    w55_elig_v22: Dict[str, Tuple[np.ndarray, int]],
    aux_elig_v22: Optional[Dict[str, Tuple[np.ndarray, int]]],
    w55_elig_v27: Dict[str, Tuple[np.ndarray, int]],
    wave6_elig_v27: Dict[str, Tuple[np.ndarray, int]],
    aux_elig_v27: Optional[Dict[str, Tuple[np.ndarray, int]]],
    all_wave6_views: set[int],
    forbidden_test_views: Optional[set[int]],
    args: argparse.Namespace,
    split_device: str,
    seed_offset: int = 0,
    label_tag: str = "Fold0",
    esm_loader_fn: Any = None,
    display_device: Optional[str] = None,
    parallel_arm_slots: Optional[Sequence[str]] = None,
    work_dir: Optional[Path] = None,
    release_raw_cache_fn: Optional[Callable[[], None]] = None,
    l12_cache: Optional[l12c.L12TokenCache] = None,
    skip_v22_baseline: bool = False,
    anchor_syn_by_cell: Optional[Dict[str, np.ndarray]] = None,
    matched_family_catalog: Optional[MatchedFamilyCatalog] = None,
    fold_eval_parent_nat_shas: Optional[set[str]] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """VRAM-safe multi-seed Stage A (`V27CleanPerTokenDetector`, 152d, no `x_global`) + OOB-anchored Stage B LoRA."""
    t_split = time.time()
    disp_dev = display_device or split_device
    out_logits: Dict[str, np.ndarray] = {}
    tr_global, y_tr = base.augment_with_crop_views(tr_global_base, y_tr_base, raw_cache.crop_view_of)

    if all_wave6_views:
        assert all_wave6_views.isdisjoint(eval_global.tolist()), f"{label_tag}: Wave-6 view leaked into eval_global!"
        assert all_wave6_views.isdisjoint(tr_global.tolist()), f"{label_tag}: Wave-6 view leaked into base tr_global!"

    if len(eval_global) > 0:
        sc_trim = StandardScaler().fit(embs_trim_all[tr_global])
        clf_trim = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs", random_state=SEED)
        clf_trim.fit(sc_trim.transform(embs_trim_all[tr_global]), y_tr)
        out_logits["trim"] = clf_trim.decision_function(sc_trim.transform(embs_trim_all[eval_global])).astype(np.float32)

    nat_tr_global_c = nat_global_idx[nat_tr_local]
    nat_tr_strata_c = nat_strata_ids_all[nat_tr_local]
    extra_canon_parts: List[np.ndarray] = [nat_tr_global_c]
    for d_pool in (w55_elig_v22, w55_elig_v27, wave6_elig_v27, aux_elig_v22 or {}, aux_elig_v27 or {}):
        for g_arr, _cap in d_pool.values():
            if len(g_arr) > 0:
                extra_canon_parts.append(g_arr)
    for g_pb in unselected_partb_tr_by_cell.values():
        if len(g_pb) > 0:
            extra_canon_parts.append(g_pb)

    if matched_family_catalog is not None:
        eval_forb_p = fold_eval_parent_nat_shas or set()
        cand_mf_g: List[int] = []
        cand_syn_src: List[np.ndarray] = [anchor_syn_global]
        for g_pb in unselected_partb_tr_by_cell.values():
            if len(g_pb) > 0:
                cand_syn_src.append(g_pb)
        for d_sp in (w55_elig_v27, wave6_elig_v27):
            for g_arr, _cap in d_sp.values():
                if len(g_arr) > 0:
                    cand_syn_src.append(g_arr)
        for arr_s in cand_syn_src:
            for g_s in arr_s:
                n_sha = matched_family_catalog.syn_sha_to_nat_sha.get(seq_sha256(all_seqs[int(g_s)]))
                if n_sha and n_sha not in eval_forb_p:
                    g_nat = matched_family_catalog.nat_sha_to_global.get(n_sha)
                    if g_nat is not None:
                        cand_mf_g.append(int(g_nat))
        if cand_mf_g:
            extra_canon_parts.append(np.unique(np.array(cand_mf_g, dtype=np.int64)))

    pool_canon = np.unique(np.concatenate(extra_canon_parts))
    pool_all_views, _ = base.augment_with_crop_views(
        pool_canon, np.zeros(len(pool_canon), dtype=np.float32), raw_cache.crop_view_of
    )
    if forbidden_test_views is not None:
        assert forbidden_test_views.isdisjoint(pool_all_views.tolist()), f"{label_tag}: test/held-arch view leaked into pool!"
        assert forbidden_test_views.isdisjoint(tr_global.tolist()), f"{label_tag}: test/held-arch view leaked into tr_global!"

    concat_u = np.concatenate([tr_global, eval_global, pool_all_views])
    _, first_pos = np.unique(concat_u, return_index=True)
    union_idx = concat_u[np.sort(first_pos)].astype(np.int64)

    slot_of_global = np.full(len(embs_trim_all), -1, dtype=np.int64)
    slot_of_global[union_idx] = np.arange(len(union_idx), dtype=np.int64)
    tr_slots_np = slot_of_global[tr_global]
    ev_slots_np = slot_of_global[eval_global]

    t_frz = time.time()
    prep_158, union_tok_cpu, union_mask_cpu = v26.fit_fold_preprocessor_cpu_tensors(
        raw_cache,
        nat_train_indices=nat_tr_local,
        embs_trim_all=embs_trim_all,
        train_all_indices=tr_global,
        target_indices=union_idx,
        device=split_device,
    )
    emb_u_cpu = (torch.from_numpy(embs_trim_all[union_idx]).float() - prep_158.emb_mean.cpu()) / prep_158.emb_std.cpu()

    net_v21 = v26.train_pertoken_detector_cpu_stream(
        union_tok_cpu, union_mask_cpu, emb_u_cpu, y_tr,
        epochs=args.epochs, batch_size=args.train_batch_size,
        global_drop_prob=args.v22_global_drop_prob, seed=SEED,
        train_slots=tr_slots_np, device=split_device,
    )
    if len(eval_global) > 0:
        out_logits["v21_fused"] = v26.predict_logits_cpu_stream(
            net_v21, union_tok_cpu, union_mask_cpu, emb_u_cpu, slots=ev_slots_np, device=split_device
        )

    split_bundle = build_v27_expanded_posneg_and_oob_split(
        union_tok_cpu=union_tok_cpu,
        union_mask_cpu=union_mask_cpu,
        emb_u_cpu=emb_u_cpu,
        slot_of_global=slot_of_global,
        all_seqs=all_seqs,
        nat_tr_global=nat_tr_global_c,
        nat_tr_strata=nat_tr_strata_c,
        anchor_syn_global=anchor_syn_global,
        unselected_partb_tr_by_cell=unselected_partb_tr_by_cell,
        net_teacher=net_v21,
        w55_elig_v22=w55_elig_v22,
        aux_elig_v22=aux_elig_v22,
        w55_elig_v27=w55_elig_v27,
        wave6_elig_v27=wave6_elig_v27,
        aux_elig_v27=aux_elig_v27,
        crop_view_of=raw_cache.crop_view_of,
        args=args,
        device=split_device,
        seed=SEED + 500 + seed_offset,
        anchor_syn_by_cell=anchor_syn_by_cell,
        matched_family_catalog=matched_family_catalog,
        fold_eval_parent_nat_shas=fold_eval_parent_nat_shas,
    )

    v22_pn_views = union_idx[split_bundle.v22_pn_slots]
    v27_pn_views = union_idx[split_bundle.v27_pn_slots]
    oob_val_all = np.concatenate([split_bundle.oob_val_nat_global, split_bundle.oob_val_syn_global])
    if forbidden_test_views is not None:
        assert forbidden_test_views.isdisjoint(v22_pn_views.tolist()), f"{label_tag}: test/held-arch view in v22_posneg!"
        assert forbidden_test_views.isdisjoint(v27_pn_views.tolist()), f"{label_tag}: test/held-arch view in v27_posneg!"
        assert forbidden_test_views.isdisjoint(oob_val_all.tolist()), f"{label_tag}: test/held-arch view in OOB val!"

    if not skip_v22_baseline:
        net_v22_pn = v26.train_pertoken_detector_cpu_stream(
            union_tok_cpu, union_mask_cpu, emb_u_cpu, split_bundle.v22_pn_labels,
            epochs=args.epochs, batch_size=args.train_batch_size,
            global_drop_prob=args.v22_global_drop_prob, seed=SEED + 810 + seed_offset,
            sample_weights=split_bundle.v22_pn_weights, train_slots=split_bundle.v22_pn_slots,
            device=split_device,
        )
        if len(eval_global) > 0:
            out_logits["v22_posneg_scr"] = v26.predict_logits_cpu_stream(
                net_v22_pn, union_tok_cpu, union_mask_cpu, emb_u_cpu, slots=ev_slots_np, device=split_device
            )
        del net_v22_pn

    del union_tok_cpu, union_mask_cpu, emb_u_cpu, net_v21, prep_158
    gc.collect()
    if str(split_device).startswith("cuda"):
        with torch.cuda.device(split_device):
            torch.cuda.empty_cache()

    # Materialize v2.7 features (`152d`/`186d` clean, `154d`/`188d` `logit2`, or `158d`/`192d` `all6`)
    use_l12 = bool(getattr(args, "use_l12", False)) and (l12_cache is not None)
    ablate_l12 = bool(getattr(args, "ablate_l12", False)) and (l12_cache is not None)
    sc_mode = hd27.resolve_legacy_scalar_mode(
        bool(getattr(args, "include_legacy_scalars", False)),
        getattr(args, "legacy_scalar_mode", "none"),
    )
    n_pcs_l12_eff = int(getattr(args, "n_pcs_l12", hd27.N_PCS_L12_DEFAULT)) if (use_l12 or ablate_l12) else 0
    prep_152, prep_full, union_tok_v27_cpu, union_mask_v27_cpu = l12c.fit_v27_fold_preprocessor_and_tensors(
        raw_cache,
        l12_cache=l12_cache if (use_l12 or ablate_l12) else None,
        nat_train_indices=nat_tr_local,
        embs_trim_all=embs_trim_all,
        train_all_indices=tr_global,
        target_indices=union_idx,
        adapter_r=int(args.proj_adapter_r),
        adapter_dropout=float(args.proj_adapter_dropout),
        n_pcs_l12=n_pcs_l12_eff,
        device=split_device,
        keep_on_cpu=True,
        legacy_scalar_mode=sc_mode,
    )
    if release_raw_cache_fn is not None:
        raw_cache = None  # type: ignore[assignment]
        l12_cache = None
        release_raw_cache_fn()
        gc.collect()
        print(f"  [{label_tag} on {disp_dev}] Released RawTokenCache + L12TokenCache host tensors immediately after materializing v2.7 features.", flush=True)
    d_tok_tot = int(union_tok_v27_cpu.size(-1))
    d_leg = hd27.n_scalars_for_mode(sc_mode)
    has_l12_cols = d_tok_tot > (hd27.D_TOK_V27_BASE + d_leg)
    if d_leg > 0 and has_l12_cols:
        col_idx_152 = tuple(range(hd27.D_TOK_V27_BASE)) + tuple(range(d_tok_tot - d_leg, d_tok_tot))
    else:
        col_idx_152 = tuple(range(hd27.D_TOK_V27_BASE + d_leg))
    col_idx_186 = tuple(range(d_tok_tot)) if has_l12_cols else None

    has_oob = len(split_bundle.oob_val_nat_global) > 0 and len(split_bundle.oob_val_syn_global) > 0
    oob_nat_slots = slot_of_global[split_bundle.oob_val_nat_global] if has_oob else np.empty(0, dtype=np.int64)
    oob_syn_slots = slot_of_global[split_bundle.oob_val_syn_global] if has_oob else np.empty(0, dtype=np.int64)
    stage_a_select = str(getattr(args, "stage_a_select", "best_oob"))

    def _stage_a_oob_fn(sn: np.ndarray, ss: np.ndarray) -> Dict[str, float]:
        return compute_oob_val_metrics_v27(
            sn, ss, split_bundle.oob_val_syn_cell_ids, split_bundle.oob_val_nat_strata, split_bundle.oob_val_syn_is_hard
        )

    paired_mode_split = str(getattr(args, "paired_training_mode", "off") or "off")
    paired_co_batch_split = (
        (paired_mode_split != "off")
        and (split_bundle.v27_pn_pairs is not None)
        and (len(split_bundle.v27_pn_pairs) > 0)
    )
    paired_lw_split = float(getattr(args, "paired_loss_weight", 0.50)) if paired_co_batch_split else 0.0
    paired_margin_split = float(getattr(args, "paired_margin", 2.5))
    paired_beta_split = float(getattr(args, "paired_beta", 1.5))

    def _remap_pairs_for_subset(
        m_sub: np.ndarray,
        neg_scale_factor: float,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if not paired_co_batch_split or split_bundle.v27_pn_pairs is None:
            return None, None
        old_to_new = np.full(len(m_sub), -1, dtype=np.int64)
        old_to_new[m_sub] = np.arange(int(np.sum(m_sub)), dtype=np.int64)
        p_new = old_to_new[split_bundle.v27_pn_pairs[:, 0]]
        n_new = old_to_new[split_bundle.v27_pn_pairs[:, 1]]
        keep_e = (p_new >= 0) & (n_new >= 0)
        if not np.any(keep_e):
            return None, None
        sub_edges = np.stack([p_new[keep_e], n_new[keep_e]], axis=1).astype(np.int64)
        sub_pnw = (
            (split_bundle.v27_pn_pair_neg_weights[keep_e] * float(neg_scale_factor)).astype(np.float32)
            if split_bundle.v27_pn_pair_neg_weights is not None
            else None
        )
        return sub_edges, sub_pnw

    def _run_stage_a_multiseed(
        col_indices: Sequence[int],
        seed_base_offset: int,
        epochs_run: int,
        subset_mask: Optional[np.ndarray] = None,
    ) -> Tuple[
        List[Dict[str, torch.Tensor]],
        List[np.ndarray],
        List[Dict[str, float]],
        Dict[str, float],
        int,
        List[int],
        List[float],
        List[np.ndarray],
        List[np.ndarray],
    ]:
        if subset_mask is not None:
            m_sub = np.asarray(subset_mask, dtype=bool)
            sub_slots = split_bundle.v27_pn_slots[m_sub]
            sub_y = split_bundle.v27_pn_labels[m_sub]
            sub_w = split_bundle.v27_pn_weights[m_sub].copy()
            sub_st = split_bundle.v27_pn_strata[m_sub]
            pos_m = sub_y >= 0.5
            neg_m = ~pos_m
            neg_scale_tot = 1.0
            if np.any(pos_m) and np.any(neg_m):
                w_pos_sum = float(np.sum(sub_w[pos_m]))
                w_neg_sum = float(np.sum(sub_w[neg_m]))
                if w_neg_sum > 1e-6 and w_pos_sum > 1e-6:
                    c_neg = w_pos_sum / w_neg_sum
                    sub_w[neg_m] *= c_neg
                    c_norm = float(len(sub_w)) / max(1e-6, float(np.sum(sub_w)))
                    sub_w *= c_norm
                    neg_scale_tot = c_neg * c_norm
            sub_pairs, sub_pair_neg_w = _remap_pairs_for_subset(m_sub, neg_scale_tot)
        else:
            sub_slots = split_bundle.v27_pn_slots
            sub_y = split_bundle.v27_pn_labels
            sub_w = split_bundle.v27_pn_weights
            sub_st = split_bundle.v27_pn_strata
            sub_pairs = split_bundle.v27_pn_pairs if paired_co_batch_split else None
            sub_pair_neg_w = split_bundle.v27_pn_pair_neg_weights if paired_co_batch_split else None

        sds: List[Dict[str, torch.Tensor]] = []
        ev_list: List[np.ndarray] = []
        oob_n_list: List[np.ndarray] = []
        oob_s_list: List[np.ndarray] = []
        seed_oobs: List[Dict[str, float]] = []
        best_eps: List[int] = []
        taus: List[float] = []
        best_i = 0
        best_sc = -1e9
        for si in range(n_stage_a_seeds):
            net_s, tau_s = hd27.train_v27_clean_head(
                union_tok_v27_cpu,
                union_mask_v27_cpu,
                sub_y,
                train_slots=sub_slots,
                sample_weights=sub_w,
                stratum_ids=sub_st,
                col_indices=col_indices,
                epochs=epochs_run,
                batch_size=args.train_batch_size,
                lr=args.head_warmup_lr,
                tail_weight=args.tail_loss_weight,
                label_smooth=args.label_smooth,
                nat_quantile=0.985,
                syn_margin=0.80,
                nat_tail_mult=3.5,
                pair_edges=sub_pairs,
                pair_neg_weights=sub_pair_neg_w,
                paired_co_batch=(paired_co_batch_split and sub_pairs is not None),
                paired_loss_weight=paired_lw_split,
                paired_margin=paired_margin_split,
                paired_beta=paired_beta_split,
                oob_nat_slots=oob_nat_slots if has_oob else None,
                oob_syn_slots=oob_syn_slots if has_oob else None,
                oob_score_fn=_stage_a_oob_fn if has_oob else None,
                select_mode=stage_a_select,
                min_oob_epoch=max(1, min(4, epochs_run)),
                log_prefix=(f"    [{label_tag} on {disp_dev} s{si}]" if len(sub_slots) >= 1000 else None),
                device=split_device,
                seed=SEED + seed_base_offset + 100 * si + seed_offset,
            )
            best_eps.append(int(getattr(net_s, "best_oob_epoch_", epochs_run)))
            taus.append(float(tau_s))
            sds.append({k: v.detach().cpu().clone() for k, v in net_s.state_dict().items()})
            if len(eval_global) > 0:
                ev_list.append(
                    hd27.predict_v27_clean_head(
                        net_s, union_tok_v27_cpu, union_mask_v27_cpu, slots=ev_slots_np,
                        col_indices=col_indices, device=split_device,
                    )
                )
            if has_oob:
                sn_i = hd27.predict_v27_clean_head(
                    net_s, union_tok_v27_cpu, union_mask_v27_cpu, slots=oob_nat_slots,
                    col_indices=col_indices, device=split_device,
                )
                ss_i = hd27.predict_v27_clean_head(
                    net_s, union_tok_v27_cpu, union_mask_v27_cpu, slots=oob_syn_slots,
                    col_indices=col_indices, device=split_device,
                )
                oob_n_list.append(sn_i)
                oob_s_list.append(ss_i)
                om_i = _stage_a_oob_fn(sn_i, ss_i)
            else:
                om_i = compute_oob_val_metrics_v27(np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32))
            seed_oobs.append(om_i)
            if om_i["oob_score"] >= best_sc:
                best_sc = om_i["oob_score"]
                best_i = si
            del net_s
        ens_oob = (
            _stage_a_oob_fn(np.mean(oob_n_list, axis=0).astype(np.float32), np.mean(oob_s_list, axis=0).astype(np.float32))
            if has_oob and oob_n_list
            else compute_oob_val_metrics_v27(np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32))
        )
        return sds, ev_list, seed_oobs, ens_oob, best_i, best_eps, taus, oob_n_list, oob_s_list

    # Multi-seed Stage-A frozen heads (`K = args.stage_a_seeds`, default 3)
    n_stage_a_seeds = max(1, int(args.stage_a_seeds))
    run_152 = (not use_l12) or ablate_l12
    run_186 = (use_l12 or ablate_l12) and (col_idx_186 is not None)

    head16_152_sds: List[Dict[str, torch.Tensor]] = []
    head16_186_sds: List[Dict[str, torch.Tensor]] = []
    head16_152_oobs: List[Dict[str, float]] = []
    head16_186_oobs: List[Dict[str, float]] = []
    head16_152_ens_oob: Dict[str, float] = {}
    head16_186_ens_oob: Dict[str, float] = {}
    head16_152_best_idx = 0
    head16_186_best_idx = 0
    head16_152_eps: List[int] = []
    head16_186_eps: List[int] = []
    head16_152_taus: List[float] = []
    head16_186_taus: List[float] = []
    head16_152_oob_nats: List[np.ndarray] = []
    head16_186_oob_nats: List[np.ndarray] = []
    ev_152: List[np.ndarray] = []
    ev_186: List[np.ndarray] = []

    if run_152:
        (
            head16_152_sds, ev_152, head16_152_oobs, head16_152_ens_oob,
            head16_152_best_idx, head16_152_eps, head16_152_taus, head16_152_oob_nats, _,
        ) = _run_stage_a_multiseed(col_idx_152, seed_base_offset=1010, epochs_run=args.epochs)
        if len(eval_global) > 0:
            if ablate_l12:
                out_logits["v27_head16_152d_best"] = ev_152[head16_152_best_idx]
                out_logits["v27_head16_152d_ens"] = np.mean(ev_152, axis=0).astype(np.float32)
            if not use_l12:
                out_logits["v27_head16_best"] = ev_152[head16_152_best_idx]
                out_logits["v27_head16_ens"] = np.mean(ev_152, axis=0).astype(np.float32)

    if run_186:
        assert col_idx_186 is not None
        (
            head16_186_sds, ev_186, head16_186_oobs, head16_186_ens_oob,
            head16_186_best_idx, head16_186_eps, head16_186_taus, head16_186_oob_nats, _,
        ) = _run_stage_a_multiseed(col_idx_186, seed_base_offset=1510, epochs_run=args.epochs)
        if len(eval_global) > 0:
            if ablate_l12:
                out_logits["v27_head16_186d_best"] = ev_186[head16_186_best_idx]
                out_logits["v27_head16_186d_ens"] = np.mean(ev_186, axis=0).astype(np.float32)
            if use_l12:
                out_logits["v27_head16_best"] = ev_186[head16_186_best_idx]
                out_logits["v27_head16_ens"] = np.mean(ev_186, axis=0).astype(np.float32)

    active_prep = prep_full if use_l12 else prep_152
    active_col_idx: Sequence[int] = col_idx_186 if (use_l12 and col_idx_186 is not None) else col_idx_152
    head16_sds = head16_186_sds if use_l12 else head16_152_sds
    head16_seed_oobs = head16_186_oobs if use_l12 else head16_152_oobs
    head16_ens_oob = head16_186_ens_oob if use_l12 else head16_152_ens_oob
    best_h16_idx = head16_186_best_idx if use_l12 else head16_152_best_idx
    active_best_eps = head16_186_eps if use_l12 else head16_152_eps
    active_taus = head16_186_taus if use_l12 else head16_152_taus
    active_oob_nats = head16_186_oob_nats if use_l12 else head16_152_oob_nats
    active_evs = ev_186 if use_l12 else ev_152

    arm_specs = build_v27_arm_specs(args)

    # Stage-B head initialization: either reuse converged Stage-A `head16_best` (`--stage-b-init-from-head16`)
    # or run the legacy multi-seed 5-epoch warmup (`head_warmup_epochs`).
    best_init_sd: Optional[Dict[str, torch.Tensor]] = None
    best_init_tau: float = 1.5
    best_init_oob_nat: Optional[np.ndarray] = None
    best_init_oob_metrics: Dict[str, float] = compute_oob_val_metrics_v27(
        np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    )
    best_init_eval: np.ndarray = np.empty(0, dtype=np.float32)
    best_init_score = -1e9
    init_from_head16 = bool(getattr(args, "stage_b_init_from_head16", False))
    use_crossfit = bool(getattr(args, "stage_b_crossfit", False)) and (split_bundle.v27_pn_half_ids is not None)
    cf_init_msg = ""

    if arm_specs:
        if use_crossfit:
            assert split_bundle.v27_pn_half_ids is not None
            m_s0 = split_bundle.v27_pn_half_ids == 0
            m_s1 = split_bundle.v27_pn_half_ids == 1
            (
                cf_a_sds, cf_a_evs, _cf_a_oobs, _cf_a_ens_oob, _cf_a_bi, cf_a_eps, cf_a_taus, cf_a_oob_n, cf_a_oob_s,
            ) = _run_stage_a_multiseed(active_col_idx, seed_base_offset=2010, epochs_run=args.epochs, subset_mask=m_s0)
            (
                cf_b_sds, cf_b_evs, _cf_b_oobs, _cf_b_ens_oob, _cf_b_bi, cf_b_eps, cf_b_taus, cf_b_oob_n, cf_b_oob_s,
            ) = _run_stage_a_multiseed(active_col_idx, seed_base_offset=2510, epochs_run=args.epochs, subset_mask=m_s1)

            d_in_act = len(active_col_idx)
            heads_a_mods: List[hd27.V27CleanPerTokenDetector] = []
            heads_b_mods: List[hd27.V27CleanPerTokenDetector] = []
            for sd_a in cf_a_sds:
                ha = hd27.V27CleanPerTokenDetector(d_in=d_in_act, d_model=128, n_heads=4, conv_kernel=5, dropout=0.25)
                ha.load_state_dict(sd_a, strict=True)
                heads_a_mods.append(ha)
            for sd_b in cf_b_sds:
                hb = hd27.V27CleanPerTokenDetector(d_in=d_in_act, d_model=128, n_heads=4, conv_kernel=5, dropout=0.25)
                hb.load_state_dict(sd_b, strict=True)
                heads_b_mods.append(hb)
            cf_ens_mod = hd27.CrossFitEnsembleHead(heads_a=heads_a_mods, heads_b=heads_b_mods)
            best_init_sd = {k: v.detach().cpu().clone() for k, v in cf_ens_mod.state_dict().items()}

            # Measure true out-of-sample training natural q98.5 (S1 nat -> Head_A, S0 nat -> Head_B)!
            oos_nat_preds: List[np.ndarray] = []
            s1_nat_slots = split_bundle.v27_pn_slots[m_s1 & (split_bundle.v27_pn_labels < 0.5)]
            s0_nat_slots = split_bundle.v27_pn_slots[m_s0 & (split_bundle.v27_pn_labels < 0.5)]
            if len(s1_nat_slots) > 0:
                p_a = np.mean(
                    [
                        hd27.predict_v27_clean_head(
                            ha.to(split_device), union_tok_v27_cpu, union_mask_v27_cpu, slots=s1_nat_slots,
                            col_indices=active_col_idx, device=split_device,
                        )
                        for ha in heads_a_mods
                    ],
                    axis=0,
                )
                oos_nat_preds.append(p_a)
            if len(s0_nat_slots) > 0:
                p_b = np.mean(
                    [
                        hd27.predict_v27_clean_head(
                            hb.to(split_device), union_tok_v27_cpu, union_mask_v27_cpu, slots=s0_nat_slots,
                            col_indices=active_col_idx, device=split_device,
                        )
                        for hb in heads_b_mods
                    ],
                    axis=0,
                )
                oos_nat_preds.append(p_b)
            oos_nat_all = np.concatenate(oos_nat_preds) if oos_nat_preds else np.empty(0, dtype=np.float32)
            oos_q985 = float(np.quantile(oos_nat_all, 0.985)) if len(oos_nat_all) >= 16 else float(np.mean(cf_a_taus + cf_b_taus))

            if has_oob and cf_a_oob_n and cf_b_oob_n:
                oob_n_cf = (0.5 * np.mean(cf_a_oob_n, axis=0) + 0.5 * np.mean(cf_b_oob_n, axis=0)).astype(np.float32)
                oob_s_cf = (0.5 * np.mean(cf_a_oob_s, axis=0) + 0.5 * np.mean(cf_b_oob_s, axis=0)).astype(np.float32)
                best_init_oob_nat = oob_n_cf
                best_init_oob_metrics = _stage_a_oob_fn(oob_n_cf, oob_s_cf)
                best_init_tau = float(np.quantile(oob_n_cf, 0.985))
            else:
                best_init_tau = oos_q985
            if len(eval_global) > 0 and cf_a_evs and cf_b_evs:
                best_init_eval = (0.5 * np.mean(cf_a_evs, axis=0) + 0.5 * np.mean(cf_b_evs, axis=0)).astype(np.float32)

            cf_st = split_bundle.crossfit_split_stats
            cf_init_msg = (
                f" | crossfit(2x{n_stage_a_seeds}ens, epA={cf_a_eps}, epB={cf_b_eps}, "
                f"S0={cf_st.get('s0_pos', 0)}+/{cf_st.get('s0_neg', 0)}-, S1={cf_st.get('s1_pos', 0)}+/{cf_st.get('s1_neg', 0)}-, "
                f"oos_tr_q985={oos_q985:+.2f}, oob_q985={best_init_tau:+.2f}, "
                f"cf_oob_pauc2={best_init_oob_metrics.get('oob_cb_pauc2', 0.0):.4f})"
            )
            del heads_a_mods, heads_b_mods, cf_ens_mod
        elif init_from_head16:
            best_init_sd = {k: v.detach().cpu().clone() for k, v in head16_sds[best_h16_idx].items()}
            best_init_tau = float(active_taus[best_h16_idx])
            best_init_oob_nat = active_oob_nats[best_h16_idx] if active_oob_nats else None
            best_init_oob_metrics = head16_seed_oobs[best_h16_idx]
            if len(eval_global) > 0 and active_evs:
                best_init_eval = active_evs[best_h16_idx].copy()
        else:
            for si in range(n_stage_a_seeds):
                net_w, tau_w = hd27.train_v27_clean_head(
                    union_tok_v27_cpu,
                    union_mask_v27_cpu,
                    split_bundle.v27_pn_labels,
                    train_slots=split_bundle.v27_pn_slots,
                    sample_weights=split_bundle.v27_pn_weights,
                    stratum_ids=split_bundle.v27_pn_strata,
                    col_indices=active_col_idx,
                    epochs=args.head_warmup_epochs,
                    batch_size=args.train_batch_size,
                    lr=args.head_warmup_lr,
                    tail_weight=args.tail_loss_weight,
                    label_smooth=args.label_smooth,
                    nat_quantile=0.985,
                    syn_margin=0.80,
                    nat_tail_mult=3.5,
                    pair_edges=split_bundle.v27_pn_pairs if paired_co_batch_split else None,
                    pair_neg_weights=split_bundle.v27_pn_pair_neg_weights if paired_co_batch_split else None,
                    paired_co_batch=paired_co_batch_split,
                    paired_loss_weight=paired_lw_split,
                    paired_margin=paired_margin_split,
                    paired_beta=paired_beta_split,
                    oob_nat_slots=oob_nat_slots if has_oob else None,
                    oob_syn_slots=oob_syn_slots if has_oob else None,
                    oob_score_fn=_stage_a_oob_fn if has_oob else None,
                    select_mode="best_oob" if stage_a_select != "last" else "last",
                    min_oob_epoch=max(1, min(2, args.head_warmup_epochs)),
                    device=split_device,
                    seed=SEED + 1210 + 100 * si + seed_offset,
                )
                if has_oob:
                    sn_w = hd27.predict_v27_clean_head(
                        net_w, union_tok_v27_cpu, union_mask_v27_cpu, slots=oob_nat_slots,
                        col_indices=active_col_idx, device=split_device,
                    )
                    ss_w = hd27.predict_v27_clean_head(
                        net_w, union_tok_v27_cpu, union_mask_v27_cpu, slots=oob_syn_slots,
                        col_indices=active_col_idx, device=split_device,
                    )
                    om_w = _stage_a_oob_fn(sn_w, ss_w)
                else:
                    sn_w = None
                    om_w = compute_oob_val_metrics_v27(np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32))
                if best_init_sd is None or om_w["oob_score"] > best_init_score:
                    best_init_score = float(om_w["oob_score"])
                    best_init_sd = {k: v.detach().cpu().clone() for k, v in net_w.state_dict().items()}
                    best_init_tau = float(tau_w)
                    best_init_oob_nat = sn_w
                    best_init_oob_metrics = om_w
                    if len(eval_global) > 0:
                        best_init_eval = hd27.predict_v27_clean_head(
                            net_w, union_tok_v27_cpu, union_mask_v27_cpu, slots=ev_slots_np,
                            col_indices=active_col_idx, device=split_device,
                        )
                del net_w
        assert best_init_sd is not None
        if len(eval_global) > 0:
            out_logits["v27_head5_init"] = best_init_eval

    prep_sd_cpu = {k: v.detach().cpu().clone() for k, v in active_prep.state_dict().items()}
    prep_152_sd_cpu = {k: v.detach().cpu().clone() for k, v in prep_152.state_dict().items()}
    prep_186_sd_cpu = {k: v.detach().cpu().clone() for k, v in prep_full.state_dict().items()} if run_186 else None
    del union_tok_v27_cpu, union_mask_v27_cpu, prep_152, prep_full, active_prep
    gc.collect()
    if str(split_device).startswith("cuda"):
        with torch.cuda.device(split_device):
            torch.cuda.empty_cache()

    id_st = split_bundle.oob_id_filter_stats
    l12_msg = ""
    if ablate_l12 and head16_152_ens_oob and head16_186_ens_oob:
        l12_msg = (
            f" | 152d_ens(cb_pauc2={head16_152_ens_oob['oob_cb_pauc2']:.4f},ep={head16_152_eps}) vs "
            f"186d_ens(cb_pauc2={head16_186_ens_oob['oob_cb_pauc2']:.4f},ep={head16_186_eps})"
        )
    mf_msg = ""
    if (
        split_bundle.n_matched_family_nat_v27 > 0
        or split_bundle.n_dropped_colliding_syn_v27 > 0
        or split_bundle.n_dropped_oob_nat_paired_syn_v27 > 0
    ):
        oobp_drop_s = (
            f", drop_oobp_syn={split_bundle.n_dropped_oob_nat_paired_syn_v27}"
            if split_bundle.n_dropped_oob_nat_paired_syn_v27 > 0
            else ""
        )
        unp_drop_s = (
            f", drop_unp_syn={split_bundle.n_dropped_unpaired_syn_v27}"
            if split_bundle.n_dropped_unpaired_syn_v27 > 0
            else ""
        )
        pair_mode_s = (
            f", paired={paired_mode_split}(w={paired_lw_split:.2f},m={paired_margin_split:.1f})"
            if paired_co_batch_split
            else ""
        )
        bg_mode_split = str(getattr(args, "matched_family_bg_mode", "decoupled") or "decoupled").strip().lower()
        add_bg_s = "+add_bg" if bool(getattr(args, "matched_family_additive_bg", False)) else ""
        mf_msg = (
            f", mf_nat={split_bundle.n_matched_family_nat_v27} "
            f"(pairs={split_bundle.n_matched_family_pairs_v27}, bg={bg_mode_split}{add_bg_s}, drop_col_syn={split_bundle.n_dropped_colliding_syn_v27}"
            f"{oobp_drop_s}{unp_drop_s}, aux_blk_evalp={split_bundle.n_aux_blocked_eval_parents_v27}{pair_mode_s})"
        )
    print(
        f"  [{label_tag} on {disp_dev}] Stage A ({n_stage_a_seeds} seeds, select={stage_a_select}, ep={active_best_eps}) "
        f"done in {time.time() - t_frz:.1f}s | pos_canon={split_bundle.n_total_pos_canon_v27} "
        f"(w55={split_bundle.n_mined_w55_v27}, w6={split_bundle.n_mined_w6_v27}), "
        f"neg_canon={split_bundle.n_total_neg_canon_v27} (aux_nat={split_bundle.n_mined_aux_nat_v27} {split_bundle.per_stratum_mined_nat_v27}{mf_msg}), "
        f"views={len(v27_pn_views)} | oob_val=({len(split_bundle.oob_val_nat_global)} nat [-{id_st['oob_nat_dropped_id25']} >=25%ID], "
        f"{len(split_bundle.oob_val_syn_global)} syn [-{id_st['oob_syn_dropped_id25']} >=25%ID] across {len(split_bundle.oob_val_cell_names)} cells) "
        f"| head16_ens oob_cb_pauc2={head16_ens_oob['oob_cb_pauc2']:.4f} oob@1%={head16_ens_oob['oob_tpr1']*100:.2f}% "
        f"oob_q99={head16_ens_oob.get('oob_nat_q99', float('nan')):+.2f}{l12_msg}{cf_init_msg}"
        f"{f' | tau_init={best_init_tau:+.2f}; launching {len(arm_specs)} arm(s)...' if arm_specs else ' | Stage-B LoRA skipped (--skip-lora).'}",
        flush=True,
    )

    arm_results: Dict[str, Dict[str, Any]] = {}
    can_parallel_sub = (
        parallel_arm_slots is not None
        and len(parallel_arm_slots) >= 2
        and len(arm_specs) >= 2
        and esm_loader_fn is None
        and work_dir is not None
    )

    if can_parallel_sub:
        assert work_dir is not None and parallel_arm_slots is not None
        slot_q: queue.Queue[Tuple[int, str]] = queue.Queue()
        for s_idx, sl_s in enumerate(parallel_arm_slots):
            slot_q.put((s_idx, sl_s))

        def _run_arm_subproc(arm: V27ArmSpec) -> Dict[str, Any]:
            s_idx, sl_s = slot_q.get()
            b_p = work_dir / f"{label_tag}_{arm.arm_key}_v27_subbundle.pt"
            o_p = work_dir / f"{label_tag}_{arm.arm_key}_v27_subout.pt"
            try:
                is_cpu_sub = sl_s == "cpu"
                phys_id = "cpu" if is_cpu_sub else _resolve_visible_gpu_id(sl_s)
                disp_sub = f"cpu:{s_idx}" if is_cpu_sub else f"cuda:{phys_id}"
                torch.save(
                    {
                        "arm_dict": arm.__dict__,
                        "prep_sd": prep_sd_cpu,
                        "init_head_sd": best_init_sd,
                        "init_tau_nat": best_init_tau,
                        "init_oob_nat_logits": best_init_oob_nat,
                        "init_oob_metrics": best_init_oob_metrics,
                        "view_specs": list(view_specs),
                        "pn_view_indices": v27_pn_views,
                        "pn_labels": split_bundle.v27_pn_labels,
                        "pn_weights": split_bundle.v27_pn_weights,
                        "pn_strata": split_bundle.v27_pn_strata,
                        "pn_half_ids": split_bundle.v27_pn_half_ids if use_crossfit else None,
                        "pn_pairs": split_bundle.v27_pn_pairs if paired_co_batch_split else None,
                        "pn_pair_neg_weights": split_bundle.v27_pn_pair_neg_weights if paired_co_batch_split else None,
                        "oob_val_nat_idx": split_bundle.oob_val_nat_global,
                        "oob_val_nat_strata": split_bundle.oob_val_nat_strata,
                        "oob_val_syn_idx": split_bundle.oob_val_syn_global,
                        "oob_val_syn_cell_ids": split_bundle.oob_val_syn_cell_ids,
                        "oob_val_syn_is_hard": split_bundle.oob_val_syn_is_hard,
                        "eval_global": eval_global,
                        "args_dict": vars(args),
                        "disp_dev": disp_sub,
                        "force_cpu": is_cpu_sub,
                        "seed_offset": seed_offset,
                        "label_tag": label_tag,
                        "out_path": str(o_p),
                    },
                    b_p,
                )
                sub_env = {**os.environ}
                if not is_cpu_sub:
                    sub_env["CUDA_VISIBLE_DEVICES"] = str(phys_id)
                proc = subprocess.run(
                    [sys.executable, "-u", str(Path(__file__).resolve()), "--lora-subworker-pt", str(b_p)],
                    env=sub_env,
                )
                if proc.returncode != 0 or not o_p.is_file():
                    raise RuntimeError(f"v2.7 LoRA subworker {arm.mode_name} on {disp_sub} failed (rc={proc.returncode})")
                return torch.load(o_p, map_location="cpu", weights_only=False)
            finally:
                b_p.unlink(missing_ok=True)
                o_p.unlink(missing_ok=True)
                slot_q.put((s_idx, sl_s))

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(parallel_arm_slots), len(arm_specs))) as ex:
            futs = [ex.submit(_run_arm_subproc, a) for a in arm_specs]
            for ft in concurrent.futures.as_completed(futs):
                res_a = ft.result()
                arm_results[res_a["arm_key"]] = res_a
    else:
        for arm in arm_specs:
            res_a = _run_v27_arm_job(
                arm_dict=arm.__dict__,
                prep_sd=prep_sd_cpu,
                init_head_sd=best_init_sd,
                init_tau_nat=best_init_tau,
                init_oob_nat_logits=best_init_oob_nat,
                init_oob_metrics=best_init_oob_metrics,
                view_specs=view_specs,
                pn_view_indices=v27_pn_views,
                pn_labels=split_bundle.v27_pn_labels,
                pn_weights=split_bundle.v27_pn_weights,
                pn_strata=split_bundle.v27_pn_strata,
                pn_half_ids=split_bundle.v27_pn_half_ids if use_crossfit else None,
                pn_pairs=split_bundle.v27_pn_pairs if paired_co_batch_split else None,
                pn_pair_neg_weights=split_bundle.v27_pn_pair_neg_weights if paired_co_batch_split else None,
                oob_val_nat_idx=split_bundle.oob_val_nat_global,
                oob_val_nat_strata=split_bundle.oob_val_nat_strata,
                oob_val_syn_idx=split_bundle.oob_val_syn_global,
                oob_val_syn_cell_ids=split_bundle.oob_val_syn_cell_ids,
                oob_val_syn_is_hard=split_bundle.oob_val_syn_is_hard,
                eval_global=eval_global,
                args=args,
                device=split_device,
                disp_dev=disp_dev,
                seed_offset=seed_offset,
                label_tag=label_tag,
                esm_loader_fn=esm_loader_fn,
            )
            arm_results[arm.arm_key] = res_a

    corrs: Dict[str, float] = {}
    spectra: Dict[str, Dict[str, float]] = {}
    best_oob_lora_key: Optional[str] = None
    best_oob_lora_arm_key: Optional[str] = None
    best_oob_lora_variant: str = "bestwise"
    best_oob_lora_score = -1e9

    for arm in arm_specs:
        res_a = arm_results[arm.arm_key]
        out_logits.update(res_a["logits"])
        spectra[arm.mode_name] = res_a["spectrum"]
        spectra[arm.bestep_mode_name] = res_a["spectrum_bestep"]
        if len(eval_global) > 10:
            corrs[arm.mode_name] = float(np.corrcoef(out_logits[arm.init_head_key], out_logits[arm.mode_name])[0, 1])
        for v_tag, m_name, sc in (
            ("bestwise", arm.bestwise_mode_name, float(res_a["bestwise_oob_score"])),
            ("bestep", arm.bestep_mode_name, float(res_a["bestep_oob_score"])),
        ):
            if sc > best_oob_lora_score:
                best_oob_lora_score = sc
                best_oob_lora_key = m_name
                best_oob_lora_arm_key = arm.arm_key
                best_oob_lora_variant = v_tag

    # Leak-free 50/50 ensemble of multi-seed Stage-A frozen ensemble + OOB-selected best LoRA checkpoint!
    if len(eval_global) > 0 and best_oob_lora_key is not None and best_oob_lora_key in out_logits:
        out_logits["v27_ens_head_lora"] = (0.5 * out_logits["v27_head16_ens"] + 0.5 * out_logits[best_oob_lora_key]).astype(np.float32)

    meta: Dict[str, Any] = {
        "n_mined_w55_v22": split_bundle.n_mined_w55_v22,
        "n_mined_aux_nat_v22": split_bundle.n_mined_aux_nat_v22,
        "n_mined_w55_v27": split_bundle.n_mined_w55_v27,
        "n_mined_w6_v27": split_bundle.n_mined_w6_v27,
        "n_extra_partb_v27": split_bundle.n_extra_partb_v27,
        "n_mined_aux_nat_v27": split_bundle.n_mined_aux_nat_v27,
        "n_matched_family_nat_v27": split_bundle.n_matched_family_nat_v27,
        "n_matched_family_pairs_v27": split_bundle.n_matched_family_pairs_v27,
        "n_dropped_colliding_syn_v27": split_bundle.n_dropped_colliding_syn_v27,
        "n_dropped_oob_nat_paired_syn_v27": split_bundle.n_dropped_oob_nat_paired_syn_v27,
        "n_dropped_unpaired_syn_v27": split_bundle.n_dropped_unpaired_syn_v27,
        "paired_training_mode": paired_mode_split,
        "paired_loss_weight": paired_lw_split,
        "paired_margin": paired_margin_split,
        "matched_family_bg_mode": str(getattr(args, "matched_family_bg_mode", "decoupled") or "decoupled").strip().lower(),
        "matched_family_additive_bg": bool(getattr(args, "matched_family_additive_bg", False)),
        "matched_family_bg_stratum_shares": str(getattr(args, "matched_family_bg_stratum_shares", "") or "").strip(),
        "n_aux_blocked_eval_parents_v27": split_bundle.n_aux_blocked_eval_parents_v27,
        "n_total_pos_canon_v27": split_bundle.n_total_pos_canon_v27,
        "n_total_neg_canon_v27": split_bundle.n_total_neg_canon_v27,
        "n_neg_above_q985_v27": split_bundle.n_neg_above_q985_v27,
        "per_stratum_mined_nat_v27": split_bundle.per_stratum_mined_nat_v27,
        "per_cell_mined_w55_v27": split_bundle.per_cell_mined_w55_v27,
        "per_cell_mined_w6_v27": split_bundle.per_cell_mined_w6_v27,
        "n_oob_val_nat": int(len(split_bundle.oob_val_nat_global)),
        "n_oob_val_syn": int(len(split_bundle.oob_val_syn_global)),
        "n_oob_val_cells": int(len(split_bundle.oob_val_cell_names)),
        "oob_id_filter_stats": split_bundle.oob_id_filter_stats,
        "head16_seed_oobs": head16_seed_oobs,
        "head16_ens_oob": head16_ens_oob,
        "best_head16_seed_idx": int(best_h16_idx),
        "init_oob_metrics": best_init_oob_metrics,
        "best_oob_lora_mode": best_oob_lora_key,
        "best_oob_lora_arm_key": best_oob_lora_arm_key,
        "best_oob_lora_variant": best_oob_lora_variant,
        "thr_oob_q99": float(split_bundle.thr_oob_q99),
        "elapsed_sec": float(time.time() - t_split),
        "corrs_vs_init": corrs,
        "spectra": spectra,
        "preprocessor_state_dict": prep_sd_cpu,
        "preprocessor_152_state_dict": prep_152_sd_cpu,
        "preprocessor_186_state_dict": prep_186_sd_cpu,
        "head16_state_dicts": head16_sds,
        "head16_best_state_dict": head16_sds[best_h16_idx],
        "head16_152_state_dicts": head16_152_sds if run_152 else None,
        "head16_152_best_state_dict": head16_152_sds[head16_152_best_idx] if run_152 else None,
        "head16_186_state_dicts": head16_186_sds if run_186 else None,
        "head16_186_best_state_dict": head16_186_sds[head16_186_best_idx] if run_186 else None,
        "v27_head5_init_state_dict": best_init_sd,
        "ablate_l12": bool(ablate_l12),
        "use_l12": bool(use_l12),
        "arms": arm_results,
    }
    print(
        f"  [{label_tag} on {disp_dev}] Completed v2.7 split in {meta['elapsed_sec']:.1f}s "
        f"| best_oob_lora={best_oob_lora_key} | corrs={corrs}",
        flush=True,
    )
    return out_logits, meta


# =============================================================================
# 6. Full Benchmark Orchestrator (Multi-Fold CV + Mini-LOAO + Clean W5.5 + Large-N PB)
# =============================================================================

def _get_host_ram_gb() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return float(kb) / (1024.0 * 1024.0)
    except OSError:
        pass
    return float("inf")


def _try_load_reference_mode_v27(
    ref_label: str,
    oof_path: Optional[Path],
    w55_path: Optional[Path],
    oof_col: str,
    w55_col: str,
    selected_folds: Sequence[int],
    n_locked_benchmark: int,
    all_seqs: Sequence[str],
    w55_all_eval_global: np.ndarray,
    expected_globals_by_fold: Dict[int, set[int]],
    oof_v22_check: np.ndarray,
) -> Optional[Tuple[np.ndarray, np.ndarray, List[int]]]:
    """Verify 100% `(global_idx, fold, raw_len)` split identity against `oof_path` / `w55_path`,
    supporting BOTH full-fold and partial-fold overlap (e.g., Fold-0-only v2.4/v2.5/v2.6 TSVs when
    v2.7 evaluates `--folds 0,1`), and return `(oof_ref, w55_ref, covered_folds)`.
    """
    if oof_path is None or not oof_path.is_file():
        return None
    oof_ref = np.full(n_locked_benchmark, np.nan, dtype=np.float32)
    oof_v22_ref = np.full(n_locked_benchmark, np.nan, dtype=np.float32)
    sel_set = set(int(x) for x in selected_folds)
    seen_folds: set[int] = set()
    matched_by_fold: Dict[int, set[int]] = defaultdict(set)

    with oof_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if oof_col not in r or "logit_v22_posneg_scr" not in r:
                return None
            gi = int(r["global_idx"])
            fi = int(r["fold"])
            rlen = int(r["raw_len"])
            seen_folds.add(fi)
            if fi in sel_set:
                if not (0 <= gi < n_locked_benchmark) or len(all_seqs[gi]) != rlen:
                    print(f"[{ref_label} Ref] Skipping import: row gi={gi} raw_len mismatch!", flush=True)
                    return None
                oof_ref[gi] = float(r[oof_col])
                oof_v22_ref[gi] = float(r["logit_v22_posneg_scr"])
                matched_by_fold[fi].add(gi)

    covered_folds = sorted(
        fi for fi in sel_set if fi in expected_globals_by_fold and matched_by_fold.get(fi) == expected_globals_by_fold[fi]
    )
    if not covered_folds:
        print(
            f"[{ref_label} Ref] Skipping import: no completely matching fold overlap "
            f"(ref folds={sorted(seen_folds)}, selected={sorted(sel_set)})",
            flush=True,
        )
        return None

    # Clear any stray partial-fold rows outside `covered_folds`
    covered_globals: set[int] = set()
    for fi in covered_folds:
        covered_globals.update(expected_globals_by_fold[fi])
    for fi, gset in matched_by_fold.items():
        if fi not in covered_folds:
            for gi in gset:
                oof_ref[gi] = np.nan
                oof_v22_ref[gi] = np.nan

    ev_arr = np.array(sorted(covered_globals), dtype=np.int64)
    with np.errstate(divide="ignore", invalid="ignore"):
        r_v22 = (
            float(np.corrcoef(oof_v22_check[ev_arr], oof_v22_ref[ev_arr])[0, 1])
            if len(ev_arr) > 2
            else 1.0
        )

    w55_ref = np.full(len(w55_all_eval_global), np.nan, dtype=np.float32)
    if len(w55_all_eval_global) > 0:
        # Accept W5.5 ref whenever all folds that produced the ref W5.5 ensemble are covered in this run
        if w55_path is None or not w55_path.is_file() or (not seen_folds.issubset(set(covered_folds))):
            w55_ref = np.empty(0, dtype=np.float32)
        else:
            pos_of_gi = {int(g): idx for idx, g in enumerate(w55_all_eval_global)}
            with w55_path.open("r", encoding="utf-8") as fw:
                for r in csv.DictReader(fw, delimiter="\t"):
                    gi = int(r["global_idx"])
                    if gi in pos_of_gi and w55_col in r:
                        if len(all_seqs[gi]) != int(r["raw_len"]):
                            w55_ref = np.empty(0, dtype=np.float32)
                            break
                        w55_ref[pos_of_gi[gi]] = float(r[w55_col])
            if len(w55_ref) > 0 and bool(np.any(np.isnan(w55_ref))):
                w55_ref = np.empty(0, dtype=np.float32)

    partial_tag = f" (partial overlap: folds={covered_folds} of {list(selected_folds)})" if len(covered_folds) < len(selected_folds) else ""
    print(
        f"[{ref_label} Ref] Verified 100% split & sequence identity ({len(ev_arr)} OOF rows, r_v22={r_v22:.5f}, "
        f"w55={'yes' if len(w55_ref) == len(w55_all_eval_global) else 'no'}){partial_tag} "
        f"with `{oof_path.name}`; included `{ref_label}` side-by-side!",
        flush=True,
    )
    return oof_ref, w55_ref, covered_folds


def _eval_fold_curve_point_v27(
    lg_vec: np.ndarray,
    n_syn_eval: int,
    n_eval_tot: int,
    w55_ev_st: int,
    n_w55_ev: int,
    te_strata: np.ndarray,
    cell_slices: Sequence[Tuple[str, int, int]],
    w55_eval_slices: Sequence[Tuple[str, int, int]],
    w55_clean_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    pt = v26._eval_fold_curve_point(
        lg_vec, n_syn_eval, n_eval_tot, w55_ev_st, n_w55_ev, te_strata, cell_slices, w55_eval_slices
    )
    syn_s = lg_vec[:n_syn_eval]
    nat_s = lg_vec[n_syn_eval:n_eval_tot]
    thr_pool = float(np.quantile(nat_s, 0.99))
    lg_w55 = lg_vec[w55_ev_st : w55_ev_st + n_w55_ev] if n_w55_ev > 0 else np.empty(0, dtype=np.float32)

    pb_pa_list = []
    for _, st_c, en_c in cell_slices:
        lg_c = syn_s[st_c:en_c]
        if len(lg_c) > 0:
            try:
                pb_pa_list.append(
                    float(roc_auc_score(np.r_[np.ones(len(lg_c), dtype=np.int32), np.zeros(len(nat_s), dtype=np.int32)], np.r_[lg_c, nat_s], max_fpr=0.02))
                )
            except ValueError:
                pb_pa_list.append(0.5)
    pb_cb_pauc2 = float(np.mean(pb_pa_list)) if pb_pa_list else float("nan")

    w_pauc2, w_cb_pauc2, w_clean_cb_pauc2, w_clean_pool = float("nan"), float("nan"), float("nan"), float("nan")
    if len(lg_w55) > 0 and w55_eval_slices:
        try:
            w_pauc2 = float(
                roc_auc_score(
                    np.r_[np.ones(len(lg_w55), dtype=np.int32), np.zeros(len(nat_s), dtype=np.int32)],
                    np.r_[lg_w55, nat_s],
                    max_fpr=0.02,
                )
            )
        except ValueError:
            w_pauc2 = 0.5
        w_pa_c = []
        wc_pool, wc_pa = [], []
        for _, st_w, en_w in w55_eval_slices:
            lg_wc = lg_w55[st_w:en_w]
            if len(lg_wc) > 0:
                try:
                    w_pa_c.append(
                        float(roc_auc_score(np.r_[np.ones(len(lg_wc), dtype=np.int32), np.zeros(len(nat_s), dtype=np.int32)], np.r_[lg_wc, nat_s], max_fpr=0.02))
                    )
                except ValueError:
                    w_pa_c.append(0.5)
            if w55_clean_mask is not None and len(w55_clean_mask) == len(lg_w55):
                m_c = w55_clean_mask[st_w:en_w]
                if np.any(m_c):
                    lg_cl = lg_wc[m_c]
                    wc_pool.append(float(np.mean(lg_cl > thr_pool)))
                    try:
                        wc_pa.append(
                            float(roc_auc_score(np.r_[np.ones(len(lg_cl), dtype=np.int32), np.zeros(len(nat_s), dtype=np.int32)], np.r_[lg_cl, nat_s], max_fpr=0.02))
                        )
                    except ValueError:
                        wc_pa.append(0.5)
        if w_pa_c:
            w_cb_pauc2 = float(np.mean(w_pa_c))
        if wc_pool:
            w_clean_pool = float(np.mean(wc_pool))
            w_clean_cb_pauc2 = float(np.mean(wc_pa))

    pt["pb_cb_pauc2"] = pb_cb_pauc2
    pt["w55_pauc2"] = w_pauc2
    pt["w55_cb_pauc2"] = w_cb_pauc2
    pt["w55_clean_cb_pauc2"] = w_clean_cb_pauc2
    pt["w55_clean_cb_pool"] = w_clean_pool
    return pt


def run_v27_pipeline(args: argparse.Namespace, esm_loader_fn: Any = None) -> Dict[str, Any]:
    if args.lora_subworker_pt:
        b = torch.load(args.lora_subworker_pt, map_location="cpu", weights_only=False)
        sub_args = argparse.Namespace(**b["args_dict"])
        dev_sub = "cpu" if b.get("force_cpu") else ("cuda:0" if torch.cuda.is_available() else str(sub_args.device))
        res = _run_v27_arm_job(
            arm_dict=b["arm_dict"],
            prep_sd=b["prep_sd"],
            init_head_sd=b["init_head_sd"],
            init_tau_nat=b["init_tau_nat"],
            init_oob_nat_logits=b.get("init_oob_nat_logits"),
            init_oob_metrics=b.get("init_oob_metrics", {}),
            view_specs=b["view_specs"],
            pn_view_indices=b["pn_view_indices"],
            pn_labels=b["pn_labels"],
            pn_weights=b["pn_weights"],
            pn_strata=b.get("pn_strata"),
            pn_half_ids=b.get("pn_half_ids"),
            pn_pairs=b.get("pn_pairs"),
            pn_pair_neg_weights=b.get("pn_pair_neg_weights"),
            oob_val_nat_idx=b["oob_val_nat_idx"],
            oob_val_nat_strata=b["oob_val_nat_strata"],
            oob_val_syn_idx=b["oob_val_syn_idx"],
            oob_val_syn_cell_ids=b["oob_val_syn_cell_ids"],
            oob_val_syn_is_hard=b["oob_val_syn_is_hard"],
            eval_global=b["eval_global"],
            args=sub_args,
            device=dev_sub,
            disp_dev=b["disp_dev"],
            seed_offset=b["seed_offset"],
            label_tag=b["label_tag"],
            esm_loader_fn=esm_loader_fn,
        )
        torch.save(res, b["out_path"])
        return {}

    t_start = time.time()
    is_worker = bool(args.worker_task_json)
    if is_worker:
        task_spec_init = json.loads(Path(args.worker_task_json).read_text(encoding="utf-8"))
        if "args_dict" in task_spec_init:
            merged_d = {**task_spec_init["args_dict"], "worker_task_json": args.worker_task_json}
            args = argparse.Namespace(**merged_d)
    else:
        task_spec_init = None

    nat_fasta_path = base.resolve_default_natural_fasta(args.natural_fasta)
    wave5_dir = Path(args.wave5_dir) if args.wave5_dir else None
    if wave5_dir is not None and not wave5_dir.is_absolute():
        wave5_dir = REPO_ROOT / wave5_dir
    wave55_dir = Path(args.wave55_dir) if args.wave55_dir else None
    if wave55_dir is not None and not wave55_dir.is_absolute():
        wave55_dir = REPO_ROOT / wave55_dir
    aux_nat_path = v26.resolve_aux_natural_fasta(args.aux_natural_fasta)
    wave6_dir = v26.resolve_wave6_dir(args.wave6_dir)
    wave7_dir_arg = getattr(args, "wave7_dir", None)
    wave7_dir: Optional[Path] = None
    if wave7_dir_arg and str(wave7_dir_arg).strip():
        wave7_dir = Path(wave7_dir_arg)
        if not wave7_dir.is_absolute():
            wave7_dir = REPO_ROOT / wave7_dir
        if not wave7_dir.is_dir():
            raise FileNotFoundError(f"--wave7-dir not found: {wave7_dir}")
    wave71_dir_arg = getattr(args, "wave71_dir", None)
    wave71_dir: Optional[Path] = None
    if wave71_dir_arg and str(wave71_dir_arg).strip():
        wave71_dir = Path(wave71_dir_arg)
        if not wave71_dir.is_absolute():
            wave71_dir = REPO_ROOT / wave71_dir
        if not wave71_dir.is_dir():
            raise FileNotFoundError(f"--wave71-dir not found: {wave71_dir}")

    w7_pm_manifest_arg = getattr(args, "w7_protmamba_keep_manifest", None)
    w7_pm_manifest_p: Optional[Path] = None
    if w7_pm_manifest_arg and str(w7_pm_manifest_arg).strip():
        w7_pm_manifest_p = Path(w7_pm_manifest_arg)
        if not w7_pm_manifest_p.is_absolute():
            w7_pm_manifest_p = REPO_ROOT / w7_pm_manifest_p
    w71_zc_manifest_arg = getattr(args, "w71_zymctrl_keep_manifest", None)
    w71_zc_manifest_p: Optional[Path] = None
    if w71_zc_manifest_arg and str(w71_zc_manifest_arg).strip():
        w71_zc_manifest_p = Path(w71_zc_manifest_arg)
        if not w71_zc_manifest_p.is_absolute():
            w71_zc_manifest_p = REPO_ROOT / w71_zc_manifest_p

    caps_by_stratum, fallback_cap = v26.parse_aux_nat_caps(args.aux_nat_caps, args.aux_nat_fallback_cap)

    with (contextlib.redirect_stdout(_io.StringIO()) if is_worker else contextlib.nullcontext()):
        cells, nat = base.load_pertoken_benchmark_sequences(nat_fasta_path, wave5_dir=wave5_dir)
        clean_names = list(cells.keys())
        dropped_w3 = base.filter_wave3_near_nat_90(cells)
        n_clean_syn_check = sum(len(cells[n].seqs) for n in clean_names)
        print(
            f"[CleanPool] {len(clean_names)} clean synthetic cells "
            f"({n_clean_syn_check} seqs, dropped_w3={dropped_w3}) + {len(nat.seqs)} naturals",
            flush=True,
        )
        seen_locked = set(nat.seqs)
        for cd in cells.values():
            seen_locked.update(cd.seqs)

        w55_pools = base.load_wave55_auxiliary_pool(
            wave55_dir, cells, holdout_frac=args.wave55_holdout_frac, extra_seen=seen_locked
        )
        w55_cell_names = [c for _, c, _ in base.WAVE55_AUX_SPECS if c in w55_pools]

        seen_plus_w55 = set(seen_locked)
        for wp in w55_pools.values():
            seen_plus_w55.update(wp.mine_seqs)
            seen_plus_w55.update(wp.eval_seqs)

        aux_nat_pools = (
            v26.load_aux_natural_mining_pool_v26(
                aux_nat_path,
                caps_by_stratum=caps_by_stratum,
                fallback_cap=fallback_cap,
                extra_seen=seen_plus_w55,
            )
            if w55_pools
            else {}
        )
        aux_nat_strata_names = list(aux_nat_pools.keys())

        seen_plus_aux = set(seen_plus_w55)
        for ap in aux_nat_pools.values():
            seen_plus_aux.update(ap.seqs)

        wave6_pools = v26.load_wave6_training_pool(
            wave6_dir,
            cells=cells,
            cap_per_cell=args.wave6_cap_per_cell,
            extra_seen=seen_plus_aux,
        )
        wave6_cell_names = list(wave6_pools.keys())

        seen_plus_w6 = set(seen_plus_aux)
        for w6p in wave6_pools.values():
            seen_plus_w6.update(w6p.mine_seqs)

        w7_keep_map = load_ql_keep_manifest(w7_pm_manifest_p, default_cells=("protmamba_qlfix",))
        wave7_pools = load_extra_wave_training_pool(
            wave7_dir,
            cells=cells,
            wave_tag="Wave7",
            cap_per_cell=0,
            extra_seen=seen_plus_w6,
            keep_shas_by_cell=w7_keep_map,
        )
        wave7_cell_names = list(wave7_pools.keys())

        seen_plus_w7 = set(seen_plus_w6)
        for w7p in wave7_pools.values():
            seen_plus_w7.update(w7p.mine_seqs)

        w71_keep_map = load_ql_keep_manifest(
            w71_zc_manifest_p, default_cells=("zymctrl_base", "zymctrl_fulldist")
        )
        wave71_pools = load_extra_wave_training_pool(
            wave71_dir,
            cells=cells,
            wave_tag="Wave71",
            cap_per_cell=0,
            extra_seen=seen_plus_w7,
            keep_shas_by_cell=w71_keep_map,
        )
        wave71_cell_names = list(wave71_pools.keys())

    # Assemble `all_seqs` with exact prefix parity (`nat.seqs` -> `cells` -> `w55_pools`) so `global_idx`
    # matches `oof_predictions_v2_{4,5,6}.tsv` AND `wave55_stress_predictions_v2_{4,5,6}.tsv` byte-for-byte!
    all_seqs: List[str] = list(nat.seqs)
    nat_global_idx = np.arange(len(nat.seqs), dtype=np.int64)
    nat_strata_ids_all = np.array([V27_STRATUM_TO_ID.get(str(st), -1) for st in nat.strata], dtype=np.int64)
    cell_global_offsets: Dict[str, np.ndarray] = {}
    cur = len(all_seqs)
    for name in clean_names:
        s_list = cells[name].seqs
        cell_global_offsets[name] = np.arange(cur, cur + len(s_list), dtype=np.int64)
        all_seqs.extend(s_list)
        cur += len(s_list)
    n_locked_benchmark = cur

    w55_mine_offsets: Dict[str, np.ndarray] = {}
    w55_eval_offsets: Dict[str, np.ndarray] = {}
    for cname in w55_cell_names:
        wp = w55_pools[cname]
        w55_mine_offsets[cname] = np.arange(cur, cur + len(wp.mine_seqs), dtype=np.int64)
        all_seqs.extend(wp.mine_seqs)
        cur += len(wp.mine_seqs)
        w55_eval_offsets[cname] = np.arange(cur, cur + len(wp.eval_seqs), dtype=np.int64)
        all_seqs.extend(wp.eval_seqs)
        cur += len(wp.eval_seqs)

    w55_all_eval_global = (
        np.concatenate([w55_eval_offsets[c] for c in w55_cell_names if len(w55_eval_offsets[c]) > 0])
        if w55_cell_names
        else np.empty(0, dtype=np.int64)
    )

    aux_nat_offsets: Dict[str, np.ndarray] = {}
    for st_n in aux_nat_strata_names:
        ap = aux_nat_pools[st_n]
        aux_nat_offsets[st_n] = np.arange(cur, cur + len(ap.seqs), dtype=np.int64)
        all_seqs.extend(ap.seqs)
        cur += len(ap.seqs)

    wave6_offsets: Dict[str, np.ndarray] = {}
    for cname in wave6_cell_names:
        w6p = wave6_pools[cname]
        wave6_offsets[cname] = np.arange(cur, cur + len(w6p.mine_seqs), dtype=np.int64)
        all_seqs.extend(w6p.mine_seqs)
        cur += len(w6p.mine_seqs)

    # Append Wave-7 and Wave-7.1 strictly AFTER wave6_pools so exact `nat -> cells -> w55 -> aux -> wave6`
    # prefix parity (`global_idx`) matches v2.4-v2.7 TSVs byte-for-byte!
    wave7_offsets: Dict[str, np.ndarray] = {}
    for cname in wave7_cell_names:
        w7p = wave7_pools[cname]
        wave7_offsets[cname] = np.arange(cur, cur + len(w7p.mine_seqs), dtype=np.int64)
        all_seqs.extend(w7p.mine_seqs)
        cur += len(w7p.mine_seqs)

    wave71_offsets: Dict[str, np.ndarray] = {}
    for cname in wave71_cell_names:
        w71p = wave71_pools[cname]
        wave71_offsets[cname] = np.arange(cur, cur + len(w71p.mine_seqs), dtype=np.int64)
        all_seqs.extend(w71p.mine_seqs)
        cur += len(w71p.mine_seqs)

    # Strict `aux_v26` exclusions (borderline hits caught at `--max-seqs 5000`), without shifting `global_idx`!
    aux26_excl_shas: set[str] = set()
    aux26_excl_arg = getattr(args, "aux_v26_strict_excl_tsv", None)
    if aux26_excl_arg and aux_nat_path is not None:
        aux26_excl_p = Path(aux26_excl_arg)
        if not aux26_excl_p.is_absolute():
            aux26_excl_p = REPO_ROOT / aux26_excl_p
        aux26_excl_shas = load_aux_v26_strict_exclusion_shas(aux26_excl_p, aux_nat_path)

    aux_nat_offsets_clean: Dict[str, np.ndarray] = {}
    n_drop_aux26_strict = 0
    for st_n in aux_nat_strata_names:
        offs_a = aux_nat_offsets[st_n]
        if aux26_excl_shas:
            keep_a = np.array([seq_sha256(all_seqs[int(g)]) not in aux26_excl_shas for g in offs_a], dtype=bool)
            n_drop_aux26_strict += int(np.sum(~keep_a))
            aux_nat_offsets_clean[st_n] = offs_a[keep_a]
        else:
            aux_nat_offsets_clean[st_n] = offs_a
    if not is_worker and n_drop_aux26_strict > 0:
        print(
            f"[AuxV26Hygiene] Excluded {n_drop_aux26_strict} borderline AuxNatV26 sequences via strict exclusions TSV (global_idx preserved).",
            flush=True,
        )

    # Optional fold-safe 1:1 matched-family natural catalog (appends net-new naturals AFTER wave6_pools so
    # `nat.seqs` -> `cells` -> `w55_pools` -> `aux_nat_pools` -> `wave6_pools` prefix parity is 100% preserved!)
    matched_family_catalog: Optional[MatchedFamilyCatalog] = None
    mf_pairs_arg = getattr(args, "matched_family_pairs_tsv", None)
    if mf_pairs_arg:
        mf_pairs_p = Path(mf_pairs_arg)
        if not mf_pairs_p.is_absolute():
            mf_pairs_p = REPO_ROOT / mf_pairs_p
        mf_nat_arg = getattr(args, "matched_family_nat_fasta", None)
        mf_nat_p: Optional[Path] = None
        if mf_nat_arg:
            mf_nat_p = Path(mf_nat_arg)
            if not mf_nat_p.is_absolute():
                mf_nat_p = REPO_ROOT / mf_nat_p
        matched_family_catalog = load_matched_family_catalog(mf_pairs_p, mf_nat_p)
        assert matched_family_catalog is not None

        w55_holdout_seq_set_mf = {all_seqs[int(gi)] for gi in w55_all_eval_global}
        seq_to_aux_global: Dict[str, int] = {}
        for st_n in aux_nat_strata_names:
            for g_a in aux_nat_offsets_clean[st_n]:
                seq_to_aux_global.setdefault(all_seqs[int(g_a)], int(g_a))

        n_mf_reused_aux = 0
        n_mf_appended = 0
        for n_sha in sorted(matched_family_catalog.nat_sha_to_seq.keys()):
            n_seq = matched_family_catalog.nat_sha_to_seq[n_sha]
            assert n_seq not in seen_locked, f"Matched-family natural {n_sha[:12]} overlapped locked benchmark!"
            assert n_seq not in w55_holdout_seq_set_mf, f"Matched-family natural {n_sha[:12]} overlapped W5.5 holdout!"
            if n_seq in seq_to_aux_global:
                matched_family_catalog.nat_sha_to_global[n_sha] = seq_to_aux_global[n_seq]
                n_mf_reused_aux += 1
            else:
                matched_family_catalog.nat_sha_to_global[n_sha] = cur
                all_seqs.append(n_seq)
                cur += 1
                n_mf_appended += 1
        if not is_worker:
            print(
                f"[MatchedFamily] Loaded {len(matched_family_catalog.syn_sha_to_nat_sha):,} clean (syn->nat) pairs -> "
                f"{len(matched_family_catalog.nat_sha_to_global):,} unique naturals "
                f"({n_mf_reused_aux:,} reused from aux_v26, {n_mf_appended:,} appended after wave6) | "
                f"colliding_syn={len(matched_family_catalog.colliding_syn_shas):,} "
                f"(drop={bool(getattr(args, 'matched_family_drop_colliding_syn', False))}) | "
                f"w55h_parents_blocked={len(matched_family_catalog.w55_holdout_nat_shas):,}",
                flush=True,
            )

    # Bidirectional W5.5 hold-out hygiene:
    #   (a) Load `<25%-ID` hold-out cleanliness masks (cov80 & cov50)
    #   (b) Filter out W5.5-mine & Wave-6 training candidates hitting W5.5 hold-out at `>=25%-ID`
    #       WITHOUT modifying `all_seqs` or `global_idx`!
    w55_manifest_p = Path(args.w55_clean_manifest) if args.w55_clean_manifest else None
    if w55_manifest_p is not None and not w55_manifest_p.is_absolute():
        w55_manifest_p = REPO_ROOT / w55_manifest_p
    w55_clean_mask_cov80, w55_clean_mask_cov50 = load_w55_holdout_clean_masks(
        w55_manifest_p, all_seqs, w55_all_eval_global
    )

    w55_train_excl_shas: set[str] = set()
    if bool(args.filter_train_against_w55_holdout) and args.w55_train_excl_tsv:
        excl_p = Path(args.w55_train_excl_tsv)
        if not excl_p.is_absolute():
            excl_p = REPO_ROOT / excl_p
        w55_train_excl_shas = load_w55_train_leak_exclusions(excl_p)

    w55_mine_offsets_clean: Dict[str, np.ndarray] = {}
    n_drop_w55_leak = 0
    for c in w55_cell_names:
        offs = w55_mine_offsets[c]
        if w55_train_excl_shas:
            keep = np.array([seq_sha256(all_seqs[int(g)]) not in w55_train_excl_shas for g in offs], dtype=bool)
            n_drop_w55_leak += int(np.sum(~keep))
            w55_mine_offsets_clean[c] = offs[keep]
        else:
            w55_mine_offsets_clean[c] = offs

    wave6_offsets_clean: Dict[str, np.ndarray] = {}
    n_drop_w6_leak = 0
    for c in wave6_cell_names:
        offs = wave6_offsets[c]
        if w55_train_excl_shas:
            keep = np.array([seq_sha256(all_seqs[int(g)]) not in w55_train_excl_shas for g in offs], dtype=bool)
            n_drop_w6_leak += int(np.sum(~keep))
            wave6_offsets_clean[c] = offs[keep]
        else:
            wave6_offsets_clean[c] = offs

    wave7_offsets_clean: Dict[str, np.ndarray] = {}
    n_drop_w7_leak = 0
    for c in wave7_cell_names:
        offs = wave7_offsets[c]
        if w55_train_excl_shas:
            keep = np.array([seq_sha256(all_seqs[int(g)]) not in w55_train_excl_shas for g in offs], dtype=bool)
            n_drop_w7_leak += int(np.sum(~keep))
            wave7_offsets_clean[c] = offs[keep]
        else:
            wave7_offsets_clean[c] = offs

    wave71_offsets_clean: Dict[str, np.ndarray] = {}
    n_drop_w71_leak = 0
    for c in wave71_cell_names:
        offs = wave71_offsets[c]
        if w55_train_excl_shas:
            keep = np.array([seq_sha256(all_seqs[int(g)]) not in w55_train_excl_shas for g in offs], dtype=bool)
            n_drop_w71_leak += int(np.sum(~keep))
            wave71_offsets_clean[c] = offs[keep]
        else:
            wave71_offsets_clean[c] = offs

    if not is_worker and (
        n_drop_w55_leak > 0
        or n_drop_w6_leak > 0
        or n_drop_w7_leak > 0
        or n_drop_w71_leak > 0
        or w55_clean_mask_cov80 is not None
    ):
        c80_str = (
            f"{int(np.sum(w55_clean_mask_cov80))}/{len(w55_clean_mask_cov80)} clean_cov80"
            if w55_clean_mask_cov80 is not None
            else "manifest=n/a"
        )
        w7_excl_s = f", wave7={n_drop_w7_leak}, wave71={n_drop_w71_leak}" if (wave7_pools or wave71_pools) else ""
        print(
            f"[W55Hygiene] Hold-out: {c80_str} | Train exclusions dropped: w55_mine={n_drop_w55_leak}, wave6={n_drop_w6_leak}{w7_excl_s}",
            flush=True,
        )

    w55_holdout_seq_set = {all_seqs[int(gi)] for gi in w55_all_eval_global}
    for w_lbl, w_pools_chk in (("Wave-6", wave6_pools), ("Wave-7", wave7_pools), ("Wave-7.1", wave71_pools)):
        if w_pools_chk:
            w_seq_set = {s for wp_c in w_pools_chk.values() for s in wp_c.mine_seqs}
            assert w_seq_set.isdisjoint(seen_locked), f"{w_lbl} sequence overlapped locked benchmark sequences!"
            assert w_seq_set.isdisjoint(w55_holdout_seq_set), f"{w_lbl} sequence overlapped W5.5 holdout sequences!"

    N_FOLDS = int(args.n_folds)
    selected_folds = (
        [int(x.strip()) for x in args.folds.split(",") if x.strip()]
        if args.folds
        else list(range(N_FOLDS))
    )
    for fi_chk in selected_folds:
        if not (0 <= fi_chk < N_FOLDS):
            raise ValueError(f"--folds index {fi_chk} out of range 0..{N_FOLDS - 1}")

    nat_folds = base.get_nat_folds(nat, n_folds=N_FOLDS, seed=SEED)
    syn_folds = base.per_cell_folds(cells, clean_names, n_folds=N_FOLDS, seed=SEED)
    strata = np.array(nat.strata)
    has_excised_domains = "Excised_Domains" in nat.stratum_indices

    raw_cache_dir = Path(args.raw_cache_dir)
    work_dir = raw_cache_dir.parent / "_v27_worker_tasks"
    work_dir.mkdir(parents=True, exist_ok=True)

    if args.gpu_slots:
        worker_slots = [s.strip() for s in args.gpu_slots.split(",") if s.strip()]
        extract_devs = list(dict.fromkeys(worker_slots))
    elif str(args.device).startswith("cuda") and torch.cuda.is_available():
        n_gpus = torch.cuda.device_count()
        extract_devs = (
            [f"cuda:{i}" for i in range(max(1, min(args.num_gpus, n_gpus)))]
            if args.num_gpus > 0
            else [f"cuda:{i}" for i in range(max(1, n_gpus))]
        )
        worker_slots = list(extract_devs)
    else:
        extract_devs = [args.device]
        worker_slots = [args.device]

    arm_specs = build_v27_arm_specs(args)

    def _compute_wave6_view_set(crop_map: Optional[np.ndarray]) -> set[int]:
        extra_parts: List[np.ndarray] = []
        for off_dict, c_names in (
            (wave6_offsets, wave6_cell_names),
            (wave7_offsets, wave7_cell_names),
            (wave71_offsets, wave71_cell_names),
        ):
            for c in c_names:
                if len(off_dict[c]) > 0:
                    extra_parts.append(off_dict[c])
        if not extra_parts:
            return set()
        w6_all_g = np.concatenate(extra_parts)
        w6_crops = crop_map[w6_all_g][crop_map[w6_all_g] >= 0] if crop_map is not None else np.empty(0, dtype=np.int64)
        return set(int(x) for x in np.concatenate([w6_all_g, w6_crops]).tolist())

    def _unselected_partb_by_cell(
        allowed_cells: Sequence[str],
        tr_sub_map: Optional[Dict[str, np.ndarray]],
        picked_syn_global: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        picked_set = set(int(x) for x in picked_syn_global.tolist())
        out_u: Dict[str, np.ndarray] = {}
        for cname in allowed_cells:
            cand_g = cell_global_offsets[cname][tr_sub_map[cname]] if tr_sub_map is not None else cell_global_offsets[cname]
            rem = np.array([int(g) for g in cand_g if int(g) not in picked_set], dtype=np.int64)
            if len(rem) > 0:
                out_u[cname] = rem
        return out_u

    def _anchor_counts_by_cell(anchor_syn_global: np.ndarray) -> Dict[str, int]:
        anc_set = set(int(x) for x in anchor_syn_global.tolist())
        return {cname: int(sum(1 for g in cell_global_offsets[cname] if int(g) in anc_set)) for cname in clean_names}

    def _anchor_syn_by_cell_map(anchor_syn_global: np.ndarray) -> Dict[str, np.ndarray]:
        anc_set = set(int(x) for x in anchor_syn_global.tolist())
        out_m: Dict[str, np.ndarray] = {}
        for cname in clean_names:
            arr_c = np.array([int(g) for g in cell_global_offsets[cname] if int(g) in anc_set], dtype=np.int64)
            if len(arr_c) > 0:
                out_m[cname] = arr_c
        return out_m

    def _build_elig_dicts(
        fold_scale: float,
        exclude_arch: Optional[str] = None,
        anchor_counts_by_cell: Optional[Dict[str, int]] = None,
        exclude_arches: Optional[set[str]] = None,
        exclude_conds: Optional[set[str]] = None,
    ) -> Tuple[
        Dict[str, Tuple[np.ndarray, int]],
        Optional[Dict[str, Tuple[np.ndarray, int]]],
        Dict[str, Tuple[np.ndarray, int]],
        Dict[str, Tuple[np.ndarray, int]],
        Optional[Dict[str, Tuple[np.ndarray, int]]],
    ]:
        ex_arches_eff: set[str] = set(exclude_arches or set())
        if exclude_arch is not None:
            ex_arches_eff.add(exclude_arch)
        ex_conds_eff: set[str] = set(exclude_conds or set())

        def _is_excluded(cname_x: str, arch_x: str) -> bool:
            cond_x = cells[cname_x].spec.conditioning if cname_x in cells else ""
            return cell_matches_holdout(arch_x, cond_x, ex_arches_eff, ex_conds_eff)

        # Keep v2.2 baseline split on unfiltered offsets for exact reference correlation parity
        w55_v22 = {
            c: (w55_mine_offsets[c], max(1, int(round(w55_pools[c].mined_cap_full * fold_scale))))
            for c in w55_cell_names
            if not _is_excluded(c, w55_pools[c].arch)
        }
        v22_cap = max(1, int(round(float(args.aux_nat_v22_cap_per_stratum) * fold_scale)))
        aux_v22 = (
            {s: (aux_nat_offsets[s], v22_cap) for s in aux_nat_strata_names if s in base.AUX_NAT_STRATA_ORDER}
            if aux_nat_pools
            else None
        )
        if aux_v22 is not None and not aux_v22:
            aux_v22 = {s: (aux_nat_offsets[s], v22_cap) for s in aux_nat_strata_names}

        w55_active = [c for c in w55_cell_names if not _is_excluded(c, w55_pools[c].arch)]
        extra_syn_clean_by_cell: Dict[str, np.ndarray] = {}
        for c in clean_names:
            if _is_excluded(c, cells[c].spec.arch):
                continue
            parts_c: List[np.ndarray] = []
            if c in wave6_offsets_clean and len(wave6_offsets_clean[c]) > 0:
                parts_c.append(wave6_offsets_clean[c])
            if c in wave7_offsets_clean and len(wave7_offsets_clean[c]) > 0:
                parts_c.append(wave7_offsets_clean[c])
            if c in wave71_offsets_clean and len(wave71_offsets_clean[c]) > 0:
                parts_c.append(wave71_offsets_clean[c])
            if parts_c:
                extra_syn_clean_by_cell[c] = parts_c[0] if len(parts_c) == 1 else np.concatenate(parts_c)
        w6_active = list(extra_syn_clean_by_cell.keys())

        uncap_pools = bool(getattr(args, "v27_disable_syn_cell_caps", False)) or bool(
            getattr(args, "v27_decouple_caps_and_grad", True)
        )
        if not uncap_pools:
            w55_caps_7, w6_caps_7 = compute_v27_syn_cell_budgets(
                w55_avail_by_cell={c: len(w55_mine_offsets_clean[c]) for c in w55_active},
                w6_avail_by_cell={c: len(extra_syn_clean_by_cell[c]) for c in w6_active},
                anchor_counts_by_cell=anchor_counts_by_cell or {},
                fold_scale=fold_scale,
                total_caps_full=DEFAULT_V27_SYN_CELL_TOTAL_CAPS_FULL,
                w55_oob_frac=float(args.oob_val_w55_frac),
                w6_cli_cap_per_cell=int(args.wave6_cap_per_cell),
            )
            w55_v27 = {c: (w55_mine_offsets_clean[c], int(w55_caps_7.get(c, 0))) for c in w55_active}
            w6_v27 = {c: (extra_syn_clean_by_cell[c], int(w6_caps_7.get(c, 0))) for c in w6_active}
        else:
            w55_v27 = {c: (w55_mine_offsets_clean[c], len(w55_mine_offsets_clean[c])) for c in w55_active}
            w6_v27 = {
                c: (
                    extra_syn_clean_by_cell[c],
                    min(len(extra_syn_clean_by_cell[c]), max(1, int(round(args.wave6_cap_per_cell * fold_scale))))
                    if args.wave6_cap_per_cell > 0
                    else len(extra_syn_clean_by_cell[c]),
                )
                for c in w6_active
            }

        aux_v27 = (
            {
                s: (aux_nat_offsets_clean[s], max(1, int(round(aux_nat_pools[s].mined_cap_full * fold_scale))))
                for s in aux_nat_strata_names
            }
            if aux_nat_pools
            else None
        )
        return w55_v22, aux_v22, w55_v27, w6_v27, aux_v27

    def _eval_parent_nat_shas_for(eval_syn_arrays: Sequence[np.ndarray]) -> set[str]:
        if matched_family_catalog is None:
            return set()
        out_p: set[str] = set(matched_family_catalog.w55_holdout_nat_shas)
        for arr_s in eval_syn_arrays:
            for g_s in arr_s:
                s_sha = seq_sha256(all_seqs[int(g_s)])
                n_sha = matched_family_catalog.all_syn_sha_to_nat_sha.get(s_sha)
                if n_sha:
                    out_p.add(n_sha)
                t_key = matched_family_catalog.all_syn_sha_to_tmpl.get(s_sha)
                if t_key is not None:
                    out_p.update(matched_family_catalog.tmpl_to_nat_shas.get(t_key, set()))
        return out_p

    def _execute_split_task(
        task_spec: Dict[str, Any],
        rc: base.RawTokenCache,
        embs_arr: np.ndarray,
        vspecs: Sequence[Tuple[str, str, int]],
        run_args: argparse.Namespace,
        dev_w: str,
        disp_dev: str,
        out_npz: Path,
        par_slots: Optional[Sequence[str]] = None,
        release_raw_cache_fn: Optional[Callable[[], None]] = None,
        l12_rc: Optional[l12c.L12TokenCache] = None,
    ) -> None:
        kind = task_spec["kind"]
        crop_map = rc.crop_view_of
        all_w6_views = _compute_wave6_view_set(crop_map)
        fold_scale_cv = (N_FOLDS - 1) / float(N_FOLDS)

        if kind == "partb_fold":
            fi = int(task_spec["fold"])
            nat_tr, nat_te = nat_folds[fi]
            rng_f = np.random.RandomState(SEED + 7 * fi)
            tr_sub = {n: syn_folds[n][fi][0] for n in clean_names}
            syn_tr_global = base.sample_weighted_cell_indices(
                clean_names, cells, cell_global_offsets, 0, rng_f,
                subset_indices=tr_sub, sampling_mode="tiered", n_folds=N_FOLDS,
            )
            unsel_pb = _unselected_partb_by_cell(clean_names, tr_sub, syn_tr_global)
            tr_global = np.concatenate([syn_tr_global, nat_global_idx[nat_tr]])
            y_tr = np.r_[np.ones(len(syn_tr_global)), np.zeros(len(nat_tr))]

            syn_te_all_global = np.concatenate([cell_global_offsets[n][syn_folds[n][fi][1]] for n in clean_names])
            syn_te_crops = crop_map[syn_te_all_global][crop_map[syn_te_all_global] >= 0] if crop_map is not None else np.empty(0, dtype=np.int64)
            nat_te_crops = crop_map[nat_global_idx[nat_te]][crop_map[nat_global_idx[nat_te]] >= 0] if crop_map is not None else np.empty(0, dtype=np.int64)
            w55_ev_crops = (
                crop_map[w55_all_eval_global][crop_map[w55_all_eval_global] >= 0]
                if (crop_map is not None and len(w55_all_eval_global) > 0)
                else np.empty(0, dtype=np.int64)
            )
            forbidden_te = set(
                np.concatenate([syn_te_all_global, nat_global_idx[nat_te], syn_te_crops, nat_te_crops, w55_all_eval_global, w55_ev_crops]).tolist()
            )
            eval_and_tr = np.concatenate(
                [syn_te_all_global, nat_global_idx[nat_te], nat_global_idx[nat_tr], syn_te_crops, nat_te_crops, w55_all_eval_global]
            )
            w55_v22, aux_v22, w55_v27, w6_v27, aux_v27 = _build_elig_dicts(
                fold_scale_cv, exclude_arch=None, anchor_counts_by_cell=_anchor_counts_by_cell(syn_tr_global)
            )
            fold_eval_parents = _eval_parent_nat_shas_for([syn_te_all_global, w55_all_eval_global])
            lg_dict, meta = fit_and_eval_v27_split(
                raw_cache=rc,
                embs_trim_all=embs_arr,
                all_seqs=all_seqs,
                view_specs=vspecs,
                nat_global_idx=nat_global_idx,
                nat_strata_ids_all=nat_strata_ids_all,
                nat_tr_local=nat_tr,
                tr_global_base=tr_global,
                y_tr_base=y_tr,
                anchor_syn_global=syn_tr_global,
                unselected_partb_tr_by_cell=unsel_pb,
                eval_global=eval_and_tr,
                w55_elig_v22=w55_v22,
                aux_elig_v22=aux_v22,
                w55_elig_v27=w55_v27,
                wave6_elig_v27=w6_v27,
                aux_elig_v27=aux_v27,
                all_wave6_views=all_w6_views,
                forbidden_test_views=forbidden_te,
                args=run_args,
                split_device=dev_w,
                seed_offset=fi,
                label_tag=f"PartB-Fold{fi}",
                esm_loader_fn=esm_loader_fn,
                display_device=disp_dev,
                parallel_arm_slots=par_slots,
                work_dir=work_dir,
                release_raw_cache_fn=release_raw_cache_fn,
                l12_cache=l12_rc,
                anchor_syn_by_cell=_anchor_syn_by_cell_map(syn_tr_global),
                matched_family_catalog=matched_family_catalog,
                fold_eval_parent_nat_shas=fold_eval_parents,
            )
            torch.save({"logits": lg_dict, "meta": meta}, out_npz)

        elif kind == "mini_loao":
            held_arch = str(task_spec["arch"])
            fi = int(task_spec.get("fold", 0))
            nat_tr, nat_te = nat_folds[fi]
            tr_cells = [n for n in clean_names if cells[n].spec.arch != held_arch]
            te_cells = [n for n in clean_names if cells[n].spec.arch == held_arch]
            rng_l = np.random.RandomState(SEED + 100 * fi)
            tr_sub = {n: syn_folds[n][fi][0] for n in tr_cells}
            syn_tr_global = base.sample_weighted_cell_indices(
                tr_cells, cells, cell_global_offsets, 0, rng_l,
                subset_indices=tr_sub, sampling_mode="tiered", n_folds=N_FOLDS,
            )
            unsel_pb = _unselected_partb_by_cell(tr_cells, tr_sub, syn_tr_global)
            tr_global = np.concatenate([syn_tr_global, nat_global_idx[nat_tr]])
            y_tr = np.r_[np.ones(len(syn_tr_global)), np.zeros(len(nat_tr))]
            syn_te_global = np.concatenate([cell_global_offsets[c][syn_folds[c][fi][1]] for c in te_cells])
            te_w55_cells = [
                c for c in w55_cell_names if w55_pools[c].arch == held_arch and len(w55_eval_offsets[c]) > 0
            ]
            w55_te_global = (
                np.concatenate([w55_eval_offsets[c] for c in te_w55_cells])
                if te_w55_cells
                else np.empty(0, dtype=np.int64)
            )
            eval_global = np.concatenate([syn_te_global, nat_global_idx[nat_te], w55_te_global])

            forb_parts: List[np.ndarray] = [
                np.concatenate([cell_global_offsets[c] for c in te_cells]),
                nat_global_idx[nat_te],
            ]
            for c in w55_cell_names:
                if w55_pools[c].arch == held_arch:
                    forb_parts.append(w55_mine_offsets[c])
                    forb_parts.append(w55_eval_offsets[c])
            for c in wave6_cell_names:
                if wave6_pools[c].arch == held_arch:
                    forb_parts.append(wave6_offsets[c])
            for c in wave7_cell_names:
                if wave7_pools[c].arch == held_arch:
                    forb_parts.append(wave7_offsets[c])
            for c in wave71_cell_names:
                if wave71_pools[c].arch == held_arch:
                    forb_parts.append(wave71_offsets[c])
            forb_canon = np.concatenate([p for p in forb_parts if len(p) > 0])
            forb_crops = (
                crop_map[forb_canon][crop_map[forb_canon] >= 0]
                if (crop_map is not None and len(forb_canon) > 0)
                else np.empty(0, dtype=np.int64)
            )
            forbidden_l = set(int(x) for x in np.concatenate([forb_canon, forb_crops]).tolist())

            w55_v22, aux_v22, w55_v27, w6_v27, aux_v27 = _build_elig_dicts(
                fold_scale_cv, exclude_arch=held_arch, anchor_counts_by_cell=_anchor_counts_by_cell(syn_tr_global)
            )
            assert all(cells[c].spec.arch != held_arch for c in unsel_pb)
            assert all(w55_pools[c].arch != held_arch for c in w55_v27)
            assert all(cells[c].spec.arch != held_arch for c in w6_v27)

            loao_eval_parents = _eval_parent_nat_shas_for([forb_canon, w55_all_eval_global])
            lg_dict, meta = fit_and_eval_v27_split(
                raw_cache=rc,
                embs_trim_all=embs_arr,
                all_seqs=all_seqs,
                view_specs=vspecs,
                nat_global_idx=nat_global_idx,
                nat_strata_ids_all=nat_strata_ids_all,
                nat_tr_local=nat_tr,
                tr_global_base=tr_global,
                y_tr_base=y_tr,
                anchor_syn_global=syn_tr_global,
                unselected_partb_tr_by_cell=unsel_pb,
                eval_global=eval_global,
                w55_elig_v22=w55_v22,
                aux_elig_v22=aux_v22,
                w55_elig_v27=w55_v27,
                wave6_elig_v27=w6_v27,
                aux_elig_v27=aux_v27,
                all_wave6_views=all_w6_views,
                forbidden_test_views=forbidden_l,
                args=run_args,
                split_device=dev_w,
                seed_offset=200 + fi,
                label_tag=f"MiniLOAO-{held_arch}",
                esm_loader_fn=esm_loader_fn,
                display_device=disp_dev,
                parallel_arm_slots=par_slots,
                work_dir=work_dir,
                release_raw_cache_fn=release_raw_cache_fn,
                l12_cache=l12_rc,
                skip_v22_baseline=True,
                anchor_syn_by_cell=_anchor_syn_by_cell_map(syn_tr_global),
                matched_family_catalog=matched_family_catalog,
                fold_eval_parent_nat_shas=loao_eval_parents,
            )
            meta.pop("arms", None)
            for k_rm in list(meta.keys()):
                if k_rm.endswith("_state_dict") or k_rm.endswith("_state_dicts"):
                    meta.pop(k_rm, None)
            torch.save(
                {
                    "logits": lg_dict,
                    "meta": meta,
                    "te_cells": te_cells,
                    "te_w55_cells": te_w55_cells,
                    "n_nat_te": int(len(nat_te)),
                },
                out_npz,
            )

        elif kind == "group_holdout":
            h_name = str(task_spec["holdout_name"])
            ex_arches = set(str(a) for a in task_spec.get("exclude_arches", []))
            ex_conds = set(str(c) for c in task_spec.get("exclude_conds", []))
            fi = int(task_spec.get("fold", 0))
            h_idx = int(task_spec.get("holdout_idx", 0))
            nat_tr, nat_te = nat_folds[fi]

            def _h_excl(cname_x: str) -> bool:
                return cell_matches_holdout(cells[cname_x].spec.arch, cells[cname_x].spec.conditioning, ex_arches, ex_conds)

            tr_cells = [n for n in clean_names if not _h_excl(n)]
            te_cells = [n for n in clean_names if _h_excl(n)]
            rng_h = np.random.RandomState(SEED + 300 + 17 * h_idx + 100 * fi)
            tr_sub = {n: syn_folds[n][fi][0] for n in tr_cells}
            syn_tr_global = base.sample_weighted_cell_indices(
                tr_cells, cells, cell_global_offsets, 0, rng_h,
                subset_indices=tr_sub, sampling_mode="tiered", n_folds=N_FOLDS,
            )
            unsel_pb = _unselected_partb_by_cell(tr_cells, tr_sub, syn_tr_global)
            tr_global = np.concatenate([syn_tr_global, nat_global_idx[nat_tr]])
            y_tr = np.r_[np.ones(len(syn_tr_global)), np.zeros(len(nat_tr))]
            syn_te_global = np.concatenate([cell_global_offsets[c][syn_folds[c][fi][1]] for c in te_cells])
            te_w55_cells = [
                c for c in w55_cell_names if _h_excl(c) and len(w55_eval_offsets[c]) > 0
            ]
            w55_te_global = (
                np.concatenate([w55_eval_offsets[c] for c in te_w55_cells])
                if te_w55_cells
                else np.empty(0, dtype=np.int64)
            )
            eval_global = np.concatenate([syn_te_global, nat_global_idx[nat_te], w55_te_global])

            forb_parts: List[np.ndarray] = [
                np.concatenate([cell_global_offsets[c] for c in te_cells]),
                nat_global_idx[nat_te],
            ]
            for c in w55_cell_names:
                if _h_excl(c):
                    forb_parts.append(w55_mine_offsets[c])
                    forb_parts.append(w55_eval_offsets[c])
            for c in wave6_cell_names:
                if _h_excl(c):
                    forb_parts.append(wave6_offsets[c])
            for c in wave7_cell_names:
                if _h_excl(c):
                    forb_parts.append(wave7_offsets[c])
            for c in wave71_cell_names:
                if _h_excl(c):
                    forb_parts.append(wave71_offsets[c])
            forb_canon = np.concatenate([p for p in forb_parts if len(p) > 0])
            forb_crops = (
                crop_map[forb_canon][crop_map[forb_canon] >= 0]
                if (crop_map is not None and len(forb_canon) > 0)
                else np.empty(0, dtype=np.int64)
            )
            forbidden_h = set(int(x) for x in np.concatenate([forb_canon, forb_crops]).tolist())

            w55_v22, aux_v22, w55_v27, w6_v27, aux_v27 = _build_elig_dicts(
                fold_scale_cv,
                exclude_arches=ex_arches,
                exclude_conds=ex_conds,
                anchor_counts_by_cell=_anchor_counts_by_cell(syn_tr_global),
            )
            assert all(not _h_excl(c) for c in unsel_pb)
            assert all(not _h_excl(c) for c in w55_v27)
            assert all(not _h_excl(c) for c in w6_v27)

            gh_eval_parents = _eval_parent_nat_shas_for([forb_canon, w55_all_eval_global])
            lg_dict, meta = fit_and_eval_v27_split(
                raw_cache=rc,
                embs_trim_all=embs_arr,
                all_seqs=all_seqs,
                view_specs=vspecs,
                nat_global_idx=nat_global_idx,
                nat_strata_ids_all=nat_strata_ids_all,
                nat_tr_local=nat_tr,
                tr_global_base=tr_global,
                y_tr_base=y_tr,
                anchor_syn_global=syn_tr_global,
                unselected_partb_tr_by_cell=unsel_pb,
                eval_global=eval_global,
                w55_elig_v22=w55_v22,
                aux_elig_v22=aux_v22,
                w55_elig_v27=w55_v27,
                wave6_elig_v27=w6_v27,
                aux_elig_v27=aux_v27,
                all_wave6_views=all_w6_views,
                forbidden_test_views=forbidden_h,
                args=run_args,
                split_device=dev_w,
                seed_offset=300 + 10 * h_idx + fi,
                label_tag=f"Holdout-{h_name}",
                esm_loader_fn=esm_loader_fn,
                display_device=disp_dev,
                parallel_arm_slots=par_slots,
                work_dir=work_dir,
                release_raw_cache_fn=release_raw_cache_fn,
                l12_cache=l12_rc,
                skip_v22_baseline=True,
                anchor_syn_by_cell=_anchor_syn_by_cell_map(syn_tr_global),
                matched_family_catalog=matched_family_catalog,
                fold_eval_parent_nat_shas=gh_eval_parents,
            )
            meta.pop("arms", None)
            for k_rm in list(meta.keys()):
                if k_rm.endswith("_state_dict") or k_rm.endswith("_state_dicts"):
                    meta.pop(k_rm, None)
            torch.save(
                {
                    "logits": lg_dict,
                    "meta": meta,
                    "te_cells": te_cells,
                    "te_w55_cells": te_w55_cells,
                    "n_nat_te": int(len(nat_te)),
                    "exclude_arches": sorted(ex_arches),
                    "exclude_conds": sorted(ex_conds),
                },
                out_npz,
            )

        elif kind == "final_prod":
            rng_fin = np.random.RandomState(SEED + 999)
            syn_full = base.sample_weighted_cell_indices(
                clean_names, cells, cell_global_offsets, 0, rng_fin,
                subset_indices=None, sampling_mode="tiered", n_folds=N_FOLDS,
            )
            unsel_pb_full = _unselected_partb_by_cell(clean_names, None, syn_full)
            full_tr = np.concatenate([syn_full, nat_global_idx])
            full_y = np.r_[np.ones(len(syn_full)), np.zeros(len(nat.seqs))]
            w55_v22, aux_v22, w55_v27, w6_v27, aux_v27 = _build_elig_dicts(
                1.0, exclude_arch=None, anchor_counts_by_cell=_anchor_counts_by_cell(syn_full)
            )
            forb_prod = set(int(x) for x in w55_all_eval_global.tolist())
            if crop_map is not None and len(w55_all_eval_global) > 0:
                w55_c = crop_map[w55_all_eval_global][crop_map[w55_all_eval_global] >= 0]
                forb_prod.update(int(x) for x in w55_c.tolist())

            prod_eval_parents = _eval_parent_nat_shas_for([w55_all_eval_global])
            _, meta = fit_and_eval_v27_split(
                raw_cache=rc,
                embs_trim_all=embs_arr,
                all_seqs=all_seqs,
                view_specs=vspecs,
                nat_global_idx=nat_global_idx,
                nat_strata_ids_all=nat_strata_ids_all,
                nat_tr_local=np.arange(len(nat.seqs), dtype=np.int64),
                tr_global_base=full_tr,
                y_tr_base=full_y,
                anchor_syn_global=syn_full,
                unselected_partb_tr_by_cell=unsel_pb_full,
                eval_global=np.empty(0, dtype=np.int64),
                w55_elig_v22=w55_v22,
                aux_elig_v22=aux_v22,
                w55_elig_v27=w55_v27,
                wave6_elig_v27=w6_v27,
                aux_elig_v27=aux_v27,
                all_wave6_views=all_w6_views,
                forbidden_test_views=forb_prod,
                args=run_args,
                split_device=dev_w,
                seed_offset=999,
                label_tag="FinalProd",
                esm_loader_fn=esm_loader_fn,
                display_device=disp_dev,
                parallel_arm_slots=par_slots,
                work_dir=work_dir,
                release_raw_cache_fn=release_raw_cache_fn,
                l12_cache=l12_rc,
                anchor_syn_by_cell=_anchor_syn_by_cell_map(syn_full),
                matched_family_catalog=matched_family_catalog,
                fold_eval_parent_nat_shas=prod_eval_parents,
            )
            torch.save({"meta": meta, "n_anchor_syn": int(len(syn_full))}, out_npz)
        else:
            raise ValueError(f"Unknown worker task kind={kind!r}")

    need_l12 = bool(getattr(args, "use_l12", False)) or bool(getattr(args, "ablate_l12", False))
    do_ablate_l12 = bool(getattr(args, "ablate_l12", False))

    def _release_raw_cache_obj(rc_obj: Optional[Any]) -> None:
        if rc_obj is None:
            return
        for _attr in list(vars(rc_obj).keys()):
            setattr(rc_obj, _attr, None)

    if is_worker:
        assert task_spec_init is not None
        loaded_pair = base.load_raw_token_cache_dir(raw_cache_dir, sig=None, load_s_int=False)
        if loaded_pair is None:
            raise RuntimeError(f"Worker failed to load RawTokenCache from {raw_cache_dir}")
        raw_cache, embs_trim_all = loaded_pair
        loaded_pair = None
        l12_cache = l12c.load_l12_cache_dir(raw_cache_dir, sig=None) if need_l12 else None
        view_specs, _ = base.plan_two_view_inputs(
            all_seqs, trim_mode="pre_esm", crop_jitter_prob=args.crop_jitter_prob, seed=SEED, strip_tags=True
        )
        dev_w = str(task_spec_init["device"])
        disp_dev = str(task_spec_init.get("display_device") or dev_w)
        out_npz = Path(task_spec_init["out_npz"])

        def _release_worker_rc() -> None:
            nonlocal raw_cache, l12_cache
            _release_raw_cache_obj(raw_cache)
            _release_raw_cache_obj(l12_cache)
            raw_cache = None  # type: ignore[assignment]
            l12_cache = None
            gc.collect()

        _execute_split_task(
            task_spec_init, raw_cache, embs_trim_all, view_specs, args, dev_w, disp_dev, out_npz,
            release_raw_cache_fn=_release_worker_rc,
            l12_rc=l12_cache,
        )
        return {}

    sc_mode = hd27.resolve_legacy_scalar_mode(
        bool(getattr(args, "include_legacy_scalars", False)),
        getattr(args, "legacy_scalar_mode", "none"),
    )
    sc_tag = {"none": "", "logit2": "+2sc", "all6": "+6sc"}[sc_mode]
    d_base_lbl = hd27.D_TOK_V27_BASE + hd27.n_scalars_for_mode(sc_mode)
    d_l12_lbl = hd27.D_TOK_V27_L12 + hd27.n_scalars_for_mode(sc_mode)
    if getattr(args, "use_l12", False):
        dim_lbl = f"{d_l12_lbl}d(L12+L24+L33{sc_tag})"
    elif do_ablate_l12:
        dim_lbl = f"{d_base_lbl}d+{d_l12_lbl}d(ablate{sc_tag})"
    else:
        dim_lbl = f"{d_base_lbl}d(L24+L33{sc_tag})"
    run_ver = str(getattr(args, "run_version", "v2.7") or "v2.7")
    print(
        f"=== PerTokenDetector {run_ver} BENCHMARK: Clean {dim_lbl} Head (0 x_global) + OOB-Anchored tau_nat + "
        f"cb_pAUC@2% OOB Selection + {args.stage_a_seeds}-Seed Stage-A ({args.stage_a_select}) + "
        f"{'STAGE-A ONLY' if args.skip_lora else f'r={args.lora_r} LoRA ({args.lora_epochs} ep)'} "
        f"(arms={[a.mode_name for a in arm_specs]}, folds={selected_folds}, worker_slots={worker_slots}) ===",
        flush=True,
    )

    h_sig = hashlib.sha256()
    l24_k_basis = int(getattr(args, "l24_k_basis", 220))
    n_w7_tot = sum(len(wave7_offsets[c]) for c in wave7_cell_names)
    n_w71_tot = sum(len(wave71_offsets[c]) for c in wave71_cell_names)
    w7_sig_part = f"|w7={n_w7_tot}|w71={n_w71_tot}" if (n_w7_tot > 0 or n_w71_tot > 0) else ""
    h_sig.update(
        f"v27|{len(all_seqs)}|{len(nat.seqs)}|{args.crop_jitter_prob:.4f}|l12={int(need_l12)}|k24={l24_k_basis}|k12={int(args.l12_k_basis)}{w7_sig_part}".encode(
            "utf-8"
        )
    )
    if all_seqs:
        h_sig.update(all_seqs[0].encode("ascii", errors="ignore"))
        h_sig.update(all_seqs[-1].encode("ascii", errors="ignore"))
    if n_w7_tot > 0:
        w7_first_g = int(wave7_offsets[wave7_cell_names[0]][0])
        w7_last_g = int(wave7_offsets[wave7_cell_names[-1]][-1])
        h_sig.update(all_seqs[w7_first_g].encode("ascii", errors="ignore"))
        h_sig.update(all_seqs[w7_last_g].encode("ascii", errors="ignore"))
    if n_w71_tot > 0:
        w71_first_g = int(wave71_offsets[wave71_cell_names[0]][0])
        w71_last_g = int(wave71_offsets[wave71_cell_names[-1]][-1])
        h_sig.update(all_seqs[w71_first_g].encode("ascii", errors="ignore"))
        h_sig.update(all_seqs[w71_last_g].encode("ascii", errors="ignore"))
    cache_sig = h_sig.hexdigest()[:24]

    reused_pair = base.load_raw_token_cache_dir(raw_cache_dir, sig=cache_sig, load_s_int=False) if args.reuse_raw_cache else None
    reused_l12 = l12c.load_l12_cache_dir(raw_cache_dir, sig=cache_sig) if (args.reuse_raw_cache and need_l12) else None
    raw_cache_reused = (reused_pair is not None) and ((not need_l12) or (reused_l12 is not None))
    if raw_cache_reused and reused_pair is not None:
        raw_cache, embs_trim_all = reused_pair
        l12_cache = reused_l12
        reused_pair = None
        view_specs, _ = base.plan_two_view_inputs(
            all_seqs, trim_mode="pre_esm", crop_jitter_prob=args.crop_jitter_prob, seed=SEED, strip_tags=True
        )
        print(f"[ESM-2 v2.7] Reused verified RawTokenCache ({len(view_specs)} views, l12={l12_cache is not None}) from {raw_cache_dir}", flush=True)
    else:
        indist_idx = nat.stratum_indices.get("Pre2021_InDist")
        raw_cache, l12_cache, embs_trim_all, view_specs = l12c.extract_v27_raw_cache(
            all_seqs=all_seqs,
            n_naturals=len(nat.seqs),
            esm_loader_fn=esm_loader_fn,
            devices=extract_devs,
            batch_size=args.extract_batch_size,
            k_basis=l24_k_basis,
            k_basis_l12=int(args.l12_k_basis),
            crop_jitter_prob=args.crop_jitter_prob,
            indist_nat_indices=indist_idx,
            strip_tags=True,
            include_l12=need_l12,
        )
        if args.save_raw_cache:
            if raw_cache_dir.exists():
                shutil.rmtree(raw_cache_dir)
            base.save_raw_token_cache_dir(raw_cache_dir, cache_sig, raw_cache, embs_trim_all)
            if l12_cache is not None:
                l12c.save_l12_cache_dir(raw_cache_dir, cache_sig, l12_cache)
            raw_cache_reused = True  # already persisted on disk for any subworkers or later --reuse-raw-cache runs

    mini_arches = [] if args.skip_loao else [a.strip() for a in args.mini_loao_archs.split(",") if a.strip()]
    avail_arches = sorted({cells[n].spec.arch for n in clean_names})
    mini_arches = [a for a in mini_arches if a in avail_arches]

    gen_holdouts_raw = parse_generalization_holdouts(getattr(args, "generalization_holdouts", ""))
    gen_holdouts: List[Dict[str, Any]] = []
    for hs in gen_holdouts_raw:
        ex_a = set(hs["exclude_arches"])
        ex_c = set(hs["exclude_conds"])
        te_c = [n for n in clean_names if cell_matches_holdout(cells[n].spec.arch, cells[n].spec.conditioning, ex_a, ex_c)]
        tr_c = [n for n in clean_names if not cell_matches_holdout(cells[n].spec.arch, cells[n].spec.conditioning, ex_a, ex_c)]
        if te_c and tr_c:
            gen_holdouts.append(hs)

    all_tasks: List[Dict[str, Any]] = []
    for fi in selected_folds:
        all_tasks.append({"kind": "partb_fold", "fold": fi, "name": f"partb_fold_{fi}"})
    if not args.skip_final_prod:
        all_tasks.append({"kind": "final_prod", "name": "final_prod"})
    for arch_s in mini_arches:
        all_tasks.append({"kind": "mini_loao", "arch": arch_s, "fold": 0, "name": f"loao_{arch_s}"})
    for hi, hs in enumerate(gen_holdouts):
        all_tasks.append(
            {
                "kind": "group_holdout",
                "holdout_name": hs["name"],
                "holdout_idx": hi,
                "exclude_arches": hs["exclude_arches"],
                "exclude_conds": hs["exclude_conds"],
                "fold": 0,
                "name": f"holdout_{hs['name']}",
            }
        )

    coord_crop_map = raw_cache.crop_view_of.copy() if raw_cache.crop_view_of is not None else None
    use_subprocs = (len(all_tasks) > 1) and (len(worker_slots) > 1) and (esm_loader_fn is None)

    task_outputs: Dict[str, Path] = {}
    if use_subprocs:
        if not raw_cache_reused:
            if raw_cache_dir.exists():
                shutil.rmtree(raw_cache_dir)
            base.save_raw_token_cache_dir(raw_cache_dir, cache_sig, raw_cache, embs_trim_all)
            if l12_cache is not None:
                l12c.save_l12_cache_dir(raw_cache_dir, cache_sig, l12_cache)
        _release_raw_cache_obj(raw_cache)
        _release_raw_cache_obj(l12_cache)
        raw_cache = None  # type: ignore[assignment]
        l12_cache = None
        gc.collect()

        dev_q: queue.Queue[str] = queue.Queue()
        for d in worker_slots:
            dev_q.put(d)

        def _launch_subproc(tsk: Dict[str, Any]) -> Tuple[str, Path]:
            dev_s = dev_q.get()
            try:
                tname = tsk["name"]
                t_json = work_dir / f"{tname}.json"
                t_out = work_dir / f"{tname}.pt"
                sub_env = os.environ.copy()
                if dev_s.startswith("cuda:"):
                    phys_gpu = _resolve_visible_gpu_id(dev_s)
                    sub_env["CUDA_VISIBLE_DEVICES"] = phys_gpu
                    inner_dev = "cuda:0"
                else:
                    inner_dev = dev_s
                t_json.write_text(
                    json.dumps(
                        {
                            **tsk,
                            "device": inner_dev,
                            "display_device": dev_s,
                            "out_npz": str(t_out),
                            "args_dict": vars(args),
                        }
                    ),
                    encoding="utf-8",
                )
                proc = subprocess.run(
                    [sys.executable, "-u", str(Path(__file__).resolve()), "--worker-task-json", str(t_json)],
                    env=sub_env,
                )
                if proc.returncode != 0 or not t_out.exists():
                    raise RuntimeError(f"Worker task {tname} on {dev_s} failed (rc={proc.returncode})")
                return tname, t_out
            finally:
                dev_q.put(dev_s)

        host_ram_gb = _get_host_ram_gb()
        ram_scale = max(1.0, float(len(all_seqs)) / 90000.0)
        per_worker_gb = (105.0 if need_l12 else 78.0) * ram_scale
        max_subproc_workers = len(worker_slots)
        if math.isfinite(host_ram_gb) and len(all_seqs) > 20000:
            ram_cap = max(1, int((host_ram_gb - 20.0) // per_worker_gb))
            if ram_cap < max_subproc_workers:
                print(
                    f"[RAMGuard] Host RAM={host_ram_gb:.1f} GB (est {per_worker_gb:.0f} GB/worker, need_l12={need_l12}); "
                    f"throttling concurrent subprocess workers from {max_subproc_workers} -> {ram_cap} to prevent OOM.",
                    flush=True,
                )
                max_subproc_workers = ram_cap

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_subproc_workers) as ex:
            futs = [ex.submit(_launch_subproc, t) for t in all_tasks]
            for ft in concurrent.futures.as_completed(futs):
                tname, t_out = ft.result()
                task_outputs[tname] = t_out
    else:
        if args.save_raw_cache and (not raw_cache_reused) and esm_loader_fn is None:
            if raw_cache_dir.exists():
                shutil.rmtree(raw_cache_dir)
            base.save_raw_token_cache_dir(raw_cache_dir, cache_sig, raw_cache, embs_trim_all)
            if l12_cache is not None:
                l12c.save_l12_cache_dir(raw_cache_dir, cache_sig, l12_cache)
        dev0 = extract_devs[0]
        par_slots = worker_slots if len(worker_slots) >= 2 else None

        def _release_parent_rc() -> None:
            nonlocal raw_cache, l12_cache
            _release_raw_cache_obj(raw_cache)
            _release_raw_cache_obj(l12_cache)
            raw_cache = None  # type: ignore[assignment]
            l12_cache = None
            gc.collect()

        for t_idx, tsk in enumerate(all_tasks):
            tname = tsk["name"]
            t_out = work_dir / f"{tname}.pt"
            rel_fn = _release_parent_rc if (esm_loader_fn is None and t_idx == len(all_tasks) - 1) else None
            _execute_split_task(
                tsk, raw_cache, embs_trim_all, view_specs, args, dev0, dev0, t_out,
                par_slots=par_slots,
                release_raw_cache_fn=rel_fn,
                l12_rc=l12_cache,
            )
            task_outputs[tname] = t_out

    # -------------------------------------------------------------------------
    # Assemble Mode List (+ Side-by-Side `v24`, `v25`, `v26` Reference Imports!)
    # -------------------------------------------------------------------------
    trained_modes: List[str] = [
        "trim",
        "v21_fused",
        "v22_posneg_scr",
    ]
    cand_modes: List[str] = []
    if do_ablate_l12:
        for m_ab in ("v27_head16_152d_best", "v27_head16_152d_ens", "v27_head16_186d_best", "v27_head16_186d_ens"):
            trained_modes.append(m_ab)
            cand_modes.append(m_ab)
    trained_modes.extend(["v27_head16_best", "v27_head16_ens"])
    cand_modes.extend(["v27_head16_best", "v27_head16_ens"])
    if arm_specs:
        trained_modes.append("v27_head5_init")
        for a in arm_specs:
            for m_a in (a.mode_name, a.bestep_mode_name, a.wise_mode_name, a.bestwise_mode_name):
                trained_modes.append(m_a)
                cand_modes.append(m_a)
        trained_modes.append("v27_ens_head_lora")
        cand_modes.append("v27_ens_head_lora")

    oof_logits: Dict[str, np.ndarray] = {m: np.full(n_locked_benchmark, np.nan, dtype=np.float32) for m in trained_modes}
    oof_fold_thr: Dict[str, np.ndarray] = {m: np.full(n_locked_benchmark, np.nan, dtype=np.float32) for m in trained_modes}
    oof_fold_idx = np.full(n_locked_benchmark, -1, dtype=np.int32)
    w55_ens_logits: Dict[str, np.ndarray] = {m: np.zeros(len(w55_all_eval_global), dtype=np.float32) for m in trained_modes}

    fold_payloads: Dict[int, Dict[str, Any]] = {}
    expected_globals_by_fold: Dict[int, set[int]] = {}
    for fi in selected_folds:
        fp_i = torch.load(task_outputs[f"partb_fold_{fi}"], map_location="cpu", weights_only=False)
        fold_payloads[fi] = fp_i
        _, nat_te_i = nat_folds[fi]
        syn_te_i = np.concatenate([cell_global_offsets[n][syn_folds[n][fi][1]] for n in clean_names])
        ev_c_i = np.concatenate([syn_te_i, nat_global_idx[nat_te_i]])
        oof_logits["v22_posneg_scr"][ev_c_i] = fp_i["logits"]["v22_posneg_scr"][: len(ev_c_i)]
        expected_globals_by_fold[fi] = set(int(x) for x in ev_c_i.tolist())

    ref_specs = [
        (
            "v24_lora_r8_qkv",
            Path(args.v24_ref_oof) if args.v24_ref_oof else None,
            Path(args.v24_ref_w55) if args.v24_ref_w55 else None,
            "logit_lora_158d_joint",
            "ens_logit_lora_158d_joint",
        ),
        (
            "v25_r32_ffn_wise",
            Path(args.v25_ref_oof) if args.v25_ref_oof else None,
            Path(args.v25_ref_w55) if args.v25_ref_w55 else None,
            "logit_lora_r32_qkv_ffn_wise",
            "ens_logit_lora_r32_qkv_ffn_wise",
        ),
        (
            "v26_r32_ffn_bestep",
            Path(args.v26_ref_oof) if args.v26_ref_oof else None,
            Path(args.v26_ref_w55) if args.v26_ref_w55 else None,
            "logit_lora_r32_qkv_ffn_bestep",
            "ens_logit_lora_r32_qkv_ffn_bestep",
        ),
        (
            "v27_base_ens",
            Path(args.v27_ref_oof) if getattr(args, "v27_ref_oof", None) else None,
            Path(args.v27_ref_w55) if getattr(args, "v27_ref_w55", None) else None,
            "logit_v27_ens_head_lora",
            "ens_logit_v27_ens_head_lora",
        ),
    ]
    report_modes: List[str] = list(trained_modes)
    ref_has_w55: Dict[str, bool] = {}
    ref_covered_folds: Dict[str, List[int]] = {}
    ins_pos = report_modes.index("v22_posneg_scr") + 1
    for ref_lbl, oof_rp, w55_rp, oof_c, w55_c in ref_specs:
        loaded_r = _try_load_reference_mode_v27(
            ref_lbl, oof_rp, w55_rp, oof_c, w55_c, selected_folds,
            n_locked_benchmark, all_seqs, w55_all_eval_global, expected_globals_by_fold, oof_logits["v22_posneg_scr"],
        )
        if loaded_r is not None:
            report_modes.insert(ins_pos, ref_lbl)
            ins_pos += 1
            oof_logits[ref_lbl] = loaded_r[0]
            oof_fold_thr[ref_lbl] = np.full(n_locked_benchmark, np.nan, dtype=np.float32)
            has_w = len(loaded_r[1]) == len(w55_all_eval_global)
            ref_has_w55[ref_lbl] = has_w
            ref_covered_folds[ref_lbl] = loaded_r[2]
            w55_ens_logits[ref_lbl] = loaded_r[1].copy() if has_w else np.zeros(len(w55_all_eval_global), dtype=np.float32)

    s_int_locked = [view_specs[i][1] for i in range(n_locked_benchmark)]
    Z_trim_all = base.compute_z24_features(s_int_locked, embs_trim_all[:n_locked_benchmark])

    res_b: Dict[str, Dict[str, List[float]]] = {m: defaultdict(list) for m in report_modes}
    res_b_cells: Dict[str, Dict[str, Dict[str, List[float]]]] = {
        c: {m: defaultdict(list) for m in report_modes} for c in clean_names
    }
    res_w55_cells: Dict[str, Dict[str, Dict[str, List[float]]]] = {
        c: {m: defaultdict(list) for m in report_modes} for c in w55_cell_names
    }
    fold_ckpt_entries: List[Dict[str, Any]] = []
    fold_spectra: List[Tuple[int, Dict[str, Dict[str, float]]]] = []
    epoch_curve_rows: List[Dict[str, Any]] = []
    wise_curve_rows: List[Dict[str, Any]] = []

    w55_eval_slices: List[Tuple[str, int, int]] = []
    cur_we = 0
    for cname in w55_cell_names:
        k_e = len(w55_eval_offsets[cname])
        if k_e > 0:
            w55_eval_slices.append((cname, cur_we, cur_we + k_e))
            cur_we += k_e

    large_n_cells = {c for c in clean_names if len(syn_folds[c][selected_folds[0]][1]) >= 80}
    n_eval_folds = max(1, len(selected_folds))

    for fi in selected_folds:
        fold_payload = fold_payloads[fi]
        all_lg = fold_payload["logits"]
        fold_meta = fold_payload["meta"]
        fold_spectra.append((fi, fold_meta["spectra"]))

        nat_tr, nat_te = nat_folds[fi]
        rng_f = np.random.RandomState(SEED + 7 * fi)
        tr_sub = {n: syn_folds[n][fi][0] for n in clean_names}
        syn_tr_global = base.sample_weighted_cell_indices(
            clean_names, cells, cell_global_offsets, 0, rng_f,
            subset_indices=tr_sub, sampling_mode="tiered", n_folds=N_FOLDS,
        )
        tr_global = np.concatenate([syn_tr_global, nat_global_idx[nat_tr]])
        y_tr = np.r_[np.ones(len(syn_tr_global)), np.zeros(len(nat_tr))]
        nat_m_tr = y_tr == 0

        cell_te_globals, cell_slices = [], []
        cur_c = 0
        for n in clean_names:
            te_local = syn_folds[n][fi][1]
            g_arr = cell_global_offsets[n][te_local]
            cell_te_globals.append(g_arr)
            cell_slices.append((n, cur_c, cur_c + len(g_arr)))
            cur_c += len(g_arr)
        syn_te_all_global = np.concatenate(cell_te_globals)
        n_syn_eval = len(syn_te_all_global)

        crop_map = coord_crop_map
        syn_te_crops = crop_map[syn_te_all_global][crop_map[syn_te_all_global] >= 0] if crop_map is not None else np.empty(0, dtype=np.int64)
        nat_te_crops = crop_map[nat_global_idx[nat_te]][crop_map[nat_global_idx[nat_te]] >= 0] if crop_map is not None else np.empty(0, dtype=np.int64)

        n_eval_tot = n_syn_eval + len(nat_te)
        n_nat_tr = len(nat_tr)
        n_syn_crop = len(syn_te_crops)
        n_nat_crop = len(nat_te_crops)
        n_w55_ev = len(w55_all_eval_global)
        w55_ev_st = n_eval_tot + n_nat_tr + n_syn_crop + n_nat_crop

        ev_canon_global = np.concatenate([syn_te_all_global, nat_global_idx[nat_te]])
        oof_fold_idx[ev_canon_global] = fi

        z_sc = StandardScaler().fit(Z_trim_all[tr_global])
        Z_tr_s = z_sc.transform(Z_trim_all[tr_global])
        Z_ev_s = z_sc.transform(Z_trim_all[ev_canon_global])
        Z_nat_te_s = Z_ev_s[n_syn_eval:]
        Z_syn_te_s = Z_ev_s[:n_syn_eval]
        matched_syn = np.argmin(cdist(Z_nat_te_s, Z_syn_te_s), axis=1)
        y_matched = np.r_[np.ones(len(nat_te)), np.zeros(len(nat_te))]

        Z_aa_tr = Z_trim_all[nat_global_idx[nat_tr], :20]
        Z_aa_te = Z_trim_all[nat_global_idx[nat_te], :20]
        mu_aa_z = Z_aa_tr.mean(axis=0)
        inv_cov_aa = np.linalg.pinv(np.cov(Z_aa_tr, rowvar=False) + 1e-3 * np.eye(20))
        d2_aa_te = np.sum(((Z_aa_te - mu_aa_z) @ inv_cov_aa) * (Z_aa_te - mu_aa_z), axis=1)
        hi_mahal_mask = d2_aa_te >= np.quantile(d2_aa_te, 0.90)
        eka_te = Z_aa_te[:, 0] + Z_aa_te[:, 3] + Z_aa_te[:, 8]
        hi_eka_mask = eka_te >= np.quantile(eka_te, 0.90)
        te_strata = strata[nat_te]

        for m in report_modes:
            is_ref = m in ref_has_w55
            if is_ref:
                if fi not in ref_covered_folds.get(m, []):
                    continue
                lg_ev = oof_logits[m][ev_canon_global]
                lg_nat_tr = None
                lg_syn_crop = np.empty(0, dtype=np.float32)
                lg_nat_crop = np.empty(0, dtype=np.float32)
                lg_w55_ev = w55_ens_logits[m] if ref_has_w55[m] else np.empty(0, dtype=np.float32)
            else:
                if m not in all_lg:
                    continue
                lg_ev = all_lg[m][:n_eval_tot]
                lg_nat_tr = all_lg[m][n_eval_tot : n_eval_tot + n_nat_tr]
                lg_syn_crop = all_lg[m][n_eval_tot + n_nat_tr : n_eval_tot + n_nat_tr + n_syn_crop]
                lg_nat_crop = all_lg[m][n_eval_tot + n_nat_tr + n_syn_crop : w55_ev_st]
                lg_w55_ev = all_lg[m][w55_ev_st : w55_ev_st + n_w55_ev] if n_w55_ev > 0 else np.empty(0, dtype=np.float32)
                oof_logits[m][ev_canon_global] = lg_ev
                if n_w55_ev > 0:
                    w55_ens_logits[m] += lg_w55_ev / float(n_eval_folds)

            syn_s = lg_ev[:n_syn_eval]
            nat_s = lg_ev[n_syn_eval:]
            thr_pool = float(np.quantile(nat_s, 0.99))
            oof_fold_thr[m][ev_canon_global] = thr_pool

            strat_s = {st: nat_s[te_strata == st] for st in np.unique(te_strata)}
            thr_indist = float(np.quantile(strat_s["Pre2021_InDist"], 0.99)) if "Pre2021_InDist" in strat_s else thr_pool
            thr_post = float(np.quantile(strat_s["Post2021_Temporal"], 0.99)) if "Post2021_Temporal" in strat_s else thr_pool
            thr_dark = float(np.quantile(strat_s["DarkMatter_Metagenomic"], 0.99)) if "DarkMatter_Metagenomic" in strat_s else thr_pool
            thr_dom = float(np.quantile(strat_s["Excised_Domains"], 0.99)) if "Excised_Domains" in strat_s else float("nan")

            res_b[m]["fold_q99_pool"].append(thr_pool)
            res_b[m]["tpr_1pct_pool"].append(float(np.mean(syn_s > thr_pool)))
            res_b[m]["tpr_1pct_indist"].append(float(np.mean(syn_s > thr_indist)))
            res_b[m]["fpr_dark_at_indist1"].append(
                float(np.mean(strat_s["DarkMatter_Metagenomic"] > thr_indist)) if "DarkMatter_Metagenomic" in strat_s else float("nan")
            )
            res_b[m]["fpr_post_at_indist1"].append(
                float(np.mean(strat_s["Post2021_Temporal"] > thr_indist)) if "Post2021_Temporal" in strat_s else float("nan")
            )
            res_b[m]["fpr_domains_at_indist1"].append(
                float(np.mean(strat_s["Excised_Domains"] > thr_indist)) if "Excised_Domains" in strat_s else float("nan")
            )
            res_b[m]["fpr_domains_at_pool1"].append(
                float(np.mean(strat_s["Excised_Domains"] > thr_pool)) if "Excised_Domains" in strat_s else float("nan")
            )
            res_b[m]["fpr_himahal_at_pool1"].append(float(np.mean(nat_s[hi_mahal_mask] > thr_pool)))
            res_b[m]["fpr_eka_at_pool1"].append(float(np.mean(nat_s[hi_eka_mask] > thr_pool)))
            res_b[m]["crop_nat_fpr_pool1"].append(float(np.mean(lg_nat_crop > thr_pool)) if len(lg_nat_crop) > 0 else float("nan"))
            res_b[m]["crop_syn_tpr_pool1"].append(float(np.mean(lg_syn_crop > thr_pool)) if len(lg_syn_crop) > 0 else float("nan"))
            res_b[m]["pauroc_2pct"].append(float(roc_auc_score(np.r_[np.ones(len(syn_s)), np.zeros(len(nat_s))], np.r_[syn_s, nat_s], max_fpr=0.02)))

            c_auroc, c_pauc2, c_pool, c_indist, c_post, c_dark, c_dom, c_large_pool, c_large_pauc2 = [], [], [], [], [], [], [], [], []
            for cname, st_c, en_c in cell_slices:
                lg_c = syn_s[st_c:en_c]
                tp_c = float(np.mean(lg_c > thr_pool))
                ti_c = float(np.mean(lg_c > thr_indist))
                auc_c = float(roc_auc_score(np.r_[np.ones(len(lg_c)), np.zeros(len(nat_s))], np.r_[lg_c, nat_s]))
                pa_c = float(roc_auc_score(np.r_[np.ones(len(lg_c)), np.zeros(len(nat_s))], np.r_[lg_c, nat_s], max_fpr=0.02))
                c_auroc.append(auc_c)
                c_pauc2.append(pa_c)
                c_pool.append(tp_c)
                c_indist.append(ti_c)
                c_post.append(float(np.mean(lg_c > thr_post)))
                c_dark.append(float(np.mean(lg_c > thr_dark)))
                c_dom.append(float(np.mean(lg_c > thr_dom)) if not np.isnan(thr_dom) else float("nan"))
                if cname in large_n_cells:
                    c_large_pool.append(tp_c)
                    c_large_pauc2.append(pa_c)
                res_b_cells[cname][m]["tpr_1pct_pool"].append(tp_c)
                res_b_cells[cname][m]["tpr_1pct_indist"].append(ti_c)
                res_b_cells[cname][m]["auroc"].append(auc_c)
                res_b_cells[cname][m]["pauroc_2pct"].append(pa_c)

            res_b[m]["cell_bal_auroc"].append(float(np.mean(c_auroc)))
            res_b[m]["cell_bal_pauroc_2pct"].append(float(np.mean(c_pauc2)))
            res_b[m]["large_n_cb_pauroc_2pct"].append(float(np.mean(c_large_pauc2)) if c_large_pauc2 else float("nan"))
            res_b[m]["cell_bal_tpr_1pct_pool"].append(float(np.mean(c_pool)))
            res_b[m]["large_n_cb_tpr_1pct_pool"].append(float(np.mean(c_large_pool)) if c_large_pool else float("nan"))
            res_b[m]["cell_bal_tpr_1pct_indist"].append(float(np.mean(c_indist)))
            res_b[m]["cell_bal_tpr_1pct_post"].append(float(np.mean(c_post)))
            res_b[m]["cell_bal_tpr_1pct_dark"].append(float(np.mean(c_dark)))
            res_b[m]["cell_bal_tpr_1pct_domains"].append(float(np.nanmean(c_dom)) if np.any(~np.isnan(c_dom)) else float("nan"))
            res_b[m]["z_matched_auroc"].append(float(roc_auc_score(y_matched, np.r_[syn_s[matched_syn], nat_s])))
            if lg_nat_tr is not None:
                reg_oos = Ridge(alpha=10.0).fit(Z_tr_s[nat_m_tr], lg_nat_tr)
                res_b[m]["oos_r2_nat"].append(float(r2_score(nat_s, reg_oos.predict(Z_nat_te_s))))
            else:
                res_b[m]["oos_r2_nat"].append(float("nan"))

            if len(lg_w55_ev) > 0 and w55_eval_slices:
                res_b[m]["w55_tpr_1pct_pool"].append(float(np.mean(lg_w55_ev > thr_pool)))
                res_b[m]["w55_tpr_1pct_indist"].append(float(np.mean(lg_w55_ev > thr_indist)))
                res_b[m]["w55_pauroc_2pct"].append(
                    float(roc_auc_score(np.r_[np.ones(len(lg_w55_ev)), np.zeros(len(nat_s))], np.r_[lg_w55_ev, nat_s], max_fpr=0.02))
                )
                wc_auc, wc_pa, wc_p, wc_i = [], [], [], []
                wcl_auc, wcl_pa, wcl_p, wcl_i = [], [], [], []
                for cname, st_we, en_we in w55_eval_slices:
                    lg_wc = lg_w55_ev[st_we:en_we]
                    tp_w = float(np.mean(lg_wc > thr_pool))
                    ti_w = float(np.mean(lg_wc > thr_indist))
                    auc_w = float(roc_auc_score(np.r_[np.ones(len(lg_wc)), np.zeros(len(nat_s))], np.r_[lg_wc, nat_s]))
                    pa_w = float(roc_auc_score(np.r_[np.ones(len(lg_wc)), np.zeros(len(nat_s))], np.r_[lg_wc, nat_s], max_fpr=0.02))
                    wc_auc.append(auc_w)
                    wc_pa.append(pa_w)
                    wc_p.append(tp_w)
                    wc_i.append(ti_w)
                    res_w55_cells[cname][m]["tpr_1pct_pool"].append(tp_w)
                    res_w55_cells[cname][m]["tpr_1pct_indist"].append(ti_w)
                    if w55_clean_mask_cov80 is not None:
                        mc = w55_clean_mask_cov80[st_we:en_we]
                        if np.any(mc):
                            lg_cl = lg_wc[mc]
                            wcl_p.append(float(np.mean(lg_cl > thr_pool)))
                            wcl_i.append(float(np.mean(lg_cl > thr_indist)))
                            wcl_auc.append(float(roc_auc_score(np.r_[np.ones(len(lg_cl)), np.zeros(len(nat_s))], np.r_[lg_cl, nat_s])))
                            wcl_pa.append(float(roc_auc_score(np.r_[np.ones(len(lg_cl)), np.zeros(len(nat_s))], np.r_[lg_cl, nat_s], max_fpr=0.02)))
                res_b[m]["w55_cell_bal_auroc"].append(float(np.mean(wc_auc)))
                res_b[m]["w55_cell_bal_pauroc_2pct"].append(float(np.mean(wc_pa)))
                res_b[m]["w55_cell_bal_tpr_1pct_pool"].append(float(np.mean(wc_p)))
                res_b[m]["w55_cell_bal_tpr_1pct_indist"].append(float(np.mean(wc_i)))
                if wcl_p:
                    res_b[m]["w55_clean_cb_auroc"].append(float(np.mean(wcl_auc)))
                    res_b[m]["w55_clean_cb_pauroc_2pct"].append(float(np.mean(wcl_pa)))
                    res_b[m]["w55_clean_cb_tpr_1pct_pool"].append(float(np.mean(wcl_p)))
                    res_b[m]["w55_clean_cb_tpr_1pct_indist"].append(float(np.mean(wcl_i)))

        # Section 1d & 1e curve summaries (when Stage-B LoRA arms ran)
        if arm_specs and "v27_head5_init" in all_lg:
            init_curve_pt = _eval_fold_curve_point_v27(
                all_lg["v27_head5_init"], n_syn_eval, n_eval_tot, w55_ev_st, n_w55_ev,
                te_strata, cell_slices, w55_eval_slices, w55_clean_mask_cov80,
            )
            init_oob_m = fold_meta.get("init_oob_metrics", {})
        else:
            init_curve_pt = {}
            init_oob_m = {}

        for arm in arm_specs:
            arm_m = fold_meta["arms"][arm.arm_key]
            for ep_rec in arm_m.get("epoch_records", []):
                ev_arr_ep = ep_rec.get("eval_logits", np.empty(0, dtype=np.float32))
                if len(ev_arr_ep) >= n_eval_tot:
                    pt_ep = _eval_fold_curve_point_v27(
                        ev_arr_ep, n_syn_eval, n_eval_tot, w55_ev_st, n_w55_ev,
                        te_strata, cell_slices, w55_eval_slices, w55_clean_mask_cov80,
                    )
                    epoch_curve_rows.append(
                        {
                            "fold": fi,
                            "arm": arm.mode_name,
                            "epoch": ep_rec["epoch"],
                            "is_bestep": ep_rec["is_bestep"],
                            "train_loss": ep_rec["train_loss"],
                            "eff_syn_tau": ep_rec["eff_syn_tau"],
                            "eff_nat_tau": ep_rec["eff_nat_tau"],
                            "train_tau_obs": ep_rec["train_tau_obs"],
                            "oob_q99": ep_rec["oob_metrics"].get("oob_nat_q99", float("nan")),
                            "oob_tpr1": ep_rec["oob_metrics"].get("oob_tpr1", float("nan")),
                            "oob_cb_pauc2": ep_rec["oob_metrics"].get("oob_cb_pauc2", float("nan")),
                            **pt_ep,
                        }
                    )
                ep_rec.pop("eval_logits", None)

            wise_curve_rows.append(
                {
                    "fold": fi,
                    "arm": arm.mode_name,
                    "alpha_tag": "0.00 (init)",
                    "oob_q99": init_oob_m.get("oob_nat_q99", float("nan")),
                    "oob_tpr1": init_oob_m.get("oob_tpr1", float("nan")),
                    "oob_cb_pauc2": init_oob_m.get("oob_cb_pauc2", float("nan")),
                    **init_curve_pt,
                }
            )
            seen_1p0 = False
            for w_rec in arm_m.get("wise_records", []):
                a_f = float(w_rec["alpha"])
                if abs(a_f - 1.0) < 1e-6:
                    seen_1p0 = True
                ev_arr_w = w_rec.get("eval_logits", np.empty(0, dtype=np.float32))
                if len(ev_arr_w) >= n_eval_tot:
                    pt_w = _eval_fold_curve_point_v27(
                        ev_arr_w, n_syn_eval, n_eval_tot, w55_ev_st, n_w55_ev,
                        te_strata, cell_slices, w55_eval_slices, w55_clean_mask_cov80,
                    )
                    star_w = "*" if (arm_m["bestwise_epoch"] == arm.epochs and abs(arm_m["bestwise_alpha"] - a_f) < 1e-6) else ""
                    wise_curve_rows.append(
                        {
                            "fold": fi,
                            "arm": arm.mode_name,
                            "alpha_tag": f"{a_f:.2f}{star_w}",
                            "oob_q99": w_rec["oob_metrics"].get("oob_nat_q99", float("nan")),
                            "oob_tpr1": w_rec["oob_metrics"].get("oob_tpr1", float("nan")),
                            "oob_cb_pauc2": w_rec["oob_metrics"].get("oob_cb_pauc2", float("nan")),
                            **pt_w,
                        }
                    )
                w_rec.pop("eval_logits", None)

            if not seen_1p0:
                end_pt = _eval_fold_curve_point_v27(
                    all_lg[arm.mode_name], n_syn_eval, n_eval_tot, w55_ev_st, n_w55_ev,
                    te_strata, cell_slices, w55_eval_slices, w55_clean_mask_cov80,
                )
                end_oob = arm_m["epoch_records"][-1]["oob_metrics"] if arm_m.get("epoch_records") else {}
                star_1 = "*" if (arm_m["bestwise_epoch"] == arm.epochs and abs(arm_m["bestwise_alpha"] - 1.0) < 1e-6) else ""
                wise_curve_rows.append(
                    {
                        "fold": fi,
                        "arm": arm.mode_name,
                        "alpha_tag": f"1.00 (ep{arm.epochs}){star_1}",
                        "oob_q99": end_oob.get("oob_nat_q99", float("nan")),
                        "oob_tpr1": end_oob.get("oob_tpr1", float("nan")),
                        "oob_cb_pauc2": end_oob.get("oob_cb_pauc2", float("nan")),
                        **end_pt,
                    }
                )
            if arm_m["bestwise_epoch"] != arm.epochs:
                bw_pt = _eval_fold_curve_point_v27(
                    all_lg[arm.bestwise_mode_name], n_syn_eval, n_eval_tot, w55_ev_st, n_w55_ev,
                    te_strata, cell_slices, w55_eval_slices, w55_clean_mask_cov80,
                )
                bw_ep = int(arm_m["bestwise_epoch"])
                bw_a = float(arm_m["bestwise_alpha"])
                bw_oob = arm_m.get("bestwise_oob_metrics", {})
                wise_curve_rows.append(
                    {
                        "fold": fi,
                        "arm": arm.mode_name,
                        "alpha_tag": f"{bw_a:.2f} (ep{bw_ep})*",
                        "oob_q99": bw_oob.get("oob_nat_q99", float("nan")),
                        "oob_tpr1": bw_oob.get("oob_tpr1", float("nan")),
                        "oob_cb_pauc2": bw_oob.get("oob_cb_pauc2", float("nan")),
                        **bw_pt,
                    }
                )
            arm_m.pop("logits", None)

        fold_ckpt_entries.append({"fold": fi, **fold_meta})

    # Mini-LOAO aggregation (both Part-B AND Clean `<25%-ID` W5.5 stress cells of held-out arch!)
    w55_slice_by_cell: Dict[str, Tuple[int, int]] = {cname: (st_we, en_we) for cname, st_we, en_we in w55_eval_slices}
    mini_loao_res: Dict[str, Dict[str, Dict[str, float]]] = {}
    for arch_s in mini_arches:
        lp = torch.load(task_outputs[f"loao_{arch_s}"], map_location="cpu", weights_only=False)
        lg_l = lp["logits"]
        te_cells = lp["te_cells"]
        te_w55_cells = lp.get("te_w55_cells", [])
        n_syn_l = sum(len(syn_folds[c][0][1]) for c in te_cells)
        n_nat_l = int(lp.get("n_nat_te", len(nat_folds[0][1])))
        mini_loao_res[arch_s] = {}
        for m in trained_modes:
            if m not in lg_l:
                continue
            syn_l = lg_l[m][:n_syn_l]
            nat_l = lg_l[m][n_syn_l : n_syn_l + n_nat_l]
            w55_l = lg_l[m][n_syn_l + n_nat_l :]
            thr_p = float(np.quantile(nat_l, 0.99))
            c_aucs, c_tprs, c_paucs = [], [], []
            cur_l = 0
            for c in te_cells:
                kl = len(syn_folds[c][0][1])
                sc_l = syn_l[cur_l : cur_l + kl]
                cur_l += kl
                c_aucs.append(float(roc_auc_score(np.r_[np.ones(kl), np.zeros(len(nat_l))], np.r_[sc_l, nat_l])))
                c_paucs.append(float(roc_auc_score(np.r_[np.ones(kl), np.zeros(len(nat_l))], np.r_[sc_l, nat_l], max_fpr=0.02)))
                c_tprs.append(float(np.mean(sc_l > thr_p)))

            w_aucs, w_paucs, w_tprs = [], [], []
            if te_w55_cells and len(w55_l) > 0:
                cur_wl = 0
                for wc in te_w55_cells:
                    kw = len(w55_eval_offsets[wc])
                    sw_l = w55_l[cur_wl : cur_wl + kw]
                    cur_wl += kw
                    if w55_clean_mask_cov80 is not None and wc in w55_slice_by_cell:
                        st_we, en_we = w55_slice_by_cell[wc]
                        mc = w55_clean_mask_cov80[st_we:en_we]
                        sw_cl = sw_l[mc] if (len(mc) == len(sw_l) and np.any(mc)) else np.empty(0, dtype=np.float32)
                    else:
                        sw_cl = sw_l
                    if len(sw_cl) > 0:
                        w_aucs.append(float(roc_auc_score(np.r_[np.ones(len(sw_cl)), np.zeros(len(nat_l))], np.r_[sw_cl, nat_l])))
                        w_paucs.append(float(roc_auc_score(np.r_[np.ones(len(sw_cl)), np.zeros(len(nat_l))], np.r_[sw_cl, nat_l], max_fpr=0.02)))
                        w_tprs.append(float(np.mean(sw_cl > thr_p)))

            mini_loao_res[arch_s][m] = {
                "auroc": float(np.mean(c_aucs)),
                "pauc2": float(np.mean(c_paucs)),
                "tpr_1pct_pool": float(np.mean(c_tprs)),
                "w55_clean_auroc": float(np.mean(w_aucs)) if w_aucs else float("nan"),
                "w55_clean_pauc2": float(np.mean(w_paucs)) if w_paucs else float("nan"),
                "w55_clean_tpr_1pct_pool": float(np.mean(w_tprs)) if w_tprs else float("nan"),
            }

    # Generalization holdouts aggregation (LOFO / Leave-Condition-Out, Part-B + Clean W5.5 <25%-ID)
    group_holdout_res: Dict[str, Dict[str, Dict[str, float]]] = {}
    for hs in gen_holdouts:
        h_name = hs["name"]
        hp = torch.load(task_outputs[f"holdout_{h_name}"], map_location="cpu", weights_only=False)
        lg_h = hp["logits"]
        te_cells = hp["te_cells"]
        te_w55_cells = hp.get("te_w55_cells", [])
        n_syn_h = sum(len(syn_folds[c][0][1]) for c in te_cells)
        n_nat_h = int(hp.get("n_nat_te", len(nat_folds[0][1])))
        group_holdout_res[h_name] = {}
        for m in trained_modes:
            if m not in lg_h:
                continue
            syn_h = lg_h[m][:n_syn_h]
            nat_h = lg_h[m][n_syn_h : n_syn_h + n_nat_h]
            w55_h = lg_h[m][n_syn_h + n_nat_h :]
            thr_p = float(np.quantile(nat_h, 0.99))
            c_aucs, c_tprs, c_paucs = [], [], []
            cur_h = 0
            for c in te_cells:
                kl = len(syn_folds[c][0][1])
                sc_h = syn_h[cur_h : cur_h + kl]
                cur_h += kl
                c_aucs.append(float(roc_auc_score(np.r_[np.ones(kl), np.zeros(len(nat_h))], np.r_[sc_h, nat_h])))
                c_paucs.append(float(roc_auc_score(np.r_[np.ones(kl), np.zeros(len(nat_h))], np.r_[sc_h, nat_h], max_fpr=0.02)))
                c_tprs.append(float(np.mean(sc_h > thr_p)))

            w_aucs, w_paucs, w_tprs = [], [], []
            if te_w55_cells and len(w55_h) > 0:
                cur_wh = 0
                for wc in te_w55_cells:
                    kw = len(w55_eval_offsets[wc])
                    sw_h = w55_h[cur_wh : cur_wh + kw]
                    cur_wh += kw
                    if w55_clean_mask_cov80 is not None and wc in w55_slice_by_cell:
                        st_we, en_we = w55_slice_by_cell[wc]
                        mc = w55_clean_mask_cov80[st_we:en_we]
                        sw_cl = sw_h[mc] if (len(mc) == len(sw_h) and np.any(mc)) else np.empty(0, dtype=np.float32)
                    else:
                        sw_cl = sw_h
                    if len(sw_cl) > 0:
                        w_aucs.append(float(roc_auc_score(np.r_[np.ones(len(sw_cl)), np.zeros(len(nat_h))], np.r_[sw_cl, nat_h])))
                        w_paucs.append(float(roc_auc_score(np.r_[np.ones(len(sw_cl)), np.zeros(len(nat_h))], np.r_[sw_cl, nat_h], max_fpr=0.02)))
                        w_tprs.append(float(np.mean(sw_cl > thr_p)))

            group_holdout_res[h_name][m] = {
                "auroc": float(np.mean(c_aucs)),
                "pauc2": float(np.mean(c_paucs)),
                "tpr_1pct_pool": float(np.mean(c_tprs)),
                "w55_clean_auroc": float(np.mean(w_aucs)) if w_aucs else float("nan"),
                "w55_clean_pauc2": float(np.mean(w_paucs)) if w_paucs else float("nan"),
                "w55_clean_tpr_1pct_pool": float(np.mean(w_tprs)) if w_tprs else float("nan"),
                "n_te_cells": float(len(te_cells)),
            }

    # Determine checkpoint source first so fallback single-fold checkpoints get fold-matched thresholds
    ckpt_out = Path(args.checkpoint_out)
    src_meta = None
    src_only_fold: Optional[int] = None
    if not args.skip_final_prod and "final_prod" in task_outputs:
        fp = torch.load(task_outputs["final_prod"], map_location="cpu", weights_only=False)
        src_meta = fp["meta"]
    elif fold_ckpt_entries:
        src_meta = fold_ckpt_entries[0]
        src_only_fold = int(src_meta["fold"])

    def _nat_thresholds_for(mode_s: str, only_fold: Optional[int] = src_only_fold) -> Dict[str, float]:
        nat_lg = oof_logits[mode_s][nat_global_idx]
        valid_m = ~np.isnan(nat_lg)
        if only_fold is not None:
            valid_m = valid_m & (oof_fold_idx[nat_global_idx] == int(only_fold))
        nat_v = nat_lg[valid_m]
        strata_v = strata[valid_m]
        th = {
            "logit_1pct_fpr": float(np.quantile(nat_v, 0.99)),
            "logit_0p5pct_fpr": float(np.quantile(nat_v, 0.995)),
        }
        if np.any(strata_v == "Pre2021_InDist"):
            th["logit_1pct_fpr_indist"] = float(np.quantile(nat_v[strata_v == "Pre2021_InDist"], 0.99))
        if np.any(strata_v == "DarkMatter_Metagenomic"):
            th["logit_1pct_fpr_darkmatter"] = float(np.quantile(nat_v[strata_v == "DarkMatter_Metagenomic"], 0.99))
        if has_excised_domains and np.any(strata_v == "Excised_Domains"):
            th["logit_1pct_fpr_domains"] = float(np.quantile(nat_v[strata_v == "Excised_Domains"], 0.99))
        return th

    # Winner selection: keep W5.5 stress holdout strictly untouched; use Part-B cell-balanced `pAUC@2%` + `@1%Pool`!
    scored_v27 = []
    for cm in cand_modes:
        if not res_b[cm]["cell_bal_tpr_1pct_pool"]:
            continue
        cb_pa2 = float(np.mean(res_b[cm]["cell_bal_pauroc_2pct"]))
        cb_p = float(np.mean(res_b[cm]["cell_bal_tpr_1pct_pool"]))
        cb_auc = float(np.mean(res_b[cm]["cell_bal_auroc"]))
        dm_f = float(np.nanmean(res_b[cm]["fpr_dark_at_indist1"]))
        ex_f = float(np.nanmean(res_b[cm]["fpr_domains_at_indist1"]))
        ok_f = (np.isnan(dm_f) or dm_f <= 0.025) and (np.isnan(ex_f) or ex_f <= 0.025)
        scored_v27.append(((1 if ok_f else 0, cb_pa2, cb_p, cb_auc), cm))
    scored_v27.sort(key=lambda x: x[0], reverse=True)
    winner_mode = scored_v27[0][1]

    # Save checkpoints

    if src_meta is not None:
        saved_by_mode: Dict[str, Path] = {}
        adp_r = int(args.proj_adapter_r)

        p_hb = ckpt_out.with_name(f"{ckpt_out.stem}_head16_best{ckpt_out.suffix}")
        save_v27_checkpoint(
            p_hb, "v27_head16_best", src_meta["preprocessor_state_dict"], src_meta["head16_best_state_dict"],
            thresholds=_nat_thresholds_for("v27_head16_best"),
            metadata={"folds_evaluated": selected_folds, "best_seed_idx": src_meta["best_head16_seed_idx"]},
            adapter_r=adp_r,
        )
        saved_by_mode["v27_head16_best"] = p_hb

        p_he = ckpt_out.with_name(f"{ckpt_out.stem}_head16_ens{ckpt_out.suffix}")
        save_v27_checkpoint(
            p_he, "v27_head16_ens", src_meta["preprocessor_state_dict"], None,
            head_state_dicts=src_meta["head16_state_dicts"],
            thresholds=_nat_thresholds_for("v27_head16_ens"),
            metadata={"folds_evaluated": selected_folds, "n_seeds": len(src_meta["head16_state_dicts"])},
            adapter_r=adp_r,
        )
        saved_by_mode["v27_head16_ens"] = p_he

        if do_ablate_l12:
            if src_meta.get("head16_152_state_dicts"):
                p_152b = ckpt_out.with_name(f"{ckpt_out.stem}_head16_152d_best{ckpt_out.suffix}")
                save_v27_checkpoint(
                    p_152b, "v27_head16_152d_best", src_meta["preprocessor_152_state_dict"], src_meta["head16_152_best_state_dict"],
                    thresholds=_nat_thresholds_for("v27_head16_152d_best"),
                    metadata={"folds_evaluated": selected_folds}, adapter_r=adp_r,
                )
                saved_by_mode["v27_head16_152d_best"] = p_152b
                p_152e = ckpt_out.with_name(f"{ckpt_out.stem}_head16_152d_ens{ckpt_out.suffix}")
                save_v27_checkpoint(
                    p_152e, "v27_head16_152d_ens", src_meta["preprocessor_152_state_dict"], None,
                    head_state_dicts=src_meta["head16_152_state_dicts"],
                    thresholds=_nat_thresholds_for("v27_head16_152d_ens"),
                    metadata={"folds_evaluated": selected_folds, "n_seeds": len(src_meta["head16_152_state_dicts"])},
                    adapter_r=adp_r,
                )
                saved_by_mode["v27_head16_152d_ens"] = p_152e
            if src_meta.get("head16_186_state_dicts") and src_meta.get("preprocessor_186_state_dict") is not None:
                p_186b = ckpt_out.with_name(f"{ckpt_out.stem}_head16_186d_best{ckpt_out.suffix}")
                save_v27_checkpoint(
                    p_186b, "v27_head16_186d_best", src_meta["preprocessor_186_state_dict"], src_meta["head16_186_best_state_dict"],
                    thresholds=_nat_thresholds_for("v27_head16_186d_best"),
                    metadata={"folds_evaluated": selected_folds}, adapter_r=adp_r,
                )
                saved_by_mode["v27_head16_186d_best"] = p_186b
                p_186e = ckpt_out.with_name(f"{ckpt_out.stem}_head16_186d_ens{ckpt_out.suffix}")
                save_v27_checkpoint(
                    p_186e, "v27_head16_186d_ens", src_meta["preprocessor_186_state_dict"], None,
                    head_state_dicts=src_meta["head16_186_state_dicts"],
                    thresholds=_nat_thresholds_for("v27_head16_186d_ens"),
                    metadata={"folds_evaluated": selected_folds, "n_seeds": len(src_meta["head16_186_state_dicts"])},
                    adapter_r=adp_r,
                )
                saved_by_mode["v27_head16_186d_ens"] = p_186e

        a_w = float(args.wise_alpha)
        for arm in arm_specs:
            arm_m = src_meta["arms"][arm.arm_key]
            init_sd = src_meta["v27_head5_init_state_dict"]

            p_arm = ckpt_out.with_name(f"{ckpt_out.stem}_{arm.mode_name}{ckpt_out.suffix}")
            save_v27_checkpoint(
                p_arm, arm.mode_name, arm_m["prep_sd"], arm_m["head_sd"],
                thresholds=_nat_thresholds_for(arm.mode_name),
                metadata={"folds_evaluated": selected_folds, "spectrum": arm_m["spectrum"]},
                lora_state_dict=arm_m["lora_sd"], lora_config=arm_m["lora_cfg"],
                wise_scale_mult=1.0, adapter_r=adp_r,
            )
            saved_by_mode[arm.mode_name] = p_arm

            p_be = ckpt_out.with_name(f"{ckpt_out.stem}_{arm.bestep_mode_name}{ckpt_out.suffix}")
            save_v27_checkpoint(
                p_be, arm.bestep_mode_name, arm_m["bestep_prep_sd"], arm_m["bestep_head_sd"],
                thresholds=_nat_thresholds_for(arm.bestep_mode_name),
                metadata={"folds_evaluated": selected_folds, "best_epoch": arm_m["best_epoch"], "spectrum": arm_m["spectrum_bestep"]},
                lora_state_dict=arm_m["bestep_lora_sd"], lora_config=arm_m["lora_cfg"],
                wise_scale_mult=1.0, adapter_r=adp_r,
            )
            saved_by_mode[arm.bestep_mode_name] = p_be

            wise_sd = {k: (1.0 - a_w) * init_sd[k] + a_w * arm_m["head_sd"][k] for k in arm_m["head_sd"]}
            p_wis = ckpt_out.with_name(f"{ckpt_out.stem}_{arm.wise_mode_name}{ckpt_out.suffix}")
            save_v27_checkpoint(
                p_wis, arm.wise_mode_name, arm_m["prep_sd"], wise_sd,
                thresholds=_nat_thresholds_for(arm.wise_mode_name),
                metadata={"folds_evaluated": selected_folds, "wise_alpha": a_w, "spectrum": arm_m["spectrum"]},
                lora_state_dict=arm_m["lora_sd"], lora_config=arm_m["lora_cfg"],
                wise_scale_mult=a_w, adapter_r=adp_r,
            )
            saved_by_mode[arm.wise_mode_name] = p_wis

            p_bw = ckpt_out.with_name(f"{ckpt_out.stem}_{arm.bestwise_mode_name}{ckpt_out.suffix}")
            save_v27_checkpoint(
                p_bw, arm.bestwise_mode_name, arm_m["bestwise_prep_sd"], arm_m["bestwise_head_sd"],
                thresholds=_nat_thresholds_for(arm.bestwise_mode_name),
                metadata={"folds_evaluated": selected_folds, "bestwise_epoch": arm_m["bestwise_epoch"], "bestwise_alpha": arm_m["bestwise_alpha"]},
                lora_state_dict=arm_m["bestwise_lora_sd"], lora_config=arm_m["lora_cfg"],
                wise_scale_mult=float(arm_m["bestwise_alpha"]), adapter_r=adp_r,
            )
            saved_by_mode[arm.bestwise_mode_name] = p_bw

        best_arm_k = src_meta.get("best_oob_lora_arm_key")
        best_var = src_meta.get("best_oob_lora_variant", "bestwise")
        if best_arm_k and best_arm_k in src_meta["arms"]:
            bm = src_meta["arms"][best_arm_k]
            if best_var == "bestep":
                l_prep, l_head, l_lora, l_sc = bm["bestep_prep_sd"], bm["bestep_head_sd"], bm["bestep_lora_sd"], 1.0
            else:
                l_prep, l_head, l_lora, l_sc = bm["bestwise_prep_sd"], bm["bestwise_head_sd"], bm["bestwise_lora_sd"], float(bm["bestwise_alpha"])
            p_ens = ckpt_out.with_name(f"{ckpt_out.stem}_ens_head_lora{ckpt_out.suffix}")
            save_v27_checkpoint(
                p_ens, "v27_ens_head_lora", src_meta["preprocessor_state_dict"], None,
                thresholds=_nat_thresholds_for("v27_ens_head_lora"),
                metadata={"folds_evaluated": selected_folds, "best_oob_lora_mode": src_meta.get("best_oob_lora_mode")},
                adapter_r=adp_r,
                ensemble_components={
                    "w_frozen": 0.5,
                    "frozen_prep_sd": src_meta["preprocessor_state_dict"],
                    "frozen_head_sds": src_meta["head16_state_dicts"],
                    "lora_prep_sd": l_prep,
                    "lora_head_sd": l_head,
                    "lora_state_dict": l_lora,
                    "lora_config": bm["lora_cfg"],
                    "wise_scale_mult": l_sc,
                },
            )
            saved_by_mode["v27_ens_head_lora"] = p_ens

        shutil.copy2(saved_by_mode[winner_mode], ckpt_out)
        print(f"[Select v2.7 Winner] Selected `{winner_mode}` -> {ckpt_out}", flush=True)

    if args.fold_checkpoints_out:
        f_out = Path(args.fold_checkpoints_out)
        f_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format_version": "v2.7_folds",
                "selected_winner": winner_mode,
                "evaluated_folds": selected_folds,
                "wise_alpha": float(args.wise_alpha),
                "wise_alphas": v26.parse_wise_alphas(args.wise_alphas),
                "folds": fold_ckpt_entries,
            },
            f_out,
        )
        print(f"[saved] v2.7 fold checkpoints -> {f_out}", flush=True)

    # Write OOF TSV
    if args.oof_out:
        oof_p = Path(args.oof_out)
        oof_p.parent.mkdir(parents=True, exist_ok=True)
        m_cols = []
        for m in report_modes:
            m_cols.extend([f"logit_{m}", f"fold_thr_1pct_{m}", f"pred_1pct_{m}"])
        hdr = ["kind", "source", "arch", "conditioning", "local_idx", "global_idx", "fold", "raw_len", "int_len"] + m_cols
        lines = ["\t".join(hdr)]

        def _row(kind_s: str, src_s: str, arch_s: str, cond_s: str, loc_i: int, gi: int) -> Optional[str]:
            if oof_fold_idx[gi] < 0:
                return None
            vals = [
                kind_s, src_s, arch_s, cond_s, str(loc_i), str(gi), str(int(oof_fold_idx[gi])),
                str(len(all_seqs[gi])), str(len(view_specs[gi][1])),
            ]
            for m in report_modes:
                lg = float(oof_logits[m][gi])
                th = float(oof_fold_thr[m][gi])
                pr = int(not math.isnan(lg) and not math.isnan(th) and lg > th)
                vals.extend([f"{lg:.5f}", f"{th:.5f}", str(pr)])
            return "\t".join(vals)

        for li in range(len(nat.seqs)):
            r_s = _row("natural", nat.strata[li], "Natural", "natural", li, int(nat_global_idx[li]))
            if r_s is not None:
                lines.append(r_s)
        for cname in clean_names:
            sp = cells[cname].spec
            for li, gi in enumerate(cell_global_offsets[cname]):
                r_s = _row("synthetic", cname, sp.arch, sp.conditioning, li, int(gi))
                if r_s is not None:
                    lines.append(r_s)
        oof_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[written] OOF predictions ({len(lines) - 1} evaluated rows) -> {oof_p}", flush=True)

    # Write W5.5 stress TSV (including `<25%-ID` cleanliness flags!)
    if args.w55_stress_out and len(w55_all_eval_global) > 0 and w55_eval_slices:
        w55_p = Path(args.w55_stress_out)
        w55_p.parent.mkdir(parents=True, exist_ok=True)
        w55_write_modes = [m for m in report_modes if (m not in ref_has_w55 or ref_has_w55[m])]
        w_hdr = [
            "cell", "arch", "conditioning", "local_idx", "global_idx", "raw_len", "int_len",
            "is_clean_lt25_cov80", "is_clean_lt25_cov50",
        ] + [f"ens_logit_{m}" for m in w55_write_modes]
        w_lines = ["\t".join(w_hdr)]
        for cname, st_we, _en_we in w55_eval_slices:
            wp = w55_pools[cname]
            for k_i, gi in enumerate(w55_eval_offsets[cname]):
                pos_we = st_we + k_i
                c80 = int(w55_clean_mask_cov80[pos_we]) if w55_clean_mask_cov80 is not None else 1
                c50 = int(w55_clean_mask_cov50[pos_we]) if w55_clean_mask_cov50 is not None else 1
                row_w = [
                    cname, wp.arch, wp.conditioning, str(k_i), str(int(gi)),
                    str(len(all_seqs[int(gi)])), str(len(view_specs[int(gi)][1])),
                    str(c80), str(c50),
                ] + [f"{float(w55_ens_logits[m][pos_we]):.5f}" for m in w55_write_modes]
                w_lines.append("\t".join(row_w))
        w55_p.write_text("\n".join(w_lines) + "\n", encoding="utf-8")
        print(f"[written] Wave-5.5 unseen stress-eval predictions ({len(w_lines) - 1} rows) -> {w55_p}", flush=True)

    # -------------------------------------------------------------------------
    # Comprehensive v2.7 Report
    # -------------------------------------------------------------------------
    def mv(m: str, k: str) -> float:
        arr = np.asarray(res_b[m].get(k, []), dtype=np.float64)
        if arr.size == 0 or bool(np.all(np.isnan(arr))):
            return float("nan")
        return float(np.nanmean(arr))

    def fpct(v: float, w: int = 7) -> str:
        return f"{'n/a':>{w}}" if math.isnan(v) else f"{v * 100:{w - 1}.2f}%"

    def _mode_disp(m: str) -> str:
        cov = ref_covered_folds.get(m)
        if cov is not None and len(cov) < len(selected_folds):
            return f"{m} (F{','.join(str(x) for x in cov)})"
        return m

    def fp4(v: float, w: int = 8) -> str:
        return f"{'n/a':>{w}}" if math.isnan(v) else f"{v:{w}.4f}"

    f0_meta = fold_ckpt_entries[0] if fold_ckpt_entries else {}
    stage_b_lbl = "STAGE-A ONLY" if args.skip_lora else f"r={args.lora_r} LoRA ({args.lora_epochs} ep)"
    rep: List[str] = []
    rep.append("=" * 162)
    rep.append(
        f"PER-TOKEN DETECTOR {run_ver.upper()} REPORT: CLEAN {dim_lbl} HEAD (0 x_global) + HEADLINE pAUC@2% + OOB-ANCHORED tau_nat + "
        f"{args.stage_a_seeds}-SEED STAGE-A + {stage_b_lbl}"
    )
    rep.append("=" * 162)
    grad_prof = str(getattr(args, "syn_grad_budget_profile", "v27") or "v27")
    caps_lbl = (
        ("v2.7_decoupled_grad(uncapped)" if grad_prof == "v27" else f"{grad_prof}_decoupled_grad(uncapped)")
        if bool(getattr(args, "v27_decouple_caps_and_grad", True))
        else ("OFF(uncapped)" if args.v27_disable_syn_cell_caps else "v2.7_rebalanced")
    )
    if bool(getattr(args, "stage_b_crossfit", False)):
        init_lbl = f"crossfit_2x{args.stage_a_seeds}ens"
    elif bool(getattr(args, "stage_b_init_from_head16", False)):
        init_lbl = f"head{args.epochs}_best"
    else:
        init_lbl = f"head{args.head_warmup_epochs}_init"
    pm_rep = f", paired={f0_meta.get('paired_training_mode', 'off')}(w={f0_meta.get('paired_loss_weight', 0.0):.2f},m={f0_meta.get('paired_margin', 2.5):.1f})" if f0_meta.get("paired_training_mode", "off") != "off" else ""
    oobp_drop_n = int(f0_meta.get("n_dropped_oob_nat_paired_syn_v27", 0))
    oobp_rep = f", drop_oobp_syn={oobp_drop_n}" if oobp_drop_n > 0 else ""
    unp_drop_n = int(f0_meta.get("n_dropped_unpaired_syn_v27", 0))
    unp_rep = f", drop_unp_syn={unp_drop_n}" if unp_drop_n > 0 else ""
    bg_mode_rep = str(f0_meta.get("matched_family_bg_mode", getattr(args, "matched_family_bg_mode", "decoupled")))
    add_bg_rep = "+add_bg" if bool(f0_meta.get("matched_family_additive_bg", getattr(args, "matched_family_additive_bg", False))) else ""
    mf_rep = (
        f", mf_nat={f0_meta.get('n_matched_family_nat_v27', 0)} "
        f"(pairs={f0_meta.get('n_matched_family_pairs_v27', 0)}, bg={bg_mode_rep}{add_bg_rep}, drop_col_syn={f0_meta.get('n_dropped_colliding_syn_v27', 0)}"
        f"{oobp_rep}{unp_rep}{pm_rep})"
        if (
            f0_meta.get("n_matched_family_nat_v27", 0) > 0
            or f0_meta.get("n_dropped_colliding_syn_v27", 0) > 0
            or oobp_drop_n > 0
        )
        else ""
    )
    rep.append(
        f"  Protocol: folds={selected_folds}/{N_FOLDS}, arms={[a.mode_name for a in arm_specs]}, "
        f"init={init_lbl}, scalars={sc_mode}, use_all_aux_nat={bool(getattr(args, 'use_all_aux_nat', False))}, "
        f"tau_mode={args.stage_b_tau_mode}, caps={caps_lbl}, "
        f"pos_canon={f0_meta.get('n_total_pos_canon_v27', 0)} (pb_extra={f0_meta.get('n_extra_partb_v27', 0)}, w55={f0_meta.get('n_mined_w55_v27', 0)}, w6={f0_meta.get('n_mined_w6_v27', 0)}), "
        f"neg_canon={f0_meta.get('n_total_neg_canon_v27', 0)} (aux_nat={f0_meta.get('n_mined_aux_nat_v27', 0)} {f0_meta.get('per_stratum_mined_nat_v27', {})}{mf_rep}), "
        f"oob_val=({f0_meta.get('n_oob_val_nat', 0)} nat, {f0_meta.get('n_oob_val_syn', 0)} syn across {f0_meta.get('n_oob_val_cells', 0)} cells) | Winner={winner_mode}"
    )
    rep.append("")
    rep.append(f"1. HEADLINE PART B (PRIMARY = CB pAUC@2%): CELL-BALANCED (31 CELLS) & LARGE-N ({len(large_n_cells)} CELLS >=80/FOLD) (FOLDS={selected_folds}):")
    rep.append(
        f"  {'Mode':<28} | {'CB pAUC2':>8} | {'LgN pAUC2':>9} | {'FoldSD':>6} | {'CB AUROC':>8} | {'CB@1%Pool':>9} | "
        f"{'LgN@1%P':>8} | {'CB@1%InD':>8} | {'CB@1%Post':>9} | {'CB@1%Dark':>9} | {'CB@1%Dom':>8} | {'Z-Match':>7}"
    )
    rep.append("  " + "-" * 149)
    for m in report_modes:
        if not res_b[m]["cell_bal_pauroc_2pct"]:
            continue
        pa_arr = res_b[m]["cell_bal_pauroc_2pct"]
        fsd_s = f"{float(np.std(pa_arr)):6.4f}" if len(pa_arr) >= 2 else "   n/a"
        rep.append(
            f"  {_mode_disp(m):<28} | {mv(m,'cell_bal_pauroc_2pct'):8.4f} | {fp4(mv(m,'large_n_cb_pauroc_2pct'), 9)} | {fsd_s} | "
            f"{mv(m,'cell_bal_auroc'):8.3f} | {mv(m,'cell_bal_tpr_1pct_pool')*100:8.2f}% | {fpct(mv(m,'large_n_cb_tpr_1pct_pool'),8)} | "
            f"{mv(m,'cell_bal_tpr_1pct_indist')*100:7.2f}% | {fpct(mv(m,'cell_bal_tpr_1pct_post'),9)} | "
            f"{fpct(mv(m,'cell_bal_tpr_1pct_dark'),9)} | {fpct(mv(m,'cell_bal_tpr_1pct_domains'),8)} | "
            f"{mv(m,'z_matched_auroc'):7.3f}"
        )

    rep.append("")
    rep.append("1b. LOGIT CALIBRATION & RIGHT-TAIL SPREAD AUDIT (EVALUATED OOF FOLDS):")
    rep.append(
        f"  {'Mode':<28} | {'Nat q50':>8} | {'Nat q95':>8} | {'Nat q99':>8} | {'Nat Max':>8} | "
        f"{'Syn q25':>8} | {'Syn q50':>8} | {'Syn q75':>8} | {'SynMax':>8} | {'q50-q99':>8}"
    )
    rep.append("  " + "-" * 124)
    for m in report_modes:
        nat_oof = oof_logits[m][nat_global_idx]
        syn_oof = oof_logits[m][len(nat.seqs) : n_locked_benchmark]
        nv = nat_oof[~np.isnan(nat_oof)]
        sv = syn_oof[~np.isnan(syn_oof)]
        if len(nv) > 0 and len(sv) > 0:
            nq50, nq95, nq99, nmax = np.quantile(nv, [0.50, 0.95, 0.99, 1.0])
            sq25, sq50, sq75, smax = np.quantile(sv, [0.25, 0.50, 0.75, 1.0])
            rep.append(
                f"  {_mode_disp(m):<28} | {nq50:+8.2f} | {nq95:+8.2f} | {nq99:+8.2f} | {nmax:+8.2f} | "
                f"{sq25:+8.2f} | {sq50:+8.2f} | {sq75:+8.2f} | {smax:+8.2f} | {sq50 - nq99:+8.2f}"
            )

    if any(sp_map for _, sp_map in fold_spectra):
        rep.append("")
        rep.append("1c. LORA SINGULAR-VALUE SPECTRUM & ATTN vs. FFN UPDATE AUDIT:")
        rep.append(
            f"  {'Fold / Arm':<30} | {'Rank r':>6} | {'EffRank':>8} | {'S_8/S_1':>8} | {'S_r/S_1':>8} | {'||dW_attn||':>11} | {'||dW_ffn||':>10}"
        )
        rep.append("  " + "-" * 96)
        for fi, sp_map in fold_spectra:
            for m_arm, sd_s in sp_map.items():
                rep.append(
                    f"  {f'F{fi} {m_arm}':<30} | {int(sd_s['r']):6d} | {sd_s['erank']:8.2f} | "
                    f"{sd_s['s8_over_s1']:8.3f} | {sd_s['send_over_s1']:8.3f} | "
                    f"{sd_s['mean_frob_attn']:11.3f} | {sd_s['mean_frob_ffn']:10.3f}"
                )

    if epoch_curve_rows:
        rep.append("")
        rep.append("1d. EPOCH-BY-EPOCH TRAJECTORY (* = LEAK-FREE cb_pAUC@2% OOB-VAL SELECTED `bestep`):")
        rep.append(
            f"  {'Fold / Arm / Ep':<30} | {'TrLoss':>6} | {'tauSyn':>6} | {'tauNat':>6} | {'trTau':>6} | "
            f"{'OOBq99':>6} | {'OOBpA2':>6} | {'PBpA2':>6} | {'PB@1%P':>7} | {'Natq99':>6} | "
            f"{'W55ClnpA2':>9} | {'W55pA2':>6} | {'W55Cln%':>7}"
        )
        rep.append("  " + "-" * 147)
        for er in epoch_curve_rows:
            st_mark = "*" if er["is_bestep"] else " "
            lbl_e = f"F{er['fold']} {er['arm']} ep{er['epoch']}{st_mark}"
            oq = f"{er['oob_q99']:+6.2f}" if not math.isnan(er["oob_q99"]) else "   n/a"
            op = f"{er['oob_cb_pauc2']:6.4f}" if not math.isnan(er["oob_cb_pauc2"]) else "   n/a"
            pbpa = f"{er.get('pb_cb_pauc2', float('nan')):6.4f}" if not math.isnan(er.get("pb_cb_pauc2", float("nan"))) else "   n/a"
            wclpa = f"{er.get('w55_clean_cb_pauc2', float('nan')):9.4f}" if not math.isnan(er.get("w55_clean_cb_pauc2", float("nan"))) else "      n/a"
            wpa = f"{er.get('w55_cb_pauc2', er['w55_pauc2']):6.4f}" if not math.isnan(er.get("w55_cb_pauc2", er["w55_pauc2"])) else "   n/a"
            wcl_s = f"{er['w55_clean_cb_pool']*100:6.2f}%" if not math.isnan(er["w55_clean_cb_pool"]) else "    n/a"
            rep.append(
                f"  {lbl_e:<30} | {er['train_loss']:6.4f} | {er['eff_syn_tau']:+6.2f} | {er['eff_nat_tau']:+6.2f} | "
                f"{er['train_tau_obs']:+6.2f} | {oq} | {op} | {pbpa} | {er['pb_cb_pool']*100:6.2f}% | "
                f"{er['nat_q99']:+6.2f} | {wclpa} | {wpa} | {wcl_s}"
            )

    if wise_curve_rows:
        rep.append("")
        rep.append("1e. FINE-GRAINED WiSE-FT INTERPOLATION CURVE (SYNCHRONIZED LoRA + LowRankProjAdapter + HEAD):")
        rep.append(
            f"  {'Fold / Arm':<26} | {'alpha':<12} | {'OOBq99':>6} | {'OOBpA2':>6} | {'PBpA2':>6} | "
            f"{'PB AUC':>6} | {'PB@1%P':>7} | {'Natq99':>6} | {'W55ClnpA2':>9} | {'W55pA2':>6} | {'W55Cln%':>7}"
        )
        rep.append("  " + "-" * 133)
        for wr in wise_curve_rows:
            lbl_w = f"F{wr['fold']} {wr['arm']}"
            oq = f"{wr['oob_q99']:+6.2f}" if not math.isnan(wr["oob_q99"]) else "   n/a"
            op = f"{wr['oob_cb_pauc2']:6.4f}" if not math.isnan(wr["oob_cb_pauc2"]) else "   n/a"
            pbpa = f"{wr.get('pb_cb_pauc2', float('nan')):6.4f}" if not math.isnan(wr.get("pb_cb_pauc2", float("nan"))) else "   n/a"
            wclpa = f"{wr.get('w55_clean_cb_pauc2', float('nan')):9.4f}" if not math.isnan(wr.get("w55_clean_cb_pauc2", float("nan"))) else "      n/a"
            wpa = f"{wr.get('w55_cb_pauc2', wr['w55_pauc2']):6.4f}" if not math.isnan(wr.get("w55_cb_pauc2", wr["w55_pauc2"])) else "   n/a"
            wcl_s = f"{wr['w55_clean_cb_pool']*100:6.2f}%" if not math.isnan(wr["w55_clean_cb_pool"]) else "    n/a"
            rep.append(
                f"  {lbl_w:<26} | {wr['alpha_tag']:<12} | {oq} | {op} | {pbpa} | "
                f"{wr['pb_cb_auroc']:6.3f} | {wr['pb_cb_pool']*100:6.2f}% | {wr['nat_q99']:+6.2f} | "
                f"{wclpa} | {wpa} | {wcl_s}"
            )

    w55_show_modes = [m for m in report_modes if len(res_b[m].get("w55_cell_bal_tpr_1pct_pool", [])) > 0]
    if w55_eval_slices and w55_show_modes:
        n_cln = int(np.sum(w55_clean_mask_cov80)) if w55_clean_mask_cov80 is not None else len(w55_all_eval_global)
        rep.append("")
        rep.append(
            f"2. HELD-OUT WAVE-5.5 HARD-EVADER STRESS-TEST (PRIMARY = Cln pAUC@2%): CLEAN <25%-ID ({n_cln} SEQS) & FULL ({len(w55_all_eval_global)} SEQS ACROSS {len(w55_eval_slices)} CELLS):"
        )
        rep.append(
            f"  {'Mode':<28} | {'Cln pAUC2':>9} | {'Clean AUC':>9} | {'Cln@1%Pool':>10} | {'Cln@1%InD':>9} || "
            f"{'All pAUC2':>9} | {'All AUC':>7} | {'All@1%Pool':>10} | {'All@1%InD':>9}"
        )
        rep.append("  " + "-" * 124)
        for m in w55_show_modes:
            ca = mv(m, "w55_clean_cb_auroc")
            cpa = mv(m, "w55_clean_cb_pauroc_2pct")
            cp = mv(m, "w55_clean_cb_tpr_1pct_pool")
            ci = mv(m, "w55_clean_cb_tpr_1pct_indist")
            ca_s = f"{ca:9.3f}" if not math.isnan(ca) else "      n/a"
            cpa_s = f"{cpa:9.4f}" if not math.isnan(cpa) else "      n/a"
            rep.append(
                f"  {_mode_disp(m):<28} | {cpa_s} | {ca_s} | {fpct(cp, 10)} | {fpct(ci, 9)} || "
                f"{mv(m,'w55_cell_bal_pauroc_2pct'):9.4f} | {mv(m,'w55_cell_bal_auroc'):7.3f} | "
                f"{mv(m,'w55_cell_bal_tpr_1pct_pool')*100:9.2f}% | {mv(m,'w55_cell_bal_tpr_1pct_indist')*100:8.2f}%"
            )

    rep.append("")
    rep.append("3. SUBGROUP FALSE POSITIVE, CONSTRUCT-CROP & THRESHOLD AUDIT:")
    rep.append(
        f"  {'Mode':<28} | {'Dark@InD1%':>10} | {'Post@InD1%':>10} | {'ExDom@InD1%':>11} | {'ExDom@Pool1%':>12} | "
        f"{'AA-Out@1%':>9} | {'E+K+A@1%':>8} | {'CropNatFPR':>10} | {'CropSynTPR':>10} | {'Mean q99':>9}"
    )
    rep.append("  " + "-" * 136)
    for m in report_modes:
        if not res_b[m]["fold_q99_pool"]:
            continue
        q99_m = mv(m, "fold_q99_pool")
        rep.append(
            f"  {_mode_disp(m):<28} | {mv(m,'fpr_dark_at_indist1')*100:9.2f}% | {mv(m,'fpr_post_at_indist1')*100:9.2f}% | "
            f"{fpct(mv(m,'fpr_domains_at_indist1'),11)} | {fpct(mv(m,'fpr_domains_at_pool1'),12)} | "
            f"{mv(m,'fpr_himahal_at_pool1')*100:8.2f}% | {mv(m,'fpr_eka_at_pool1')*100:7.2f}% | "
            f"{fpct(mv(m,'crop_nat_fpr_pool1'),10)} | {fpct(mv(m,'crop_syn_tpr_pool1'),10)} | {q99_m:+8.2f}"
        )

    # Section 3b: Synthetic-Homolog Natural FP Audit (`>=25%-ID` to train synthetics vs No-Hit)
    eval_nat_local = np.flatnonzero(oof_fold_idx[nat_global_idx] >= 0)
    if len(eval_nat_local) > 0:
        try:
            mm_bin_3b = find_mmseqs_binary(None)
        except FileNotFoundError:
            mm_bin_3b = None
        if mm_bin_3b is not None:
            q_nat_seqs = [all_seqs[int(nat_global_idx[li])] for li in eval_nat_local]
            t_syn_seqs: List[str] = []
            for cname in clean_names:
                t_syn_seqs.extend(cells[cname].seqs)
            for cname in w55_cell_names:
                t_syn_seqs.extend(all_seqs[int(g)] for g in w55_mine_offsets_clean[cname])
            for cname in wave6_cell_names:
                t_syn_seqs.extend(all_seqs[int(g)] for g in wave6_offsets_clean[cname])
            for cname in wave7_cell_names:
                t_syn_seqs.extend(all_seqs[int(g)] for g in wave7_offsets_clean[cname])
            for cname in wave71_cell_names:
                t_syn_seqs.extend(all_seqs[int(g)] for g in wave71_offsets_clean[cname])
            if t_syn_seqs:
                with tempfile.TemporaryDirectory(prefix="v27_synhom_fp_") as td_s3b:
                    best_fid_n, _, _ = run_mmseqs_hits(
                        mm_bin_3b, q_nat_seqs, t_syn_seqs, ["train_syn"] * len(t_syn_seqs),
                        Path(td_s3b), "nat_vs_syn", min_id=0.25, evalue="1e-2",
                        cov=0.50, cov_mode=2, max_seqs=200, threads=int(args.mmseqs_threads),
                    )
                hit_syn_m = best_fid_n >= 0.25
                eval_nat_st = strata[eval_nat_local]
                ind_m = eval_nat_st == "Pre2021_InDist"
                n_hit_all = int(np.sum(hit_syn_m))
                n_hit_ind = int(np.sum(hit_syn_m & ind_m))
                n_ind_tot = int(np.sum(ind_m))
                rep.append("")
                rep.append(
                    f"3b. SYNTHETIC-HOMOLOG NATURAL FP AUDIT (MMseqs2 >=25%-ID, cov>=50% to train syn: "
                    f"{n_hit_all}/{len(eval_nat_local)} all nat [{100*n_hit_all/len(eval_nat_local):.1f}%], "
                    f"{n_hit_ind}/{max(1, n_ind_tot)} Pre2021_InDist [{100*n_hit_ind/max(1, n_ind_tot):.1f}%]):"
                )
                rep.append(
                    f"  {'Mode':<28} | {'FPR(hit)':>8} | {'FPR(noh)':>8} | {'Ratio':>6} | "
                    f"{'q99(all->noh)':>14} | {'InD FPR(h/n)':>13} | {'InD q99(all->noh)':>17}"
                )
                rep.append("  " + "-" * 110)
                eval_nat_g = nat_global_idx[eval_nat_local]
                for m in report_modes:
                    nv_m_all = oof_logits[m][eval_nat_g]
                    valid_n = ~np.isnan(nv_m_all)
                    if not np.any(valid_n):
                        continue
                    nv_m = nv_m_all[valid_n]
                    th_m = oof_fold_thr[m][eval_nat_g][valid_n]
                    hit_v = hit_syn_m[valid_n]
                    ind_v = ind_m[valid_n]
                    q99_a = float(np.quantile(nv_m, 0.99))
                    q99_nh = float(np.quantile(nv_m[~hit_v], 0.99)) if np.any(~hit_v) else q99_a
                    use_th = th_m if np.all(np.isfinite(th_m)) else np.full_like(nv_m, q99_a)
                    fpr_h = float(np.mean(nv_m[hit_v] > use_th[hit_v])) if np.any(hit_v) else float("nan")
                    fpr_n = float(np.mean(nv_m[~hit_v] > use_th[~hit_v])) if np.any(~hit_v) else float("nan")
                    rat = (fpr_h / fpr_n) if (math.isfinite(fpr_h) and math.isfinite(fpr_n) and fpr_n > 1e-6) else float("nan")
                    rat_s = f"{rat:5.2f}x" if math.isfinite(rat) else "   n/a"
                    if np.any(ind_v & hit_v) and np.any(ind_v & ~hit_v):
                        ind_fh = float(np.mean(nv_m[ind_v & hit_v] > use_th[ind_v & hit_v]))
                        ind_fn = float(np.mean(nv_m[ind_v & ~hit_v] > use_th[ind_v & ~hit_v]))
                        ind_q_a = float(np.quantile(nv_m[ind_v], 0.99))
                        ind_q_nh = float(np.quantile(nv_m[ind_v & ~hit_v], 0.99))
                        ind_f_str = f"{ind_fh*100:5.1f}/{ind_fn*100:4.1f}%"
                        ind_q_str = f"{ind_q_a:+6.2f}->{ind_q_nh:+6.2f}"
                    else:
                        ind_f_str = "          n/a"
                        ind_q_str = "              n/a"
                    rep.append(
                        f"  {_mode_disp(m):<28} | {fpct(fpr_h,8)} | {fpct(fpr_n,8)} | {rat_s} | "
                        f"{q99_a:+6.2f}->{q99_nh:+6.2f} | {ind_f_str:>13} | {ind_q_str:>17}"
                    )

    if mini_loao_res:
        loao_cands: List[str] = []
        if any("v22_posneg_scr" in mini_loao_res[a] for a in mini_arches):
            loao_cands.append("v22_posneg_scr")
        if do_ablate_l12:
            loao_cands.extend(["v27_head16_152d_ens", "v27_head16_186d_ens"])
        else:
            loao_cands.append("v27_head16_ens")
        for a in arm_specs:
            loao_cands.extend([a.bestep_mode_name, a.bestwise_mode_name])
        if "v27_ens_head_lora" in trained_modes:
            loao_cands.append("v27_ens_head_lora")
        loao_show = [m for m in loao_cands if m in trained_modes]

        rep.append("")
        rep.append("4a. HEADLINE HARD-EVADER MINI-LOAO PART-B (UNSEEN ARCHITECTURE ZERO-SHOT, FOLD 0 — pAUC@2% (TPR@1%)):")
        hdr_l = f"  {'Held-Out Arch':<16} | " + " | ".join(f"{m[-19:]:>19}" for m in loao_show)
        rep.append(hdr_l)
        rep.append("  " + "-" * (len(hdr_l) - 2))
        for arch_s in mini_arches:
            cols_l = [
                f"{mini_loao_res[arch_s][m]['pauc2']:.4f} ({mini_loao_res[arch_s][m]['tpr_1pct_pool']*100:4.1f}%)"
                if m in mini_loao_res[arch_s] else "                n/a"
                for m in loao_show
            ]
            rep.append(f"  {arch_s:<16} | " + " | ".join(f"{c:>19}" for c in cols_l))
        if len(mini_arches) >= 2:
            rep.append("  " + "-" * (len(hdr_l) - 2))
            mean_cols = []
            for m in loao_show:
                p_vals = [mini_loao_res[a][m]["pauc2"] for a in mini_arches if m in mini_loao_res[a]]
                t_vals = [mini_loao_res[a][m]["tpr_1pct_pool"] for a in mini_arches if m in mini_loao_res[a]]
                mean_cols.append(
                    f"{float(np.mean(p_vals)):.4f} ({float(np.mean(t_vals))*100:4.1f}%)" if p_vals else "                n/a"
                )
            rep.append(f"  {f'{len(mini_arches)}-Arch Mean':<16} | " + " | ".join(f"{c:>19}" for c in mean_cols))

        w55_loao_arches = [
            a for a in mini_arches
            if any(not math.isnan(mini_loao_res[a][m].get("w55_clean_pauc2", float("nan"))) for m in loao_show if m in mini_loao_res[a])
        ]
        if w55_loao_arches:
            rep.append("")
            rep.append("4b. HARD-EVADER MINI-LOAO CLEAN W5.5 <25%-ID (UNSEEN ARCHITECTURE ZERO-SHOT, FOLD 0 — pAUC@2% (TPR@1%)):")
            rep.append(hdr_l)
            rep.append("  " + "-" * (len(hdr_l) - 2))
            for arch_s in w55_loao_arches:
                cols_w = []
                for m in loao_show:
                    if m in mini_loao_res[arch_s] and not math.isnan(mini_loao_res[arch_s][m].get("w55_clean_pauc2", float("nan"))):
                        cols_w.append(
                            f"{mini_loao_res[arch_s][m]['w55_clean_pauc2']:.4f} ({mini_loao_res[arch_s][m]['w55_clean_tpr_1pct_pool']*100:4.1f}%)"
                        )
                    else:
                        cols_w.append("                n/a")
                rep.append(f"  {arch_s:<16} | " + " | ".join(f"{c:>19}" for c in cols_w))
            if len(w55_loao_arches) >= 2:
                rep.append("  " + "-" * (len(hdr_l) - 2))
                wmean_cols = []
                for m in loao_show:
                    p_vals = [
                        mini_loao_res[a][m]["w55_clean_pauc2"]
                        for a in w55_loao_arches
                        if m in mini_loao_res[a] and not math.isnan(mini_loao_res[a][m].get("w55_clean_pauc2", float("nan")))
                    ]
                    t_vals = [
                        mini_loao_res[a][m]["w55_clean_tpr_1pct_pool"]
                        for a in w55_loao_arches
                        if m in mini_loao_res[a] and not math.isnan(mini_loao_res[a][m].get("w55_clean_tpr_1pct_pool", float("nan")))
                    ]
                    wmean_cols.append(
                        f"{float(np.mean(p_vals)):.4f} ({float(np.mean(t_vals))*100:4.1f}%)" if p_vals else "                n/a"
                    )
                rep.append(f"  {f'{len(w55_loao_arches)}-Arch Mean':<16} | " + " | ".join(f"{c:>19}" for c in wmean_cols))

    if group_holdout_res:
        gh_cands: List[str] = []
        if do_ablate_l12:
            gh_cands.extend(["v27_head16_152d_ens", "v27_head16_186d_ens"])
        else:
            gh_cands.append("v27_head16_ens")
        for a in arm_specs:
            gh_cands.extend([a.bestep_mode_name, a.bestwise_mode_name])
        if "v27_ens_head_lora" in trained_modes:
            gh_cands.append("v27_ens_head_lora")
        gh_show = [m for m in gh_cands if m in trained_modes]
        gh_names = [hs["name"] for hs in gen_holdouts if hs["name"] in group_holdout_res]

        rep.append("")
        rep.append("4c. GENERALIZATION HOLDOUTS PART-B (LOFO / LEAVE-CONDITION-OUT, FOLD 0 — pAUC@2% (TPR@1%)):")
        hdr_g = f"  {'Holdout Group':<18} | " + " | ".join(f"{m[-19:]:>19}" for m in gh_show)
        rep.append(hdr_g)
        rep.append("  " + "-" * (len(hdr_g) - 2))
        for h_name in gh_names:
            cols_g = [
                f"{group_holdout_res[h_name][m]['pauc2']:.4f} ({group_holdout_res[h_name][m]['tpr_1pct_pool']*100:4.1f}%)"
                if m in group_holdout_res[h_name] else "                n/a"
                for m in gh_show
            ]
            rep.append(f"  {h_name:<18} | " + " | ".join(f"{c:>19}" for c in cols_g))

        w55_gh_names = [
            h_name for h_name in gh_names
            if any(not math.isnan(group_holdout_res[h_name][m].get("w55_clean_pauc2", float("nan"))) for m in gh_show if m in group_holdout_res[h_name])
        ]
        if w55_gh_names:
            rep.append("")
            rep.append("4d. GENERALIZATION HOLDOUTS CLEAN W5.5 <25%-ID (LOFO / LEAVE-CONDITION-OUT, FOLD 0 — pAUC@2% (TPR@1%)):")
            rep.append(hdr_g)
            rep.append("  " + "-" * (len(hdr_g) - 2))
            for h_name in w55_gh_names:
                cols_gw = []
                for m in gh_show:
                    if m in group_holdout_res[h_name] and not math.isnan(group_holdout_res[h_name][m].get("w55_clean_pauc2", float("nan"))):
                        cols_gw.append(
                            f"{group_holdout_res[h_name][m]['w55_clean_pauc2']:.4f} ({group_holdout_res[h_name][m]['w55_clean_tpr_1pct_pool']*100:4.1f}%)"
                        )
                    else:
                        cols_gw.append("                n/a")
                rep.append(f"  {h_name:<18} | " + " | ".join(f"{c:>19}" for c in cols_gw))

    rep.append("")
    rep.append(f"Completed in {time.time() - t_start:.1f}s.")
    report_text = "\n".join(rep) + "\n"
    print("\n" + report_text, flush=True)

    rep_out = Path(args.report_out)
    rep_out.parent.mkdir(parents=True, exist_ok=True)
    rep_out.write_text(report_text, encoding="utf-8")

    shutil.rmtree(work_dir, ignore_errors=True)
    return {
        "winner_mode": winner_mode,
        "res_b": res_b,
        "mini_loao": mini_loao_res,
        "group_holdouts": group_holdout_res,
        "epoch_curve": epoch_curve_rows,
        "wise_curve": wise_curve_rows,
    }


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Train & benchmark PerTokenDetector v2.7 (Clean 152d Head + OOB-Anchored tau_nat + cb_pAUC@2% OOB + Multi-Seed Stage A + Rebalanced Budgets)."
    )
    ap.add_argument("--natural-fasta", type=str, default=None)
    ap.add_argument("--wave5-dir", type=str, default=str(REPO_ROOT / "sequences_wave5_filtered"))
    ap.add_argument("--wave55-dir", type=str, default=str(REPO_ROOT / "sequences_wave55_filtered"))
    ap.add_argument("--wave6-dir", type=str, default=str(REPO_ROOT / "sequences_wave6_filtered"))
    ap.add_argument("--wave7-dir", type=str, default=None, help="Optional Wave-7 filtered FASTA directory (9 w7_*.fasta files).")
    ap.add_argument("--wave71-dir", type=str, default=None, help="Optional Wave-7.1 filtered FASTA directory (17 w71_*.fasta files).")
    ap.add_argument(
        "--w7-protmamba-keep-manifest",
        type=str,
        default=None,
        help="Optional Q(L)-balanced keep manifest TSV filtering w7_protmamba_qlfix.fasta to keep_ql_balanced==1 by syn_seq_sha256.",
    )
    ap.add_argument(
        "--w71-zymctrl-keep-manifest",
        type=str,
        default=None,
        help="Optional Q(L)-balanced keep manifest TSV filtering w71_zymctrl_{base,fulldist}.fasta to keep_ql_balanced==1 by syn_seq_sha256.",
    )
    ap.add_argument(
        "--syn-grad-budget-profile",
        type=str,
        default="v27",
        choices=("v27", "v3"),
        help="Per-cell positive gradient budget profile for decoupled w_pos weighting ('v27' default or 'v3' covering all 31 cells).",
    )
    ap.add_argument("--aux-natural-fasta", type=str, default=str(ROUND2_DIR / "natural_aux_hardmine_v26.fasta"))
    ap.add_argument("--aux-nat-caps", type=str, default=DEFAULT_V27_AUX_NAT_CAPS_STR)
    ap.add_argument("--aux-nat-fallback-cap", type=int, default=1500)
    ap.add_argument("--aux-nat-v22-cap-per-stratum", type=int, default=1500)
    ap.add_argument("--v27-nat-bnd-lo-q", type=float, default=0.75)
    ap.add_argument("--v27-nat-upper-q", type=float, default=0.997)
    ap.add_argument("--v27-w55-mine-margin", type=float, default=2.5)
    ap.add_argument("--wave6-cap-per-cell", type=int, default=0)
    ap.add_argument("--wave6-mine-margin", type=float, default=2.5)
    ap.add_argument(
        "--v27-disable-syn-cell-caps",
        action="store_true",
        help="Disable v2.7 rebalanced per-cell synthetic caps (uses all available W5.5 + W6 candidates).",
    )
    ap.add_argument(
        "--v27-legacy-coupled-caps",
        dest="v27_decouple_caps_and_grad",
        action="store_false",
        help="Revert to coupled sequence-count caps + flat w_pos=1.0 instead of uncapped pools + per-cell w_pos gradient budgets.",
    )
    ap.set_defaults(v27_decouple_caps_and_grad=True)
    ap.add_argument("--w55-clean-manifest", type=str, default=str(ROUND2_DIR / "w55_holdout_clean_manifest.tsv"))
    ap.add_argument(
        "--w55-train-excl-tsv",
        "--w55-train-leak-exclusions",
        dest="w55_train_excl_tsv",
        type=str,
        default=str(ROUND2_DIR / "w55_train_leak_exclusions.tsv"),
    )
    ap.add_argument("--no-filter-train-against-w55-holdout", dest="filter_train_against_w55_holdout", action="store_false")
    ap.set_defaults(filter_train_against_w55_holdout=True)
    ap.add_argument(
        "--aux-v26-strict-excl-tsv",
        type=str,
        default=str(ROUND2_DIR / "aux_v26_strict_exclusions.tsv"),
        help="Optional strict exclusion list of borderline AuxNatV26 IDs flagged at --max-seqs 5000 (applied if present).",
    )
    ap.add_argument(
        "--matched-family-pairs-tsv",
        type=str,
        default=None,
        help="Optional matched-family manifest (round2/matched_family_pairs_v27.tsv) enabling fold-safe 1:1 matched-family natural negatives.",
    )
    ap.add_argument(
        "--matched-family-nat-fasta",
        type=str,
        default=None,
        help="Optional matched-family natural FASTA (defaults to natural_matched_family_v27.fasta beside --matched-family-pairs-tsv).",
    )
    ap.add_argument(
        "--matched-family-drop-colliding-syn",
        action="store_true",
        help=(
            "Drop conditioned training synthetics (conditioning != 'uncond') whose matched natural or synthetic "
            "collided with nat12k/viral/w55h. Unconditional synthetics are never dropped; default is off so "
            "training-fold synthetics stay as unpaired positives while colliding naturals remain excluded."
        ),
    )
    ap.add_argument(
        "--matched-family-pair-weight-mult",
        type=float,
        default=1.0,
        help="Weight multiplier for matched naturals relative to their paired positive's w_pos (1.0 = exact 50:50 within-family balance).",
    )
    ap.add_argument(
        "--matched-family-bg-mode",
        type=str,
        default="decoupled",
        choices=("decoupled", "subtract_mf"),
        help=(
            "Unpaired background negative stratum weighting mode when matched-family pairs are active: "
            "'decoupled' (default, allocates target_bg_w directly by stratum shares without subtracting matched-family weight mf_s, "
            "preventing DarkMatter/Pre2021 starvation) or 'subtract_mf' (legacy v3.0 subtraction with 20%% floor)."
        ),
    )
    ap.add_argument(
        "--matched-family-bg-stratum-shares",
        type=str,
        default="",
        help=(
            "Optional comma-separated 'Stratum:weight' overrides for --matched-family-bg-mode decoupled "
            "(default: DarkMatter_Metagenomic:0.45,Pre2021_InDist:0.21,Post2021_Temporal:0.17,Excised_Domains:0.17)."
        ),
    )
    ap.add_argument(
        "--matched-family-additive-bg",
        action="store_true",
        help=(
            "Keep paired AuxV26 naturals inside the unbiased background pool (`neg_bg_canon`) and add "
            "their 1:1 within-family pair weight on top (`w_total = w_bg + w_mf`, zero duplicate rows). "
            "Prevents pairing selection bias from concentrating background negative weight on unpaired "
            "AFDB/homolog rejects (e.g. Cys-rich/high-GC DarkMatter leftovers)."
        ),
    )
    ap.add_argument(
        "--paired-training-mode",
        type=str,
        default="off",
        choices=("off", "hybrid", "matched_syn_only"),
        help=(
            "Optional matched-family paired training scheme: "
            "'off' (standard shuffled batches + marginal matched weights), "
            "'hybrid' (co-batch matched (syn_F, nat_F) pairs + within-family pairwise margin loss while keeping all unpaired de-novo synthetics & background naturals), "
            "or 'matched_syn_only' (co-batched paired training + background naturals, dropping unpaired synthetics)."
        ),
    )
    ap.add_argument(
        "--paired-loss-weight",
        type=float,
        default=0.50,
        help="Weight on shift-invariant within-family pairwise margin loss when --paired-training-mode != off (0.0 = co-batching only).",
    )
    ap.add_argument(
        "--paired-margin",
        type=float,
        default=2.5,
        help="Target logit margin (s_syn - s_nat) for within-family pairwise margin loss.",
    )
    ap.add_argument(
        "--paired-beta",
        type=float,
        default=1.5,
        help="Softplus sharpness for within-family pairwise margin loss.",
    )

    ap.add_argument("--oob-val-nat-size", type=int, default=4000)
    ap.add_argument(
        "--oob-carve-before-matched",
        action="store_true",
        help=(
            "Carve stratum-balanced OOB naturals from aux_elig_v27 AFTER stripping only eval_parent_forb, "
            "THEN strip cand_mf_nat_shas from remaining background negatives and exclude any synthetic "
            "whose 1:1 matched natural landed in oob_val_nat_global (prevents Post2021 OOB starvation)."
        ),
    )
    ap.add_argument("--oob-val-partb-per-cell", type=int, default=80)
    ap.add_argument("--oob-val-w55-frac", type=float, default=0.06)
    ap.add_argument("--oob-val-min-cell-n", type=int, default=20)
    ap.add_argument("--no-oob-val-mmseqs-filter", dest="oob_val_mmseqs_filter", action="store_false")
    ap.set_defaults(oob_val_mmseqs_filter=True)
    ap.add_argument("--mmseqs-threads", type=int, default=16)

    ap.add_argument("--v24-ref-oof", type=str, default=str(ROUND2_DIR / "oof_predictions_v2_4.tsv"))
    ap.add_argument("--v24-ref-w55", type=str, default=str(ROUND2_DIR / "wave55_stress_predictions_v2_4.tsv"))
    ap.add_argument("--v25-ref-oof", type=str, default=str(ROUND2_DIR / "oof_predictions_v2_5.tsv"))
    ap.add_argument("--v25-ref-w55", type=str, default=str(ROUND2_DIR / "wave55_stress_predictions_v2_5.tsv"))
    ap.add_argument("--v26-ref-oof", type=str, default=str(ROUND2_DIR / "oof_predictions_v2_6.tsv"))
    ap.add_argument("--v26-ref-w55", type=str, default=str(ROUND2_DIR / "wave55_stress_predictions_v2_6.tsv"))

    ap.add_argument("--wave55-holdout-frac", type=float, default=0.15)
    ap.add_argument("--wave55-mine-margin", type=float, default=1.0)
    ap.add_argument("--hard-nat-top-frac", type=float, default=0.15)
    ap.add_argument("--hard-nat-weight", type=float, default=2.2)
    ap.add_argument("--posneg-nat-weight", type=float, default=1.35)
    ap.add_argument("--crop-jitter-prob", type=float, default=0.35)
    ap.add_argument("--v22-global-drop-prob", type=float, default=0.30)

    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--folds", type=str, default=None)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--oob-epochs", type=int, default=8)
    ap.add_argument("--stage-a-seeds", type=int, default=3)
    ap.add_argument(
        "--stage-a-select",
        type=str,
        default="best_oob",
        choices=("best_oob", "swa_top3", "last"),
        help="Per-epoch Stage-A OOB selection mode (prevents overcooked Stage-A seeds).",
    )
    ap.add_argument(
        "--use-l12",
        action="store_true",
        help="Include ESM-2 L12 (`32` PCs + `cos12_24` + `cos12_33` -> `186d`) in Stage A & Stage B.",
    )
    ap.add_argument(
        "--ablate-l12",
        action="store_true",
        help="Train BOTH 152d (`L24+L33`) and 186d (`L12+L24+L33`) multi-seed Stage-A heads side-by-side.",
    )
    ap.add_argument("--n-pcs-l12", type=int, default=hd27.N_PCS_L12_DEFAULT)
    ap.add_argument(
        "--include-legacy-scalars",
        action="store_true",
        help="Alias for `--legacy-scalar-mode all6` (append all 6 legacy token scalars while keeping x_global deleted: 158d/192d).",
    )
    ap.add_argument(
        "--legacy-scalar-mode",
        type=str,
        default="none",
        choices=("none", "logit2", "all6"),
        help="Optional trailing token scalars while keeping x_global deleted: `none` (152d/186d), `logit2` (`margin_lp/3, rank_mass` -> 154d/188d, zero unsigned norms), or `all6` (`158d/192d`).",
    )
    ap.add_argument(
        "--use-all-aux-nat",
        action="store_true",
        help="Keep identical balanced OOB validation carving, then unlock 100%% of remaining aux naturals for training (~31.5k Fold-0 naturals).",
    )
    ap.add_argument(
        "--stage-b-crossfit",
        action="store_true",
        help="2-way cluster-aware stratified S0/S1 cross-fit: train frozen K-seed Head_A on S0 and Head_B on S1, then route S1->Head_A and S0->Head_B during Stage-B LoRA for 100%% out-of-sample gradients with zero wasted data.",
    )
    ap.add_argument(
        "--stage-b-init-from-head16",
        action="store_true",
        help="Initialize Stage-B LoRA from the converged OOB-selected Stage-A head (`v27_head16_best`) instead of a separate 5-epoch `head5_init` warmup.",
    )
    ap.add_argument("--v27-ref-oof", type=str, default=None, help="Optional baseline v2.7 OOF TSV for side-by-side ablation reference.")
    ap.add_argument("--v27-ref-w55", type=str, default=None, help="Optional baseline v2.7 W5.5 stress TSV for side-by-side ablation reference.")
    ap.add_argument("--l24-k-basis", type=int, default=220, help="Truncated-SVD basis rank for L24/L33 RawTokenCache (220 saves ~8.4 GB/worker vs 256).")
    ap.add_argument("--l12-k-basis", type=int, default=112)
    ap.add_argument(
        "--skip-lora",
        "--stage-a-only",
        dest="skip_lora",
        action="store_true",
        help="Skip Stage-B LoRA while still running multi-seed Stage A (+ L12 ablation) and 4-arch Mini-LOAO.",
    )
    ap.add_argument("--head-warmup-epochs", type=int, default=5)
    ap.add_argument("--head-warmup-lr", type=float, default=1.2e-3)
    ap.add_argument("--tail-loss-weight", type=float, default=0.60)
    ap.add_argument("--label-smooth", type=float, default=0.02)

    ap.add_argument("--stage-b-tau-mode", type=str, default="oob_anchor", choices=("oob_anchor", "frozen", "dynamic"))
    ap.add_argument("--proj-adapter-r", type=int, default=16)
    ap.add_argument("--proj-adapter-dropout", type=float, default=0.10)
    ap.add_argument("--proj-adapter-lr", type=float, default=3.0e-4)
    ap.add_argument("--proj-adapter-wd", type=float, default=0.08)

    ap.add_argument("--lora-arms", type=str, default="qkv,ffn")
    ap.add_argument("--lora-start-layer", type=int, default=16)
    ap.add_argument("--lora-end-layer", type=int, default=32)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument(
        "--lora-alpha",
        type=float,
        default=None,
        help="LoRA alpha (defaults to --lora-r so scaling=alpha/r=1.0 across all ranks).",
    )
    ap.add_argument("--early-cutoff-layer", type=int, default=15)
    ap.add_argument("--early-lr-mult", type=float, default=0.50)
    ap.add_argument("--attn-lora-dropout", type=float, default=0.10)
    ap.add_argument("--ffn-lora-dropout", type=float, default=0.15)
    ap.add_argument("--lora-epochs", type=int, default=3)
    ap.add_argument("--lora-micro-batch", type=int, default=32)
    ap.add_argument("--attn-lora-lr", type=float, default=1.2e-4)
    ap.add_argument("--ffn-lora-lr", type=float, default=6.0e-5)
    ap.add_argument("--attn-lora-wd", type=float, default=0.05)
    ap.add_argument("--ffn-lora-wd", type=float, default=0.12)
    ap.add_argument("--lora-head-lr", type=float, default=2.0e-5)
    ap.add_argument("--ckpt-every-n", type=int, default=2)
    ap.add_argument("--wise-alpha", type=float, default=0.50)
    ap.add_argument("--wise-alphas", type=str, default=DEFAULT_WISE_ALPHAS_STR)

    ap.add_argument("--extract-batch-size", type=int, default=80)
    ap.add_argument("--train-batch-size", type=int, default=256)
    ap.add_argument("--eval-batch-size", type=int, default=80)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--num-gpus", type=int, default=0)
    ap.add_argument("--gpu-slots", type=str, default=None)
    ap.add_argument("--mini-loao-archs", type=str, default="PoET-2,EvoDiff,Dayhoff,ProtMamba")
    ap.add_argument(
        "--generalization-holdouts",
        type=str,
        default="",
        help=(
            "Optional stricter LOFO / Leave-Condition-Out holdout specs on Fold 0 (comma-separated). "
            "Use 'lofo_default' for LOFO_SSM (Dayhoff+ProtMamba), LOFO_Diffusion (EvoDiff+DPLM+DPLM-2), "
            "LOFO_Structure (cond:structure), LOCO_Homolog (cond:homolog); or custom 'Name=arch:A+B|cond:C'."
        ),
    )
    ap.add_argument("--skip-loao", action="store_true")
    ap.add_argument("--skip-final-prod", action="store_true")
    ap.add_argument("--save-raw-cache", action="store_true")
    ap.add_argument("--reuse-raw-cache", action="store_true")
    ap.add_argument("--raw-cache-dir", type=str, default="/root/plm_gen/_v27_raw_cache")

    ap.add_argument("--run-version", type=str, default="v2.7", help="Version label for banner/report headers (e.g., v2.7 or v3).")
    ap.add_argument("--checkpoint-out", type=str, default=str(ROUND2_DIR / "checkpoints" / "pertoken_detector_v2_7.pt"))
    ap.add_argument("--checkpoint", type=str, default=None)
    ap.add_argument("--fold-checkpoints-out", type=str, default=str(ROUND2_DIR / "checkpoints" / "pertoken_detector_v2_7_folds.pt"))
    ap.add_argument("--oof-out", type=str, default=str(ROUND2_DIR / "oof_predictions_v2_7.tsv"))
    ap.add_argument("--w55-stress-out", type=str, default=str(ROUND2_DIR / "wave55_stress_predictions_v2_7.tsv"))
    ap.add_argument("--report-out", type=str, default=str(ROUND2_DIR / "train_lora_detector_v2_7_report.txt"))
    ap.add_argument("--worker-task-json", type=str, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--lora-subworker-pt", type=str, default=None, help=argparse.SUPPRESS)

    ap.add_argument("--predict-fasta", type=str, default=None)
    ap.add_argument("--predict-out", "--out-tsv", dest="predict_out", type=str, default=None)
    ap.add_argument("--window-size", type=int, default=base.MAX_LEN)
    ap.add_argument("--window-stride", type=int, default=256)
    ap.add_argument("--window-agg", type=str, default="max", choices=("max", "mean", "logsumexp"))
    return ap


def main() -> None:
    args = build_argparser().parse_args()
    if args.predict_fasta:
        ckpt_p = Path(args.checkpoint) if args.checkpoint else Path(args.checkpoint_out)
        score_fasta_with_v27_checkpoint(
            checkpoint_path=ckpt_p,
            fasta_path=Path(args.predict_fasta),
            out_tsv=Path(args.predict_out) if args.predict_out else None,
            device=args.device,
            batch_size=args.eval_batch_size,
            window=args.window_size,
            stride=args.window_stride,
            agg=args.window_agg,
        )
        return
    run_v27_pipeline(args)


if __name__ == "__main__":
    main()
