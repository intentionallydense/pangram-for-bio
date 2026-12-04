#!/usr/bin/env python3
"""Single-Stage Unstripped Per-Token ESM-2 Detector Training, Evaluation & Inference Pipeline.

Architecture (`PerTokenDetector`):
  - Frozen `esm2_t33_650M_UR50D` backbone extracting Layer 24, Layer 33, and 20-AA LM head logits
    over symmetrically trimmed sequences (`N-10 / C-5`, `MAX_LEN=512`).
  - Strictly fold-local per-AA token centering (`FoldTokenPreprocessor`):
    * Fits 20x1280 natural amino-acid means (`mu_24`, `mu_33`), 64-PC natural token subspaces
      (`W24`, `W33`), and 20x158 per-AA scalar/logit baselines (`mu_f158`) ONLY on training-fold
      natural sequences — eliminating transductive train/test leakage while storing all parameters
      inside `nn.Module` buffers for standalone checkpoint inference on new FASTA files.
  - Single-stage end-to-end head (`PerTokenDetector`):
    * Per-token MLP (158 -> 128) + depthwise-separable Conv1d (kernel=5) + residual MLP
    * 4-head gated attention pooling + scale-invariant per-token score quantiles
    * Optional fusion with standardized mean-pooled Layer 33 representation (`d_global=1280`)
    * Direct BCE training (`s_seq` + auxiliary `0.25 * s_tok_mean`) — NO OLS/GRL composition
      policeman, NO post-hoc logit orthogonalization, and NO redundant Stage-2 combiner.

Evaluation & Artifacts:
  1. 15-Architecture Leave-One-Architecture-Out (LOAO) 5-fold CV (AUROC & TPR@50%) vs. `trim` linear baseline.
  2. Part B Honest Operating Point (5-fold CV):
     - Calibrated threshold at 1% FPR on `Pre2021_InDist` -> actual FPR on `Post2021`, `DarkMatter`,
       top-10% AA-Mahalanobis outlier naturals, and top-10% E+K+A helical naturals.
     - Recalibrated TPR @ 1% FPR on each natural stratum (`Pre2021_InDist`, `Post2021_Temporal`, `DarkMatter_Metagenomic`).
     - Scientific attribution check: 1-to-1 24-dim `Z_comp`-matched test AUROC & TPR@1%FPR (where pure `Z_comp` is near chance),
       plus strictly out-of-sample `R^2(Z -> s | Natural)` (fit on train naturals, evaluated on test naturals).
  3. Final production checkpoint (`round2/checkpoints/pertoken_detector_v1.pt`) trained on the full
     clean pool (with calibrated 1% and 0.5% natural FPR logit thresholds) + standalone `--predict-fasta` CLI.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CANONICAL_AA_STR, is_valid_synthetic_seq, parse_fasta  # noqa: E402
from construct_normalizer import (  # noqa: E402
    ConstructStripResult,
    normalize_construct_seq,
    sanitize_aa_seq,
    strip_construct_tags,
)

MAX_LEN = 512
TRIM_N = 10
TRIM_C = 5
ROPE_BUF_N = 2
ROPE_BUF_C = 2
L_MAX_TRIM = MAX_LEN - TRIM_N - TRIM_C  # 497
D_TOK = 158
D_EMB = 1280
AA_TO_ID = {aa: idx for idx, aa in enumerate(CANONICAL_AA_STR)}
SEED = 42

TIER3_DEFAULT_BUDGET = 150
TIERED_CELL_BUDGETS: Dict[str, int] = {
    # Tier 1 (800): hardest homolog / SSM cells
    "poet2_homolog": 800,
    "dayhoff_3b_homolog": 800,
    "protmamba_qlfix": 800,
    # Tier 1b-800 (800): high-priority uncond full-dist / CNN diffusion
    "EvoDiff": 800,
    "pg2_fulldist_clean": 800,
    # Tier 1b-400 (400): hard full-dist / soft uncond cells
    "dplm2_650m_uncond_soft": 400,
    "progen2_large_fulldist": 400,
    "rita_xl_fulldist": 400,
    "progen3_762m_fulldist": 400,
    "zymctrl_fulldist": 400,
    "poet2_fulldist": 400,
    "dayhoff_170m_fulldist": 400,
    # Tier 2 (500): structure-conditioned cells
    "poet2_struct": 500,
    "ESM-IF1": 500,
}

WAVE5_DELTA_FILES: Tuple[Tuple[str, str], ...] = (
    ("w5_poet2_homolog.fasta", "poet2_homolog"),
    ("w5_dayhoff_3b_homolog.fasta", "dayhoff_3b_homolog"),
    ("w5_protmamba_qlfix.fasta", "protmamba_qlfix"),
    ("w5_poet2_struct.fasta", "poet2_struct"),
    ("w5_progen2_large_fulldist.fasta", "progen2_large_fulldist"),
    ("w5_rita_xl_fulldist.fasta", "rita_xl_fulldist"),
    ("w5_progen3_762m_fulldist.fasta", "progen3_762m_fulldist"),
    ("w5_zymctrl_fulldist.fasta", "zymctrl_fulldist"),
)

# Wave 5.5 auxiliary hard-mining pools: (fasta_name, canonical_cell_name, full_mined_cap)
WAVE55_AUX_SPECS: Tuple[Tuple[str, str, int], ...] = (
    ("w55_poet2_fulldist.fasta", "poet2_fulldist", 1000),
    ("w55_evodiff_640m.fasta", "EvoDiff", 1000),
    ("w55_poet2_homolog.fasta", "poet2_homolog", 900),
    ("w55_dayhoff_170m_fulldist.fasta", "dayhoff_170m_fulldist", 800),
    ("w55_dayhoff_3b_homolog.fasta", "dayhoff_3b_homolog", 700),
    ("w55_pg2_fulldist.fasta", "pg2_fulldist_clean", 700),
    ("w55_zymctrl_fulldist.fasta", "zymctrl_fulldist", 400),
    ("w55_rita_xl_fulldist.fasta", "rita_xl_fulldist", 500),
    ("w55_progen3_762m_fulldist.fasta", "progen3_762m_fulldist", 500),
    ("w55_progen2_large_fulldist.fasta", "progen2_large_fulldist", 500),
    ("w55_protmamba_qlfix.fasta", "protmamba_qlfix", 550),
    ("w55_poet2_struct.fasta", "poet2_struct", 400),
    ("w55_esm_if1.fasta", "ESM-IF1", 500),
)


def trim_bounds(slen: int, trim_n: int = TRIM_N, trim_c: int = TRIM_C) -> Tuple[int, int]:
    """Return [start, end) slice matching `grand_pooled_benchmark.slice_seq`."""
    en = slen - trim_c if trim_c > 0 else slen
    if en - trim_n >= 30:
        return trim_n, en
    return 0, slen


def prepare_esm_input(
    seq: str,
    trim_mode: str = "pre_esm",
    extra_n: int = 0,
    extra_c: int = 0,
    trim_n: int = TRIM_N,
    trim_c: int = TRIM_C,
    rope_buf_n: int = ROPE_BUF_N,
    rope_buf_c: int = ROPE_BUF_C,
    strip_tags: Optional[bool] = None,
) -> Tuple[str, str, int]:
    """Prepare `(s_esm, s_int, tok_offset)` for ESM-2 feature extraction.

    When `strip_tags` is True (default for `pre_esm`), deterministically strips terminal cloning
    tags, protease cleavage sites, linkers, and plasmid secretion leaders BEFORE `MAX_LEN` capping
    and `N-10/C-5` pre-ESM slicing.
    In `pre_esm` mode, physically slices off N- and C-terminal flanks BEFORE ESM-2, retaining up to
    `rope_buf_n` / `rope_buf_c` flanking residues so `<cls>`/`<eos>` boundary artifacts land on the
    discarded buffer tokens while `s_cap[:esm_st]` (e.g. `M`-start) never enters ESM-2 self-attention.
    In `post_esm` mode (legacy v1), passes `seq[:MAX_LEN]` into ESM-2 and slices after attention.
    """
    if trim_mode not in ("pre_esm", "post_esm"):
        raise ValueError(f"Unsupported trim_mode={trim_mode!r}; expected 'pre_esm' or 'post_esm'")

    s_clean = sanitize_aa_seq(seq)
    do_strip = (trim_mode == "pre_esm") if strip_tags is None else bool(strip_tags)
    s_norm = normalize_construct_seq(s_clean, sanitize=False) if do_strip else s_clean

    s_cap = s_norm[:MAX_LEN]
    L = len(s_cap)
    eff_n = trim_n + extra_n
    eff_c = trim_c + extra_c
    end_eff = L - eff_c if eff_c > 0 else L
    if end_eff - eff_n >= 30:
        st, en = eff_n, end_eff
    else:
        st, en = trim_bounds(L, trim_n, trim_c)

    s_int = s_cap[st:en][:L_MAX_TRIM]
    en = st + len(s_int)

    if trim_mode == "post_esm":
        s_esm = s_cap
        tok_offset = 1 + st
    else:
        esm_st = max(0, st - rope_buf_n)
        esm_en = min(L, en + rope_buf_c)
        s_esm = s_cap[esm_st:esm_en]
        actual_buf_n = st - esm_st
        tok_offset = 1 + actual_buf_n

    assert s_esm[tok_offset - 1 : tok_offset - 1 + len(s_int)] == s_int, (
        f"Alignment invariant failed: mode={trim_mode}, st={st}, en={en}, tok_offset={tok_offset}, L={L}"
    )
    return s_esm, s_int, tok_offset


def slice_trimmed(seq: str, strip_tags: bool = True) -> str:
    _, s_int, _ = prepare_esm_input(seq, trim_mode="pre_esm", strip_tags=strip_tags)
    return s_int


def augment_with_crop_views(
    base_indices: np.ndarray,
    base_labels: np.ndarray,
    crop_view_of: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Append View-2 construct-crop indices ONLY for parent sequences present in `base_indices`."""
    if crop_view_of is None:
        return base_indices, base_labels
    crop_indices = []
    crop_labels = []
    for k, idx in enumerate(base_indices):
        if idx < len(crop_view_of):
            cv = int(crop_view_of[idx])
            if cv >= 0:
                crop_indices.append(cv)
                crop_labels.append(base_labels[k])
    if not crop_indices:
        return base_indices, base_labels
    return (
        np.concatenate([base_indices, np.asarray(crop_indices, dtype=base_indices.dtype)]),
        np.concatenate([base_labels, np.asarray(crop_labels, dtype=base_labels.dtype)]),
    )


def augment_with_crop_views_and_weights(
    base_indices: np.ndarray,
    base_labels: np.ndarray,
    base_weights: np.ndarray,
    crop_view_of: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Append View-2 construct-crop indices ONLY for parent sequences in `base_indices`,
    propagating each parent sequence's sample weight `base_weights[k]` to its crop view.
    """
    if crop_view_of is None:
        return base_indices, base_labels, base_weights
    crop_indices = []
    crop_labels = []
    crop_weights = []
    for k, idx in enumerate(base_indices):
        if idx < len(crop_view_of):
            cv = int(crop_view_of[idx])
            if cv >= 0:
                crop_indices.append(cv)
                crop_labels.append(base_labels[k])
                crop_weights.append(base_weights[k])
    if not crop_indices:
        return base_indices, base_labels, base_weights
    return (
        np.concatenate([base_indices, np.asarray(crop_indices, dtype=base_indices.dtype)]),
        np.concatenate([base_labels, np.asarray(crop_labels, dtype=base_labels.dtype)]),
        np.concatenate([base_weights, np.asarray(crop_weights, dtype=base_weights.dtype)]),
    )


@dataclass
class Wave55CellPool:
    cname: str
    arch: str
    conditioning: str
    mined_cap_full: int
    mine_seqs: List[str]
    eval_seqs: List[str]


def load_wave55_auxiliary_pool(
    wave55_dir: Optional[Path],
    cells: Dict[str, "CellSeqData"],
    holdout_frac: float = 0.15,
    seed: int = SEED + 550,
    extra_seen: Optional[Iterable[str]] = None,
) -> Dict[str, Wave55CellPool]:
    """Load deduplicated Wave-5.5 hard-generator FASTAs separately from the locked 31-cell benchmark,
    splitting each cell by conditioning group (`ctx=`/`pdb=`/`EC=`) into an 85% train-mining pool and
    a 15% strictly held-out stress-test slice.
    """
    if wave55_dir is None or not wave55_dir.is_dir() or not any(wave55_dir.glob("*.fasta")):
        return {}

    seen_global: set[str] = set(extra_seen) if extra_seen is not None else set()
    for cd in cells.values():
        seen_global.update(cd.seqs)

    grp_re = re.compile(r"(?:^|\s)((?:ctx|pdb|EC)=\S+)")
    out_pools: Dict[str, Wave55CellPool] = {}
    for idx_f, (fname, cname, cap_full) in enumerate(WAVE55_AUX_SPECS):
        if cname not in cells:
            continue
        fpath = wave55_dir / fname
        if not fpath.exists():
            continue
        records: List[Tuple[str, str]] = []
        for hdr, seq in parse_fasta(fpath):
            if is_valid_synthetic_seq(seq) and seq not in seen_global:
                seen_global.add(seq)
                m = grp_re.search(hdr)
                gkey = m.group(1) if m else f"__seq_{len(records)}"
                records.append((gkey, seq))
        if not records:
            continue

        unique_groups: List[str] = list(dict.fromkeys(g for g, _ in records))
        group_counts: Dict[str, int] = defaultdict(int)
        for g, _ in records:
            group_counts[g] += 1

        rng_c = np.random.RandomState(seed + 37 * idx_f)
        perm_g = rng_c.permutation(len(unique_groups))
        n_tot = len(records)
        n_eval_target = max(1, int(round(holdout_frac * n_tot))) if n_tot >= 10 else 0
        eval_groups: set[str] = set()
        acc_eval = 0
        if n_eval_target > 0 and len(unique_groups) >= 2:
            for gi in perm_g.tolist():
                gk = unique_groups[gi]
                if len(eval_groups) + 1 >= len(unique_groups):
                    break
                if acc_eval == 0 or abs((acc_eval + group_counts[gk]) - n_eval_target) <= abs(acc_eval - n_eval_target):
                    eval_groups.add(gk)
                    acc_eval += group_counts[gk]
                if acc_eval >= n_eval_target:
                    break

        eval_seqs = [seq for g, seq in records if g in eval_groups]
        mine_seqs = [seq for g, seq in records if g not in eval_groups]
        sp = cells[cname].spec
        out_pools[cname] = Wave55CellPool(
            cname=cname,
            arch=sp.arch,
            conditioning=sp.conditioning,
            mined_cap_full=cap_full,
            mine_seqs=mine_seqs,
            eval_seqs=eval_seqs,
        )
        print(
            f"  [Wave5.5Aux] {cname:<24} ({sp.arch}): {len(records)} fresh seqs ({len(unique_groups)} groups) "
            f"-> mine_pool={len(mine_seqs)} (cap={cap_full}), stress_eval={len(eval_seqs)}"
        )
    return out_pools


AUX_NAT_STRATA_ORDER: Tuple[str, ...] = ("Pre2021_InDist", "DarkMatter_Metagenomic")


@dataclass
class AuxNatStratumPool:
    stratum: str
    mined_cap_full: int
    seqs: List[str]


def load_aux_natural_mining_pool(
    aux_nat_fasta: Optional[Path],
    cap_per_stratum: int = 1500,
    extra_seen: Optional[Iterable[str]] = None,
) -> Dict[str, AuxNatStratumPool]:
    """Load strictly disjoint (<25%-ID) auxiliary natural sequences for `pos+neg` hard-mining ablation,
    grouped by stratum (`Pre2021_InDist`, `DarkMatter_Metagenomic`).
    """
    if aux_nat_fasta is None or not aux_nat_fasta.is_file() or cap_per_stratum <= 0:
        return {}
    from grand_pooled_benchmark import extract_stratum

    seen_global: set[str] = set(extra_seen) if extra_seen is not None else set()
    by_stratum: Dict[str, List[str]] = defaultdict(list)
    for hdr, seq in parse_fasta(aux_nat_fasta):
        if is_valid_synthetic_seq(seq) and seq not in seen_global:
            seen_global.add(seq)
            st = extract_stratum(hdr)
            by_stratum[st].append(seq)

    ordered_keys = [s for s in AUX_NAT_STRATA_ORDER if s in by_stratum] + sorted(
        s for s in by_stratum if s not in AUX_NAT_STRATA_ORDER
    )
    out: Dict[str, AuxNatStratumPool] = {}
    for st in ordered_keys:
        s_list = by_stratum[st]
        if not s_list:
            continue
        out[st] = AuxNatStratumPool(stratum=st, mined_cap_full=int(cap_per_stratum), seqs=s_list)
        print(
            f"  [AuxNatMine] {st:<24}: {len(s_list)} disjoint <25%-ID naturals (full_cap={cap_per_stratum})"
        )
    return out


@dataclass
class CellSeqData:
    spec: Any
    seqs: List[str]
    v1_count: int = 0
    w3_filtered: bool = False


@dataclass
class NatSeqData:
    seqs: List[str]
    strata: List[str]
    stratum_indices: Dict[str, np.ndarray]


def _append_dedup_valid_fasta(seqs: List[str], seen: set[str], fasta_path: Path) -> int:
    """Append valid, unseen sequences from `fasta_path` into `seqs` in-place."""
    if not fasta_path.exists():
        return 0
    added = 0
    for _, s in parse_fasta(fasta_path):
        if is_valid_synthetic_seq(s) and s not in seen:
            seen.add(s)
            seqs.append(s)
            added += 1
    return added


def load_pertoken_benchmark_sequences(
    natural_fasta: Path,
    wave5_dir: Optional[Path] = None,
) -> Tuple[Dict[str, CellSeqData], NatSeqData]:
    """Self-contained FASTA sequence loader for the clean synthetic cells (+ optional Wave-5) + naturals.

    Never touches `.emb_cache/*.npz` files so training works with any `--natural-fasta` (e.g. 9k)
    and without pre-cached pooled embeddings.
    """
    from grand_pooled_benchmark import CELL_SPECS, CellSpec, extract_stratum

    cells: Dict[str, CellSeqData] = {}
    for spec in CELL_SPECS:
        if not spec.in_clean_pool:
            continue
        fasta_path = REPO_ROOT / spec.dir_rel / f"{spec.name}.fasta"
        if not fasta_path.exists():
            raise FileNotFoundError(f"Missing clean synthetic cell FASTA: {fasta_path}")
        recs = parse_fasta(fasta_path)
        seqs = [s for _, s in recs if is_valid_synthetic_seq(s)]
        cells[spec.name] = CellSeqData(spec=spec, seqs=seqs, v1_count=len(seqs))

    wave5_active = wave5_dir is not None and wave5_dir.is_dir() and any(wave5_dir.glob("*.fasta"))
    if wave5_active:
        assert wave5_dir is not None
        # Filter Wave-3 near-nat>=0.90 rows BEFORE appending Wave-5 deltas so hardcoded indices stay exact.
        filter_wave3_near_nat_90(cells)
        for cd in cells.values():
            cd.v1_count = len(cd.seqs)

        # (a) Append deduplicated valid sequences from Wave-5 delta FASTAs onto existing clean cells
        for fname, cname in WAVE5_DELTA_FILES:
            if cname not in cells:
                continue
            fpath = wave5_dir / fname
            if fpath.exists():
                seen = set(cells[cname].seqs)
                added = _append_dedup_valid_fasta(cells[cname].seqs, seen, fpath)
                if added > 0:
                    print(f"  [Wave5Delta] {cname}: +{added} seqs from {fname} (total={len(cells[cname].seqs)})")

        # (b) Add up to 4 new hard-tier clean cells (all map to existing base architectures)
        try:
            w5_dir_rel = str(wave5_dir.resolve().relative_to(REPO_ROOT.resolve()))
        except ValueError:
            w5_dir_rel = str(wave5_dir)

        pg2_seqs: List[str] = []
        pg2_seen: set[str] = set()
        _append_dedup_valid_fasta(pg2_seqs, pg2_seen, REPO_ROOT / "round2" / "sequences_pilot" / "pg2_fulldist.fasta")
        _append_dedup_valid_fasta(pg2_seqs, pg2_seen, wave5_dir / "w5_pg2_fulldist.fasta")
        if pg2_seqs:
            pg2_spec = CellSpec(
                name="pg2_fulldist_clean",
                wave="W5",
                dir_rel=w5_dir_rel,
                arch="ProtGPT2",
                family="Dense AR Tf",
                conditioning="uncond",
                in_clean_pool=True,
            )
            cells["pg2_fulldist_clean"] = CellSeqData(spec=pg2_spec, seqs=pg2_seqs, v1_count=0, w3_filtered=True)
            print(f"  [Wave5New] pg2_fulldist_clean (ProtGPT2): {len(pg2_seqs)} seqs")

        new_wave5_cells = (
            ("dplm2_650m_uncond_soft", "dplm2_650m_uncond_soft.fasta", "DPLM-2", "Multimodal Diffusion", "uncond"),
            ("poet2_fulldist", "poet2_fulldist.fasta", "PoET-2", "Retrieval AR Tf", "uncond"),
            ("dayhoff_170m_fulldist", "dayhoff_170m_fulldist.fasta", "Dayhoff", "SSM/Hybrid", "uncond"),
        )
        for cname, fname, arch, family, cond in new_wave5_cells:
            fpath = wave5_dir / fname
            if not fpath.exists():
                continue
            new_seqs: List[str] = []
            _append_dedup_valid_fasta(new_seqs, set(), fpath)
            if new_seqs:
                spec = CellSpec(
                    name=cname,
                    wave="W5",
                    dir_rel=w5_dir_rel,
                    arch=arch,
                    family=family,
                    conditioning=cond,
                    in_clean_pool=True,
                )
                cells[cname] = CellSeqData(spec=spec, seqs=new_seqs, v1_count=0, w3_filtered=True)
                print(f"  [Wave5New] {cname} ({arch}): {len(new_seqs)} seqs")

    if not natural_fasta.exists():
        raise FileNotFoundError(f"Missing natural FASTA: {natural_fasta}")
    nat_recs = [(extract_stratum(h), s) for h, s in parse_fasta(natural_fasta) if is_valid_synthetic_seq(s)]
    nat_strata = [st for st, _ in nat_recs]
    nat_seqs = [s for _, s in nat_recs]

    stratum_map_list: Dict[str, List[int]] = defaultdict(list)
    for i, st in enumerate(nat_strata):
        stratum_map_list[st].append(i)
    stratum_indices = {k: np.array(v, dtype=int) for k, v in stratum_map_list.items()}

    return cells, NatSeqData(seqs=nat_seqs, strata=nat_strata, stratum_indices=stratum_indices)


def filter_wave3_near_nat_90(cells: Dict[str, CellSeqData]) -> int:
    """Drop the 4 Wave-3 sequences flagged with `near_nat_id >= 0.90` (idempotent)."""
    w3_drop_indices: Dict[str, set[int]] = {
        "dplm_650m_base": {20},
        "rita_xl_base": {64},
        "zymctrl_base": {71},
        "zymctrl_fulldist": {155},
    }
    dropped_total = 0
    for cname, drop_set in w3_drop_indices.items():
        if cname not in cells or not drop_set:
            continue
        cd = cells[cname]
        if cd.w3_filtered:
            continue
        keep = [i for i in range(len(cd.seqs)) if i not in drop_set]
        dropped = len(cd.seqs) - len(keep)
        if dropped > 0:
            dropped_total += dropped
            cd.seqs = [cd.seqs[i] for i in keep]
            cd.v1_count = len(cd.seqs)
            print(f"  [CleanFilter] {cname}: dropped {dropped} seq(s) with near_nat_id >= 0.90 (kept {len(keep)})")
        cd.w3_filtered = True
    return dropped_total


def get_nat_folds(nat: NatSeqData, n_folds: int = 5, seed: int = SEED) -> List[Tuple[np.ndarray, np.ndarray]]:
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(nat.seqs)), nat.strata))


def per_cell_folds(
    cells: Dict[str, CellSeqData],
    names: Sequence[str],
    n_folds: int = 5,
    seed: int = SEED,
) -> Dict[str, List[Tuple[np.ndarray, np.ndarray]]]:
    out: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}
    for n in names:
        nc = len(cells[n].seqs)
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        out[n] = list(skf.split(np.zeros(nc), np.zeros(nc, dtype=int)))
    return out


def sample_weighted_cell_indices(
    cell_names: Sequence[str],
    cells: Dict[str, CellSeqData],
    cell_global_offsets: Dict[str, np.ndarray],
    total_target: int,
    rng: np.random.RandomState,
    subset_indices: Optional[Dict[str, np.ndarray]] = None,
    sampling_mode: str = "arch_balanced",
    n_folds: int = 5,
) -> np.ndarray:
    """Return global synthetic training indices using `tiered`, `arch_balanced`, or `all` sampling."""
    if sampling_mode not in ("tiered", "arch_balanced", "all"):
        raise ValueError(f"Unsupported sampling_mode={sampling_mode!r}")

    if sampling_mode == "tiered":
        picked_global = []
        for cname in cell_names:
            full_cap = TIERED_CELL_BUDGETS.get(cname, TIER3_DEFAULT_BUDGET)
            if subset_indices is not None:
                want = max(1, int(round(full_cap * (n_folds - 1) / float(n_folds))))
                pool = subset_indices[cname]
            else:
                want = full_cap
                pool = np.arange(len(cells[cname].seqs))
            if len(pool) == 0:
                continue
            take = min(want, len(pool))
            pick_local = rng.choice(pool, take, replace=False)
            picked_global.append(cell_global_offsets[cname][pick_local])
        return np.concatenate(picked_global) if picked_global else np.empty(0, dtype=np.int64)

    if sampling_mode == "all" or total_target <= 0:
        all_picked = []
        for cname in cell_names:
            pool = subset_indices[cname] if subset_indices is not None else np.arange(len(cells[cname].seqs))
            all_picked.append(cell_global_offsets[cname][pool])
        return np.concatenate(all_picked) if all_picked else np.empty(0, dtype=np.int64)

    by_arch: Dict[str, List[str]] = defaultdict(list)
    for cname in cell_names:
        by_arch[cells[cname].spec.arch].append(cname)
    arches = sorted(by_arch.keys())
    n_per_arch = max(1, total_target // len(arches))
    picked_global = []
    for arch in arches:
        cnames = sorted(by_arch[arch])
        base_q, rem = divmod(n_per_arch, len(cnames))
        for idx_c, cname in enumerate(cnames):
            want = base_q + (1 if idx_c < rem else 0)
            if want == 0:
                continue
            pool = subset_indices[cname] if subset_indices is not None else np.arange(len(cells[cname].seqs))
            take = min(want, len(pool))
            pick_local = rng.choice(pool, take, replace=False)
            picked_global.append(cell_global_offsets[cname][pick_local])
    return np.concatenate(picked_global) if picked_global else np.empty(0, dtype=np.int64)


def compute_z24_features(seqs_trim: Sequence[str], embs_trim: np.ndarray) -> np.ndarray:
    """24-dim surface feature matrix Z: [20-AA freq, len, log(len), L2_norm, AA Shannon entropy]."""
    n_seqs = len(seqs_trim)
    z = np.zeros((n_seqs, 24), dtype=np.float32)
    for i, s in enumerate(seqs_trim):
        ln = max(1, len(s))
        for ch in s:
            idx = AA_TO_ID.get(ch, -1)
            if idx >= 0:
                z[i, idx] += 1.0
        z[i, :20] /= float(ln)
        z[i, 20] = float(ln)
        z[i, 21] = float(np.log(ln))
    z[:, 22] = np.linalg.norm(embs_trim, axis=1).astype(np.float32)
    p = np.clip(z[:, :20], 1e-8, 1.0)
    z[:, 23] = -np.sum(p * np.log(p), axis=1)
    return z


class FoldTokenPreprocessor(nn.Module):
    """Strictly fold-local per-AA centering & natural subspace projector stored as PyTorch buffers.

    Can operate in two equivalent ways:
      1. Training/CV fast path: transforms pre-extracted raw token projections (`RawPassCache`)
         using fold-specific natural statistics in <0.5s per fold on GPU, with ZERO test-fold leakage.
      2. Standalone inference path (`transform_raw_esm_states`): transforms raw Layer-24, Layer-33,
         and 20-AA logits directly from `esm2_t33_650M_UR50D` for arbitrary new FASTA sequences.
    """

    def __init__(self, n_pcs: int = 64, d_emb: int = D_EMB, d_tok: int = D_TOK):
        super().__init__()
        self.n_pcs = n_pcs
        self.d_emb = d_emb
        self.d_tok = d_tok

        self.register_buffer("mu_24", torch.zeros(20, d_emb))
        self.register_buffer("mu_33", torch.zeros(20, d_emb))
        self.register_buffer("M24", torch.zeros(d_emb))
        self.register_buffer("W24", torch.zeros(d_emb, n_pcs))
        self.register_buffer("SD24", torch.ones(n_pcs))
        self.register_buffer("M33", torch.zeros(d_emb))
        self.register_buffer("W33", torch.zeros(d_emb, n_pcs))
        self.register_buffer("SD33", torch.ones(n_pcs))
        self.register_buffer("mu_f158", torch.zeros(20, d_tok))
        self.register_buffer("emb_mean", torch.zeros(d_emb))
        self.register_buffer("emb_std", torch.ones(d_emb))

    @torch.no_grad()
    def transform_sequence_tokens(
        self,
        t24: torch.Tensor,
        t33: torch.Tensor,
        lp20: torch.Tensor,
        aa_ids: torch.Tensor,
        apply_f158_center: bool = True,
    ) -> torch.Tensor:
        """Compute 158-dim per-token feature tensor `(L_i, 158)` for one trimmed sequence."""
        L_i = t24.size(0)
        p20 = torch.exp(lp20)

        c24 = t24 - self.mu_24[aa_ids]
        c33 = t33 - self.mu_33[aa_ids]

        c24_m = c24 - self.M24
        proj24 = (c24_m @ self.W24) / self.SD24
        off24 = torch.norm(c24_m - proj24 * self.SD24 @ self.W24.T, dim=-1, keepdim=True) / 20.0

        c33_m = c33 - self.M33
        proj33 = (c33_m @ self.W33) / self.SD33
        off33 = torch.norm(c33_m - proj33 * self.SD33 @ self.W33.T, dim=-1, keepdim=True) / 20.0

        norm24 = torch.norm(c24, dim=-1, keepdim=True) / 25.0
        norm33 = torch.norm(c33, dim=-1, keepdim=True) / 25.0
        cos24_33 = F.cosine_similarity(c24, c33, dim=-1).unsqueeze(-1)

        delta33 = torch.zeros((L_i, 1), device=t24.device, dtype=torch.float32)
        if L_i > 1:
            delta33[1:, 0] = torch.norm(c33[1:] - c33[:-1], dim=-1) / 25.0
            delta33[0, 0] = delta33[1, 0]

        act_lp = lp20.gather(-1, aa_ids.unsqueeze(-1))
        max_lp = lp20.max(dim=-1, keepdim=True).values
        margin_lp = act_lp - max_lp
        ent_lp = -torch.sum(p20 * lp20, dim=-1, keepdim=True)
        rank_mass = torch.sum(p20 * (lp20 > act_lp).float(), dim=-1, keepdim=True)

        f_tok = torch.cat(
            [
                proj24,
                proj33,
                lp20 / 5.0,
                act_lp / 3.0,
                margin_lp / 3.0,
                ent_lp / 2.5,
                rank_mass,
                off24,
                off33,
                norm24,
                norm33,
                cos24_33,
                delta33,
            ],
            dim=-1,
        )
        if apply_f158_center:
            f_tok = f_tok - self.mu_f158[aa_ids]
        return f_tok


class PerTokenDetector(nn.Module):
    """Clean Single-Stage Unstripped Per-Token Detector.

    Combines localized per-token structural/logit trajectories (`d_in=158`) via depthwise-separable
    convolution, 4-head gated attention, and scale-invariant token-logit quantiles with standardized
    mean-pooled Layer 33 global context (`d_global=1280`).
    """

    def __init__(
        self,
        d_in: int = D_TOK,
        d_global: int = D_EMB,
        d_model: int = 128,
        n_heads: int = 4,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.d_in = d_in
        self.d_global = d_global
        self.d_model = d_model
        self.n_heads = n_heads

        self.in_proj = nn.Sequential(
            nn.Linear(d_in, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=d_model)
        self.pw_conv = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.att_v = nn.Linear(d_model, d_model)
        self.att_u = nn.Linear(d_model, d_model)
        self.att_w = nn.Linear(d_model, n_heads)

        self.tok_head = nn.Linear(d_model, 1)

        self.global_proj = (
            nn.Sequential(
                nn.Linear(d_global, d_model // 2),
                nn.LayerNorm(d_model // 2),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            if d_global > 0
            else None
        )
        g_dim = (d_model // 2) if d_global > 0 else 0

        # 7 scale-invariant token-score distributional summaries (no raw log(length) shortcut)
        self.global_drop_prob = 0.0
        self.bottleneck = nn.Sequential(
            nn.Linear(n_heads * d_model + 7 + g_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.seq_head = nn.Linear(d_model, 1)

    def forward(
        self,
        x_tok: torch.Tensor,
        mask: torch.Tensor,
        x_global: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x_tok: (B, L, d_in), mask: (B, L) bool, x_global: (B, d_global)
        mask_f = mask.unsqueeze(-1).float()
        h = self.in_proj(x_tok) * mask_f
        h_conv = self.dw_conv(h.transpose(1, 2)).transpose(1, 2)
        h = h + self.pw_conv(h_conv) * mask_f

        s_tok = self.tok_head(h).squeeze(-1)

        gated = torch.tanh(self.att_v(h)) * torch.sigmoid(self.att_u(h))
        att_logits = self.att_w(gated).masked_fill(~mask.unsqueeze(-1), -1e4)
        alpha = F.softmax(att_logits, dim=1)
        h_att = torch.einsum("blh,bld->bhd", alpha, h).reshape(x_tok.size(0), -1)

        lengths = mask.sum(dim=1, keepdim=True).clamp(min=1).float()
        s_mean = (s_tok * mask.float()).sum(dim=1, keepdim=True) / lengths
        s_var = (((s_tok - s_mean) ** 2) * mask.float()).sum(dim=1, keepdim=True) / lengths
        s_std = torch.sqrt(s_var + 1e-6)

        # Length-normalized log-mean-exp soft extremes: log((1/L) * sum_i exp(tau * s_i)) / tau
        s_pos = s_tok.masked_fill(~mask, -1e4)
        s_neg = (-s_tok).masked_fill(~mask, -1e4)
        top_hi = (torch.logsumexp(s_pos * 2.0, dim=1, keepdim=True) - torch.log(lengths)) / 2.0
        top_mid = (torch.logsumexp(s_pos * 0.7, dim=1, keepdim=True) - torch.log(lengths)) / 0.7
        bot_hi = -(torch.logsumexp(s_neg * 2.0, dim=1, keepdim=True) - torch.log(lengths)) / 2.0
        bot_mid = -(torch.logsumexp(s_neg * 0.7, dim=1, keepdim=True) - torch.log(lengths)) / 0.7
        frac_pos = (torch.sigmoid((s_tok - 0.5) * 4.0) * mask.float()).sum(dim=1, keepdim=True) / lengths

        q_feats = torch.cat([s_mean, s_std, top_hi, top_mid, bot_hi, bot_mid, frac_pos], dim=-1)
        parts = [h_att, q_feats]
        if self.global_proj is not None and x_global is not None:
            g_feat = self.global_proj(x_global)
            if self.training and self.global_drop_prob > 0.0:
                keep_p = 1.0 - self.global_drop_prob
                keep_m = (torch.rand((g_feat.size(0), 1), device=g_feat.device) < keep_p).to(g_feat.dtype) / keep_p
                g_feat = g_feat * keep_m
            parts.append(g_feat)

        h_seq = self.bottleneck(torch.cat(parts, dim=-1))
        s_seq = self.seq_head(h_seq).squeeze(-1)
        return s_seq, h_seq, s_tok


class RawTokenCache:
    """Compact rank-256 compressed ESM-2 per-token cache + exact norms so fold-local per-AA centering
    and fold-local 64-PC natural subspaces can be recomputed strictly inside every CV fold in ~0.3s,
    without needing 66 GB of raw fp16 token states or leaking test-fold natural statistics.
    """

    def __init__(
        self,
        B24: torch.Tensor,          # (1280, K_basis) orthonormal basis spanning token space
        B33: torch.Tensor,          # (1280, K_basis) orthonormal basis spanning token space
        coef24_cpu: torch.Tensor,   # (N, L_max, K_basis) fp16
        res24_sq_cpu: torch.Tensor, # (N, L_max) fp32 squared norm orthogonal to B24
        coef33_cpu: torch.Tensor,   # (N, L_max, K_basis) fp16
        res33_sq_cpu: torch.Tensor, # (N, L_max) fp32 squared norm orthogonal to B33
        dot24_33_cpu: torch.Tensor, # (N, L_max) fp32 exact inner product <t24, t33>
        step33_sq_cpu: torch.Tensor,# (N, L_max) fp32 exact ||t33[t] - t33[t-1]||^2 orthogonal residual
        lp20_cpu: torch.Tensor,     # (N, L_max, 20) fp16 log_probs
        aa_cpu: torch.Tensor,       # (N, L_max) uint8
        mask_cpu: torch.Tensor,     # (N, L_max) bool
        nat_aa_sum24: torch.Tensor, # (N_nat, 20, 1280) exact per-natural-seq AA sums for exact fold mu_24!
        nat_aa_sum33: torch.Tensor, # (N_nat, 20, 1280) exact per-natural-seq AA sums for exact fold mu_33!
        nat_aa_cnt: torch.Tensor,   # (N_nat, 20) exact per-natural-seq AA counts
        nat_tok_sample24: torch.Tensor, # (N_nat, S_tok, 1280) fp16 sampled tokens per natural seq for exact fold PCA!
        nat_tok_sample33: torch.Tensor, # (N_nat, S_tok, 1280) fp16
        nat_tok_sample_aa: torch.Tensor,# (N_nat, S_tok) int16 (-1 if pad)
        crop_view_of: Optional[np.ndarray] = None,
        s_int_list: Optional[List[str]] = None,
    ):
        self.B24 = B24
        self.B33 = B33
        self.coef24_cpu = coef24_cpu
        self.res24_sq_cpu = res24_sq_cpu
        self.coef33_cpu = coef33_cpu
        self.res33_sq_cpu = res33_sq_cpu
        self.dot24_33_cpu = dot24_33_cpu
        self.step33_sq_cpu = step33_sq_cpu
        self.lp20_cpu = lp20_cpu
        self.aa_cpu = aa_cpu
        self.mask_cpu = mask_cpu
        self.nat_aa_sum24 = nat_aa_sum24
        self.nat_aa_sum33 = nat_aa_sum33
        self.nat_aa_cnt = nat_aa_cnt
        self.nat_tok_sample24 = nat_tok_sample24
        self.nat_tok_sample33 = nat_tok_sample33
        self.nat_tok_sample_aa = nat_tok_sample_aa
        self.crop_view_of = crop_view_of
        self.s_int_list = s_int_list


_RAW_CACHE_TENSOR_ATTRS = (
    "B24",
    "B33",
    "coef24_cpu",
    "res24_sq_cpu",
    "coef33_cpu",
    "res33_sq_cpu",
    "dot24_33_cpu",
    "step33_sq_cpu",
    "lp20_cpu",
    "aa_cpu",
    "mask_cpu",
    "nat_aa_sum24",
    "nat_aa_sum33",
    "nat_aa_cnt",
    "nat_tok_sample24",
    "nat_tok_sample33",
    "nat_tok_sample_aa",
)


def compute_raw_cache_sig(
    all_seqs: Sequence[str],
    n_naturals: int,
    trim_mode: str,
    crop_jitter_prob: float,
    crop_jitter_n_max: int,
    crop_jitter_c_max: int,
    indist_nat_indices: Optional[np.ndarray],
    strip_tags: Optional[bool],
) -> str:
    h = hashlib.sha256()
    meta_s = f"v1|{len(all_seqs)}|{n_naturals}|{trim_mode}|{crop_jitter_prob:.6f}|{crop_jitter_n_max}|{crop_jitter_c_max}|{strip_tags}"
    h.update(meta_s.encode("utf-8"))
    if indist_nat_indices is not None:
        h.update(np.asarray(indist_nat_indices, dtype=np.int64).tobytes())
    for s in all_seqs:
        h.update(s.encode("ascii", errors="ignore"))
        h.update(b"\n")
    return h.hexdigest()[:24]


def save_raw_token_cache_dir(
    cache_dir: Path,
    sig: str,
    raw_cache: RawTokenCache,
    embs_trim_all: np.ndarray,
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_p = cache_dir / "meta.json"
    if meta_p.is_file():
        try:
            if json.loads(meta_p.read_text(encoding="utf-8")).get("sig") == sig:
                return
        except Exception:
            pass
    for attr in _RAW_CACHE_TENSOR_ATTRS:
        t_val: torch.Tensor = getattr(raw_cache, attr)
        np.save(cache_dir / f"{attr}.npy", t_val.detach().cpu().numpy(), allow_pickle=False)
    np.save(cache_dir / "embs_trim_all.npy", np.asarray(embs_trim_all, dtype=np.float32), allow_pickle=False)
    if raw_cache.crop_view_of is not None:
        np.save(cache_dir / "crop_view_of.npy", np.asarray(raw_cache.crop_view_of, dtype=np.int64), allow_pickle=False)
    if raw_cache.s_int_list is not None:
        (cache_dir / "s_int_list.json").write_text(json.dumps(raw_cache.s_int_list), encoding="utf-8")
    tmp_meta = cache_dir / "meta.json.tmp"
    tmp_meta.write_text(
        json.dumps(
            {
                "sig": sig,
                "has_crop_view_of": raw_cache.crop_view_of is not None,
                "has_s_int_list": raw_cache.s_int_list is not None,
            }
        ),
        encoding="utf-8",
    )
    os.replace(tmp_meta, meta_p)


def load_raw_token_cache_dir(
    cache_dir: Path,
    sig: Optional[str] = None,
    load_s_int: bool = True,
) -> Optional[Tuple[RawTokenCache, np.ndarray]]:
    meta_p = cache_dir / "meta.json"
    if not meta_p.is_file():
        return None
    try:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
    except Exception:
        return None
    if sig is not None and meta.get("sig") != sig:
        return None
    kw: Dict[str, Any] = {}
    for attr in _RAW_CACHE_TENSOR_ATTRS:
        arr = np.load(cache_dir / f"{attr}.npy", mmap_mode="c", allow_pickle=False)
        kw[attr] = torch.from_numpy(arr)
    embs_trim_all = np.array(np.load(cache_dir / "embs_trim_all.npy", mmap_mode="r", allow_pickle=False), copy=True)
    crop_p = cache_dir / "crop_view_of.npy"
    kw["crop_view_of"] = (
        np.array(np.load(crop_p, mmap_mode="r", allow_pickle=False), copy=True)
        if meta.get("has_crop_view_of") and crop_p.is_file()
        else None
    )
    sint_p = cache_dir / "s_int_list.json"
    kw["s_int_list"] = (
        json.loads(sint_p.read_text(encoding="utf-8"))
        if load_s_int and meta.get("has_s_int_list") and sint_p.is_file()
        else None
    )
    return RawTokenCache(**kw), embs_trim_all


def plan_two_view_inputs(
    all_seqs: Sequence[str],
    trim_mode: str = "pre_esm",
    crop_jitter_prob: float = 0.35,
    crop_jitter_n_max: int = 60,
    crop_jitter_c_max: int = 35,
    seed: int = SEED,
    strip_tags: Optional[bool] = None,
    syn_to_nat_idx: Optional[Dict[int, int]] = None,
) -> Tuple[List[Tuple[str, str, int]], np.ndarray]:
    """Plan View 1 (0..N-1) and View 2 construct-cropped (N..N+M_crop-1) ESM-2 inputs.

    When `syn_to_nat_idx` is supplied, matched `(syn, nat)` pairs share the same crop-inclusion
    coin flip and `(extra_n, extra_c)` jitter (clamped per sequence length) so Stage-A caches
    stay compact (`~1 + crop_jitter_prob`) without creating half-cropped asymmetric pairs.
    """
    do_strip = (trim_mode == "pre_esm") if strip_tags is None else bool(strip_tags)
    norm_seqs = [
        normalize_construct_seq(seq) if do_strip else sanitize_aa_seq(seq)
        for seq in all_seqs
    ]

    N = len(norm_seqs)
    view_specs: List[Tuple[str, str, int]] = [
        prepare_esm_input(seq, trim_mode=trim_mode, extra_n=0, extra_c=0, strip_tags=False)
        for seq in norm_seqs
    ]
    crop_view_of = np.full(N, -1, dtype=np.int64)
    if crop_jitter_prob <= 0.0:
        return view_specs, crop_view_of

    n_lo = min(10, crop_jitter_n_max)
    c_lo = min(5, crop_jitter_c_max)

    def _draw_for_key(key_idx: int) -> Tuple[bool, int, int]:
        rng = np.random.RandomState(seed + 7919 + int(key_idx))
        if rng.rand() >= crop_jitter_prob:
            return False, 0, 0
        return True, int(rng.randint(n_lo, crop_jitter_n_max + 1)), int(rng.randint(c_lo, crop_jitter_c_max + 1))

    nat_draw_cache: Dict[int, Tuple[bool, int, int]] = {}
    for seq_idx, norm_seq in enumerate(norm_seqs):
        s_cap = norm_seq[:MAX_LEN]
        L = len(s_cap)
        if L < 110:
            continue
        if syn_to_nat_idx is not None and seq_idx in syn_to_nat_idx:
            nat_i = int(syn_to_nat_idx[seq_idx])
            if nat_i not in nat_draw_cache:
                nat_draw_cache[nat_i] = _draw_for_key(nat_i)
            do_crop, extra_n, extra_c = nat_draw_cache[nat_i]
        else:
            if seq_idx in nat_draw_cache:
                do_crop, extra_n, extra_c = nat_draw_cache[seq_idx]
            else:
                do_crop, extra_n, extra_c = _draw_for_key(seq_idx)
                if syn_to_nat_idx is not None:
                    nat_draw_cache[seq_idx] = (do_crop, extra_n, extra_c)
        if not do_crop:
            continue

        # Clamp (extra_n, extra_c) proportionally if needed so interior length >= 50
        max_extra_total = max(0, L - TRIM_N - TRIM_C - 50)
        if extra_n + extra_c > max_extra_total and (extra_n + extra_c) > 0:
            scale = max_extra_total / float(extra_n + extra_c)
            extra_n = int(np.floor(extra_n * scale))
            extra_c = int(np.floor(extra_c * scale))

        s_esm_crop, s_int_crop, tok_off_crop = prepare_esm_input(
            norm_seq, trim_mode=trim_mode, extra_n=extra_n, extra_c=extra_c, strip_tags=False
        )
        if len(s_int_crop) < 50:
            continue
        crop_view_of[seq_idx] = len(view_specs)
        view_specs.append((s_esm_crop, s_int_crop, tok_off_crop))

    return view_specs, crop_view_of


@torch.no_grad()
def extract_once_for_benchmark(
    all_seqs: List[str],
    n_naturals: int,
    device: str = "cuda",
    batch_size: int = 64,
    k_basis: int = 192,
    samples_per_nat: int = 20,
    trim_mode: str = "pre_esm",
    crop_jitter_prob: float = 0.50,
    crop_jitter_n_max: int = 60,
    crop_jitter_c_max: int = 35,
    indist_nat_indices: Optional[np.ndarray] = None,
    strip_tags: Optional[bool] = None,
) -> Tuple[RawTokenCache, np.ndarray]:
    """Single GPU pass through frozen `esm2_t33_650M_UR50D` over all sequences (+ optional View-2 crops).

    Stores exact per-natural-sequence AA sums & token samples so EVERY CV fold fits its own
    strictly fold-local `FoldTokenPreprocessor` (`mu_24`, `mu_33`, 64-PC `W24`/`W33`, `mu_f158`)
    using ONLY that fold's training naturals (`nat_tr`).
    """
    import esm

    do_strip = (trim_mode == "pre_esm") if strip_tags is None else bool(strip_tags)
    t0 = time.time()
    print(f"[ESM-2] Loading esm2_t33_650M_UR50D on {device} (trim_mode={trim_mode}, strip_tags={do_strip})...")
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model = model.eval().to(device)
    if device.startswith("cuda"):
        model = model.half()
    batch_converter = alphabet.get_batch_converter()
    esm_aa_tok_ids = torch.tensor([alphabet.get_idx(aa) for aa in CANONICAL_AA_STR], device=device, dtype=torch.long)

    N = len(all_seqs)
    if do_strip:
        n_strip_nat = sum(1 for s in all_seqs[:n_naturals] if strip_construct_tags(s).was_stripped)
        n_strip_syn = sum(1 for s in all_seqs[n_naturals:] if strip_construct_tags(s).was_stripped)
        print(
            f"[ConstructStrip] Stripped terminal cloning tags/leaders from "
            f"{n_strip_nat}/{n_naturals} naturals and {n_strip_syn}/{N - n_naturals} synthetics"
        )

    view_specs, crop_view_of = plan_two_view_inputs(
        all_seqs,
        trim_mode=trim_mode,
        crop_jitter_prob=crop_jitter_prob,
        crop_jitter_n_max=crop_jitter_n_max,
        crop_jitter_c_max=crop_jitter_c_max,
        seed=SEED,
        strip_tags=do_strip,
    )
    N_tot = len(view_specs)
    M_crop = N_tot - N
    print(f"[ESM-2] Planned {N} View-1 canonical + {M_crop} View-2 construct-crop inputs (total={N_tot})")

    embs_trim_out = np.zeros((N_tot, D_EMB), dtype=np.float32)

    if indist_nat_indices is not None and len(indist_nat_indices) > 0:
        if len(indist_nat_indices) > 1000:
            rng_b = np.random.RandomState(SEED)
            basis_set = set(int(x) for x in rng_b.choice(indist_nat_indices, size=1000, replace=False))
        else:
            basis_set = set(int(x) for x in indist_nat_indices)
    else:
        basis_set = set(range(min(1000, n_naturals)))

    # Step 1: Collect exact per-sequence AA sums & random token samples on canonical View-1 naturals,
    # and build a high-rank (k_basis=192, >96% variance) compression basis on Pre2021_InDist naturals
    # + orthogonal residual norm tracking so token distances stay exact.
    print(f"[ESM-2] Pass 1/2: Extracting exact per-sequence natural token statistics ({n_naturals} naturals)...")
    nat_aa_sum24 = torch.zeros((n_naturals, 20, D_EMB), dtype=torch.float32)
    nat_aa_sum33 = torch.zeros((n_naturals, 20, D_EMB), dtype=torch.float32)
    nat_aa_cnt = torch.zeros((n_naturals, 20), dtype=torch.float32)
    nat_tok_sample24 = torch.zeros((n_naturals, samples_per_nat, D_EMB), dtype=torch.float16)
    nat_tok_sample33 = torch.zeros((n_naturals, samples_per_nat, D_EMB), dtype=torch.float16)
    nat_tok_sample_aa = torch.full((n_naturals, samples_per_nat), -1, dtype=torch.int16)

    rng = np.random.RandomState(SEED)
    basis_pool_24 = []
    basis_pool_33 = []

    for start in range(0, n_naturals, batch_size):
        en_b = min(n_naturals, start + batch_size)
        b_prepped = [view_specs[i] for i in range(start, en_b)]
        _, _, b_toks = batch_converter([(f"n_{k}", s_esm) for k, (s_esm, _, _) in enumerate(b_prepped)])
        b_toks = b_toks.to(device)
        out = model(b_toks, repr_layers=[24, 33], return_contacts=False)
        r24 = out["representations"][24].float()
        r33 = out["representations"][33].float()

        for k, (_s_esm, s_int, tok_offset) in enumerate(b_prepped):
            g_idx = start + k
            L_i = len(s_int)
            if L_i == 0:
                continue
            aa_ids = torch.tensor([AA_TO_ID[ch] for ch in s_int], device=device, dtype=torch.long)
            t24 = r24[k, tok_offset : tok_offset + L_i]
            t33 = r33[k, tok_offset : tok_offset + L_i]

            s24 = torch.zeros((20, D_EMB), device=device, dtype=torch.float32)
            s33 = torch.zeros((20, D_EMB), device=device, dtype=torch.float32)
            cnt = torch.zeros(20, device=device, dtype=torch.float32)
            s24.index_add_(0, aa_ids, t24)
            s33.index_add_(0, aa_ids, t33)
            cnt.index_add_(0, aa_ids, torch.ones_like(aa_ids, dtype=torch.float32))
            nat_aa_sum24[g_idx] = s24.cpu()
            nat_aa_sum33[g_idx] = s33.cpu()
            nat_aa_cnt[g_idx] = cnt.cpu()

            take = min(samples_per_nat, L_i)
            pick = rng.choice(L_i, size=take, replace=False)
            pick_t = torch.tensor(pick, device=device, dtype=torch.long)
            nat_tok_sample24[g_idx, :take] = t24[pick_t].half().cpu()
            nat_tok_sample33[g_idx, :take] = t33[pick_t].half().cpu()
            nat_tok_sample_aa[g_idx, :take] = aa_ids[pick_t].to(torch.int16).cpu()

            if g_idx in basis_set:
                basis_pool_24.append(t24[pick_t[:8]].cpu())
                basis_pool_33.append(t33[pick_t[:8]].cpu())

    mat24 = torch.cat(basis_pool_24, dim=0).float()
    mat33 = torch.cat(basis_pool_33, dim=0).float()
    _, _, Vt24 = torch.linalg.svd(mat24 - mat24.mean(dim=0, keepdim=True), full_matrices=False)
    _, _, Vt33 = torch.linalg.svd(mat33 - mat33.mean(dim=0, keepdim=True), full_matrices=False)
    B24 = Vt24[:k_basis].T.contiguous().to(device)  # (1280, k_basis) orthonormal
    B33 = Vt33[:k_basis].T.contiguous().to(device)  # (1280, k_basis) orthonormal
    del basis_pool_24, basis_pool_33, mat24, mat33, Vt24, Vt33

    coef24_cpu = torch.zeros((N_tot, L_MAX_TRIM, k_basis), dtype=torch.float16)
    res24_sq_cpu = torch.zeros((N_tot, L_MAX_TRIM), dtype=torch.float32)
    coef33_cpu = torch.zeros((N_tot, L_MAX_TRIM, k_basis), dtype=torch.float16)
    res33_sq_cpu = torch.zeros((N_tot, L_MAX_TRIM), dtype=torch.float32)
    dot24_33_cpu = torch.zeros((N_tot, L_MAX_TRIM), dtype=torch.float32)
    step33_sq_cpu = torch.zeros((N_tot, L_MAX_TRIM), dtype=torch.float32)
    lp20_cpu = torch.zeros((N_tot, L_MAX_TRIM, 20), dtype=torch.float16)
    aa_cpu = torch.zeros((N_tot, L_MAX_TRIM), dtype=torch.uint8)
    mask_cpu = torch.zeros((N_tot, L_MAX_TRIM), dtype=torch.bool)

    print(f"[ESM-2] Pass 2/2: Extracting per-token internals for all {N_tot} views (batch_size={batch_size})...")
    order = np.argsort([len(view_specs[i][0]) for i in range(N_tot)])[::-1]

    for start in range(0, N_tot, batch_size):
        b_idx = order[start : start + batch_size]
        b_prepped = [view_specs[i] for i in b_idx]
        _, _, b_toks = batch_converter([(f"s_{k}", s_esm) for k, (s_esm, _, _) in enumerate(b_prepped)])
        b_toks = b_toks.to(device)

        out = model(b_toks, repr_layers=[24, 33], return_contacts=False)
        r24 = out["representations"][24].float()
        r33 = out["representations"][33].float()
        logits_20 = out["logits"][:, :, esm_aa_tok_ids].float()
        log_probs_20 = F.log_softmax(logits_20, dim=-1)

        for k, seq_idx in enumerate(b_idx):
            _s_esm, s_int, tok_offset = view_specs[seq_idx]
            L_i = len(s_int)
            if L_i == 0:
                continue

            aa_ids = torch.tensor([AA_TO_ID[ch] for ch in s_int], device=device, dtype=torch.long)
            t24 = r24[k, tok_offset : tok_offset + L_i]
            t33 = r33[k, tok_offset : tok_offset + L_i]
            lp20 = log_probs_20[k, tok_offset : tok_offset + L_i]

            embs_trim_out[seq_idx] = t33.mean(dim=0).cpu().numpy()

            c24 = t24 @ B24
            r24_orth = t24 - c24 @ B24.T
            c33 = t33 @ B33
            r33_orth = t33 - c33 @ B33.T

            step_orth_sq = torch.zeros(L_i, device=device, dtype=torch.float32)
            if L_i > 1:
                step_orth_sq[1:] = torch.sum((r33_orth[1:] - r33_orth[:-1]) ** 2, dim=-1)
                step_orth_sq[0] = step_orth_sq[1]

            coef24_cpu[seq_idx, :L_i] = c24.half().cpu()
            res24_sq_cpu[seq_idx, :L_i] = torch.sum(r24_orth ** 2, dim=-1).cpu()
            coef33_cpu[seq_idx, :L_i] = c33.half().cpu()
            res33_sq_cpu[seq_idx, :L_i] = torch.sum(r33_orth ** 2, dim=-1).cpu()
            dot24_33_cpu[seq_idx, :L_i] = torch.sum(r24_orth * r33_orth, dim=-1).cpu()
            step33_sq_cpu[seq_idx, :L_i] = step_orth_sq.cpu()
            lp20_cpu[seq_idx, :L_i] = lp20.half().cpu()
            aa_cpu[seq_idx, :L_i] = aa_ids.to(torch.uint8).cpu()
            mask_cpu[seq_idx, :L_i] = True

        if (start // batch_size) % 25 == 0 or start + batch_size >= N_tot:
            print(f"  [ESM-2] Extracted {min(N_tot, start + batch_size)}/{N_tot} views ({time.time() - t0:.1f}s)")

    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    cache = RawTokenCache(
        B24=B24.cpu(),
        B33=B33.cpu(),
        coef24_cpu=coef24_cpu,
        res24_sq_cpu=res24_sq_cpu,
        coef33_cpu=coef33_cpu,
        res33_sq_cpu=res33_sq_cpu,
        dot24_33_cpu=dot24_33_cpu,
        step33_sq_cpu=step33_sq_cpu,
        lp20_cpu=lp20_cpu,
        aa_cpu=aa_cpu,
        mask_cpu=mask_cpu,
        nat_aa_sum24=nat_aa_sum24,
        nat_aa_sum33=nat_aa_sum33,
        nat_aa_cnt=nat_aa_cnt,
        nat_tok_sample24=nat_tok_sample24,
        nat_tok_sample33=nat_tok_sample33,
        nat_tok_sample_aa=nat_tok_sample_aa,
        crop_view_of=crop_view_of,
        s_int_list=[v[1] for v in view_specs],
    )
    return cache, embs_trim_out


@torch.no_grad()
def fit_fold_preprocessor_and_build_tensors(
    cache: RawTokenCache,
    nat_train_indices: np.ndarray,
    embs_trim_all: np.ndarray,
    train_all_indices: np.ndarray,
    target_indices: np.ndarray,
    device: str = "cuda",
    seed: int = SEED,
) -> Tuple[FoldTokenPreprocessor, torch.Tensor, torch.Tensor]:
    """Fit `FoldTokenPreprocessor` strictly on `nat_train_indices` (0% test leakage),
    and materialize `(len(target_indices), L_MAX_TRIM, 158)` fp16 token features on `device`.
    """
    prep = FoldTokenPreprocessor(n_pcs=64, d_emb=D_EMB, d_tok=D_TOK).to(device)
    nat_tr_t = torch.tensor(nat_train_indices, dtype=torch.long)

    # 1. Exact fold-only mu_24 and mu_33
    cnt_fold = cache.nat_aa_cnt[nat_tr_t].sum(dim=0).clamp(min=1.0).unsqueeze(1)  # (20, 1)
    mu24_cpu = cache.nat_aa_sum24[nat_tr_t].sum(dim=0) / cnt_fold
    mu33_cpu = cache.nat_aa_sum33[nat_tr_t].sum(dim=0) / cnt_fold
    prep.mu_24.copy_(mu24_cpu.to(device))
    prep.mu_33.copy_(mu33_cpu.to(device))

    # 2. Exact fold-only 64-PC natural subspaces W24, W33 via GPU covariance eigendecomposition
    s24 = cache.nat_tok_sample24[nat_tr_t].reshape(-1, D_EMB).to(device, non_blocking=True).float()
    s33 = cache.nat_tok_sample33[nat_tr_t].reshape(-1, D_EMB).to(device, non_blocking=True).float()
    saa = cache.nat_tok_sample_aa[nat_tr_t].reshape(-1).to(device, non_blocking=True).long()
    valid = saa >= 0
    s24_c = s24[valid] - prep.mu_24[saa[valid]]
    s33_c = s33[valid] - prep.mu_33[saa[valid]]

    def fit_exact_pca_gpu(X_tok: torch.Tensor, n_comp: int = 64) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean_v = X_tok.mean(dim=0)
        Xc = X_tok - mean_v.unsqueeze(0)
        cov = (Xc.T @ Xc) / max(1, Xc.size(0) - 1)
        evals, evecs = torch.linalg.eigh(cov)
        W = evecs[:, -n_comp:].flip(1).contiguous()  # (D_EMB, n_comp)
        var = evals[-n_comp:].flip(0).clamp(min=0.0)
        # Deterministic column sign matching sklearn svd_flip
        max_idx = torch.argmax(torch.abs(W), dim=0)
        signs = torch.sign(W[max_idx, torch.arange(n_comp, device=W.device)])
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        W = W * signs.unsqueeze(0)
        return mean_v, W, torch.sqrt(var + 1e-6)

    m24, w24, sd24 = fit_exact_pca_gpu(s24_c, n_comp=64)
    m33, w33, sd33 = fit_exact_pca_gpu(s33_c, n_comp=64)
    prep.M24.copy_(m24)
    prep.W24.copy_(w24)
    prep.SD24.copy_(sd24)
    prep.M33.copy_(m33)
    prep.W33.copy_(w33)
    prep.SD33.copy_(sd33)
    del s24, s33, saa, s24_c, s33_c

    # Standardize global Layer 33 embeddings strictly on `train_all_indices`
    emb_tr = embs_trim_all[train_all_indices]
    prep.emb_mean.copy_(torch.tensor(emb_tr.mean(axis=0), dtype=torch.float32, device=device))
    prep.emb_std.copy_(torch.tensor(emb_tr.std(axis=0) + 1e-6, dtype=torch.float32, device=device))

    # Precompute fast basis matrices on GPU so reconstructing c24, c33 from rank-192 + exact orthogonal
    # residuals runs in ~0.2s vectorized across chunks!
    B24_g = cache.B24.to(device)  # (1280, K)
    B33_g = cache.B33.to(device)  # (1280, K)
    B24_W24 = B24_g.T @ prep.W24  # (K, 64)
    B33_W33 = B33_g.T @ prep.W33  # (K, 64)
    B24_B33 = B24_g.T @ B33_g     # (K, K)

    # Bias terms per AA for centering (mu_24 + M24)
    shift24_aa = prep.mu_24 + prep.M24.unsqueeze(0)  # (20, 1280)
    shift33_aa = prep.mu_33 + prep.M33.unsqueeze(0)  # (20, 1280)

    shift24_in_B = shift24_aa @ B24_g                     # (20, K)
    shift24_orth = shift24_aa - shift24_in_B @ B24_g.T    # (20, 1280)
    shift24_orth_sq = torch.sum(shift24_orth ** 2, dim=-1)# (20,)
    shift24_orth_W = shift24_orth @ prep.W24              # (20, 64)

    shift33_in_B = shift33_aa @ B33_g                     # (20, K)
    shift33_orth = shift33_aa - shift33_in_B @ B33_g.T    # (20, 1280)
    shift33_orth_sq = torch.sum(shift33_orth ** 2, dim=-1)# (20,)
    shift33_orth_W = shift33_orth @ prep.W33              # (20, 64)

    mu24_in_B = prep.mu_24 @ B24_g
    mu24_orth = prep.mu_24 - mu24_in_B @ B24_g.T
    mu24_orth_sq = torch.sum(mu24_orth ** 2, dim=-1)

    mu33_in_B = prep.mu_33 @ B33_g
    mu33_orth = prep.mu_33 - mu33_in_B @ B33_g.T
    mu33_orth_sq = torch.sum(mu33_orth ** 2, dim=-1)
    mu24_mu33_orth_dot = (mu24_orth @ mu33_orth.T)        # (20, 20)
    mu33_diff_orth_sq = torch.sum((mu33_orth.unsqueeze(1) - mu33_orth.unsqueeze(0)) ** 2, dim=-1)  # (20, 20)

    def compute_chunk_uncentered_f158(idx_arr: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        idx_t = torch.tensor(idx_arr, dtype=torch.long)
        c24 = cache.coef24_cpu[idx_t].to(device, non_blocking=True).float()
        r24_sq = cache.res24_sq_cpu[idx_t].to(device, non_blocking=True)
        c33 = cache.coef33_cpu[idx_t].to(device, non_blocking=True).float()
        r33_sq = cache.res33_sq_cpu[idx_t].to(device, non_blocking=True)
        d24_33_orth = cache.dot24_33_cpu[idx_t].to(device, non_blocking=True)
        st33_orth_sq = cache.step33_sq_cpu[idx_t].to(device, non_blocking=True)
        lp20 = cache.lp20_cpu[idx_t].to(device, non_blocking=True).float()
        aa = cache.aa_cpu[idx_t].to(device, non_blocking=True).long()
        m = cache.mask_cpu[idx_t].to(device, non_blocking=True)

        p20 = torch.exp(lp20)

        # Centered coordinates in B24 / B33 + exact orthogonal adjustments
        c24_m_B = c24 - shift24_in_B[aa]
        proj24_raw = c24_m_B @ B24_W24 - shift24_orth_W[aa]
        proj24 = proj24_raw / prep.SD24
        tot_c24_m_sq = torch.sum(c24_m_B ** 2, dim=-1) + r24_sq + shift24_orth_sq[aa]
        off24 = torch.sqrt((tot_c24_m_sq - torch.sum(proj24_raw ** 2, dim=-1)).clamp(min=0.0)).unsqueeze(-1) / 20.0

        c33_m_B = c33 - shift33_in_B[aa]
        proj33_raw = c33_m_B @ B33_W33 - shift33_orth_W[aa]
        proj33 = proj33_raw / prep.SD33
        tot_c33_m_sq = torch.sum(c33_m_B ** 2, dim=-1) + r33_sq + shift33_orth_sq[aa]
        off33 = torch.sqrt((tot_c33_m_sq - torch.sum(proj33_raw ** 2, dim=-1)).clamp(min=0.0)).unsqueeze(-1) / 20.0

        c24_B = c24 - mu24_in_B[aa]
        c33_B = c33 - mu33_in_B[aa]
        n24_sq = (torch.sum(c24_B ** 2, dim=-1) + r24_sq + mu24_orth_sq[aa]).clamp(min=1e-8)
        n33_sq = (torch.sum(c33_B ** 2, dim=-1) + r33_sq + mu33_orth_sq[aa]).clamp(min=1e-8)
        norm24 = (torch.sqrt(n24_sq) / 25.0).unsqueeze(-1)
        norm33 = (torch.sqrt(n33_sq) / 25.0).unsqueeze(-1)

        dot_in_B = torch.sum((c24_B @ B24_B33) * c33_B, dim=-1)
        dot_tot = dot_in_B + d24_33_orth + mu24_mu33_orth_dot[aa, aa]
        cos24_33 = (dot_tot / torch.sqrt(n24_sq * n33_sq)).clamp(-1.0, 1.0).unsqueeze(-1)

        delta33 = torch.zeros((c24.size(0), c24.size(1), 1), device=device, dtype=torch.float32)
        diff_B_sq = torch.sum((c33_B[:, 1:] - c33_B[:, :-1]) ** 2, dim=-1)
        aa_prev, aa_cur = aa[:, :-1], aa[:, 1:]
        step_sq = (diff_B_sq + st33_orth_sq[:, 1:] + mu33_diff_orth_sq[aa_cur, aa_prev]).clamp(min=0.0)
        delta33[:, 1:, 0] = torch.sqrt(step_sq) / 25.0
        # If sequence has >= 2 valid tokens, copy pos 1 -> pos 0
        has2 = m[:, 1]
        delta33[:, 0, 0] = torch.where(has2, delta33[:, 1, 0], torch.zeros_like(delta33[:, 0, 0]))

        act_lp = lp20.gather(-1, aa.unsqueeze(-1))
        max_lp = lp20.max(dim=-1, keepdim=True).values
        margin_lp = act_lp - max_lp
        ent_lp = -torch.sum(p20 * lp20, dim=-1, keepdim=True)
        rank_mass = torch.sum(p20 * (lp20 > act_lp).float(), dim=-1, keepdim=True)

        f = torch.cat(
            [
                proj24,
                proj33,
                lp20 / 5.0,
                act_lp / 3.0,
                margin_lp / 3.0,
                ent_lp / 2.5,
                rank_mass,
                off24,
                off33,
                norm24,
                norm33,
                cos24_33,
                delta33,
            ],
            dim=-1,
        )
        return f, aa, m

    # 3. Fit mu_f158 strictly on `nat_train_indices`
    f158_sum = torch.zeros((20, D_TOK), device=device, dtype=torch.float64)
    f158_cnt = torch.zeros(20, device=device, dtype=torch.float64)
    for st_i in range(0, len(nat_train_indices), 512):
        sub_nat = nat_train_indices[st_i : st_i + 512]
        f_b, aa_b, m_b = compute_chunk_uncentered_f158(sub_nat)
        flat_m = m_b.reshape(-1)
        flat_aa = aa_b.reshape(-1)[flat_m]
        flat_f = f_b.reshape(-1, D_TOK)[flat_m].double()
        f158_sum.index_add_(0, flat_aa, flat_f)
        f158_cnt.index_add_(0, flat_aa, torch.ones_like(flat_aa, dtype=torch.float64))

    mu_f158 = (f158_sum / f158_cnt.clamp(min=1.0).unsqueeze(1)).float()
    prep.mu_f158.copy_(mu_f158)

    # 4. Materialize centered fp16 features for `target_indices`
    n_tgt = len(target_indices)
    out_feats = torch.zeros((n_tgt, L_MAX_TRIM, D_TOK), device=device, dtype=torch.float16)
    out_mask = torch.zeros((n_tgt, L_MAX_TRIM), device=device, dtype=torch.bool)
    for st_i in range(0, n_tgt, 512):
        en_i = min(n_tgt, st_i + 512)
        f_b, aa_b, m_b = compute_chunk_uncentered_f158(target_indices[st_i:en_i])
        f_b = torch.where(m_b.unsqueeze(-1), f_b - mu_f158[aa_b], torch.zeros_like(f_b))
        out_feats[st_i:en_i] = f_b.half()
        out_mask[st_i:en_i] = m_b

    return prep, out_feats, out_mask


_MODEL_INIT_LOCK = threading.Lock()


def train_pertoken_detector(
    tok_feats_tr: torch.Tensor,
    tok_mask_tr: torch.Tensor,
    x_global_tr: Optional[torch.Tensor],
    y_tr: np.ndarray,
    epochs: int = 16,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-2,
    global_drop_prob: float = 0.0,
    seed: int = SEED,
    sample_weights: Optional[np.ndarray] = None,
    init_state_dict: Optional[Dict[str, torch.Tensor]] = None,
    train_slots: Optional[torch.Tensor] = None,
) -> PerTokenDetector:
    """Train (or warm-start) the clean single-stage unstripped `PerTokenDetector` on one training split.
    Supports `train_slots` to gather mini-batches directly from `union_tok` with zero tensor duplication,
    and isolates per-device RNG state so multi-GPU LOAO threads never interfere.
    """
    device = tok_feats_tr.device
    with _MODEL_INIT_LOCK:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net_cpu = PerTokenDetector(
                d_in=D_TOK,
                d_global=x_global_tr.size(1) if x_global_tr is not None else 0,
                d_model=128,
                n_heads=4,
                dropout=0.25,
            )
    net = net_cpu.to(device)
    if device.type == "cuda":
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        torch.cuda.default_generators[dev_idx].manual_seed(seed)
    perm_gen = torch.Generator(device=device)
    perm_gen.manual_seed(seed + 1009)

    if init_state_dict is not None:
        net.load_state_dict(init_state_dict, strict=True)
    net.global_drop_prob = float(global_drop_prob)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    y_t = torch.tensor(y_tr, device=device, dtype=torch.float32)
    w_t = (
        torch.tensor(sample_weights, device=device, dtype=torch.float32)
        if sample_weights is not None
        else None
    )
    n_tr = len(y_tr)
    if train_slots is not None and int(train_slots.numel()) != n_tr:
        raise ValueError(f"train_slots length ({train_slots.numel()}) != len(y_tr) ({n_tr})")

    if init_state_dict is not None:
        steps_per_ep = max(1, (n_tr + batch_size - 1) // batch_size)
        total_steps = max(steps_per_ep + 1, epochs * steps_per_ep)

        def _warm_lr_fn(step_idx: int) -> float:
            if step_idx < steps_per_ep:
                return 0.2 + 0.8 * float(step_idx + 1) / float(steps_per_ep)
            prog = float(step_idx - steps_per_ep) / float(max(1, total_steps - steps_per_ep))
            return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        step_sched: Optional[torch.optim.lr_scheduler.LambdaLR] = torch.optim.lr_scheduler.LambdaLR(
            opt, lr_lambda=_warm_lr_fn
        )
        ep_sched = None
    else:
        step_sched = None
        ep_sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    net.train()
    for _ep in range(epochs):
        perm = torch.randperm(n_tr, generator=perm_gen, device=device)
        for b_st in range(0, n_tr, batch_size):
            sel = perm[b_st : b_st + batch_size]
            row_idx = train_slots[sel] if train_slots is not None else sel
            bx = tok_feats_tr[row_idx].float()
            bm = tok_mask_tr[row_idx]
            bg = x_global_tr[row_idx] if x_global_tr is not None else None
            by = y_t[sel]

            opt.zero_grad(set_to_none=True)
            s_seq, _, s_tok = net(bx, bm, bg)
            lengths = bm.sum(dim=1).clamp(min=1).float()
            s_tok_mean = (s_tok * bm.float()).sum(dim=1) / lengths
            if w_t is None:
                loss = F.binary_cross_entropy_with_logits(s_seq, by) + 0.25 * F.binary_cross_entropy_with_logits(
                    s_tok_mean, by
                )
            else:
                bw = w_t[sel]
                per_ex = F.binary_cross_entropy_with_logits(
                    s_seq, by, reduction="none"
                ) + 0.25 * F.binary_cross_entropy_with_logits(s_tok_mean, by, reduction="none")
                loss = (per_ex * bw).sum() / bw.sum().clamp(min=1e-6)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            if step_sched is not None:
                step_sched.step()
        if ep_sched is not None:
            ep_sched.step()

    net.eval()
    return net


@dataclass
class Wave55MinedSplit:
    slots: np.ndarray
    labels: np.ndarray
    weights: np.ndarray
    n_mined_syn_canon: int
    n_avail_w55_canon: int
    thr_oob_q99: float
    thr_oob_q50: float
    per_cell_mined: Dict[str, int]
    selected_global_by_cell: Dict[str, np.ndarray]
    oob_scores_by_cell: Dict[str, np.ndarray]
    posneg_slots: Optional[np.ndarray] = None
    posneg_labels: Optional[np.ndarray] = None
    posneg_weights: Optional[np.ndarray] = None
    n_mined_aux_nat_canon: int = 0
    n_avail_aux_nat_canon: int = 0
    thr_oob_q85: float = 0.0
    thr_oob_q95: float = 0.0
    thr_oob_q995: float = 0.0
    per_stratum_mined_nat: Optional[Dict[str, int]] = None
    selected_aux_nat_global_by_stratum: Optional[Dict[str, np.ndarray]] = None
    oob_scores_by_aux_stratum: Optional[Dict[str, np.ndarray]] = None


def mine_wave55_and_build_v22_split(
    union_tok: torch.Tensor,
    union_mask: torch.Tensor,
    union_glob: torch.Tensor,
    slot_of_global: np.ndarray,
    nat_tr_global: np.ndarray,
    anchor_syn_global: np.ndarray,
    net_teacher: PerTokenDetector,
    w55_elig_by_cell: Dict[str, Tuple[np.ndarray, int]],
    crop_view_of: Optional[np.ndarray],
    mine_margin: float = 1.0,
    oob_epochs: int = 8,
    batch_size: int = 256,
    global_drop_prob: float = 0.30,
    hard_nat_top_frac: float = 0.15,
    hard_nat_rel_weight: float = 2.2,
    precomputed_nat_oob: Optional[np.ndarray] = None,
    precomputed_w55_oob: Optional[Dict[str, np.ndarray]] = None,
    aux_nat_elig_by_stratum: Optional[Dict[str, Tuple[np.ndarray, int]]] = None,
    precomputed_aux_nat_oob: Optional[Dict[str, np.ndarray]] = None,
    posneg_rel_weight: float = 1.35,
    seed: int = SEED,
) -> Wave55MinedSplit:
    """Strictly leak-free Wave 5.5 rejection mining (`pos-only` + optional `pos+neg` companion split):
      1. Obtains uncompressed out-of-sample natural logits `s_nat_oob` and matched-scale Wave-5.5
         candidate logits `s_w55_oob` (plus optional `s_aux_nat_oob`) either from precomputed 5-fold OOF
         teacher scores (for final production `v2.2`) or via a 2-split out-of-bag pass on
         `(anchor_syn_global, nat_tr_global)` where all candidates are scored by the exact same `net_oob` models.
      2. Selects up to each cell's quota `1x` without replacement (`70%` boundary zone `[q50, q99+margin]`
         + `30%` deep evaders `< q50`).
      3. `pos-only` split: combines `anchor_syn_global + w55_mined` (`w=1.0`) with `1x` unique `nat_tr_global`
         weighted by OOB hardness (`hard_nat_rel_weight` on top `hard_nat_top_frac`, normalized to 50/50 class weight).
      4. Optional `pos+neg` companion split (when `aux_nat_elig_by_stratum` is provided): pairs the exact same
         `pos_canon` (`w=1.0`) with `nat_tr_global + aux_nat_mined`, where `aux_nat_mined` is drawn `1x` without
         replacement from the artifact-guarded boundary band `[thr_oob_q85, thr_oob_q995]` (`70%` `[q95, q995]` +
         `30%` `[q85, q95)`), normalized so `sum(w_neg) == sum(w_pos)`.
    """
    device = union_tok.device
    rng = np.random.RandomState(seed + 551)

    elig_cells_nonempty = [c for c, (g_arr, cap_c) in w55_elig_by_cell.items() if len(g_arr) > 0 and cap_c > 0]
    elig_aux_strata = (
        [st for st, (g_n, cap_n) in aux_nat_elig_by_stratum.items() if len(g_n) > 0 and cap_n > 0]
        if aux_nat_elig_by_stratum
        else []
    )
    oob_scores_by_cell: Dict[str, np.ndarray] = {}
    oob_scores_by_aux_stratum: Dict[str, np.ndarray] = {}

    if (
        precomputed_nat_oob is not None
        and precomputed_w55_oob is not None
        and (not elig_aux_strata or precomputed_aux_nat_oob is not None)
    ):
        s_nat_oob = np.asarray(precomputed_nat_oob, dtype=np.float32)
        for cname in elig_cells_nonempty:
            oob_scores_by_cell[cname] = np.asarray(precomputed_w55_oob[cname], dtype=np.float32)
        if elig_aux_strata and precomputed_aux_nat_oob is not None:
            for st in elig_aux_strata:
                oob_scores_by_aux_stratum[st] = np.asarray(precomputed_aux_nat_oob[st], dtype=np.float32)
    elif len(nat_tr_global) >= 10 and len(anchor_syn_global) >= 10:
        base_c = np.concatenate([anchor_syn_global, nat_tr_global])
        base_y = np.r_[np.ones(len(anchor_syn_global), dtype=np.int64), np.zeros(len(nat_tr_global), dtype=np.int64)]
        s_nat_oob = np.zeros(len(nat_tr_global), dtype=np.float32)
        for cname in elig_cells_nonempty:
            oob_scores_by_cell[cname] = np.zeros(len(w55_elig_by_cell[cname][0]), dtype=np.float32)
        if elig_aux_strata and aux_nat_elig_by_stratum is not None:
            for st in elig_aux_strata:
                oob_scores_by_aux_stratum[st] = np.zeros(len(aux_nat_elig_by_stratum[st][0]), dtype=np.float32)

        skf2 = StratifiedKFold(n_splits=2, shuffle=True, random_state=seed + 19)
        n_pos_c = len(anchor_syn_global)
        for sp_i, (sub_tr, sub_va) in enumerate(skf2.split(np.zeros(len(base_c)), base_y)):
            tr_v, y_v = augment_with_crop_views(base_c[sub_tr], base_y[sub_tr].astype(np.float32), crop_view_of)
            sl_tr = torch.tensor(slot_of_global[tr_v], device=device, dtype=torch.long)
            net_oob = train_pertoken_detector(
                union_tok,
                union_mask,
                union_glob,
                y_v,
                epochs=oob_epochs,
                batch_size=batch_size,
                global_drop_prob=global_drop_prob,
                seed=seed + 71 + sp_i,
                train_slots=sl_tr,
            )
            va_nat_positions = sub_va[sub_va >= n_pos_c] - n_pos_c
            if len(va_nat_positions) > 0:
                sl_va_nat = torch.tensor(slot_of_global[nat_tr_global[va_nat_positions]], device=device, dtype=torch.long)
                s_nat_oob[va_nat_positions] = predict_logits(
                    net_oob, union_tok, union_mask, union_glob, slots=sl_va_nat
                )
            for cname in elig_cells_nonempty:
                g_arr_c = w55_elig_by_cell[cname][0]
                sl_w = torch.tensor(slot_of_global[g_arr_c], device=device, dtype=torch.long)
                oob_scores_by_cell[cname] += 0.5 * predict_logits(
                    net_oob, union_tok, union_mask, union_glob, slots=sl_w
                )
            if elig_aux_strata and aux_nat_elig_by_stratum is not None:
                for st in elig_aux_strata:
                    g_arr_n = aux_nat_elig_by_stratum[st][0]
                    sl_n = torch.tensor(slot_of_global[g_arr_n], device=device, dtype=torch.long)
                    oob_scores_by_aux_stratum[st] += 0.5 * predict_logits(
                        net_oob, union_tok, union_mask, union_glob, slots=sl_n
                    )
            del net_oob
    else:
        sl_nat = torch.tensor(slot_of_global[nat_tr_global], device=device, dtype=torch.long)
        s_nat_oob = predict_logits(net_teacher, union_tok, union_mask, union_glob, slots=sl_nat)
        for cname in elig_cells_nonempty:
            g_arr_c = w55_elig_by_cell[cname][0]
            sl_w = torch.tensor(slot_of_global[g_arr_c], device=device, dtype=torch.long)
            oob_scores_by_cell[cname] = predict_logits(net_teacher, union_tok, union_mask, union_glob, slots=sl_w)
        if elig_aux_strata and aux_nat_elig_by_stratum is not None:
            for st in elig_aux_strata:
                g_arr_n = aux_nat_elig_by_stratum[st][0]
                sl_n = torch.tensor(slot_of_global[g_arr_n], device=device, dtype=torch.long)
                oob_scores_by_aux_stratum[st] = predict_logits(
                    net_teacher, union_tok, union_mask, union_glob, slots=sl_n
                )

    thr_oob_q995 = float(np.quantile(s_nat_oob, 0.995))
    thr_oob_q99 = float(np.quantile(s_nat_oob, 0.99))
    thr_oob_q95 = float(np.quantile(s_nat_oob, 0.95))
    thr_oob_q85 = float(np.quantile(s_nat_oob, 1.0 - hard_nat_top_frac))
    thr_oob_q50 = float(np.quantile(s_nat_oob, 0.50))
    upper_cut = thr_oob_q99 + float(mine_margin)

    # 2. Out-of-sample Wave 5.5 rejection mining (strictly 1x unique, stratified boundary + deep)
    mined_parts: List[np.ndarray] = []
    per_cell_mined: Dict[str, int] = {}
    selected_global_by_cell: Dict[str, np.ndarray] = {}
    n_avail_tot = 0

    for cname, (g_arr, cap_c) in w55_elig_by_cell.items():
        if len(g_arr) == 0 or cap_c <= 0:
            per_cell_mined[cname] = 0
            selected_global_by_cell[cname] = np.empty(0, dtype=np.int64)
            continue
        n_avail_tot += len(g_arr)
        s_c = oob_scores_by_cell[cname]

        ev_idx = np.flatnonzero(s_c <= upper_cut)
        min_floor = min(len(g_arr), max(1, cap_c // 4))
        if len(ev_idx) < min_floor:
            ev_idx = np.argsort(s_c)[:min_floor]

        if len(ev_idx) <= cap_c:
            picked_local = ev_idx
        else:
            ev_scores = s_c[ev_idx]
            bnd_pool = ev_idx[ev_scores >= thr_oob_q50]
            deep_pool = ev_idx[ev_scores < thr_oob_q50]
            want_bnd = int(round(0.70 * cap_c))
            want_deep = cap_c - want_bnd
            if len(bnd_pool) < want_bnd:
                take_bnd = bnd_pool
                take_deep = rng.choice(deep_pool, size=min(len(deep_pool), cap_c - len(take_bnd)), replace=False)
            elif len(deep_pool) < want_deep:
                take_deep = deep_pool
                take_bnd = rng.choice(bnd_pool, size=min(len(bnd_pool), cap_c - len(take_deep)), replace=False)
            else:
                take_bnd = rng.choice(bnd_pool, size=want_bnd, replace=False)
                take_deep = rng.choice(deep_pool, size=want_deep, replace=False)
            picked_local = np.concatenate([take_bnd, take_deep])

        picked_g = g_arr[picked_local]
        mined_parts.append(picked_g)
        per_cell_mined[cname] = int(len(picked_g))
        selected_global_by_cell[cname] = picked_g

    w55_mined_global = np.concatenate(mined_parts) if mined_parts else np.empty(0, dtype=np.int64)
    pos_canon = np.concatenate([anchor_syn_global, w55_mined_global])
    w_pos_c = np.ones(len(pos_canon), dtype=np.float32)

    w_neg_raw = np.where(s_nat_oob >= thr_oob_q85, float(hard_nat_rel_weight), 1.0).astype(np.float32)
    neg_scale = float(len(pos_canon)) / max(1e-6, float(np.sum(w_neg_raw)))
    w_neg_c = w_neg_raw * neg_scale

    canon_all = np.concatenate([pos_canon, nat_tr_global])
    y_all = np.r_[np.ones(len(pos_canon), dtype=np.float32), np.zeros(len(nat_tr_global), dtype=np.float32)]
    w_all = np.concatenate([w_pos_c, w_neg_c])

    views_v22, y_v22, w_v22 = augment_with_crop_views_and_weights(canon_all, y_all, w_all, crop_view_of)
    slots_v22 = slot_of_global[views_v22]
    if np.any(slots_v22 < 0):
        raise RuntimeError("Unmaterialized global view encountered in mine_wave55_and_build_v22_split.")

    # 3. Optional companion `pos+neg` split using exact same `pos_canon` + artifact-guarded `[q85, q995]` aux naturals
    posneg_slots: Optional[np.ndarray] = None
    posneg_labels: Optional[np.ndarray] = None
    posneg_weights: Optional[np.ndarray] = None
    n_mined_aux_nat = 0
    n_avail_aux_nat = 0
    per_stratum_mined_nat: Optional[Dict[str, int]] = None
    selected_aux_nat_by_stratum: Optional[Dict[str, np.ndarray]] = None

    if elig_aux_strata and aux_nat_elig_by_stratum is not None:
        rng_neg = np.random.RandomState(seed + 773)
        aux_nat_parts: List[np.ndarray] = []
        aux_nat_score_parts: List[np.ndarray] = []
        per_stratum_mined_nat = {}
        selected_aux_nat_by_stratum = {}

        for st, (g_arr_n, cap_n) in aux_nat_elig_by_stratum.items():
            if len(g_arr_n) == 0 or cap_n <= 0:
                per_stratum_mined_nat[st] = 0
                selected_aux_nat_by_stratum[st] = np.empty(0, dtype=np.int64)
                continue
            n_avail_aux_nat += len(g_arr_n)
            s_n = oob_scores_by_aux_stratum[st]

            # Artifact-guarded false-positive boundary band: [thr_oob_q85, thr_oob_q995]
            cand_n = np.flatnonzero((s_n >= thr_oob_q85) & (s_n <= thr_oob_q995))
            min_floor_n = min(len(g_arr_n), max(1, cap_n // 6))
            if len(cand_n) < min_floor_n:
                safe_idx = np.flatnonzero(s_n <= thr_oob_q995)
                if len(safe_idx) >= min_floor_n:
                    cand_n = safe_idx[np.argsort(s_n[safe_idx])[-min_floor_n:]]
                else:
                    cand_n = np.argsort(s_n)[-min_floor_n:]

            if len(cand_n) <= cap_n:
                picked_n_local = cand_n
            else:
                c_scores = s_n[cand_n]
                hi_pool = cand_n[c_scores >= thr_oob_q95]
                mid_pool = cand_n[c_scores < thr_oob_q95]
                want_hi = int(round(0.70 * cap_n))
                want_mid = cap_n - want_hi
                if len(hi_pool) < want_hi:
                    take_hi = hi_pool
                    take_mid = rng_neg.choice(mid_pool, size=min(len(mid_pool), cap_n - len(take_hi)), replace=False)
                elif len(mid_pool) < want_mid:
                    take_mid = mid_pool
                    take_hi = rng_neg.choice(hi_pool, size=min(len(hi_pool), cap_n - len(take_mid)), replace=False)
                else:
                    take_hi = rng_neg.choice(hi_pool, size=want_hi, replace=False)
                    take_mid = rng_neg.choice(mid_pool, size=want_mid, replace=False)
                picked_n_local = np.concatenate([take_hi, take_mid])

            picked_n_g = g_arr_n[picked_n_local]
            aux_nat_parts.append(picked_n_g)
            aux_nat_score_parts.append(s_n[picked_n_local])
            per_stratum_mined_nat[st] = int(len(picked_n_g))
            selected_aux_nat_by_stratum[st] = picked_n_g

        aux_mined_global = np.concatenate(aux_nat_parts) if aux_nat_parts else np.empty(0, dtype=np.int64)
        aux_mined_scores = np.concatenate(aux_nat_score_parts) if aux_nat_score_parts else np.empty(0, dtype=np.float32)
        n_mined_aux_nat = int(len(aux_mined_global))

        neg_canon_pn = np.concatenate([nat_tr_global, aux_mined_global])
        s_neg_pn = np.concatenate([s_nat_oob, aux_mined_scores])
        w_neg_pn_raw = np.where(s_neg_pn >= thr_oob_q85, float(posneg_rel_weight), 1.0).astype(np.float32)
        neg_scale_pn = float(len(pos_canon)) / max(1e-6, float(np.sum(w_neg_pn_raw)))
        w_neg_pn = w_neg_pn_raw * neg_scale_pn

        canon_pn = np.concatenate([pos_canon, neg_canon_pn])
        y_pn = np.r_[np.ones(len(pos_canon), dtype=np.float32), np.zeros(len(neg_canon_pn), dtype=np.float32)]
        w_pn = np.concatenate([w_pos_c, w_neg_pn])

        views_pn, y_v_pn, w_v_pn = augment_with_crop_views_and_weights(canon_pn, y_pn, w_pn, crop_view_of)
        posneg_slots = slot_of_global[views_pn]
        if np.any(posneg_slots < 0):
            raise RuntimeError("Unmaterialized global view encountered in pos+neg split.")
        posneg_labels = y_v_pn
        posneg_weights = w_v_pn

    return Wave55MinedSplit(
        slots=slots_v22,
        labels=y_v22,
        weights=w_v22,
        n_mined_syn_canon=int(len(w55_mined_global)),
        n_avail_w55_canon=int(n_avail_tot),
        thr_oob_q99=thr_oob_q99,
        thr_oob_q50=thr_oob_q50,
        per_cell_mined=per_cell_mined,
        selected_global_by_cell=selected_global_by_cell,
        oob_scores_by_cell=oob_scores_by_cell,
        posneg_slots=posneg_slots,
        posneg_labels=posneg_labels,
        posneg_weights=posneg_weights,
        n_mined_aux_nat_canon=n_mined_aux_nat,
        n_avail_aux_nat_canon=n_avail_aux_nat,
        thr_oob_q85=thr_oob_q85,
        thr_oob_q95=thr_oob_q95,
        thr_oob_q995=thr_oob_q995,
        per_stratum_mined_nat=per_stratum_mined_nat,
        selected_aux_nat_global_by_stratum=selected_aux_nat_by_stratum,
        oob_scores_by_aux_stratum=oob_scores_by_aux_stratum if elig_aux_strata else None,
    )


@dataclass
class FoldHardMiningPools:
    hard_syn_global: np.ndarray
    p_hard_syn: np.ndarray
    hard_nat_global: np.ndarray
    p_hard_nat: np.ndarray
    n_evader_syn: int
    train_thresholds: Dict[str, float]


def mine_fold_hard_pools(
    all_syn_tr_global: np.ndarray,
    s_syn_all: np.ndarray,
    nat_tr_global: np.ndarray,
    s_nat_all: np.ndarray,
    syn_margin: float = 1.5,
    min_syn_frac: float = 0.20,
    hard_nat_quantile: float = 0.90,
) -> FoldHardMiningPools:
    """Strictly fold-local hard-example mining using only training-split teacher logits."""
    if len(all_syn_tr_global) == 0 or len(nat_tr_global) == 0:
        raise ValueError("Cannot mine hard pools from empty synthetic or natural training split.")
    if len(all_syn_tr_global) != len(s_syn_all) or len(nat_tr_global) != len(s_nat_all):
        raise ValueError("Index / score length mismatch in mine_fold_hard_pools.")

    thr_q90 = float(np.quantile(s_nat_all, hard_nat_quantile))
    thr_q95 = float(np.quantile(s_nat_all, 0.95))
    thr_q97 = float(np.quantile(s_nat_all, 0.97))
    thr_q99 = float(np.quantile(s_nat_all, 0.99))
    thr_q995 = float(np.quantile(s_nat_all, 0.995))

    syn_mask = s_syn_all <= (thr_q99 + syn_margin)
    k_min_syn = max(1, min(len(all_syn_tr_global), int(round(min_syn_frac * len(all_syn_tr_global)))))
    if int(np.sum(syn_mask)) >= k_min_syn:
        sel_syn = np.flatnonzero(syn_mask)
    else:
        sel_syn = np.argsort(s_syn_all)[:k_min_syn]

    hard_syn_global = all_syn_tr_global[sel_syn]
    hard_syn_scores = s_syn_all[sel_syn]
    w_syn = np.where(hard_syn_scores <= thr_q99, 2.0, 1.0).astype(np.float64)
    p_hard_syn = w_syn / np.sum(w_syn)

    nat_mask = s_nat_all >= thr_q90
    sel_nat = np.flatnonzero(nat_mask)
    if len(sel_nat) == 0:
        sel_nat = np.argsort(s_nat_all)[-1:]
    hard_nat_global = nat_tr_global[sel_nat]
    hard_nat_scores = s_nat_all[sel_nat]
    w_nat = np.ones(len(sel_nat), dtype=np.float64)
    w_nat[hard_nat_scores >= thr_q97] = 2.0
    w_nat[hard_nat_scores >= thr_q99] = 3.0
    p_hard_nat = w_nat / np.sum(w_nat)

    train_thresholds = {
        "train_nat_q90": thr_q90,
        "train_nat_q95": thr_q95,
        "train_nat_q97": thr_q97,
        "train_nat_q99": thr_q99,
        "train_nat_q995": thr_q995,
    }
    return FoldHardMiningPools(
        hard_syn_global=hard_syn_global,
        p_hard_syn=p_hard_syn,
        hard_nat_global=hard_nat_global,
        p_hard_nat=p_hard_nat,
        n_evader_syn=int(np.sum(s_syn_all <= thr_q99)),
        train_thresholds=train_thresholds,
    )


def train_pertoken_mined_detector(
    union_tok: torch.Tensor,
    union_mask: torch.Tensor,
    union_glob: Optional[torch.Tensor],
    slot_of_global: np.ndarray,
    anchor_syn_global: np.ndarray,
    anchor_nat_global: np.ndarray,
    pools: FoldHardMiningPools,
    crop_view_of: Optional[np.ndarray],
    anchor_frac: float = 0.30,
    n_pos_budget: Optional[int] = None,
    n_neg_budget: Optional[int] = None,
    init_state_dict: Optional[Dict[str, torch.Tensor]] = None,
    epochs: int = 16,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-2,
    global_drop_prob: float = 0.30,
    seed: int = SEED,
) -> PerTokenDetector:
    """Train or warm-start `PerTokenDetector` with per-epoch `(anchor_frac, 1 - anchor_frac)`
    Anchor + Hard Positives + Hard Negatives sampling on frozen fold-local `prep` tensors.
    """
    if not (0.0 <= anchor_frac <= 1.0):
        raise ValueError(f"anchor_frac must be in [0, 1], got {anchor_frac}")

    device = union_tok.device
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.RandomState(seed + 31)

    pos_budget = len(anchor_syn_global) if n_pos_budget is None else int(n_pos_budget)
    neg_budget = len(anchor_nat_global) if n_neg_budget is None else int(n_neg_budget)
    n_pos_anchor = min(len(anchor_syn_global), int(round(anchor_frac * pos_budget)))
    n_pos_hard = max(0, pos_budget - n_pos_anchor)
    n_neg_anchor = min(len(anchor_nat_global), int(round(anchor_frac * neg_budget)))
    n_neg_hard = max(0, neg_budget - n_neg_anchor)

    net = PerTokenDetector(
        d_in=D_TOK,
        d_global=union_glob.size(1) if union_glob is not None else 0,
        d_model=128,
        n_heads=4,
        dropout=0.25,
    ).to(device)
    if init_state_dict is not None:
        net.load_state_dict(init_state_dict, strict=True)
    net.global_drop_prob = float(global_drop_prob)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)

    def _sample_epoch_views() -> Tuple[np.ndarray, np.ndarray]:
        pos_parts = []
        if n_pos_anchor > 0:
            pos_parts.append(rng.choice(anchor_syn_global, size=n_pos_anchor, replace=False))
        if n_pos_hard > 0:
            pos_parts.append(
                rng.choice(pools.hard_syn_global, size=n_pos_hard, replace=True, p=pools.p_hard_syn)
            )
        neg_parts = []
        if n_neg_anchor > 0:
            neg_parts.append(rng.choice(anchor_nat_global, size=n_neg_anchor, replace=False))
        if n_neg_hard > 0:
            neg_parts.append(
                rng.choice(pools.hard_nat_global, size=n_neg_hard, replace=True, p=pools.p_hard_nat)
            )
        pos_c = np.concatenate(pos_parts) if pos_parts else np.empty(0, dtype=np.int64)
        neg_c = np.concatenate(neg_parts) if neg_parts else np.empty(0, dtype=np.int64)
        ep_canon = np.concatenate([pos_c, neg_c])
        ep_y_c = np.r_[np.ones(len(pos_c), dtype=np.float32), np.zeros(len(neg_c), dtype=np.float32)]
        ep_views, ep_y = augment_with_crop_views(ep_canon, ep_y_c, crop_view_of)
        ep_slots = slot_of_global[ep_views]
        if np.any(ep_slots < 0):
            raise RuntimeError("Unmaterialized global view index encountered in train_pertoken_mined_detector.")
        return ep_slots, ep_y

    epoch_draws = [_sample_epoch_views() for _ in range(epochs)]
    if init_state_dict is not None:
        steps_ep0 = max(1, (len(epoch_draws[0][0]) + batch_size - 1) // batch_size)
        total_steps = max(
            steps_ep0 + 1,
            sum((len(sl) + batch_size - 1) // batch_size for sl, _ in epoch_draws),
        )

        def _warm_cosine_lambda(step_idx: int) -> float:
            if step_idx < steps_ep0:
                return 0.2 + 0.8 * float(step_idx + 1) / float(steps_ep0)
            prog = float(step_idx - steps_ep0) / float(max(1, total_steps - steps_ep0))
            return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        step_sched: Optional[torch.optim.lr_scheduler.LambdaLR] = torch.optim.lr_scheduler.LambdaLR(
            opt, lr_lambda=_warm_cosine_lambda
        )
        ep_sched = None
    else:
        step_sched = None
        ep_sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    net.train()
    for ep_slots, ep_y in epoch_draws:
        slots_t = torch.tensor(ep_slots, device=device, dtype=torch.long)
        y_t = torch.tensor(ep_y, device=device, dtype=torch.float32)
        n_ep = len(ep_slots)
        perm = torch.randperm(n_ep, device=device)
        for b_st in range(0, n_ep, batch_size):
            p_sel = perm[b_st : b_st + batch_size]
            u_sel = slots_t[p_sel]
            bx = union_tok[u_sel].float()
            bm = union_mask[u_sel]
            bg = union_glob[u_sel] if union_glob is not None else None
            by = y_t[p_sel]

            opt.zero_grad(set_to_none=True)
            s_seq, _, s_tok = net(bx, bm, bg)
            lengths = bm.sum(dim=1).clamp(min=1).float()
            s_tok_mean = (s_tok * bm.float()).sum(dim=1) / lengths
            loss = F.binary_cross_entropy_with_logits(s_seq, by) + 0.25 * F.binary_cross_entropy_with_logits(
                s_tok_mean, by
            )
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            if step_sched is not None:
                step_sched.step()
        if ep_sched is not None:
            ep_sched.step()

    net.eval()
    return net


@torch.no_grad()
def predict_logits(
    net: PerTokenDetector,
    tok_feats: torch.Tensor,
    tok_mask: torch.Tensor,
    x_global: Optional[torch.Tensor] = None,
    batch_size: int = 512,
    slots: Optional[torch.Tensor] = None,
) -> np.ndarray:
    """Return raw whole-sequence logits `s_seq` (use sigmoid for calibrated probabilities).
    Supports optional `slots` index tensor so callers never need a contiguous eval copy on GPU.
    """
    net.eval()
    n_tot = int(slots.numel()) if slots is not None else int(tok_feats.size(0))
    if n_tot == 0:
        return np.empty(0, dtype=np.float32)
    out_logits = []
    for b_st in range(0, n_tot, batch_size):
        b_en = min(n_tot, b_st + batch_size)
        idx = slots[b_st:b_en] if slots is not None else slice(b_st, b_en)
        bx = tok_feats[idx].float()
        bm = tok_mask[idx]
        bg = x_global[idx] if x_global is not None else None
        s_seq, _, _ = net(bx, bm, bg)
        out_logits.append(s_seq.cpu().numpy())
    return np.concatenate(out_logits)


def save_detector_checkpoint(
    ckpt_path: Path,
    prep: FoldTokenPreprocessor,
    net: PerTokenDetector,
    thresholds: Dict[str, float],
    metadata: Dict[str, Any],
    trim_mode: str = "pre_esm",
    rope_buf_n: int = ROPE_BUF_N,
    rope_buf_c: int = ROPE_BUF_C,
    crop_jitter_prob: float = 0.0,
    natural_fasta: str = "",
    strip_tags: Optional[bool] = None,
) -> None:
    do_strip = (trim_mode == "pre_esm") if strip_tags is None else bool(strip_tags)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    meta_full = dict(metadata)
    meta_full.update(
        {
            "trim_mode": trim_mode,
            "strip_tags": do_strip,
            "rope_buf_n": rope_buf_n,
            "rope_buf_c": rope_buf_c,
            "crop_jitter_prob": crop_jitter_prob,
            "natural_fasta": natural_fasta,
        }
    )
    payload = {
        "format_version": 2,
        "esm_model_name": "esm2_t33_650M_UR50D",
        "max_len": MAX_LEN,
        "trim_n": TRIM_N,
        "trim_c": TRIM_C,
        "trim_mode": trim_mode,
        "strip_tags": do_strip,
        "rope_buf_n": rope_buf_n,
        "rope_buf_c": rope_buf_c,
        "crop_jitter_prob": crop_jitter_prob,
        "natural_fasta": natural_fasta,
        "d_tok": D_TOK,
        "d_global": net.d_global,
        "d_model": net.d_model,
        "n_heads": net.n_heads,
        "preprocessor_state_dict": prep.cpu().state_dict(),
        "detector_state_dict": net.cpu().state_dict(),
        "thresholds": thresholds,
        "metadata": meta_full,
    }
    torch.save(payload, ckpt_path)
    print(f"[saved] Production single-stage detector checkpoint -> {ckpt_path}")


def save_fold_teacher_checkpoints(
    ckpt_path: Path,
    fold_entries: List[Dict[str, Any]],
    d_global: int,
    d_model: int,
    n_heads: int,
    metadata: Dict[str, Any],
    trim_mode: str = "pre_esm",
    rope_buf_n: int = ROPE_BUF_N,
    rope_buf_c: int = ROPE_BUF_C,
    crop_jitter_prob: float = 0.0,
    natural_fasta: str = "",
    strip_tags: Optional[bool] = None,
) -> None:
    """Save all 5 Part-B fold-local `(prep, net_fused)` teacher checkpoints + strictly fold-local
    training-natural thresholds so Wave 5.5 can mine and warm-start per CV fold with zero test leakage.
    """
    do_strip = (trim_mode == "pre_esm") if strip_tags is None else bool(strip_tags)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 2,
        "kind": "cv_fold_teachers",
        "n_folds": len(fold_entries),
        "esm_model_name": "esm2_t33_650M_UR50D",
        "max_len": MAX_LEN,
        "trim_n": TRIM_N,
        "trim_c": TRIM_C,
        "trim_mode": trim_mode,
        "strip_tags": do_strip,
        "rope_buf_n": rope_buf_n,
        "rope_buf_c": rope_buf_c,
        "crop_jitter_prob": crop_jitter_prob,
        "natural_fasta": natural_fasta,
        "d_tok": D_TOK,
        "d_global": d_global,
        "d_model": d_model,
        "n_heads": n_heads,
        "folds": fold_entries,
        "metadata": dict(metadata),
    }
    torch.save(payload, ckpt_path)
    print(f"[saved] {len(fold_entries)}-fold leak-free teacher checkpoints -> {ckpt_path}")


@torch.no_grad()
def score_fasta_with_checkpoint(
    fasta_path: Path,
    ckpt_path: Path,
    out_tsv: Optional[Path] = None,
    device: Optional[str] = None,
    batch_size: int = 32,
    strip_tags: Optional[bool] = None,
    fold_index: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Standalone inference entry point: loads `ckpt_path` (either production checkpoint or
    `cv_fold_teachers` bundle with `fold_index`), strips terminal cloning tags/leaders,
    runs `esm2_t33_650M_UR50D` + fold-free saved `FoldTokenPreprocessor` + `PerTokenDetector` on any
    FASTA file, and outputs per-sequence scores.
    """
    import esm

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    trim_mode = str(ckpt.get("trim_mode", "post_esm"))
    eff_strip_tags = bool(ckpt.get("strip_tags", trim_mode == "pre_esm")) if strip_tags is None else bool(strip_tags)
    rope_buf_n = int(ckpt.get("rope_buf_n", ROPE_BUF_N))
    rope_buf_c = int(ckpt.get("rope_buf_c", ROPE_BUF_C))
    if ckpt.get("kind") == "cv_fold_teachers":
        folds_list = ckpt["folds"]
        if fold_index is None or not (0 <= int(fold_index) < len(folds_list)):
            raise ValueError(
                f"Checkpoint {ckpt_path.name} is a {len(folds_list)}-fold teacher bundle; "
                f"pass `--fold-index 0..{len(folds_list) - 1}`."
            )
        fe = folds_list[int(fold_index)]
        prep_sd = fe["preprocessor_state_dict"]
        det_sd = fe["detector_state_dict"]
        thr_1pct = float(fe["train_thresholds"]["train_nat_q99"])
        fold_msg = f", fold={int(fold_index)}, thr_train_q99={thr_1pct:+.4f}"
    else:
        prep_sd = ckpt["preprocessor_state_dict"]
        det_sd = ckpt["detector_state_dict"]
        thr_1pct = float(ckpt.get("thresholds", {}).get("logit_1pct_fpr", 0.0))
        fold_msg = ""

    print(
        f"[Predict] Loaded {ckpt_path.name} "
        f"(trim_mode={trim_mode}, strip_tags={eff_strip_tags}, rope_buf=({rope_buf_n},{rope_buf_c}){fold_msg})"
    )

    prep = FoldTokenPreprocessor(n_pcs=64, d_emb=D_EMB, d_tok=ckpt["d_tok"]).to(device)
    prep.load_state_dict(prep_sd)
    prep.eval()

    net = PerTokenDetector(
        d_in=ckpt["d_tok"],
        d_global=ckpt["d_global"],
        d_model=ckpt["d_model"],
        n_heads=ckpt["n_heads"],
        dropout=0.0,
    ).to(device)
    net.load_state_dict(det_sd)
    net.eval()

    records = parse_fasta(fasta_path)
    if not records:
        raise ValueError(f"No FASTA records found in {fasta_path}")

    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model = model.eval().to(device)
    if device.startswith("cuda"):
        model = model.half()
    batch_converter = alphabet.get_batch_converter()
    esm_aa_tok_ids = torch.tensor([alphabet.get_idx(aa) for aa in CANONICAL_AA_STR], device=device, dtype=torch.long)

    n_stripped_total = 0
    results: List[Dict[str, Any]] = []
    for start in range(0, len(records), batch_size):
        batch_recs = records[start : start + batch_size]
        b_sanitized = [sanitize_aa_seq(seq) for _, seq in batch_recs]
        b_strip = [
            strip_construct_tags(s_san, sanitize=False)
            if eff_strip_tags
            else ConstructStripResult(seq, s_san, 0, 0, (), ())
            for (_, seq), s_san in zip(batch_recs, b_sanitized)
        ]
        b_prepped = [
            prepare_esm_input(
                st.cleaned_seq,
                trim_mode=trim_mode,
                rope_buf_n=rope_buf_n,
                rope_buf_c=rope_buf_c,
                strip_tags=False,
            )
            for st in b_strip
        ]
        _, _, b_toks = batch_converter(
            [(f"q_{k}", s_esm if s_esm else "A") for k, (s_esm, _, _) in enumerate(b_prepped)]
        )
        b_toks = b_toks.to(device)

        out = model(b_toks, repr_layers=[24, 33], return_contacts=False)
        r24 = out["representations"][24].float()
        r33 = out["representations"][33].float()
        lp20_all = F.log_softmax(out["logits"][:, :, esm_aa_tok_ids].float(), dim=-1)

        B_cur = len(batch_recs)
        x_tok_b = torch.zeros((B_cur, L_MAX_TRIM, D_TOK), device=device, dtype=torch.float32)
        mask_b = torch.zeros((B_cur, L_MAX_TRIM), device=device, dtype=torch.bool)
        x_glob_b = torch.zeros((B_cur, D_EMB), device=device, dtype=torch.float32)
        valid_b = [False] * B_cur

        for k, (_s_esm, s_int, tok_offset) in enumerate(b_prepped):
            L_i = len(s_int)
            if L_i == 0:
                mask_b[k, 0] = True
                continue
            valid_b[k] = True
            aa_ids = torch.tensor([AA_TO_ID[ch] for ch in s_int], device=device, dtype=torch.long)
            t24 = r24[k, tok_offset : tok_offset + L_i]
            t33 = r33[k, tok_offset : tok_offset + L_i]
            lp20 = lp20_all[k, tok_offset : tok_offset + L_i]

            x_tok_b[k, :L_i] = prep.transform_sequence_tokens(t24, t33, lp20, aa_ids, apply_f158_center=True)
            mask_b[k, :L_i] = True
            x_glob_b[k] = (t33.mean(dim=0) - prep.emb_mean) / prep.emb_std

        s_seq, _, _ = net(x_tok_b, mask_b, x_glob_b if net.d_global > 0 else None)
        probs = torch.sigmoid(s_seq).cpu().numpy()
        logits = s_seq.cpu().numpy()

        for k, ((hdr, raw_seq), st) in enumerate(zip(batch_recs, b_strip)):
            seq_id = hdr.split()[0]
            clean_len = len(st.cleaned_seq)
            stripped_tags_str = (
                ",".join(st.stripped_n_tags + st.stripped_c_tags) if (eff_strip_tags and st.was_stripped) else ""
            )
            if eff_strip_tags and st.was_stripped:
                n_stripped_total += 1
            lg_val = float(logits[k]) if valid_b[k] else float("nan")
            pr_val = float(probs[k]) if valid_b[k] else float("nan")
            pred_flag = int(valid_b[k] and lg_val > thr_1pct)
            results.append(
                {
                    "id": seq_id,
                    "len": len(raw_seq),
                    "clean_len": clean_len,
                    "stripped_n": st.stripped_n_len if eff_strip_tags else 0,
                    "stripped_c": st.stripped_c_len if eff_strip_tags else 0,
                    "stripped_tags": stripped_tags_str,
                    "logit": lg_val,
                    "prob_synthetic": pr_val,
                    "pred_at_1pct_fpr": pred_flag,
                }
            )

    if eff_strip_tags and n_stripped_total > 0:
        print(f"[Predict] Stripped terminal cloning tags/leaders from {n_stripped_total}/{len(results)} sequences")

    if out_tsv is not None:
        out_tsv.parent.mkdir(parents=True, exist_ok=True)
        lines = ["seq_id\tlength\tlogit\tprob_synthetic\tpred_at_1pct_fpr\tclean_length\tstripped_tags"]
        for r in results:
            lines.append(
                f"{r['id']}\t{r['len']}\t{r['logit']:.5f}\t{r['prob_synthetic']:.6f}\t"
                f"{r['pred_at_1pct_fpr']}\t{r['clean_len']}\t{r['stripped_tags']}"
            )
        out_tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[written] Predictions for {len(results)} sequences -> {out_tsv}")

    return results


def resolve_default_natural_fasta(natural_fasta_arg: Optional[str] = None) -> Path:
    if natural_fasta_arg:
        return Path(natural_fasta_arg)
    r2_dir = Path(__file__).resolve().parent
    for candidate_name in ("natural_strata_12k.fasta", "natural_strata_9k.fasta"):
        cand = r2_dir / candidate_name
        if cand.exists():
            return cand
    return r2_dir / "natural_strata_combined.fasta"


def run_training_and_benchmark(args: argparse.Namespace) -> None:
    from grand_pooled_benchmark import N_FOLDS

    t0 = time.time()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    nat_fasta_path = resolve_default_natural_fasta(args.natural_fasta)
    wave5_dir: Optional[Path] = None
    if not args.no_wave5 and args.wave5_dir:
        cand_w5 = Path(args.wave5_dir)
        if cand_w5.is_dir() and any(cand_w5.glob("*.fasta")):
            wave5_dir = cand_w5

    wave55_dir: Optional[Path] = None
    if not args.no_wave55 and args.wave55_dir:
        cand_w55 = Path(args.wave55_dir)
        if cand_w55.is_dir() and any(cand_w55.glob("*.fasta")):
            wave55_dir = cand_w55

    aux_nat_path: Optional[Path] = None
    if wave55_dir is not None and not args.no_aux_natural and args.aux_natural_fasta:
        cand_aux = Path(args.aux_natural_fasta)
        if cand_aux.is_file():
            aux_nat_path = cand_aux

    is_loao_worker = bool(getattr(args, "loao_worker_arch", None))
    do_strip_tags = (args.trim_mode == "pre_esm") if args.strip_tags is None else bool(args.strip_tags)
    if not is_loao_worker:
        print(
            f"=== SINGLE-STAGE UNSTRIPPED PER-TOKEN DETECTOR PIPELINE "
            f"(device={device}, trim_mode={args.trim_mode}, strip_tags={do_strip_tags}, "
            f"crop_jitter_prob={args.crop_jitter_prob}, sampling_mode={args.sampling_mode}, "
            f"natural_fasta={nat_fasta_path.name}, wave5_dir={wave5_dir.name if wave5_dir else 'none'}, "
            f"wave55_dir={wave55_dir.name if wave55_dir else 'none'}, "
            f"aux_natural_fasta={aux_nat_path.name if aux_nat_path else 'none'}) ==="
        )

    import contextlib, io as _io
    with (contextlib.redirect_stdout(_io.StringIO()) if is_loao_worker else contextlib.nullcontext()):
        cells, nat = load_pertoken_benchmark_sequences(nat_fasta_path, wave5_dir=wave5_dir)
        clean_names = list(cells.keys())
        dropped_w3 = filter_wave3_near_nat_90(cells)
        n_total_syn_seqs = sum(len(cells[n].seqs) for n in clean_names)
        print(
            f"[CleanPool] {len(clean_names)} clean synthetic cells "
            f"({n_total_syn_seqs} seqs, dropped_w3={dropped_w3}) + {len(nat.seqs)} naturals"
        )
        w55_pools = load_wave55_auxiliary_pool(
            wave55_dir, cells, holdout_frac=args.wave55_holdout_frac, seed=SEED + 550, extra_seen=nat.seqs
        )
        seen_for_aux_nat: List[str] = list(nat.seqs)
        for cd in cells.values():
            seen_for_aux_nat.extend(cd.seqs)
        for wp in w55_pools.values():
            seen_for_aux_nat.extend(wp.mine_seqs)
            seen_for_aux_nat.extend(wp.eval_seqs)
        aux_nat_pools = (
            load_aux_natural_mining_pool(
                aux_nat_path,
                cap_per_stratum=args.aux_nat_cap_per_stratum,
                extra_seen=seen_for_aux_nat,
            )
            if w55_pools
            else {}
        )
    del seen_for_aux_nat

    nat_folds = get_nat_folds(nat, n_folds=N_FOLDS, seed=SEED)
    arches = sorted({cells[n].spec.arch for n in clean_names})
    strata = np.array(nat.strata)
    has_excised_domains = "Excised_Domains" in nat.stratum_indices

    all_seqs: List[str] = list(nat.seqs)
    nat_global_idx = np.arange(len(nat.seqs), dtype=np.int64)
    cell_global_offsets: Dict[str, np.ndarray] = {}
    cursor = len(all_seqs)
    for cname in clean_names:
        cd = cells[cname]
        n_c = len(cd.seqs)
        cell_global_offsets[cname] = np.arange(cursor, cursor + n_c, dtype=np.int64)
        all_seqs.extend(cd.seqs)
        cursor += n_c
    n_locked_benchmark_seqs = len(all_seqs)

    # Append Wave-5.5 auxiliary sequences AFTER the locked benchmark (`0..n_locked_benchmark_seqs-1` unchanged)
    w55_mine_offsets: Dict[str, np.ndarray] = {}
    w55_eval_offsets: Dict[str, np.ndarray] = {}
    w55_cell_names = list(w55_pools.keys())
    for cname in w55_cell_names:
        wp = w55_pools[cname]
        n_m = len(wp.mine_seqs)
        w55_mine_offsets[cname] = np.arange(cursor, cursor + n_m, dtype=np.int64)
        all_seqs.extend(wp.mine_seqs)
        cursor += n_m
        n_e = len(wp.eval_seqs)
        w55_eval_offsets[cname] = np.arange(cursor, cursor + n_e, dtype=np.int64)
        all_seqs.extend(wp.eval_seqs)
        cursor += n_e
    w55_all_mine_global = (
        np.concatenate([w55_mine_offsets[c] for c in w55_cell_names])
        if w55_cell_names
        else np.empty(0, dtype=np.int64)
    )
    w55_all_eval_global = (
        np.concatenate([w55_eval_offsets[c] for c in w55_cell_names if len(w55_eval_offsets[c]) > 0])
        if w55_cell_names
        else np.empty(0, dtype=np.int64)
    )

    # Append strictly disjoint auxiliary natural mining pool AFTER Wave-5.5 sequences
    aux_nat_offsets: Dict[str, np.ndarray] = {}
    aux_nat_strata_names = list(aux_nat_pools.keys())
    for st_n in aux_nat_strata_names:
        ap = aux_nat_pools[st_n]
        n_an = len(ap.seqs)
        aux_nat_offsets[st_n] = np.arange(cursor, cursor + n_an, dtype=np.int64)
        all_seqs.extend(ap.seqs)
        cursor += n_an
    aux_nat_all_global = (
        np.concatenate([aux_nat_offsets[s] for s in aux_nat_strata_names])
        if aux_nat_strata_names
        else np.empty(0, dtype=np.int64)
    )

    cache_sig = compute_raw_cache_sig(
        all_seqs,
        n_naturals=len(nat.seqs),
        trim_mode=args.trim_mode,
        crop_jitter_prob=args.crop_jitter_prob,
        crop_jitter_n_max=args.crop_jitter_n_max,
        crop_jitter_c_max=args.crop_jitter_c_max,
        indist_nat_indices=nat.stratum_indices.get("Pre2021_InDist"),
        strip_tags=do_strip_tags,
    )
    explicit_cache_dir = Path(args.raw_cache_dir) if getattr(args, "raw_cache_dir", None) else None
    loaded_pair = (
        load_raw_token_cache_dir(explicit_cache_dir, sig=cache_sig, load_s_int=not is_loao_worker)
        if explicit_cache_dir is not None
        else None
    )
    if loaded_pair is not None:
        raw_cache, embs_trim_all = loaded_pair
        if not is_loao_worker:
            print(f"[ESM-2] Reused verified mmap RawTokenCache ({len(all_seqs)} canonical seqs) from {explicit_cache_dir}")
    else:
        if is_loao_worker:
            raise RuntimeError(f"LOAO worker requires valid --raw-cache-dir ({explicit_cache_dir})")
        raw_cache, embs_trim_all = extract_once_for_benchmark(
            all_seqs,
            n_naturals=len(nat.seqs),
            device=device,
            batch_size=args.esm_batch_size,
            trim_mode=args.trim_mode,
            crop_jitter_prob=args.crop_jitter_prob,
            crop_jitter_n_max=args.crop_jitter_n_max,
            crop_jitter_c_max=args.crop_jitter_c_max,
            indist_nat_indices=nat.stratum_indices.get("Pre2021_InDist"),
            strip_tags=do_strip_tags,
        )
        if explicit_cache_dir is not None:
            t_sc = time.time()
            save_raw_token_cache_dir(explicit_cache_dir, cache_sig, raw_cache, embs_trim_all)
            print(f"[ESM-2] Saved mmap RawTokenCache -> {explicit_cache_dir} ({time.time()-t_sc:.1f}s)")

    if not is_loao_worker:
        s_int_all = (
            raw_cache.s_int_list
            if raw_cache.s_int_list is not None
            else [slice_trimmed(s, strip_tags=do_strip_tags) for s in all_seqs]
        )
        Z_trim_all = compute_z24_features(s_int_all, embs_trim_all)
    else:
        s_int_all = []
        Z_trim_all = np.zeros((1, 24), dtype=np.float32)

    modes = ["trim", "pertoken_only", "pertoken_fused"]
    posneg_modes = ["v22_posneg_scr", "v22_posneg_wrm"] if (w55_pools and aux_nat_pools) else []
    v22_modes = (["v22_mined_scr", "v22_mined_wrm"] if w55_pools else []) + posneg_modes
    loao_modes = modes + v22_modes
    hm_modes = (
        ["hm_scr_hard100", "hm_scr_mix30_70", "hm_wrm_hard100", "hm_wrm_mix30_70"]
        if args.ablate_hard_mining
        else []
    )
    part_b_modes = modes + v22_modes + hm_modes

    def _quantiles_from_nat_logits(s_nat_arr: np.ndarray) -> Dict[str, float]:
        return {
            "train_nat_q90": float(np.quantile(s_nat_arr, 0.90)),
            "train_nat_q95": float(np.quantile(s_nat_arr, 0.95)),
            "train_nat_q97": float(np.quantile(s_nat_arr, 0.97)),
            "train_nat_q99": float(np.quantile(s_nat_arr, 0.99)),
            "train_nat_q995": float(np.quantile(s_nat_arr, 0.995)),
        }

    def fit_and_eval_split(
        nat_tr_local: np.ndarray,
        tr_global_base: np.ndarray,
        y_tr_base: np.ndarray,
        eval_global: np.ndarray,
        all_syn_tr_global: Optional[np.ndarray] = None,
        anchor_syn_global: Optional[np.ndarray] = None,
        w55_elig_by_cell: Optional[Dict[str, Tuple[np.ndarray, int]]] = None,
        aux_nat_elig_by_stratum: Optional[Dict[str, Tuple[np.ndarray, int]]] = None,
        run_hard_mining: bool = False,
        capture_fold_ckpt: bool = False,
        forbidden_test_views: Optional[set[int]] = None,
        fold_idx: int = 0,
        split_device: str = device,
    ) -> Tuple[Dict[str, np.ndarray], Optional[Dict[str, Any]]]:
        """Strictly leak-free fit & evaluation returning raw logits for requested modes
        plus optional fold-local teacher/v2.2 checkpoint payload.
        Deduplicates `union_idx` and uses slot-indexed mini-batching to save ~7.6 GiB GPU VRAM.
        """
        out_logits: Dict[str, np.ndarray] = {}
        fold_meta_out: Optional[Dict[str, Any]] = None
        tr_global, y_tr = augment_with_crop_views(tr_global_base, y_tr_base, raw_cache.crop_view_of)

        # 1. Baseline `trim`: LogisticRegression on standardized Layer-33 trimmed mean-pool
        sc_trim = StandardScaler().fit(embs_trim_all[tr_global])
        clf_trim = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs", random_state=SEED)
        clf_trim.fit(sc_trim.transform(embs_trim_all[tr_global]), y_tr)
        out_logits["trim"] = clf_trim.decision_function(sc_trim.transform(embs_trim_all[eval_global]))

        # 2 & 3. Fold-local preprocessor fit ONLY on canonical View-1 `nat_tr_local`
        need_pool = (run_hard_mining or capture_fold_ckpt) and (all_syn_tr_global is not None)
        need_w55 = w55_elig_by_cell is not None and len(w55_elig_by_cell) > 0
        extra_canon_parts: List[np.ndarray] = []
        if need_pool:
            assert all_syn_tr_global is not None
            extra_canon_parts.append(all_syn_tr_global)
            extra_canon_parts.append(nat_global_idx[nat_tr_local])
        if need_w55:
            assert w55_elig_by_cell is not None
            for g_w, _cap_w in w55_elig_by_cell.values():
                if len(g_w) > 0:
                    extra_canon_parts.append(g_w)
            if aux_nat_elig_by_stratum is not None:
                for g_n, _cap_n in aux_nat_elig_by_stratum.values():
                    if len(g_n) > 0:
                        extra_canon_parts.append(g_n)
            extra_canon_parts.append(nat_global_idx[nat_tr_local])

        # Order-preserving deduplication across tr_global, eval_global, and fold-local mining pools
        union_parts: List[np.ndarray] = [tr_global, eval_global]
        if extra_canon_parts:
            pool_canon = np.unique(np.concatenate(extra_canon_parts))
            pool_all_views, _ = augment_with_crop_views(
                pool_canon, np.zeros(len(pool_canon), dtype=np.float32), raw_cache.crop_view_of
            )
            if forbidden_test_views is not None:
                assert forbidden_test_views.isdisjoint(pool_all_views.tolist()), (
                    f"Fold {fold_idx}: test view leaked into fold-local mining pool!"
                )
            union_parts.append(pool_all_views)

        concat_u = np.concatenate(union_parts)
        _, first_pos = np.unique(concat_u, return_index=True)
        union_idx = concat_u[np.sort(first_pos)].astype(np.int64)

        slot_of_global = np.full(len(embs_trim_all), -1, dtype=np.int64)
        slot_of_global[union_idx] = np.arange(len(union_idx), dtype=np.int64)
        tr_slots_t = torch.tensor(slot_of_global[tr_global], device=split_device, dtype=torch.long)
        ev_slots_t = torch.tensor(slot_of_global[eval_global], device=split_device, dtype=torch.long)

        prep, union_tok, union_mask = fit_fold_preprocessor_and_build_tensors(
            raw_cache,
            nat_train_indices=nat_tr_local,
            embs_trim_all=embs_trim_all,
            train_all_indices=tr_global,
            target_indices=union_idx,
            device=split_device,
            seed=SEED,
        )

        emb_u = torch.tensor(embs_trim_all[union_idx], device=split_device, dtype=torch.float32)
        emb_u_s = (emb_u - prep.emb_mean) / prep.emb_std

        # Mode 2: Pure per-token single-stage (`d_global=0`, clean fold-fit `pertoken_nopol`)
        net_tok = train_pertoken_detector(
            union_tok,
            union_mask,
            None,
            y_tr,
            epochs=args.epochs,
            batch_size=args.train_batch_size,
            seed=SEED,
            train_slots=tr_slots_t,
        )
        out_logits["pertoken_only"] = predict_logits(net_tok, union_tok, union_mask, None, slots=ev_slots_t)
        del net_tok

        # Mode 3: Unified single-stage (`pertoken_fused`: per-token + standardized global Layer 33)
        net_fused = train_pertoken_detector(
            union_tok,
            union_mask,
            emb_u_s,
            y_tr,
            epochs=args.epochs,
            batch_size=args.train_batch_size,
            global_drop_prob=args.global_drop_prob,
            seed=SEED,
            train_slots=tr_slots_t,
        )
        out_logits["pertoken_fused"] = predict_logits(net_fused, union_tok, union_mask, emb_u_s, slots=ev_slots_t)

        if need_w55:
            assert w55_elig_by_cell is not None and anchor_syn_global is not None
            t_w55 = time.time()
            nat_tr_global_c = nat_global_idx[nat_tr_local]
            w55_split = mine_wave55_and_build_v22_split(
                union_tok=union_tok,
                union_mask=union_mask,
                union_glob=emb_u_s,
                slot_of_global=slot_of_global,
                nat_tr_global=nat_tr_global_c,
                anchor_syn_global=anchor_syn_global,
                net_teacher=net_fused,
                w55_elig_by_cell=w55_elig_by_cell,
                crop_view_of=raw_cache.crop_view_of,
                mine_margin=args.wave55_mine_margin,
                oob_epochs=8,
                batch_size=args.train_batch_size,
                global_drop_prob=args.global_drop_prob,
                hard_nat_top_frac=args.hard_nat_top_frac,
                hard_nat_rel_weight=args.hard_nat_weight,
                aux_nat_elig_by_stratum=aux_nat_elig_by_stratum,
                posneg_rel_weight=args.posneg_nat_weight,
                seed=SEED + 500 + fold_idx,
            )
            sl_v22_t = torch.tensor(w55_split.slots, device=split_device, dtype=torch.long)
            teacher_sd_w55 = {k: v.detach().clone() for k, v in net_fused.state_dict().items()}

            net_v22_scr = train_pertoken_detector(
                union_tok,
                union_mask,
                emb_u_s,
                w55_split.labels,
                epochs=args.epochs,
                batch_size=args.train_batch_size,
                global_drop_prob=args.global_drop_prob,
                seed=SEED + 610 + fold_idx,
                sample_weights=w55_split.weights,
                init_state_dict=None,
                train_slots=sl_v22_t,
            )
            out_logits["v22_mined_scr"] = predict_logits(
                net_v22_scr, union_tok, union_mask, emb_u_s, slots=ev_slots_t
            )

            net_v22_wrm = train_pertoken_detector(
                union_tok,
                union_mask,
                emb_u_s,
                w55_split.labels,
                epochs=args.warm_epochs,
                batch_size=args.train_batch_size,
                lr=args.warm_lr,
                global_drop_prob=args.global_drop_prob,
                seed=SEED + 710 + fold_idx,
                sample_weights=w55_split.weights,
                init_state_dict=teacher_sd_w55,
                train_slots=sl_v22_t,
            )
            out_logits["v22_mined_wrm"] = predict_logits(
                net_v22_wrm, union_tok, union_mask, emb_u_s, slots=ev_slots_t
            )

            net_posneg_scr: Optional[PerTokenDetector] = None
            net_posneg_wrm: Optional[PerTokenDetector] = None
            if (
                w55_split.posneg_slots is not None
                and w55_split.posneg_labels is not None
                and w55_split.posneg_weights is not None
            ):
                sl_pn_t = torch.tensor(w55_split.posneg_slots, device=split_device, dtype=torch.long)
                net_posneg_scr = train_pertoken_detector(
                    union_tok,
                    union_mask,
                    emb_u_s,
                    w55_split.posneg_labels,
                    epochs=args.epochs,
                    batch_size=args.train_batch_size,
                    global_drop_prob=args.global_drop_prob,
                    seed=SEED + 810 + fold_idx,
                    sample_weights=w55_split.posneg_weights,
                    init_state_dict=None,
                    train_slots=sl_pn_t,
                )
                out_logits["v22_posneg_scr"] = predict_logits(
                    net_posneg_scr, union_tok, union_mask, emb_u_s, slots=ev_slots_t
                )

                net_posneg_wrm = train_pertoken_detector(
                    union_tok,
                    union_mask,
                    emb_u_s,
                    w55_split.posneg_labels,
                    epochs=args.warm_epochs,
                    batch_size=args.train_batch_size,
                    lr=args.warm_lr,
                    global_drop_prob=args.global_drop_prob,
                    seed=SEED + 910 + fold_idx,
                    sample_weights=w55_split.posneg_weights,
                    init_state_dict=teacher_sd_w55,
                    train_slots=sl_pn_t,
                )
                out_logits["v22_posneg_wrm"] = predict_logits(
                    net_posneg_wrm, union_tok, union_mask, emb_u_s, slots=ev_slots_t
                )

            if capture_fold_ckpt:
                nat_tr_slots_v22 = torch.tensor(slot_of_global[nat_tr_global_c], device=split_device, dtype=torch.long)
                s_nat_tr_scr = predict_logits(net_v22_scr, union_tok, union_mask, emb_u_s, slots=nat_tr_slots_v22)
                s_nat_tr_wrm = predict_logits(net_v22_wrm, union_tok, union_mask, emb_u_s, slots=nat_tr_slots_v22)
                fold_meta_out = {
                    "preprocessor_state_dict": {k: v.detach().cpu().clone() for k, v in prep.state_dict().items()},
                    "v21_detector_state_dict": {k: v.detach().cpu().clone() for k, v in net_fused.state_dict().items()},
                    "v22_scr_detector_state_dict": {k: v.detach().cpu().clone() for k, v in net_v22_scr.state_dict().items()},
                    "v22_wrm_detector_state_dict": {k: v.detach().cpu().clone() for k, v in net_v22_wrm.state_dict().items()},
                    "v22_scr_train_thresholds": _quantiles_from_nat_logits(s_nat_tr_scr),
                    "v22_wrm_train_thresholds": _quantiles_from_nat_logits(s_nat_tr_wrm),
                    "w55_thr_oob_q99": float(w55_split.thr_oob_q99),
                    "w55_thr_oob_q50": float(w55_split.thr_oob_q50),
                    "w55_n_mined_syn": int(w55_split.n_mined_syn_canon),
                    "w55_per_cell_mined": dict(w55_split.per_cell_mined),
                    "w55_n_mined_aux_nat": int(w55_split.n_mined_aux_nat_canon),
                    "w55_per_stratum_mined_nat": (
                        dict(w55_split.per_stratum_mined_nat) if w55_split.per_stratum_mined_nat is not None else None
                    ),
                }
                if net_posneg_scr is not None and net_posneg_wrm is not None:
                    s_nat_tr_pn_scr = predict_logits(net_posneg_scr, union_tok, union_mask, emb_u_s, slots=nat_tr_slots_v22)
                    s_nat_tr_pn_wrm = predict_logits(net_posneg_wrm, union_tok, union_mask, emb_u_s, slots=nat_tr_slots_v22)
                    fold_meta_out["v22_posneg_scr_detector_state_dict"] = {
                        k: v.detach().cpu().clone() for k, v in net_posneg_scr.state_dict().items()
                    }
                    fold_meta_out["v22_posneg_wrm_detector_state_dict"] = {
                        k: v.detach().cpu().clone() for k, v in net_posneg_wrm.state_dict().items()
                    }
                    fold_meta_out["v22_posneg_scr_train_thresholds"] = _quantiles_from_nat_logits(s_nat_tr_pn_scr)
                    fold_meta_out["v22_posneg_wrm_train_thresholds"] = _quantiles_from_nat_logits(s_nat_tr_pn_wrm)
                aux_msg = (
                    f" + {w55_split.n_mined_aux_nat_canon}/{w55_split.n_avail_aux_nat_canon} aux hard nat "
                    f"(band=[{w55_split.thr_oob_q85:+.2f},{w55_split.thr_oob_q995:+.2f}])"
                    if w55_split.n_avail_aux_nat_canon > 0
                    else ""
                )
                print(
                    f"  [Wave5.5 Fold {fold_idx}] Mined {w55_split.n_mined_syn_canon}/{w55_split.n_avail_w55_canon} "
                    f"fresh hard syn{aux_msg} (thr_oob_q99={w55_split.thr_oob_q99:+.3f}, q50={w55_split.thr_oob_q50:+.3f}) "
                    f"in {time.time() - t_w55:.1f}s"
                )
            del net_v22_scr, net_v22_wrm, net_posneg_scr, net_posneg_wrm

        if need_pool:
            assert all_syn_tr_global is not None
            nat_tr_global_c = nat_global_idx[nat_tr_local]
            syn_slots_t = torch.tensor(slot_of_global[all_syn_tr_global], device=split_device, dtype=torch.long)
            nat_slots_t = torch.tensor(slot_of_global[nat_tr_global_c], device=split_device, dtype=torch.long)
            s_syn_tr_all = predict_logits(
                net_fused, union_tok, union_mask, emb_u_s, slots=syn_slots_t
            )
            s_nat_tr_all = predict_logits(
                net_fused, union_tok, union_mask, emb_u_s, slots=nat_slots_t
            )
            pools = mine_fold_hard_pools(
                all_syn_tr_global=all_syn_tr_global,
                s_syn_all=s_syn_tr_all,
                nat_tr_global=nat_tr_global_c,
                s_nat_all=s_nat_tr_all,
                syn_margin=args.hard_mine_margin,
            )

            if capture_fold_ckpt:
                if fold_meta_out is None:
                    fold_meta_out = {
                        "preprocessor_state_dict": {k: v.detach().cpu().clone() for k, v in prep.state_dict().items()},
                    }
                fold_meta_out.update(
                    {
                        "detector_state_dict": {k: v.detach().cpu().clone() for k, v in net_fused.state_dict().items()},
                        "train_thresholds": dict(pools.train_thresholds),
                        "n_hard_syn_pool": int(len(pools.hard_syn_global)),
                        "n_evader_syn_pool": int(pools.n_evader_syn),
                        "n_hard_nat_pool": int(len(pools.hard_nat_global)),
                    }
                )

            if run_hard_mining:
                assert anchor_syn_global is not None
                t_hm = time.time()
                teacher_sd = {k: v.detach().clone() for k, v in net_fused.state_dict().items()}
                hm_specs = (
                    ("hm_scr_hard100", 0.0, None, args.epochs, 1.5e-3, SEED + 101 + fold_idx),
                    ("hm_scr_mix30_70", 0.30, None, args.epochs, 1.5e-3, SEED + 201 + fold_idx),
                    ("hm_wrm_hard100", 0.0, teacher_sd, args.warm_epochs, args.warm_lr, SEED + 301 + fold_idx),
                    ("hm_wrm_mix30_70", 0.30, teacher_sd, args.warm_epochs, args.warm_lr, SEED + 401 + fold_idx),
                )
                for hm_name, a_frac, init_sd, hm_ep, hm_lr, hm_seed in hm_specs:
                    net_hm = train_pertoken_mined_detector(
                        union_tok=union_tok,
                        union_mask=union_mask,
                        union_glob=emb_u_s,
                        slot_of_global=slot_of_global,
                        anchor_syn_global=anchor_syn_global,
                        anchor_nat_global=nat_tr_global_c,
                        pools=pools,
                        crop_view_of=raw_cache.crop_view_of,
                        anchor_frac=a_frac,
                        n_pos_budget=len(anchor_syn_global),
                        n_neg_budget=len(nat_tr_global_c),
                        init_state_dict=init_sd,
                        epochs=hm_ep,
                        batch_size=args.train_batch_size,
                        lr=hm_lr,
                        global_drop_prob=args.global_drop_prob,
                        seed=hm_seed,
                    )
                    out_logits[hm_name] = predict_logits(net_hm, union_tok, union_mask, emb_u_s, slots=ev_slots_t)
                    del net_hm
                print(
                    f"  [HardMine Fold {fold_idx}] Mined {len(pools.hard_syn_global)}/{len(all_syn_tr_global)} hard syn "
                    f"(evaders<=q99: {pools.n_evader_syn}, thr_tr_q99={pools.train_thresholds['train_nat_q99']:+.3f}) & "
                    f"{len(pools.hard_nat_global)}/{len(nat_tr_global_c)} hard nat in {time.time() - t_hm:.1f}s"
                )

        del union_tok, union_mask, emb_u, emb_u_s, net_fused
        return out_logits, fold_meta_out

    # -------------------------------------------------------------------------
    # 1. 15-Architecture Leave-One-Architecture-Out (LOAO)
    # -------------------------------------------------------------------------
    loao_arch_res: Dict[str, Dict[str, Tuple[float, float]]] = {}
    loao_cell_res: Dict[str, Dict[str, Tuple[float, float]]] = {}

    if not args.skip_loao:
        n_avail_gpus = torch.cuda.device_count() if str(device).startswith("cuda") and torch.cuda.is_available() else 0
        if args.loao_gpus > 0 and n_avail_gpus > 0:
            loao_devs = [f"cuda:{i}" for i in range(min(args.loao_gpus, n_avail_gpus))]
        elif args.loao_gpus == 0 and device == "cuda" and n_avail_gpus > 1:
            loao_devs = [f"cuda:{i}" for i in range(n_avail_gpus)]
        else:
            loao_devs = [device]

        if not is_loao_worker:
            print(
                f"\n[Eval 1/2] Running Leak-Free 15-Architecture LOAO "
                f"({len(arches)} archs x {N_FOLDS} folds, workers={len(loao_devs)} on {loao_devs})..."
            )
        dev_queue: queue.Queue[str] = queue.Queue()
        for d_s in loao_devs:
            dev_queue.put(d_s)

        def _eval_held_arch(
            a_i: int, held_arch: str, dev_label_override: Optional[str] = None
        ) -> Tuple[str, Dict[str, Dict[str, Tuple[float, float]]], Dict[str, Tuple[float, float]], str]:
            w_dev = dev_queue.get()
            disp_dev = dev_label_override or w_dev
            try:
                t_a = time.time()
                train_cells = [n for n in clean_names if cells[n].spec.arch != held_arch]
                test_cells = [n for n in clean_names if cells[n].spec.arch == held_arch]
                syn_tr_folds = per_cell_folds(cells, train_cells, n_folds=N_FOLDS)
                syn_te_folds = per_cell_folds(cells, test_cells, n_folds=N_FOLDS)

                w55_loao_elig: Optional[Dict[str, Tuple[np.ndarray, int]]] = None
                aux_nat_loao_elig: Optional[Dict[str, Tuple[np.ndarray, int]]] = None
                if w55_pools:
                    w55_loao_elig = {
                        cname: (
                            w55_mine_offsets[cname],
                            max(1, int(round(w55_pools[cname].mined_cap_full * (N_FOLDS - 1) / float(N_FOLDS)))),
                        )
                        for cname in w55_cell_names
                        if w55_pools[cname].arch != held_arch
                    }
                    if aux_nat_pools:
                        aux_nat_loao_elig = {
                            st_n: (
                                aux_nat_offsets[st_n],
                                max(1, int(round(aux_nat_pools[st_n].mined_cap_full * (N_FOLDS - 1) / float(N_FOLDS)))),
                            )
                            for st_n in aux_nat_strata_names
                        }

                cell_acc = {n: {m: [] for m in loao_modes} for n in test_cells}

                for fi, (nat_tr, nat_te) in enumerate(nat_folds):
                    rng_b = np.random.RandomState(SEED + 100 * fi)
                    tr_sub = {n: syn_tr_folds[n][fi][0] for n in train_cells}
                    syn_tr_global = sample_weighted_cell_indices(
                        train_cells,
                        cells,
                        cell_global_offsets,
                        args.syn_train_target,
                        rng_b,
                        subset_indices=tr_sub,
                        sampling_mode=args.sampling_mode,
                        n_folds=N_FOLDS,
                    )
                    tr_global = np.concatenate([syn_tr_global, nat_global_idx[nat_tr]])
                    y_tr = np.r_[np.ones(len(syn_tr_global)), np.zeros(len(nat_tr))]

                    cell_te_globals = {n: cell_global_offsets[n][syn_te_folds[n][fi][1]] for n in test_cells}
                    all_eval_global = np.concatenate([cell_te_globals[n] for n in test_cells] + [nat_global_idx[nat_te]])
                    loao_forbid = set(all_eval_global.tolist())
                    if raw_cache.crop_view_of is not None:
                        ev_crops = raw_cache.crop_view_of[all_eval_global]
                        loao_forbid.update(int(x) for x in ev_crops[ev_crops >= 0])

                    fold_logits, _ = fit_and_eval_split(
                        nat_tr,
                        tr_global,
                        y_tr,
                        all_eval_global,
                        anchor_syn_global=syn_tr_global,
                        w55_elig_by_cell=w55_loao_elig,
                        aux_nat_elig_by_stratum=aux_nat_loao_elig,
                        forbidden_test_views=loao_forbid,
                        fold_idx=100 * a_i + fi,
                        split_device=w_dev,
                    )
                    n_syn_eval_total = sum(len(cell_te_globals[n]) for n in test_cells)

                    for m in loao_modes:
                        rng_eval = np.random.RandomState(SEED + 1000 * fi + 17)
                        lg_all = fold_logits[m]
                        lg_nat = lg_all[n_syn_eval_total:]
                        cur = 0
                        for n in test_cells:
                            k_len = len(cell_te_globals[n])
                            lg_c = lg_all[cur : cur + k_len]
                            cur += k_len
                            n_te_c = rng_eval.choice(len(nat_te), min(k_len, len(nat_te)), replace=False)
                            yc = np.r_[np.ones(k_len), np.zeros(len(n_te_c))]
                            cell_acc[n][m].append(
                                (roc_auc_score(yc, np.r_[lg_c, lg_nat[n_te_c]]), float(np.mean(lg_c >= 0.0)))
                            )

                loc_cell_res = {
                    n: {
                        m: (float(np.mean([v[0] for v in vs])), float(np.mean([v[1] for v in vs])))
                        for m, vs in md.items()
                    }
                    for n, md in cell_acc.items()
                }
                loc_arch_res = {
                    m: (
                        float(np.mean([loc_cell_res[n][m][0] for n in test_cells])),
                        float(np.mean([loc_cell_res[n][m][1] for n in test_cells])),
                    )
                    for m in loao_modes
                }
                pn_msg = (
                    f" | pn_scr={loc_arch_res['v22_posneg_scr'][0]:.3f}"
                    f" | pn_wrm={loc_arch_res['v22_posneg_wrm'][0]:.3f}"
                    if posneg_modes
                    else ""
                )
                v22_msg = (
                    f" | v22_scr={loc_arch_res['v22_mined_scr'][0]:.3f}"
                    f" | v22_wrm={loc_arch_res['v22_mined_wrm'][0]:.3f}{pn_msg}"
                    if v22_modes
                    else ""
                )
                msg = (
                    f"  [{a_i+1:02d}/{len(arches)} {disp_dev}] Held-out {held_arch:<12} ({time.time()-t_a:.1f}s) | "
                    f"trim={loc_arch_res['trim'][0]:.3f} | "
                    f"pertoken_only={loc_arch_res['pertoken_only'][0]:.3f} | "
                    f"pertoken_fused={loc_arch_res['pertoken_fused'][0]:.3f}{v22_msg}"
                )
                print(msg, flush=True)
                return held_arch, loc_cell_res, loc_arch_res, msg
            finally:
                dev_queue.put(w_dev)

        if is_loao_worker:
            target_arch = str(args.loao_worker_arch)
            if target_arch not in arches:
                raise ValueError(f"Unknown --loao-worker-arch {target_arch!r}; available={arches}")
            a_idx = arches.index(target_arch)
            ha_out, c_res_out, a_res_out, msg_out = _eval_held_arch(
                a_idx, target_arch, dev_label_override=getattr(args, "loao_worker_label", None)
            )
            out_p = Path(args.loao_worker_out)
            tmp_p = out_p.with_suffix(".json.tmp")
            tmp_p.write_text(
                json.dumps(
                    {
                        "held_arch": ha_out,
                        "cell_res": c_res_out,
                        "arch_res": a_res_out,
                        "msg": msg_out,
                    }
                ),
                encoding="utf-8",
            )
            os.replace(tmp_p, out_p)
            return

        if len(loao_devs) > 1:
            auto_shm_dir: Optional[Path] = None
            worker_cache_dir = explicit_cache_dir
            if worker_cache_dir is None:
                shm_base = Path("/dev/shm") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir())
                auto_shm_dir = shm_base / f"plm_raw_cache_{os.getpid()}_{cache_sig[:12]}"
                worker_cache_dir = auto_shm_dir
            save_raw_token_cache_dir(worker_cache_dir, cache_sig, raw_cache, embs_trim_all)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            vis_env = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
            phys_slot_queue: queue.Queue[Tuple[str, str]] = queue.Queue()
            for idx_d, d_lbl in enumerate(loao_devs):
                phys_id = vis_env[idx_d] if idx_d < len(vis_env) else str(idx_d)
                phys_slot_queue.put((phys_id, d_lbl))

            def _build_worker_cmd(held_arch: str, dev_lbl: str, out_json: Path) -> List[str]:
                cmd = [
                    sys.executable,
                    "-u",
                    str(Path(__file__).resolve()),
                    "--natural-fasta", str(nat_fasta_path),
                    "--sampling-mode", str(args.sampling_mode),
                    "--syn-train-target", str(args.syn_train_target),
                    "--trim-mode", str(args.trim_mode),
                    "--crop-jitter-prob", str(args.crop_jitter_prob),
                    "--crop-jitter-n-max", str(args.crop_jitter_n_max),
                    "--crop-jitter-c-max", str(args.crop_jitter_c_max),
                    "--global-drop-prob", str(args.global_drop_prob),
                    "--epochs", str(args.epochs),
                    "--warm-epochs", str(args.warm_epochs),
                    "--warm-lr", str(args.warm_lr),
                    "--esm-batch-size", str(args.esm_batch_size),
                    "--train-batch-size", str(args.train_batch_size),
                    "--wave55-holdout-frac", str(args.wave55_holdout_frac),
                    "--wave55-mine-margin", str(args.wave55_mine_margin),
                    "--hard-nat-top-frac", str(args.hard_nat_top_frac),
                    "--hard-nat-weight", str(args.hard_nat_weight),
                    "--aux-nat-cap-per-stratum", str(args.aux_nat_cap_per_stratum),
                    "--posneg-nat-weight", str(args.posneg_nat_weight),
                    "--raw-cache-dir", str(worker_cache_dir),
                    "--loao-worker-arch", held_arch,
                    "--loao-worker-label", dev_lbl,
                    "--loao-worker-out", str(out_json),
                    "--device", "cuda:0",
                    "--loao-gpus", "1",
                ]
                cmd.append("--strip-tags" if do_strip_tags else "--no-strip-tags")
                if wave5_dir is not None:
                    cmd.extend(["--wave5-dir", str(wave5_dir)])
                else:
                    cmd.append("--no-wave5")
                if wave55_dir is not None:
                    cmd.extend(["--wave55-dir", str(wave55_dir)])
                else:
                    cmd.append("--no-wave55")
                if aux_nat_path is not None:
                    cmd.extend(["--aux-natural-fasta", str(aux_nat_path)])
                else:
                    cmd.append("--no-aux-natural")
                return cmd

            with tempfile.TemporaryDirectory(prefix="loao_workers_") as tmp_wdir:
                def _run_arch_proc(a_i: int, held_arch: str) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
                    phys_id, dev_lbl = phys_slot_queue.get()
                    try:
                        out_json = Path(tmp_wdir) / f"loao_{a_i:02d}.json"
                        env_w = dict(os.environ)
                        env_w["CUDA_VISIBLE_DEVICES"] = phys_id
                        res = subprocess.run(
                            _build_worker_cmd(held_arch, dev_lbl, out_json),
                            env=env_w,
                            stdin=subprocess.DEVNULL,
                            check=False,
                        )
                        if res.returncode != 0 or not out_json.is_file():
                            raise RuntimeError(f"LOAO subprocess for {held_arch} on GPU {phys_id} failed (rc={res.returncode})")
                        payload = json.loads(out_json.read_text(encoding="utf-8"))
                        c_res_t = {
                            cn: {m: (float(v[0]), float(v[1])) for m, v in md.items()}
                            for cn, md in payload["cell_res"].items()
                        }
                        a_res_t = {m: (float(v[0]), float(v[1])) for m, v in payload["arch_res"].items()}
                        return str(payload["held_arch"]), c_res_t, a_res_t
                    finally:
                        phys_slot_queue.put((phys_id, dev_lbl))

                try:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=len(loao_devs)) as ex_loao:
                        futs = [ex_loao.submit(_run_arch_proc, a_i, ha) for a_i, ha in enumerate(arches)]
                        for fut in futs:
                            ha, c_res, a_res = fut.result()
                            loao_cell_res.update(c_res)
                            loao_arch_res[ha] = a_res
                finally:
                    if auto_shm_dir is not None:
                        shutil.rmtree(auto_shm_dir, ignore_errors=True)
        else:
            for a_i, ha in enumerate(arches):
                _, c_res, a_res, _ = _eval_held_arch(a_i, ha)
                loao_cell_res.update(c_res)
                loao_arch_res[ha] = a_res

    # -------------------------------------------------------------------------
    # 2. Part B: Honest Operating Point, Subgroup FPR, Construct-Crop & Z-Matched Attribution
    # -------------------------------------------------------------------------
    print(f"\n[Eval 2/2] Running Part B: Honest Operating Point, Subgroup FPR & Z-Matched Audit ({N_FOLDS} folds)...")
    syn_folds = per_cell_folds(cells, clean_names, n_folds=N_FOLDS)
    res_b = {m: defaultdict(list) for m in part_b_modes}
    res_b_cells: Dict[str, Dict[str, Dict[str, List[float]]]] = {
        n: {m: defaultdict(list) for m in part_b_modes} for n in clean_names
    }
    res_w55_cells: Dict[str, Dict[str, Dict[str, List[float]]]] = {
        n: {m: defaultdict(list) for m in part_b_modes} for n in w55_cell_names
    }
    w55_mine_teacher_sum: Dict[str, np.ndarray] = {
        cname: np.zeros(len(w55_mine_offsets[cname]), dtype=np.float64) for cname in w55_cell_names
    }
    w55_eval_teacher_sum: Dict[str, np.ndarray] = {
        cname: np.zeros(len(w55_eval_offsets[cname]), dtype=np.float64) for cname in w55_cell_names
    }
    aux_nat_teacher_sum: Dict[str, np.ndarray] = {
        st_n: np.zeros(len(aux_nat_offsets[st_n]), dtype=np.float64) for st_n in aux_nat_strata_names
    }
    oof_nat_logits_fused = np.zeros(len(nat.seqs), dtype=np.float32)
    oof_logits_by_mode: Dict[str, np.ndarray] = {
        m: np.full(n_locked_benchmark_seqs, np.nan, dtype=np.float32) for m in part_b_modes
    }
    oof_fold_idx = np.full(n_locked_benchmark_seqs, -1, dtype=np.int32)
    oof_fold_thr_pool = np.full(n_locked_benchmark_seqs, np.nan, dtype=np.float32)
    oof_fold_thr_by_mode: Dict[str, np.ndarray] = {
        m: np.full(n_locked_benchmark_seqs, np.nan, dtype=np.float32) for m in part_b_modes
    }
    want_fold_ckpts = bool(args.fold_checkpoints_out)
    fold_ckpt_entries: List[Dict[str, Any]] = []

    w55_partb_elig: Optional[Dict[str, Tuple[np.ndarray, int]]] = None
    aux_nat_partb_elig: Optional[Dict[str, Tuple[np.ndarray, int]]] = None
    w55_eval_slices: List[Tuple[str, int, int]] = []
    w55_mine_slices: List[Tuple[str, int, int]] = []
    aux_nat_slices: List[Tuple[str, int, int]] = []
    if w55_pools:
        w55_partb_elig = {
            cname: (
                w55_mine_offsets[cname],
                max(1, int(round(w55_pools[cname].mined_cap_full * (N_FOLDS - 1) / float(N_FOLDS)))),
            )
            for cname in w55_cell_names
        }
        cur_we = 0
        for cname in w55_cell_names:
            k_e = len(w55_eval_offsets[cname])
            if k_e > 0:
                w55_eval_slices.append((cname, cur_we, cur_we + k_e))
                cur_we += k_e
        cur_wm = 0
        for cname in w55_cell_names:
            k_m = len(w55_mine_offsets[cname])
            if k_m > 0:
                w55_mine_slices.append((cname, cur_wm, cur_wm + k_m))
                cur_wm += k_m
        if aux_nat_pools:
            aux_nat_partb_elig = {
                st_n: (
                    aux_nat_offsets[st_n],
                    max(1, int(round(aux_nat_pools[st_n].mined_cap_full * (N_FOLDS - 1) / float(N_FOLDS)))),
                )
                for st_n in aux_nat_strata_names
            }
            cur_an = 0
            for st_n in aux_nat_strata_names:
                k_an = len(aux_nat_offsets[st_n])
                if k_an > 0:
                    aux_nat_slices.append((st_n, cur_an, cur_an + k_an))
                    cur_an += k_an

    for fi, (nat_tr, nat_te) in enumerate(nat_folds):
        rng = np.random.RandomState(SEED + 7 * fi)
        tr_sub = {n: syn_folds[n][fi][0] for n in clean_names}
        all_syn_tr_global = np.concatenate([cell_global_offsets[n][tr_sub[n]] for n in clean_names])
        syn_tr_global = sample_weighted_cell_indices(
            clean_names,
            cells,
            cell_global_offsets,
            args.syn_train_target,
            rng,
            subset_indices=tr_sub,
            sampling_mode=args.sampling_mode,
            n_folds=N_FOLDS,
        )
        tr_global = np.concatenate([syn_tr_global, nat_global_idx[nat_tr]])
        y_tr = np.r_[np.ones(len(syn_tr_global)), np.zeros(len(nat_tr))]
        nat_m_tr = y_tr == 0

        cell_te_globals = []
        cell_slices: List[Tuple[str, int, int, np.ndarray]] = []
        cur_c = 0
        for n in clean_names:
            te_local = syn_folds[n][fi][1]
            g_arr = cell_global_offsets[n][te_local]
            cell_te_globals.append(g_arr)
            cell_slices.append((n, cur_c, cur_c + len(g_arr), te_local))
            cur_c += len(g_arr)
        syn_te_all_global = np.concatenate(cell_te_globals)
        n_syn_eval = len(syn_te_all_global)

        # Test-fold View-2 construct crops for robustness audit
        crop_map = raw_cache.crop_view_of
        if crop_map is not None:
            syn_te_crops = crop_map[syn_te_all_global]
            syn_te_crops = syn_te_crops[syn_te_crops >= 0]
            nat_te_crops = crop_map[nat_global_idx[nat_te]]
            nat_te_crops = nat_te_crops[nat_te_crops >= 0]
            w55_ev_crops = crop_map[w55_all_eval_global] if len(w55_all_eval_global) > 0 else np.empty(0, dtype=np.int64)
            w55_ev_crops = w55_ev_crops[w55_ev_crops >= 0]
        else:
            syn_te_crops = np.empty(0, dtype=np.int64)
            nat_te_crops = np.empty(0, dtype=np.int64)
            w55_ev_crops = np.empty(0, dtype=np.int64)

        forbidden_te_set = set(
            np.concatenate(
                [syn_te_all_global, nat_global_idx[nat_te], syn_te_crops, nat_te_crops, w55_all_eval_global, w55_ev_crops]
            ).tolist()
        )

        # Evaluate on test View 1, canonical train View 1 (for OOS R^2), test View-2 crops, + Wave-5.5 holdout/mine + aux_nat
        eval_and_tr = np.concatenate(
            [
                syn_te_all_global,
                nat_global_idx[nat_te],
                tr_global,
                syn_te_crops,
                nat_te_crops,
                w55_all_eval_global,
                w55_all_mine_global,
                aux_nat_all_global,
            ]
        )
        all_lg, fold_meta = fit_and_eval_split(
            nat_tr,
            tr_global,
            y_tr,
            eval_and_tr,
            all_syn_tr_global=all_syn_tr_global,
            anchor_syn_global=syn_tr_global,
            w55_elig_by_cell=w55_partb_elig,
            aux_nat_elig_by_stratum=aux_nat_partb_elig,
            run_hard_mining=bool(args.ablate_hard_mining),
            capture_fold_ckpt=want_fold_ckpts,
            forbidden_test_views=forbidden_te_set,
            fold_idx=fi,
        )

        n_eval_tot = n_syn_eval + len(nat_te)
        n_tr_base = len(tr_global)
        n_syn_crop = len(syn_te_crops)
        n_nat_crop = len(nat_te_crops)
        n_w55_ev = len(w55_all_eval_global)
        n_w55_mn = len(w55_all_mine_global)
        n_aux_nat = len(aux_nat_all_global)
        w55_ev_st = n_eval_tot + n_tr_base + n_syn_crop + n_nat_crop
        w55_mn_st = w55_ev_st + n_w55_ev
        aux_nat_st = w55_mn_st + n_w55_mn

        ev_canon_global = eval_and_tr[:n_eval_tot]
        fused_nat_te = all_lg["pertoken_fused"][n_syn_eval:n_eval_tot]
        oof_nat_logits_fused[nat_te] = fused_nat_te
        oof_fold_idx[ev_canon_global] = fi
        oof_fold_thr_pool[ev_canon_global] = float(np.quantile(fused_nat_te, 0.99))
        for m_name in part_b_modes:
            oof_logits_by_mode[m_name][ev_canon_global] = all_lg[m_name][:n_eval_tot]
            m_nat_te = all_lg[m_name][n_syn_eval:n_eval_tot]
            oof_fold_thr_by_mode[m_name][ev_canon_global] = float(np.quantile(m_nat_te, 0.99))

        if w55_pools:
            fused_w55_ev = all_lg["pertoken_fused"][w55_ev_st : w55_ev_st + n_w55_ev]
            for cname, st_we, en_we in w55_eval_slices:
                w55_eval_teacher_sum[cname] += fused_w55_ev[st_we:en_we] / float(N_FOLDS)
            fused_w55_mn = all_lg["pertoken_fused"][w55_mn_st : w55_mn_st + n_w55_mn]
            for cname, st_wm, en_wm in w55_mine_slices:
                w55_mine_teacher_sum[cname] += fused_w55_mn[st_wm:en_wm] / float(N_FOLDS)
            if aux_nat_pools:
                fused_aux_nat = all_lg["pertoken_fused"][aux_nat_st : aux_nat_st + n_aux_nat]
                for st_n, st_an, en_an in aux_nat_slices:
                    aux_nat_teacher_sum[st_n] += fused_aux_nat[st_an:en_an] / float(N_FOLDS)

        if want_fold_ckpts and fold_meta is not None:
            te_st_f = strata[nat_te]
            entry_d: Dict[str, Any] = {
                "fold": int(fi),
                "nat_train_indices": nat_tr.astype(np.int64),
                "nat_test_indices": nat_te.astype(np.int64),
                "syn_test_local_indices": {n: syn_folds[n][fi][1].astype(np.int64) for n in clean_names},
                "preprocessor_state_dict": fold_meta["preprocessor_state_dict"],
                "detector_state_dict": fold_meta["detector_state_dict"],
                "train_thresholds": fold_meta["train_thresholds"],
                "mining_pool_counts": {
                    "n_hard_syn_pool": fold_meta["n_hard_syn_pool"],
                    "n_evader_syn_pool": fold_meta["n_evader_syn_pool"],
                    "n_hard_nat_pool": fold_meta["n_hard_nat_pool"],
                },
                "oof_test_thresholds_diagnostic_only": {
                    "test_nat_q99_pool": float(np.quantile(fused_nat_te, 0.99)),
                    "test_nat_q99_indist": float(
                        np.quantile(fused_nat_te[te_st_f == "Pre2021_InDist"], 0.99)
                    ),
                },
            }
            if "v22_scr_detector_state_dict" in fold_meta:
                scr_nat_te = all_lg["v22_mined_scr"][n_syn_eval:n_eval_tot]
                wrm_nat_te = all_lg["v22_mined_wrm"][n_syn_eval:n_eval_tot]
                entry_d["v22_scr_detector_state_dict"] = fold_meta["v22_scr_detector_state_dict"]
                entry_d["v22_wrm_detector_state_dict"] = fold_meta["v22_wrm_detector_state_dict"]
                entry_d["v22_scr_train_thresholds"] = fold_meta["v22_scr_train_thresholds"]
                entry_d["v22_wrm_train_thresholds"] = fold_meta["v22_wrm_train_thresholds"]
                entry_d["v22_scr_oof_test_thresholds"] = {
                    "test_nat_q99_pool": float(np.quantile(scr_nat_te, 0.99)),
                    "test_nat_q99_indist": float(
                        np.quantile(scr_nat_te[te_st_f == "Pre2021_InDist"], 0.99)
                    ),
                }
                entry_d["v22_wrm_oof_test_thresholds"] = {
                    "test_nat_q99_pool": float(np.quantile(wrm_nat_te, 0.99)),
                    "test_nat_q99_indist": float(
                        np.quantile(wrm_nat_te[te_st_f == "Pre2021_InDist"], 0.99)
                    ),
                }
                if "v22_posneg_scr_detector_state_dict" in fold_meta:
                    pn_scr_nat_te = all_lg["v22_posneg_scr"][n_syn_eval:n_eval_tot]
                    pn_wrm_nat_te = all_lg["v22_posneg_wrm"][n_syn_eval:n_eval_tot]
                    entry_d["v22_posneg_scr_detector_state_dict"] = fold_meta["v22_posneg_scr_detector_state_dict"]
                    entry_d["v22_posneg_wrm_detector_state_dict"] = fold_meta["v22_posneg_wrm_detector_state_dict"]
                    entry_d["v22_posneg_scr_train_thresholds"] = fold_meta["v22_posneg_scr_train_thresholds"]
                    entry_d["v22_posneg_wrm_train_thresholds"] = fold_meta["v22_posneg_wrm_train_thresholds"]
                    entry_d["v22_posneg_scr_oof_test_thresholds"] = {
                        "test_nat_q99_pool": float(np.quantile(pn_scr_nat_te, 0.99)),
                        "test_nat_q99_indist": float(
                            np.quantile(pn_scr_nat_te[te_st_f == "Pre2021_InDist"], 0.99)
                        ),
                    }
                    entry_d["v22_posneg_wrm_oof_test_thresholds"] = {
                        "test_nat_q99_pool": float(np.quantile(pn_wrm_nat_te, 0.99)),
                        "test_nat_q99_indist": float(
                            np.quantile(pn_wrm_nat_te[te_st_f == "Pre2021_InDist"], 0.99)
                        ),
                    }
                entry_d["w55_mining"] = {
                    "thr_oob_q99": fold_meta["w55_thr_oob_q99"],
                    "thr_oob_q50": fold_meta["w55_thr_oob_q50"],
                    "n_mined_syn": fold_meta["w55_n_mined_syn"],
                    "per_cell_mined": fold_meta["w55_per_cell_mined"],
                    "n_mined_aux_nat": fold_meta.get("w55_n_mined_aux_nat", 0),
                    "per_stratum_mined_nat": fold_meta.get("w55_per_stratum_mined_nat"),
                }
            fold_ckpt_entries.append(entry_d)

        z_sc = StandardScaler().fit(Z_trim_all[tr_global])
        Z_tr_s = z_sc.transform(Z_trim_all[tr_global])
        Z_ev_s = z_sc.transform(Z_trim_all[eval_and_tr[:n_eval_tot]])
        Z_nat_te_s = Z_ev_s[n_syn_eval:]
        Z_syn_te_s = Z_ev_s[:n_syn_eval]

        # 1-to-1 nearest-neighbor Z-matched evaluation indices
        matched_syn = np.argmin(cdist(Z_nat_te_s, Z_syn_te_s), axis=1)
        y_matched = np.r_[np.ones(len(nat_te)), np.zeros(len(nat_te))]

        # Subgroup masks on test naturals: top-10% AA Mahalanobis outliers & top-10% E+K+A helical naturals
        Z_aa_tr = Z_trim_all[nat_global_idx[nat_tr], :20]
        Z_aa_te = Z_trim_all[nat_global_idx[nat_te], :20]
        mu_aa_z = Z_aa_tr.mean(axis=0)
        inv_cov_aa = np.linalg.pinv(np.cov(Z_aa_tr, rowvar=False) + 1e-3 * np.eye(20))
        d2_aa_te = np.sum(((Z_aa_te - mu_aa_z) @ inv_cov_aa) * (Z_aa_te - mu_aa_z), axis=1)
        hi_mahal_mask = d2_aa_te >= np.quantile(d2_aa_te, 0.90)
        eka_te = Z_aa_te[:, 0] + Z_aa_te[:, 3] + Z_aa_te[:, 8]  # A + E + K
        hi_eka_mask = eka_te >= np.quantile(eka_te, 0.90)

        te_strata = strata[nat_te]

        for m in part_b_modes:
            lg_ev = all_lg[m][:n_eval_tot]
            lg_tr = all_lg[m][n_eval_tot : n_eval_tot + n_tr_base]
            lg_syn_crop = all_lg[m][n_eval_tot + n_tr_base : n_eval_tot + n_tr_base + n_syn_crop]
            lg_nat_crop = all_lg[m][n_eval_tot + n_tr_base + n_syn_crop : w55_ev_st]
            lg_w55_ev = all_lg[m][w55_ev_st : w55_ev_st + n_w55_ev] if n_w55_ev > 0 else np.empty(0, dtype=np.float32)

            syn_s = lg_ev[:n_syn_eval]
            nat_s = lg_ev[n_syn_eval:]
            strat_s = {st: nat_s[te_strata == st] for st in np.unique(te_strata)}

            thr_indist = float(np.quantile(strat_s["Pre2021_InDist"], 0.99))
            thr_post = float(np.quantile(strat_s["Post2021_Temporal"], 0.99))
            thr_dark = float(np.quantile(strat_s["DarkMatter_Metagenomic"], 0.99))
            thr_dom = (
                float(np.quantile(strat_s["Excised_Domains"], 0.99))
                if "Excised_Domains" in strat_s and len(strat_s["Excised_Domains"]) > 0
                else float("nan")
            )
            thr_pool = float(np.quantile(nat_s, 0.99))
            nat_9k_mask = np.isin(te_strata, ["Pre2021_InDist", "Post2021_Temporal", "DarkMatter_Metagenomic"])
            thr_pool9k = float(np.quantile(nat_s[nat_9k_mask], 0.99)) if np.any(nat_9k_mask) else thr_pool

            res_b[m]["tpr_1pct_indist"].append(float(np.mean(syn_s > thr_indist)))
            res_b[m]["tpr_1pct_post"].append(float(np.mean(syn_s > thr_post)))
            res_b[m]["tpr_1pct_dark"].append(float(np.mean(syn_s > thr_dark)))
            res_b[m]["tpr_1pct_domains"].append(
                float(np.mean(syn_s > thr_dom)) if not np.isnan(thr_dom) else float("nan")
            )
            res_b[m]["tpr_1pct_pool"].append(float(np.mean(syn_s > thr_pool)))
            res_b[m]["tpr_1pct_pool9k"].append(float(np.mean(syn_s > thr_pool9k)))

            res_b[m]["fpr_dark_at_indist1"].append(float(np.mean(strat_s["DarkMatter_Metagenomic"] > thr_indist)))
            res_b[m]["fpr_post_at_indist1"].append(float(np.mean(strat_s["Post2021_Temporal"] > thr_indist)))
            res_b[m]["fpr_domains_at_indist1"].append(
                float(np.mean(strat_s["Excised_Domains"] > thr_indist))
                if "Excised_Domains" in strat_s and len(strat_s["Excised_Domains"]) > 0
                else float("nan")
            )
            res_b[m]["fpr_domains_at_pool1"].append(
                float(np.mean(strat_s["Excised_Domains"] > thr_pool))
                if "Excised_Domains" in strat_s and len(strat_s["Excised_Domains"]) > 0
                else float("nan")
            )
            res_b[m]["fpr_himahal_at_pool1"].append(float(np.mean(nat_s[hi_mahal_mask] > thr_pool)))
            res_b[m]["fpr_eka_at_pool1"].append(float(np.mean(nat_s[hi_eka_mask] > thr_pool)))
            res_b[m]["crop_nat_fpr_pool1"].append(
                float(np.mean(lg_nat_crop > thr_pool)) if len(lg_nat_crop) > 0 else float("nan")
            )
            res_b[m]["crop_syn_tpr_pool1"].append(
                float(np.mean(lg_syn_crop > thr_pool)) if len(lg_syn_crop) > 0 else float("nan")
            )

            n_bal = rng.choice(len(nat_s), min(len(syn_s), len(nat_s)), replace=False)
            y_bal = np.r_[np.ones(len(syn_s)), np.zeros(len(n_bal))]
            res_b[m]["auroc"].append(float(roc_auc_score(y_bal, np.r_[syn_s, nat_s[n_bal]])))

            # Cell-balanced Part B metrics (equal 1/len(clean_names) weight per cell)
            c_auroc, c_pool, c_indist, c_post, c_dark, c_dom = [], [], [], [], [], []
            v1_parts = []
            for cname, st_c, en_c, te_local in cell_slices:
                lg_c = syn_s[st_c:en_c]
                t_pool_c = float(np.mean(lg_c > thr_pool))
                t_ind_c = float(np.mean(lg_c > thr_indist))
                t_post_c = float(np.mean(lg_c > thr_post))
                t_dark_c = float(np.mean(lg_c > thr_dark))
                t_dom_c = float(np.mean(lg_c > thr_dom)) if not np.isnan(thr_dom) else float("nan")
                auc_c = float(roc_auc_score(np.r_[np.ones(len(lg_c)), np.zeros(len(nat_s))], np.r_[lg_c, nat_s]))
                c_auroc.append(auc_c)
                c_pool.append(t_pool_c)
                c_indist.append(t_ind_c)
                c_post.append(t_post_c)
                c_dark.append(t_dark_c)
                c_dom.append(t_dom_c)
                res_b_cells[cname][m]["tpr_1pct_pool"].append(t_pool_c)
                res_b_cells[cname][m]["auroc"].append(auc_c)
                v1_cnt = cells[cname].v1_count
                if v1_cnt > 0:
                    v1_mask = te_local < v1_cnt
                    if np.any(v1_mask):
                        v1_parts.append(lg_c[v1_mask])

            res_b[m]["cell_bal_auroc"].append(float(np.mean(c_auroc)))
            res_b[m]["cell_bal_tpr_1pct_pool"].append(float(np.mean(c_pool)))
            res_b[m]["cell_bal_tpr_1pct_indist"].append(float(np.mean(c_indist)))
            res_b[m]["cell_bal_tpr_1pct_post"].append(float(np.mean(c_post)))
            res_b[m]["cell_bal_tpr_1pct_dark"].append(float(np.mean(c_dark)))
            res_b[m]["cell_bal_tpr_1pct_domains"].append(
                float(np.nanmean(c_dom)) if np.any(~np.isnan(c_dom)) else float("nan")
            )

            # Locked v1-27-cell apples-to-apples slice
            if v1_parts:
                syn_v1_s = np.concatenate(v1_parts)
                n_bal_v1 = rng.choice(len(nat_s), min(len(syn_v1_s), len(nat_s)), replace=False)
                y_bal_v1 = np.r_[np.ones(len(syn_v1_s)), np.zeros(len(n_bal_v1))]
                res_b[m]["v1_27_auroc"].append(float(roc_auc_score(y_bal_v1, np.r_[syn_v1_s, nat_s[n_bal_v1]])))
                res_b[m]["v1_27_tpr_1pct_pool"].append(float(np.mean(syn_v1_s > thr_pool)))
                res_b[m]["v1_27_tpr_1pct_pool9k"].append(float(np.mean(syn_v1_s > thr_pool9k)))
                res_b[m]["v1_27_tpr_1pct_indist"].append(float(np.mean(syn_v1_s > thr_indist)))
            else:
                res_b[m]["v1_27_auroc"].append(float("nan"))
                res_b[m]["v1_27_tpr_1pct_pool"].append(float("nan"))
                res_b[m]["v1_27_tpr_1pct_pool9k"].append(float("nan"))
                res_b[m]["v1_27_tpr_1pct_indist"].append(float("nan"))

            # Z-matched evaluation (scientific proof of non-composition signal)
            res_b[m]["z_matched_auroc"].append(float(roc_auc_score(y_matched, np.r_[syn_s[matched_syn], nat_s])))
            res_b[m]["z_matched_tpr1"].append(float(np.mean(syn_s[matched_syn] > thr_pool)))

            # Strictly OUT-OF-SAMPLE R^2(Z -> s | Natural): fit Ridge on train naturals, evaluate on test naturals
            reg_oos_nat = Ridge(alpha=10.0).fit(Z_tr_s[nat_m_tr], lg_tr[nat_m_tr])
            res_b[m]["oos_r2_nat"].append(float(r2_score(nat_s, reg_oos_nat.predict(Z_nat_te_s))))

            # Strictly Held-Out Wave 5.5 Hard-Evader Stress-Test (15% unseen disjoint <25%-ID holdout)
            if len(lg_w55_ev) > 0 and w55_eval_slices:
                res_b[m]["w55_tpr_1pct_pool"].append(float(np.mean(lg_w55_ev > thr_pool)))
                res_b[m]["w55_tpr_1pct_pool9k"].append(float(np.mean(lg_w55_ev > thr_pool9k)))
                res_b[m]["w55_tpr_1pct_indist"].append(float(np.mean(lg_w55_ev > thr_indist)))
                w_c_auc, w_c_pool, w_c_ind = [], [], []
                for cname, st_we, en_we in w55_eval_slices:
                    lg_wc = lg_w55_ev[st_we:en_we]
                    t_wp = float(np.mean(lg_wc > thr_pool))
                    t_wi = float(np.mean(lg_wc > thr_indist))
                    auc_w = float(roc_auc_score(np.r_[np.ones(len(lg_wc)), np.zeros(len(nat_s))], np.r_[lg_wc, nat_s]))
                    w_c_auc.append(auc_w)
                    w_c_pool.append(t_wp)
                    w_c_ind.append(t_wi)
                    res_w55_cells[cname][m]["tpr_1pct_pool"].append(t_wp)
                    res_w55_cells[cname][m]["tpr_1pct_indist"].append(t_wi)
                    res_w55_cells[cname][m]["auroc"].append(auc_w)
                res_b[m]["w55_cell_bal_auroc"].append(float(np.mean(w_c_auc)))
                res_b[m]["w55_cell_bal_tpr_1pct_pool"].append(float(np.mean(w_c_pool)))
                res_b[m]["w55_cell_bal_tpr_1pct_indist"].append(float(np.mean(w_c_ind)))

    # -------------------------------------------------------------------------
    # 3. N-Terminal M-Start Regime & Tag-Injection Invariance Audit
    # -------------------------------------------------------------------------
    print("\n[Audit] Running N-Terminal M-Start Regime & Tag-Injection Invariance Audit...")
    mstart_audit: List[Tuple[str, int, int, float, float]] = []
    for cname in clean_names:
        cd = cells[cname]
        clean_c_seqs = [normalize_construct_seq(s) if do_strip_tags else sanitize_aa_seq(s) for s in cd.seqs]
        y_m = np.array([1 if s.startswith("M") else 0 for s in clean_c_seqs], dtype=np.int64)
        n_pos = int(np.sum(y_m == 1))
        n_neg = int(np.sum(y_m == 0))
        if n_pos >= 15 and n_neg >= 15:
            X_c = embs_trim_all[cell_global_offsets[cname]]
            skf_m = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
            aucs_m = []
            for m_tr, m_te in skf_m.split(X_c, y_m):
                sc_m = StandardScaler().fit(X_c[m_tr])
                clf_m = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs", random_state=SEED)
                clf_m.fit(sc_m.transform(X_c[m_tr]), y_m[m_tr])
                probs_m = clf_m.predict_proba(sc_m.transform(X_c[m_te]))[:, 1]
                aucs_m.append(float(roc_auc_score(y_m[m_te], probs_m)))
            mstart_audit.append((cname, n_pos, n_neg, float(np.mean(aucs_m)), float(np.std(aucs_m))))
    mstart_mean_auroc = float(np.mean([row[3] for row in mstart_audit])) if mstart_audit else float("nan")

    nat_clean_seqs = [normalize_construct_seq(s) if do_strip_tags else sanitize_aa_seq(s) for s in nat.seqs]
    nat_m_mask = np.array([s.startswith("M") for s in nat_clean_seqs], dtype=bool)
    tag_invariance_ok = 0
    tag_invariance_tot = 0
    if do_strip_tags and args.trim_mode == "pre_esm":
        tag_cassettes = (
            ("MGSSHHHHHHSSGLVPRGSH", "LEHHHHHH"),
            ("MHHHHHHSSGVDLGTENLYFQS", "SAWSHPQFEK"),
            ("MKYLLPTAAAGLLLLAAQPAMA", "KLAAALEHHHHHH"),
            ("DYKDHDGDYKDHDIDYKDDDDKGGGGSLEVLFQGP", "LPETGGHHHHHH"),
        )
        rng_ti = np.random.RandomState(SEED + 313)
        sample_pool = [
            all_seqs[i]
            for i in rng_ti.choice(n_locked_benchmark_seqs, size=min(400, n_locked_benchmark_seqs), replace=False)
        ]
        for s_raw in sample_pool:
            base_prep = prepare_esm_input(s_raw, trim_mode=args.trim_mode, strip_tags=True)
            for n_cas, c_cas in tag_cassettes:
                tag_invariance_tot += 1
                if prepare_esm_input(n_cas + s_raw + c_cas + "*", trim_mode=args.trim_mode, strip_tags=True) == base_prep:
                    tag_invariance_ok += 1

    # -------------------------------------------------------------------------
    # 4. Train & Save Final Full-Dataset Production Checkpoint(s)
    # -------------------------------------------------------------------------
    def _compute_nat_thresholds(nat_oof_lg: np.ndarray) -> Dict[str, float]:
        th = {
            "logit_1pct_fpr": float(np.quantile(nat_oof_lg, 0.99)),
            "logit_0p5pct_fpr": float(np.quantile(nat_oof_lg, 0.995)),
            "logit_1pct_fpr_indist": float(np.quantile(nat_oof_lg[strata == "Pre2021_InDist"], 0.99)),
            "logit_1pct_fpr_darkmatter": float(np.quantile(nat_oof_lg[strata == "DarkMatter_Metagenomic"], 0.99)),
        }
        if has_excised_domains:
            oof_9k_m = np.isin(strata, ["Pre2021_InDist", "Post2021_Temporal", "DarkMatter_Metagenomic"])
            th["logit_1pct_fpr_pool9k"] = float(np.quantile(nat_oof_lg[oof_9k_m], 0.99))
            th["logit_1pct_fpr_domains"] = float(np.quantile(nat_oof_lg[strata == "Excised_Domains"], 0.99))
        return th

    rng_final = np.random.RandomState(SEED + 999)
    syn_full_global = sample_weighted_cell_indices(
        clean_names,
        cells,
        cell_global_offsets,
        args.syn_train_target,
        rng_final,
        subset_indices=None,
        sampling_mode=args.sampling_mode,
        n_folds=N_FOLDS,
    )
    n_trained_syn_seqs = len(syn_full_global)
    print(
        f"\n[Train Final] Fitting `pertoken_fused` teacher on full {len(nat.seqs)} naturals "
        f"+ {args.sampling_mode} synthetics (n_syn={n_trained_syn_seqs}/{n_total_syn_seqs}, "
        f"trim_mode={args.trim_mode}, crop_jitter_prob={args.crop_jitter_prob})..."
    )
    full_tr_base = np.concatenate([syn_full_global, nat_global_idx])
    full_y_base = np.r_[np.ones(len(syn_full_global)), np.zeros(len(nat_global_idx))]
    full_tr_global, full_y_tr = augment_with_crop_views(full_tr_base, full_y_base, raw_cache.crop_view_of)

    if w55_pools:
        extra_mine_canon = (
            np.concatenate([w55_all_mine_global, aux_nat_all_global])
            if len(aux_nat_all_global) > 0
            else w55_all_mine_global
        )
        w55_mine_views, _ = augment_with_crop_views(
            extra_mine_canon, np.ones(len(extra_mine_canon), dtype=np.float32), raw_cache.crop_view_of
        )
        present_f = set(full_tr_global.tolist())
        extra_f_views = np.array([int(v) for v in w55_mine_views if int(v) not in present_f], dtype=np.int64)
        final_union_idx = np.concatenate([full_tr_global, extra_f_views]) if len(extra_f_views) > 0 else full_tr_global
    else:
        final_union_idx = full_tr_global

    prep_final, final_union_tok, final_union_mask = fit_fold_preprocessor_and_build_tensors(
        raw_cache,
        nat_train_indices=nat_global_idx,
        embs_trim_all=embs_trim_all,
        train_all_indices=full_tr_global,
        target_indices=final_union_idx,
        device=device,
        seed=SEED,
    )
    n_full_tr = len(full_tr_global)
    full_tr_slots_t = torch.arange(n_full_tr, device=device, dtype=torch.long)
    emb_union_final_s = (
        torch.tensor(embs_trim_all[final_union_idx], device=device, dtype=torch.float32) - prep_final.emb_mean
    ) / prep_final.emb_std

    net_final = train_pertoken_detector(
        final_union_tok,
        final_union_mask,
        emb_union_final_s,
        full_y_tr,
        epochs=args.epochs,
        batch_size=args.train_batch_size,
        global_drop_prob=args.global_drop_prob,
        seed=SEED,
        train_slots=full_tr_slots_t,
    )

    thresholds_v21 = _compute_nat_thresholds(oof_nat_logits_fused)
    prod_mode_name = "pertoken_fused"
    prod_oof_nat_logits = oof_nat_logits_fused
    thresholds = thresholds_v21
    prod_net_to_save = net_final
    w55_prod_split: Optional[Wave55MinedSplit] = None
    n_trained_nat_seqs = len(nat.seqs)

    ckpt_out = Path(args.checkpoint_out)
    if w55_pools:
        slot_of_global_final = np.full(len(embs_trim_all), -1, dtype=np.int64)
        slot_of_global_final[final_union_idx[::-1]] = np.arange(len(final_union_idx) - 1, -1, -1, dtype=np.int64)
        w55_full_elig = {
            cname: (w55_mine_offsets[cname], w55_pools[cname].mined_cap_full) for cname in w55_cell_names
        }
        w55_precomp_oob = {
            cname: w55_mine_teacher_sum[cname].astype(np.float32) for cname in w55_cell_names
        }
        aux_nat_full_elig: Optional[Dict[str, Tuple[np.ndarray, int]]] = None
        aux_nat_precomp_oob: Optional[Dict[str, np.ndarray]] = None
        if aux_nat_pools:
            aux_nat_full_elig = {
                st_n: (aux_nat_offsets[st_n], aux_nat_pools[st_n].mined_cap_full) for st_n in aux_nat_strata_names
            }
            aux_nat_precomp_oob = {
                st_n: aux_nat_teacher_sum[st_n].astype(np.float32) for st_n in aux_nat_strata_names
            }
        w55_prod_split = mine_wave55_and_build_v22_split(
            union_tok=final_union_tok,
            union_mask=final_union_mask,
            union_glob=emb_union_final_s,
            slot_of_global=slot_of_global_final,
            nat_tr_global=nat_global_idx,
            anchor_syn_global=syn_full_global,
            net_teacher=net_final,
            w55_elig_by_cell=w55_full_elig,
            crop_view_of=raw_cache.crop_view_of,
            mine_margin=args.wave55_mine_margin,
            oob_epochs=8,
            batch_size=args.train_batch_size,
            global_drop_prob=args.global_drop_prob,
            hard_nat_top_frac=args.hard_nat_top_frac,
            hard_nat_rel_weight=args.hard_nat_weight,
            precomputed_nat_oob=oof_nat_logits_fused,
            precomputed_w55_oob=w55_precomp_oob,
            aux_nat_elig_by_stratum=aux_nat_full_elig,
            precomputed_aux_nat_oob=aux_nat_precomp_oob,
            posneg_rel_weight=args.posneg_nat_weight,
            seed=SEED + 955,
        )
        aux_prod_msg = (
            f" + {w55_prod_split.n_mined_aux_nat_canon}/{w55_prod_split.n_avail_aux_nat_canon} aux hard naturals "
            f"(band=[{w55_prod_split.thr_oob_q85:+.3f},{w55_prod_split.thr_oob_q995:+.3f}])"
            if w55_prod_split.n_avail_aux_nat_canon > 0
            else ""
        )
        print(
            f"[Train Final v2.2] Mined {w55_prod_split.n_mined_syn_canon}/{w55_prod_split.n_avail_w55_canon} "
            f"unique Wave-5.5 evaders{aux_prod_msg} (5-fold OOF thr_q99={w55_prod_split.thr_oob_q99:+.4f}, "
            f"q50={w55_prod_split.thr_oob_q50:+.4f}); fitting Scratch and Warm-Start v2.2 detectors..."
        )
        sl_f_v22 = torch.tensor(w55_prod_split.slots, device=device, dtype=torch.long)
        teacher_final_sd = {k: v.detach().clone() for k, v in net_final.state_dict().items()}

        net_v22_scr_final = train_pertoken_detector(
            final_union_tok,
            final_union_mask,
            emb_union_final_s,
            w55_prod_split.labels,
            epochs=args.epochs,
            batch_size=args.train_batch_size,
            global_drop_prob=args.global_drop_prob,
            seed=SEED + 1610,
            sample_weights=w55_prod_split.weights,
            init_state_dict=None,
            train_slots=sl_f_v22,
        )
        net_v22_wrm_final = train_pertoken_detector(
            final_union_tok,
            final_union_mask,
            emb_union_final_s,
            w55_prod_split.labels,
            epochs=args.warm_epochs,
            batch_size=args.train_batch_size,
            lr=args.warm_lr,
            global_drop_prob=args.global_drop_prob,
            seed=SEED + 1710,
            sample_weights=w55_prod_split.weights,
            init_state_dict=teacher_final_sd,
            train_slots=sl_f_v22,
        )

        oof_nat_v22_scr = oof_logits_by_mode["v22_mined_scr"][nat_global_idx]
        oof_nat_v22_wrm = oof_logits_by_mode["v22_mined_wrm"][nat_global_idx]
        thr_v22_scr = _compute_nat_thresholds(oof_nat_v22_scr)
        thr_v22_wrm = _compute_nat_thresholds(oof_nat_v22_wrm)

        base_meta_v22 = {
            "n_clean_cells": len(clean_names),
            "n_naturals": len(nat.seqs),
            "natural_strata_counts": {k: int(len(v)) for k, v in nat.stratum_indices.items()},
            "sampling_mode": args.sampling_mode,
            "n_total_syn_seqs": n_total_syn_seqs,
            "n_anchor_syn_seqs": n_trained_syn_seqs,
            "n_wave55_mined_syn_seqs": w55_prod_split.n_mined_syn_canon,
            "n_trained_syn_seqs": n_trained_syn_seqs + w55_prod_split.n_mined_syn_canon,
            "wave5_dir": str(wave5_dir) if wave5_dir is not None else None,
            "wave55_dir": str(wave55_dir) if wave55_dir is not None else None,
            "aux_natural_fasta": str(aux_nat_path) if aux_nat_path is not None else None,
            "wave55_per_cell_mined": dict(w55_prod_split.per_cell_mined),
            "hard_nat_top_frac": args.hard_nat_top_frac,
            "hard_nat_weight": args.hard_nat_weight,
            "posneg_nat_weight": args.posneg_nat_weight,
            "global_drop_prob": args.global_drop_prob,
            "mstart_bleed_mean_auroc": mstart_mean_auroc,
        }
        scr_ckpt_path = ckpt_out.with_name(f"{ckpt_out.stem}_scr{ckpt_out.suffix}")
        wrm_ckpt_path = ckpt_out.with_name(f"{ckpt_out.stem}_wrm{ckpt_out.suffix}")
        save_detector_checkpoint(
            scr_ckpt_path,
            prep_final,
            net_v22_scr_final,
            thresholds=thr_v22_scr,
            metadata={
                **base_meta_v22,
                "variant": "v22_mined_scr",
                "n_aux_mined_nat_seqs": 0,
                "n_trained_nat_seqs": len(nat.seqs),
                "epochs": args.epochs,
                "bal_auroc_5fold": float(np.mean(res_b["v22_mined_scr"]["auroc"])),
                "cell_bal_auroc_5fold": float(np.mean(res_b["v22_mined_scr"]["cell_bal_auroc"])),
                "cell_bal_tpr_1pct_pool_5fold": float(np.mean(res_b["v22_mined_scr"]["cell_bal_tpr_1pct_pool"])),
                "v1_27_auroc_5fold": float(np.nanmean(res_b["v22_mined_scr"]["v1_27_auroc"])),
                "z_matched_auroc_5fold": float(np.mean(res_b["v22_mined_scr"]["z_matched_auroc"])),
            },
            trim_mode=args.trim_mode,
            rope_buf_n=ROPE_BUF_N,
            rope_buf_c=ROPE_BUF_C,
            crop_jitter_prob=args.crop_jitter_prob,
            natural_fasta=str(nat_fasta_path),
            strip_tags=do_strip_tags,
        )
        # Move prep_final back to device since save_detector_checkpoint moves prep.cpu()
        prep_final = prep_final.to(device)
        save_detector_checkpoint(
            wrm_ckpt_path,
            prep_final,
            net_v22_wrm_final,
            thresholds=thr_v22_wrm,
            metadata={
                **base_meta_v22,
                "variant": "v22_mined_wrm",
                "n_aux_mined_nat_seqs": 0,
                "n_trained_nat_seqs": len(nat.seqs),
                "epochs": args.warm_epochs,
                "warm_lr": args.warm_lr,
                "bal_auroc_5fold": float(np.mean(res_b["v22_mined_wrm"]["auroc"])),
                "cell_bal_auroc_5fold": float(np.mean(res_b["v22_mined_wrm"]["cell_bal_auroc"])),
                "cell_bal_tpr_1pct_pool_5fold": float(np.mean(res_b["v22_mined_wrm"]["cell_bal_tpr_1pct_pool"])),
                "v1_27_auroc_5fold": float(np.nanmean(res_b["v22_mined_wrm"]["v1_27_auroc"])),
                "z_matched_auroc_5fold": float(np.mean(res_b["v22_mined_wrm"]["z_matched_auroc"])),
            },
            trim_mode=args.trim_mode,
            rope_buf_n=ROPE_BUF_N,
            rope_buf_c=ROPE_BUF_C,
            crop_jitter_prob=args.crop_jitter_prob,
            natural_fasta=str(nat_fasta_path),
            strip_tags=do_strip_tags,
        )
        prep_final = prep_final.to(device)

        v22_candidates: List[Tuple[str, np.ndarray, Dict[str, float], PerTokenDetector]] = [
            ("v22_mined_scr", oof_nat_v22_scr, thr_v22_scr, net_v22_scr_final),
            ("v22_mined_wrm", oof_nat_v22_wrm, thr_v22_wrm, net_v22_wrm_final),
        ]

        if (
            w55_prod_split.posneg_slots is not None
            and w55_prod_split.posneg_labels is not None
            and w55_prod_split.posneg_weights is not None
            and posneg_modes
        ):
            sl_f_pn = torch.tensor(w55_prod_split.posneg_slots, device=device, dtype=torch.long)
            net_v22_posneg_scr_final = train_pertoken_detector(
                final_union_tok,
                final_union_mask,
                emb_union_final_s,
                w55_prod_split.posneg_labels,
                epochs=args.epochs,
                batch_size=args.train_batch_size,
                global_drop_prob=args.global_drop_prob,
                seed=SEED + 1810,
                sample_weights=w55_prod_split.posneg_weights,
                init_state_dict=None,
                train_slots=sl_f_pn,
            )
            net_v22_posneg_wrm_final = train_pertoken_detector(
                final_union_tok,
                final_union_mask,
                emb_union_final_s,
                w55_prod_split.posneg_labels,
                epochs=args.warm_epochs,
                batch_size=args.train_batch_size,
                lr=args.warm_lr,
                global_drop_prob=args.global_drop_prob,
                seed=SEED + 1910,
                sample_weights=w55_prod_split.posneg_weights,
                init_state_dict=teacher_final_sd,
                train_slots=sl_f_pn,
            )
            oof_nat_pn_scr = oof_logits_by_mode["v22_posneg_scr"][nat_global_idx]
            oof_nat_pn_wrm = oof_logits_by_mode["v22_posneg_wrm"][nat_global_idx]
            thr_pn_scr = _compute_nat_thresholds(oof_nat_pn_scr)
            thr_pn_wrm = _compute_nat_thresholds(oof_nat_pn_wrm)
            pn_scr_ckpt_path = ckpt_out.with_name(f"{ckpt_out.stem}_posneg_scr{ckpt_out.suffix}")
            pn_wrm_ckpt_path = ckpt_out.with_name(f"{ckpt_out.stem}_posneg_wrm{ckpt_out.suffix}")
            pn_meta_extra = {
                "n_aux_mined_nat_seqs": w55_prod_split.n_mined_aux_nat_canon,
                "n_trained_nat_seqs": len(nat.seqs) + w55_prod_split.n_mined_aux_nat_canon,
                "aux_nat_per_stratum_mined": (
                    dict(w55_prod_split.per_stratum_mined_nat)
                    if w55_prod_split.per_stratum_mined_nat is not None
                    else None
                ),
            }
            save_detector_checkpoint(
                pn_scr_ckpt_path,
                prep_final,
                net_v22_posneg_scr_final,
                thresholds=thr_pn_scr,
                metadata={
                    **base_meta_v22,
                    **pn_meta_extra,
                    "variant": "v22_posneg_scr",
                    "epochs": args.epochs,
                    "bal_auroc_5fold": float(np.mean(res_b["v22_posneg_scr"]["auroc"])),
                    "cell_bal_auroc_5fold": float(np.mean(res_b["v22_posneg_scr"]["cell_bal_auroc"])),
                    "cell_bal_tpr_1pct_pool_5fold": float(np.mean(res_b["v22_posneg_scr"]["cell_bal_tpr_1pct_pool"])),
                    "v1_27_auroc_5fold": float(np.nanmean(res_b["v22_posneg_scr"]["v1_27_auroc"])),
                    "z_matched_auroc_5fold": float(np.mean(res_b["v22_posneg_scr"]["z_matched_auroc"])),
                },
                trim_mode=args.trim_mode,
                rope_buf_n=ROPE_BUF_N,
                rope_buf_c=ROPE_BUF_C,
                crop_jitter_prob=args.crop_jitter_prob,
                natural_fasta=str(nat_fasta_path),
                strip_tags=do_strip_tags,
            )
            prep_final = prep_final.to(device)
            save_detector_checkpoint(
                pn_wrm_ckpt_path,
                prep_final,
                net_v22_posneg_wrm_final,
                thresholds=thr_pn_wrm,
                metadata={
                    **base_meta_v22,
                    **pn_meta_extra,
                    "variant": "v22_posneg_wrm",
                    "epochs": args.warm_epochs,
                    "warm_lr": args.warm_lr,
                    "bal_auroc_5fold": float(np.mean(res_b["v22_posneg_wrm"]["auroc"])),
                    "cell_bal_auroc_5fold": float(np.mean(res_b["v22_posneg_wrm"]["cell_bal_auroc"])),
                    "cell_bal_tpr_1pct_pool_5fold": float(np.mean(res_b["v22_posneg_wrm"]["cell_bal_tpr_1pct_pool"])),
                    "v1_27_auroc_5fold": float(np.nanmean(res_b["v22_posneg_wrm"]["v1_27_auroc"])),
                    "z_matched_auroc_5fold": float(np.mean(res_b["v22_posneg_wrm"]["z_matched_auroc"])),
                },
                trim_mode=args.trim_mode,
                rope_buf_n=ROPE_BUF_N,
                rope_buf_c=ROPE_BUF_C,
                crop_jitter_prob=args.crop_jitter_prob,
                natural_fasta=str(nat_fasta_path),
                strip_tags=do_strip_tags,
            )
            prep_final = prep_final.to(device)
            v22_candidates.extend(
                [
                    ("v22_posneg_scr", oof_nat_pn_scr, thr_pn_scr, net_v22_posneg_scr_final),
                    ("v22_posneg_wrm", oof_nat_pn_wrm, thr_pn_wrm, net_v22_posneg_wrm_final),
                ]
            )

        cb_v21 = float(np.mean(res_b["pertoken_fused"]["cell_bal_tpr_1pct_pool"]))
        scored_cands = []
        cand_summaries = []
        for c_mode, c_oof_nat, c_thr, c_net in v22_candidates:
            c_cb = float(np.mean(res_b[c_mode]["cell_bal_tpr_1pct_pool"]))
            c_dm = float(np.mean(res_b[c_mode]["fpr_dark_at_indist1"]))
            c_ex = float(np.nanmean(res_b[c_mode]["fpr_domains_at_indist1"]))
            c_ok = (c_dm <= 0.025) and (np.isnan(c_ex) or c_ex <= 0.025)
            scored_cands.append(((1 if c_ok else 0, c_cb), c_mode, c_oof_nat, c_thr, c_net, c_cb, c_dm, c_ex))
            cand_summaries.append(f"{c_mode}: CB={c_cb*100:.2f}% (DM={c_dm*100:.2f}%, Ex={c_ex*100:.2f}%)")
        # Prefer DarkMatter & Excised_Domains FPR <= 2.5% when one passes and another exceeds it; break ties by CB TPR@1%Pool
        scored_cands.sort(key=lambda item: item[0], reverse=True)
        _, prod_mode_name, prod_oof_nat_logits, thresholds, prod_net_to_save, sel_cb, _, _ = scored_cands[0]
        n_trained_syn_seqs = n_trained_syn_seqs + w55_prod_split.n_mined_syn_canon
        if prod_mode_name.startswith("v22_posneg_"):
            n_trained_nat_seqs = len(nat.seqs) + w55_prod_split.n_mined_aux_nat_canon
        print(
            f"[Select v2.2 Winner] Selected `{prod_mode_name}` for {ckpt_out.name} "
            f"(v2.1={cb_v21*100:.2f}% | " + " | ".join(cand_summaries) + ")"
        )
        if sel_cb < cb_v21:
            print(
                f"[WARNING] Selected `{prod_mode_name}` CB TPR@1%Pool ({sel_cb*100:.2f}%) is below "
                f"in-run v2.1 `pertoken_fused` ({cb_v21*100:.2f}%) — inspect report before replacing v2.1!"
            )

        if args.wave55_mining_out:
            w55_tsv_path = Path(args.wave55_mining_out)
            w55_tsv_path.parent.mkdir(parents=True, exist_ok=True)
            w55_lines = ["cell\tarch\tconditioning\tsplit\tlocal_idx\tglobal_idx\traw_len\tv21_5fold_mean_logit\tselected_for_v22_prod"]
            for cname in w55_cell_names:
                wp = w55_pools[cname]
                sel_set = set(w55_prod_split.selected_global_by_cell[cname].tolist())
                m_offs = w55_mine_offsets[cname]
                m_sc = w55_mine_teacher_sum[cname]
                for li, gi in enumerate(m_offs):
                    w55_lines.append(
                        f"{cname}\t{wp.arch}\t{wp.conditioning}\tmine_pool\t{li}\t{int(gi)}\t"
                        f"{len(all_seqs[int(gi)])}\t{float(m_sc[li]):.5f}\t{1 if int(gi) in sel_set else 0}"
                    )
                e_offs = w55_eval_offsets[cname]
                e_sc = w55_eval_teacher_sum[cname]
                for li, gi in enumerate(e_offs):
                    w55_lines.append(
                        f"{cname}\t{wp.arch}\t{wp.conditioning}\tstress_eval\t{li}\t{int(gi)}\t"
                        f"{len(all_seqs[int(gi)])}\t{float(e_sc[li]):.5f}\t0"
                    )
            if aux_nat_pools and w55_prod_split.selected_aux_nat_global_by_stratum is not None:
                for st_n in aux_nat_strata_names:
                    sel_nat_set = set(w55_prod_split.selected_aux_nat_global_by_stratum.get(st_n, np.empty(0, dtype=np.int64)).tolist())
                    an_offs = aux_nat_offsets[st_n]
                    an_sc = aux_nat_teacher_sum[st_n]
                    for li, gi in enumerate(an_offs):
                        w55_lines.append(
                            f"AuxNat:{st_n}\tNatural\tnatural\taux_nat_mine\t{li}\t{int(gi)}\t"
                            f"{len(all_seqs[int(gi)])}\t{float(an_sc[li]):.5f}\t{1 if int(gi) in sel_nat_set else 0}"
                        )
            w55_tsv_path.write_text("\n".join(w55_lines) + "\n", encoding="utf-8")
            print(f"[written] Wave-5.5 mining & stress-eval summary ({len(w55_lines) - 1} rows) -> {w55_tsv_path}")

    save_detector_checkpoint(
        ckpt_out,
        prep_final,
        prod_net_to_save,
        thresholds=thresholds,
        metadata={
            "selected_production_mode": prod_mode_name,
            "n_clean_cells": len(clean_names),
            "n_naturals": len(nat.seqs),
            "n_trained_nat_seqs": n_trained_nat_seqs,
            "natural_strata_counts": {k: int(len(v)) for k, v in nat.stratum_indices.items()},
            "sampling_mode": args.sampling_mode,
            "n_total_syn_seqs": n_total_syn_seqs,
            "n_trained_syn_seqs": n_trained_syn_seqs,
            "wave5_dir": str(wave5_dir) if wave5_dir is not None else None,
            "wave55_dir": str(wave55_dir) if wave55_dir is not None else None,
            "aux_natural_fasta": str(aux_nat_path) if aux_nat_path is not None else None,
            "wave55_n_mined_syn": w55_prod_split.n_mined_syn_canon if w55_prod_split is not None else 0,
            "wave55_per_cell_mined": dict(w55_prod_split.per_cell_mined) if w55_prod_split is not None else None,
            "aux_nat_n_mined": (
                w55_prod_split.n_mined_aux_nat_canon
                if (w55_prod_split is not None and prod_mode_name.startswith("v22_posneg_"))
                else 0
            ),
            "aux_nat_per_stratum_mined": (
                dict(w55_prod_split.per_stratum_mined_nat)
                if (
                    w55_prod_split is not None
                    and w55_prod_split.per_stratum_mined_nat is not None
                    and prod_mode_name.startswith("v22_posneg_")
                )
                else None
            ),
            "syn_train_target": args.syn_train_target,
            "global_drop_prob": args.global_drop_prob,
            "epochs": args.warm_epochs if prod_mode_name.endswith("_wrm") else args.epochs,
            "bal_auroc_5fold": float(np.mean(res_b[prod_mode_name]["auroc"])),
            "cell_bal_auroc_5fold": float(np.mean(res_b[prod_mode_name]["cell_bal_auroc"])),
            "cell_bal_tpr_1pct_pool_5fold": float(np.mean(res_b[prod_mode_name]["cell_bal_tpr_1pct_pool"])),
            "v1_27_auroc_5fold": float(np.nanmean(res_b[prod_mode_name]["v1_27_auroc"])),
            "z_matched_auroc_5fold": float(np.mean(res_b[prod_mode_name]["z_matched_auroc"])),
            "mstart_bleed_mean_auroc": mstart_mean_auroc,
        },
        trim_mode=args.trim_mode,
        rope_buf_n=ROPE_BUF_N,
        rope_buf_c=ROPE_BUF_C,
        crop_jitter_prob=args.crop_jitter_prob,
        natural_fasta=str(nat_fasta_path),
        strip_tags=do_strip_tags,
    )

    if want_fold_ckpts and fold_ckpt_entries:
        fold_key_map = {
            "v22_mined_scr": ("v22_scr_detector_state_dict", "v22_scr_train_thresholds", "v22_scr_oof_test_thresholds"),
            "v22_mined_wrm": ("v22_wrm_detector_state_dict", "v22_wrm_train_thresholds", "v22_wrm_oof_test_thresholds"),
            "v22_posneg_scr": (
                "v22_posneg_scr_detector_state_dict",
                "v22_posneg_scr_train_thresholds",
                "v22_posneg_scr_oof_test_thresholds",
            ),
            "v22_posneg_wrm": (
                "v22_posneg_wrm_detector_state_dict",
                "v22_posneg_wrm_train_thresholds",
                "v22_posneg_wrm_oof_test_thresholds",
            ),
        }
        if prod_mode_name in fold_key_map:
            sd_key, tr_thr_key, oof_thr_key = fold_key_map[prod_mode_name]
            for fe_d in fold_ckpt_entries:
                if sd_key in fe_d:
                    fe_d["v21_teacher_detector_state_dict"] = fe_d["detector_state_dict"]
                    fe_d["v21_teacher_train_thresholds"] = fe_d["train_thresholds"]
                    fe_d["v21_teacher_oof_test_thresholds"] = fe_d["oof_test_thresholds_diagnostic_only"]
                    fe_d["detector_state_dict"] = fe_d[sd_key]
                    if tr_thr_key in fe_d:
                        fe_d["train_thresholds"] = fe_d[tr_thr_key]
                    if oof_thr_key in fe_d:
                        fe_d["oof_test_thresholds_diagnostic_only"] = fe_d[oof_thr_key]
        fold_ckpt_out = Path(args.fold_checkpoints_out)
        save_fold_teacher_checkpoints(
            fold_ckpt_out,
            fold_ckpt_entries,
            d_global=prod_net_to_save.d_global,
            d_model=prod_net_to_save.d_model,
            n_heads=prod_net_to_save.n_heads,
            metadata={
                "selected_production_mode": prod_mode_name,
                "n_clean_cells": len(clean_names),
                "n_naturals": len(nat.seqs),
                "sampling_mode": args.sampling_mode,
                "wave5_dir": str(wave5_dir) if wave5_dir is not None else None,
                "wave55_dir": str(wave55_dir) if wave55_dir is not None else None,
                "aux_natural_fasta": str(aux_nat_path) if aux_nat_path is not None else None,
            },
            trim_mode=args.trim_mode,
            rope_buf_n=ROPE_BUF_N,
            rope_buf_c=ROPE_BUF_C,
            crop_jitter_prob=args.crop_jitter_prob,
            natural_fasta=str(nat_fasta_path),
            strip_tags=do_strip_tags,
        )

    if args.oof_out:
        oof_path = Path(args.oof_out)
        oof_path.parent.mkdir(parents=True, exist_ok=True)
        extra_mode_cols: List[str] = []
        for vm in v22_modes:
            extra_mode_cols.extend([f"logit_{vm}", f"fold_thr_1pct_{vm}", f"pred_1pct_{vm}"])
        extra_mode_cols.extend([f"logit_{hm}" for hm in hm_modes])
        hdr_cols = [
            "kind",
            "source",
            "arch",
            "conditioning",
            "local_idx",
            "global_idx",
            "fold",
            "raw_len",
            "int_len",
            "logit_fused",
            "prob_fused",
            "logit_pertoken",
            "logit_trim",
            "fold_thr_1pct_pool",
            "pred_at_fold_1pct",
        ] + extra_mode_cols
        oof_lines = ["\t".join(hdr_cols)]

        def _fmt_oof_row(
            kind_s: str,
            src_s: str,
            arch_s: str,
            cond_s: str,
            loc_i: int,
            glob_i: int,
        ) -> str:
            lg_f = float(oof_logits_by_mode["pertoken_fused"][glob_i])
            pr_f = float(1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, lg_f))))) if not math.isnan(lg_f) else float("nan")
            lg_p = float(oof_logits_by_mode["pertoken_only"][glob_i])
            lg_t = float(oof_logits_by_mode["trim"][glob_i])
            f_idx = int(oof_fold_idx[glob_i])
            f_thr = float(oof_fold_thr_pool[glob_i])
            pred_1 = int(not math.isnan(lg_f) and not math.isnan(f_thr) and lg_f > f_thr)
            base_fields = [
                kind_s,
                src_s,
                arch_s,
                cond_s,
                str(loc_i),
                str(glob_i),
                str(f_idx),
                str(len(all_seqs[glob_i])),
                str(len(s_int_all[glob_i])),
                f"{lg_f:.5f}",
                f"{pr_f:.6f}",
                f"{lg_p:.5f}",
                f"{lg_t:.5f}",
                f"{f_thr:.5f}",
                str(pred_1),
            ]
            for vm in v22_modes:
                lg_vm = float(oof_logits_by_mode[vm][glob_i])
                th_vm = float(oof_fold_thr_by_mode[vm][glob_i])
                pr_vm = int(not math.isnan(lg_vm) and not math.isnan(th_vm) and lg_vm > th_vm)
                base_fields.extend([f"{lg_vm:.5f}", f"{th_vm:.5f}", str(pr_vm)])
            for hm in hm_modes:
                base_fields.append(f"{float(oof_logits_by_mode[hm][glob_i]):.5f}")
            return "\t".join(base_fields)

        for ni in range(len(nat.seqs)):
            oof_lines.append(_fmt_oof_row("natural", nat.strata[ni], "Natural", "natural", ni, int(nat_global_idx[ni])))
        for cname in clean_names:
            sp = cells[cname].spec
            g_arr = cell_global_offsets[cname]
            for li, gi in enumerate(g_arr):
                oof_lines.append(_fmt_oof_row("synthetic", cname, sp.arch, sp.conditioning, li, int(gi)))
        oof_path.write_text("\n".join(oof_lines) + "\n", encoding="utf-8")
        print(f"[written] Out-of-fold predictions ({len(oof_lines) - 1} rows) -> {oof_path}")

    # -------------------------------------------------------------------------
    # Format Report
    # -------------------------------------------------------------------------
    out: List[str] = []
    P = out.append
    P("=" * 136)
    P("SINGLE-STAGE UNSTRIPPED PER-TOKEN DETECTOR REPORT (STRICTLY FOLD-LOCAL PREPROCESSING, ZERO TRANSDUCTIVE LEAKAGE)")
    P("=" * 136)
    P(
        f"  Protocol: trim_mode={args.trim_mode} (N-{TRIM_N}/C-{TRIM_C}, RoPE buffer=({ROPE_BUF_N},{ROPE_BUF_C}), "
        f"strip_tags={do_strip_tags}), crop_jitter_prob={args.crop_jitter_prob}, "
        f"global_drop_prob={args.global_drop_prob}, sampling_mode={args.sampling_mode}, "
        f"syn_train_target={args.syn_train_target}"
    )
    aux_ds_str = (
        f", aux_nat={aux_nat_path.name} ({len(aux_nat_all_global)} cand, "
        f"prod_mined_nat={w55_prod_split.n_mined_aux_nat_canon if w55_prod_split else 0})"
        if aux_nat_path is not None and aux_nat_pools
        else ""
    )
    w55_ds_str = (
        f", wave55_dir={wave55_dir.name} ({len(w55_all_mine_global)} mine + {len(w55_all_eval_global)} stress_eval, "
        f"prod_mined={w55_prod_split.n_mined_syn_canon if w55_prod_split else 0}{aux_ds_str}, prod_winner={prod_mode_name})"
        if wave55_dir is not None
        else ", wave55_dir=none"
    )
    P(
        f"  Dataset : natural_fasta={nat_fasta_path.name} ({len(nat.seqs)} seqs), "
        f"n_clean_cells={len(clean_names)}, n_total_syn_seqs={n_total_syn_seqs}, "
        f"n_trained_syn_seqs={n_trained_syn_seqs}, wave5_dir={wave5_dir.name if wave5_dir else 'none'}{w55_ds_str}"
    )
    P("  Modes:")
    P("    trim            : LogisticRegression(C=1.0) on standardized mean-pooled Layer 33")
    P("    pertoken_only   : Single-Stage PerTokenDetector (L24+L33+LM Logits, fold-fit per-AA centered, NO policeman, NO Stage 2)")
    P("    pertoken_fused  : Single-Stage PerTokenDetector + standardized Layer-33 global vector (v2.1 Step-1 baseline)")
    if v22_modes:
        P(
            f"    v22_mined_scr   : [Pos-Only] Fresh {args.epochs}-ep PerTokenDetector on Anchor + 1x OOB-Mined Wave-5.5 Hard Syn + "
            f"OOB-Weighted 1x Naturals (top {int(round(args.hard_nat_top_frac*100))}% @ {args.hard_nat_weight:g}x)"
        )
        P(
            f"    v22_mined_wrm   : [Pos-Only] Warm-Start ({args.warm_epochs} ep, lr={args.warm_lr:g}) from Step-1 teacher on "
            f"Anchor + 1x OOB-Mined Wave-5.5 Hard Syn + OOB-Weighted 1x Naturals"
        )
    if posneg_modes:
        P(
            f"    v22_posneg_scr  : [Pos+Neg] Fresh {args.epochs}-ep PerTokenDetector on Anchor + 1x Mined Wave-5.5 Syn + "
            f"1x Naturals + 1x Mined <25%-ID Aux Hard Naturals (Pre2021+DarkMatter in [q85, q99.5] @ {args.posneg_nat_weight:g}x)"
        )
        P(
            f"    v22_posneg_wrm  : [Pos+Neg] Warm-Start ({args.warm_epochs} ep, lr={args.warm_lr:g}) from Step-1 teacher on "
            f"Anchor + 1x Mined Wave-5.5 Syn + 1x Naturals + 1x Mined <25%-ID Aux Hard Naturals"
        )
    if hm_modes:
        P("    hm_scr_hard100  : Scratch (16 ep, lr=1.5e-3) on 100% fold-mined Hard Syn + Hard Nat (frozen Step-1 prep)")
        P("    hm_scr_mix30_70 : Scratch (16 ep, lr=1.5e-3) on 30% Broad Anchor + 70% fold-mined Hard Syn/Nat (frozen Step-1 prep)")
        P(f"    hm_wrm_hard100  : Warm-Start from Step-1 fold teacher ({args.warm_epochs} ep, lr={args.warm_lr:g}) on 100% Hard Syn/Nat")
        P(f"    hm_wrm_mix30_70 : Warm-Start from Step-1 fold teacher ({args.warm_epochs} ep, lr={args.warm_lr:g}) on 30% Anchor + 70% Hard Syn/Nat")
    P("")

    if loao_arch_res:
        loao_hdr_cols = " | ".join(f"{m:>16}" for m in loao_modes)
        loao_sep_w = 18 + 19 * len(loao_modes)
        P("1. LEAVE-ONE-ARCHITECTURE-OUT (LOAO) AUROC (and TPR@50%) ACROSS ALL 15 BASE ARCHITECTURES (CELL-BALANCED):")
        P(f"  {'Architecture':<14} | {loao_hdr_cols}")
        P("  " + "-" * loao_sep_w)
        for arch in arches:
            am = loao_arch_res[arch]
            row_s = " | ".join(f"{am[m][0]:>6.3f} ({am[m][1]*100:>4.1f}%)" for m in loao_modes)
            P(f"  {arch:<14} | {row_s}")
        P("  " + "-" * loao_sep_w)
        P(
            f"  {'MEAN (15 Arch)':<14} | "
            + " | ".join(
                f"{np.mean([loao_arch_res[a][m][0] for a in arches]):>6.3f} "
                f"({np.mean([loao_arch_res[a][m][1] for a in arches])*100:>4.1f}%)"
                for m in loao_modes
            )
        )

        P("\n2. PER-CONDITIONING-PROTOCOL LOAO AUROC (and TPR@50%):")
        cond_cells = defaultdict(list)
        for n in clean_names:
            cond_cells[cells[n].spec.conditioning].append(n)
        for cond in ["homolog", "structure", "uncond", "ec_tag"]:
            cnames = cond_cells[cond]
            if not cnames:
                continue
            P(
                f"  {cond:<10}({len(cnames):>2})  | "
                + " | ".join(
                    f"{np.mean([loao_cell_res[n][m][0] for n in cnames]):>6.3f} "
                    f"({np.mean([loao_cell_res[n][m][1] for n in cnames])*100:>4.1f}%)"
                    for m in loao_modes
                )
            )
        P("\n  Hardest Homolog/Structure/FullDist Cells (LOAO):")
        for cname in [
            "poet2_homolog",
            "dayhoff_3b_homolog",
            "protmamba_qlfix",
            "ESM-IF1",
            "poet2_struct",
            "EvoDiff",
            "pg2_fulldist_clean",
            "poet2_fulldist",
            "dayhoff_170m_fulldist",
            "dplm2_650m_uncond_soft",
        ]:
            if cname in loao_cell_res:
                P(
                    f"    {cname:<22} | "
                    + " | ".join(
                        f"{loao_cell_res[cname][m][0]:>6.3f} ({loao_cell_res[cname][m][1]*100:>4.1f}%)"
                        for m in loao_modes
                    )
                )

        P("\n2b. ALL CLEAN CELLS LOAO BREAKDOWN:")
        P(
            f"  {'Cell':<26} | {'Arch':<12} | {'Cond':<9} | {'N':>5} | {loao_hdr_cols}"
        )
        P("  " + "-" * (62 + 19 * len(loao_modes)))
        for cname in clean_names:
            if cname not in loao_cell_res:
                continue
            sp = cells[cname].spec
            n_seq = len(cells[cname].seqs)
            cm = loao_cell_res[cname]
            row_c = " | ".join(f"{cm[m][0]:>6.3f} ({cm[m][1]*100:>4.1f}%)" for m in loao_modes)
            P(f"  {cname:<26} | {sp.arch:<12} | {sp.conditioning:<9} | {n_seq:>5} | {row_c}")
        P("")

    def mv(m: str, k: str) -> float:
        vals = res_b[m][k]
        return float(np.nanmean(vals)) if np.any(~np.isnan(vals)) else float("nan")

    def fmt_pct(v: float, width: int) -> str:
        if np.isnan(v):
            return f"{'N/A':>{width}}"
        return f"{v*100:>{width - 1}.2f}%"

    P("3. PART B: HONEST OPERATING POINT (TPR @ 1% FPR) & Z-MATCHED NON-SURFACE ATTRIBUTION:")
    P("  3a. Pooled Part B:")
    p9k_hdr_3a = f" | {'TPR@1% Pool9k':>13}" if has_excised_domains else ""
    dom_hdr_3a = f" | {'TPR@1% Domains':>14}" if has_excised_domains else ""
    P(
        f"  {'Mode':<15} | {'bal.AUROC':>9} | {'Z-Match AUROC':>13} | {'OOS Nat R2':>10} | "
        f"{'TPR@1% Pool':>11}{p9k_hdr_3a} | {'TPR@1% InDist':>13} | {'TPR@1% Post21':>13} | {'TPR@1% Dark':>11}{dom_hdr_3a}"
    )
    P("  " + "-" * (118 + (33 if has_excised_domains else 0)))
    for m in part_b_modes:
        p9k_col_3a = f" | {mv(m,'tpr_1pct_pool9k')*100:>12.1f}%" if has_excised_domains else ""
        dom_col_3a = f" | {mv(m,'tpr_1pct_domains')*100:>13.1f}%" if has_excised_domains else ""
        P(
            f"  {m:<15} | {mv(m,'auroc'):>9.3f} | {mv(m,'z_matched_auroc'):>13.3f} | {mv(m,'oos_r2_nat')*100:>+9.1f}% | "
            f"{mv(m,'tpr_1pct_pool')*100:>10.1f}%{p9k_col_3a} | {mv(m,'tpr_1pct_indist')*100:>12.1f}% | "
            f"{mv(m,'tpr_1pct_post')*100:>12.1f}% | {mv(m,'tpr_1pct_dark')*100:>10.1f}%{dom_col_3a}"
        )

    P(f"\n  3b. Cell-Balanced ({len(clean_names)} cells) & Locked v1-27-Cell Apples-to-Apples Slice:")
    dom_hdr_3b = f" | {'CB TPR@1% Dom':>13}" if has_excised_domains else ""
    v1_p9k_hdr = f" | {'v1-27 P9k':>9}" if has_excised_domains else ""
    P(
        f"  {'Mode':<15} | {'CellBal AUROC':>13} | {'CB TPR@1% Pool':>14} | {'CB TPR@1% InD':>13} | "
        f"{'CB TPR@1% Post':>14} | {'CB TPR@1% Dark':>14}{dom_hdr_3b} | {'v1-27 AUROC':>11} | "
        f"{'v1-27 Pool':>10}{v1_p9k_hdr} | {'v1-27 InDist':>12}"
    )
    P("  " + "-" * (136 + (28 if has_excised_domains else 0)))
    for m in part_b_modes:
        dom_col_3b = f" | {mv(m,'cell_bal_tpr_1pct_domains')*100:>12.1f}%" if has_excised_domains else ""
        v1_p9k_col = f" | {mv(m,'v1_27_tpr_1pct_pool9k')*100:>8.1f}%" if has_excised_domains else ""
        P(
            f"  {m:<15} | {mv(m,'cell_bal_auroc'):>13.3f} | {mv(m,'cell_bal_tpr_1pct_pool')*100:>13.1f}% | "
            f"{mv(m,'cell_bal_tpr_1pct_indist')*100:>12.1f}% | {mv(m,'cell_bal_tpr_1pct_post')*100:>13.1f}% | "
            f"{mv(m,'cell_bal_tpr_1pct_dark')*100:>13.1f}%{dom_col_3b} | {mv(m,'v1_27_auroc'):>11.3f} | "
            f"{mv(m,'v1_27_tpr_1pct_pool')*100:>9.1f}%{v1_p9k_col} | {mv(m,'v1_27_tpr_1pct_indist')*100:>11.1f}%"
        )

    P("\n  3c. Per-Tier & Hard-Cell Part B TPR@1%FPR (Pool):")
    tier_groups = [
        ("Tier 1 (800)", [n for n in ("poet2_homolog", "dayhoff_3b_homolog", "protmamba_qlfix") if n in cells]),
        ("Tier 1b-800 (800)", [n for n in ("EvoDiff", "pg2_fulldist_clean") if n in cells]),
        (
            "Tier 1b-400 (400)",
            [
                n
                for n in (
                    "dplm2_650m_uncond_soft",
                    "progen2_large_fulldist",
                    "rita_xl_fulldist",
                    "progen3_762m_fulldist",
                    "zymctrl_fulldist",
                    "poet2_fulldist",
                    "dayhoff_170m_fulldist",
                )
                if n in cells
            ],
        ),
        ("Tier 2 (500)", [n for n in ("poet2_struct", "ESM-IF1") if n in cells]),
        ("Tier 3 (150)", [n for n in clean_names if n not in TIERED_CELL_BUDGETS]),
    ]
    t3c_modes = modes + v22_modes
    P(
        f"  {'Tier / Hard Cell':<26} | {'Cells/N':>7} | "
        + " | ".join(f"{m_c:>14}" for m_c in t3c_modes)
    )
    P("  " + "-" * (38 + 17 * len(t3c_modes)))
    for tname, tcells in tier_groups:
        if not tcells:
            continue
        vals = [
            float(np.mean([float(np.mean(res_b_cells[c][m]["tpr_1pct_pool"])) for c in tcells]))
            for m in t3c_modes
        ]
        P(
            f"  {tname:<26} | {len(tcells):>7} | "
            + " | ".join(f"{v_c*100:>13.1f}%" for v_c in vals)
        )
    P("  " + "-" * (38 + 17 * len(t3c_modes)))
    hard_cells_order = [c for c in clean_names if c in TIERED_CELL_BUDGETS]
    for cname in hard_cells_order:
        n_seq = len(cells[cname].seqs)
        cvals = [float(np.mean(res_b_cells[cname][m]["tpr_1pct_pool"])) for m in t3c_modes]
        P(
            f"    {cname:<24} | {n_seq:>7} | "
            + " | ".join(f"{v_c*100:>13.1f}%" for v_c in cvals)
        )

    if hm_modes:
        hm_cmp_modes = ["pertoken_fused"] + hm_modes
        P("\n  3d. Hard-Mining & Warm-Start Ablation — Per-Tier & Hard-Cell TPR@1%FPR (Pool):")
        P(
            f"  {'Tier / Hard Cell':<26} | {'Cells/N':>7} | "
            + " | ".join(f"{hm_c:>15}" for hm_c in hm_cmp_modes)
        )
        P("  " + "-" * (38 + 18 * len(hm_cmp_modes)))
        for tname, tcells in tier_groups:
            if not tcells:
                continue
            vals_hm = [
                float(np.mean([float(np.mean(res_b_cells[c][m]["tpr_1pct_pool"])) for c in tcells]))
                for m in hm_cmp_modes
            ]
            P(
                f"  {tname:<26} | {len(tcells):>7} | "
                + " | ".join(f"{v_h*100:>14.1f}%" for v_h in vals_hm)
            )
        P("  " + "-" * (38 + 18 * len(hm_cmp_modes)))
        for cname in hard_cells_order:
            n_seq = len(cells[cname].seqs)
            cvals_hm = [float(np.mean(res_b_cells[cname][m]["tpr_1pct_pool"])) for m in hm_cmp_modes]
            P(
                f"    {cname:<24} | {n_seq:>7} | "
                + " | ".join(f"{v_h*100:>14.1f}%" for v_h in cvals_hm)
            )

    if w55_eval_slices:
        P(
            f"\n  3e. Held-Out Wave-5.5 Hard-Evader Stress-Test ({len(w55_all_eval_global)} unseen seqs across "
            f"{len(w55_eval_slices)} disjoint <25%-ID hard cells, 0% overlap with mining pool):"
        )
        P(
            f"  {'Mode':<15} | {'W55 CB AUROC':>12} | {'W55 TPR@1% Pool':>15} | {'W55 TPR@1% P9k':>14} | "
            f"{'W55 TPR@1% InD':>14} | {'W55 CB TPR@1% Pool':>18} | {'W55 CB TPR@1% InD':>17}"
        )
        P("  " + "-" * 124)
        for m in part_b_modes:
            P(
                f"  {m:<15} | {mv(m,'w55_cell_bal_auroc'):>12.3f} | {mv(m,'w55_tpr_1pct_pool')*100:>14.1f}% | "
                f"{mv(m,'w55_tpr_1pct_pool9k')*100:>13.1f}% | {mv(m,'w55_tpr_1pct_indist')*100:>13.1f}% | "
                f"{mv(m,'w55_cell_bal_tpr_1pct_pool')*100:>17.1f}% | {mv(m,'w55_cell_bal_tpr_1pct_indist')*100:>16.1f}%"
            )
        P(
            f"\n    {'Wave-5.5 Holdout Cell':<24} | {'Holdout N':>9} | {'MinedProd':>9} | "
            + " | ".join(f"{m_c:>14}" for m_c in t3c_modes)
        )
        P("    " + "-" * (48 + 17 * len(t3c_modes)))
        for cname, st_we, en_we in w55_eval_slices:
            n_we = en_we - st_we
            n_mp = w55_prod_split.per_cell_mined.get(cname, 0) if w55_prod_split is not None else 0
            w_vals = [float(np.mean(res_w55_cells[cname][m]["tpr_1pct_pool"])) for m in t3c_modes]
            P(
                f"    {cname:<24} | {n_we:>9} | {n_mp:>9} | "
                + " | ".join(f"{v_w*100:>13.1f}%" for v_w in w_vals)
            )

    if posneg_modes:
        ab_modes = ["pertoken_fused", "v22_mined_scr", "v22_mined_wrm", "v22_posneg_scr", "v22_posneg_wrm"]
        loao_col_hdr = f" | {'LOAO AUROC':>10}" if loao_arch_res else ""
        P(
            "\n  3f. Pos-Only vs. Pos+Neg Hard-Mining A/B Comparison "
            "(Wave-5.5 Synthetic Evaders Only vs. + <25%-ID Pre2021+DarkMatter Aux Hard Naturals):"
        )
        P(
            f"  {'Mode':<15}{loao_col_hdr} | {'CB AUROC':>8} | {'CB TPR@1%Pool':>13} | {'CB TPR@1%InD':>12} | "
            f"{'W55 CB@1%Pool':>13} | {'DarkMat@InD1%':>13} | {'ExcDom@InD1%':>12} | {'CropNat@Pool1%':>14}"
        )
        P("  " + "-" * (120 + (13 if loao_arch_res else 0)))
        for m in ab_modes:
            loao_col_val = (
                f" | {float(np.mean([loao_arch_res[a][m][0] for a in arches])):>10.3f}"
                if loao_arch_res
                else ""
            )
            P(
                f"  {m:<15}{loao_col_val} | {mv(m,'cell_bal_auroc'):>8.3f} | "
                f"{mv(m,'cell_bal_tpr_1pct_pool')*100:>12.2f}% | {mv(m,'cell_bal_tpr_1pct_indist')*100:>11.2f}% | "
                f"{fmt_pct(mv(m,'w55_cell_bal_tpr_1pct_pool'), 13)} | "
                f"{mv(m,'fpr_dark_at_indist1')*100:>12.2f}% | {fmt_pct(mv(m,'fpr_domains_at_indist1'), 12)} | "
                f"{fmt_pct(mv(m,'crop_nat_fpr_pool1'), 14)}"
            )

    P("\n4. SUBGROUP FALSE POSITIVE & CONSTRUCT-CROP ROBUSTNESS AUDIT (Actual FPR/TPR on Hard Subgroups & Cropped Constructs):")
    dom_hdr_4 = (
        f" | {'ExcisedDom @ InDist 1%':>22} | {'ExcisedDom @ Pool 1%':>20}" if has_excised_domains else ""
    )
    P(
        f"  {'Mode':<15} | {'DarkMatter @ InDist 1%':>22} | {'Post2021 @ InDist 1%':>20}{dom_hdr_4} | "
        f"{'Top10% AA-Outlier @ Pool 1%':>27} | {'Top10% E+K+A @ Pool 1%':>22} | "
        f"{'ConstructCrop Nat FPR @ Pool 1%':>31} | {'ConstructCrop Syn TPR @ Pool 1%':>31}"
    )
    P("  " + "-" * (184 + (48 if has_excised_domains else 0)))
    for m in part_b_modes:
        dom_col_4 = (
            f" | {fmt_pct(mv(m,'fpr_domains_at_indist1'), 22)} | {fmt_pct(mv(m,'fpr_domains_at_pool1'), 20)}"
            if has_excised_domains
            else ""
        )
        P(
            f"  {m:<15} | {mv(m,'fpr_dark_at_indist1')*100:>21.2f}% | {mv(m,'fpr_post_at_indist1')*100:>19.2f}%{dom_col_4} | "
            f"{mv(m,'fpr_himahal_at_pool1')*100:>26.2f}% | {mv(m,'fpr_eka_at_pool1')*100:>21.2f}% | "
            f"{fmt_pct(mv(m,'crop_nat_fpr_pool1'), 31)} | {fmt_pct(mv(m,'crop_syn_tpr_pool1'), 31)}"
        )

    if tag_invariance_tot > 0:
        P(
            f"  [Tag-Injection Invariance] Exact pre-ESM input invariance across 4 tagged+stop-codon constructs: "
            f"{tag_invariance_ok}/{tag_invariance_tot} ({100.0 * tag_invariance_ok / tag_invariance_tot:.2f}%)"
        )

    P(
        "\n5. N-TERMINAL M-START REGIME CORRELATION & NATURAL OOF SCORE BIAS AUDIT "
        "(seq[0..7] excluded in pre_esm; measures whole-chain regime correlation):"
    )
    if np.any(nat_m_mask) and np.any(~nat_m_mask):
        thr_p21 = thresholds_v21["logit_1pct_fpr"]
        m_fpr = 100.0 * float(np.mean(oof_nat_logits_fused[nat_m_mask] > thr_p21))
        nonm_fpr = 100.0 * float(np.mean(oof_nat_logits_fused[~nat_m_mask] > thr_p21))
        P(
            f"  [Natural OOF `pertoken_fused`] M-Start (n={int(np.sum(nat_m_mask))}) FPR@Pool1% = {m_fpr:.2f}% "
            f"(mean={float(np.mean(oof_nat_logits_fused[nat_m_mask])):+.3f}) | "
            f"Non-M-Start (n={int(np.sum(~nat_m_mask))}) FPR@Pool1% = {nonm_fpr:.2f}% "
            f"(mean={float(np.mean(oof_nat_logits_fused[~nat_m_mask])):+.3f})"
        )
        if prod_mode_name != "pertoken_fused":
            thr_p22 = thresholds["logit_1pct_fpr"]
            m_fpr22 = 100.0 * float(np.mean(prod_oof_nat_logits[nat_m_mask] > thr_p22))
            nonm_fpr22 = 100.0 * float(np.mean(prod_oof_nat_logits[~nat_m_mask] > thr_p22))
            P(
                f"  [Natural OOF `{prod_mode_name}`] M-Start (n={int(np.sum(nat_m_mask))}) FPR@Pool1% = {m_fpr22:.2f}% "
                f"(mean={float(np.mean(prod_oof_nat_logits[nat_m_mask])):+.3f}) | "
                f"Non-M-Start (n={int(np.sum(~nat_m_mask))}) FPR@Pool1% = {nonm_fpr22:.2f}% "
                f"(mean={float(np.mean(prod_oof_nat_logits[~nat_m_mask])):+.3f})"
            )
    if mstart_audit:
        P(f"  {'Cell':<24} | {'M-Start':>7} | {'Non-M':>7} | {'5-Fold CV AUROC':>17}")
        P("  " + "-" * 64)
        for cname, n_pos, n_neg, auc_m, auc_s in mstart_audit:
            P(f"  {cname:<24} | {n_pos:>7} | {n_neg:>7} | {auc_m:>7.3f} ± {auc_s:<6.3f}")
        P("  " + "-" * 64)
        P(f"  MEAN ({len(mstart_audit)} qualifying cells) : {mstart_mean_auroc:.3f}")
    else:
        P("  (No clean synthetic cell had >= 15 M-start and >= 15 non-M-start sequences.)")

    P(f"\n6. SAVED PRODUCTION CHECKPOINT THRESHOLDS ({ckpt_out}, mode=`{prod_mode_name}`):")
    for tk, tv in thresholds.items():
        P(f"    {tk:<28} = {tv:+.4f} (prob = {1.0/(1.0+np.exp(-tv)):.4f})")

    P("\n7. EMPIRICAL PER-CELL OOF EVASION RATE @ 1% POOL FPR (SORTED HARDEST -> EASIEST):")
    evasion_rows = []
    thr_glob_ind = thresholds_v21["logit_1pct_fpr_indist"]
    thr_glob_dom = thresholds_v21.get("logit_1pct_fpr_domains", float("nan"))
    for cname in clean_names:
        g_arr = cell_global_offsets[cname]
        lg_c_oof = oof_logits_by_mode["pertoken_fused"][g_arr]
        tpr_fold_1 = float(np.mean(res_b_cells[cname]["pertoken_fused"]["tpr_1pct_pool"]))
        evade_fold_1 = 1.0 - tpr_fold_1
        tpr_ind_oof = float(np.mean(lg_c_oof > thr_glob_ind))
        tpr_dom_oof = float(np.mean(lg_c_oof > thr_glob_dom)) if not math.isnan(thr_glob_dom) else float("nan")
        mean_lg = float(np.mean(lg_c_oof))
        v22_scr_tpr = (
            float(np.mean(res_b_cells[cname]["v22_mined_scr"]["tpr_1pct_pool"]))
            if "v22_mined_scr" in res_b_cells[cname]
            else float("nan")
        )
        v22_wrm_tpr = (
            float(np.mean(res_b_cells[cname]["v22_mined_wrm"]["tpr_1pct_pool"]))
            if "v22_mined_wrm" in res_b_cells[cname]
            else float("nan")
        )
        pn_scr_tpr = (
            float(np.mean(res_b_cells[cname]["v22_posneg_scr"]["tpr_1pct_pool"]))
            if "v22_posneg_scr" in res_b_cells[cname]
            else float("nan")
        )
        pn_wrm_tpr = (
            float(np.mean(res_b_cells[cname]["v22_posneg_wrm"]["tpr_1pct_pool"]))
            if "v22_posneg_wrm" in res_b_cells[cname]
            else float("nan")
        )
        wrm_tpr = (
            float(np.mean(res_b_cells[cname]["hm_wrm_mix30_70"]["tpr_1pct_pool"]))
            if "hm_wrm_mix30_70" in res_b_cells[cname]
            else float("nan")
        )
        scr_tpr = (
            float(np.mean(res_b_cells[cname]["hm_scr_mix30_70"]["tpr_1pct_pool"]))
            if "hm_scr_mix30_70" in res_b_cells[cname]
            else float("nan")
        )
        evasion_rows.append(
            (
                evade_fold_1,
                cname,
                cells[cname].spec.arch,
                cells[cname].spec.conditioning,
                len(g_arr),
                tpr_fold_1,
                tpr_ind_oof,
                tpr_dom_oof,
                mean_lg,
                v22_scr_tpr,
                v22_wrm_tpr,
                pn_scr_tpr,
                pn_wrm_tpr,
                scr_tpr,
                wrm_tpr,
            )
        )
    evasion_rows.sort(key=lambda r: (-r[0], r[1]))
    dom_ev_hdr = f" | {'OOF TPR@1%Dom':>13}" if has_excised_domains else ""
    v22_ev_hdr = f" | {'v2.2 Scr@1%':>11} | {'v2.2 Wrm@1%':>11}" if v22_modes else ""
    pn_ev_hdr = f" | {'PosNegScr@1%':>12} | {'PosNegWrm@1%':>12}" if posneg_modes else ""
    hm_ev_hdr = f" | {'ScrMix30/70':>11} | {'WrmMix30/70':>11}" if hm_modes else ""
    P(
        f"  {'Cell':<26} | {'Arch':<12} | {'Cond':<9} | {'N':>5} | {'Evasion@1%':>10} | "
        f"{'v2.1 TPR@1%':>13} | {'OOF TPR@1%InD':>13}{dom_ev_hdr} | {'Mean Logit':>10}{v22_ev_hdr}{pn_ev_hdr}{hm_ev_hdr}"
    )
    P(
        "  "
        + "-"
        * (
            108
            + (16 if has_excised_domains else 0)
            + (28 if v22_modes else 0)
            + (30 if posneg_modes else 0)
            + (28 if hm_modes else 0)
        )
    )
    for ev_r, cname, arch_s, cond_s, n_c, tpr_p, tpr_i, tpr_d, m_lg, v22_s, v22_w, pn_s, pn_w, scr_t, wrm_t in evasion_rows:
        dom_ev_col = f" | {tpr_d*100:>12.1f}%" if has_excised_domains else ""
        v22_ev_col = f" | {v22_s*100:>10.1f}% | {v22_w*100:>10.1f}%" if v22_modes else ""
        pn_ev_col = f" | {pn_s*100:>11.1f}% | {pn_w*100:>11.1f}%" if posneg_modes else ""
        hm_ev_col = f" | {scr_t*100:>10.1f}% | {wrm_t*100:>10.1f}%" if hm_modes else ""
        P(
            f"  {cname:<26} | {arch_s:<12} | {cond_s:<9} | {n_c:>5} | {ev_r*100:>9.1f}% | "
            f"{tpr_p*100:>12.1f}% | {tpr_i*100:>12.1f}%{dom_ev_col} | {m_lg:>+10.3f}{v22_ev_col}{pn_ev_col}{hm_ev_col}"
        )

    P(f"\nCompleted in {time.time() - t0:.1f}s.")

    report_text = "\n".join(out)
    print("\n" + report_text)
    report_path = Path(args.report_out)
    report_path.write_text(report_text + "\n", encoding="utf-8")
    print(f"[written] {report_path}")


def build_argparser() -> argparse.ArgumentParser:
    r2_dir = Path(__file__).resolve().parent
    ckpt_dir = r2_dir / "checkpoints"
    v22_ckpt_default = ckpt_dir / "pertoken_detector_v2_2.pt"
    v22_folds_default = ckpt_dir / "pertoken_detector_v2_2_folds.pt"
    v21_ckpt_default = ckpt_dir / "pertoken_detector_v2_1.pt"
    v21_folds_default = ckpt_dir / "pertoken_detector_v2_1_folds.pt"
    v2_ckpt_default = ckpt_dir / "pertoken_detector_v2.pt"
    v1_ckpt_default = ckpt_dir / "pertoken_detector_v1.pt"
    pred_ckpt_default = (
        v22_ckpt_default
        if v22_ckpt_default.exists()
        else (
            v21_ckpt_default
            if v21_ckpt_default.exists()
            else (v2_ckpt_default if v2_ckpt_default.exists() else v1_ckpt_default)
        )
    )
    w55_default_dir = REPO_ROOT / "sequences_wave55_filtered"
    has_w55_local = w55_default_dir.is_dir() and any(w55_default_dir.glob("*.fasta"))
    out_tag = "v2_2" if has_w55_local else "v2_1"

    p = argparse.ArgumentParser(description="Train, benchmark, or run inference with Single-Stage PerTokenDetector.")
    p.add_argument("--predict-fasta", type=str, default=None, help="Run standalone inference on a FASTA file.")
    p.add_argument(
        "--checkpoint",
        type=str,
        default=str(pred_ckpt_default),
        help="Checkpoint path for `--predict-fasta`.",
    )
    p.add_argument(
        "--fold-index",
        type=int,
        default=None,
        help="Fold index (0..K-1) when `--checkpoint` points to a `cv_fold_teachers` bundle.",
    )
    p.add_argument("--out-tsv", type=str, default=None, help="Output TSV path for `--predict-fasta`.")
    p.add_argument(
        "--checkpoint-out",
        type=str,
        default=str(v22_ckpt_default if has_w55_local else v21_ckpt_default),
        help=f"Where to write the trained production checkpoint (default: pertoken_detector_{out_tag}.pt).",
    )
    p.add_argument(
        "--fold-checkpoints-out",
        type=str,
        default=str(v22_folds_default if has_w55_local else v21_folds_default),
        help=f"Where to write the 5 leak-free Part-B fold checkpoints (default: pertoken_detector_{out_tag}_folds.pt; '' disables).",
    )
    p.add_argument(
        "--oof-out",
        type=str,
        default=str(r2_dir / f"oof_predictions_{out_tag}.tsv"),
        help="Where to write out-of-fold predictions TSV across all naturals + synthetics ('' disables).",
    )
    p.add_argument(
        "--wave55-mining-out",
        type=str,
        default=str(r2_dir / "wave55_mining_summary.tsv"),
        help="Where to write Wave-5.5 out-of-sample mining & stress-eval summary TSV ('' disables).",
    )
    p.add_argument(
        "--report-out",
        type=str,
        default=str(r2_dir / f"train_pertoken_detector_{out_tag}_report.txt"),
        help=f"Where to write the benchmark report (default: train_pertoken_detector_{out_tag}_report.txt).",
    )
    p.add_argument(
        "--ablate-hard-mining",
        action="store_true",
        help="Benchmark Scratch vs Step-1 Warm-Start under 100% Hard vs 30% Anchor + 70% Hard fold-local mining in Part B.",
    )
    p.add_argument(
        "--hard-mine-margin",
        type=float,
        default=1.5,
        help="Logit margin above fold-local `train_nat_q99` used to mine boundary-hugging hard synthetics (default: 1.5).",
    )
    p.add_argument("--warm-epochs", type=int, default=8, help="Epochs for warm-started hard-mining fine-tuning (default: 8).")
    p.add_argument("--warm-lr", type=float, default=3e-4, help="Learning rate for warm-started hard-mining fine-tuning (default: 3e-4).")
    p.add_argument(
        "--natural-fasta",
        type=str,
        default=None,
        help="Stratified natural FASTA path (default: round2/natural_strata_12k.fasta -> natural_strata_9k.fasta -> natural_strata_combined.fasta).",
    )
    p.add_argument(
        "--wave5-dir",
        type=str,
        default=str(REPO_ROOT / "sequences_wave5_filtered"),
        help="Directory containing Wave-5 filtered delta and hard-tier FASTAs (default: sequences_wave5_filtered).",
    )
    p.add_argument(
        "--no-wave5",
        action="store_true",
        help="Disable Wave-5 loading and evaluate/train only on the base 27-cell v1 pool.",
    )
    p.add_argument(
        "--wave55-dir",
        type=str,
        default=str(w55_default_dir),
        help="Directory containing Wave-5.5 filtered hard-evader FASTAs (default: sequences_wave55_filtered).",
    )
    p.add_argument(
        "--no-wave55",
        action="store_true",
        help="Disable Wave-5.5 auxiliary hard-evader mining & stress-eval.",
    )
    p.add_argument(
        "--wave55-holdout-frac",
        type=float,
        default=0.15,
        help="Fraction of each Wave-5.5 cell reserved strictly for the held-out stress-test benchmark (default: 0.15).",
    )
    p.add_argument(
        "--wave55-mine-margin",
        type=float,
        default=1.0,
        help="Logit margin above OOB `nat_q99` for out-of-sample Wave-5.5 rejection mining (default: 1.0).",
    )
    p.add_argument(
        "--hard-nat-top-frac",
        type=float,
        default=0.15,
        help="Top fraction of OOB-scored training naturals upweighted as tail hard negatives in v2.2 (default: 0.15).",
    )
    p.add_argument(
        "--hard-nat-weight",
        type=float,
        default=2.2,
        help="Relative BCE loss weight on OOB tail naturals (1x unique naturals, normalized to 50/50 total class weight; default: 2.2).",
    )
    p.add_argument(
        "--aux-natural-fasta",
        type=str,
        default=str(r2_dir / "natural_aux_hardmine_pool.fasta"),
        help="Disjoint <25%%-ID Pre2021+DarkMatter auxiliary natural pool for Pos-Only vs Pos+Neg hard-mining A/B comparison.",
    )
    p.add_argument(
        "--no-aux-natural",
        action="store_true",
        help="Disable auxiliary natural hard-negative mining (`v22_posneg_{scr,wrm}`) and run Pos-Only v2.2.",
    )
    p.add_argument(
        "--aux-nat-cap-per-stratum",
        type=int,
        default=1500,
        help="Full-dataset cap of mined boundary-band ([q85, q99.5]) auxiliary naturals per stratum (default: 1500; scaled 4/5 in CV).",
    )
    p.add_argument(
        "--posneg-nat-weight",
        type=float,
        default=1.35,
        help="Relative BCE loss weight on mined auxiliary hard naturals in `v22_posneg_{scr,wrm}` (default: 1.35).",
    )
    p.add_argument(
        "--sampling-mode",
        type=str,
        choices=["tiered", "arch_balanced", "all"],
        default="tiered",
        help="Synthetic training sampler: 'tiered' (difficulty-tiered cell budgets, default), 'arch_balanced', or 'all'.",
    )
    p.add_argument(
        "--syn-train-target",
        type=int,
        default=0,
        help="Synthetic training draw size per fold when `--sampling-mode arch_balanced` (default 0 uses all training-fold synthetics).",
    )
    p.add_argument(
        "--trim-mode",
        type=str,
        choices=["pre_esm", "post_esm"],
        default="pre_esm",
        help="Trim N/C flanks before ESM-2 (`pre_esm`, default) or slice after ESM-2 (`post_esm`, legacy v1).",
    )
    strip_grp = p.add_mutually_exclusive_group()
    strip_grp.add_argument(
        "--strip-tags",
        dest="strip_tags",
        action="store_true",
        default=None,
        help="Strip terminal cloning tags, cleavage sites, linkers & plasmid leaders before ESM-2 (default: enabled for `pre_esm`).",
    )
    strip_grp.add_argument(
        "--no-strip-tags",
        dest="strip_tags",
        action="store_false",
        help="Disable pre-ESM-2 construct tag stripping.",
    )
    p.add_argument(
        "--crop-jitter-prob",
        type=float,
        default=0.35,
        help="Probability of extracting a View-2 pre-ESM-2 construct sub-crop per sequence (default: 0.35, matching v2; 0.0 disables).",
    )
    p.add_argument(
        "--crop-jitter-n-max",
        type=int,
        default=60,
        help="Maximum extra N-terminal residues trimmed in View-2 sub-crops (sampled in [10, N_max]).",
    )
    p.add_argument(
        "--crop-jitter-c-max",
        type=int,
        default=35,
        help="Maximum extra C-terminal residues trimmed in View-2 sub-crops (sampled in [5, C_max]).",
    )
    p.add_argument(
        "--global-drop-prob",
        type=float,
        default=0.30,
        help="Whole-branch modality dropout probability on `global_proj` during training (prevents global family proximity masking homolog synthetics).",
    )
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--esm-batch-size", type=int, default=64)
    p.add_argument("--train-batch-size", type=int, default=256)
    p.add_argument(
        "--loao-gpus",
        type=int,
        default=0,
        help="Number of GPUs to run 15-arch LOAO across in parallel (0 = auto-use all visible CUDA GPUs; 1 = sequential).",
    )
    p.add_argument(
        "--raw-cache-dir",
        type=str,
        default=None,
        help="Optional directory (e.g. /dev/shm/plm_raw_cache_v22) for mmap RawTokenCache reuse across LOAO workers & restarts.",
    )
    p.add_argument("--loao-worker-arch", type=str, default=None, help=argparse.SUPPRESS)
    p.add_argument("--loao-worker-label", type=str, default=None, help=argparse.SUPPRESS)
    p.add_argument("--loao-worker-out", type=str, default=None, help=argparse.SUPPRESS)
    p.add_argument("--skip-loao", action="store_true", help="Run only 5-fold Part B + final checkpoint training (~4x faster).")
    p.add_argument("--device", type=str, default=None, help="Force device (e.g., 'cuda' or 'cpu').")
    return p


def main() -> None:
    args = build_argparser().parse_args()
    if args.predict_fasta:
        res = score_fasta_with_checkpoint(
            fasta_path=Path(args.predict_fasta),
            ckpt_path=Path(args.checkpoint),
            out_tsv=Path(args.out_tsv) if args.out_tsv else None,
            device=args.device,
            batch_size=args.esm_batch_size,
            strip_tags=args.strip_tags,
            fold_index=args.fold_index,
        )
        n_pos = sum(r["pred_at_1pct_fpr"] for r in res)
        print(f"[Summary] Scored {len(res)} sequences | Flagged @ 1% FPR = {n_pos} ({100.0*n_pos/max(1,len(res)):.1f}%)")
    else:
        run_training_and_benchmark(args)


if __name__ == "__main__":
    main()
