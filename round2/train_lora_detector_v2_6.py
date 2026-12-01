#!/usr/bin/env python3
"""v2.6 Detector Training & Benchmark: 4-Stratum Expanded Aux Naturals + Uncapped Hard Pools + Per-Epoch/WiSE r=32 FFN LoRA.

Progression From v2.5 (`lora_r32_qkv_ffn_wise` -> 0.903 W5.5 AUROC / 35.12% W5.5 TPR@1%Pool / 0.931 Part-B AUROC):
  Forensics on `train_lora_detector_v2_5_report.txt` & `train_lora_v2_5_gpu.log` isolated four bottlenecks:
    1. Aux-natural boundary bottleneck (`[q85, q99.5]` filter): In v2.2-v2.5, restricting aux naturals to
       `[q85, q99.5]` admitted only ~14.5% of candidates (~650/stratum out of 4,500), starving `DarkMatter`
       (`38.7%` TPR, `Dark@InD1%=1.50%`) and causing `lora_r32_qkv_ffn` (14.66M LoRA params) to memorize
       the ~140 natural tail sequences by epoch 5 (`train tau_nat=+1.20` vs held-out `Nat q99=+5.60`).
    2. Capped non-holdout Wave-5.5 pool: Half of the non-holdout 85% `<25%-ID` hard-cell sequences were
       discarded by legacy per-cell caps (`margin=1.0`), while `q99.2` (`ffn_plus`) suffered skip runaway (`+104.9`).
    3. Stage-A GPU memory scaling: At ~100k-120k views (`35k` 4-stratum aux naturals + crops), placing `union_tok`
       (`~18 GB` fp16) on `cuda:0` risks OOM on 24 GB GPUs.
    4. Blind endpoint / fixed `alpha=0.5` stopping: Epoch-5 endpoint overfit while `alpha=0.5` rescued it,
       motivating leak-free per-epoch OOB early stopping (`bestep`) + epoch trajectory (`ep 1..5`) + fine-grained
       WiSE-FT (`alpha in {0.35, 0.50, 0.65, 0.80, 1.0}`).

v2.6 Upgrades (with 100% Fold-0 12k/31-cell & 2,682-seq Wave-5.5 holdout evaluation parity vs. v2.4/v2.5):
  1. 4-Stratum Expanded `<25%-ID` Aux Naturals (`natural_aux_hardmine_v26.fasta`, all 4 strata:
     `DarkMatter_Metagenomic:7500,Pre2021_InDist:5000,Post2021_Temporal:2250,Excised_Domains:2250` full ->
     `13,600` disjoint aux naturals on Fold-0): unbottlenecked `[q75, q99.7]` boundary mining (up to 70% of cap,
     weight `posneg_nat_weight`) + clean `< q75` stratified fill (remaining 30% + any shortfall, weight `1.0`),
     anchoring `23,200` training naturals (~50:50 Nat:Syn parity!).
  2. Difficulty-Tiered 50:50 Synthetic Budget (`DEFAULT_V26_SYN_CELL_TOTAL_CAPS_FULL`) across Part-B +
     non-holdout 85% `Wave-5.5` (`--v26-w55-mine-margin 2.5`) + optional `--wave6-dir` (`sequences_wave6_filtered/`)
     training-only hard-cell ingestion (~`22.7k` Fold-0 synthetics vs `23.2k` naturals, max ~12.5:1 hard:easy
     instead of 37:1), with hard zero-leakage assertions (including strict `held_arch` exclusion across Part-B,
     W5.5, W6 & OOB-val in LOAO).
  3. 24 GB VRAM-Safe CPU-Resident Stage A: `fit_fold_preprocessor_cpu_tensors` & `fit_v26_fold_preprocessor_and_tensors`
     materialize `union_tok` (`float16`) in host RAM and stream mini-batches onto GPU (`< 1.5 GB` Stage-A VRAM),
     with `gc.collect(); torch.cuda.empty_cache()` before Stage-B LoRA.
  4. Single-Wave 2-GPU LoRA (`lora_r32_qkv` on GPU 0 || `lora_r32_qkv_ffn` on GPU 1, `q=0.985` locked) +
     leak-free pre-carved `~4,000`-nat / `~2,200`-syn OOB validation mini-set scored at every epoch (`ep 1..5`) for
     `bestep` & `bestwise` selection, plus full `Section 1d` Epoch Trajectory and `Section 1e` Fine WiSE-FT Curve,
     side-by-side with `v24_lora_r8_qkv` and `v25_r32_ffn_wise`.
  5. Deployment Sliding-Window Inference (`score_fasta_with_v26_checkpoint`, `window=512, stride=256, agg='max'`)
     covering multidomain `L > 512` proteins while keeping training strictly `Q(L)`-matched on `[50, 500]` aa.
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
import threading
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
import torch.nn.functional as F
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

import train_pertoken_detector as base  # noqa: E402
from common import CANONICAL_AA_STR, is_valid_synthetic_seq, parse_fasta  # noqa: E402
from construct_normalizer import normalize_construct_seq, sanitize_aa_seq  # noqa: E402
from train_lora_detector_v2_3 import (  # noqa: E402
    LoRALinear,
    _cast_esm_backbone_cuda,
    _default_esm_loader,
    extract_lora_state_dict,
    load_lora_state_dict,
    patch_esm2_sdpa,
    set_lora_scale_mult,
)
from train_lora_detector_v2_4 import (  # noqa: E402
    DiffFoldTokenPreprocessor,
    RunningNatQuantileTracker,
    UncappedPerTokenDetector,
    _resolve_visible_gpu_id,
    compute_v24_tail_loss,
    extract_v24_raw_cache,
)
from train_lora_detector_v2_5 import (  # noqa: E402
    ALL_V25_PROJS,
    ATTN_PROJS,
    ESM2LoRA158DetectorV25,
    FFN_PROJS,
    inject_esm2_lora_v25,
    summarize_lora_spectrum,
)

D_EMB = base.D_EMB
D_TOK = base.D_TOK  # 158
L_MAX_TRIM = base.L_MAX_TRIM
AA_TO_ID = base.AA_TO_ID
SEED = base.SEED
ROPE_BUF_N = base.ROPE_BUF_N
ROPE_BUF_C = base.ROPE_BUF_C

ALL_V26_PROJS: Tuple[str, ...] = ALL_V25_PROJS
ESM2LoRA158DetectorV26 = ESM2LoRA158DetectorV25
inject_esm2_lora_v26 = inject_esm2_lora_v25

V26_AUX_NAT_STRATA_ORDER: Tuple[str, ...] = (
    "DarkMatter_Metagenomic",
    "Pre2021_InDist",
    "Post2021_Temporal",
    "Excised_Domains",
)
DEFAULT_V26_AUX_NAT_CAPS_STR = (
    "DarkMatter_Metagenomic:7500,Pre2021_InDist:5000,Post2021_Temporal:2250,Excised_Domains:2250"
)
# Option 5A difficulty-tiered full-scale per-cell total canonical synthetic budgets (Part-B anchor + W5.5 + W6).
# On Fold-0 (4/5 scale): Hardest 9 cells = 1,100-1,500 (2,200 combined for EvoDiff-640M), Mid 9 cells = 711-1,100,
# Easy 13 cells = 120-320 -> ~22.7k Fold-0 synthetics vs 23.2k Fold-0 naturals (~50:50 Nat:Syn, <=12.5:1 max ratio).
DEFAULT_V26_SYN_CELL_TOTAL_CAPS_FULL: Dict[str, int] = {
    # Hardest tier (Fold-0: 1,100-1,500)
    "poet2_fulldist": 1875,
    "poet2_homolog": 1875,
    "dplm_650m_base": 1875,
    "dayhoff_3b_homolog": 1750,
    "pg2_fulldist_clean": 1625,
    "dayhoff_170m_fulldist": 1625,
    "protmamba_qlfix": 1625,
    "EvoDiff": 1375,
    "evo_640m_qlfix": 1375,
    # Mid / starved-N=200 & fulldist tier (Fold-0: 900-1,100)
    "poet2_struct": 1375,
    "dplm_150m_base": 1375,
    "progen2_xlarge_base": 1375,
    "evo_38m_base": 1250,
    "progen2_large_fulldist": 1250,
    "progen3_762m_fulldist": 1250,
    "rita_xl_fulldist": 1250,
    "ESM-IF1": 1125,
    "zymctrl_fulldist": 1125,
}
DEFAULT_WISE_ALPHAS_STR = "0.35,0.50,0.65,0.80"

WAVE6_STEM_ALIASES: Dict[str, str] = {
    "evodiff_640m": "EvoDiff",
    "evodiff": "EvoDiff",
    "pg2_fulldist": "pg2_fulldist_clean",
    "esm_if1": "ESM-IF1",
    "esm3_open": "ESM-3_Open",
}


# =============================================================================
# 1. 4-Stratum Aux Natural Resolver & Optional `--wave6-dir` Synthetic Loader
# =============================================================================

def resolve_aux_natural_fasta(aux_arg: Optional[str]) -> Optional[Path]:
    """Resolve `--aux-natural-fasta` (default `round2/natural_aux_hardmine_v26.fasta`),
    gracefully falling back to `round2/natural_aux_hardmine_pool.fasta` when `v26` is absent.
    """
    if aux_arg is not None and aux_arg.strip() == "":
        return None
    v26_default = REPO_ROOT / "round2" / "natural_aux_hardmine_v26.fasta"
    v22_fallback = REPO_ROOT / "round2" / "natural_aux_hardmine_pool.fasta"
    if aux_arg is None:
        cand = v26_default
    else:
        cand = Path(aux_arg)
        if not cand.is_absolute():
            cand = REPO_ROOT / cand
    if cand.is_file():
        return cand
    if cand.name == "natural_aux_hardmine_v26.fasta" and v22_fallback.is_file():
        print(
            f"  [AuxNatResolve] {cand} not found; falling back to {v22_fallback}",
            flush=True,
        )
        return v22_fallback
    return None


def parse_aux_nat_caps(caps_str: str, fallback_cap: int = 1500) -> Tuple[Dict[str, int], int]:
    """Parse `Stratum:Cap,...` string into `(caps_by_stratum, fallback_cap)`."""
    out: Dict[str, int] = {}
    if caps_str:
        for tok in caps_str.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if ":" not in tok:
                raise ValueError(f"Invalid --aux-nat-caps entry {tok!r}; expected 'Stratum:Cap'")
            st_name, cap_s = tok.split(":", 1)
            out[st_name.strip()] = max(0, int(cap_s.strip()))
    return out, max(0, int(fallback_cap))


def parse_wise_alphas(alphas_str: str) -> List[float]:
    vals: List[float] = []
    for tok in alphas_str.split(","):
        tok = tok.strip()
        if not tok:
            continue
        v = float(tok)
        if not (0.0 < v <= 1.0):
            raise ValueError(f"--wise-alphas values must lie in (0, 1], got {v}")
        if all(abs(v - x) > 1e-6 for x in vals):
            vals.append(v)
    vals.sort()
    return vals


def load_aux_natural_mining_pool_v26(
    aux_nat_fasta: Optional[Path],
    caps_by_stratum: Dict[str, int],
    fallback_cap: int = 1500,
    extra_seen: Optional[Iterable[str]] = None,
) -> Dict[str, base.AuxNatStratumPool]:
    """Load strictly disjoint (<25%-ID) 4-stratum auxiliary naturals (`[50, 500]` aa via `is_valid_synthetic_seq`),
    preserving per-stratum mining caps (`DarkMatter_Metagenomic`, `Pre2021_InDist`, `Post2021_Temporal`, `Excised_Domains`).
    """
    if aux_nat_fasta is None or not aux_nat_fasta.is_file():
        return {}
    from grand_pooled_benchmark import extract_stratum

    seen_global: set[str] = set(extra_seen) if extra_seen is not None else set()
    by_stratum: Dict[str, List[str]] = defaultdict(list)
    for hdr, seq in parse_fasta(aux_nat_fasta):
        if is_valid_synthetic_seq(seq) and seq not in seen_global:
            seen_global.add(seq)
            st = extract_stratum(hdr)
            by_stratum[st].append(seq)

    ordered_keys = [s for s in V26_AUX_NAT_STRATA_ORDER if s in by_stratum] + sorted(
        s for s in by_stratum if s not in V26_AUX_NAT_STRATA_ORDER
    )
    out: Dict[str, base.AuxNatStratumPool] = {}
    for st in ordered_keys:
        s_list = by_stratum[st]
        cap_st = int(caps_by_stratum.get(st, fallback_cap))
        if not s_list or cap_st <= 0:
            continue
        out[st] = base.AuxNatStratumPool(stratum=st, mined_cap_full=cap_st, seqs=s_list)
        print(
            f"  [AuxNatMineV26] {st:<24}: {len(s_list)} disjoint <25%-ID naturals (v26_full_cap={cap_st})",
            flush=True,
        )
    return out


@dataclass
class Wave6CellPool:
    cname: str
    arch: str
    conditioning: str
    mined_cap_full: int
    mine_seqs: List[str]


def compute_v26_syn_cell_budgets(
    w55_avail_by_cell: Dict[str, int],
    w6_avail_by_cell: Dict[str, int],
    anchor_counts_by_cell: Dict[str, int],
    fold_scale: float,
    total_caps_full: Dict[str, int] = DEFAULT_V26_SYN_CELL_TOTAL_CAPS_FULL,
    w55_oob_frac: float = 0.06,
    w6_oob_frac: float = 0.05,
    w6_oob_cap: int = 60,
    w6_cli_cap_per_cell: int = 0,
) -> Tuple[Dict[str, int], Dict[str, int]]:
    """Allocate Option 5A difficulty-tiered per-cell caps across W5.5 + Wave-6 so Fold-0 hits ~50:50 Nat:Syn.

    For each cell `c`:
      - Total budget `B = round(total_caps_full[c] * fold_scale)`
      - Remaining synthetic budget above Part-B anchor: `rem = max(0, B - anchor_counts_by_cell.get(c, 0))`
      - When BOTH W5.5 and Wave-6 are present for `c`, splits `rem` 50/50 across W5.5 and Wave-6,
        backfilling any unused remainder from the other pool so neither wave is needlessly starved.
    """
    w55_caps: Dict[str, int] = {}
    w6_caps: Dict[str, int] = {}
    all_cells = sorted(set(w55_avail_by_cell.keys()) | set(w6_avail_by_cell.keys()))
    for c in all_cells:
        raw55 = int(w55_avail_by_cell.get(c, 0))
        raw6 = int(w6_avail_by_cell.get(c, 0))
        eff55 = max(0, raw55 - (min(max(1, int(round(w55_oob_frac * raw55))), raw55 - 1) if raw55 >= 5 and w55_oob_frac > 0 else 0))
        eff6 = max(0, raw6 - (min(w6_oob_cap, max(1, int(round(w6_oob_frac * raw6))), raw6 - 1) if raw6 >= 10 and w55_oob_frac > 0 else 0))
        if w6_cli_cap_per_cell > 0:
            eff6 = min(eff6, max(1, int(round(w6_cli_cap_per_cell * fold_scale))))

        if c in total_caps_full:
            tot_b = max(1, int(round(total_caps_full[c] * fold_scale)))
            rem_b = max(0, tot_b - int(anchor_counts_by_cell.get(c, 0)))
        else:
            rem_b = eff55 + eff6

        if eff55 > 0 and eff6 > 0:
            half = rem_b // 2
            c55 = min(eff55, half)
            c6 = min(eff6, rem_b - c55)
            rem_left = rem_b - (c55 + c6)
            if rem_left > 0:
                add55 = min(eff55 - c55, rem_left)
                c55 += add55
                rem_left -= add55
            if rem_left > 0:
                add6 = min(eff6 - c6, rem_left)
                c6 += add6
        elif eff55 > 0:
            c55 = min(eff55, rem_b)
            c6 = 0
        else:
            c55 = 0
            c6 = min(eff6, rem_b)

        if raw55 > 0:
            w55_caps[c] = int(c55)
        if raw6 > 0:
            w6_caps[c] = int(c6)
    return w55_caps, w6_caps


def resolve_wave6_dir(wave6_arg: Optional[str]) -> Optional[Path]:
    """Resolve optional `--wave6-dir` (default `sequences_wave6_filtered` if present & non-empty)."""
    if wave6_arg is not None and wave6_arg.strip() == "":
        return None
    if wave6_arg is None:
        cands = [
            REPO_ROOT / "sequences_wave6_filtered",
            REPO_ROOT / "round2" / "sequences_wave6_filtered",
        ]
    else:
        p = Path(wave6_arg)
        if p.is_absolute():
            cands = [p]
        else:
            cands = [REPO_ROOT / p, REPO_ROOT / "round2" / p]
    for c in cands:
        if c.is_dir() and any(c.glob("*.fasta")):
            return c
    return None


def _resolve_wave6_cell_name(raw_tag: str, cells: Dict[str, base.CellSeqData]) -> Optional[str]:
    t = raw_tag.strip()
    if t.lower().startswith("w6_"):
        t = t[3:]
    elif t.lower().startswith("w55_"):
        t = t[4:]
    if t in cells:
        return t
    if t in WAVE6_STEM_ALIASES and WAVE6_STEM_ALIASES[t] in cells:
        return WAVE6_STEM_ALIASES[t]
    low_map = {k.lower(): k for k in cells}
    if t.lower() in low_map:
        return low_map[t.lower()]
    if t.lower() in WAVE6_STEM_ALIASES and WAVE6_STEM_ALIASES[t.lower()] in cells:
        return WAVE6_STEM_ALIASES[t.lower()]
    return None


def load_wave6_training_pool(
    wave6_dir: Optional[Path],
    cells: Dict[str, base.CellSeqData],
    cap_per_cell: int = 0,
    extra_seen: Optional[Iterable[str]] = None,
) -> Dict[str, Wave6CellPool]:
    """Load optional `<25%-ID` Wave-6 synthetic FASTAs (`w6_<cell>.fasta`) strictly for v2.6 training.
    Deduplicates against `extra_seen` (12k naturals + 31 Part-B cells + Wave-5.5 mine & holdout + aux naturals).
    """
    if wave6_dir is None or not wave6_dir.is_dir():
        return {}
    fasta_files = sorted(f for f in wave6_dir.glob("*.fasta") if f.is_file())
    if not fasta_files:
        return {}

    seen_global: set[str] = set(extra_seen) if extra_seen is not None else set()
    for cd in cells.values():
        seen_global.update(cd.seqs)

    cell_tag_re = re.compile(r"(?:^|\s)cell=([^\s]+)")
    by_cname: Dict[str, List[str]] = defaultdict(list)

    for fpath in fasta_files:
        stem_cname = _resolve_wave6_cell_name(fpath.stem, cells)
        for hdr, seq in parse_fasta(fpath):
            if not is_valid_synthetic_seq(seq) or seq in seen_global:
                continue
            cname = stem_cname
            if cname is None:
                m = cell_tag_re.search(hdr)
                if m:
                    cname = _resolve_wave6_cell_name(m.group(1), cells)
            if cname is None:
                raise ValueError(
                    f"Wave-6 FASTA {fpath.name} could not be mapped to any canonical Part-B cell; "
                    f"expected w6_<cell>.fasta or cell=<name> in {sorted(cells.keys())}"
                )
            seen_global.add(seq)
            by_cname[cname].append(seq)

    out: Dict[str, Wave6CellPool] = {}
    for cname in [c for c in cells if c in by_cname]:
        s_list = by_cname[cname]
        if not s_list:
            continue
        sp = cells[cname].spec
        full_cap = len(s_list) if cap_per_cell <= 0 else min(len(s_list), int(cap_per_cell))
        out[cname] = Wave6CellPool(
            cname=cname,
            arch=sp.arch,
            conditioning=sp.conditioning,
            mined_cap_full=full_cap,
            mine_seqs=s_list,
        )
        print(
            f"  [Wave6Train] {cname:<24} ({sp.arch}): {len(s_list)} fresh <25%-ID seqs (cap={full_cap})",
            flush=True,
        )
    return out


# =============================================================================
# 2. 24 GB VRAM-Safe CPU-Resident 158d Preprocessors & Mini-Batch Streamers
# =============================================================================

@torch.no_grad()
def fit_fold_preprocessor_cpu_tensors(
    cache: base.RawTokenCache,
    nat_train_indices: np.ndarray,
    embs_trim_all: np.ndarray,
    train_all_indices: np.ndarray,
    target_indices: np.ndarray,
    device: str = "cuda",
) -> Tuple[base.FoldTokenPreprocessor, torch.Tensor, torch.Tensor]:
    """Exact VRAM-safe twin of `base.fit_fold_preprocessor_and_build_tensors`:
    fits `FoldTokenPreprocessor` on `device` (`< 0.5 GB` VRAM), and materializes `out_feats` (`float16`)
    and `out_mask` (`bool`) in **CPU RAM** so 115k+ views never allocate 18 GB on a 24 GB GPU!
    """
    prep = base.FoldTokenPreprocessor(n_pcs=64, d_emb=D_EMB, d_tok=D_TOK).to(device)
    nat_tr_t = torch.tensor(nat_train_indices, dtype=torch.long)

    cnt_fold = cache.nat_aa_cnt[nat_tr_t].sum(dim=0).clamp(min=1.0).unsqueeze(1)
    mu24_cpu = cache.nat_aa_sum24[nat_tr_t].sum(dim=0) / cnt_fold
    mu33_cpu = cache.nat_aa_sum33[nat_tr_t].sum(dim=0) / cnt_fold
    prep.mu_24.copy_(mu24_cpu.to(device))
    prep.mu_33.copy_(mu33_cpu.to(device))

    s24 = cache.nat_tok_sample24[nat_tr_t].reshape(-1, D_EMB).to(device, non_blocking=True).float()
    s33 = cache.nat_tok_sample33[nat_tr_t].reshape(-1, D_EMB).to(device, non_blocking=True).float()
    saa = cache.nat_tok_sample_aa[nat_tr_t].reshape(-1).to(device, non_blocking=True).long()
    valid = saa >= 0
    s24_c = s24[valid] - prep.mu_24[saa[valid]]
    s33_c = s33[valid] - prep.mu_33[saa[valid]]

    def _fit_exact_pca_gpu(X_tok: torch.Tensor, n_comp: int = 64) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean_v = X_tok.mean(dim=0)
        Xc = X_tok - mean_v.unsqueeze(0)
        cov = (Xc.T @ Xc) / max(1, Xc.size(0) - 1)
        evals, evecs = torch.linalg.eigh(cov)
        W = evecs[:, -n_comp:].flip(1).contiguous()
        var = evals[-n_comp:].flip(0).clamp(min=0.0)
        max_idx = torch.argmax(torch.abs(W), dim=0)
        signs = torch.sign(W[max_idx, torch.arange(n_comp, device=W.device)])
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        W = W * signs.unsqueeze(0)
        return mean_v, W, torch.sqrt(var + 1e-6)

    m24, w24, sd24 = _fit_exact_pca_gpu(s24_c, n_comp=64)
    m33, w33, sd33 = _fit_exact_pca_gpu(s33_c, n_comp=64)
    prep.M24.copy_(m24)
    prep.W24.copy_(w24)
    prep.SD24.copy_(sd24)
    prep.M33.copy_(m33)
    prep.W33.copy_(w33)
    prep.SD33.copy_(sd33)
    del s24, s33, saa, s24_c, s33_c

    emb_tr = embs_trim_all[train_all_indices]
    prep.emb_mean.copy_(torch.tensor(emb_tr.mean(axis=0), dtype=torch.float32, device=device))
    prep.emb_std.copy_(torch.tensor(emb_tr.std(axis=0) + 1e-6, dtype=torch.float32, device=device))

    B24_g = cache.B24.to(device)
    B33_g = cache.B33.to(device)
    B24_W24 = B24_g.T @ prep.W24
    B33_W33 = B33_g.T @ prep.W33
    B24_B33 = B24_g.T @ B33_g

    shift24_aa = prep.mu_24 + prep.M24.unsqueeze(0)
    shift33_aa = prep.mu_33 + prep.M33.unsqueeze(0)

    shift24_in_B = shift24_aa @ B24_g
    shift24_orth = shift24_aa - shift24_in_B @ B24_g.T
    shift24_orth_sq = torch.sum(shift24_orth ** 2, dim=-1)
    shift24_orth_W = shift24_orth @ prep.W24

    shift33_in_B = shift33_aa @ B33_g
    shift33_orth = shift33_aa - shift33_in_B @ B33_g.T
    shift33_orth_sq = torch.sum(shift33_orth ** 2, dim=-1)
    shift33_orth_W = shift33_orth @ prep.W33

    mu24_in_B = prep.mu_24 @ B24_g
    mu24_orth = prep.mu_24 - mu24_in_B @ B24_g.T
    mu24_orth_sq = torch.sum(mu24_orth ** 2, dim=-1)

    mu33_in_B = prep.mu_33 @ B33_g
    mu33_orth = prep.mu_33 - mu33_in_B @ B33_g.T
    mu33_orth_sq = torch.sum(mu33_orth ** 2, dim=-1)
    mu24_mu33_orth_dot = mu24_orth @ mu33_orth.T
    mu33_diff_orth_sq = torch.sum((mu33_orth.unsqueeze(1) - mu33_orth.unsqueeze(0)) ** 2, dim=-1)

    def _chunk_f158_exact(idx_arr: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        has2 = m[:, 1]
        delta33[:, 0, 0] = torch.where(has2, delta33[:, 1, 0], torch.zeros_like(delta33[:, 0, 0]))

        act_lp = lp20.gather(-1, aa.unsqueeze(-1))
        max_lp = lp20.max(dim=-1, keepdim=True).values
        margin_lp = act_lp - max_lp
        ent_lp = -torch.sum(p20 * lp20, dim=-1, keepdim=True)
        rank_mass = torch.sum(p20 * (lp20 > act_lp).float(), dim=-1, keepdim=True)

        f = torch.cat(
            [
                proj24, proj33, lp20 / 5.0, act_lp / 3.0, margin_lp / 3.0,
                ent_lp / 2.5, rank_mass, off24, off33, norm24, norm33, cos24_33, delta33,
            ],
            dim=-1,
        )
        return f, aa, m

    f158_sum = torch.zeros((20, D_TOK), device=device, dtype=torch.float64)
    f158_cnt = torch.zeros(20, device=device, dtype=torch.float64)
    for st_i in range(0, len(nat_train_indices), 512):
        f_b, aa_b, m_b = _chunk_f158_exact(nat_train_indices[st_i : st_i + 512])
        flat_m = m_b.reshape(-1)
        flat_aa = aa_b.reshape(-1)[flat_m]
        f158_sum.index_add_(0, flat_aa, f_b.reshape(-1, D_TOK)[flat_m].double())
        f158_cnt.index_add_(0, flat_aa, torch.ones_like(flat_aa, dtype=torch.float64))

    mu_f158 = (f158_sum / f158_cnt.clamp(min=1.0).unsqueeze(1)).float()
    prep.mu_f158.copy_(mu_f158)

    n_tgt = len(target_indices)
    out_feats_cpu = torch.zeros((n_tgt, L_MAX_TRIM, D_TOK), device="cpu", dtype=torch.float16)
    out_mask_cpu = torch.zeros((n_tgt, L_MAX_TRIM), device="cpu", dtype=torch.bool)
    for st_i in range(0, n_tgt, 512):
        en_i = min(n_tgt, st_i + 512)
        f_b, aa_b, m_b = _chunk_f158_exact(target_indices[st_i:en_i])
        f_b = torch.where(m_b.unsqueeze(-1), f_b - mu_f158[aa_b], torch.zeros_like(f_b))
        out_feats_cpu[st_i:en_i] = f_b.half().cpu()
        out_mask_cpu[st_i:en_i] = m_b.cpu()

    return prep, out_feats_cpu, out_mask_cpu


@torch.no_grad()
def fit_v26_fold_preprocessor_and_tensors(
    cache: base.RawTokenCache,
    nat_train_indices: np.ndarray,
    embs_trim_all: np.ndarray,
    train_all_indices: np.ndarray,
    target_indices: np.ndarray,
    device: str = "cuda",
    keep_on_cpu: bool = True,
) -> Tuple[base.FoldTokenPreprocessor, torch.Tensor, torch.Tensor]:
    """VRAM-safe v2.6 in-span 158d preprocessor (`B24 == B33` for exact `DiffFoldTokenPreprocessor` parity).
    By default (`keep_on_cpu=True`), materializes `out_feats` (`float16`) and `out_mask` (`bool`) in CPU RAM
    while computing chunks on `device`, cutting 115k-view Stage-A GPU memory from ~18 GB to < 1.5 GB!
    """
    prep = base.FoldTokenPreprocessor(n_pcs=64, d_emb=D_EMB, d_tok=D_TOK).to(device)
    nat_tr_t = torch.tensor(nat_train_indices, dtype=torch.long)

    B24_g = cache.B24.to(device).float()
    B33_g = cache.B33.to(device).float()

    cnt_fold = cache.nat_aa_cnt[nat_tr_t].sum(dim=0).clamp(min=1.0).unsqueeze(1)
    mu24_raw = (cache.nat_aa_sum24[nat_tr_t].sum(dim=0) / cnt_fold).to(device).float()
    mu33_raw = (cache.nat_aa_sum33[nat_tr_t].sum(dim=0) / cnt_fold).to(device).float()
    mu24_in_B = mu24_raw @ B24_g
    mu33_in_B = mu33_raw @ B33_g
    prep.mu_24.copy_(mu24_in_B @ B24_g.T)
    prep.mu_33.copy_(mu33_in_B @ B33_g.T)

    s24 = cache.nat_tok_sample24[nat_tr_t].reshape(-1, D_EMB).to(device, non_blocking=True).float()
    s33 = cache.nat_tok_sample33[nat_tr_t].reshape(-1, D_EMB).to(device, non_blocking=True).float()
    saa = cache.nat_tok_sample_aa[nat_tr_t].reshape(-1).to(device, non_blocking=True).long()
    valid = saa >= 0
    u24 = (s24[valid] @ B24_g) - mu24_in_B[saa[valid]]
    u33 = (s33[valid] @ B33_g) - mu33_in_B[saa[valid]]

    def _fit_in_span_pca(
        U_tok: torch.Tensor, B_mat: torch.Tensor, n_comp: int = 64
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean_u = U_tok.mean(dim=0)
        Uc = U_tok - mean_u.unsqueeze(0)
        K_dim = U_tok.size(1)
        cov = (Uc.T @ Uc) / max(1, Uc.size(0) - 1)
        evals, evecs = torch.linalg.eigh(cov)
        take = min(n_comp, K_dim)
        V_k = evecs[:, -take:].flip(1).contiguous()
        var = evals[-take:].flip(0).clamp(min=0.0)
        W_full = B_mat @ V_k
        max_idx = torch.argmax(torch.abs(W_full), dim=0)
        signs = torch.sign(W_full[max_idx, torch.arange(take, device=W_full.device)])
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        W_full = W_full * signs.unsqueeze(0)
        V_k = V_k * signs.unsqueeze(0)
        sd = torch.sqrt(var + 1e-6)
        if take < n_comp:
            W_pad = torch.zeros((B_mat.size(0), n_comp), device=B_mat.device, dtype=torch.float32)
            W_pad[:, :take] = W_full
            V_pad = torch.zeros((K_dim, n_comp), device=B_mat.device, dtype=torch.float32)
            V_pad[:, :take] = V_k
            sd_pad = torch.ones(n_comp, device=B_mat.device, dtype=torch.float32)
            sd_pad[:take] = sd
            return mean_u @ B_mat.T, W_pad, V_pad, sd_pad
        return mean_u @ B_mat.T, W_full, V_k, sd

    m24, w24, v24_k, sd24 = _fit_in_span_pca(u24, B24_g, n_comp=64)
    m33, w33, v33_k, sd33 = _fit_in_span_pca(u33, B33_g, n_comp=64)
    prep.M24.copy_(m24)
    prep.W24.copy_(w24)
    prep.SD24.copy_(sd24)
    prep.M33.copy_(m33)
    prep.W33.copy_(w33)
    prep.SD33.copy_(sd33)
    del s24, s33, saa, u24, u33

    emb_tr = embs_trim_all[train_all_indices]
    prep.emb_mean.copy_(torch.tensor(emb_tr.mean(axis=0), dtype=torch.float32, device=device))
    prep.emb_std.copy_(torch.tensor(emb_tr.std(axis=0) + 1e-6, dtype=torch.float32, device=device))

    shift24_in_B = (prep.mu_24 + prep.M24.unsqueeze(0)) @ B24_g
    shift33_in_B = (prep.mu_33 + prep.M33.unsqueeze(0)) @ B33_g
    B24_B33 = B24_g.T @ B33_g

    def _chunk_f158(idx_arr: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        eps = 1e-8
        idx_t = torch.tensor(idx_arr, dtype=torch.long)
        c24 = cache.coef24_cpu[idx_t].to(device, non_blocking=True).float()
        r24_sq = cache.res24_sq_cpu[idx_t].to(device, non_blocking=True).float()
        c33 = cache.coef33_cpu[idx_t].to(device, non_blocking=True).float()
        r33_sq = cache.res33_sq_cpu[idx_t].to(device, non_blocking=True).float()
        d24_33_orth = cache.dot24_33_cpu[idx_t].to(device, non_blocking=True).float()
        st33_orth_sq = cache.step33_sq_cpu[idx_t].to(device, non_blocking=True).float()
        lp20 = cache.lp20_cpu[idx_t].to(device, non_blocking=True).float()
        aa = cache.aa_cpu[idx_t].to(device, non_blocking=True).long()
        m = cache.mask_cpu[idx_t].to(device, non_blocking=True)
        p20 = torch.exp(lp20)

        c24_m_B = c24 - shift24_in_B[aa]
        proj24_raw = c24_m_B @ v24_k
        proj24 = proj24_raw / prep.SD24
        off24_sq = (torch.sum(c24_m_B ** 2, dim=-1) - torch.sum(proj24_raw ** 2, dim=-1)).clamp(min=0.0) + r24_sq
        off24 = torch.sqrt(off24_sq + eps).unsqueeze(-1) / 20.0

        c33_m_B = c33 - shift33_in_B[aa]
        proj33_raw = c33_m_B @ v33_k
        proj33 = proj33_raw / prep.SD33
        off33_sq = (torch.sum(c33_m_B ** 2, dim=-1) - torch.sum(proj33_raw ** 2, dim=-1)).clamp(min=0.0) + r33_sq
        off33 = torch.sqrt(off33_sq + eps).unsqueeze(-1) / 20.0

        c24_B = c24 - mu24_in_B[aa]
        c33_B = c33 - mu33_in_B[aa]
        n24_raw = torch.sqrt(torch.sum(c24_B ** 2, dim=-1) + r24_sq + eps)
        n33_raw = torch.sqrt(torch.sum(c33_B ** 2, dim=-1) + r33_sq + eps)
        norm24 = (n24_raw / 25.0).unsqueeze(-1)
        norm33 = (n33_raw / 25.0).unsqueeze(-1)

        dot_tot = torch.sum((c24_B @ B24_B33) * c33_B, dim=-1) + d24_33_orth
        cos24_33 = (dot_tot / (n24_raw * n33_raw)).clamp(-1.0, 1.0).unsqueeze(-1)

        delta33 = torch.zeros((c24.size(0), c24.size(1), 1), device=device, dtype=torch.float32)
        diff_B_sq = torch.sum((c33_B[:, 1:] - c33_B[:, :-1]) ** 2, dim=-1)
        step_val = torch.sqrt((diff_B_sq + st33_orth_sq[:, 1:]).clamp(min=0.0) + eps) / 25.0
        valid_pair = (m[:, 1:] & m[:, :-1]).float()
        step_clean = step_val * valid_pair
        delta33[:, 1:, 0] = step_clean
        delta33[:, 0, 0] = step_clean[:, 0]

        act_lp = lp20.gather(-1, aa.unsqueeze(-1))
        max_lp = lp20.max(dim=-1, keepdim=True).values
        margin_lp = act_lp - max_lp
        ent_lp = -torch.sum(p20 * lp20, dim=-1, keepdim=True)
        rank_mass = torch.sum(p20 * (lp20 > act_lp).float(), dim=-1, keepdim=True)

        f = torch.cat(
            [
                proj24, proj33, lp20 / 5.0, act_lp / 3.0, margin_lp / 3.0,
                ent_lp / 2.5, rank_mass, off24, off33, norm24, norm33, cos24_33, delta33,
            ],
            dim=-1,
        )
        return f, aa, m

    f158_sum = torch.zeros((20, D_TOK), device=device, dtype=torch.float64)
    f158_cnt = torch.zeros(20, device=device, dtype=torch.float64)
    for st_i in range(0, len(nat_train_indices), 512):
        f_b, aa_b, m_b = _chunk_f158(nat_train_indices[st_i : st_i + 512])
        flat_m = m_b.reshape(-1)
        f158_sum.index_add_(0, aa_b.reshape(-1)[flat_m], f_b.reshape(-1, D_TOK)[flat_m].double())
        f158_cnt.index_add_(0, aa_b.reshape(-1)[flat_m], torch.ones_like(aa_b.reshape(-1)[flat_m], dtype=torch.float64))

    mu_f158 = (f158_sum / f158_cnt.clamp(min=1.0).unsqueeze(1)).float()
    prep.mu_f158.copy_(mu_f158)

    tgt_dev = "cpu" if keep_on_cpu else device
    n_tgt = len(target_indices)
    out_feats = torch.zeros((n_tgt, L_MAX_TRIM, D_TOK), device=tgt_dev, dtype=torch.float16)
    out_mask = torch.zeros((n_tgt, L_MAX_TRIM), device=tgt_dev, dtype=torch.bool)
    for st_i in range(0, n_tgt, 512):
        en_i = min(n_tgt, st_i + 512)
        f_b, aa_b, m_b = _chunk_f158(target_indices[st_i:en_i])
        f_b = torch.where(m_b.unsqueeze(-1), f_b - mu_f158[aa_b], torch.zeros_like(f_b))
        out_feats[st_i:en_i] = f_b.half().to(tgt_dev)
        out_mask[st_i:en_i] = m_b.to(tgt_dev)

    return prep, out_feats, out_mask


@torch.no_grad()
def predict_logits_cpu_stream(
    net: nn.Module,
    tok_feats: torch.Tensor,
    tok_mask: torch.Tensor,
    x_global: Optional[torch.Tensor] = None,
    slots: Optional[torch.Tensor | np.ndarray] = None,
    batch_size: int = 512,
    device: Optional[str | torch.device] = None,
) -> np.ndarray:
    """Stream mini-batches from CPU `float16` (or GPU) tensors onto `net`'s device for `< 200 MB` VRAM eval."""
    net.eval()
    if device is None:
        device = next(net.parameters()).device
    dev_t = torch.device(device)
    src_dev = tok_feats.device

    if slots is None:
        slots_t: Optional[torch.Tensor] = None
        n_tot = int(tok_feats.size(0))
    else:
        slots_t = torch.as_tensor(slots, dtype=torch.long, device=src_dev)
        n_tot = int(slots_t.numel())
    if n_tot == 0:
        return np.empty(0, dtype=np.float32)

    out_logits = []
    for b_st in range(0, n_tot, batch_size):
        b_en = min(n_tot, b_st + batch_size)
        idx = slots_t[b_st:b_en] if slots_t is not None else slice(b_st, b_en)
        bx = tok_feats[idx].to(device=dev_t, dtype=torch.float32, non_blocking=True)
        bm = tok_mask[idx].to(device=dev_t, non_blocking=True)
        bg = (
            x_global[idx].to(device=dev_t, dtype=torch.float32, non_blocking=True)
            if x_global is not None
            else None
        )
        s_seq, _, _ = net(bx, bm, bg)
        out_logits.append(s_seq.float().cpu().numpy())
    return np.concatenate(out_logits)


_V26_INIT_LOCK = threading.Lock()


def train_pertoken_detector_cpu_stream(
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
    train_slots: Optional[torch.Tensor | np.ndarray] = None,
    device: Optional[str | torch.device] = None,
) -> base.PerTokenDetector:
    """VRAM-safe CPU-streaming twin of `base.train_pertoken_detector` for `v21_fused`, OOB teachers, and `v22_posneg_scr`."""
    dev_t = torch.device(device) if device is not None else tok_feats_tr.device
    src_dev = tok_feats_tr.device

    with _V26_INIT_LOCK:
        if dev_t.type == "cuda":
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                net_cpu = base.PerTokenDetector(
                    d_in=D_TOK,
                    d_global=x_global_tr.size(1) if x_global_tr is not None else 0,
                    d_model=128,
                    n_heads=4,
                    dropout=0.25,
                )
        else:
            torch.manual_seed(seed)
            net_cpu = base.PerTokenDetector(
                d_in=D_TOK,
                d_global=x_global_tr.size(1) if x_global_tr is not None else 0,
                d_model=128,
                n_heads=4,
                dropout=0.25,
            )
    net = net_cpu.to(dev_t)
    if dev_t.type == "cuda":
        dev_idx = dev_t.index if dev_t.index is not None else torch.cuda.current_device()
        torch.cuda.default_generators[dev_idx].manual_seed(seed)
    perm_gen = torch.Generator(device=dev_t)
    perm_gen.manual_seed(seed + 1009)
    net.global_drop_prob = float(global_drop_prob)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    y_t = torch.tensor(y_tr, device=dev_t, dtype=torch.float32)
    w_t = torch.tensor(sample_weights, device=dev_t, dtype=torch.float32) if sample_weights is not None else None
    n_tr = len(y_tr)
    slots_src = torch.as_tensor(train_slots, dtype=torch.long, device=src_dev) if train_slots is not None else None
    if slots_src is not None and int(slots_src.numel()) != n_tr:
        raise ValueError(f"train_slots length ({slots_src.numel()}) != len(y_tr) ({n_tr})")

    ep_sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    net.train()
    for _ep in range(epochs):
        perm_dev = torch.randperm(n_tr, generator=perm_gen, device=dev_t)
        perm_src = perm_dev.to(src_dev) if src_dev != dev_t else perm_dev
        for b_st in range(0, n_tr, batch_size):
            sel_dev = perm_dev[b_st : b_st + batch_size]
            sel_src = perm_src[b_st : b_st + batch_size]
            row_idx = slots_src[sel_src] if slots_src is not None else sel_src
            bx = tok_feats_tr[row_idx].to(device=dev_t, dtype=torch.float32, non_blocking=True)
            bm = tok_mask_tr[row_idx].to(device=dev_t, non_blocking=True)
            bg = (
                x_global_tr[row_idx].to(device=dev_t, dtype=torch.float32, non_blocking=True)
                if x_global_tr is not None
                else None
            )
            by = y_t[sel_dev]

            opt.zero_grad(set_to_none=True)
            s_seq, _, s_tok = net(bx, bm, bg)
            lengths = bm.sum(dim=1).clamp(min=1).float()
            s_tok_mean = (s_tok * bm.float()).sum(dim=1) / lengths
            if w_t is None:
                loss = F.binary_cross_entropy_with_logits(s_seq, by) + 0.25 * F.binary_cross_entropy_with_logits(
                    s_tok_mean, by
                )
            else:
                bw = w_t[sel_dev]
                per_ex = F.binary_cross_entropy_with_logits(
                    s_seq, by, reduction="none"
                ) + 0.25 * F.binary_cross_entropy_with_logits(s_tok_mean, by, reduction="none")
                loss = (per_ex * bw).sum() / bw.sum().clamp(min=1e-6)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        ep_sched.step()

    net.eval()
    return net


def train_v26_uncapped_head(
    tok_feats: torch.Tensor,
    tok_mask: torch.Tensor,
    x_global: torch.Tensor,
    labels: np.ndarray,
    train_slots: torch.Tensor | np.ndarray,
    sample_weights: Optional[np.ndarray] = None,
    epochs: int = 5,
    batch_size: int = 256,
    lr: float = 1.2e-3,
    token_wd: float = 3e-2,
    global_wd: float = 8e-2,
    global_drop_prob: float = 0.55,
    tail_weight: float = 0.60,
    label_smooth: float = 0.02,
    nat_quantile: float = 0.985,
    syn_margin: float = 0.80,
    nat_buf: float = 0.60,
    nat_tail_mult: float = 3.5,
    device: Optional[str | torch.device] = None,
    seed: int = SEED,
) -> Tuple[UncappedPerTokenDetector, float]:
    """VRAM-safe `UncappedPerTokenDetector` trainer supporting CPU-resident `tok_feats` (`float16`)
    with bit-for-bit (`0.0` diff) numerical parity against GPU-resident `v24`/`v25` head training!
    """
    dev_t = torch.device(device) if device is not None else tok_feats.device
    src_dev = tok_feats.device

    torch.manual_seed(seed)
    if dev_t.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.RandomState(seed)

    net = UncappedPerTokenDetector(
        d_in=tok_feats.size(-1),
        d_global=x_global.size(-1),
        d_model=128,
        n_heads=4,
        dropout=0.25,
        global_drop_prob=global_drop_prob,
    ).to(dev_t)

    tok_params = net.token_parameter_list(include_global_proj=False)
    glob_params = list(net.global_proj.parameters()) if net.global_proj is not None else []
    param_groups = [{"params": tok_params, "lr": lr, "weight_decay": token_wd}]
    if glob_params:
        param_groups.append({"params": glob_params, "lr": lr * 0.5, "weight_decay": global_wd})

    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.15)

    slots_src = torch.as_tensor(train_slots, dtype=torch.long, device=src_dev)
    N = int(slots_src.numel())
    y_t = torch.tensor(labels, device=dev_t, dtype=torch.float32)
    w_t = torch.tensor(sample_weights, device=dev_t, dtype=torch.float32) if sample_weights is not None else None
    tracker = RunningNatQuantileTracker(maxlen=2048, quantile=nat_quantile, init_tau=1.5)

    net.train()
    for _ep in range(epochs):
        perm_np = rng.permutation(N)
        perm_dev = torch.from_numpy(perm_np).to(device=dev_t, dtype=torch.long)
        perm_src = perm_dev if src_dev == dev_t else torch.from_numpy(perm_np).to(device=src_dev, dtype=torch.long)
        for st in range(0, N, batch_size):
            sel_dev = perm_dev[st : st + batch_size]
            sel_src = perm_src[st : st + batch_size]
            rows = slots_src[sel_src]
            bx = tok_feats[rows].to(device=dev_t, dtype=torch.float32, non_blocking=True)
            bm = tok_mask[rows].to(device=dev_t, non_blocking=True)
            bg = x_global[rows].to(device=dev_t, dtype=torch.float32, non_blocking=True)
            by = y_t[sel_dev]
            bw = w_t[sel_dev] if w_t is not None else None

            opt.zero_grad(set_to_none=True)
            s_seq, _, s_tok = net(bx, bm, bg)
            lengths = bm.sum(dim=1).clamp(min=1).float()
            s_tok_mean = (s_tok * bm.float()).sum(dim=1) / lengths

            tracker.record_microbatch_detached(s_seq, by)
            loss = compute_v24_tail_loss(
                s_seq,
                s_tok_mean,
                by,
                tau_nat=tracker.tau,
                sample_weights=bw,
                label_smooth=label_smooth,
                tail_weight=tail_weight,
                syn_margin=syn_margin,
                nat_buf=nat_buf,
                nat_tail_mult=nat_tail_mult,
            )
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            tracker.step_update()
        sched.step()

    net.eval()
    return net, tracker.tau


# =============================================================================
# 3. Unbottlenecked 4-Stratum + Uncapped W5.5/W6 Split & Disjoint OOB Val Builder
# =============================================================================

@dataclass
class V26ExpandedSplitBundle:
    v22_pn_slots: np.ndarray
    v22_pn_labels: np.ndarray
    v22_pn_weights: np.ndarray
    v26_pn_slots: np.ndarray
    v26_pn_labels: np.ndarray
    v26_pn_weights: np.ndarray
    oob_val_nat_global: np.ndarray
    oob_val_syn_global: np.ndarray
    oob_val_syn_cell_ids: np.ndarray
    n_mined_w55_v22: int
    n_mined_aux_nat_v22: int
    n_mined_w55_v26: int
    n_mined_w6_v26: int
    n_mined_aux_nat_v26: int
    n_total_neg_canon_v26: int
    n_neg_above_q985_v26: int
    per_stratum_mined_nat_v26: Dict[str, int]
    per_cell_mined_w55_v26: Dict[str, int]
    per_cell_mined_w6_v26: Dict[str, int]
    thr_oob_q75: float
    thr_oob_q985: float
    thr_oob_q99: float
    thr_oob_q997: float


def build_v26_expanded_posneg_and_oob_split(
    union_tok_cpu: torch.Tensor,
    union_mask_cpu: torch.Tensor,
    emb_u_cpu: torch.Tensor,
    slot_of_global: np.ndarray,
    nat_tr_global: np.ndarray,
    anchor_syn_global: np.ndarray,
    unselected_partb_tr_by_cell: Dict[str, np.ndarray],
    net_teacher: base.PerTokenDetector,
    w55_elig_v22: Dict[str, Tuple[np.ndarray, int]],
    aux_elig_v22: Optional[Dict[str, Tuple[np.ndarray, int]]],
    w55_elig_v26: Dict[str, Tuple[np.ndarray, int]],
    wave6_elig_v26: Dict[str, Tuple[np.ndarray, int]],
    aux_elig_v26: Optional[Dict[str, Tuple[np.ndarray, int]]],
    crop_view_of: Optional[np.ndarray],
    args: argparse.Namespace,
    device: str = "cuda",
    seed: int = SEED,
) -> V26ExpandedSplitBundle:
    """Build BOTH:
      (a) Exact baseline `v22_posneg_scr` split (`[q85, q99.5]` 2-stratum legacy caps + `margin=1.0` W5.5)
      (b) Expanded `v2.6` 4-stratum `[q75, q99.7]` (70% hard boundary + 30% clean `<q75` fill) + uncapped
          non-holdout W5.5 (`margin=2.5`) + optional Wave-6 split
      (c) Pre-carved, 100% disjoint OOB validation mini-set (`~4,000` 4-stratum aux naturals + `~2,200`
          unselected Part-B & pre-carved W5.5/W6 synthetics) with ZERO loss of benchmark training data!
    """
    rng_val = np.random.RandomState(seed + 1777)
    rng_v26 = np.random.RandomState(seed + 1901)

    # 1. Pre-carve unbiased disjoint OOB validation naturals across all available aux natural strata
    #    (equal 1:1:1:1 stratum balance across all 4 strata on real runs so `oob_nat_q99` matches `12k`!)
    val_nat_parts: List[np.ndarray] = []
    aux_mine_candidates_v26: Dict[str, Tuple[np.ndarray, int]] = {}
    if aux_elig_v26:
        nonempty_st = [st for st, (g_n, cap_n) in aux_elig_v26.items() if len(g_n) > 0 and cap_n > 0]
        want_per_st = max(1, int(round(float(args.oob_val_nat_size) / max(1, len(nonempty_st)))))
        avail_val_by_st: Dict[str, int] = {}
        for st, (g_n, cap_n) in aux_elig_v26.items():
            M_st = len(g_n)
            if M_st == 0 or cap_n <= 0:
                avail_val_by_st[st] = 0
            elif M_st > cap_n:
                avail_val_by_st[st] = min(want_per_st, M_st - cap_n, max(1, int(round(0.25 * M_st))))
            elif M_st >= 5:
                avail_val_by_st[st] = max(1, M_st // 5)
            else:
                avail_val_by_st[st] = 0

        pos_avails = [avail_val_by_st[st] for st in nonempty_st if avail_val_by_st.get(st, 0) > 0]
        balanced_cap = min(pos_avails) if (len(pos_avails) == len(nonempty_st) >= 2 and min(pos_avails) >= 250) else None

        for st, (g_n, cap_n) in aux_elig_v26.items():
            M_st = len(g_n)
            if M_st == 0 or cap_n <= 0:
                aux_mine_candidates_v26[st] = (np.empty(0, dtype=np.int64), 0)
                continue
            n_val_st = avail_val_by_st[st]
            if balanced_cap is not None:
                n_val_st = min(n_val_st, balanced_cap)
            if n_val_st > 0:
                perm_st = rng_val.permutation(M_st)
                val_nat_parts.append(g_n[np.sort(perm_st[:n_val_st])])
                rem_g = g_n[np.sort(perm_st[n_val_st:])]
            else:
                rem_g = g_n
            aux_mine_candidates_v26[st] = (rem_g, cap_n)

    nat_tr_for_v26 = nat_tr_global
    if val_nat_parts:
        oob_val_nat_global = np.concatenate(val_nat_parts)
    else:
        # Fallback only when --aux-natural-fasta is empty/absent: hold out 10% of nat_tr for OOB val
        n_fb = min(400, max(1, len(nat_tr_global) // 10)) if len(nat_tr_global) >= 4 else 0
        if n_fb > 0:
            p_fb = rng_val.permutation(len(nat_tr_global))
            oob_val_nat_global = nat_tr_global[np.sort(p_fb[:n_fb])]
            nat_tr_for_v26 = nat_tr_global[np.sort(p_fb[n_fb:])]
        else:
            oob_val_nat_global = np.empty(0, dtype=np.int64)

    # 2. Pre-carve disjoint OOB validation synthetics (unselected Part-B fold-train + small W5.5/W6 slice)
    val_syn_parts: List[np.ndarray] = []
    val_syn_cids: List[np.ndarray] = []
    next_cid = 0

    for cname in sorted(unselected_partb_tr_by_cell.keys()):
        rem_pb = unselected_partb_tr_by_cell[cname]
        if len(rem_pb) == 0:
            continue
        take_pb = min(len(rem_pb), max(1, int(args.oob_val_partb_per_cell)))
        pick_pb = rem_pb[np.sort(rng_val.choice(len(rem_pb), size=take_pb, replace=False))]
        val_syn_parts.append(pick_pb)
        val_syn_cids.append(np.full(len(pick_pb), next_cid, dtype=np.int32))
        next_cid += 1

    w55_mine_candidates_v26: Dict[str, Tuple[np.ndarray, int]] = {}
    w55_val_frac = float(args.oob_val_w55_frac)
    for cname, (g_w, cap_w) in w55_elig_v26.items():
        M_w = len(g_w)
        if M_w >= 5 and w55_val_frac > 0.0:
            n_vw = min(max(1, int(round(w55_val_frac * M_w))), M_w - 1)
            perm_w = rng_val.permutation(M_w)
            vw_g = g_w[np.sort(perm_w[:n_vw])]
            rem_w = g_w[np.sort(perm_w[n_vw:])]
            val_syn_parts.append(vw_g)
            val_syn_cids.append(np.full(len(vw_g), next_cid, dtype=np.int32))
            next_cid += 1
            w55_mine_candidates_v26[cname] = (rem_w, cap_w)
        else:
            w55_mine_candidates_v26[cname] = (g_w, cap_w)

    wave6_mine_candidates_v26: Dict[str, Tuple[np.ndarray, int]] = {}
    for cname, (g_6, cap_6) in wave6_elig_v26.items():
        M_6 = len(g_6)
        if M_6 >= 10 and w55_val_frac > 0.0:
            n_v6 = min(60, max(1, int(round(0.05 * M_6))), M_6 - 1)
            perm_6 = rng_val.permutation(M_6)
            v6_g = g_6[np.sort(perm_6[:n_v6])]
            rem_6 = g_6[np.sort(perm_6[n_v6:])]
            val_syn_parts.append(v6_g)
            val_syn_cids.append(np.full(len(v6_g), next_cid, dtype=np.int32))
            next_cid += 1
            wave6_mine_candidates_v26[cname] = (rem_6, cap_6)
        else:
            wave6_mine_candidates_v26[cname] = (g_6, cap_6)

    if val_syn_parts:
        oob_val_syn_global = np.concatenate(val_syn_parts)
        oob_val_syn_cell_ids = np.concatenate(val_syn_cids)
    else:
        oob_val_syn_global = np.empty(0, dtype=np.int64)
        oob_val_syn_cell_ids = np.empty(0, dtype=np.int32)

    # 3. Single shared 2-split leak-free OOB teacher pass (CPU-streamed, < 0.5 GB GPU VRAM!)
    all_w55_full: Dict[str, np.ndarray] = {}
    for d_w in (w55_elig_v22, w55_elig_v26):
        for c, (g_arr, _) in d_w.items():
            if len(g_arr) > 0 and c not in all_w55_full:
                all_w55_full[c] = g_arr

    all_aux_full: Dict[str, np.ndarray] = {}
    for d_a in (aux_elig_v22 or {}, aux_elig_v26 or {}):
        for st, (g_arr, _) in d_a.items():
            if len(g_arr) > 0 and st not in all_aux_full:
                all_aux_full[st] = g_arr

    all_w6_full: Dict[str, np.ndarray] = {
        c: g_arr for c, (g_arr, cap_6) in wave6_mine_candidates_v26.items() if len(g_arr) > 0 and cap_6 > 0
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
            net_oob = train_pertoken_detector_cpu_stream(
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
                s_nat_oob_full[va_nat_pos] = predict_logits_cpu_stream(
                    net_oob, union_tok_cpu, union_mask_cpu, emb_u_cpu,
                    slots=slot_of_global[nat_tr_global[va_nat_pos]], device=device,
                )
            for c, g_arr in all_w55_full.items():
                oob_w55_scores[c] += 0.5 * predict_logits_cpu_stream(
                    net_oob, union_tok_cpu, union_mask_cpu, emb_u_cpu,
                    slots=slot_of_global[g_arr], device=device,
                )
            for st, g_arr in all_aux_full.items():
                oob_aux_scores[st] += 0.5 * predict_logits_cpu_stream(
                    net_oob, union_tok_cpu, union_mask_cpu, emb_u_cpu,
                    slots=slot_of_global[g_arr], device=device,
                )
            for c, g_arr in all_w6_full.items():
                oob_w6_scores[c] += 0.5 * predict_logits_cpu_stream(
                    net_oob, union_tok_cpu, union_mask_cpu, emb_u_cpu,
                    slots=slot_of_global[g_arr], device=device,
                )
            del net_oob
    else:
        s_nat_oob_full = predict_logits_cpu_stream(
            net_teacher, union_tok_cpu, union_mask_cpu, emb_u_cpu,
            slots=slot_of_global[nat_tr_global], device=device,
        )
        for c, g_arr in all_w55_full.items():
            oob_w55_scores[c] = predict_logits_cpu_stream(
                net_teacher, union_tok_cpu, union_mask_cpu, emb_u_cpu,
                slots=slot_of_global[g_arr], device=device,
            )
        for st, g_arr in all_aux_full.items():
            oob_aux_scores[st] = predict_logits_cpu_stream(
                net_teacher, union_tok_cpu, union_mask_cpu, emb_u_cpu,
                slots=slot_of_global[g_arr], device=device,
            )
        for c, g_arr in all_w6_full.items():
            oob_w6_scores[c] = predict_logits_cpu_stream(
                net_teacher, union_tok_cpu, union_mask_cpu, emb_u_cpu,
                slots=slot_of_global[g_arr], device=device,
            )

    # 4. Build exact legacy `v22_posneg_scr` split from precomputed OOB scores (preserving baseline parity!)
    v22_split = base.mine_wave55_and_build_v22_split(
        union_tok=union_tok_cpu[:1],  # unused when precomputed_*_oob are supplied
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

    # 5. Build dedicated `v2.6` expanded 4-stratum + uncapped W5.5 + optional W6 split
    if len(nat_tr_for_v26) == len(nat_tr_global):
        s_nat_v26_tr = s_nat_oob_full
    else:
        pos_map_nat = {int(g): i for i, g in enumerate(nat_tr_global)}
        s_nat_v26_tr = np.array([s_nat_oob_full[pos_map_nat[int(g)]] for g in nat_tr_for_v26], dtype=np.float32)

    thr_q997 = float(np.quantile(s_nat_v26_tr, float(args.v26_nat_upper_q)))
    thr_q99 = float(np.quantile(s_nat_v26_tr, 0.99))
    thr_q985 = float(np.quantile(s_nat_v26_tr, 0.985))
    thr_q90 = float(np.quantile(s_nat_v26_tr, 0.90))
    thr_q75 = float(np.quantile(s_nat_v26_tr, float(args.v26_nat_bnd_lo_q)))
    thr_q50 = float(np.quantile(s_nat_v26_tr, 0.50))

    # 5a. Uncapped non-holdout Wave-5.5 mining (`margin=args.v26_w55_mine_margin`)
    upper_w55_v26 = thr_q99 + float(args.v26_w55_mine_margin)
    w55_v26_parts: List[np.ndarray] = []
    per_cell_w55_v26: Dict[str, int] = {}
    for cname, (rem_w, cap_w) in w55_mine_candidates_v26.items():
        if len(rem_w) == 0 or cap_w <= 0:
            per_cell_w55_v26[cname] = 0
            continue
        full_g = all_w55_full[cname]
        pos_of_w = {int(g): i for i, g in enumerate(full_g)}
        s_w = np.array([oob_w55_scores[cname][pos_of_w[int(g)]] for g in rem_w], dtype=np.float32)

        ev_idx = np.flatnonzero(s_w <= upper_w55_v26)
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
                t_d = rng_v26.choice(deep_p, size=min(len(deep_p), cap_w - len(t_b)), replace=False)
            elif len(deep_p) < want_d:
                t_d = deep_p
                t_b = rng_v26.choice(bnd_p, size=min(len(bnd_p), cap_w - len(t_d)), replace=False)
            else:
                t_b = rng_v26.choice(bnd_p, size=want_b, replace=False)
                t_d = rng_v26.choice(deep_p, size=want_d, replace=False)
            picked_l = np.concatenate([t_b, t_d])
        picked_gw = rem_w[np.sort(picked_l)]
        w55_v26_parts.append(picked_gw)
        per_cell_w55_v26[cname] = int(len(picked_gw))

    # 5b. Optional `--wave6-dir` training-only `<25%-ID` synthetic mining
    upper_w6_v26 = thr_q99 + float(args.wave6_mine_margin)
    w6_v26_parts: List[np.ndarray] = []
    per_cell_w6_v26: Dict[str, int] = {}
    for cname, (rem_6, cap_6) in wave6_mine_candidates_v26.items():
        if len(rem_6) == 0 or cap_6 <= 0:
            per_cell_w6_v26[cname] = 0
            continue
        s_6 = oob_w6_scores[cname]
        ev_idx6 = np.flatnonzero(s_6 <= upper_w6_v26)
        min_fl6 = min(len(rem_6), max(1, cap_6 // 2))
        if len(ev_idx6) < min_fl6:
            ev_idx6 = np.argsort(s_6)[:min_fl6]
        if len(ev_idx6) <= cap_6:
            picked_6 = ev_idx6
        else:
            picked_6 = rng_v26.choice(ev_idx6, size=cap_6, replace=False)
        picked_g6 = rem_6[np.sort(picked_6)]
        w6_v26_parts.append(picked_g6)
        per_cell_w6_v26[cname] = int(len(picked_g6))

    w55_mined_v26 = np.concatenate(w55_v26_parts) if w55_v26_parts else np.empty(0, dtype=np.int64)
    w6_mined_v26 = np.concatenate(w6_v26_parts) if w6_v26_parts else np.empty(0, dtype=np.int64)
    pos_canon_v26 = np.concatenate([anchor_syn_global, w55_mined_v26, w6_mined_v26])
    w_pos_v26 = np.ones(len(pos_canon_v26), dtype=np.float32)

    # 5c. Unbottlenecked 4-Stratum Aux Natural Mining:
    #     Up to 70% from `[thr_q75, thr_q997]` (stratified 50/50 across `[q90, q997]` & `[q75, q90)`)
    #     + remaining 30% (plus any boundary shortfall!) filled from clean `< thr_q75` naturals!
    aux_v26_parts: List[np.ndarray] = []
    aux_v26_score_parts: List[np.ndarray] = []
    per_stratum_nat_v26: Dict[str, int] = {}

    for st, (rem_n, cap_n) in aux_mine_candidates_v26.items():
        if len(rem_n) == 0 or cap_n <= 0:
            per_stratum_nat_v26[st] = 0
            continue
        full_gn = all_aux_full[st]
        pos_of_n = {int(g): i for i, g in enumerate(full_gn)}
        s_n = np.array([oob_aux_scores[st][pos_of_n[int(g)]] for g in rem_n], dtype=np.float32)

        bnd_all = np.flatnonzero((s_n >= thr_q75) & (s_n <= thr_q997))
        clean_all = np.flatnonzero(s_n < thr_q75)
        safe_total = len(bnd_all) + len(clean_all)

        if safe_total == 0:
            # Extreme fallback only if tiny toy test has all points > thr_q997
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
                    t_lo = rng_v26.choice(lo_b, size=min(len(lo_b), want_bnd - len(t_hi)), replace=False)
                elif len(lo_b) < want_lo:
                    t_lo = lo_b
                    t_hi = rng_v26.choice(hi_b, size=min(len(hi_b), want_bnd - len(t_lo)), replace=False)
                else:
                    t_hi = rng_v26.choice(hi_b, size=want_hi, replace=False)
                    t_lo = rng_v26.choice(lo_b, size=want_lo, replace=False)
                take_bnd = np.concatenate([t_hi, t_lo])
            else:
                take_bnd = np.empty(0, dtype=np.int64)

            if want_clean >= len(clean_all):
                take_clean = clean_all
            elif want_clean > 0:
                take_clean = rng_v26.choice(clean_all, size=want_clean, replace=False)
            else:
                take_clean = np.empty(0, dtype=np.int64)

            picked_nl = np.concatenate([take_bnd, take_clean])

        picked_nl = np.sort(picked_nl)
        picked_gn = rem_n[picked_nl]
        aux_v26_parts.append(picked_gn)
        aux_v26_score_parts.append(s_n[picked_nl])
        per_stratum_nat_v26[st] = int(len(picked_gn))

    aux_mined_v26 = np.concatenate(aux_v26_parts) if aux_v26_parts else np.empty(0, dtype=np.int64)
    aux_scores_v26 = np.concatenate(aux_v26_score_parts) if aux_v26_score_parts else np.empty(0, dtype=np.float32)

    neg_canon_v26 = np.concatenate([nat_tr_for_v26, aux_mined_v26])
    s_neg_v26 = np.concatenate([s_nat_v26_tr, aux_scores_v26])
    n_above_q985 = int(np.sum(s_neg_v26 >= thr_q985))

    w_neg_raw_v26 = np.where(s_neg_v26 >= thr_q75, float(args.posneg_nat_weight), 1.0).astype(np.float32)
    neg_scale_v26 = float(len(pos_canon_v26)) / max(1e-6, float(np.sum(w_neg_raw_v26)))
    w_neg_v26 = w_neg_raw_v26 * neg_scale_v26

    canon_v26 = np.concatenate([pos_canon_v26, neg_canon_v26])
    y_canon_v26 = np.r_[np.ones(len(pos_canon_v26), dtype=np.float32), np.zeros(len(neg_canon_v26), dtype=np.float32)]
    w_canon_v26 = np.concatenate([w_pos_v26, w_neg_v26])

    views_v26, y_v26, w_v26 = base.augment_with_crop_views_and_weights(canon_v26, y_canon_v26, w_canon_v26, crop_view_of)
    v26_slots = slot_of_global[views_v26]
    if np.any(v26_slots < 0):
        raise RuntimeError("Unmaterialized global view encountered in build_v26_expanded_posneg_and_oob_split.")

    # Strict disjointness check between v2.6 training parents/views and OOB validation mini-set!
    oob_canon_set = set(int(x) for x in oob_val_nat_global.tolist()) | set(int(x) for x in oob_val_syn_global.tolist())
    assert oob_canon_set.isdisjoint(canon_v26.tolist()), "OOB validation parent sequence leaked into v2.6 training!"
    if crop_view_of is not None and oob_canon_set:
        oob_arr = np.array(sorted(oob_canon_set), dtype=np.int64)
        oob_crops = crop_view_of[oob_arr][crop_view_of[oob_arr] >= 0]
        assert set(int(x) for x in oob_crops.tolist()).isdisjoint(views_v26.tolist()), (
            "OOB validation crop view leaked into v2.6 training!"
        )

    return V26ExpandedSplitBundle(
        v22_pn_slots=v22_slots,
        v22_pn_labels=v22_labels,
        v22_pn_weights=v22_weights,
        v26_pn_slots=v26_slots,
        v26_pn_labels=y_v26,
        v26_pn_weights=w_v26,
        oob_val_nat_global=oob_val_nat_global,
        oob_val_syn_global=oob_val_syn_global,
        oob_val_syn_cell_ids=oob_val_syn_cell_ids,
        n_mined_w55_v22=int(v22_split.n_mined_syn_canon),
        n_mined_aux_nat_v22=int(v22_split.n_mined_aux_nat_canon),
        n_mined_w55_v26=int(len(w55_mined_v26)),
        n_mined_w6_v26=int(len(w6_mined_v26)),
        n_mined_aux_nat_v26=int(len(aux_mined_v26)),
        n_total_neg_canon_v26=int(len(neg_canon_v26)),
        n_neg_above_q985_v26=n_above_q985,
        per_stratum_mined_nat_v26=per_stratum_nat_v26,
        per_cell_mined_w55_v26=per_cell_w55_v26,
        per_cell_mined_w6_v26=per_cell_w6_v26,
        thr_oob_q75=thr_q75,
        thr_oob_q985=thr_q985,
        thr_oob_q99=thr_q99,
        thr_oob_q997=thr_q997,
    )


# =============================================================================
# 4. Per-Epoch OOB-Validated `r=32` LoRA Training + Fine-Grained WiSE-FT Sweep
# =============================================================================

@torch.no_grad()
def predict_esm2_lora_v26(
    lora_det: ESM2LoRA158DetectorV26,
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
        s_seq, _ = lora_det.forward_batch_specs(b_specs, bc, device)
        out[ord_sel] = s_seq.float().cpu().numpy()
    return out


@torch.no_grad()
def predict_esm2_lora_v26_wise(
    lora_det: ESM2LoRA158DetectorV26,
    lp_head_sd: Dict[str, torch.Tensor],
    ft_head_sd: Dict[str, torch.Tensor],
    view_specs: Sequence[Tuple[str, str, int]],
    eval_view_indices: np.ndarray,
    wise_alpha: float = 0.5,
    device: str = "cuda",
    batch_size: int = 80,
) -> np.ndarray:
    a = float(wise_alpha)
    ft_backup = {k: v.detach().to(device).clone() for k, v in lora_det.head.state_dict().items()}
    interp_sd = {k: ((1.0 - a) * lp_head_sd[k].to(device) + a * ft_head_sd[k].to(device)) for k in ft_backup}
    lora_det.head.load_state_dict(interp_sd, strict=True)
    set_lora_scale_mult(lora_det.esm_model, a)
    try:
        preds = predict_esm2_lora_v26(lora_det, view_specs, eval_view_indices, device=device, batch_size=batch_size)
    finally:
        lora_det.head.load_state_dict(ft_backup, strict=True)
        set_lora_scale_mult(lora_det.esm_model, 1.0)
    return preds


def compute_oob_val_metrics(
    s_nat: np.ndarray,
    s_syn: np.ndarray,
    syn_cell_ids: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute leak-free OOB validation metrics (`oob_nat_q99`, cell-balanced `oob_tpr1`, `oob_pauc2`, `oob_score`)."""
    if len(s_nat) == 0 or len(s_syn) == 0:
        return {
            "oob_nat_q50": float("nan"),
            "oob_nat_q99": float("nan"),
            "oob_tpr1": 0.0,
            "oob_pooled_tpr1": 0.0,
            "oob_pauc2": 0.5,
            "oob_auroc": 0.5,
            "oob_score": 0.0,
        }
    q50 = float(np.quantile(s_nat, 0.50))
    q99 = float(np.quantile(s_nat, 0.99))
    pooled_tpr1 = float(np.mean(s_syn > q99))

    if syn_cell_ids is not None and len(syn_cell_ids) == len(s_syn):
        uniq_c = np.unique(syn_cell_ids)
        if len(uniq_c) >= 2:
            cb_tpr1 = float(np.mean([float(np.mean(s_syn[syn_cell_ids == c] > q99)) for c in uniq_c]))
        else:
            cb_tpr1 = pooled_tpr1
    else:
        cb_tpr1 = pooled_tpr1

    y_all = np.r_[np.ones(len(s_syn), dtype=np.int32), np.zeros(len(s_nat), dtype=np.int32)]
    s_all = np.r_[s_syn, s_nat]
    try:
        auroc = float(roc_auc_score(y_all, s_all))
        pauc2 = float(roc_auc_score(y_all, s_all, max_fpr=0.02))
    except ValueError:
        auroc, pauc2 = 0.5, 0.5

    # Penalize severe logit runaway (> 20) so unstable checkpoints can never win OOB selection
    runaway_pen = 1.0 if (math.isnan(q99) or abs(q99) > 20.0) else 0.0
    sel_score = cb_tpr1 + 0.25 * pauc2 - runaway_pen
    return {
        "oob_nat_q50": q50,
        "oob_nat_q99": q99,
        "oob_tpr1": cb_tpr1,
        "oob_pooled_tpr1": pooled_tpr1,
        "oob_pauc2": pauc2,
        "oob_auroc": auroc,
        "oob_score": float(sel_score),
    }


@dataclass
class V26EpochSnapshot:
    epoch_1idx: int
    train_loss: float
    train_tau_nat: float
    b_attn_norm: float
    b_ffn_norm: float
    oob_metrics: Dict[str, float]
    lora_sd_cpu: Dict[str, torch.Tensor]
    head_sd_cpu: Dict[str, torch.Tensor]


@dataclass
class V26LoRATrainResult:
    detector: ESM2LoRA158DetectorV26
    best_epoch_1idx: int
    epoch_snapshots: List[V26EpochSnapshot]


def train_esm2_lora_v26(
    esm_model: nn.Module,
    alphabet: Any,
    diff_prep: DiffFoldTokenPreprocessor,
    init_head_sd: Dict[str, torch.Tensor],
    init_tau_nat: float,
    view_specs: Sequence[Tuple[str, str, int]],
    train_view_indices: np.ndarray,
    labels: np.ndarray,
    sample_weights: Optional[np.ndarray] = None,
    oob_val_nat_idx: Optional[np.ndarray] = None,
    oob_val_syn_idx: Optional[np.ndarray] = None,
    oob_val_syn_cell_ids: Optional[np.ndarray] = None,
    freeze_head: bool = False,
    lora_start_1idx: int = 16,
    lora_end_1idx: int = 32,
    lora_r: int = 32,
    lora_alpha: float = 32.0,
    attn_dropout: float = 0.10,
    ffn_dropout: float = 0.15,
    target_projs: Sequence[str] = ALL_V26_PROJS,
    epochs: int = 5,
    micro_batch_size: int = 32,
    effective_batch_size: int = 256,
    eval_batch_size: int = 80,
    attn_lora_lr: float = 1.8e-4,
    ffn_lora_lr: float = 1.2e-4,
    head_lr: float = 2.5e-5,
    attn_lora_wd: float = 0.05,
    ffn_lora_wd: float = 0.08,
    head_wd: float = 0.03,
    global_drop_prob: float = 0.55,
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
) -> V26LoRATrainResult:
    """Train `ESM2LoRA158DetectorV26` (`q=0.985` locked), scoring the leak-free OOB validation mini-set
    at the end of EVERY epoch (`ep 1..epochs`) and retaining lightweight CPU `(lora_sd, head_sd)` snapshots
    for `bestep` selection and post-training epoch trajectory diagnostics!
    """
    torch.manual_seed(seed)
    if str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    rng = np.random.RandomState(seed)

    head_copy = UncappedPerTokenDetector(
        d_in=diff_prep.d_tok,
        d_global=D_EMB,
        d_model=128,
        n_heads=4,
        dropout=0.25,
        global_drop_prob=global_drop_prob,
    ).to(device)
    head_copy.load_state_dict({k: v.to(device).clone() for k, v in init_head_sd.items()}, strict=True)

    if freeze_head:
        for p in head_copy.parameters():
            p.requires_grad_(False)
    else:
        for name, p in head_copy.named_parameters():
            p.requires_grad_(not name.startswith("global_proj."))

    lora_det = ESM2LoRA158DetectorV26(
        esm_model=esm_model,
        alphabet=alphabet,
        prep=diff_prep,
        head=head_copy,
        lora_start_1idx=lora_start_1idx,
        lora_end_1idx=lora_end_1idx,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        attn_dropout=attn_dropout,
        ffn_dropout=ffn_dropout,
        target_projs=target_projs,
        freeze_head_completely=freeze_head,
        ckpt_every_n=ckpt_every_n,
    ).to(device)

    attn_params = [p for m in lora_det.attn_lora_modules for p in m.parameters() if p.requires_grad]
    ffn_params = [p for m in lora_det.ffn_lora_modules for p in m.parameters() if p.requires_grad]
    head_params = [p for p in lora_det.head.parameters() if p.requires_grad]
    assert len(attn_params) + len(ffn_params) > 0, "No trainable LoRA parameters injected!"

    param_groups: List[Dict[str, Any]] = []
    if attn_params:
        param_groups.append({"params": attn_params, "lr": attn_lora_lr, "weight_decay": attn_lora_wd})
    if ffn_params:
        param_groups.append({"params": ffn_params, "lr": ffn_lora_lr, "weight_decay": ffn_lora_wd})
    if head_params:
        param_groups.append({"params": head_params, "lr": head_lr, "weight_decay": head_wd})
    opt = torch.optim.AdamW(param_groups)

    N = len(train_view_indices)
    grad_accum = max(1, (effective_batch_size + micro_batch_size - 1) // micro_batch_size)
    micro_steps_per_ep = max(1, (N + micro_batch_size - 1) // micro_batch_size)
    opt_steps_per_ep = max(1, (micro_steps_per_ep + grad_accum - 1) // grad_accum)
    total_opt_steps = max(2, epochs * opt_steps_per_ep)
    warmup_steps = max(1, int(round(0.14 * total_opt_steps)))

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return 0.12 + 0.88 * float(step_idx + 1) / float(warmup_steps)
        prog = float(step_idx - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    y_arr = np.asarray(labels, dtype=np.float32)
    w_arr = np.asarray(sample_weights, dtype=np.float32) if sample_weights is not None else None
    batch_converter = alphabet.get_batch_converter()
    tracker = RunningNatQuantileTracker(maxlen=2048, quantile=nat_quantile, init_tau=init_tau_nat)

    mega_size = micro_batch_size * 8
    esm_lens = np.array([len(view_specs[int(vi)][0]) for vi in train_view_indices], dtype=np.int32)
    all_trainable = attn_params + ffn_params + head_params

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

    snapshots: List[V26EpochSnapshot] = []
    best_ep_1idx = epochs
    best_oob_score = -1e9

    for ep in range(epochs):
        t_ep = time.time()
        lora_det.set_mode_train(True)
        perm_raw = rng.permutation(N)
        perm_chunks = []
        for m_st in range(0, N, mega_size):
            ch = perm_raw[m_st : m_st + mega_size]
            ch_sorted = ch[np.argsort(esm_lens[ch])[::-1]]
            mb_blocks = [ch_sorted[k : k + micro_batch_size] for k in range(0, len(ch_sorted), micro_batch_size)]
            rng.shuffle(mb_blocks)
            perm_chunks.extend(mb_blocks)

        opt.zero_grad(set_to_none=True)
        ep_loss_sum = 0.0
        n_mb = len(perm_chunks)
        for mb_i, sel in enumerate(perm_chunks):
            b_specs = [view_specs[int(train_view_indices[j])] for j in sel]
            s_seq, s_tok_mean = lora_det.forward_batch_specs(b_specs, batch_converter, device)
            by = torch.from_numpy(y_arr[sel]).to(device=device, dtype=torch.float32)
            bw = torch.from_numpy(w_arr[sel]).to(device=device, dtype=torch.float32) if w_arr is not None else None

            tracker.record_microbatch_detached(s_seq, by)
            loss = compute_v24_tail_loss(
                s_seq,
                s_tok_mean,
                by,
                tau_nat=tracker.tau,
                sample_weights=bw,
                label_smooth=label_smooth,
                tail_weight=tail_weight,
                syn_margin=syn_margin,
                nat_buf=nat_buf,
                nat_tail_mult=nat_tail_mult,
            )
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
        ep_tau = float(tracker.tau)
        b_attn = float(sum(m.lora_B.detach().norm().item() for m in lora_det.attn_lora_modules))
        b_ffn = float(sum(m.lora_B.detach().norm().item() for m in lora_det.ffn_lora_modules))

        lora_det.set_mode_train(False)
        if has_oob_val:
            s_oob_all = predict_esm2_lora_v26(lora_det, view_specs, oob_cat_idx, device=device, batch_size=eval_batch_size)
            oob_m = compute_oob_val_metrics(s_oob_all[n_oob_syn:], s_oob_all[:n_oob_syn], oob_val_syn_cell_ids)
        else:
            oob_m = compute_oob_val_metrics(np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32))

        ep_lora_sd = extract_lora_state_dict(lora_det.esm_model)
        ep_head_sd = {k: v.detach().cpu().clone() for k, v in lora_det.head.state_dict().items()}
        ep_1idx = ep + 1
        snapshots.append(
            V26EpochSnapshot(
                epoch_1idx=ep_1idx,
                train_loss=ep_loss,
                train_tau_nat=ep_tau,
                b_attn_norm=b_attn,
                b_ffn_norm=b_ffn,
                oob_metrics=oob_m,
                lora_sd_cpu=ep_lora_sd,
                head_sd_cpu=ep_head_sd,
            )
        )
        if not has_oob_val or oob_m["oob_score"] >= best_oob_score:
            best_oob_score = oob_m["oob_score"]
            best_ep_1idx = ep_1idx

        if log_prefix:
            oob_str = (
                f"oob_q99={oob_m['oob_nat_q99']:+.2f} oob_tpr1={oob_m['oob_tpr1']*100:5.2f}% oob_pauc2={oob_m['oob_pauc2']:.4f}"
                if has_oob_val
                else "oob=n/a"
            )
            star = "*" if ep_1idx == best_ep_1idx else " "
            print(
                f"    {log_prefix} ep {ep_1idx}/{epochs}{star} | loss={ep_loss:.4f} | tau_nat={ep_tau:+.2f} "
                f"| {oob_str} | ||B_attn||={b_attn:.2f} ||B_ffn||={b_ffn:.2f} | {time.time() - t_ep:.1f}s",
                flush=True,
            )

    lora_det.set_mode_train(False)
    return V26LoRATrainResult(
        detector=lora_det,
        best_epoch_1idx=best_ep_1idx,
        epoch_snapshots=snapshots,
    )


# =============================================================================
# 5. Checkpoint Serialization & Sliding-Window `--predict-fasta` Inference
# =============================================================================

def save_v26_checkpoint(
    out_path: Path,
    variant: str,
    prep_sd: Dict[str, torch.Tensor],
    head_sd: Dict[str, torch.Tensor],
    thresholds: Dict[str, float],
    metadata: Dict[str, Any],
    lora_state_dict: Optional[Dict[str, torch.Tensor]] = None,
    lora_config: Optional[Dict[str, Any]] = None,
    wise_scale_mult: float = 1.0,
) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": "v2.6",
        "variant": variant,
        "esm_model_name": "esm2_t33_650M_UR50D",
        "max_len": base.MAX_LEN,
        "trim_n": base.TRIM_N,
        "trim_c": base.TRIM_C,
        "trim_mode": "pre_esm",
        "strip_tags": True,
        "rope_buf_n": ROPE_BUF_N,
        "rope_buf_c": ROPE_BUF_C,
        "d_tok": D_TOK,
        "d_global": D_EMB,
        "d_model": 128,
        "n_heads": 4,
        "preprocessor_state_dict": {k: v.detach().cpu().clone() for k, v in prep_sd.items()},
        "head_state_dict": {k: v.detach().cpu().clone() for k, v in head_sd.items()},
        "lora_config": lora_config,
        "lora_state_dict": lora_state_dict,
        "lora_scale_mult": float(wise_scale_mult),
        "thresholds": dict(thresholds),
        "metadata": dict(metadata),
    }
    torch.save(payload, out_path)
    print(f"[saved] v2.6 checkpoint ({variant}) -> {out_path}", flush=True)


def plan_sliding_window_specs(
    raw_seq: str,
    window: int = base.MAX_LEN,
    stride: int = 256,
    trim_mode: str = "pre_esm",
    trim_n: int = base.TRIM_N,
    trim_c: int = base.TRIM_C,
    rope_buf_n: int = ROPE_BUF_N,
    rope_buf_c: int = ROPE_BUF_C,
    strip_tags: bool = True,
) -> List[Tuple[str, str, int]]:
    """Build ESM-2 `(s_esm, s_int, tok_offset)` specs for deployment inference:
      - Normalizes terminal construct tags ONCE on the full sequence.
      - For `len(norm_seq) <= window` (`512` aa): returns a single spec bit-for-bit identical to `prepare_esm_input`.
      - For `len(norm_seq) > window`: tiles `[0..L]` with overlapping `(window=512, stride=256)` windows plus an
        anchored C-terminal window `[L - window : L]` so multidomain `>512` aa proteins receive 100% residue coverage!
    """
    window = min(base.MAX_LEN, max(64, int(window)))
    stride = max(32, min(window, int(stride)))
    s_clean = sanitize_aa_seq(raw_seq)
    if not s_clean:
        return [("", "", 1)]
    s_norm = normalize_construct_seq(s_clean, sanitize=False) if strip_tags else s_clean
    if not s_norm:
        return [("", "", 1)]

    if len(s_norm) <= window:
        return [
            base.prepare_esm_input(
                s_norm,
                trim_mode=trim_mode,
                trim_n=trim_n,
                trim_c=trim_c,
                rope_buf_n=rope_buf_n,
                rope_buf_c=rope_buf_c,
                strip_tags=False,
            )
        ]

    L_tot = len(s_norm)
    starts = list(range(0, L_tot - window + 1, stride))
    last_st = L_tot - window
    if not starts or starts[-1] != last_st:
        starts.append(last_st)

    out_specs: List[Tuple[str, str, int]] = []
    for st in starts:
        sub = s_norm[st : st + window]
        sp = base.prepare_esm_input(
            sub,
            trim_mode=trim_mode,
            trim_n=trim_n,
            trim_c=trim_c,
            rope_buf_n=rope_buf_n,
            rope_buf_c=rope_buf_c,
            strip_tags=False,
        )
        if len(sp[1]) > 0:
            out_specs.append(sp)
    return out_specs if out_specs else [("", "", 1)]


def _resolve_v26_probe_layers(n_layers: int) -> Tuple[int, int, int, int]:
    """Map canonical 33-layer ESM-2 `(L6, L12, L24, L33)` 1-indexed layers onto `1..n_layers`
    (`(6, 12, 24, 33)` on `esm2_t33_650M_UR50D`, scaling cleanly to `(1, 2, 3, 4)` on 4-layer unit-test models).
    """
    n_l = max(1, int(n_layers))
    if n_l >= 33:
        return (6, 12, 24, n_l)
    l6 = min(n_l, max(1, (n_l * 6 + 32) // 33))
    l12 = min(n_l, max(l6, (n_l * 12 + 32) // 33))
    l24 = min(n_l, max(l12, (n_l * 24 + 32) // 33))
    return (l6, l12, l24, n_l)


@torch.no_grad()
def _extract_window_layer_pool_stats(
    esm_model: nn.Module,
    alphabet: Any,
    specs: Sequence[Tuple[str, str, int]],
    device: str,
    batch_size: int = 80,
) -> Dict[str, torch.Tensor]:
    """Extract interior (`[tok_offset : tok_offset + L_i]`) mean & positional token-std at `(L6, L12, L24, L33)`."""
    N = len(specs)
    out_tensors = {
        k: torch.zeros((N, D_EMB), dtype=torch.float16)
        for k in ("L6_mean", "L6_std", "L12_mean", "L12_std", "L24_mean", "L33_mean")
    }
    if N == 0:
        return out_tensors

    n_layers = len(esm_model.layers)
    l6, l12, l24, l33 = _resolve_v26_probe_layers(n_layers)
    req_layers = sorted({l6, l12, l24, l33})
    bc = alphabet.get_batch_converter()
    amp_enabled = bool(str(device).startswith("cuda") and torch.cuda.is_bf16_supported())
    order = np.argsort([len(sp[0]) for sp in specs])[::-1]

    for st in range(0, N, batch_size):
        b_idx = order[st : st + batch_size]
        _, _, b_toks = bc([(f"w_{k}", specs[int(i)][0]) for k, i in enumerate(b_idx)])
        b_toks = b_toks.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            reps = esm_model(b_toks, repr_layers=req_layers, return_contacts=False)["representations"]
        r6 = reps[l6].float()
        r12 = reps[l12].float()
        r24 = reps[l24].float()
        r33 = reps[l33].float()
        for k, raw_i in enumerate(b_idx):
            idx = int(raw_i)
            _s_esm, s_int, tok_off = specs[idx]
            L_i = len(s_int)
            if L_i <= 0:
                continue
            t6 = r6[k, tok_off : tok_off + L_i]
            t12 = r12[k, tok_off : tok_off + L_i]
            t24 = r24[k, tok_off : tok_off + L_i]
            t33 = r33[k, tok_off : tok_off + L_i]
            out_tensors["L6_mean"][idx] = t6.mean(dim=0).half().cpu()
            out_tensors["L12_mean"][idx] = t12.mean(dim=0).half().cpu()
            out_tensors["L24_mean"][idx] = t24.mean(dim=0).half().cpu()
            out_tensors["L33_mean"][idx] = t33.mean(dim=0).half().cpu()
            if L_i > 1:
                out_tensors["L6_std"][idx] = t6.std(dim=0, unbiased=False).half().cpu()
                out_tensors["L12_std"][idx] = t12.std(dim=0, unbiased=False).half().cpu()
    return out_tensors


@torch.no_grad()
def score_fasta_with_v26_checkpoint(
    checkpoint_path: Path,
    fasta_path: Path,
    out_tsv: Optional[Path] = None,
    device: str = "cuda",
    batch_size: int = 80,
    window: int = base.MAX_LEN,
    stride: int = 256,
    agg: str = "max",
    esm_loader_fn: Any = None,
    save_midlayer_acts: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Standalone FASTA scorer for `v2.6` checkpoints with automatic `(window=512, stride=256)`
    sliding-window aggregation (`agg in {'max', 'mean', 'logsumexp'}`) when `len(norm_seq) > 512`,
    plus optional `--save-midlayer-acts` `(L6, L12, L24, L33)` interior activation export.
    """
    if agg not in ("max", "mean", "logsumexp"):
        raise ValueError(f"Unsupported sliding-window agg={agg!r}; choose from ('max', 'mean', 'logsumexp')")
    if esm_loader_fn is None:
        esm_loader_fn = _default_esm_loader

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    prep = DiffFoldTokenPreprocessor(d_emb=ckpt["d_global"], d_tok=ckpt["d_tok"]).to(device)
    prep.load_state_dict(ckpt["preprocessor_state_dict"], strict=True)
    prep.eval()

    head = UncappedPerTokenDetector(
        d_in=ckpt["d_tok"],
        d_global=ckpt["d_global"],
        d_model=ckpt["d_model"],
        n_heads=ckpt["n_heads"],
    ).to(device)
    head.load_state_dict(ckpt["head_state_dict"], strict=True)
    head.eval()

    esm_model, alphabet = esm_loader_fn()
    esm_model = _cast_esm_backbone_cuda(patch_esm2_sdpa(esm_model), device)

    lcfg = ckpt.get("lora_config")
    lsd = ckpt.get("lora_state_dict")
    if lcfg and lsd:
        lora_det = ESM2LoRA158DetectorV26(
            esm_model=esm_model,
            alphabet=alphabet,
            prep=prep,
            head=head,
            lora_start_1idx=lcfg["start_layer_1idx"],
            lora_end_1idx=lcfg["end_layer_1idx"],
            lora_r=lcfg["r"],
            lora_alpha=lcfg["alpha"],
            attn_dropout=0.0,
            ffn_dropout=0.0,
            target_projs=tuple(lcfg.get("target_projs", ALL_V26_PROJS)),
            freeze_head_completely=True,
        ).to(device)
        load_lora_state_dict(lora_det.esm_model, lsd)
        set_lora_scale_mult(lora_det.esm_model, float(ckpt.get("lora_scale_mult", 1.0)))
    else:
        lora_det = ESM2LoRA158DetectorV26(
            esm_model=esm_model,
            alphabet=alphabet,
            prep=prep,
            head=head,
            lora_start_1idx=len(esm_model.layers),
            lora_end_1idx=len(esm_model.layers),
            lora_r=1,
            lora_alpha=1.0,
            attn_dropout=0.0,
            ffn_dropout=0.0,
            target_projs=("q_proj",),
            freeze_head_completely=True,
        ).to(device)
        set_lora_scale_mult(lora_det.esm_model, 0.0)

    recs = parse_fasta(fasta_path)
    win_eff = int(window) if window > 0 else int(ckpt.get("max_len", base.MAX_LEN))
    flat_specs: List[Tuple[str, str, int]] = []
    seq_win_ranges: List[Tuple[int, int]] = []

    for _, seq in recs:
        w_specs = plan_sliding_window_specs(
            seq,
            window=win_eff,
            stride=stride,
            trim_mode=ckpt.get("trim_mode", "pre_esm"),
            trim_n=ckpt.get("trim_n", base.TRIM_N),
            trim_c=ckpt.get("trim_c", base.TRIM_C),
            rope_buf_n=ckpt.get("rope_buf_n", ROPE_BUF_N),
            rope_buf_c=ckpt.get("rope_buf_c", ROPE_BUF_C),
            strip_tags=ckpt.get("strip_tags", True),
        )
        valid_w = [sp for sp in w_specs if len(sp[1]) > 0]
        st_w = len(flat_specs)
        flat_specs.extend(valid_w)
        seq_win_ranges.append((st_w, len(flat_specs)))

    flat_logits = (
        predict_esm2_lora_v26(
            lora_det, flat_specs, np.arange(len(flat_specs), dtype=np.int64), device=device, batch_size=batch_size
        )
        if flat_specs
        else np.empty(0, dtype=np.float32)
    )
    thr_1 = float(ckpt["thresholds"]["logit_1pct_fpr"])
    rows: List[Dict[str, Any]] = []
    for i, (hdr, seq) in enumerate(recs):
        st_w, en_w = seq_win_ranges[i]
        n_win = en_w - st_w
        if n_win <= 0:
            lg, prob, pred_flag = float("nan"), float("nan"), 0
        else:
            w_lgs = flat_logits[st_w:en_w]
            if n_win == 1 or agg == "max":
                lg = float(np.max(w_lgs))
            elif agg == "mean":
                lg = float(np.mean(w_lgs))
            else:
                m_lg = float(np.max(w_lgs))
                lg = float(m_lg + math.log(float(np.mean(np.exp(w_lgs - m_lg)))))
            prob = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, lg))))
            pred_flag = int(lg > thr_1)
        rows.append(
            {
                "id": hdr.split()[0],
                "len": len(seq),
                "n_windows": int(n_win),
                "logit": lg,
                "prob": prob,
                "pred_1pct_fpr": pred_flag,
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

    if save_midlayer_acts is not None:
        act_p = Path(save_midlayer_acts)
        act_p.parent.mkdir(parents=True, exist_ok=True)
        lora_det.set_mode_train(False)
        win_acts = _extract_window_layer_pool_stats(
            lora_det.esm_model, alphabet, flat_specs, device=device, batch_size=batch_size
        )
        N_recs = len(recs)
        seq_acts = {
            k: torch.zeros((N_recs, D_EMB), dtype=torch.float16)
            for k in ("L6_mean", "L6_std", "L12_mean", "L12_std", "L24_mean", "L33_mean")
        }
        for i in range(N_recs):
            st_w, en_w = seq_win_ranges[i]
            n_win = en_w - st_w
            if n_win <= 0:
                continue
            if n_win == 1:
                pick_w = st_w
                for k in seq_acts:
                    seq_acts[k][i] = win_acts[k][pick_w]
            elif agg == "max":
                pick_w = st_w + int(np.argmax(flat_logits[st_w:en_w]))
                for k in seq_acts:
                    seq_acts[k][i] = win_acts[k][pick_w]
            else:
                for k in seq_acts:
                    seq_acts[k][i] = win_acts[k][st_w:en_w].float().mean(dim=0).half()
        l6_i, l12_i, l24_i, l33_i = _resolve_v26_probe_layers(len(lora_det.esm_model.layers))
        torch.save(
            {
                "format_version": "v2.6_fasta_midlayer_acts",
                "checkpoint_variant": ckpt.get("variant", "unknown"),
                "resolved_layers_1idx": {"L6": l6_i, "L12": l12_i, "L24": l24_i, "L33": l33_i},
                "ids": [r["id"] for r in rows],
                "lengths": np.array([r["len"] for r in rows], dtype=np.int32),
                "n_windows": np.array([r["n_windows"] for r in rows], dtype=np.int32),
                "logits": np.array([r["logit"] for r in rows], dtype=np.float32),
                **seq_acts,
            },
            act_p,
        )
        print(f"[saved] FASTA L6/L12/L24/L33 interior activations ({N_recs} seqs) -> {act_p}", flush=True)
    return rows


# =============================================================================
# 6. Single-Wave 2-GPU Arm Specs (`qkv`, `ffn`) & Multi-GPU Subworker Runner
# =============================================================================

@dataclass(frozen=True)
class V26ArmSpec:
    arm_key: str               # "qkv", "ffn"
    mode_name: str             # endpoint (ep=epochs, alpha=1.0)
    bestep_mode_name: str      # OOB-val best epoch (alpha=1.0)
    wise_mode_name: str        # WiSE-FT at --wise-alpha (default 0.50) on endpoint
    bestwise_mode_name: str    # OOB-val best (ep in {bestep, endpoint}, alpha in wise_alphas + [1.0])
    init_head_key: str         # "v26_head5_init"
    start_layer_1idx: int
    end_layer_1idx: int
    target_projs: Tuple[str, ...]
    lora_r: int
    lora_alpha: float
    epochs: int
    attn_lr: float
    ffn_lr: float
    head_lr: float
    nat_quantile: float
    syn_margin: float
    nat_tail_mult: float
    seed_base: int


def build_v26_arm_specs(args: argparse.Namespace) -> List[V26ArmSpec]:
    """Build the single-wave 2-GPU v2.6 LoRA arms selected by `--lora-arms` (default: `qkv,ffn`, `q=0.985` locked)."""
    wanted = [x.strip() for x in args.lora_arms.split(",") if x.strip()]
    st_l = int(args.lora_start_layer)
    en_l = int(args.lora_end_layer)
    r_val = int(args.lora_r)
    alpha_val = float(args.lora_alpha)

    catalog: Dict[str, V26ArmSpec] = {
        "qkv": V26ArmSpec(
            arm_key="qkv",
            mode_name="lora_r32_qkv",
            bestep_mode_name="lora_r32_qkv_bestep",
            wise_mode_name="lora_r32_qkv_wise",
            bestwise_mode_name="lora_r32_qkv_bestwise",
            init_head_key="v26_head5_init",
            start_layer_1idx=st_l,
            end_layer_1idx=en_l,
            target_projs=("q_proj", "k_proj", "v_proj"),
            lora_r=r_val,
            lora_alpha=alpha_val,
            epochs=int(args.lora_epochs),
            attn_lr=float(args.attn_lora_lr),
            ffn_lr=float(args.ffn_lora_lr),
            head_lr=float(args.lora_head_lr),
            nat_quantile=0.985,
            syn_margin=0.80,
            nat_tail_mult=3.5,
            seed_base=2110,
        ),
        "ffn": V26ArmSpec(
            arm_key="ffn",
            mode_name="lora_r32_qkv_ffn",
            bestep_mode_name="lora_r32_qkv_ffn_bestep",
            wise_mode_name="lora_r32_qkv_ffn_wise",
            bestwise_mode_name="lora_r32_qkv_ffn_bestwise",
            init_head_key="v26_head5_init",
            start_layer_1idx=st_l,
            end_layer_1idx=en_l,
            target_projs=ALL_V26_PROJS,
            lora_r=r_val,
            lora_alpha=alpha_val,
            epochs=int(args.lora_epochs),
            attn_lr=float(args.attn_lora_lr),
            ffn_lr=float(args.ffn_lora_lr),
            head_lr=float(args.lora_head_lr),
            nat_quantile=0.985,
            syn_margin=0.80,
            nat_tail_mult=3.5,
            seed_base=2310,
        ),
    }
    specs: List[V26ArmSpec] = []
    for k in wanted:
        if k not in catalog:
            raise ValueError(f"Unknown --lora-arms entry {k!r}; choose from {list(catalog.keys())}")
        specs.append(catalog[k])
    if not specs:
        raise ValueError("--lora-arms must specify at least one arm")
    return specs


def _run_v26_arm_job(
    arm_dict: Dict[str, Any],
    prep_sd: Dict[str, torch.Tensor],
    init_head_sd: Dict[str, torch.Tensor],
    init_tau_nat: float,
    view_specs: Sequence[Tuple[str, str, int]],
    pn_view_indices: np.ndarray,
    pn_labels: np.ndarray,
    pn_weights: Optional[np.ndarray],
    oob_val_nat_idx: np.ndarray,
    oob_val_syn_idx: np.ndarray,
    oob_val_syn_cell_ids: np.ndarray,
    eval_global: np.ndarray,
    args: argparse.Namespace,
    device: str,
    disp_dev: str,
    seed_offset: int,
    label_tag: str,
    esm_loader_fn: Any = None,
) -> Dict[str, Any]:
    if esm_loader_fn is None:
        esm_loader_fn = _default_esm_loader

    arm = V26ArmSpec(**arm_dict)
    wise_alphas = parse_wise_alphas(args.wise_alphas)
    default_wise_a = float(args.wise_alpha)
    if all(abs(default_wise_a - x) > 1e-6 for x in wise_alphas):
        wise_alphas = sorted(wise_alphas + [default_wise_a])

    diff_prep = DiffFoldTokenPreprocessor().to(device)
    diff_prep.load_state_dict({k: v.to(device) for k, v in prep_sd.items()}, strict=True)
    diff_prep.eval()

    esm_m, alphabet = esm_loader_fn()
    esm_m = _cast_esm_backbone_cuda(patch_esm2_sdpa(esm_m), device)

    tr_res = train_esm2_lora_v26(
        esm_model=esm_m,
        alphabet=alphabet,
        diff_prep=diff_prep,
        init_head_sd=init_head_sd,
        init_tau_nat=init_tau_nat,
        view_specs=view_specs,
        train_view_indices=pn_view_indices,
        labels=pn_labels,
        sample_weights=pn_weights,
        oob_val_nat_idx=oob_val_nat_idx,
        oob_val_syn_idx=oob_val_syn_idx,
        oob_val_syn_cell_ids=oob_val_syn_cell_ids,
        freeze_head=False,
        lora_start_1idx=arm.start_layer_1idx,
        lora_end_1idx=arm.end_layer_1idx,
        lora_r=arm.lora_r,
        lora_alpha=arm.lora_alpha,
        attn_dropout=args.attn_lora_dropout,
        ffn_dropout=args.ffn_lora_dropout,
        target_projs=arm.target_projs,
        epochs=arm.epochs,
        micro_batch_size=args.lora_micro_batch,
        effective_batch_size=args.train_batch_size,
        eval_batch_size=args.eval_batch_size,
        attn_lora_lr=arm.attn_lr,
        ffn_lora_lr=arm.ffn_lr,
        head_lr=arm.head_lr,
        global_drop_prob=args.lora_global_drop_prob,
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

    spec_final = summarize_lora_spectrum(final_snap.lora_sd_cpu, scale=arm.lora_alpha / max(1, arm.lora_r))
    spec_bestep = summarize_lora_spectrum(best_snap.lora_sd_cpu, scale=arm.lora_alpha / max(1, arm.lora_r))

    has_oob = len(oob_val_nat_idx) > 0 and len(oob_val_syn_idx) > 0
    oob_cat = np.concatenate([oob_val_syn_idx, oob_val_nat_idx]) if has_oob else np.empty(0, dtype=np.int64)
    n_oob_syn = len(oob_val_syn_idx)

    # 1. Score eval_global for EVERY epoch snapshot (ep 1..epochs) for Section 1d + exact `bestep` & `endpoint` logits!
    epoch_records: List[Dict[str, Any]] = []
    ep_eval_logits: Dict[int, np.ndarray] = {}
    for s in snaps:
        ev_lg_ep = np.empty(0, dtype=np.float32)
        if len(eval_global) > 0:
            load_lora_state_dict(lora_det.esm_model, s.lora_sd_cpu)
            lora_det.head.load_state_dict({k: v.to(device) for k, v in s.head_sd_cpu.items()}, strict=True)
            set_lora_scale_mult(lora_det.esm_model, 1.0)
            ev_lg_ep = predict_esm2_lora_v26(
                lora_det, view_specs, eval_global, device=device, batch_size=args.eval_batch_size
            )
            ep_eval_logits[s.epoch_1idx] = ev_lg_ep
        epoch_records.append(
            {
                "epoch": s.epoch_1idx,
                "is_bestep": bool(s.epoch_1idx == best_ep),
                "train_loss": s.train_loss,
                "train_tau_nat": s.train_tau_nat,
                "b_attn_norm": s.b_attn_norm,
                "b_ffn_norm": s.b_ffn_norm,
                "oob_metrics": dict(s.oob_metrics),
                "eval_logits": ev_lg_ep,
            }
        )

    # 2. Sweep fine-grained WiSE-FT grid (`wise_alphas`, e.g. 0.35, 0.50, 0.65, 0.80) on endpoint (Section 1e),
    #    AND evaluate OOB validation across `{bestep, endpoint} x (wise_alphas + [1.0])` to pick leak-free `bestwise`!
    load_lora_state_dict(lora_det.esm_model, final_snap.lora_sd_cpu)
    lora_det.head.load_state_dict({k: v.to(device) for k, v in final_snap.head_sd_cpu.items()}, strict=True)
    set_lora_scale_mult(lora_det.esm_model, 1.0)

    wise_records: List[Dict[str, Any]] = []
    wise_eval_by_alpha: Dict[float, np.ndarray] = {}

    bestwise_src_ep = best_ep
    bestwise_alpha = 1.0
    bestwise_oob = best_snap.oob_metrics["oob_score"]
    bestwise_oob_metrics: Dict[str, float] = dict(best_snap.oob_metrics)
    if final_snap.oob_metrics["oob_score"] > bestwise_oob:
        bestwise_src_ep = arm.epochs
        bestwise_alpha = 1.0
        bestwise_oob = final_snap.oob_metrics["oob_score"]
        bestwise_oob_metrics = dict(final_snap.oob_metrics)

    for a in wise_alphas:
        if abs(a - 1.0) < 1e-6:
            oob_a = dict(final_snap.oob_metrics)
            ev_a = ep_eval_logits.get(arm.epochs, np.empty(0, dtype=np.float32))
        else:
            if has_oob:
                s_oob_a = predict_esm2_lora_v26_wise(
                    lora_det, init_head_sd, final_snap.head_sd_cpu, view_specs, oob_cat,
                    wise_alpha=a, device=device, batch_size=args.eval_batch_size,
                )
                oob_a = compute_oob_val_metrics(s_oob_a[n_oob_syn:], s_oob_a[:n_oob_syn], oob_val_syn_cell_ids)
            else:
                oob_a = compute_oob_val_metrics(np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32))
            ev_a = (
                predict_esm2_lora_v26_wise(
                    lora_det, init_head_sd, final_snap.head_sd_cpu, view_specs, eval_global,
                    wise_alpha=a, device=device, batch_size=args.eval_batch_size,
                )
                if len(eval_global) > 0
                else np.empty(0, dtype=np.float32)
            )
        wise_eval_by_alpha[a] = ev_a
        wise_records.append(
            {
                "alpha": float(a),
                "src_epoch": arm.epochs,
                "oob_metrics": oob_a,
                "eval_logits": ev_a,
            }
        )
        if has_oob and oob_a["oob_score"] > bestwise_oob:
            bestwise_oob = oob_a["oob_score"]
            bestwise_src_ep = arm.epochs
            bestwise_alpha = float(a)
            bestwise_oob_metrics = dict(oob_a)

    # Also check WiSE-FT on `best_ep` (when `best_ep != epochs` and `has_oob`) so `bestwise` can combine OOB early stop + WiSE!
    if has_oob and best_ep != arm.epochs:
        load_lora_state_dict(lora_det.esm_model, best_snap.lora_sd_cpu)
        lora_det.head.load_state_dict({k: v.to(device) for k, v in best_snap.head_sd_cpu.items()}, strict=True)
        set_lora_scale_mult(lora_det.esm_model, 1.0)
        for a in wise_alphas:
            if abs(a - 1.0) < 1e-6:
                continue
            s_oob_ba = predict_esm2_lora_v26_wise(
                lora_det, init_head_sd, best_snap.head_sd_cpu, view_specs, oob_cat,
                wise_alpha=a, device=device, batch_size=args.eval_batch_size,
            )
            oob_ba = compute_oob_val_metrics(s_oob_ba[n_oob_syn:], s_oob_ba[:n_oob_syn], oob_val_syn_cell_ids)
            if oob_ba["oob_score"] > bestwise_oob:
                bestwise_oob = oob_ba["oob_score"]
                bestwise_src_ep = best_ep
                bestwise_alpha = float(a)
                bestwise_oob_metrics = dict(oob_ba)

    # Materialize `bestwise` weights & eval logits
    bw_snap = snap_by_ep[bestwise_src_ep]
    bestwise_head_sd = {
        k: ((1.0 - bestwise_alpha) * init_head_sd[k] + bestwise_alpha * bw_snap.head_sd_cpu[k]).clone()
        for k in bw_snap.head_sd_cpu
    }
    bestwise_lora_sd = bw_snap.lora_sd_cpu

    out_lg: Dict[str, np.ndarray] = {}
    if len(eval_global) > 0:
        out_lg[arm.mode_name] = ep_eval_logits[arm.epochs]
        out_lg[arm.bestep_mode_name] = ep_eval_logits[best_ep]
        # Match closest wise_alpha for `arm.wise_mode_name`
        matched_a = min(wise_eval_by_alpha.keys(), key=lambda x: abs(x - default_wise_a))
        out_lg[arm.wise_mode_name] = wise_eval_by_alpha[matched_a]

        if abs(bestwise_alpha - 1.0) < 1e-6:
            out_lg[arm.bestwise_mode_name] = ep_eval_logits[bestwise_src_ep]
        elif bestwise_src_ep == arm.epochs and any(abs(bestwise_alpha - x) < 1e-6 for x in wise_eval_by_alpha):
            mk = min(wise_eval_by_alpha.keys(), key=lambda x: abs(x - bestwise_alpha))
            out_lg[arm.bestwise_mode_name] = wise_eval_by_alpha[mk]
        else:
            load_lora_state_dict(lora_det.esm_model, bestwise_lora_sd)
            lora_det.head.load_state_dict({k: v.to(device) for k, v in bw_snap.head_sd_cpu.items()}, strict=True)
            set_lora_scale_mult(lora_det.esm_model, 1.0)
            out_lg[arm.bestwise_mode_name] = predict_esm2_lora_v26_wise(
                lora_det, init_head_sd, bw_snap.head_sd_cpu, view_specs, eval_global,
                wise_alpha=bestwise_alpha, device=device, batch_size=args.eval_batch_size,
            )

    print(
        f"    [{label_tag} {arm.mode_name} {disp_dev}] OOB summary: bestep={best_ep}/{arm.epochs} "
        f"(oob_tpr1={best_snap.oob_metrics['oob_tpr1']*100:.2f}%, oob_q99={best_snap.oob_metrics['oob_nat_q99']:+.2f}) "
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
        "bestwise_epoch": int(bestwise_src_ep),
        "bestwise_alpha": float(bestwise_alpha),
        "bestwise_oob_metrics": bestwise_oob_metrics,
        "logits": out_lg,
        "head_sd": final_snap.head_sd_cpu,
        "lora_sd": final_snap.lora_sd_cpu,
        "bestep_head_sd": best_snap.head_sd_cpu,
        "bestep_lora_sd": best_snap.lora_sd_cpu,
        "bestwise_head_sd": bestwise_head_sd,
        "bestwise_lora_sd": bestwise_lora_sd,
        "lora_cfg": lora_cfg,
        "spectrum": spec_final,
        "spectrum_bestep": spec_bestep,
        "epoch_records": epoch_records,
        "wise_records": wise_records,
    }


def fit_and_eval_v26_split(
    raw_cache: base.RawTokenCache,
    embs_trim_all: np.ndarray,
    view_specs: Sequence[Tuple[str, str, int]],
    nat_global_idx: np.ndarray,
    nat_tr_local: np.ndarray,
    tr_global_base: np.ndarray,
    y_tr_base: np.ndarray,
    anchor_syn_global: np.ndarray,
    unselected_partb_tr_by_cell: Dict[str, np.ndarray],
    eval_global: np.ndarray,
    w55_elig_v22: Dict[str, Tuple[np.ndarray, int]],
    aux_elig_v22: Optional[Dict[str, Tuple[np.ndarray, int]]],
    w55_elig_v26: Dict[str, Tuple[np.ndarray, int]],
    wave6_elig_v26: Dict[str, Tuple[np.ndarray, int]],
    aux_elig_v26: Optional[Dict[str, Tuple[np.ndarray, int]]],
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
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """VRAM-safe Stage A (`< 1.5 GB` GPU RAM via CPU-resident `float16` tensors) + Single-Wave 2-GPU Stage B."""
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
    extra_canon_parts: List[np.ndarray] = [nat_tr_global_c]
    for d_pool in (w55_elig_v22, w55_elig_v26, wave6_elig_v26, aux_elig_v22 or {}, aux_elig_v26 or {}):
        for g_arr, _cap in d_pool.values():
            if len(g_arr) > 0:
                extra_canon_parts.append(g_arr)
    for g_pb in unselected_partb_tr_by_cell.values():
        if len(g_pb) > 0:
            extra_canon_parts.append(g_pb)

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
    prep_158, union_tok_cpu, union_mask_cpu = fit_fold_preprocessor_cpu_tensors(
        raw_cache,
        nat_train_indices=nat_tr_local,
        embs_trim_all=embs_trim_all,
        train_all_indices=tr_global,
        target_indices=union_idx,
        device=split_device,
    )
    emb_u_cpu = (
        torch.from_numpy(embs_trim_all[union_idx]).float() - prep_158.emb_mean.cpu()
    ) / prep_158.emb_std.cpu()

    net_v21 = train_pertoken_detector_cpu_stream(
        union_tok_cpu,
        union_mask_cpu,
        emb_u_cpu,
        y_tr,
        epochs=args.epochs,
        batch_size=args.train_batch_size,
        global_drop_prob=args.v22_global_drop_prob,
        seed=SEED,
        train_slots=tr_slots_np,
        device=split_device,
    )
    if len(eval_global) > 0:
        out_logits["v21_fused"] = predict_logits_cpu_stream(
            net_v21, union_tok_cpu, union_mask_cpu, emb_u_cpu, slots=ev_slots_np, device=split_device
        )

    split_bundle = build_v26_expanded_posneg_and_oob_split(
        union_tok_cpu=union_tok_cpu,
        union_mask_cpu=union_mask_cpu,
        emb_u_cpu=emb_u_cpu,
        slot_of_global=slot_of_global,
        nat_tr_global=nat_tr_global_c,
        anchor_syn_global=anchor_syn_global,
        unselected_partb_tr_by_cell=unselected_partb_tr_by_cell,
        net_teacher=net_v21,
        w55_elig_v22=w55_elig_v22,
        aux_elig_v22=aux_elig_v22,
        w55_elig_v26=w55_elig_v26,
        wave6_elig_v26=wave6_elig_v26,
        aux_elig_v26=aux_elig_v26,
        crop_view_of=raw_cache.crop_view_of,
        args=args,
        device=split_device,
        seed=SEED + 500 + seed_offset,
    )

    v22_pn_views = union_idx[split_bundle.v22_pn_slots]
    v26_pn_views = union_idx[split_bundle.v26_pn_slots]
    oob_val_all = np.concatenate([split_bundle.oob_val_nat_global, split_bundle.oob_val_syn_global])
    if forbidden_test_views is not None:
        assert forbidden_test_views.isdisjoint(v22_pn_views.tolist()), f"{label_tag}: test/held-arch view in v22_posneg!"
        assert forbidden_test_views.isdisjoint(v26_pn_views.tolist()), f"{label_tag}: test/held-arch view in v26_posneg!"
        assert forbidden_test_views.isdisjoint(oob_val_all.tolist()), f"{label_tag}: test/held-arch view in OOB val!"

    net_v22_pn = train_pertoken_detector_cpu_stream(
        union_tok_cpu,
        union_mask_cpu,
        emb_u_cpu,
        split_bundle.v22_pn_labels,
        epochs=args.epochs,
        batch_size=args.train_batch_size,
        global_drop_prob=args.v22_global_drop_prob,
        seed=SEED + 810 + seed_offset,
        sample_weights=split_bundle.v22_pn_weights,
        train_slots=split_bundle.v22_pn_slots,
        device=split_device,
    )
    if len(eval_global) > 0:
        out_logits["v22_posneg_scr"] = predict_logits_cpu_stream(
            net_v22_pn, union_tok_cpu, union_mask_cpu, emb_u_cpu, slots=ev_slots_np, device=split_device
        )

    del union_tok_cpu, union_mask_cpu, emb_u_cpu, net_v21, net_v22_pn, prep_158
    gc.collect()
    if str(split_device).startswith("cuda"):
        with torch.cuda.device(split_device):
            torch.cuda.empty_cache()

    # Materialize v2.6 in-span 158d features on CPU (`float16`), streaming mini-batches onto `split_device`
    prep_v26, union_tok_v26_cpu, union_mask_v26_cpu = fit_v26_fold_preprocessor_and_tensors(
        raw_cache,
        nat_train_indices=nat_tr_local,
        embs_trim_all=embs_trim_all,
        train_all_indices=tr_global,
        target_indices=union_idx,
        device=split_device,
        keep_on_cpu=True,
    )
    emb_u_v26_cpu = (
        torch.from_numpy(embs_trim_all[union_idx]).float() - prep_v26.emb_mean.cpu()
    ) / prep_v26.emb_std.cpu()

    net_v26_16, _ = train_v26_uncapped_head(
        union_tok_v26_cpu,
        union_mask_v26_cpu,
        emb_u_v26_cpu,
        split_bundle.v26_pn_labels,
        train_slots=split_bundle.v26_pn_slots,
        sample_weights=split_bundle.v26_pn_weights,
        epochs=args.epochs,
        batch_size=args.train_batch_size,
        lr=args.head_warmup_lr,
        global_drop_prob=args.lora_global_drop_prob,
        tail_weight=args.tail_loss_weight,
        label_smooth=args.label_smooth,
        nat_quantile=0.985,
        syn_margin=0.80,
        nat_tail_mult=3.5,
        device=split_device,
        seed=SEED + 1010 + seed_offset,
    )
    if len(eval_global) > 0:
        out_logits["v26_head16_frozen"] = predict_logits_cpu_stream(
            net_v26_16, union_tok_v26_cpu, union_mask_v26_cpu, emb_u_v26_cpu, slots=ev_slots_np, device=split_device
        )
    head16_sd_cpu = {k: v.detach().cpu().clone() for k, v in net_v26_16.state_dict().items()}

    net_v26_init, tau_v26_init = train_v26_uncapped_head(
        union_tok_v26_cpu,
        union_mask_v26_cpu,
        emb_u_v26_cpu,
        split_bundle.v26_pn_labels,
        train_slots=split_bundle.v26_pn_slots,
        sample_weights=split_bundle.v26_pn_weights,
        epochs=args.head_warmup_epochs,
        batch_size=args.train_batch_size,
        lr=args.head_warmup_lr,
        global_drop_prob=args.lora_global_drop_prob,
        tail_weight=args.tail_loss_weight,
        label_smooth=args.label_smooth,
        nat_quantile=0.985,
        syn_margin=0.80,
        nat_tail_mult=3.5,
        device=split_device,
        seed=SEED + 1210 + seed_offset,
    )
    if len(eval_global) > 0:
        out_logits["v26_head5_init"] = predict_logits_cpu_stream(
            net_v26_init, union_tok_v26_cpu, union_mask_v26_cpu, emb_u_v26_cpu, slots=ev_slots_np, device=split_device
        )
    v26_init_sd_cpu = {k: v.detach().cpu().clone() for k, v in net_v26_init.state_dict().items()}

    # Compute alpha=0.0 (`v26_head5_init`) OOB validation metrics so Section 1e starts cleanly at alpha=0.00!
    if len(split_bundle.oob_val_nat_global) > 0 and len(split_bundle.oob_val_syn_global) > 0:
        s_init_oob_nat = predict_logits_cpu_stream(
            net_v26_init, union_tok_v26_cpu, union_mask_v26_cpu, emb_u_v26_cpu,
            slots=slot_of_global[split_bundle.oob_val_nat_global], device=split_device,
        )
        s_init_oob_syn = predict_logits_cpu_stream(
            net_v26_init, union_tok_v26_cpu, union_mask_v26_cpu, emb_u_v26_cpu,
            slots=slot_of_global[split_bundle.oob_val_syn_global], device=split_device,
        )
        init_oob_metrics = compute_oob_val_metrics(
            s_init_oob_nat, s_init_oob_syn, split_bundle.oob_val_syn_cell_ids
        )
    else:
        init_oob_metrics = compute_oob_val_metrics(np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32))

    prep_sd_cpu = {k: v.detach().cpu().clone() for k, v in prep_v26.state_dict().items()}
    init_heads_by_key = {
        "v26_head5_init": (v26_init_sd_cpu, float(tau_v26_init)),
    }

    del union_tok_v26_cpu, union_mask_v26_cpu, emb_u_v26_cpu, net_v26_16, net_v26_init, prep_v26
    if release_raw_cache_fn is not None:
        raw_cache = None  # type: ignore[assignment]
        release_raw_cache_fn()
        print(f"  [{label_tag} on {disp_dev}] Released RawTokenCache host tensors before Stage B.", flush=True)
    gc.collect()
    if str(split_device).startswith("cuda"):
        with torch.cuda.device(split_device):
            torch.cuda.empty_cache()

    arm_specs = build_v26_arm_specs(args)
    print(
        f"  [{label_tag} on {disp_dev}] Stage A done in {time.time() - t_frz:.1f}s | "
        f"v26_split: neg_canon={split_bundle.n_total_neg_canon_v26} "
        f"(aux_nat={split_bundle.n_mined_aux_nat_v26} {split_bundle.per_stratum_mined_nat_v26}, "
        f">q98.5={split_bundle.n_neg_above_q985_v26}), w55_syn={split_bundle.n_mined_w55_v26}, "
        f"w6_syn={split_bundle.n_mined_w6_v26}, views={len(v26_pn_views)}, "
        f"oob_val=({len(split_bundle.oob_val_nat_global)} nat, {len(split_bundle.oob_val_syn_global)} syn), "
        f"tau_init={tau_v26_init:+.2f}; launching {len(arm_specs)} arm(s): {[a.mode_name for a in arm_specs]}...",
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

        def _run_arm_subproc(arm: V26ArmSpec) -> Dict[str, Any]:
            s_idx, sl_s = slot_q.get()
            b_p = work_dir / f"{label_tag}_{arm.arm_key}_subbundle.pt"
            o_p = work_dir / f"{label_tag}_{arm.arm_key}_subout.pt"
            try:
                is_cpu_sub = sl_s == "cpu"
                phys_id = "cpu" if is_cpu_sub else _resolve_visible_gpu_id(sl_s)
                disp_sub = f"cpu:{s_idx}" if is_cpu_sub else f"cuda:{phys_id}"
                ih_sd, ih_tau = init_heads_by_key[arm.init_head_key]
                torch.save(
                    {
                        "arm_dict": arm.__dict__,
                        "prep_sd": prep_sd_cpu,
                        "init_head_sd": ih_sd,
                        "init_tau_nat": ih_tau,
                        "view_specs": list(view_specs),
                        "pn_view_indices": v26_pn_views,
                        "pn_labels": split_bundle.v26_pn_labels,
                        "pn_weights": split_bundle.v26_pn_weights,
                        "oob_val_nat_idx": split_bundle.oob_val_nat_global,
                        "oob_val_syn_idx": split_bundle.oob_val_syn_global,
                        "oob_val_syn_cell_ids": split_bundle.oob_val_syn_cell_ids,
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
                    raise RuntimeError(f"v2.6 LoRA subworker {arm.mode_name} on {disp_sub} failed (rc={proc.returncode})")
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
            ih_sd, ih_tau = init_heads_by_key[arm.init_head_key]
            res_a = _run_v26_arm_job(
                arm_dict=arm.__dict__,
                prep_sd=prep_sd_cpu,
                init_head_sd=ih_sd,
                init_tau_nat=ih_tau,
                view_specs=view_specs,
                pn_view_indices=v26_pn_views,
                pn_labels=split_bundle.v26_pn_labels,
                pn_weights=split_bundle.v26_pn_weights,
                oob_val_nat_idx=split_bundle.oob_val_nat_global,
                oob_val_syn_idx=split_bundle.oob_val_syn_global,
                oob_val_syn_cell_ids=split_bundle.oob_val_syn_cell_ids,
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
    for arm in arm_specs:
        res_a = arm_results[arm.arm_key]
        out_logits.update(res_a["logits"])
        spectra[arm.mode_name] = res_a["spectrum"]
        spectra[arm.bestep_mode_name] = res_a["spectrum_bestep"]
        if len(eval_global) > 10:
            corrs[arm.mode_name] = float(np.corrcoef(out_logits[arm.init_head_key], out_logits[arm.mode_name])[0, 1])

    meta: Dict[str, Any] = {
        "n_mined_w55_v22": split_bundle.n_mined_w55_v22,
        "n_mined_aux_nat_v22": split_bundle.n_mined_aux_nat_v22,
        "n_mined_w55_v26": split_bundle.n_mined_w55_v26,
        "n_mined_w6_v26": split_bundle.n_mined_w6_v26,
        "n_mined_aux_nat_v26": split_bundle.n_mined_aux_nat_v26,
        "n_total_neg_canon_v26": split_bundle.n_total_neg_canon_v26,
        "n_neg_above_q985_v26": split_bundle.n_neg_above_q985_v26,
        "per_stratum_mined_nat_v26": split_bundle.per_stratum_mined_nat_v26,
        "per_cell_mined_w55_v26": split_bundle.per_cell_mined_w55_v26,
        "per_cell_mined_w6_v26": split_bundle.per_cell_mined_w6_v26,
        "n_oob_val_nat": int(len(split_bundle.oob_val_nat_global)),
        "n_oob_val_syn": int(len(split_bundle.oob_val_syn_global)),
        "init_oob_metrics": init_oob_metrics,
        "thr_oob_q99": float(split_bundle.thr_oob_q99),
        "elapsed_sec": float(time.time() - t_split),
        "corrs_vs_init": corrs,
        "spectra": spectra,
        "preprocessor_state_dict": prep_sd_cpu,
        "head16_state_dict": head16_sd_cpu,
        "v26_head5_init_state_dict": v26_init_sd_cpu,
        "arms": arm_results,
    }
    print(
        f"  [{label_tag} on {disp_dev}] Completed v2.6 split in {meta['elapsed_sec']:.1f}s | corrs={corrs}",
        flush=True,
    )
    return out_logits, meta


# =============================================================================
# 7. Side-by-Side Reference Import (`v24_lora_r8_qkv` + `v25_r32_ffn_wise`) & Orchestrator
# =============================================================================

def _try_load_reference_mode(
    ref_label: str,
    oof_path: Optional[Path],
    w55_path: Optional[Path],
    oof_col: str,
    w55_col: str,
    selected_folds: Sequence[int],
    n_locked_benchmark: int,
    all_seqs: Sequence[str],
    w55_all_eval_global: np.ndarray,
    expected_eval_globals: set[int],
    oof_v22_check: np.ndarray,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Verify 100% `(global_idx, fold, raw_len)` split identity against `oof_path` / `w55_path`
    and import a reference champion (`v24_lora_r8_qkv` or `v25_r32_ffn_wise`) for side-by-side reporting!
    """
    if oof_path is None or not oof_path.is_file():
        return None
    oof_ref = np.full(n_locked_benchmark, np.nan, dtype=np.float32)
    oof_v22_ref = np.full(n_locked_benchmark, np.nan, dtype=np.float32)
    sel_set = set(int(x) for x in selected_folds)
    seen_folds: set[int] = set()
    matched_eval_globals: set[int] = set()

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
                matched_eval_globals.add(gi)

    if matched_eval_globals != expected_eval_globals:
        print(
            f"[{ref_label} Ref] Skipping import: eval index set mismatch ({len(matched_eval_globals)} vs {len(expected_eval_globals)})",
            flush=True,
        )
        return None

    ev_arr = np.array(sorted(expected_eval_globals), dtype=np.int64)
    with np.errstate(divide="ignore", invalid="ignore"):
        r_v22 = (
            float(np.corrcoef(oof_v22_check[ev_arr], oof_v22_ref[ev_arr])[0, 1])
            if len(ev_arr) > 2
            else 1.0
        )

    w55_ref = np.full(len(w55_all_eval_global), np.nan, dtype=np.float32)
    if len(w55_all_eval_global) > 0:
        if w55_path is None or not w55_path.is_file() or sel_set != seen_folds:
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

    print(
        f"[{ref_label} Ref] Verified 100% split & sequence identity ({len(ev_arr)} OOF rows, r_v22={r_v22:.5f}) "
        f"with `{oof_path.name}`; included `{ref_label}` side-by-side!",
        flush=True,
    )
    return oof_ref, w55_ref


def _eval_fold_curve_point(
    lg_vec: np.ndarray,
    n_syn_eval: int,
    n_eval_tot: int,
    w55_ev_st: int,
    n_w55_ev: int,
    te_strata: np.ndarray,
    cell_slices: Sequence[Tuple[str, int, int]],
    w55_eval_slices: Sequence[Tuple[str, int, int]],
) -> Dict[str, float]:
    """Compute compact Part-B + Wave-5.5 operating-point summary for one epoch or WiSE-FT `alpha` point."""
    syn_s = lg_vec[:n_syn_eval]
    nat_s = lg_vec[n_syn_eval:n_eval_tot]
    lg_w55 = lg_vec[w55_ev_st : w55_ev_st + n_w55_ev] if n_w55_ev > 0 else np.empty(0, dtype=np.float32)

    thr_pool = float(np.quantile(nat_s, 0.99))
    strat_s = {st: nat_s[te_strata == st] for st in np.unique(te_strata)}
    thr_ind = float(np.quantile(strat_s["Pre2021_InDist"], 0.99)) if "Pre2021_InDist" in strat_s else thr_pool
    thr_dark = float(np.quantile(strat_s["DarkMatter_Metagenomic"], 0.99)) if "DarkMatter_Metagenomic" in strat_s else thr_pool
    dark_at_ind1 = (
        float(np.mean(strat_s["DarkMatter_Metagenomic"] > thr_ind))
        if "DarkMatter_Metagenomic" in strat_s
        else float("nan")
    )
    pauc2 = float(roc_auc_score(np.r_[np.ones(len(syn_s)), np.zeros(len(nat_s))], np.r_[syn_s, nat_s], max_fpr=0.02))

    c_auc, c_pool, c_ind, c_dark = [], [], [], []
    for _, st_c, en_c in cell_slices:
        lg_c = syn_s[st_c:en_c]
        c_auc.append(float(roc_auc_score(np.r_[np.ones(len(lg_c)), np.zeros(len(nat_s))], np.r_[lg_c, nat_s])))
        c_pool.append(float(np.mean(lg_c > thr_pool)))
        c_ind.append(float(np.mean(lg_c > thr_ind)))
        c_dark.append(float(np.mean(lg_c > thr_dark)))

    w_auc, w_pool, w_ind = float("nan"), float("nan"), float("nan")
    if len(lg_w55) > 0 and w55_eval_slices:
        wa, wp, wi = [], [], []
        for _, st_w, en_w in w55_eval_slices:
            lg_wc = lg_w55[st_w:en_w]
            wa.append(float(roc_auc_score(np.r_[np.ones(len(lg_wc)), np.zeros(len(nat_s))], np.r_[lg_wc, nat_s])))
            wp.append(float(np.mean(lg_wc > thr_pool)))
            wi.append(float(np.mean(lg_wc > thr_ind)))
        w_auc = float(np.mean(wa))
        w_pool = float(np.mean(wp))
        w_ind = float(np.mean(wi))

    return {
        "nat_q99": thr_pool,
        "pauc2": pauc2,
        "pb_cb_auroc": float(np.mean(c_auc)),
        "pb_cb_pool": float(np.mean(c_pool)),
        "pb_cb_ind": float(np.mean(c_ind)),
        "pb_cb_dark": float(np.mean(c_dark)),
        "dark_at_ind1": dark_at_ind1,
        "w55_cb_auroc": w_auc,
        "w55_cb_pool": w_pool,
        "w55_cb_ind": w_ind,
    }


def run_v26_pipeline(args: argparse.Namespace, esm_loader_fn: Any = None) -> Dict[str, Any]:
    if args.lora_subworker_pt:
        b = torch.load(args.lora_subworker_pt, map_location="cpu", weights_only=False)
        sub_args = argparse.Namespace(**b["args_dict"])
        dev_sub = "cpu" if b.get("force_cpu") else ("cuda:0" if torch.cuda.is_available() else str(sub_args.device))
        res = _run_v26_arm_job(
            arm_dict=b["arm_dict"],
            prep_sd=b["prep_sd"],
            init_head_sd=b["init_head_sd"],
            init_tau_nat=b["init_tau_nat"],
            view_specs=b["view_specs"],
            pn_view_indices=b["pn_view_indices"],
            pn_labels=b["pn_labels"],
            pn_weights=b["pn_weights"],
            oob_val_nat_idx=b["oob_val_nat_idx"],
            oob_val_syn_idx=b["oob_val_syn_idx"],
            oob_val_syn_cell_ids=b["oob_val_syn_cell_ids"],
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
    aux_nat_path = resolve_aux_natural_fasta(args.aux_natural_fasta)
    wave6_dir = resolve_wave6_dir(args.wave6_dir)
    caps_by_stratum, fallback_cap = parse_aux_nat_caps(args.aux_nat_caps, args.aux_nat_fallback_cap)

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

        # Keep Wave-5.5 loading 100% identical in RNG & grouping so the 2,682 holdout seqs match v2.4/v2.5 byte-for-byte!
        w55_pools = base.load_wave55_auxiliary_pool(
            wave55_dir, cells, holdout_frac=args.wave55_holdout_frac, extra_seen=seen_locked
        )
        w55_cell_names = [c for _, c, _ in base.WAVE55_AUX_SPECS if c in w55_pools]

        seen_plus_w55 = set(seen_locked)
        for wp in w55_pools.values():
            seen_plus_w55.update(wp.mine_seqs)
            seen_plus_w55.update(wp.eval_seqs)

        aux_nat_pools = (
            load_aux_natural_mining_pool_v26(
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

        wave6_pools = load_wave6_training_pool(
            wave6_dir,
            cells=cells,
            cap_per_cell=args.wave6_cap_per_cell,
            extra_seen=seen_plus_aux,
        )
        wave6_cell_names = list(wave6_pools.keys())

    # Assemble `all_seqs` with exact prefix parity (`nat.seqs` -> `cells` -> `w55_pools`) so `global_idx`
    # matches `oof_predictions_v2_{4,5}.tsv` AND `wave55_stress_predictions_v2_{4,5}.tsv` byte-for-byte!
    all_seqs: List[str] = list(nat.seqs)
    nat_global_idx = np.arange(len(nat.seqs), dtype=np.int64)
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

    # Hard sequence-level disjointness assertion for Wave-6 vs locked benchmark & W5.5 holdout!
    if wave6_pools:
        w6_seq_set = {s for w6p in wave6_pools.values() for s in w6p.mine_seqs}
        assert w6_seq_set.isdisjoint(seen_locked), "Wave-6 sequence overlapped locked benchmark sequences!"
        w55_holdout_seq_set = {all_seqs[int(gi)] for gi in w55_all_eval_global}
        assert w6_seq_set.isdisjoint(w55_holdout_seq_set), "Wave-6 sequence overlapped W5.5 holdout sequences!"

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
    work_dir = raw_cache_dir.parent / "_v26_worker_tasks"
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

    arm_specs = build_v26_arm_specs(args)

    def _compute_wave6_view_set(crop_map: Optional[np.ndarray]) -> set[int]:
        if not wave6_offsets:
            return set()
        w6_all_g = np.concatenate([wave6_offsets[c] for c in wave6_cell_names if len(wave6_offsets[c]) > 0])
        if len(w6_all_g) == 0:
            return set()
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
            cand_g = (
                cell_global_offsets[cname][tr_sub_map[cname]]
                if tr_sub_map is not None
                else cell_global_offsets[cname]
            )
            rem = np.array([int(g) for g in cand_g if int(g) not in picked_set], dtype=np.int64)
            if len(rem) > 0:
                out_u[cname] = rem
        return out_u

    def _anchor_counts_by_cell(anchor_syn_global: np.ndarray) -> Dict[str, int]:
        anc_set = set(int(x) for x in anchor_syn_global.tolist())
        return {
            cname: int(sum(1 for g in cell_global_offsets[cname] if int(g) in anc_set))
            for cname in clean_names
        }

    def _build_elig_dicts(
        fold_scale: float,
        exclude_arch: Optional[str] = None,
        anchor_counts_by_cell: Optional[Dict[str, int]] = None,
    ) -> Tuple[
        Dict[str, Tuple[np.ndarray, int]],
        Optional[Dict[str, Tuple[np.ndarray, int]]],
        Dict[str, Tuple[np.ndarray, int]],
        Dict[str, Tuple[np.ndarray, int]],
        Optional[Dict[str, Tuple[np.ndarray, int]]],
    ]:
        w55_v22 = {
            c: (w55_mine_offsets[c], max(1, int(round(w55_pools[c].mined_cap_full * fold_scale))))
            for c in w55_cell_names
            if exclude_arch is None or w55_pools[c].arch != exclude_arch
        }
        v22_cap = max(1, int(round(float(args.aux_nat_v22_cap_per_stratum) * fold_scale)))
        aux_v22 = (
            {
                s: (aux_nat_offsets[s], v22_cap)
                for s in aux_nat_strata_names
                if s in base.AUX_NAT_STRATA_ORDER
            }
            if aux_nat_pools
            else None
        )
        if aux_v22 is not None and not aux_v22:
            aux_v22 = {s: (aux_nat_offsets[s], v22_cap) for s in aux_nat_strata_names}

        w55_active = [c for c in w55_cell_names if exclude_arch is None or w55_pools[c].arch != exclude_arch]
        w6_active = [c for c in wave6_cell_names if exclude_arch is None or wave6_pools[c].arch != exclude_arch]

        if not getattr(args, "v26_disable_syn_cell_caps", False):
            w55_caps_5a, w6_caps_5a = compute_v26_syn_cell_budgets(
                w55_avail_by_cell={c: len(w55_mine_offsets[c]) for c in w55_active},
                w6_avail_by_cell={c: len(wave6_offsets[c]) for c in w6_active},
                anchor_counts_by_cell=anchor_counts_by_cell or {},
                fold_scale=fold_scale,
                total_caps_full=DEFAULT_V26_SYN_CELL_TOTAL_CAPS_FULL,
                w55_oob_frac=float(args.oob_val_w55_frac),
                w6_cli_cap_per_cell=int(args.wave6_cap_per_cell),
            )
            w55_v26 = {c: (w55_mine_offsets[c], int(w55_caps_5a.get(c, 0))) for c in w55_active}
            w6_v26 = {c: (wave6_offsets[c], int(w6_caps_5a.get(c, 0))) for c in w6_active}
        else:
            w55_scale_v26 = float(args.v26_w55_cap_scale)
            w55_v26 = {
                c: (
                    w55_mine_offsets[c],
                    min(
                        len(w55_mine_offsets[c]),
                        max(1, int(round(w55_pools[c].mined_cap_full * w55_scale_v26 * fold_scale))),
                    ),
                )
                for c in w55_active
            }
            w6_v26 = {
                c: (
                    wave6_offsets[c],
                    min(len(wave6_offsets[c]), max(1, int(round(wave6_pools[c].mined_cap_full * fold_scale))))
                    if args.wave6_cap_per_cell > 0
                    else len(wave6_offsets[c]),
                )
                for c in w6_active
            }
        aux_v26 = (
            {
                s: (aux_nat_offsets[s], max(1, int(round(aux_nat_pools[s].mined_cap_full * fold_scale))))
                for s in aux_nat_strata_names
            }
            if aux_nat_pools
            else None
        )
        return w55_v22, aux_v22, w55_v26, w6_v26, aux_v26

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
            w55_v22, aux_v22, w55_v26, w6_v26, aux_v26 = _build_elig_dicts(
                fold_scale_cv, exclude_arch=None, anchor_counts_by_cell=_anchor_counts_by_cell(syn_tr_global)
            )

            lg_dict, meta = fit_and_eval_v26_split(
                raw_cache=rc,
                embs_trim_all=embs_arr,
                view_specs=vspecs,
                nat_global_idx=nat_global_idx,
                nat_tr_local=nat_tr,
                tr_global_base=tr_global,
                y_tr_base=y_tr,
                anchor_syn_global=syn_tr_global,
                unselected_partb_tr_by_cell=unsel_pb,
                eval_global=eval_and_tr,
                w55_elig_v22=w55_v22,
                aux_elig_v22=aux_v22,
                w55_elig_v26=w55_v26,
                wave6_elig_v26=w6_v26,
                aux_elig_v26=aux_v26,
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
            # Strictly restrict unselected Part-B OOB-val synthetics to `tr_cells` (`arch != held_arch`)!
            unsel_pb = _unselected_partb_by_cell(tr_cells, tr_sub, syn_tr_global)
            tr_global = np.concatenate([syn_tr_global, nat_global_idx[nat_tr]])
            y_tr = np.r_[np.ones(len(syn_tr_global)), np.zeros(len(nat_tr))]
            syn_te_global = np.concatenate([cell_global_offsets[c][syn_folds[c][fi][1]] for c in te_cells])
            eval_global = np.concatenate([syn_te_global, nat_global_idx[nat_te]])

            # Build exhaustive `forbidden_l` containing ALL `held_arch` views across Part-B, W5.5, AND Wave-6 + test naturals!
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
            forb_canon = np.concatenate([p for p in forb_parts if len(p) > 0])
            forb_crops = (
                crop_map[forb_canon][crop_map[forb_canon] >= 0]
                if (crop_map is not None and len(forb_canon) > 0)
                else np.empty(0, dtype=np.int64)
            )
            forbidden_l = set(int(x) for x in np.concatenate([forb_canon, forb_crops]).tolist())

            w55_v22, aux_v22, w55_v26, w6_v26, aux_v26 = _build_elig_dicts(
                fold_scale_cv, exclude_arch=held_arch, anchor_counts_by_cell=_anchor_counts_by_cell(syn_tr_global)
            )

            # Explicit pre-flight arch-exclusion assertions on every pool entering `fit_and_eval_v26_split`
            assert all(cells[c].spec.arch != held_arch for c in unsel_pb), f"LOAO leak: {held_arch} in unsel_pb!"
            assert all(w55_pools[c].arch != held_arch for c in w55_v22), f"LOAO leak: {held_arch} in w55_v22!"
            assert all(w55_pools[c].arch != held_arch for c in w55_v26), f"LOAO leak: {held_arch} in w55_v26!"
            assert all(wave6_pools[c].arch != held_arch for c in w6_v26), f"LOAO leak: {held_arch} in w6_v26!"

            lg_dict, meta = fit_and_eval_v26_split(
                raw_cache=rc,
                embs_trim_all=embs_arr,
                view_specs=vspecs,
                nat_global_idx=nat_global_idx,
                nat_tr_local=nat_tr,
                tr_global_base=tr_global,
                y_tr_base=y_tr,
                anchor_syn_global=syn_tr_global,
                unselected_partb_tr_by_cell=unsel_pb,
                eval_global=eval_global,
                w55_elig_v22=w55_v22,
                aux_elig_v22=aux_v22,
                w55_elig_v26=w55_v26,
                wave6_elig_v26=w6_v26,
                aux_elig_v26=aux_v26,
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
            )
            meta.pop("arms", None)
            for k_rm in list(meta.keys()):
                if k_rm.endswith("_state_dict"):
                    meta.pop(k_rm, None)
            torch.save({"logits": lg_dict, "meta": meta, "te_cells": te_cells}, out_npz)

        elif kind == "final_prod":
            rng_fin = np.random.RandomState(SEED + 999)
            syn_full = base.sample_weighted_cell_indices(
                clean_names, cells, cell_global_offsets, 0, rng_fin,
                subset_indices=None, sampling_mode="tiered", n_folds=N_FOLDS,
            )
            unsel_pb_full = _unselected_partb_by_cell(clean_names, None, syn_full)
            full_tr = np.concatenate([syn_full, nat_global_idx])
            full_y = np.r_[np.ones(len(syn_full)), np.zeros(len(nat.seqs))]
            w55_v22, aux_v22, w55_v26, w6_v26, aux_v26 = _build_elig_dicts(
                1.0, exclude_arch=None, anchor_counts_by_cell=_anchor_counts_by_cell(syn_full)
            )
            forb_prod = set(int(x) for x in w55_all_eval_global.tolist())
            if crop_map is not None and len(w55_all_eval_global) > 0:
                w55_c = crop_map[w55_all_eval_global][crop_map[w55_all_eval_global] >= 0]
                forb_prod.update(int(x) for x in w55_c.tolist())

            _, meta = fit_and_eval_v26_split(
                raw_cache=rc,
                embs_trim_all=embs_arr,
                view_specs=vspecs,
                nat_global_idx=nat_global_idx,
                nat_tr_local=np.arange(len(nat.seqs), dtype=np.int64),
                tr_global_base=full_tr,
                y_tr_base=full_y,
                anchor_syn_global=syn_full,
                unselected_partb_tr_by_cell=unsel_pb_full,
                eval_global=np.empty(0, dtype=np.int64),
                w55_elig_v22=w55_v22,
                aux_elig_v22=aux_v22,
                w55_elig_v26=w55_v26,
                wave6_elig_v26=w6_v26,
                aux_elig_v26=aux_v26,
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
            )
            torch.save({"meta": meta, "n_anchor_syn": int(len(syn_full))}, out_npz)
        else:
            raise ValueError(f"Unknown worker task kind={kind!r}")

    def _release_raw_cache_obj(rc_obj: Optional[base.RawTokenCache]) -> None:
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
        view_specs, _ = base.plan_two_view_inputs(
            all_seqs, trim_mode="pre_esm", crop_jitter_prob=args.crop_jitter_prob, seed=SEED, strip_tags=True
        )
        dev_w = str(task_spec_init["device"])
        disp_dev = str(task_spec_init.get("display_device") or dev_w)
        out_npz = Path(task_spec_init["out_npz"])

        def _release_worker_rc() -> None:
            nonlocal raw_cache
            _release_raw_cache_obj(raw_cache)
            raw_cache = None  # type: ignore[assignment]
            gc.collect()

        _execute_split_task(
            task_spec_init, raw_cache, embs_trim_all, view_specs, args, dev_w, disp_dev, out_npz,
            release_raw_cache_fn=_release_worker_rc,
        )
        return {}

    print(
        f"=== PerTokenDetector v2.6 BENCHMARK: 4-Stratum AuxNat + Uncapped W5.5/W6 + r={args.lora_r} (alpha={args.lora_alpha}) "
        f"Per-Epoch/WiSE LoRA (arms={[a.mode_name for a in arm_specs]}, folds={selected_folds}, worker_slots={worker_slots}) ===",
        flush=True,
    )

    h_sig = hashlib.sha256()
    h_sig.update(f"v26|{len(all_seqs)}|{len(nat.seqs)}|{args.crop_jitter_prob:.4f}".encode("utf-8"))
    if all_seqs:
        h_sig.update(all_seqs[0].encode("ascii", errors="ignore"))
        h_sig.update(all_seqs[-1].encode("ascii", errors="ignore"))
    cache_sig = h_sig.hexdigest()[:24]

    reused_pair = base.load_raw_token_cache_dir(raw_cache_dir, sig=cache_sig, load_s_int=False) if args.reuse_raw_cache else None
    raw_cache_reused = reused_pair is not None
    if reused_pair is not None:
        raw_cache, embs_trim_all = reused_pair
        reused_pair = None
        view_specs, _ = base.plan_two_view_inputs(
            all_seqs, trim_mode="pre_esm", crop_jitter_prob=args.crop_jitter_prob, seed=SEED, strip_tags=True
        )
        print(f"[ESM-2 v2.6] Reused verified RawTokenCache ({len(view_specs)} views) from {raw_cache_dir}", flush=True)
    else:
        indist_idx = nat.stratum_indices.get("Pre2021_InDist")
        raw_cache, embs_trim_all, view_specs = extract_v24_raw_cache(
            all_seqs=all_seqs,
            n_naturals=len(nat.seqs),
            esm_loader_fn=esm_loader_fn,
            devices=extract_devs,
            batch_size=args.extract_batch_size,
            crop_jitter_prob=args.crop_jitter_prob,
            indist_nat_indices=indist_idx,
            strip_tags=True,
        )

    mini_arches = [] if args.skip_loao else [a.strip() for a in args.mini_loao_archs.split(",") if a.strip()]
    avail_arches = sorted({cells[n].spec.arch for n in clean_names})
    mini_arches = [a for a in mini_arches if a in avail_arches]

    all_tasks: List[Dict[str, Any]] = []
    for fi in selected_folds:
        all_tasks.append({"kind": "partb_fold", "fold": fi, "name": f"partb_fold_{fi}"})
    if not args.skip_final_prod:
        all_tasks.append({"kind": "final_prod", "name": "final_prod"})
    for arch_s in mini_arches:
        all_tasks.append({"kind": "mini_loao", "arch": arch_s, "fold": 0, "name": f"loao_{arch_s}"})

    coord_crop_map = raw_cache.crop_view_of.copy() if raw_cache.crop_view_of is not None else None
    use_subprocs = (len(all_tasks) > 1) and (len(worker_slots) > 1) and (esm_loader_fn is None)

    task_outputs: Dict[str, Path] = {}
    if use_subprocs:
        if not raw_cache_reused:
            if raw_cache_dir.exists():
                shutil.rmtree(raw_cache_dir)
            base.save_raw_token_cache_dir(raw_cache_dir, cache_sig, raw_cache, embs_trim_all)
        _release_raw_cache_obj(raw_cache)
        raw_cache = None  # type: ignore[assignment]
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

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(worker_slots)) as ex:
            futs = [ex.submit(_launch_subproc, t) for t in all_tasks]
            for ft in concurrent.futures.as_completed(futs):
                tname, t_out = ft.result()
                task_outputs[tname] = t_out
    else:
        if args.save_raw_cache and (not raw_cache_reused) and esm_loader_fn is None:
            if raw_cache_dir.exists():
                shutil.rmtree(raw_cache_dir)
            base.save_raw_token_cache_dir(raw_cache_dir, cache_sig, raw_cache, embs_trim_all)
        dev0 = extract_devs[0]
        par_slots = worker_slots if len(worker_slots) >= 2 else None

        def _release_parent_rc() -> None:
            nonlocal raw_cache
            _release_raw_cache_obj(raw_cache)
            raw_cache = None  # type: ignore[assignment]
            gc.collect()

        for t_idx, tsk in enumerate(all_tasks):
            tname = tsk["name"]
            t_out = work_dir / f"{tname}.pt"
            rel_fn = _release_parent_rc if (esm_loader_fn is None and t_idx == len(all_tasks) - 1) else None
            _execute_split_task(
                tsk, raw_cache, embs_trim_all, view_specs, args, dev0, dev0, t_out,
                par_slots=par_slots,
                release_raw_cache_fn=rel_fn,
            )
            task_outputs[tname] = t_out

    # -------------------------------------------------------------------------
    # Build Mode List (+ Side-by-Side `v24_lora_r8_qkv` & `v25_r32_ffn_wise`!)
    # -------------------------------------------------------------------------
    trained_modes: List[str] = [
        "trim",
        "v21_fused",
        "v22_posneg_scr",
        "v26_head16_frozen",
        "v26_head5_init",
    ]
    cand_modes: List[str] = ["v26_head16_frozen"]
    for a in arm_specs:
        for m_a in (a.mode_name, a.bestep_mode_name, a.wise_mode_name, a.bestwise_mode_name):
            trained_modes.append(m_a)
            cand_modes.append(m_a)

    oof_logits: Dict[str, np.ndarray] = {m: np.full(n_locked_benchmark, np.nan, dtype=np.float32) for m in trained_modes}
    oof_fold_thr: Dict[str, np.ndarray] = {m: np.full(n_locked_benchmark, np.nan, dtype=np.float32) for m in trained_modes}
    oof_fold_idx = np.full(n_locked_benchmark, -1, dtype=np.int32)
    w55_ens_logits: Dict[str, np.ndarray] = {m: np.zeros(len(w55_all_eval_global), dtype=np.float32) for m in trained_modes}

    fold_payloads: Dict[int, Dict[str, Any]] = {}
    expected_eval_globals: set[int] = set()
    for fi in selected_folds:
        fp_i = torch.load(task_outputs[f"partb_fold_{fi}"], map_location="cpu", weights_only=False)
        fold_payloads[fi] = fp_i
        _, nat_te_i = nat_folds[fi]
        syn_te_i = np.concatenate([cell_global_offsets[n][syn_folds[n][fi][1]] for n in clean_names])
        ev_c_i = np.concatenate([syn_te_i, nat_global_idx[nat_te_i]])
        oof_logits["v22_posneg_scr"][ev_c_i] = fp_i["logits"]["v22_posneg_scr"][: len(ev_c_i)]
        expected_eval_globals.update(int(x) for x in ev_c_i.tolist())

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
    ]
    report_modes: List[str] = list(trained_modes)
    ref_has_w55: Dict[str, bool] = {}
    ins_pos = report_modes.index("v26_head5_init") + 1
    for ref_lbl, oof_rp, w55_rp, oof_c, w55_c in ref_specs:
        loaded_r = _try_load_reference_mode(
            ref_lbl, oof_rp, w55_rp, oof_c, w55_c, selected_folds,
            n_locked_benchmark, all_seqs, w55_all_eval_global, expected_eval_globals, oof_logits["v22_posneg_scr"],
        )
        if loaded_r is not None:
            report_modes.insert(ins_pos, ref_lbl)
            ins_pos += 1
            oof_logits[ref_lbl] = loaded_r[0]
            oof_fold_thr[ref_lbl] = np.full(n_locked_benchmark, np.nan, dtype=np.float32)
            has_w = len(loaded_r[1]) == len(w55_all_eval_global)
            ref_has_w55[ref_lbl] = has_w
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
                lg_ev = oof_logits[m][ev_canon_global]
                lg_nat_tr = None
                lg_syn_crop = np.empty(0, dtype=np.float32)
                lg_nat_crop = np.empty(0, dtype=np.float32)
                lg_w55_ev = w55_ens_logits[m] if ref_has_w55[m] else np.empty(0, dtype=np.float32)
            else:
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

            c_auroc, c_pool, c_indist, c_post, c_dark, c_dom = [], [], [], [], [], []
            for cname, st_c, en_c in cell_slices:
                lg_c = syn_s[st_c:en_c]
                tp_c = float(np.mean(lg_c > thr_pool))
                ti_c = float(np.mean(lg_c > thr_indist))
                auc_c = float(roc_auc_score(np.r_[np.ones(len(lg_c)), np.zeros(len(nat_s))], np.r_[lg_c, nat_s]))
                c_auroc.append(auc_c)
                c_pool.append(tp_c)
                c_indist.append(ti_c)
                c_post.append(float(np.mean(lg_c > thr_post)))
                c_dark.append(float(np.mean(lg_c > thr_dark)))
                c_dom.append(float(np.mean(lg_c > thr_dom)) if not np.isnan(thr_dom) else float("nan"))
                res_b_cells[cname][m]["tpr_1pct_pool"].append(tp_c)
                res_b_cells[cname][m]["tpr_1pct_indist"].append(ti_c)
                res_b_cells[cname][m]["auroc"].append(auc_c)

            res_b[m]["cell_bal_auroc"].append(float(np.mean(c_auroc)))
            res_b[m]["cell_bal_tpr_1pct_pool"].append(float(np.mean(c_pool)))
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
                wc_auc, wc_p, wc_i = [], [], []
                for cname, st_we, en_we in w55_eval_slices:
                    lg_wc = lg_w55_ev[st_we:en_we]
                    tp_w = float(np.mean(lg_wc > thr_pool))
                    ti_w = float(np.mean(lg_wc > thr_indist))
                    auc_w = float(roc_auc_score(np.r_[np.ones(len(lg_wc)), np.zeros(len(nat_s))], np.r_[lg_wc, nat_s]))
                    wc_auc.append(auc_w)
                    wc_p.append(tp_w)
                    wc_i.append(ti_w)
                    res_w55_cells[cname][m]["tpr_1pct_pool"].append(tp_w)
                    res_w55_cells[cname][m]["tpr_1pct_indist"].append(ti_w)
                res_b[m]["w55_cell_bal_auroc"].append(float(np.mean(wc_auc)))
                res_b[m]["w55_cell_bal_tpr_1pct_pool"].append(float(np.mean(wc_p)))
                res_b[m]["w55_cell_bal_tpr_1pct_indist"].append(float(np.mean(wc_i)))

        # Summarize Section 1d (Epoch 1..5 Trajectory) and Section 1e (Fine-Grained WiSE-FT Curve)
        init_curve_pt = _eval_fold_curve_point(
            all_lg["v26_head5_init"], n_syn_eval, n_eval_tot, w55_ev_st, n_w55_ev, te_strata, cell_slices, w55_eval_slices
        )
        init_oob_m = fold_meta.get("init_oob_metrics", {})

        for arm in arm_specs:
            arm_m = fold_meta["arms"][arm.arm_key]
            for ep_rec in arm_m.get("epoch_records", []):
                ev_arr_ep = ep_rec.get("eval_logits", np.empty(0, dtype=np.float32))
                if len(ev_arr_ep) >= n_eval_tot:
                    pt_ep = _eval_fold_curve_point(
                        ev_arr_ep, n_syn_eval, n_eval_tot, w55_ev_st, n_w55_ev, te_strata, cell_slices, w55_eval_slices
                    )
                    epoch_curve_rows.append(
                        {
                            "fold": fi,
                            "arm": arm.mode_name,
                            "epoch": ep_rec["epoch"],
                            "is_bestep": ep_rec["is_bestep"],
                            "train_loss": ep_rec["train_loss"],
                            "train_tau_nat": ep_rec["train_tau_nat"],
                            "oob_q99": ep_rec["oob_metrics"].get("oob_nat_q99", float("nan")),
                            "oob_tpr1": ep_rec["oob_metrics"].get("oob_tpr1", float("nan")),
                            "oob_pauc2": ep_rec["oob_metrics"].get("oob_pauc2", float("nan")),
                            **pt_ep,
                        }
                    )
                ep_rec.pop("eval_logits", None)

            # Section 1e: alpha = 0.00 (`v26_head5_init`), intermediate `wise_alphas`, and alpha = 1.00 (`endpoint`)
            wise_curve_rows.append(
                {
                    "fold": fi,
                    "arm": arm.mode_name,
                    "alpha_tag": "0.00 (init)",
                    "oob_q99": init_oob_m.get("oob_nat_q99", float("nan")),
                    "oob_tpr1": init_oob_m.get("oob_tpr1", float("nan")),
                    "oob_pauc2": init_oob_m.get("oob_pauc2", float("nan")),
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
                    pt_w = _eval_fold_curve_point(
                        ev_arr_w, n_syn_eval, n_eval_tot, w55_ev_st, n_w55_ev, te_strata, cell_slices, w55_eval_slices
                    )
                    star_w = "*" if (arm_m["bestwise_epoch"] == arm.epochs and abs(arm_m["bestwise_alpha"] - a_f) < 1e-6) else ""
                    wise_curve_rows.append(
                        {
                            "fold": fi,
                            "arm": arm.mode_name,
                            "alpha_tag": f"{a_f:.2f}{star_w}",
                            "oob_q99": w_rec["oob_metrics"].get("oob_nat_q99", float("nan")),
                            "oob_tpr1": w_rec["oob_metrics"].get("oob_tpr1", float("nan")),
                            "oob_pauc2": w_rec["oob_metrics"].get("oob_pauc2", float("nan")),
                            **pt_w,
                        }
                    )
                w_rec.pop("eval_logits", None)

            if not seen_1p0:
                end_pt = _eval_fold_curve_point(
                    all_lg[arm.mode_name], n_syn_eval, n_eval_tot, w55_ev_st, n_w55_ev, te_strata, cell_slices, w55_eval_slices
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
                        "oob_pauc2": end_oob.get("oob_pauc2", float("nan")),
                        **end_pt,
                    }
                )
            if arm_m["bestwise_epoch"] != arm.epochs:
                bw_pt = _eval_fold_curve_point(
                    all_lg[arm.bestwise_mode_name],
                    n_syn_eval,
                    n_eval_tot,
                    w55_ev_st,
                    n_w55_ev,
                    te_strata,
                    cell_slices,
                    w55_eval_slices,
                )
                bw_ep = int(arm_m["bestwise_epoch"])
                bw_a = float(arm_m["bestwise_alpha"])
                bw_oob = arm_m.get("bestwise_oob_metrics") or (
                    arm_m["epoch_records"][bw_ep - 1]["oob_metrics"]
                    if (arm_m.get("epoch_records") and 1 <= bw_ep <= len(arm_m["epoch_records"]))
                    else {}
                )
                wise_curve_rows.append(
                    {
                        "fold": fi,
                        "arm": arm.mode_name,
                        "alpha_tag": f"{bw_a:.2f} (ep{bw_ep})*",
                        "oob_q99": bw_oob.get("oob_nat_q99", float("nan")),
                        "oob_tpr1": bw_oob.get("oob_tpr1", float("nan")),
                        "oob_pauc2": bw_oob.get("oob_pauc2", float("nan")),
                        **bw_pt,
                    }
                )
            arm_m.pop("logits", None)

        fold_ckpt_entries.append({"fold": fi, **fold_meta})

    mini_loao_res: Dict[str, Dict[str, Dict[str, float]]] = {}
    for arch_s in mini_arches:
        lp = torch.load(task_outputs[f"loao_{arch_s}"], map_location="cpu", weights_only=False)
        lg_l = lp["logits"]
        te_cells = lp["te_cells"]
        n_syn_l = sum(len(syn_folds[c][0][1]) for c in te_cells)
        mini_loao_res[arch_s] = {}
        for m in trained_modes:
            syn_l = lg_l[m][:n_syn_l]
            nat_l = lg_l[m][n_syn_l:]
            thr_p = float(np.quantile(nat_l, 0.99))
            c_aucs, c_tprs = [], []
            cur_l = 0
            for c in te_cells:
                kl = len(syn_folds[c][0][1])
                sc_l = syn_l[cur_l : cur_l + kl]
                cur_l += kl
                c_aucs.append(float(roc_auc_score(np.r_[np.ones(kl), np.zeros(len(nat_l))], np.r_[sc_l, nat_l])))
                c_tprs.append(float(np.mean(sc_l > thr_p)))
            mini_loao_res[arch_s][m] = {"auroc": float(np.mean(c_aucs)), "tpr_1pct_pool": float(np.mean(c_tprs))}

    def _nat_thresholds_for(mode_s: str) -> Dict[str, float]:
        nat_lg = oof_logits[mode_s][nat_global_idx]
        valid_m = ~np.isnan(nat_lg)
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

    scored_v26 = []
    for cm in cand_modes:
        cb_p = float(np.mean(res_b[cm]["cell_bal_tpr_1pct_pool"]))
        cb_auc = float(np.mean(res_b[cm]["cell_bal_auroc"]))
        dm_f = float(np.nanmean(res_b[cm]["fpr_dark_at_indist1"]))
        ex_f = float(np.nanmean(res_b[cm]["fpr_domains_at_indist1"]))
        ok_f = (np.isnan(dm_f) or dm_f <= 0.025) and (np.isnan(ex_f) or ex_f <= 0.025)
        # Keep W5.5 stress holdout strictly untouched even for winner_mode artifact selection (matching v2.5)
        scored_v26.append(((1 if ok_f else 0, cb_p, cb_auc), cm))
    scored_v26.sort(key=lambda x: x[0], reverse=True)
    winner_mode = scored_v26[0][1]

    ckpt_out = Path(args.checkpoint_out)
    src_meta = None
    if not args.skip_final_prod and "final_prod" in task_outputs:
        fp = torch.load(task_outputs["final_prod"], map_location="cpu", weights_only=False)
        src_meta = fp["meta"]
    elif fold_ckpt_entries:
        src_meta = fold_ckpt_entries[0]

    if src_meta is not None:
        saved_by_mode: Dict[str, Path] = {}
        p_h16 = ckpt_out.with_name(f"{ckpt_out.stem}_head16_frozen{ckpt_out.suffix}")
        save_v26_checkpoint(
            p_h16, "v26_head16_frozen", src_meta["preprocessor_state_dict"], src_meta["head16_state_dict"],
            thresholds=_nat_thresholds_for("v26_head16_frozen"), metadata={"folds_evaluated": selected_folds},
        )
        saved_by_mode["v26_head16_frozen"] = p_h16

        a_w = float(args.wise_alpha)
        for arm in arm_specs:
            arm_m = src_meta["arms"][arm.arm_key]
            init_sd = src_meta[f"{arm.init_head_key}_state_dict"]

            # 1) Endpoint (`ep=epochs, alpha=1.0`)
            p_arm = ckpt_out.with_name(f"{ckpt_out.stem}_{arm.mode_name}{ckpt_out.suffix}")
            save_v26_checkpoint(
                p_arm, arm.mode_name, src_meta["preprocessor_state_dict"], arm_m["head_sd"],
                thresholds=_nat_thresholds_for(arm.mode_name),
                metadata={"folds_evaluated": selected_folds, "spectrum": arm_m["spectrum"]},
                lora_state_dict=arm_m["lora_sd"], lora_config=arm_m["lora_cfg"], wise_scale_mult=1.0,
            )
            saved_by_mode[arm.mode_name] = p_arm

            # 2) OOB-val `bestep` (`alpha=1.0`)
            p_be = ckpt_out.with_name(f"{ckpt_out.stem}_{arm.bestep_mode_name}{ckpt_out.suffix}")
            save_v26_checkpoint(
                p_be, arm.bestep_mode_name, src_meta["preprocessor_state_dict"], arm_m["bestep_head_sd"],
                thresholds=_nat_thresholds_for(arm.bestep_mode_name),
                metadata={
                    "folds_evaluated": selected_folds,
                    "best_epoch": arm_m["best_epoch"],
                    "spectrum": arm_m["spectrum_bestep"],
                },
                lora_state_dict=arm_m["bestep_lora_sd"], lora_config=arm_m["lora_cfg"], wise_scale_mult=1.0,
            )
            saved_by_mode[arm.bestep_mode_name] = p_be

            # 3) Standard WiSE-FT (`alpha=args.wise_alpha` on endpoint)
            wise_sd = {k: (1.0 - a_w) * init_sd[k] + a_w * arm_m["head_sd"][k] for k in arm_m["head_sd"]}
            p_wis = ckpt_out.with_name(f"{ckpt_out.stem}_{arm.wise_mode_name}{ckpt_out.suffix}")
            save_v26_checkpoint(
                p_wis, arm.wise_mode_name, src_meta["preprocessor_state_dict"], wise_sd,
                thresholds=_nat_thresholds_for(arm.wise_mode_name),
                metadata={"folds_evaluated": selected_folds, "wise_alpha": a_w, "spectrum": arm_m["spectrum"]},
                lora_state_dict=arm_m["lora_sd"], lora_config=arm_m["lora_cfg"], wise_scale_mult=a_w,
            )
            saved_by_mode[arm.wise_mode_name] = p_wis

            # 4) Leak-free OOB-selected `bestwise` (`bestwise_epoch`, `bestwise_alpha`)
            p_bw = ckpt_out.with_name(f"{ckpt_out.stem}_{arm.bestwise_mode_name}{ckpt_out.suffix}")
            save_v26_checkpoint(
                p_bw, arm.bestwise_mode_name, src_meta["preprocessor_state_dict"], arm_m["bestwise_head_sd"],
                thresholds=_nat_thresholds_for(arm.bestwise_mode_name),
                metadata={
                    "folds_evaluated": selected_folds,
                    "bestwise_epoch": arm_m["bestwise_epoch"],
                    "bestwise_alpha": arm_m["bestwise_alpha"],
                },
                lora_state_dict=arm_m["bestwise_lora_sd"],
                lora_config=arm_m["lora_cfg"],
                wise_scale_mult=float(arm_m["bestwise_alpha"]),
            )
            saved_by_mode[arm.bestwise_mode_name] = p_bw

        shutil.copy2(saved_by_mode[winner_mode], ckpt_out)
        print(f"[Select v2.6 Winner] Selected `{winner_mode}` -> {ckpt_out}", flush=True)

    if args.fold_checkpoints_out:
        f_out = Path(args.fold_checkpoints_out)
        f_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format_version": "v2.6_folds",
                "selected_winner": winner_mode,
                "evaluated_folds": selected_folds,
                "wise_alpha": float(args.wise_alpha),
                "wise_alphas": parse_wise_alphas(args.wise_alphas),
                "folds": fold_ckpt_entries,
            },
            f_out,
        )
        print(f"[saved] v2.6 fold checkpoints -> {f_out}", flush=True)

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

    if args.w55_stress_out and len(w55_all_eval_global) > 0 and w55_eval_slices:
        w55_p = Path(args.w55_stress_out)
        w55_p.parent.mkdir(parents=True, exist_ok=True)
        w55_write_modes = [m for m in report_modes if (m not in ref_has_w55 or ref_has_w55[m])]
        w_hdr = ["cell", "arch", "conditioning", "local_idx", "global_idx", "raw_len", "int_len"] + [
            f"ens_logit_{m}" for m in w55_write_modes
        ]
        w_lines = ["\t".join(w_hdr)]
        for cname, st_we, _en_we in w55_eval_slices:
            wp = w55_pools[cname]
            for k_i, gi in enumerate(w55_eval_offsets[cname]):
                pos_we = st_we + k_i
                row_w = [
                    cname, wp.arch, wp.conditioning, str(k_i), str(int(gi)),
                    str(len(all_seqs[int(gi)])), str(len(view_specs[int(gi)][1])),
                ] + [f"{float(w55_ens_logits[m][pos_we]):.5f}" for m in w55_write_modes]
                w_lines.append("\t".join(row_w))
        w55_p.write_text("\n".join(w_lines) + "\n", encoding="utf-8")
        print(f"[written] Wave-5.5 unseen stress-eval predictions ({len(w_lines) - 1} rows) -> {w55_p}", flush=True)

    def mv(m: str, k: str) -> float:
        arr = np.asarray(res_b[m].get(k, []), dtype=np.float64)
        if arr.size == 0 or bool(np.all(np.isnan(arr))):
            return float("nan")
        return float(np.nanmean(arr))

    def fpct(v: float, w: int = 7) -> str:
        return f"{'n/a':>{w}}" if math.isnan(v) else f"{v * 100:{w - 1}.1f}%"

    f0_meta = fold_ckpt_entries[0] if fold_ckpt_entries else {}
    rep: List[str] = []
    rep.append("=" * 158)
    rep.append(
        f"PER-TOKEN DETECTOR v2.6 REPORT: 4-STRATUM AUX NATURALS + UNCAPPED W5.5/W6 + r={args.lora_r} (alpha={args.lora_alpha}) PER-EPOCH / WiSE-FT LoRA"
    )
    rep.append("=" * 158)
    rep.append(
        f"  Protocol: folds={selected_folds}/{N_FOLDS}, arms={[a.mode_name for a in arm_specs]} (q=0.985 locked), "
        f"v26_neg_canon={f0_meta.get('n_total_neg_canon_v26', 0)} (aux_nat={f0_meta.get('n_mined_aux_nat_v26', 0)} "
        f"{f0_meta.get('per_stratum_mined_nat_v26', {})}, >q98.5={f0_meta.get('n_neg_above_q985_v26', 0)}), "
        f"w55_mined={f0_meta.get('n_mined_w55_v26', 0)}, w6_mined={f0_meta.get('n_mined_w6_v26', 0)}, "
        f"oob_val=({f0_meta.get('n_oob_val_nat', 0)} nat, {f0_meta.get('n_oob_val_syn', 0)} syn) | Winner={winner_mode}"
    )
    rep.append("")
    rep.append(f"1. HEADLINE PART B: CELL-BALANCED (31 CELLS) & OPERATING POINTS (FOLDS={selected_folds}):")
    rep.append(
        f"  {'Mode':<26} | {'CB AUROC':>8} | {'pAUC@2%':>7} | {'CB@1%Pool':>9} | {'FoldSD':>6} | {'CB@1%InD':>8} | "
        f"{'CB@1%Post':>9} | {'CB@1%Dark':>9} | {'CB@1%Dom':>8} | {'Z-Match':>7} | {'Nat R2':>7}"
    )
    rep.append("  " + "-" * 130)
    for m in report_modes:
        fsd = float(np.std(res_b[m]["cell_bal_tpr_1pct_pool"])) * 100.0
        r2_s = f"{mv(m,'oos_r2_nat')*100:+6.1f}%" if not math.isnan(mv(m, "oos_r2_nat")) else "   n/a "
        rep.append(
            f"  {m:<26} | {mv(m,'cell_bal_auroc'):8.3f} | {mv(m,'pauroc_2pct'):7.4f} | "
            f"{mv(m,'cell_bal_tpr_1pct_pool')*100:8.2f}% | {fsd:5.2f}% | "
            f"{mv(m,'cell_bal_tpr_1pct_indist')*100:7.2f}% | {fpct(mv(m,'cell_bal_tpr_1pct_post'),9)} | "
            f"{fpct(mv(m,'cell_bal_tpr_1pct_dark'),9)} | {fpct(mv(m,'cell_bal_tpr_1pct_domains'),8)} | "
            f"{mv(m,'z_matched_auroc'):7.3f} | {r2_s}"
        )

    rep.append("")
    rep.append("1b. LOGIT CALIBRATION & RIGHT-TAIL SPREAD AUDIT (EVALUATED OOF FOLDS):")
    rep.append(
        f"  {'Mode':<26} | {'Nat q50':>8} | {'Nat q95':>8} | {'Nat q99':>8} | {'Nat Max':>8} | "
        f"{'Syn q25':>8} | {'Syn q50':>8} | {'Syn q75':>8} | {'SynMax':>8} | {'q50-q99':>8}"
    )
    rep.append("  " + "-" * 122)
    for m in report_modes:
        nat_oof = oof_logits[m][nat_global_idx]
        syn_oof = oof_logits[m][len(nat.seqs) : n_locked_benchmark]
        nv = nat_oof[~np.isnan(nat_oof)]
        sv = syn_oof[~np.isnan(syn_oof)]
        if len(nv) > 0 and len(sv) > 0:
            nq50, nq95, nq99, nmax = np.quantile(nv, [0.50, 0.95, 0.99, 1.0])
            sq25, sq50, sq75, smax = np.quantile(sv, [0.25, 0.50, 0.75, 1.0])
            rep.append(
                f"  {m:<26} | {nq50:+8.2f} | {nq95:+8.2f} | {nq99:+8.2f} | {nmax:+8.2f} | "
                f"{sq25:+8.2f} | {sq50:+8.2f} | {sq75:+8.2f} | {smax:+8.2f} | {sq50 - nq99:+8.2f}"
            )

    if fold_spectra:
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
        rep.append("1d. EPOCH-BY-EPOCH TRAJECTORY (EP 1..5; * = LEAK-FREE OOB-VAL SELECTED `bestep`):")
        rep.append(
            f"  {'Fold / Arm / Ep':<28} | {'TrLoss':>6} | {'tau_nat':>7} | {'OOB q99':>7} | {'OOB@1%':>7} | "
            f"{'PB AUC':>6} | {'PB@1%P':>7} | {'PB@1%I':>7} | {'PB@1%Dk':>7} | {'Dk@InD1':>7} | {'Nat q99':>7} | "
            f"{'W55 AUC':>7} | {'W55@1%P':>7} | {'W55@1%I':>7}"
        )
        rep.append("  " + "-" * 150)
        for er in epoch_curve_rows:
            st_mark = "*" if er["is_bestep"] else " "
            lbl_e = f"F{er['fold']} {er['arm']} ep{er['epoch']}{st_mark}"
            oq = f"{er['oob_q99']:+7.2f}" if not math.isnan(er["oob_q99"]) else "    n/a"
            ot = f"{er['oob_tpr1']*100:6.2f}%" if not math.isnan(er["oob_tpr1"]) else "    n/a"
            wa = f"{er['w55_cb_auroc']:7.3f}" if not math.isnan(er["w55_cb_auroc"]) else "    n/a"
            wp_s = f"{er['w55_cb_pool']*100:6.2f}%" if not math.isnan(er["w55_cb_pool"]) else "    n/a"
            wi_s = f"{er['w55_cb_ind']*100:6.2f}%" if not math.isnan(er["w55_cb_ind"]) else "    n/a"
            dk_f = f"{er['dark_at_ind1']*100:6.2f}%" if not math.isnan(er["dark_at_ind1"]) else "    n/a"
            rep.append(
                f"  {lbl_e:<28} | {er['train_loss']:6.4f} | {er['train_tau_nat']:+7.2f} | {oq} | {ot} | "
                f"{er['pb_cb_auroc']:6.3f} | {er['pb_cb_pool']*100:6.2f}% | {er['pb_cb_ind']*100:6.2f}% | "
                f"{er['pb_cb_dark']*100:6.2f}% | {dk_f} | {er['nat_q99']:+7.2f} | {wa} | {wp_s} | {wi_s}"
            )

    if wise_curve_rows:
        rep.append("")
        rep.append("1e. FINE-GRAINED WiSE-FT INTERPOLATION CURVE (alpha in {0.00, 0.35, 0.50, 0.65, 0.80, 1.00}):")
        rep.append(
            f"  {'Fold / Arm':<22} | {'alpha':<12} | {'OOB q99':>7} | {'OOB@1%':>7} | {'OOBpAUC':>7} | "
            f"{'PB AUC':>6} | {'PB@1%P':>7} | {'PB@1%I':>7} | {'PB@1%Dk':>7} | {'Dk@InD1':>7} | {'Nat q99':>7} | "
            f"{'W55 AUC':>7} | {'W55@1%P':>7} | {'W55@1%I':>7}"
        )
        rep.append("  " + "-" * 150)
        for wr in wise_curve_rows:
            lbl_w = f"F{wr['fold']} {wr['arm']}"
            oq = f"{wr['oob_q99']:+7.2f}" if not math.isnan(wr["oob_q99"]) else "    n/a"
            ot = f"{wr['oob_tpr1']*100:6.2f}%" if not math.isnan(wr["oob_tpr1"]) else "    n/a"
            op = f"{wr['oob_pauc2']:7.4f}" if not math.isnan(wr["oob_pauc2"]) else "    n/a"
            wa = f"{wr['w55_cb_auroc']:7.3f}" if not math.isnan(wr["w55_cb_auroc"]) else "    n/a"
            wp_s = f"{wr['w55_cb_pool']*100:6.2f}%" if not math.isnan(wr["w55_cb_pool"]) else "    n/a"
            wi_s = f"{wr['w55_cb_ind']*100:6.2f}%" if not math.isnan(wr["w55_cb_ind"]) else "    n/a"
            dk_f = f"{wr['dark_at_ind1']*100:6.2f}%" if not math.isnan(wr["dark_at_ind1"]) else "    n/a"
            rep.append(
                f"  {lbl_w:<22} | {wr['alpha_tag']:<12} | {oq} | {ot} | {op} | "
                f"{wr['pb_cb_auroc']:6.3f} | {wr['pb_cb_pool']*100:6.2f}% | {wr['pb_cb_ind']*100:6.2f}% | "
                f"{wr['pb_cb_dark']*100:6.2f}% | {dk_f} | {wr['nat_q99']:+7.2f} | {wa} | {wp_s} | {wi_s}"
            )

    w55_show_modes = [m for m in report_modes if len(res_b[m].get("w55_cell_bal_tpr_1pct_pool", [])) > 0]
    if w55_eval_slices and w55_show_modes:
        rep.append("")
        rep.append(
            f"2. HELD-OUT WAVE-5.5 HARD-EVADER STRESS-TEST ({len(w55_all_eval_global)} UNSEEN SEQS ACROSS {len(w55_eval_slices)} CELLS, <25%-ID TO TRAIN SYN & 12K NAT):"
        )
        rep.append(
            f"  {'Mode':<26} | {'W55 CB AUROC':>12} | {'W55 CB TPR@1%Pool':>17} | {'W55 CB FNR@1%Pool':>17} | {'W55 CB TPR@1%InD':>16} | {'Pooled@1%Pool':>13}"
        )
        rep.append("  " + "-" * 114)
        for m in w55_show_modes:
            w_tpr = mv(m, "w55_cell_bal_tpr_1pct_pool")
            rep.append(
                f"  {m:<26} | {mv(m,'w55_cell_bal_auroc'):12.3f} | {w_tpr*100:16.2f}% | {(1.0-w_tpr)*100:16.2f}% | "
                f"{mv(m,'w55_cell_bal_tpr_1pct_indist')*100:15.2f}% | {mv(m,'w55_tpr_1pct_pool')*100:12.2f}%"
            )

        tbl_cols = [
            m
            for m in (
                "v24_lora_r8_qkv",
                "v25_r32_ffn_wise",
                "lora_r32_qkv_bestep",
                "lora_r32_qkv_wise",
                "lora_r32_qkv_ffn",
                "lora_r32_qkv_ffn_bestep",
                "lora_r32_qkv_ffn_wise",
                "lora_r32_qkv_ffn_bestwise",
            )
            if m in w55_show_modes
        ]
        if not tbl_cols:
            tbl_cols = w55_show_modes[-min(6, len(w55_show_modes)) :]
        sort_m = winner_mode if winner_mode in w55_show_modes else tbl_cols[-1]
        rep.append("")
        rep.append(f"2b. PER-CELL UNSEEN WAVE-5.5 HOLD-OUT FNR @ 1% POOL FPR (SORTED HARDEST -> EASIEST BY `{sort_m}`):")
        hdr_w = f"  {'W5.5 Holdout Cell':<25} | {'Arch':<11} | {'Cond':<9} | {'N_ev':>4} | " + " | ".join(f"{c[-12:]:>12}" for c in tbl_cols)
        rep.append(hdr_w)
        rep.append("  " + "-" * (len(hdr_w) - 2))
        w55_rows = [
            (1.0 - float(np.mean(res_w55_cells[c][sort_m]["tpr_1pct_pool"])), c, en_w - st_w)
            for c, st_w, en_w in w55_eval_slices
        ]
        w55_rows.sort(key=lambda x: -x[0])
        for _, cname, n_ev_c in w55_rows:
            wp = w55_pools[cname]
            vals_w = [(1.0 - float(np.mean(res_w55_cells[cname][mk]["tpr_1pct_pool"]))) * 100.0 for mk in tbl_cols]
            rep.append(
                f"  {cname:<25} | {wp.arch:<11} | {wp.conditioning:<9} | {n_ev_c:4d} | "
                + " | ".join(f"{v:11.1f}%" for v in vals_w)
            )

    rep.append("")
    rep.append("3. SUBGROUP FALSE POSITIVE, CONSTRUCT-CROP & THRESHOLD AUDIT:")
    rep.append(
        f"  {'Mode':<26} | {'Dark@InD1%':>10} | {'Post@InD1%':>10} | {'ExDom@InD1%':>11} | {'ExDom@Pool1%':>12} | "
        f"{'AA-Out@1%':>9} | {'E+K+A@1%':>8} | {'CropNatFPR':>10} | {'CropSynTPR':>10} | {'Mean q99':>9}"
    )
    rep.append("  " + "-" * 134)
    for m in report_modes:
        q99_m = mv(m, "fold_q99_pool")
        rep.append(
            f"  {m:<26} | {mv(m,'fpr_dark_at_indist1')*100:9.2f}% | {mv(m,'fpr_post_at_indist1')*100:9.2f}% | "
            f"{fpct(mv(m,'fpr_domains_at_indist1'),11)} | {fpct(mv(m,'fpr_domains_at_pool1'),12)} | "
            f"{mv(m,'fpr_himahal_at_pool1')*100:8.2f}% | {mv(m,'fpr_eka_at_pool1')*100:7.2f}% | "
            f"{fpct(mv(m,'crop_nat_fpr_pool1'),10)} | {fpct(mv(m,'crop_syn_tpr_pool1'),10)} | {q99_m:+8.2f}"
        )

    if mini_loao_res:
        rep.append("")
        rep.append("4. HEADLINE HARD-EVADER MINI-LOAO (UNSEEN ARCHITECTURE ZERO-SHOT TRANSFER, FOLD 0):")
        loao_show = [
            m
            for m in (
                "v22_posneg_scr",
                "v26_head16_frozen",
                "lora_r32_qkv_bestep",
                "lora_r32_qkv_wise",
                "lora_r32_qkv_ffn_bestep",
                "lora_r32_qkv_ffn_wise",
                "lora_r32_qkv_ffn_bestwise",
            )
            if m in trained_modes
        ]
        hdr_l = f"  {'Held-Out Arch':<16} | " + " | ".join(f"{m[-18:]:>18}" for m in loao_show)
        rep.append(hdr_l)
        rep.append("  " + "-" * (len(hdr_l) - 2))
        for arch_s in mini_arches:
            cols_l = [
                f"{mini_loao_res[arch_s][m]['auroc']:.3f} ({mini_loao_res[arch_s][m]['tpr_1pct_pool']*100:4.1f}%)"
                for m in loao_show
            ]
            rep.append(f"  {arch_s:<16} | " + " | ".join(f"{c:>18}" for c in cols_l))

    cell_cols = [
        m
        for m in (
            "v24_lora_r8_qkv",
            "v25_r32_ffn_wise",
            "lora_r32_qkv_bestep",
            "lora_r32_qkv_wise",
            "lora_r32_qkv_ffn",
            "lora_r32_qkv_ffn_bestep",
            "lora_r32_qkv_ffn_wise",
            "lora_r32_qkv_ffn_bestwise",
        )
        if m in report_modes
    ]
    if not cell_cols:
        cell_cols = report_modes[-min(6, len(report_modes)) :]
    sort_c = winner_mode if winner_mode in report_modes else cell_cols[-1]
    rep.append("")
    rep.append(f"5. PER-CELL FNR @ 1% POOL FPR (= EVASION RATE, SORTED HARDEST -> EASIEST BY `{sort_c}`):")
    hdr_c = f"  {'Cell':<25} | {'Arch':<11} | {'Cond':<9} | {'N':>4} | " + " | ".join(f"{c[-12:]:>12}" for c in cell_cols)
    rep.append(hdr_c)
    rep.append("  " + "-" * (len(hdr_c) - 2))
    cell_rows = [(1.0 - float(np.mean(res_b_cells[c][sort_c]["tpr_1pct_pool"])), c) for c in clean_names]
    cell_rows.sort(key=lambda x: -x[0])
    for _, cname in cell_rows:
        sp = cells[cname].spec
        vals_c = [(1.0 - float(np.mean(res_b_cells[cname][mk]["tpr_1pct_pool"]))) * 100.0 for mk in cell_cols]
        rep.append(
            f"  {cname:<25} | {sp.arch:<11} | {sp.conditioning:<9} | {len(cells[cname].seqs):4d} | "
            + " | ".join(f"{v:11.1f}%" for v in vals_c)
        )

    midlayer_info: Dict[str, Any] = {}
    mid_out_arg = getattr(args, "midlayer_acts_out", None)
    if mid_out_arg is not None and str(mid_out_arg).strip() != "":
        f0_for_mid = fold_payloads[0]["meta"] if 0 in fold_payloads else (fold_ckpt_entries[0] if fold_ckpt_entries else None)
        sec6_lines, midlayer_info = collect_and_analyze_v26_midlayer_activations(
            out_path=Path(mid_out_arg),
            all_seqs=all_seqs,
            view_specs=view_specs,
            nat=nat,
            nat_global_idx=nat_global_idx,
            nat_folds=nat_folds,
            cells=cells,
            clean_names=clean_names,
            cell_global_offsets=cell_global_offsets,
            syn_folds=syn_folds,
            n_locked_benchmark=n_locked_benchmark,
            w55_pools=w55_pools,
            w55_cell_names=w55_cell_names,
            w55_eval_offsets=w55_eval_offsets,
            w55_all_eval_global=w55_all_eval_global,
            oof_fold_idx=oof_fold_idx,
            winner_mode=winner_mode,
            oof_winner_logits=oof_logits[winner_mode],
            w55_winner_logits=w55_ens_logits.get(winner_mode, np.empty(0, dtype=np.float32)),
            fold0_meta=f0_for_mid,
            arm_specs=arm_specs,
            wise_alpha_default=float(args.wise_alpha),
            devices=extract_devs,
            batch_size=args.eval_batch_size,
            esm_loader_fn=esm_loader_fn,
        )
        rep.extend(sec6_lines)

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
        "epoch_curve": epoch_curve_rows,
        "wise_curve": wise_curve_rows,
        "midlayer_info": midlayer_info,
    }


@torch.no_grad()
def collect_and_analyze_v26_midlayer_activations(
    out_path: Optional[Path],
    all_seqs: Sequence[str],
    view_specs: Sequence[Tuple[str, str, int]],
    nat: base.NatSeqData,
    nat_global_idx: np.ndarray,
    nat_folds: Sequence[Tuple[np.ndarray, np.ndarray]],
    cells: Dict[str, base.CellSeqData],
    clean_names: Sequence[str],
    cell_global_offsets: Dict[str, np.ndarray],
    syn_folds: Dict[str, List[Tuple[np.ndarray, np.ndarray]]],
    n_locked_benchmark: int,
    w55_pools: Dict[str, base.Wave55CellPool],
    w55_cell_names: Sequence[str],
    w55_eval_offsets: Dict[str, np.ndarray],
    w55_all_eval_global: np.ndarray,
    oof_fold_idx: np.ndarray,
    winner_mode: str,
    oof_winner_logits: np.ndarray,
    w55_winner_logits: np.ndarray,
    fold0_meta: Optional[Dict[str, Any]],
    arm_specs: Sequence[V26ArmSpec],
    wise_alpha_default: float,
    devices: Sequence[str],
    batch_size: int = 80,
    esm_loader_fn: Any = None,
) -> Tuple[List[str], Dict[str, Any]]:
    """Collect ESM-2 `L6` & `L12` (plus `L24` & `L33`) interior activations during v2.6 evaluation,
    save compact aligned tensors to `out_path`, and run a leak-free Fold-0 probe testing whether
    homology-conditioned generators (`PoET-2`, `Dayhoff`, `ProtMamba`) leave middle-layer (`L6`/`L12`)
    inductive-bias signatures that attenuate by `L24`/`L33`.
    """
    t0 = time.time()
    loader = esm_loader_fn if esm_loader_fn is not None else _default_esm_loader
    devs = list(devices) if devices else ["cpu"]

    # Assemble canonical benchmark (`12k` nat + `31` Part-B cells) + `W5.5` stress-eval row table
    target_globals = np.concatenate(
        [np.arange(n_locked_benchmark, dtype=np.int64), w55_all_eval_global.astype(np.int64)]
    )
    N_rows = len(target_globals)
    split_role: List[str] = [""] * N_rows
    source_arr: List[str] = [""] * N_rows
    arch_arr: List[str] = [""] * N_rows
    cond_arr: List[str] = [""] * N_rows
    oof_fold_rows = np.full(N_rows, -2, dtype=np.int32)
    winner_logit_rows = np.full(N_rows, np.nan, dtype=np.float32)

    for li in range(len(nat.seqs)):
        gi = int(nat_global_idx[li])
        split_role[gi] = "partb_natural"
        source_arr[gi] = str(nat.strata[li])
        arch_arr[gi] = "Natural"
        cond_arr[gi] = "natural"
        oof_fold_rows[gi] = int(oof_fold_idx[gi])
        winner_logit_rows[gi] = float(oof_winner_logits[gi])

    for cname in clean_names:
        sp = cells[cname].spec
        for gi_raw in cell_global_offsets[cname]:
            gi = int(gi_raw)
            split_role[gi] = "partb_synthetic"
            source_arr[gi] = cname
            arch_arr[gi] = str(sp.arch)
            cond_arr[gi] = str(sp.conditioning)
            oof_fold_rows[gi] = int(oof_fold_idx[gi])
            winner_logit_rows[gi] = float(oof_winner_logits[gi])

    cur_w = n_locked_benchmark
    pos_w = 0
    for cname in w55_cell_names:
        wp = w55_pools[cname]
        for _gi_raw in w55_eval_offsets[cname]:
            split_role[cur_w] = "w55_stress_synthetic"
            source_arr[cur_w] = cname
            arch_arr[cur_w] = str(wp.arch)
            cond_arr[cur_w] = str(wp.conditioning)
            oof_fold_rows[cur_w] = -2
            if pos_w < len(w55_winner_logits):
                winner_logit_rows[cur_w] = float(w55_winner_logits[pos_w])
            cur_w += 1
            pos_w += 1

    nat_tr0, nat_te0 = nat_folds[0]
    syn_tr0_all = np.concatenate([cell_global_offsets[c][syn_folds[c][0][0]] for c in clean_names])
    syn_te0_all = np.concatenate([cell_global_offsets[c][syn_folds[c][0][1]] for c in clean_names])
    fold0_is_train = np.zeros(N_rows, dtype=bool)
    fold0_is_train[nat_global_idx[nat_tr0]] = True
    fold0_is_train[syn_tr0_all] = True

    indist_mask_local = np.asarray(nat.strata) == "Pre2021_InDist"
    indist_tr0_rows = nat_global_idx[nat_tr0[indist_mask_local[nat_tr0]]]
    if len(indist_tr0_rows) == 0:
        indist_tr0_rows = nat_global_idx[nat_tr0]

    raw_lens = np.array([len(all_seqs[int(g)]) for g in target_globals], dtype=np.int32)
    int_lens = np.array([len(view_specs[int(g)][1]) for g in target_globals], dtype=np.int32)

    load_lock = threading.Lock()
    worker_models: List[Tuple[nn.Module, Any, Tuple[int, int, int, int]]] = []
    for dev_s in devs:
        with load_lock:
            m_esm, alphabet = loader()
        m_esm.requires_grad_(False)
        m_esm = _cast_esm_backbone_cuda(patch_esm2_sdpa(m_esm), dev_s)
        m_esm.eval()
        p_layers = _resolve_v26_probe_layers(len(m_esm.layers))
        worker_models.append((m_esm, alphabet, p_layers))

    l6_i, l12_i, l24_i, l33_i = worker_models[0][2]
    layer_tags = ("L6", "L12", "L24", "L33")
    layer_idx_map = {"L6": l6_i, "L12": l12_i, "L24": l24_i, "L33": l33_i}
    req_layers = sorted({l6_i, l12_i, l24_i, l33_i})

    print(
        f"[MidLayer v2.6] Collecting interior L6/L12 (+ L24/L33) activations across {N_rows:,} benchmark + W5.5 "
        f"sequences on {devs} (resolved 1-idx layers={layer_idx_map})...",
        flush=True,
    )

    # Subpass A: Fit leak-free Fold-0 InDist natural per-AA means & 64-PC subspaces across {L6, L12, L24, L33}
    rng_fit = np.random.RandomState(SEED + 612)
    fit_rows = (
        np.sort(rng_fit.choice(indist_tr0_rows, size=1200, replace=False))
        if len(indist_tr0_rows) > 1200
        else np.sort(indist_tr0_rows)
    )
    n_fit = len(fit_rows)
    samples_per_seq = 8
    aa_sums = {lt: torch.zeros((n_fit, 20, D_EMB), dtype=torch.float32) for lt in layer_tags}
    aa_cnts = torch.zeros((n_fit, 20), dtype=torch.float32)
    tok_samps = {lt: torch.zeros((n_fit, samples_per_seq, D_EMB), dtype=torch.float16) for lt in layer_tags}
    tok_samp_aa = torch.full((n_fit, samples_per_seq), -1, dtype=torch.int16)

    fit_order = np.argsort([len(view_specs[int(fit_rows[k])][0]) for k in range(n_fit)])[::-1]
    fit_shards = [fit_order[w :: len(devs)] for w in range(len(devs))]

    def _fit_worker(w_i: int, dev_s: str, f_pos_arr: np.ndarray) -> None:
        m_esm, alphabet, _ = worker_models[w_i]
        bc = alphabet.get_batch_converter()
        amp_en = bool(str(dev_s).startswith("cuda") and torch.cuda.is_bf16_supported())
        for st in range(0, len(f_pos_arr), batch_size):
            b_pos = f_pos_arr[st : st + batch_size]
            b_specs = [view_specs[int(target_globals[int(fit_rows[int(p)])])] for p in b_pos]
            _, _, b_toks = bc([(f"f_{k}", sp[0]) for k, sp in enumerate(b_specs)])
            b_toks = b_toks.to(dev_s, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_en):
                reps = m_esm(b_toks, repr_layers=req_layers, return_contacts=False)["representations"]
            r_by_lt = {lt: reps[layer_idx_map[lt]].float() for lt in layer_tags}
            for k, p_raw in enumerate(b_pos):
                p_i = int(p_raw)
                _s_esm, s_int, tok_off = b_specs[k]
                L_i = len(s_int)
                if L_i <= 0:
                    continue
                aa_np = np.fromiter((AA_TO_ID[ch] for ch in s_int), dtype=np.int64, count=L_i)
                aa_t = torch.from_numpy(aa_np).to(dev_s)
                cnt = torch.zeros(20, device=dev_s, dtype=torch.float32)
                cnt.index_add_(0, aa_t, torch.ones_like(aa_t, dtype=torch.float32))
                aa_cnts[p_i] = cnt.cpu()

                rng_s = np.random.RandomState(SEED + 9000 + p_i)
                take = min(samples_per_seq, L_i)
                pick = rng_s.choice(L_i, size=take, replace=False)
                pick_t = torch.from_numpy(pick).to(dev_s, dtype=torch.long)
                tok_samp_aa[p_i, :take] = aa_t[pick_t].to(torch.int16).cpu()

                for lt in layer_tags:
                    tl = r_by_lt[lt][k, tok_off : tok_off + L_i]
                    sl = torch.zeros((20, D_EMB), device=dev_s, dtype=torch.float32)
                    sl.index_add_(0, aa_t, tl)
                    aa_sums[lt][p_i] = sl.cpu()
                    tok_samps[lt][p_i, :take] = tl[pick_t].half().cpu()

    if len(devs) == 1:
        _fit_worker(0, devs[0], fit_shards[0])
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(devs)) as ex:
            for ft in [ex.submit(_fit_worker, w, devs[w], fit_shards[w]) for w in range(len(devs))]:
                ft.result()

    dev0 = devs[0]
    tot_aa_cnt = aa_cnts.sum(dim=0).clamp(min=1.0).unsqueeze(1)
    n_pcs = 64
    mu_aa_cpu: Dict[str, torch.Tensor] = {}
    M_cpu: Dict[str, torch.Tensor] = {}
    W_pca_cpu: Dict[str, torch.Tensor] = {}
    SD_pca_cpu: Dict[str, torch.Tensor] = {}

    valid_samp_pos = [
        (p_i, int((tok_samp_aa[p_i] >= 0).sum().item()))
        for p_i in range(n_fit)
        if int((tok_samp_aa[p_i] >= 0).sum().item()) > 0
    ]
    for lt in layer_tags:
        mu_l = aa_sums[lt].sum(dim=0) / tot_aa_cnt  # (20, 1280)
        mu_aa_cpu[lt] = mu_l
        if valid_samp_pos:
            chunks_c = []
            for p_i, n_v in valid_samp_pos:
                aa_p = tok_samp_aa[p_i, :n_v].long()
                chunks_c.append(tok_samps[lt][p_i, :n_v].float() - mu_l[aa_p])
            mat_c = torch.cat(chunks_c, dim=0).to(dev0)
            m_vec = mat_c.mean(dim=0)
            mat_m = mat_c - m_vec.unsqueeze(0)
            _, S_v, Vt_v = torch.linalg.svd(mat_m, full_matrices=False)
            k_take = min(n_pcs, Vt_v.size(0))
            W_l = torch.zeros((D_EMB, n_pcs), device=dev0, dtype=torch.float32)
            SD_l = torch.ones(n_pcs, device=dev0, dtype=torch.float32)
            W_l[:, :k_take] = Vt_v[:k_take].T
            dof = max(1.0, float(mat_m.size(0) - 1))
            SD_l[:k_take] = (S_v[:k_take] / math.sqrt(dof)).clamp(min=1e-4)
            M_cpu[lt] = m_vec.cpu()
            W_pca_cpu[lt] = W_l.cpu()
            SD_pca_cpu[lt] = SD_l.cpu()
        else:
            M_cpu[lt] = torch.zeros(D_EMB, dtype=torch.float32)
            W_pca_cpu[lt] = torch.zeros((D_EMB, n_pcs), dtype=torch.float32)
            SD_pca_cpu[lt] = torch.ones(n_pcs, dtype=torch.float32)

    del aa_sums, aa_cnts, tok_samps, tok_samp_aa

    # Subpass B: Stream all `N_rows` sequences across `devs`, collecting L6/L12/L24/L33 means, L6/L12 stds,
    # 64-PC mean & q90(|z|) summaries, and 30 token-manifold / inter-layer trajectory scalars!
    L6_mean = torch.zeros((N_rows, D_EMB), dtype=torch.float16)
    L6_std = torch.zeros((N_rows, D_EMB), dtype=torch.float16)
    L12_mean = torch.zeros((N_rows, D_EMB), dtype=torch.float16)
    L12_std = torch.zeros((N_rows, D_EMB), dtype=torch.float16)
    L24_frz_mean = torch.zeros((N_rows, D_EMB), dtype=torch.float16)
    L33_frz_mean = torch.zeros((N_rows, D_EMB), dtype=torch.float16)

    pca64_mean = {lt: torch.zeros((N_rows, n_pcs), dtype=torch.float16) for lt in layer_tags}
    pca64_q90 = {lt: torch.zeros((N_rows, n_pcs), dtype=torch.float16) for lt in layer_tags}

    scalar_names = [
        # Per-layer off-manifold residual norms (16): [0..15]
        "off6_mean", "off6_std", "off6_q90", "off6_q99",
        "off12_mean", "off12_std", "off12_q90", "off12_q99",
        "off24_mean", "off24_std", "off24_q90", "off24_q99",
        "off33_mean", "off33_std", "off33_q90", "off33_q99",
        # Per-layer centered norm & adjacent token step means (8): [16..23]
        "norm6_mean", "step6_mean",
        "norm12_mean", "step12_mean",
        "norm24_mean", "step24_mean",
        "norm33_mean", "step33_mean",
        # Inter-layer directional cosines & off-manifold attenuation ratios (8): [24..31]
        "cos6_12_mean", "cos6_12_q10",
        "cos12_24_mean", "cos12_24_q10",
        "cos24_33_mean", "cos24_33_q10",
        "off12_to_off24_ratio", "off6_to_off24_ratio",
    ]
    tok_scalars = np.zeros((N_rows, len(scalar_names)), dtype=np.float32)

    row_order = np.argsort([len(view_specs[int(target_globals[r])][0]) for r in range(N_rows)])[::-1]
    row_shards = [row_order[w :: len(devs)] for w in range(len(devs))]

    def _stream_worker(w_i: int, dev_s: str, r_arr: np.ndarray) -> None:
        m_esm, alphabet, _ = worker_models[w_i]
        bc = alphabet.get_batch_converter()
        amp_en = bool(str(dev_s).startswith("cuda") and torch.cuda.is_bf16_supported())
        mu_d = {lt: mu_aa_cpu[lt].to(dev_s) for lt in layer_tags}
        M_d = {lt: M_cpu[lt].to(dev_s) for lt in layer_tags}
        W_d = {lt: W_pca_cpu[lt].to(dev_s) for lt in layer_tags}
        SD_d = {lt: SD_pca_cpu[lt].to(dev_s) for lt in layer_tags}
        q_probs = torch.tensor([0.90, 0.99], device=dev_s, dtype=torch.float32)

        for st in range(0, len(r_arr), batch_size):
            b_rows = r_arr[st : st + batch_size]
            b_specs = [view_specs[int(target_globals[int(r)])] for r in b_rows]
            _, _, b_toks = bc([(f"s_{k}", sp[0]) for k, sp in enumerate(b_specs)])
            b_toks = b_toks.to(dev_s, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_en):
                reps = m_esm(b_toks, repr_layers=req_layers, return_contacts=False)["representations"]
            r_by_lt = {lt: reps[layer_idx_map[lt]].float() for lt in layer_tags}

            for k, r_raw in enumerate(b_rows):
                ri = int(r_raw)
                _s_esm, s_int, tok_off = b_specs[k]
                L_i = len(s_int)
                if L_i <= 0:
                    continue
                aa_np = np.fromiter((AA_TO_ID[ch] for ch in s_int), dtype=np.int64, count=L_i)
                aa_t = torch.from_numpy(aa_np).to(dev_s)

                t6 = r_by_lt["L6"][k, tok_off : tok_off + L_i]
                t12 = r_by_lt["L12"][k, tok_off : tok_off + L_i]
                t24 = r_by_lt["L24"][k, tok_off : tok_off + L_i]
                t33 = r_by_lt["L33"][k, tok_off : tok_off + L_i]

                L6_mean[ri] = t6.mean(dim=0).half().cpu()
                L12_mean[ri] = t12.mean(dim=0).half().cpu()
                L24_frz_mean[ri] = t24.mean(dim=0).half().cpu()
                L33_frz_mean[ri] = t33.mean(dim=0).half().cpu()
                if L_i > 1:
                    L6_std[ri] = t6.std(dim=0, unbiased=False).half().cpu()
                    L12_std[ri] = t12.std(dim=0, unbiased=False).half().cpu()

                c_by_lt: Dict[str, torch.Tensor] = {}
                nrm_by_lt: Dict[str, torch.Tensor] = {}
                off_means: Dict[str, float] = {}
                sc_row = np.zeros(len(scalar_names), dtype=np.float32)

                for li_tag, (lt, tl) in enumerate((("L6", t6), ("L12", t12), ("L24", t24), ("L33", t33))):
                    cl = tl - mu_d[lt][aa_t]
                    c_by_lt[lt] = cl
                    nrm_l = torch.sqrt(torch.sum(cl ** 2, dim=-1) + 1e-8)
                    nrm_by_lt[lt] = nrm_l

                    cl_m = cl - M_d[lt]
                    zl = (cl_m @ W_d[lt]) / SD_d[lt]
                    rec_l = (zl * SD_d[lt]) @ W_d[lt].T
                    off_l = torch.sqrt(torch.sum((cl_m - rec_l) ** 2, dim=-1) + 1e-8) / 20.0

                    pca64_mean[lt][ri] = zl.mean(dim=0).half().cpu()
                    pca64_q90[lt][ri] = torch.quantile(zl.abs(), 0.90, dim=0).half().cpu()

                    o_mean = float(off_l.mean().item())
                    o_std = float(off_l.std(unbiased=False).item()) if L_i > 1 else 0.0
                    o_q90, o_q99 = torch.quantile(off_l, q_probs).tolist()
                    off_means[lt] = o_mean
                    base_o = 4 * li_tag
                    sc_row[base_o : base_o + 4] = (o_mean, o_std, float(o_q90), float(o_q99))

                    st_mean = (
                        float((torch.sqrt(torch.sum((cl[1:] - cl[:-1]) ** 2, dim=-1) + 1e-8) / 25.0).mean().item())
                        if L_i > 1
                        else 0.0
                    )
                    sc_row[16 + 2 * li_tag] = float((nrm_l / 25.0).mean().item())
                    sc_row[16 + 2 * li_tag + 1] = st_mean

                for ci_idx, (lt_a, lt_b) in enumerate((("L6", "L12"), ("L12", "L24"), ("L24", "L33"))):
                    cos_ab = torch.sum(c_by_lt[lt_a] * c_by_lt[lt_b], dim=-1) / (nrm_by_lt[lt_a] * nrm_by_lt[lt_b])
                    sc_row[24 + 2 * ci_idx] = float(cos_ab.mean().item())
                    sc_row[24 + 2 * ci_idx + 1] = float(torch.quantile(cos_ab, 0.10).item())

                denom24 = max(1e-4, off_means["L24"])
                sc_row[30] = float(off_means["L12"] / denom24)
                sc_row[31] = float(off_means["L6"] / denom24)
                tok_scalars[ri] = sc_row

    if len(devs) == 1:
        _stream_worker(0, devs[0], row_shards[0])
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(devs)) as ex:
            for ft in [ex.submit(_stream_worker, w, devs[w], row_shards[w]) for w in range(len(devs))]:
                ft.result()

    # Optional Subpass C: Collect Fold-0 leak-free LoRA-adapted L24/L33 means on evaluated rows (`~fold0_is_train`)
    eval_row_indices = np.where(~fold0_is_train)[0].astype(np.int64)
    L24_lora_eval_mean: Optional[torch.Tensor] = None
    L33_lora_eval_mean: Optional[torch.Tensor] = None
    L6_lora_eval_mean: Optional[torch.Tensor] = None
    L12_lora_eval_mean: Optional[torch.Tensor] = None
    lora_eval_scale_mult = 0.0

    if fold0_meta is not None and len(eval_row_indices) > 0:
        arm_match: Optional[Tuple[V26ArmSpec, str]] = None
        for a_sp in arm_specs:
            if winner_mode == a_sp.mode_name:
                arm_match = (a_sp, "end")
            elif winner_mode == a_sp.bestep_mode_name:
                arm_match = (a_sp, "bestep")
            elif winner_mode == a_sp.wise_mode_name:
                arm_match = (a_sp, "wise")
            elif winner_mode == a_sp.bestwise_mode_name:
                arm_match = (a_sp, "bestwise")
        if arm_match is not None and arm_match[0].arm_key in fold0_meta.get("arms", {}):
            a_sp, kind_w = arm_match
            arm_m0 = fold0_meta["arms"][a_sp.arm_key]
            lcfg0 = arm_m0["lora_cfg"]
            if kind_w == "bestep":
                lsd0, smult0 = arm_m0["bestep_lora_sd"], 1.0
            elif kind_w == "wise":
                lsd0, smult0 = arm_m0["lora_sd"], float(wise_alpha_default)
            elif kind_w == "bestwise":
                lsd0, smult0 = arm_m0["bestwise_lora_sd"], float(arm_m0["bestwise_alpha"])
            else:
                lsd0, smult0 = arm_m0["lora_sd"], 1.0
            lora_eval_scale_mult = smult0

            m0_esm, alpha0, _ = worker_models[0]
            inject_esm2_lora_v26(
                m0_esm,
                start_layer_1idx=lcfg0["start_layer_1idx"],
                end_layer_1idx=lcfg0["end_layer_1idx"],
                r=lcfg0["r"],
                alpha=lcfg0["alpha"],
                attn_dropout=0.0,
                ffn_dropout=0.0,
                target_projs=tuple(lcfg0.get("target_projs", ALL_V26_PROJS)),
            )
            m0_esm.to(dev0)
            load_lora_state_dict(m0_esm, lsd0)
            set_lora_scale_mult(m0_esm, smult0)
            m0_esm.eval()

            ev_specs = [view_specs[int(target_globals[int(r)])] for r in eval_row_indices]
            ev_stats = _extract_window_layer_pool_stats(m0_esm, alpha0, ev_specs, device=dev0, batch_size=batch_size)
            L24_lora_eval_mean = ev_stats["L24_mean"]
            L33_lora_eval_mean = ev_stats["L33_mean"]
            if int(lcfg0["start_layer_1idx"]) <= l12_i:
                L6_lora_eval_mean = ev_stats["L6_mean"]
                L12_lora_eval_mean = ev_stats["L12_mean"]

    del worker_models
    gc.collect()
    if any(str(d).startswith("cuda") for d in devs):
        torch.cuda.empty_cache()

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format_version": "v2.6_eval_midlayer_activations",
                "esm_model_name": "esm2_t33_650M_UR50D",
                "resolved_layers_1idx": layer_idx_map,
                "winner_mode": winner_mode,
                "lora_eval_scale_mult": float(lora_eval_scale_mult),
                "global_idx": target_globals,
                "split_role": split_role,
                "source": source_arr,
                "arch": arch_arr,
                "conditioning": cond_arr,
                "oof_fold": oof_fold_rows,
                "fold0_is_train": fold0_is_train,
                "raw_len": raw_lens,
                "int_len": int_lens,
                "winner_logit": winner_logit_rows,
                "L6_mean": L6_mean,
                "L6_std": L6_std,
                "L12_mean": L12_mean,
                "L12_std": L12_std,
                "L24_frozen_mean": L24_frz_mean,
                "L33_frozen_mean": L33_frz_mean,
                "eval_row_indices": eval_row_indices,
                "L24_lora_eval_mean": L24_lora_eval_mean,
                "L33_lora_eval_mean": L33_lora_eval_mean,
                "L6_lora_eval_mean": L6_lora_eval_mean,
                "L12_lora_eval_mean": L12_lora_eval_mean,
                "fold0_indist_manifold": {
                    "mu_aa": mu_aa_cpu,
                    "M": M_cpu,
                    "W_pca64": W_pca_cpu,
                    "SD_pca64": SD_pca_cpu,
                },
                "pca64_mean": pca64_mean,
                "pca64_q90": pca64_q90,
                "token_manifold_feature_names": scalar_names,
                "token_manifold_scalars": torch.from_numpy(tok_scalars),
            },
            out_p,
        )
        sz_mb = out_p.stat().st_size / (1024.0 * 1024.0)
        print(
            f"[saved] v2.6 L6/L12 (+ L24/L33) evaluation activations ({N_rows:,} seqs, {sz_mb:.1f} MiB, "
            f"{time.time() - t0:.1f}s) -> {out_p}",
            flush=True,
        )

    # Fit leak-free Fold-0 layerwise probes strictly on Fold-0 training sequences (`fold0_is_train == True`)
    # and evaluate on Fold-0 held-out Part-B (`nat_te0` + `syn_te0_all`) & unseen Wave-5.5 stress holdout!
    def _layer_feat_block(lt: str, li_idx: int) -> np.ndarray:
        return np.hstack(
            [
                pca64_mean[lt].float().numpy(),
                pca64_q90[lt].float().numpy(),
                tok_scalars[:, 4 * li_idx : 4 * li_idx + 4],
                tok_scalars[:, 16 + 2 * li_idx : 16 + 2 * li_idx + 2],
            ]
        ).astype(np.float32)

    f_L6 = _layer_feat_block("L6", 0)
    f_L12 = _layer_feat_block("L12", 1)
    f_L24 = _layer_feat_block("L24", 2)
    f_L33 = _layer_feat_block("L33", 3)
    f_inter_mid = tok_scalars[:, [24, 25]].astype(np.float32)
    f_inter_all = tok_scalars[:, 24:32].astype(np.float32)

    probe_feature_sets: List[Tuple[str, np.ndarray]] = [
        ("L6_probe", f_L6),
        ("L12_probe", f_L12),
        ("L6_L12_mid", np.hstack([f_L6, f_L12, f_inter_mid])),
        ("L24_L33_frz", np.hstack([f_L24, f_L33, tok_scalars[:, [28, 29]]])),
        ("L6_12_24_33", np.hstack([f_L6, f_L12, f_L24, f_L33, f_inter_all])),
    ]

    tr_rows = np.where(fold0_is_train)[0]
    y_tr_probe = np.array([0.0 if split_role[r] == "partb_natural" else 1.0 for r in tr_rows], dtype=np.float32)
    probe_scores_all: Dict[str, np.ndarray] = {}
    for p_name, X_mat in probe_feature_sets:
        sc = StandardScaler().fit(X_mat[tr_rows])
        X_tr_s = np.nan_to_num(sc.transform(X_mat[tr_rows]), nan=0.0, posinf=10.0, neginf=-10.0)
        X_all_s = np.nan_to_num(sc.transform(X_mat), nan=0.0, posinf=10.0, neginf=-10.0)
        if len(np.unique(y_tr_probe)) >= 2:
            clf = LogisticRegression(C=0.20, max_iter=400, solver="lbfgs", random_state=SEED)
            clf.fit(X_tr_s, y_tr_probe.astype(np.int32))
            probe_scores_all[p_name] = clf.decision_function(X_all_s).astype(np.float32)
        else:
            reg = Ridge(alpha=25.0).fit(X_tr_s, y_tr_probe)
            probe_scores_all[p_name] = reg.predict(X_all_s).astype(np.float32)

    probe_names = [nm for nm, _ in probe_feature_sets]
    has_f0_win = bool(np.all(~np.isnan(winner_logit_rows[nat_global_idx[nat_te0]])) and np.all(~np.isnan(winner_logit_rows[syn_te0_all])))
    if has_f0_win:
        probe_scores_all["v26_winner"] = winner_logit_rows
        probe_names.append("v26_winner")

    nat_te0_rows = nat_global_idx[nat_te0]
    pb_cell_te0_rows = {c: cell_global_offsets[c][syn_folds[c][0][1]] for c in clean_names}
    w55_cell_rows: Dict[str, np.ndarray] = {}
    cur_wr = n_locked_benchmark
    for cname in w55_cell_names:
        k_w = len(w55_eval_offsets[cname])
        if k_w > 0:
            w55_cell_rows[cname] = np.arange(cur_wr, cur_wr + k_w, dtype=np.int64)
            cur_wr += k_w

    def _eval_group_tpr_auroc(p_nm: str, cell_row_map: Dict[str, np.ndarray], cell_subset: Sequence[str]) -> Tuple[float, float]:
        s_all = probe_scores_all[p_nm]
        nat_v = s_all[nat_te0_rows]
        thr1 = float(np.quantile(nat_v, 0.99))
        aucs, tprs = [], []
        for c in cell_subset:
            r_c = cell_row_map.get(c)
            if r_c is None or len(r_c) == 0:
                continue
            syn_v = s_all[r_c]
            if np.any(np.isnan(syn_v)):
                continue
            tprs.append(float(np.mean(syn_v > thr1)))
            aucs.append(float(roc_auc_score(np.r_[np.ones(len(syn_v)), np.zeros(len(nat_v))], np.r_[syn_v, nat_v])))
        if not tprs:
            return float("nan"), float("nan")
        return float(np.mean(aucs)), float(np.mean(tprs))

    sec6: List[str] = []
    sec6.append("")
    sec6.append(
        f"6. EARLY/MIDDLE-LAYER (L{l6_i}, L{l12_i}) vs. DEEP-LAYER (L{l24_i}, L{l33_i}) ACTIVATION & HOMOLOGY-BIAS PROBE (FOLD 0 LEAK-FREE):"
    )
    hdr_p = (
        f"  {'Eval Split / Cond Group':<28} | "
        + " | ".join(f"{pn:>14}" for pn in probe_names)
        + " |  off12/24 | cos12_24"
    )
    sec6.append(hdr_p)
    sec6.append("  " + "-" * (len(hdr_p) - 2))

    cond_groups_pb = [("PartB All (31 cells)", list(clean_names))]
    for cg in ("homolog", "structure", "uncond"):
        sub_c = [c for c in clean_names if cells[c].spec.conditioning == cg]
        if sub_c:
            cond_groups_pb.append((f"PartB {cg} ({len(sub_c)} cells)", sub_c))

    summary_dict: Dict[str, Dict[str, Tuple[float, float]]] = {}
    for grp_lbl, sub_c in cond_groups_pb:
        r_union = np.concatenate([pb_cell_te0_rows[c] for c in sub_c if len(pb_cell_te0_rows[c]) > 0])
        off_rat = float(np.mean(tok_scalars[r_union, 30])) if len(r_union) > 0 else float("nan")
        cos_12_24 = float(np.mean(tok_scalars[r_union, 26])) if len(r_union) > 0 else float("nan")
        summary_dict[grp_lbl] = {}
        cols_s = []
        for pn in probe_names:
            auc_g, tpr_g = _eval_group_tpr_auroc(pn, pb_cell_te0_rows, sub_c)
            summary_dict[grp_lbl][pn] = (auc_g, tpr_g)
            cols_s.append(f"{auc_g:.3f} ({tpr_g*100:4.1f}%)" if not math.isnan(auc_g) else "          n/a ")
        sec6.append(f"  {grp_lbl:<28} | " + " | ".join(f"{cs:>14}" for cs in cols_s) + f" | {off_rat:9.3f} | {cos_12_24:8.3f}")

    if w55_cell_rows:
        cond_groups_w55 = [("W5.5 All (13 cells)", list(w55_cell_rows.keys()))]
        for cg in ("homolog", "structure", "uncond"):
            sub_w = [c for c in w55_cell_rows if w55_pools[c].conditioning == cg]
            if sub_w:
                cond_groups_w55.append((f"W5.5 {cg} ({len(sub_w)} cells)", sub_w))
        for grp_lbl, sub_w in cond_groups_w55:
            r_union = np.concatenate([w55_cell_rows[c] for c in sub_w])
            off_rat = float(np.mean(tok_scalars[r_union, 30]))
            cos_12_24 = float(np.mean(tok_scalars[r_union, 26]))
            summary_dict[grp_lbl] = {}
            cols_s = []
            for pn in probe_names:
                auc_g, tpr_g = _eval_group_tpr_auroc(pn, w55_cell_rows, sub_w)
                summary_dict[grp_lbl][pn] = (auc_g, tpr_g)
                cols_s.append(f"{auc_g:.3f} ({tpr_g*100:4.1f}%)" if not math.isnan(auc_g) else "          n/a ")
            sec6.append(f"  {grp_lbl:<28} | " + " | ".join(f"{cs:>14}" for cs in cols_s) + f" | {off_rat:9.3f} | {cos_12_24:8.3f}")

    # Per-cell spotlight on all homolog & structure cells (+ top uncond evaders)
    spotlight_cells = [
        c for c in clean_names
        if cells[c].spec.conditioning in ("homolog", "structure")
        or c in ("poet2_fulldist", "EvoDiff", "evo_640m_qlfix", "dplm_650m_base", "dayhoff_170m_fulldist")
    ]
    if spotlight_cells:
        sec6.append("")
        sec6.append("  6b. PER-CELL HOMOLOGY / STRUCTURE / EVADER LAYERWISE TPR @ 1% POOL FPR (FOLD 0 PART-B):")
        hdr_sp = (
            f"  {'Cell':<24} | {'Cond':<9} | "
            + " | ".join(f"{pn:>12}" for pn in probe_names)
            + " |  off12/24 | cos12_24"
        )
        sec6.append(hdr_sp)
        sec6.append("  " + "-" * (len(hdr_sp) - 2))
        for c in spotlight_cells:
            r_c = pb_cell_te0_rows[c]
            off_rat = float(np.mean(tok_scalars[r_c, 30])) if len(r_c) > 0 else float("nan")
            cos_12_24 = float(np.mean(tok_scalars[r_c, 26])) if len(r_c) > 0 else float("nan")
            cols_c = []
            for pn in probe_names:
                _auc_c, tpr_c = _eval_group_tpr_auroc(pn, pb_cell_te0_rows, [c])
                cols_c.append(f"{tpr_c*100:11.1f}%" if not math.isnan(tpr_c) else "        n/a ")
            sec6.append(
                f"  {c:<24} | {cells[c].spec.conditioning:<9} | "
                + " | ".join(cols_c)
                + f" | {off_rat:9.3f} | {cos_12_24:8.3f}"
            )

    return sec6, {
        "saved_path": str(out_path) if out_path is not None else None,
        "resolved_layers_1idx": layer_idx_map,
        "summary": summary_dict,
    }


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Train & benchmark PerTokenDetector v2.6 (4-Stratum Aux Naturals + Uncapped W5.5/W6 + Per-Epoch/WiSE r=32 FFN LoRA)."
    )
    ap.add_argument("--natural-fasta", type=str, default=None)
    ap.add_argument("--wave5-dir", type=str, default=str(REPO_ROOT / "sequences_wave5_filtered"))
    ap.add_argument("--wave55-dir", type=str, default=str(REPO_ROOT / "sequences_wave55_filtered"))
    ap.add_argument("--wave6-dir", type=str, default=str(REPO_ROOT / "sequences_wave6_filtered"))
    ap.add_argument(
        "--aux-natural-fasta",
        type=str,
        default=str(REPO_ROOT / "round2" / "natural_aux_hardmine_v26.fasta"),
    )
    ap.add_argument("--aux-nat-caps", type=str, default=DEFAULT_V26_AUX_NAT_CAPS_STR)
    ap.add_argument("--aux-nat-fallback-cap", type=int, default=1500)
    ap.add_argument("--aux-nat-v22-cap-per-stratum", type=int, default=1500)
    ap.add_argument("--v26-nat-bnd-lo-q", type=float, default=0.75)
    ap.add_argument("--v26-nat-upper-q", type=float, default=0.997)
    ap.add_argument("--v26-w55-cap-scale", type=float, default=3.0)
    ap.add_argument("--v26-w55-mine-margin", type=float, default=2.5)
    ap.add_argument("--wave6-cap-per-cell", type=int, default=0, help="0 = use Option 5A tiered total caps (or uncapped if --v26-disable-syn-cell-caps)")
    ap.add_argument("--wave6-mine-margin", type=float, default=2.5)
    ap.add_argument(
        "--v26-disable-syn-cell-caps",
        action="store_true",
        help="Disable Option 5A difficulty-tiered per-cell total synthetic caps (reverts to uncapped W5.5 + W6).",
    )
    ap.add_argument("--oob-val-nat-size", type=int, default=4000)
    ap.add_argument("--oob-val-partb-per-cell", type=int, default=80)
    ap.add_argument("--oob-val-w55-frac", type=float, default=0.06)
    ap.add_argument("--v24-ref-oof", type=str, default=str(REPO_ROOT / "round2" / "oof_predictions_v2_4.tsv"))
    ap.add_argument("--v24-ref-w55", type=str, default=str(REPO_ROOT / "round2" / "wave55_stress_predictions_v2_4.tsv"))
    ap.add_argument("--v25-ref-oof", type=str, default=str(REPO_ROOT / "round2" / "oof_predictions_v2_5.tsv"))
    ap.add_argument("--v25-ref-w55", type=str, default=str(REPO_ROOT / "round2" / "wave55_stress_predictions_v2_5.tsv"))
    ap.add_argument("--wave55-holdout-frac", type=float, default=0.15)
    ap.add_argument("--wave55-mine-margin", type=float, default=1.0)
    ap.add_argument("--hard-nat-top-frac", type=float, default=0.15)
    ap.add_argument("--hard-nat-weight", type=float, default=2.2)
    ap.add_argument("--posneg-nat-weight", type=float, default=1.35)
    ap.add_argument("--crop-jitter-prob", type=float, default=0.35)
    ap.add_argument("--v22-global-drop-prob", type=float, default=0.30)
    ap.add_argument("--lora-global-drop-prob", type=float, default=0.55)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--folds", type=str, default=None)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--oob-epochs", type=int, default=8)
    ap.add_argument("--head-warmup-epochs", type=int, default=5)
    ap.add_argument("--head-warmup-lr", type=float, default=1.2e-3)
    ap.add_argument("--tail-loss-weight", type=float, default=0.60)
    ap.add_argument("--label-smooth", type=float, default=0.02)
    ap.add_argument("--lora-arms", type=str, default="qkv,ffn", help="Comma-separated arms from {qkv,ffn}")
    ap.add_argument("--lora-start-layer", type=int, default=16)
    ap.add_argument("--lora-end-layer", type=int, default=32)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--attn-lora-dropout", type=float, default=0.10)
    ap.add_argument("--ffn-lora-dropout", type=float, default=0.15)
    ap.add_argument("--lora-epochs", type=int, default=5)
    ap.add_argument("--lora-micro-batch", type=int, default=32)
    ap.add_argument("--attn-lora-lr", type=float, default=1.8e-4)
    ap.add_argument("--ffn-lora-lr", type=float, default=1.2e-4)
    ap.add_argument("--lora-head-lr", type=float, default=2.5e-5)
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
    ap.add_argument("--skip-loao", action="store_true")
    ap.add_argument("--skip-final-prod", action="store_true")
    ap.add_argument("--save-raw-cache", action="store_true")
    ap.add_argument("--reuse-raw-cache", action="store_true")
    ap.add_argument("--raw-cache-dir", type=str, default="/root/plm_gen/_v26_raw_cache")
    ap.add_argument(
        "--checkpoint-out",
        type=str,
        default=str(REPO_ROOT / "round2" / "checkpoints" / "pertoken_detector_v2_6.pt"),
    )
    ap.add_argument("--checkpoint", type=str, default=None)
    ap.add_argument(
        "--fold-checkpoints-out",
        type=str,
        default=str(REPO_ROOT / "round2" / "checkpoints" / "pertoken_detector_v2_6_folds.pt"),
    )
    ap.add_argument("--oof-out", type=str, default=str(REPO_ROOT / "round2" / "oof_predictions_v2_6.tsv"))
    ap.add_argument(
        "--w55-stress-out",
        type=str,
        default=str(REPO_ROOT / "round2" / "wave55_stress_predictions_v2_6.tsv"),
    )
    ap.add_argument(
        "--report-out",
        type=str,
        default=str(REPO_ROOT / "round2" / "train_lora_detector_v2_6_report.txt"),
    )
    ap.add_argument(
        "--midlayer-acts-out",
        type=str,
        default=str(REPO_ROOT / "round2" / "checkpoints" / "v2_6_eval_L6_L12_activations.pt"),
        help="Path to save evaluation L6 & L12 (+ L24/L33) interior activations & token-manifold stats ('' to skip).",
    )
    ap.add_argument("--worker-task-json", type=str, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--lora-subworker-pt", type=str, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--predict-fasta", type=str, default=None)
    ap.add_argument("--predict-out", "--out-tsv", dest="predict_out", type=str, default=None)
    ap.add_argument("--save-midlayer-acts", type=str, default=None, help="Optional .pt output for L6/L12/L24/L33 activations during --predict-fasta")
    ap.add_argument("--window-size", type=int, default=base.MAX_LEN)
    ap.add_argument("--window-stride", type=int, default=256)
    ap.add_argument("--window-agg", type=str, default="max", choices=("max", "mean", "logsumexp"))
    return ap


def main() -> None:
    args = build_argparser().parse_args()
    if args.predict_fasta:
        ckpt_p = Path(args.checkpoint) if args.checkpoint else Path(args.checkpoint_out)
        score_fasta_with_v26_checkpoint(
            checkpoint_path=ckpt_p,
            fasta_path=Path(args.predict_fasta),
            out_tsv=Path(args.predict_out) if args.predict_out else None,
            device=args.device,
            batch_size=args.eval_batch_size,
            window=args.window_size,
            stride=args.window_stride,
            agg=args.window_agg,
            save_midlayer_acts=Path(args.save_midlayer_acts) if args.save_midlayer_acts else None,
        )
        return
    run_v26_pipeline(args)


if __name__ == "__main__":
    main()
