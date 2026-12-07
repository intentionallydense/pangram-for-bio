#!/usr/bin/env python3
"""Clean `v4.4`-Native ESM-2 650M Architecture & Rank Sweep (`round2/train_esm2_v44_sweep.py`).

Zero legacy `v3` baggage, zero hardcoded old training parameters, cryptographic `split_sha256`
provenance enforcement, and full per-job atomic checkpointing + resume.

Conditions evaluated on exact `v4.4` (`round2/v4_split/`, jointly <25%-ID clustered, 1-shard OOB):
  Phase 1 — Single frozen ESM-2 650M extraction pass (100% pair-synced Stage-A views) +
            Multi-layer `188d` (`L12 + L24 + L33 + logit2`, 0 `x_global`, 0 unsigned norms)
            `V27CleanPerTokenDetector` frozen heads:
              * `d_model=128` (individual seeds `s0..s{K-1}` + `K`-seed ensemble)
              * `d_model=256` (individual seeds `s0..s{K-1}` + `K`-seed ensemble)
              * `UniversalPangramReadout` `H_last` (`L33`, `3.8k` params) Stage-A LP baseline & LoRA init
            Runs across all `--head-folds` (default `0,1,2,3,4`) AND all `--head-gen-protocols` on Fold 0
            (reusing the identical Fold-0 `188d` feature tensor since `v4.4` has zero `bg_nat` amputation).
  Phase 2 — Pangram-style Attention-Only LoRA (`q_proj, k_proj, v_proj, out_proj`, 0 FFN, upper layers
            `12..33`, `UniversalPangramReadout` `pooled_plus_eos`, `alpha = r` by default so `scaling = 1.0`,
            LP-FT warmup + OOB-anchored `StratumNatQuantileTracker` + full WiSE-FT grid):
              * `--lora-ranks 2,4,8`
              * Main folds `--lora-folds` (default `0,1`; pass `--phase lora --lora-folds 2,3,4` later to extend!)
              * Fold-0 generalization protocols `--lora-gen-protocols`
                (default `loao_PoET-2,loao_EvoDiff,loao_Dayhoff,loao_ProtMamba,lofo_esm_lineage_strict`)
  Phase 3 — Unified evaluation & reporting (`sweep_report.txt`, `sweep_summary.json`, `oof_predictions_esm2_v44.tsv`):
              * Exact balanced (`25%/stratum`) & unweighted `CB pAUC@2%`, `CB TPR@1%`, `max-stratum TPR@1%`, `AUROC`
              * Family slices (`all_31`, `non_esm_23`, `non_progen_27`, `neutral_19` + conditioning-macro `neutral_19`)
              * Conditioning slices (`uncond`, `structure`, `homolog`, `ec_tag`)
              * OOB->Test 1% FPR calibration audit & OOB-vs-test overfitting delta
              * `Nat12k` vs `AuxV26` per-stratum FPR & construct-crop robustness
              * Per-seed mean ± std vs 3-seed ensemble deltas, LoRA singular-value spectrum & WiSE-FT curves
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import gc
import json
import math
import os
import subprocess
import sys
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

ROUND2_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND2_DIR.parent
V4_DIR_DEFAULT = ROUND2_DIR / "v4_split"
for _p in (ROUND2_DIR, V4_DIR_DEFAULT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import detector_head_v2_7 as hd27  # noqa: E402
import l12_cache_v2_7 as l12c  # noqa: E402
import pangram_lora_detector as pld  # noqa: E402
import train_lora_detector_v2_7 as v27  # noqa: E402
import train_pertoken_detector as base  # noqa: E402
import train_pangram_lora_shootout as pls  # noqa: E402
from pre_gpu_split_gate import run_pre_gpu_split_gate  # noqa: E402
from train_lora_detector_v2_3 import _cast_esm_backbone_cuda, _default_esm_loader, patch_esm2_sdpa  # noqa: E402
from v4_split_loader import (  # noqa: E402
    NAT_STRATA_ORDER,
    V4Dataset,
    V4Split,
    build_v4_split,
    load_v4_dataset,
)

DEFAULT_HEAD_GEN_PROTOCOLS: str = (
    "loao_PoET-2,loao_EvoDiff,loao_Dayhoff,loao_ProtMamba,"
    "lofo_esm_lineage_strict,lofo_structure_strict,lofo_ssm_strict,"
    "lofo_diffusion_strict,loco_homolog_strict"
)
DEFAULT_LORA_GEN_PROTOCOLS: str = (
    "loao_PoET-2,loao_EvoDiff,loao_Dayhoff,loao_ProtMamba,lofo_esm_lineage_strict"
)


# =============================================================================
# 1. Explicit Configuration Helpers & Utilities
# =============================================================================

def parse_int_list(raw: str) -> List[int]:
    return [int(x.strip()) for x in str(raw).split(",") if x.strip()]


def parse_float_list(raw: str) -> List[float]:
    return [float(x.strip()) for x in str(raw).split(",") if x.strip()]


def parse_str_list(raw: str) -> List[str]:
    vals = [x.strip() for x in str(raw).split(",") if x.strip()]
    if len(vals) == 1 and vals[0].lower() in ("none", "empty"):
        return []
    return vals


def resolve_lora_alpha(rank: int, mode: str, rslora_alpha: float = 4.0) -> float:
    """Resolve `alpha` passed to `LoRALinear` (`scaling = alpha / r`):
      - `equal_r`:  alpha = r               -> scaling = 1.0 (clean rank isolation)
      - `double_r`: alpha = 2 * r           -> scaling = 2.0
      - `rslora`:   alpha = c * sqrt(r)     -> scaling = c / sqrt(r)
    """
    r = max(1, int(rank))
    if mode == "equal_r":
        return float(r)
    if mode == "double_r":
        return float(2 * r)
    if mode == "rslora":
        return float(rslora_alpha) * math.sqrt(float(r))
    raise ValueError(f"Unsupported lora_alpha_mode={mode!r}; expected equal_r, double_r, or rslora")


def resolve_devices(devices_arg: str) -> List[str]:
    raw = parse_str_list(devices_arg)
    if raw:
        return raw
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        return [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    return ["cpu"]


def atomic_torch_save(obj: Any, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def verify_artifact_provenance(obj: Dict[str, Any], ds: V4Dataset, oob_shards: int, label: str) -> None:
    got_sha = str(obj.get("split_sha256", ""))
    if got_sha != ds.split_sha256:
        raise RuntimeError(
            f"Artifact {label} split_sha256={got_sha!r} != active {ds.split_version} ({ds.split_sha256!r})!"
        )
    got_oob = int(obj.get("oob_shards", -1))
    if got_oob != int(oob_shards):
        raise RuntimeError(f"Artifact {label} oob_shards={got_oob} != active oob_shards={oob_shards}!")


def weighted_quantile(values: np.ndarray, q: float, weights: Optional[np.ndarray]) -> float:
    vals = np.asarray(values, dtype=np.float64)
    if vals.size == 0:
        return float("nan")
    if weights is None:
        return float(np.quantile(vals, q))
    w = np.asarray(weights, dtype=np.float64)
    order = np.argsort(vals)
    vs = vals[order]
    ws = w[order]
    cdf = np.cumsum(ws)
    tot = float(cdf[-1]) if cdf.size > 0 else 0.0
    if tot <= 0.0:
        return float(np.quantile(vals, q))
    cdf = cdf / tot
    return float(np.interp(float(q), cdf, vs))


def augment_v4_stage_a_pairs(
    sp: V4Split,
    crop_view_of: Optional[np.ndarray],
    crop_weight_share: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Augment `V4Split` canonical training rows with Stage-A pair-synced crop views while conserving
    exact total sample weights AND matched-family pair weights (`pair_neg_weights` <= `w_tr[r_n]`)."""
    views_tr, y_tr, w_tr, st_tr = v27.augment_with_crop_views_weights_and_strata(
        sp.canon_global,
        sp.y_canon,
        sp.w_canon,
        sp.st_canon,
        crop_view_of,
        conserve_parent_weight=True,
        crop_weight_share=crop_weight_share,
    )
    if sp.pair_edges_canon is None or len(sp.pair_edges_canon) == 0 or sp.pair_neg_weights_canon is None:
        return views_tr, y_tr, w_tr, st_tr, None, None

    n_canon = len(sp.canon_global)
    canon_to_crop: Dict[int, int] = {}
    if crop_view_of is not None and len(views_tr) > n_canon:
        crop_pos = np.flatnonzero(crop_view_of[sp.canon_global] >= 0)
        for off_c, crow in enumerate(crop_pos.tolist()):
            canon_to_crop[int(crow)] = n_canon + off_c

    # Reconstruct exact per-edge MF fraction relative to canonical negative weight before crop scaling.
    # Because `augment_with_crop_views_weights_and_strata` applies one global renormalization `scale_g`
    # and splits cropped rows by `(1 - c_sh, c_sh)`, multiplying `w_tr[r_n]` (and `w_tr[r_n_c]`) by
    # `edge_mf_frac = pair_neg_w_canon / w_canon[r_n]` preserves exact MF/bg mass conservation!
    pair_rows: List[Tuple[int, int]] = []
    pair_neg_ws: List[float] = []
    for (r_p_raw, r_n_raw), pn_w_raw in zip(sp.pair_edges_canon.tolist(), sp.pair_neg_weights_canon.tolist()):
        rp, rn = int(r_p_raw), int(r_n_raw)
        w_n_canon_orig = float(sp.w_canon[rn])
        edge_frac = float(pn_w_raw) / max(1e-12, w_n_canon_orig)
        rp_c = canon_to_crop.get(rp)
        rn_c = canon_to_crop.get(rn)
        if rp_c is not None and rn_c is not None:
            pair_rows.append((rp, rn))
            pair_neg_ws.append(float(w_tr[rn]) * edge_frac)
            pair_rows.append((rp_c, rn_c))
            pair_neg_ws.append(float(w_tr[rn_c]) * edge_frac)
        elif rp_c is not None:
            wp_tot = max(1e-12, float(w_tr[rp]) + float(w_tr[rp_c]))
            wn_eff = float(w_tr[rn]) * edge_frac
            pair_rows.append((rp, rn))
            pair_neg_ws.append(wn_eff * (float(w_tr[rp]) / wp_tot))
            pair_rows.append((rp_c, rn))
            pair_neg_ws.append(wn_eff * (float(w_tr[rp_c]) / wp_tot))
        else:
            # If only rn had a crop (should be rare/zero under pair-synced views), keep canonical edge on rn
            pair_rows.append((rp, rn))
            pair_neg_ws.append(float(w_tr[rn]) * edge_frac)

    if not pair_rows:
        return views_tr, y_tr, w_tr, st_tr, None, None
    return (
        views_tr,
        y_tr,
        w_tr,
        st_tr,
        np.array(pair_rows, dtype=np.int64),
        np.array(pair_neg_ws, dtype=np.float32),
    )


def build_eval_view_layout(
    ds: V4Dataset,
    sp: V4Split,
    include_crops: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Build deterministic concatenated `eval_global` view indices and slicing metadata for a `V4Split`."""
    syn_parts: List[np.ndarray] = []
    cell_slices: Dict[str, Tuple[int, int]] = {}
    cur = 0
    for c in sp.test_cells:
        arr = sp.test_syn_by_cell[c]
        cell_slices[c] = (cur, cur + len(arr))
        syn_parts.append(arr)
        cur += len(arr)
    syn_all = np.concatenate(syn_parts) if syn_parts else np.empty(0, dtype=np.int64)

    nat_slice = (cur, cur + len(sp.test_nat_global))
    cur += len(sp.test_nat_global)

    syn_crops = np.empty(0, dtype=np.int64)
    nat_crops = np.empty(0, dtype=np.int64)
    if include_crops and ds.crop_view_of is not None:
        if len(syn_all) > 0:
            sc = ds.crop_view_of[syn_all]
            syn_crops = sc[sc >= 0]
        if len(sp.test_nat_global) > 0:
            nc = ds.crop_view_of[sp.test_nat_global]
            nat_crops = nc[nc >= 0]
    syn_crop_slice = (cur, cur + len(syn_crops))
    cur += len(syn_crops)
    nat_crop_slice = (cur, cur + len(nat_crops))
    cur += len(nat_crops)

    eval_global = np.concatenate([syn_all, sp.test_nat_global, syn_crops, nat_crops]).astype(np.int64)
    assert len(eval_global) == cur
    layout = {
        "test_cells": list(sp.test_cells),
        "cell_slices": cell_slices,
        "nat_slice": nat_slice,
        "syn_crop_slice": syn_crop_slice,
        "nat_crop_slice": nat_crop_slice,
        "total_len": cur,
    }
    return eval_global, layout


def unpack_eval_logits(
    logits: np.ndarray,
    layout: Dict[str, Any],
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    lg = np.asarray(logits, dtype=np.float32)
    assert len(lg) == int(layout["total_len"]), f"Eval logits len {len(lg)} != layout {layout['total_len']}"
    syn_by_cell = {c: lg[a:b] for c, (a, b) in layout["cell_slices"].items()}
    na, nb = layout["nat_slice"]
    sca, scb = layout["syn_crop_slice"]
    nca, ncb = layout["nat_crop_slice"]
    return syn_by_cell, lg[na:nb], lg[sca:scb], lg[nca:ncb]


# =============================================================================
# 2. Single-Pass Dual-Purpose ESM-2 650M Extraction (`188d` + `H_last` Summary)
# =============================================================================

@dataclass
class HLastSummaryCache:
    """Compact (~1.5 GB) `H_last` summary cache duck-typing `pld.FrozenHLastCache` for Stage-A LP."""
    d_emb: int
    n_naturals: int
    mean_h_raw: np.ndarray        # (N_views, d_emb) float32
    aa_freq: np.ndarray           # (N_views, 20) float32
    h_eos_raw: np.ndarray         # (N_views, d_emb) float32
    nat_aa_sum: np.ndarray        # (n_naturals, 20, d_emb) float32
    nat_aa_cnt: np.ndarray        # (n_naturals, 20) int32
    nat_sum_sq: np.ndarray        # (n_naturals,) float64
    split_version: str = ""
    split_sha256: str = ""


def extract_esm2_dual_v4_cache(
    ds: V4Dataset,
    devices: Sequence[str],
    batch_size: int = 80,
    k_basis: int = 220,
    k_basis_l12: int = 112,
    samples_per_nat: int = 20,
    seed: int = 42,
    esm_loader_fn: Any = None,
) -> Tuple[base.RawTokenCache, l12c.L12TokenCache, np.ndarray, HLastSummaryCache]:
    """Single-pass multi-GPU ESM-2 extractor using `ds.view_specs` (100% pair-synced Stage-A views).

    Produces simultaneously:
      - `RawTokenCache` (`L24 + L33 + lp20`, `k_basis`) + `L12TokenCache` (`k_basis_l12`) for `188d` heads
      - `HLastSummaryCache` (`mean_h_raw`, `aa_freq`, `h_eos_raw`, exact per-natural `H_last` stats) for
        `UniversalPangramReadout` Stage-A LP warmup & baseline
    Zero duplicate forward passes!
    """
    assert ds.view_specs is not None and ds.crop_view_of is not None, "ds must be loaded with prepare_views=True"
    if esm_loader_fn is None:
        esm_loader_fn = _default_esm_loader
    devs = list(devices)
    t0 = time.time()

    view_specs = ds.view_specs
    N_tot = len(view_specs)
    n_naturals = int(sum(1 for r in ds.roles if r == "bg_nat"))
    assert all(ds.roles[i] == "bg_nat" for i in range(n_naturals)), "bg_nat must occupy contiguous prefix 0..n_nat-1"

    load_lock = threading.Lock()
    models_per_worker: List[Tuple[nn.Module, Any, torch.Tensor, int, int, int, int]] = []
    for dev_s in devs:
        with load_lock:
            m_esm, alphabet = esm_loader_fn()
        m_esm.requires_grad_(False)
        m_esm = _cast_esm_backbone_cuda(patch_esm2_sdpa(m_esm), dev_s)
        bc = alphabet.get_batch_converter()
        aa_tok_ids = torch.tensor([alphabet.get_idx(aa) for aa in base.CANONICAL_AA_STR], device=dev_s, dtype=torch.long)
        last_layer = len(m_esm.layers)
        l24_layer = min(last_layer, max(1, (last_layer * 24) // 33))
        l12_layer = min(last_layer, max(1, (last_layer * 12) // 33))
        d_emb = int(m_esm.embed_dim)
        models_per_worker.append((m_esm, bc, aa_tok_ids, l12_layer, l24_layer, last_layer, d_emb))

    d_emb = models_per_worker[0][6]
    l_max = int(base.L_MAX_TRIM)

    print(
        f"[ESM-2 DualCache] Pass 1/2: {n_naturals:,} bg_nat stats (L12+L24+L33, d={d_emb}) across {devs}...",
        flush=True,
    )
    nat_aa_sum12 = torch.zeros((n_naturals, 20, d_emb), dtype=torch.float32)
    nat_aa_sum24 = torch.zeros((n_naturals, 20, d_emb), dtype=torch.float32)
    nat_aa_sum33 = torch.zeros((n_naturals, 20, d_emb), dtype=torch.float32)
    nat_aa_cnt = torch.zeros((n_naturals, 20), dtype=torch.float32)
    nat_sum_sq33 = np.zeros(n_naturals, dtype=np.float64)
    nat_tok_sample12 = torch.zeros((n_naturals, samples_per_nat, d_emb), dtype=torch.float16)
    nat_tok_sample24 = torch.zeros((n_naturals, samples_per_nat, d_emb), dtype=torch.float16)
    nat_tok_sample33 = torch.zeros((n_naturals, samples_per_nat, d_emb), dtype=torch.float16)
    nat_tok_sample_aa = torch.full((n_naturals, samples_per_nat), -1, dtype=torch.int16)

    nat_order = np.argsort([len(view_specs[i][0]) for i in range(n_naturals)])[::-1]
    nat_shards = [nat_order[w :: len(devs)] for w in range(len(devs))]

    def _pass1_worker(w_idx: int, dev_s: str, idxs: np.ndarray) -> None:
        dev_t = torch.device(dev_s)
        if dev_t.type == "cuda":
            torch.cuda.set_device(dev_t)
        amp_on = bool(dev_t.type == "cuda" and torch.cuda.is_bf16_supported())
        m_esm, bc, _aa_tok_ids, l12_l, l24_l, l33_l, _d = models_per_worker[w_idx]
        rlayers = sorted({l12_l, l24_l, l33_l})
        with torch.no_grad():
            for b_st in range(0, len(idxs), batch_size):
                b_idx = idxs[b_st : b_st + batch_size]
                b_prep = [view_specs[int(i)] for i in b_idx]
                _, _, b_toks = bc([(f"n_{k}", sp[0]) for k, sp in enumerate(b_prep)])
                b_toks = b_toks.to(dev_s, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
                    out = m_esm(b_toks, repr_layers=rlayers, return_contacts=False)
                r12 = out["representations"][l12_l].float()
                r24 = out["representations"][l24_l].float()
                r33 = out["representations"][l33_l].float()
                for k, seq_idx_raw in enumerate(b_idx):
                    si = int(seq_idx_raw)
                    _s_esm, s_int, tok_off = view_specs[si]
                    L_i = len(s_int)
                    if L_i == 0:
                        continue
                    t12 = r12[k, tok_off : tok_off + L_i]
                    t24 = r24[k, tok_off : tok_off + L_i]
                    t33 = r33[k, tok_off : tok_off + L_i]
                    aa_np = np.fromiter((base.AA_TO_ID[ch] for ch in s_int), dtype=np.int64, count=L_i)
                    aa_t = torch.from_numpy(aa_np).to(dev_s)

                    s12 = torch.zeros((20, d_emb), device=dev_s, dtype=torch.float32)
                    s24 = torch.zeros((20, d_emb), device=dev_s, dtype=torch.float32)
                    s33 = torch.zeros((20, d_emb), device=dev_s, dtype=torch.float32)
                    cnt = torch.zeros(20, device=dev_s, dtype=torch.float32)
                    s12.index_add_(0, aa_t, t12)
                    s24.index_add_(0, aa_t, t24)
                    s33.index_add_(0, aa_t, t33)
                    cnt.index_add_(0, aa_t, torch.ones_like(aa_t, dtype=torch.float32))
                    nat_aa_sum12[si] = s12.cpu()
                    nat_aa_sum24[si] = s24.cpu()
                    nat_aa_sum33[si] = s33.cpu()
                    nat_aa_cnt[si] = cnt.cpu()
                    nat_sum_sq33[si] = float(torch.sum(t33.double() ** 2).item())

                    rng_seq = np.random.RandomState(seed + si)
                    take = min(samples_per_nat, L_i)
                    pick = rng_seq.choice(L_i, size=take, replace=False) if L_i > take else np.arange(L_i)
                    pick_t = torch.from_numpy(pick).to(dev_s, dtype=torch.long)
                    nat_tok_sample12[si, :take] = t12[pick_t].half().cpu()
                    nat_tok_sample24[si, :take] = t24[pick_t].half().cpu()
                    nat_tok_sample33[si, :take] = t33[pick_t].half().cpu()
                    nat_tok_sample_aa[si, :take] = aa_t[pick_t].to(torch.int16).cpu()

    if len(devs) == 1:
        _pass1_worker(0, devs[0], nat_shards[0])
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(devs)) as ex:
            for ft in [ex.submit(_pass1_worker, w, devs[w], nat_shards[w]) for w in range(len(devs))]:
                ft.result()

    # Build orthonormal compression bases (B24 == B33, B12) from a stratified sample of bg_nat
    dev0 = devs[0]
    indist_idxs = np.array([i for i in range(n_naturals) if int(ds.nat_strata_ids[i]) == 0], dtype=np.int64)
    rng_b = np.random.RandomState(seed)
    if len(indist_idxs) > 0:
        pick_b = rng_b.choice(indist_idxs, size=min(1000, len(indist_idxs)), replace=False)
        basis_indices = sorted(int(x) for x in pick_b)
    else:
        basis_indices = list(range(min(1000, n_naturals)))

    bp12, bp24, bp33 = [], [], []
    for gi in basis_indices:
        n_v = int((nat_tok_sample_aa[gi] >= 0).sum().item())
        if n_v > 0:
            take_b = min(8, n_v)
            bp12.append(nat_tok_sample12[gi, :take_b].float())
            bp24.append(nat_tok_sample24[gi, :take_b].float())
            bp33.append(nat_tok_sample33[gi, :take_b].float())
    mat12 = torch.cat(bp12, dim=0).to(dev0)
    mat24 = torch.cat(bp24, dim=0).to(dev0)
    mat33 = torch.cat(bp33, dim=0).to(dev0)
    b_idx_t = torch.tensor(basis_indices, dtype=torch.long)
    cnt_b = nat_aa_cnt[b_idx_t].sum(dim=0).clamp(min=1.0).unsqueeze(1)
    mu12_b = (nat_aa_sum12[b_idx_t].sum(dim=0) / cnt_b).to(dev0)
    mu24_b = (nat_aa_sum24[b_idx_t].sum(dim=0) / cnt_b).to(dev0)
    mu33_b = (nat_aa_sum33[b_idx_t].sum(dim=0) / cnt_b).to(dev0)

    _, _, Vt12 = torch.linalg.svd(mat12 - mat12.mean(dim=0, keepdim=True), full_matrices=False)
    _, _, Vt24 = torch.linalg.svd(mat24 - mat24.mean(dim=0, keepdim=True), full_matrices=False)
    _, _, Vt33 = torch.linalg.svd(mat33 - mat33.mean(dim=0, keepdim=True), full_matrices=False)

    k_half = max(16, (k_basis - 60) // 2)
    cand_dirs = torch.cat([mu24_b, mu33_b, mu12_b, Vt24[:k_half], Vt33[:k_half]], dim=0).T.contiguous()
    Q_joint, _ = torch.linalg.qr(cand_dirs, mode="reduced")
    k_eff = min(int(k_basis), int(Q_joint.size(1)))
    B24_cpu = Q_joint[:, :k_eff].contiguous().cpu()
    B33_cpu = B24_cpu.clone()

    k_v12 = max(16, k_basis_l12 - 60)
    cand12 = torch.cat([mu12_b, mu24_b, mu33_b, Vt12[:k_v12]], dim=0).T.contiguous()
    Q12, _ = torch.linalg.qr(cand12, mode="reduced")
    k_eff_l12 = min(int(k_basis_l12), int(Q12.size(1)))
    B12_cpu = Q12[:, :k_eff_l12].contiguous().cpu()
    del bp12, bp24, bp33, mat12, mat24, mat33, Vt12, Vt24, Vt33, cand_dirs, Q_joint, cand12, Q12

    print(
        f"[ESM-2 DualCache] Pass 2/2: Streaming {N_tot:,} views into k={k_eff} + L12 k={k_eff_l12} + H_last summary across {devs}...",
        flush=True,
    )
    embs_trim_out = np.zeros((N_tot, d_emb), dtype=np.float32)
    mean_h_raw = np.zeros((N_tot, d_emb), dtype=np.float32)
    aa_freq = np.zeros((N_tot, 20), dtype=np.float32)
    h_eos_raw = np.zeros((N_tot, d_emb), dtype=np.float32)

    coef24_cpu = torch.zeros((N_tot, l_max, k_eff), dtype=torch.float16)
    res24_sq_cpu = torch.zeros((N_tot, l_max), dtype=torch.float32)
    coef33_cpu = torch.zeros((N_tot, l_max, k_eff), dtype=torch.float16)
    res33_sq_cpu = torch.zeros((N_tot, l_max), dtype=torch.float32)
    dot24_33_cpu = torch.zeros((N_tot, l_max), dtype=torch.float32)
    step33_sq_cpu = torch.zeros((N_tot, l_max), dtype=torch.float32)
    lp20_cpu = torch.zeros((N_tot, l_max, 20), dtype=torch.float16)
    aa_cpu = torch.zeros((N_tot, l_max), dtype=torch.uint8)
    mask_cpu = torch.zeros((N_tot, l_max), dtype=torch.bool)

    coef12_cpu = torch.zeros((N_tot, l_max, k_eff_l12), dtype=torch.float16)
    res12_sq_cpu = torch.zeros((N_tot, l_max), dtype=torch.float32)
    dot12_24_cpu = torch.zeros((N_tot, l_max), dtype=torch.float32)
    dot12_33_cpu = torch.zeros((N_tot, l_max), dtype=torch.float32)

    all_order = np.argsort([len(view_specs[i][0]) for i in range(N_tot)])[::-1]
    all_shards = [all_order[w :: len(devs)] for w in range(len(devs))]
    progress_cnt = [0]
    progress_lock = threading.Lock()

    def _pass2_worker(w_idx: int, dev_s: str, idxs: np.ndarray) -> None:
        dev_t = torch.device(dev_s)
        if dev_t.type == "cuda":
            torch.cuda.set_device(dev_t)
        amp_on = bool(dev_t.type == "cuda" and torch.cuda.is_bf16_supported())
        m_esm, bc, aa_tok_ids, l12_l, l24_l, l33_l, _d = models_per_worker[w_idx]
        rlayers = sorted({l12_l, l24_l, l33_l})
        B12_d = B12_cpu.to(dev_s)
        B24_d = B24_cpu.to(dev_s)
        B33_d = B33_cpu.to(dev_s)
        with torch.no_grad():
            for b_st in range(0, len(idxs), batch_size):
                b_idx = idxs[b_st : b_st + batch_size]
                b_prep = [view_specs[int(i)] for i in b_idx]
                _, _, b_toks = bc([(f"s_{k}", sp[0]) for k, sp in enumerate(b_prep)])
                b_toks = b_toks.to(dev_s, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
                    out = m_esm(b_toks, repr_layers=rlayers, return_contacts=False)
                r12 = out["representations"][l12_l].float()
                r24 = out["representations"][l24_l].float()
                r33 = out["representations"][l33_l].float()
                lp20_all = F.log_softmax(out["logits"][:, :, aa_tok_ids].float(), dim=-1)

                for k, seq_idx_raw in enumerate(b_idx):
                    si = int(seq_idx_raw)
                    s_esm, s_int, tok_off = view_specs[si]
                    L_i = min(len(s_int), l_max)
                    eos_pos = min(len(s_esm) + 1, r33.size(1) - 1)
                    h_eos_raw[si] = r33[k, eos_pos].cpu().numpy()
                    if L_i == 0:
                        continue
                    t12 = r12[k, tok_off : tok_off + L_i]
                    t24 = r24[k, tok_off : tok_off + L_i]
                    t33 = r33[k, tok_off : tok_off + L_i]
                    lp20 = lp20_all[k, tok_off : tok_off + L_i]

                    mean33_np = t33.mean(dim=0).cpu().numpy()
                    embs_trim_out[si] = mean33_np
                    mean_h_raw[si] = mean33_np

                    c12 = t12 @ B12_d
                    r12_o = t12 - c12 @ B12_d.T
                    c24 = t24 @ B24_d
                    r24_o = t24 - c24 @ B24_d.T
                    c33 = t33 @ B33_d
                    r33_o = t33 - c33 @ B33_d.T

                    step_sq = torch.zeros(L_i, device=dev_s, dtype=torch.float32)
                    if L_i > 1:
                        step_sq[1:] = torch.sum((r33_o[1:] - r33_o[:-1]) ** 2, dim=-1)
                        step_sq[0] = step_sq[1]

                    aa_np = np.fromiter((base.AA_TO_ID[ch] for ch in s_int[:L_i]), dtype=np.uint8, count=L_i)
                    aa_freq[si] = np.bincount(aa_np, minlength=20).astype(np.float32) / float(L_i)

                    coef24_cpu[si, :L_i] = c24.half().cpu()
                    res24_sq_cpu[si, :L_i] = torch.sum(r24_o ** 2, dim=-1).cpu()
                    coef33_cpu[si, :L_i] = c33.half().cpu()
                    res33_sq_cpu[si, :L_i] = torch.sum(r33_o ** 2, dim=-1).cpu()
                    dot24_33_cpu[si, :L_i] = torch.sum(r24_o * r33_o, dim=-1).cpu()
                    step33_sq_cpu[si, :L_i] = step_sq.cpu()
                    lp20_cpu[si, :L_i] = lp20.half().cpu()
                    aa_cpu[si, :L_i] = torch.from_numpy(aa_np)
                    mask_cpu[si, :L_i] = True

                    coef12_cpu[si, :L_i] = c12.half().cpu()
                    res12_sq_cpu[si, :L_i] = torch.sum(r12_o ** 2, dim=-1).cpu()
                    dot12_24_cpu[si, :L_i] = torch.sum(t12 * t24, dim=-1).cpu()
                    dot12_33_cpu[si, :L_i] = torch.sum(t12 * t33, dim=-1).cpu()

                with progress_lock:
                    prev_done = progress_cnt[0]
                    progress_cnt[0] += len(b_idx)
                    if (progress_cnt[0] // 25000) > (prev_done // 25000) or progress_cnt[0] == N_tot:
                        print(
                            f"[ESM-2 DualCache]   streamed {progress_cnt[0]:,}/{N_tot:,} views ({time.time() - t0:.1f}s)",
                            flush=True,
                        )

    if len(devs) == 1:
        _pass2_worker(0, devs[0], all_shards[0])
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(devs)) as ex:
            for ft in [ex.submit(_pass2_worker, w, devs[w], all_shards[w]) for w in range(len(devs))]:
                ft.result()

    for tup in models_per_worker:
        del tup
    models_per_worker.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    raw_cache = base.RawTokenCache(
        nat_aa_sum24=nat_aa_sum24,
        nat_aa_sum33=nat_aa_sum33,
        nat_aa_cnt=nat_aa_cnt,
        nat_tok_sample24=nat_tok_sample24,
        nat_tok_sample33=nat_tok_sample33,
        nat_tok_sample_aa=nat_tok_sample_aa,
        B24=B24_cpu,
        B33=B33_cpu,
        coef24_cpu=coef24_cpu,
        res24_sq_cpu=res24_sq_cpu,
        coef33_cpu=coef33_cpu,
        res33_sq_cpu=res33_sq_cpu,
        dot24_33_cpu=dot24_33_cpu,
        step33_sq_cpu=step33_sq_cpu,
        lp20_cpu=lp20_cpu,
        aa_cpu=aa_cpu,
        mask_cpu=mask_cpu,
        s_int_list=[sp[1] for sp in view_specs],
        crop_view_of=ds.crop_view_of.copy(),
    )
    l12_cache = l12c.L12TokenCache(
        nat_aa_sum12=nat_aa_sum12,
        nat_tok_sample12=nat_tok_sample12,
        B12=B12_cpu,
        coef12_cpu=coef12_cpu,
        res12_sq_cpu=res12_sq_cpu,
        dot12_24_cpu=dot12_24_cpu,
        dot12_33_cpu=dot12_33_cpu,
    )
    hlast_summary = HLastSummaryCache(
        d_emb=d_emb,
        n_naturals=n_naturals,
        mean_h_raw=mean_h_raw,
        aa_freq=aa_freq,
        h_eos_raw=h_eos_raw,
        nat_aa_sum=nat_aa_sum33.numpy().copy(),
        nat_aa_cnt=nat_aa_cnt.numpy().astype(np.int32),
        nat_sum_sq=nat_sum_sq33,
        split_version=ds.split_version,
        split_sha256=ds.split_sha256,
    )
    print(f"[ESM-2 DualCache] Complete in {time.time() - t0:.1f}s ({N_tot:,} views).", flush=True)
    return raw_cache, l12_cache, embs_trim_out, hlast_summary


# =============================================================================
# 3. Phase 1: Frozen 188d Heads (`d_model=128, 256` x 3 seeds) + Stage-A Pangram LP
# =============================================================================

def train_lp_bundle_for_split(
    hlast_summary: HLastSummaryCache,
    ds: V4Dataset,
    sp: V4Split,
    eval_global: np.ndarray,
    args: argparse.Namespace,
    device: str,
    seed_base: int,
    tag: str,
) -> Dict[str, Any]:
    """Train `--lp-seeds` `UniversalPangramReadout` Stage-A LP heads, returning per-seed & ensemble
    logits plus the OOB-selected best LP checkpoint (`init_head_sd`, `init_tau_nat`) for Stage-B LoRA."""
    n_bg = int(hlast_summary.n_naturals)
    nat_tr = sp.neg_canon_global[sp.neg_canon_global < n_bg].astype(np.int64)
    n_seeds = max(1, int(args.lp_seeds))

    heads, taus, oob_ms, ev_list, on_list = [], [], [], [], []
    for s_i in range(n_seeds):
        hd, tau, m_oob = pls.train_pangram_lp_stage_a(
            cache=hlast_summary,  # type: ignore[arg-type]
            nat_train_local=nat_tr,
            split=sp,  # type: ignore[arg-type]
            crop_view_of=ds.crop_view_of,
            crop_weight_share=float(args.crop_jitter_prob),
            epochs=int(args.lp_epochs),
            batch_size=int(args.lp_batch_size),
            lr=float(args.lp_lr),
            weight_decay=float(args.lp_wd),
            eos_weight=float(args.lp_eos_weight),
            readout_mode="pooled_plus_eos",
            device=device,
            seed=seed_base + 101 * s_i,
        )
        heads.append(hd)
        taus.append(float(tau))
        oob_ms.append(m_oob)
        ev_list.append(pls.predict_pangram_lp_cache(hd, hlast_summary, eval_global, device=device))  # type: ignore[arg-type]
        on_list.append(pls.predict_pangram_lp_cache(hd, hlast_summary, sp.oob_val_nat_global, device=device))  # type: ignore[arg-type]

    best_idx = int(np.argmax([float(m.get("oob_score", 0.0)) for m in oob_ms]))
    ev_ens = np.mean(ev_list, axis=0).astype(np.float32)
    on_ens = np.mean(on_list, axis=0).astype(np.float32)
    print(
        f"[{tag}] Pangram LP ({n_seeds} seeds, 3.8k params) | best_seed={best_idx} "
        f"oob_cb_pauc2={oob_ms[best_idx].get('oob_cb_pauc2', float('nan')):.4f} "
        f"oob@1%={oob_ms[best_idx].get('oob_tpr1', 0.0) * 100:.2f}%",
        flush=True,
    )
    return {
        "best_seed_idx": best_idx,
        "init_head_sd": {k: v.detach().cpu().clone() for k, v in heads[best_idx].state_dict().items()},
        "init_tau_nat": float(taus[best_idx]),
        "per_seed_oob_metrics": oob_ms,
        "per_seed_eval_logits": ev_list,
        "per_seed_oob_nat_logits": on_list,
        "ens_eval_logits": ev_ens,
        "ens_oob_nat_logits": on_ens,
    }


def train_frozen_188d_heads_on_tensor(
    tok_feats_cpu: torch.Tensor,
    tok_mask_cpu: torch.Tensor,
    view_to_slot: Dict[int, int],
    ds: V4Dataset,
    sp: V4Split,
    eval_global: np.ndarray,
    d_models: Sequence[int],
    args: argparse.Namespace,
    devices: Sequence[str],
    seed_base: int,
    tag: str,
) -> Dict[int, Dict[str, Any]]:
    """Train all `(d_model, seed)` `V27CleanPerTokenDetector` heads cleanly on a single CUDA device
    (using VRAM-resident `tok_feats` when available on >=80GB GPUs for ~15x faster epochs and zero
    multi-threaded CUDA allocator / `manual_seed_all` races). Saves BOTH individual seed logits AND ensemble!"""
    views_tr, y_tr, w_tr, st_tr, pair_edges, pair_neg_w = augment_v4_stage_a_pairs(
        sp, ds.crop_view_of, crop_weight_share=float(args.crop_jitter_prob)
    )
    tr_slots = np.array([view_to_slot[int(v)] for v in views_tr.tolist()], dtype=np.int64)
    on_slots = np.array([view_to_slot[int(v)] for v in sp.oob_val_nat_global.tolist()], dtype=np.int64)
    os_slots = np.array([view_to_slot[int(v)] for v in sp.oob_val_syn_global.tolist()], dtype=np.int64)
    ev_slots = np.array([view_to_slot[int(v)] for v in eval_global.tolist()], dtype=np.int64)

    def _oob_fn(sn: np.ndarray, ss: np.ndarray) -> Dict[str, float]:
        return v27.compute_oob_val_metrics_v27(
            sn, ss, sp.oob_val_syn_cell_ids, sp.oob_val_nat_strata, sp.oob_val_syn_is_hard
        )

    n_seeds = max(1, int(args.head_seeds))
    dev_s = str(tok_feats_cpu.device) if tok_feats_cpu.device.type == "cuda" else str(devices[0])
    if dev_s.startswith("cuda"):
        torch.cuda.set_device(torch.device(dev_s))

    results_map: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for dm_raw in d_models:
        dm = int(dm_raw)
        for s_i in range(n_seeds):
            seed_val = int(seed_base + 1009 * s_i + 17 * dm)
            t_s = time.time()
            net, final_tau = hd27.train_v27_clean_head(
                tok_feats=tok_feats_cpu,
                tok_mask=tok_mask_cpu,
                labels=y_tr,
                train_slots=tr_slots,
                sample_weights=w_tr,
                stratum_ids=st_tr,
                d_model=dm,
                n_heads=int(args.head_n_heads),
                conv_kernel=int(args.head_conv_kernel),
                dropout=float(args.head_dropout),
                epochs=int(args.head_epochs),
                batch_size=int(args.head_batch_size),
                lr=float(args.head_lr),
                weight_decay=float(args.head_wd),
                pair_edges=pair_edges if bool(args.head_paired_co_batch) else None,
                pair_neg_weights=pair_neg_w if bool(args.head_paired_co_batch) else None,
                paired_co_batch=bool(args.head_paired_co_batch),
                paired_loss_weight=float(args.head_paired_loss_weight),
                paired_margin=float(args.head_paired_margin),
                oob_nat_slots=on_slots,
                oob_syn_slots=os_slots,
                oob_score_fn=_oob_fn,
                select_mode=str(args.head_select_mode),
                device=dev_s,
                seed=seed_val,
            )
            ev_p = hd27.predict_v27_clean_head(net, tok_feats_cpu, tok_mask_cpu, slots=ev_slots, device=dev_s)
            on_p = hd27.predict_v27_clean_head(net, tok_feats_cpu, tok_mask_cpu, slots=on_slots, device=dev_s)
            os_p = hd27.predict_v27_clean_head(net, tok_feats_cpu, tok_mask_cpu, slots=os_slots, device=dev_s)
            m_oob = _oob_fn(on_p, os_p)
            best_ep = int(getattr(net, "best_oob_epoch_", int(args.head_epochs)))
            n_params = int(sum(p.numel() for p in net.parameters() if p.requires_grad))
            sd_cpu = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            del net
            if dev_s.startswith("cuda"):
                torch.cuda.empty_cache()

            print(
                f"[{tag} d={dm} s{s_i} on {dev_s}] params={n_params:,} best_ep={best_ep}/{args.head_epochs} "
                f"oob_cb_pauc2={m_oob['oob_cb_pauc2']:.4f} oob@1%={m_oob['oob_tpr1'] * 100:.2f}% "
                f"oob_q99={m_oob['oob_nat_q99']:+.2f} ({time.time() - t_s:.1f}s)",
                flush=True,
            )
            results_map[(dm, s_i)] = {
                "seed": seed_val,
                "n_params": n_params,
                "best_oob_epoch": best_ep,
                "final_tau": float(final_tau),
                "oob_metrics": m_oob,
                "eval_logits": ev_p.astype(np.float32),
                "oob_nat_logits": on_p.astype(np.float32),
                "oob_syn_logits": os_p.astype(np.float32),
                "state_dict": sd_cpu,
            }

    out_by_dm: Dict[int, Dict[str, Any]] = {}
    for dm in d_models:
        seed_entries = [results_map[(int(dm), s_i)] for s_i in range(n_seeds)]
        ev_ens = np.mean([e["eval_logits"] for e in seed_entries], axis=0).astype(np.float32)
        on_ens = np.mean([e["oob_nat_logits"] for e in seed_entries], axis=0).astype(np.float32)
        os_ens = np.mean([e["oob_syn_logits"] for e in seed_entries], axis=0).astype(np.float32)
        m_ens = _oob_fn(on_ens, os_ens)
        print(
            f"[{tag} d={dm} ENS-{n_seeds}] oob_cb_pauc2={m_ens['oob_cb_pauc2']:.4f} "
            f"oob@1%={m_ens['oob_tpr1'] * 100:.2f}% oob_q99={m_ens['oob_nat_q99']:+.2f}",
            flush=True,
        )
        out_by_dm[int(dm)] = {
            "d_model": int(dm),
            "n_params": int(seed_entries[0]["n_params"]),
            "seeds": [
                {k: v for k, v in e.items() if k not in ("state_dict", "oob_syn_logits")}
                for e in seed_entries
            ],
            "seed_state_dicts": [e["state_dict"] for e in seed_entries],
            "ens_oob_metrics": m_ens,
            "ens_eval_logits": ev_ens,
            "ens_oob_nat_logits": on_ens,
        }
    return out_by_dm


def run_phase_heads(
    ds: V4Dataset,
    args: argparse.Namespace,
    devices: Sequence[str],
    out_dir: Path,
    esm_loader_fn: Any = None,
) -> None:
    """Phase 1: single frozen extraction + 5-fold `188d` (`d_model=128,256`) heads + Fold-0 gen protocols + LP inits."""
    head_folds = parse_int_list(args.head_folds)
    d_models = parse_int_list(args.head_d_models)
    head_gen_protos = parse_str_list(args.head_gen_protocols)
    lora_gen_protos = parse_str_list(args.lora_gen_protocols)
    oob_shards = int(args.oob_shards)

    heads_dir = out_dir / "heads"
    lp_dir = out_dir / "lp_inits"
    ckpt_dir = out_dir / "checkpoints" / "heads"
    for d in (heads_dir, lp_dir, ckpt_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Determine which folds & Fold-0 gen protocols still need work (strict split_sha256 check on resume!)
    pending_folds: List[int] = []
    for fi in head_folds:
        res_p = heads_dir / f"main_fold{fi}.pt"
        lp_p = lp_dir / f"main_fold{fi}.pt"
        if args.resume and res_p.is_file() and lp_p.is_file():
            obj = torch.load(res_p, map_location="cpu", weights_only=False)
            verify_artifact_provenance(obj, ds, oob_shards, str(res_p))
            got_dms = sorted(int(k) for k in obj.get("heads_by_d_model", {}).keys())
            if got_dms == sorted(d_models):
                print(f"[Phase1-Resume] Skipping completed main fold {fi} ({res_p.name})", flush=True)
                continue
        pending_folds.append(fi)

    all_f0_protos = sorted(set(head_gen_protos) | set(lora_gen_protos))
    pending_f0_head_protos: List[str] = []
    pending_f0_lp_protos: List[str] = []
    for proto in all_f0_protos:
        need_head = proto in head_gen_protos
        res_p = heads_dir / f"gen_{proto}_fold0.pt"
        lp_p = lp_dir / f"gen_{proto}_fold0.pt"
        if need_head:
            done_h = False
            if args.resume and res_p.is_file():
                obj = torch.load(res_p, map_location="cpu", weights_only=False)
                verify_artifact_provenance(obj, ds, oob_shards, str(res_p))
                if sorted(int(k) for k in obj.get("heads_by_d_model", {}).keys()) == sorted(d_models):
                    done_h = True
            if not done_h:
                pending_f0_head_protos.append(proto)
        done_lp = False
        if args.resume and lp_p.is_file():
            obj_lp = torch.load(lp_p, map_location="cpu", weights_only=False)
            verify_artifact_provenance(obj_lp, ds, oob_shards, str(lp_p))
            done_lp = True
        if not done_lp:
            pending_f0_lp_protos.append(proto)

    if not pending_folds and not pending_f0_head_protos and not pending_f0_lp_protos:
        print("[Phase1] All frozen head folds, generalization protocols, and LP inits already complete!", flush=True)
        return

    raw_cache, l12_cache, embs_trim, hlast_summary = extract_esm2_dual_v4_cache(
        ds=ds,
        devices=devices,
        batch_size=int(args.extract_batch_size),
        k_basis=int(args.k_basis),
        k_basis_l12=int(args.k_basis_l12),
        samples_per_nat=int(args.samples_per_nat),
        seed=int(args.seed),
        esm_loader_fn=esm_loader_fn,
    )

    n_bg = int(hlast_summary.n_naturals)
    dev0 = devices[0]

    # Run Fold 0 first if needed for either main Fold 0 OR Fold-0 generalization protocols so we materialize
    # Fold-0's 188d tensor ONCE and reuse it across full Fold 0 AND all Fold-0 gen protocols!
    ordered_folds = list(pending_folds)
    need_f0_tensor = (0 in ordered_folds) or bool(pending_f0_head_protos)
    if need_f0_tensor and 0 not in ordered_folds:
        ordered_folds.insert(0, 0)
    elif 0 in ordered_folds:
        ordered_folds.remove(0)
        ordered_folds.insert(0, 0)

    for fi in ordered_folds:
        t_f = time.time()
        sp_full = build_v4_split(ds, test_fold=fi, protocol="full", oob_shards_count=oob_shards)
        eval_global, eval_layout = build_eval_view_layout(ds, sp_full, include_crops=True)
        nat_tr = sp_full.neg_canon_global[sp_full.neg_canon_global < n_bg].astype(np.int64)

        views_tr, _, _, _, _, _ = augment_v4_stage_a_pairs(
            sp_full, ds.crop_view_of, crop_weight_share=float(args.crop_jitter_prob)
        )
        union_views = np.unique(
            np.concatenate([views_tr, sp_full.oob_val_nat_global, sp_full.oob_val_syn_global, eval_global])
        )
        view_to_slot = {int(v): i for i, v in enumerate(union_views.tolist())}

        print(
            f"\n=== [Phase1 Fold {fi}] Materializing 188d (L12+L24+L33+logit2) on {len(union_views):,} views "
            f"(nat_tr={len(nat_tr):,}) on {dev0} ===",
            flush=True,
        )
        _, prep_188, tok_cpu, mask_cpu = l12c.fit_v27_fold_preprocessor_and_tensors(
            cache=raw_cache,
            l12_cache=l12_cache,
            nat_train_indices=nat_tr,
            embs_trim_all=embs_trim,
            train_all_indices=views_tr,
            target_indices=union_views,
            adapter_r=0,
            n_pcs_l12=hd27.N_PCS_L12_DEFAULT,
            device=dev0,
            keep_on_cpu=True,
            legacy_scalar_mode="logit2",
        )
        assert int(tok_cpu.size(-1)) == hd27.D_TOK_V27_L12_LOGIT2, (
            f"Expected 188d token features, got {tok_cpu.size(-1)}d"
        )
        # Pin materialized 188d fp16 tensor directly in VRAM on >=80GB GPUs (~25 GB) for ~15x faster head training!
        if str(dev0).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
            free_b, tot_b = torch.cuda.mem_get_info(torch.device(dev0))
            need_b = int(tok_cpu.numel() * tok_cpu.element_size() + mask_cpu.numel() * mask_cpu.element_size())
            if free_b >= int(1.35 * need_b) + (6 << 30):
                print(
                    f"[Phase1 Fold {fi}] Moving 188d tensor ({need_b / (1 << 30):.1f} GB) onto {dev0} VRAM "
                    f"(free={free_b / (1 << 30):.1f} / {tot_b / (1 << 30):.1f} GB) for zero-PCIe training.",
                    flush=True,
                )
                tok_gpu = tok_cpu.to(dev0, non_blocking=False)
                mask_gpu = mask_cpu.to(dev0, non_blocking=False)
                del tok_cpu, mask_cpu
                tok_cpu, mask_cpu = tok_gpu, mask_gpu
                gc.collect()

        if fi in pending_folds:
            lp_bundle = train_lp_bundle_for_split(
                hlast_summary, ds, sp_full, eval_global, args, device=dev0,
                seed_base=int(args.seed) + 1000 * fi, tag=f"F{fi}",
            )
            heads_by_dm = train_frozen_188d_heads_on_tensor(
                tok_feats_cpu=tok_cpu,
                tok_mask_cpu=mask_cpu,
                view_to_slot=view_to_slot,
                ds=ds,
                sp=sp_full,
                eval_global=eval_global,
                d_models=d_models,
                args=args,
                devices=devices,
                seed_base=int(args.seed) + 5000 + 1000 * fi,
                tag=f"F{fi}",
            )
            # Save head checkpoints separately from lightweight prediction results
            for dm, hd_obj in heads_by_dm.items():
                atomic_torch_save(
                    {
                        "split_version": ds.split_version,
                        "split_sha256": ds.split_sha256,
                        "oob_shards": oob_shards,
                        "fold": fi,
                        "protocol": "full",
                        "d_model": dm,
                        "prep_state_dict": {k: v.cpu() for k, v in prep_188.state_dict().items()},
                        "seed_state_dicts": hd_obj.pop("seed_state_dicts"),
                    },
                    ckpt_dir / f"head188_d{dm}_fold{fi}.pt",
                )
            atomic_torch_save(
                {
                    "split_version": ds.split_version,
                    "split_sha256": ds.split_sha256,
                    "oob_shards": oob_shards,
                    "fold": fi,
                    "protocol": "full",
                    "init_head_sd": lp_bundle["init_head_sd"],
                    "init_tau_nat": lp_bundle["init_tau_nat"],
                    "best_seed_idx": lp_bundle["best_seed_idx"],
                    "per_seed_oob_metrics": lp_bundle["per_seed_oob_metrics"],
                },
                lp_dir / f"main_fold{fi}.pt",
            )
            atomic_torch_save(
                {
                    "split_version": ds.split_version,
                    "split_sha256": ds.split_sha256,
                    "oob_shards": oob_shards,
                    "fold": fi,
                    "protocol": "full",
                    "eval_layout": eval_layout,
                    "eval_global": eval_global,
                    "oob_nat_strata": sp_full.oob_val_nat_strata,
                    "heads_by_d_model": heads_by_dm,
                    "pangram_lp": {
                        "best_seed_idx": lp_bundle["best_seed_idx"],
                        "per_seed_oob_metrics": lp_bundle["per_seed_oob_metrics"],
                        "per_seed_eval_logits": lp_bundle["per_seed_eval_logits"],
                        "per_seed_oob_nat_logits": lp_bundle["per_seed_oob_nat_logits"],
                        "ens_eval_logits": lp_bundle["ens_eval_logits"],
                        "ens_oob_nat_logits": lp_bundle["ens_oob_nat_logits"],
                    },
                },
                heads_dir / f"main_fold{fi}.pt",
            )
            print(f"=== [Phase1 Fold {fi}] Saved main fold {fi} in {time.time() - t_f:.1f}s ===", flush=True)

        # Reuse Fold-0's identical 188d tensor across ALL pending Fold-0 generalization protocols!
        if fi == 0 and (pending_f0_head_protos or pending_f0_lp_protos):
            for p_idx, proto in enumerate(all_f0_protos):
                if proto not in pending_f0_head_protos and proto not in pending_f0_lp_protos:
                    continue
                t_p = time.time()
                sp_p = build_v4_split(ds, test_fold=0, protocol=proto, oob_shards_count=oob_shards)
                nat_tr_p = sp_p.neg_canon_global[sp_p.neg_canon_global < n_bg].astype(np.int64)
                assert np.array_equal(nat_tr_p, nat_tr), (
                    f"Fold-0 protocol {proto} nat_tr diverged from Fold-0 full (v4.4 guarantees 0 bg_nat amputation)!"
                )
                ev_g_p, ev_lay_p = build_eval_view_layout(ds, sp_p, include_crops=False)

                lp_p = lp_dir / f"gen_{proto}_fold0.pt"
                lp_bundle_p: Optional[Dict[str, Any]] = None
                if proto in pending_f0_lp_protos or proto in pending_f0_head_protos:
                    lp_bundle_p = train_lp_bundle_for_split(
                        hlast_summary, ds, sp_p, ev_g_p, args, device=dev0,
                        seed_base=int(args.seed) + 20000 + 131 * p_idx, tag=f"F0-{proto}",
                    )
                    atomic_torch_save(
                        {
                            "split_version": ds.split_version,
                            "split_sha256": ds.split_sha256,
                            "oob_shards": oob_shards,
                            "fold": 0,
                            "protocol": proto,
                            "init_head_sd": lp_bundle_p["init_head_sd"],
                            "init_tau_nat": lp_bundle_p["init_tau_nat"],
                            "best_seed_idx": lp_bundle_p["best_seed_idx"],
                            "per_seed_oob_metrics": lp_bundle_p["per_seed_oob_metrics"],
                        },
                        lp_p,
                    )

                if proto in pending_f0_head_protos:
                    assert lp_bundle_p is not None
                    # Verify every view needed by this protocol exists in Fold-0 full's materialized tensor
                    v_tr_p, _, _, _, _, _ = augment_v4_stage_a_pairs(
                        sp_p, ds.crop_view_of, crop_weight_share=float(args.crop_jitter_prob)
                    )
                    req_v = np.unique(
                        np.concatenate([v_tr_p, sp_p.oob_val_nat_global, sp_p.oob_val_syn_global, ev_g_p])
                    )
                    missing = [int(v) for v in req_v.tolist() if int(v) not in view_to_slot]
                    assert not missing, f"Protocol {proto} had {len(missing)} views outside Fold-0 full tensor!"

                    heads_p = train_frozen_188d_heads_on_tensor(
                        tok_feats_cpu=tok_cpu,
                        tok_mask_cpu=mask_cpu,
                        view_to_slot=view_to_slot,
                        ds=ds,
                        sp=sp_p,
                        eval_global=ev_g_p,
                        d_models=d_models,
                        args=args,
                        devices=devices,
                        seed_base=int(args.seed) + 30000 + 131 * p_idx,
                        tag=f"F0-{proto}",
                    )
                    for dm, hd_obj in heads_p.items():
                        hd_obj.pop("seed_state_dicts", None)
                    atomic_torch_save(
                        {
                            "split_version": ds.split_version,
                            "split_sha256": ds.split_sha256,
                            "oob_shards": oob_shards,
                            "fold": 0,
                            "protocol": proto,
                            "eval_layout": ev_lay_p,
                            "eval_global": ev_g_p,
                            "oob_nat_strata": sp_p.oob_val_nat_strata,
                            "heads_by_d_model": heads_p,
                            "pangram_lp": {
                                "best_seed_idx": lp_bundle_p["best_seed_idx"],
                                "per_seed_oob_metrics": lp_bundle_p["per_seed_oob_metrics"],
                                "per_seed_eval_logits": lp_bundle_p["per_seed_eval_logits"],
                                "per_seed_oob_nat_logits": lp_bundle_p["per_seed_oob_nat_logits"],
                                "ens_eval_logits": lp_bundle_p["ens_eval_logits"],
                                "ens_oob_nat_logits": lp_bundle_p["ens_oob_nat_logits"],
                            },
                        },
                        heads_dir / f"gen_{proto}_fold0.pt",
                    )
                    print(f"=== [Phase1 F0-{proto}] Complete in {time.time() - t_p:.1f}s ===", flush=True)

        del tok_cpu, mask_cpu, prep_188
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Release heavy multi-layer raw caches immediately so Phase 2 LoRA starts with minimal host RAM
    del raw_cache, l12_cache, embs_trim, hlast_summary
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# =============================================================================
# 4. Phase 2: `r=2, 4, 8` Pangram Attention-Only LoRA (`alpha = r`) + Multi-GPU Queue
# =============================================================================

def run_single_lora_job(
    ds: V4Dataset,
    job: Dict[str, Any],
    args: argparse.Namespace,
    device: str,
    out_dir: Path,
    esm_loader_fn: Any = None,
) -> Path:
    """Execute one Pangram Attention-Only LoRA job (`main` or `gen`), saving predictions & checkpoint atomically."""
    kind = str(job["kind"])
    rank = int(job["rank"])
    fi = int(job["fold"])
    proto = str(job["protocol"])
    epochs = int(job["epochs"])
    job_id = str(job["job_id"])
    oob_shards = int(args.oob_shards)

    lora_dir = out_dir / "lora"
    ckpt_dir = out_dir / "checkpoints" / "lora"
    lp_dir = out_dir / "lp_inits"
    lora_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_pt = lora_dir / f"{job_id}.pt"

    if args.resume and out_pt.is_file():
        prev = torch.load(out_pt, map_location="cpu", weights_only=False)
        verify_artifact_provenance(prev, ds, oob_shards, str(out_pt))
        print(f"[Phase2-Resume] Skipping completed LoRA job {job_id}", flush=True)
        return out_pt

    t0 = time.time()
    alpha = resolve_lora_alpha(rank, str(args.lora_alpha_mode), float(args.lora_rslora_alpha))
    wise_alphas = tuple(parse_float_list(args.lora_wise_alphas))

    sp = build_v4_split(ds, test_fold=fi, protocol=proto, oob_shards_count=oob_shards)
    eval_global, eval_layout = build_eval_view_layout(ds, sp, include_crops=(kind == "main"))

    lp_file = lp_dir / (f"main_fold{fi}.pt" if kind == "main" else f"gen_{proto}_fold{fi}.pt")
    if not lp_file.is_file():
        raise FileNotFoundError(
            f"Missing Stage-A LP init {lp_file}! Run `--phase heads` (or `--phase all`) first to produce LP inits."
        )
    lp_obj = torch.load(lp_file, map_location="cpu", weights_only=False)
    verify_artifact_provenance(lp_obj, ds, oob_shards, str(lp_file))

    loader = esm_loader_fn or _default_esm_loader
    esm_model, alphabet = loader()
    esm_model = _cast_esm_backbone_cuda(esm_model, device=device)
    d_emb = int(esm_model.embed_dim)
    bc = alphabet.get_batch_converter()
    head = pld.UniversalPangramReadout(
        d_emb=d_emb,
        eos_weight=float(args.lp_eos_weight),
        eos_dropout=0.25,
        readout_mode="pooled_plus_eos",
    ).to(device)
    det = pld.PangramBackboneLoRADetector(
        backbone_kind="esm2_650m",
        backbone=esm_model,
        batch_converter=bc,
        head=head,
        lora_start_1idx=int(args.lora_start_layer) if int(args.lora_start_layer) > 0 else None,
        early_cutoff_1idx=int(args.lora_early_cutoff) if int(args.lora_early_cutoff) > 0 else None,
        lora_r=rank,
        lora_alpha=alpha,
        attn_dropout=float(args.lora_attn_dropout),
        ckpt_every_n=int(args.lora_ckpt_every_n),
    ).to(device)
    init_head = pld.UniversalPangramReadout(
        d_emb=d_emb,
        eos_weight=float(args.lp_eos_weight),
        eos_dropout=0.25,
        readout_mode="pooled_plus_eos",
    )
    init_head.load_state_dict(lp_obj["init_head_sd"], strict=True)
    init_head.w_gate.weight.requires_grad_(True)
    init_tau = float(lp_obj["init_tau_nat"])

    n_lora_params = int(
        sum(p.numel() for _, u in pld.iter_pangram_lora_units(det.backbone) for p in u.parameters() if p.requires_grad)
    )
    print(
        f"\n=== [Phase2 {job_id} on {device}] ESM-2 650M Pangram Attn-LoRA | r={rank} alpha={alpha:.3f} "
        f"(scaling={alpha / rank:.3f}, lora_params={n_lora_params:,}) | layers={det.lora_start_1idx}..{det.lora_end_1idx} "
        f"| ep={epochs} | lr={args.lora_lr} wd={args.lora_wd} ===",
        flush=True,
    )

    seed_val = int(args.seed) + 70000 + 997 * rank + 101 * fi + (0 if kind == "main" else abs(hash(proto)) % 991)
    assert ds.view_specs is not None
    res = pls.train_pangram_attn_lora(
        det=det,
        init_head=init_head,
        init_tau_nat=init_tau,
        view_specs=ds.view_specs,
        split=sp,  # type: ignore[arg-type]
        crop_view_of=ds.crop_view_of,
        crop_prob=float(args.crop_jitter_prob),
        rev_prob=0.0,
        bidirectional_eval=False,
        epochs=epochs,
        micro_batch_size=int(args.lora_micro_batch_size),
        effective_batch_size=int(args.lora_effective_batch_size),
        eval_batch_size=int(args.lora_eval_batch_size),
        attn_lora_lr=float(args.lora_lr),
        attn_lora_wd=float(args.lora_wd),
        early_lr_mult=float(args.lora_early_lr_mult),
        head_lr=float(args.lora_head_lr),
        head_wd=float(args.lora_head_wd),
        wise_alphas=wise_alphas,
        device=device,
        seed=seed_val,
        log_prefix=f"[{job_id} {device}]",
    )

    eval_bs = int(args.lora_eval_batch_size)
    logits_by_tag: Dict[str, np.ndarray] = {}
    oob_nat_by_tag: Dict[str, np.ndarray] = {}
    oob_metrics_by_tag: Dict[str, Dict[str, float]] = {}

    # Live LP-init (alpha=0.0)
    det.apply_wise_interpolation(res.init_head_sd, res.epoch_snapshots[0].stage_b_state, alpha=0.0)
    ev_init = pls.predict_pangram_lora_detector(det, ds.view_specs, eval_global, device=device, batch_size=eval_bs)
    logits_by_tag["lp_init"] = ev_init
    oob_nat_by_tag["lp_init"] = res.live_init_oob_nat_logits
    oob_metrics_by_tag["lp_init"] = res.live_init_oob_metrics

    ep_eval_map: Dict[int, np.ndarray] = {}
    for snap in res.epoch_snapshots:
        det.load_stage_b_state_dict(snap.stage_b_state, scale_mult=1.0)
        ev_ep = pls.predict_pangram_lora_detector(det, ds.view_specs, eval_global, device=device, batch_size=eval_bs)
        ep_eval_map[snap.epoch_1idx] = ev_ep
        logits_by_tag[f"ep{snap.epoch_1idx}"] = ev_ep
        oob_nat_by_tag[f"ep{snap.epoch_1idx}"] = snap.oob_nat_logits
        oob_metrics_by_tag[f"ep{snap.epoch_1idx}"] = snap.oob_metrics

    best_ep = int(res.best_epoch_1idx)
    best_snap = next(s for s in res.epoch_snapshots if s.epoch_1idx == best_ep)
    logits_by_tag["bestep"] = ep_eval_map[best_ep]
    oob_nat_by_tag["bestep"] = best_snap.oob_nat_logits
    oob_metrics_by_tag["bestep"] = best_snap.oob_metrics

    # Full test-set WiSE-FT curve on main folds; on `gen` (LOAO/LOFO) jobs, still run full OOB WiSE-FT
    # grid to select `bestwise`, and skip unused intermediate-alpha test passes to save ~1 hr of GPU compute.
    wise_curve: List[Dict[str, Any]] = [
        {
            "alpha_tag": "0.00 (LP-init)",
            "epoch_1idx": 0,
            "alpha": 0.0,
            "oob_metrics": res.live_init_oob_metrics,
            "eval_logits": ev_init,
        }
    ]
    if kind == "main":
        for a_val in wise_alphas:
            det.apply_wise_interpolation(res.init_head_sd, best_snap.stage_b_state, alpha=float(a_val))
            ev_a = pls.predict_pangram_lora_detector(det, ds.view_specs, eval_global, device=device, batch_size=eval_bs)
            m_a = next(
                (
                    w["oob_metrics"]
                    for w in res.wise_grid_results
                    if w["epoch_1idx"] == best_ep and abs(float(w["alpha"]) - float(a_val)) < 1e-6
                ),
                best_snap.oob_metrics,
            )
            wise_curve.append(
                {
                    "alpha_tag": f"ep{best_ep}@{a_val:.2f}",
                    "epoch_1idx": best_ep,
                    "alpha": float(a_val),
                    "oob_metrics": m_a,
                    "eval_logits": ev_a,
                }
            )
    wise_curve.append(
        {
            "alpha_tag": f"ep{best_ep}@1.00",
            "epoch_1idx": best_ep,
            "alpha": 1.0,
            "oob_metrics": best_snap.oob_metrics,
            "eval_logits": ep_eval_map[best_ep],
        }
    )

    bw = res.best_wise_spec
    bw_ep = int(bw["epoch_1idx"])
    bw_alpha = float(bw["alpha"])
    if bw_ep == 0 or bw_alpha == 0.0:
        ev_bw = ev_init
    elif bw_alpha == 1.0 and bw_ep in ep_eval_map:
        ev_bw = ep_eval_map[bw_ep]
    else:
        matched = next(
            (r for r in wise_curve if r["epoch_1idx"] == bw_ep and abs(float(r["alpha"]) - bw_alpha) < 1e-6),
            None,
        )
        if matched is not None:
            ev_bw = matched["eval_logits"]
        else:
            sn_bw = next(s for s in res.epoch_snapshots if s.epoch_1idx == bw_ep)
            det.apply_wise_interpolation(res.init_head_sd, sn_bw.stage_b_state, alpha=bw_alpha)
            ev_bw = pls.predict_pangram_lora_detector(det, ds.view_specs, eval_global, device=device, batch_size=eval_bs)
    logits_by_tag["bestwise"] = ev_bw
    oob_nat_by_tag["bestwise"] = bw["oob_nat_logits"]
    oob_metrics_by_tag["bestwise"] = bw["oob_metrics"]

    # Save compact checkpoint for main folds (for deployment / later analysis)
    if kind == "main":
        sn_bw_save = next((s for s in res.epoch_snapshots if s.epoch_1idx == bw_ep), best_snap)
        atomic_torch_save(
            {
                "split_version": ds.split_version,
                "split_sha256": ds.split_sha256,
                "oob_shards": oob_shards,
                "fold": fi,
                "protocol": proto,
                "rank": rank,
                "alpha": alpha,
                "lora_alpha_mode": str(args.lora_alpha_mode),
                "lora_start_1idx": int(det.lora_start_1idx),
                "lora_end_1idx": int(det.lora_end_1idx),
                "init_head_sd": res.init_head_sd,
                "bestep_epoch_1idx": best_ep,
                "bestep_state": best_snap.stage_b_state,
                "bestwise_epoch_1idx": bw_ep,
                "bestwise_alpha": bw_alpha,
                "bestwise_tag": str(bw["tag"]),
                "bestwise_state": sn_bw_save.stage_b_state,
                "bestep_spectrum": res.bestep_spectrum,
            },
            ckpt_dir / f"{job_id}_ckpt.pt",
        )

    atomic_torch_save(
        {
            "split_version": ds.split_version,
            "split_sha256": ds.split_sha256,
            "oob_shards": oob_shards,
            "job_id": job_id,
            "kind": kind,
            "rank": rank,
            "alpha": alpha,
            "lora_alpha_mode": str(args.lora_alpha_mode),
            "lora_start_1idx": int(det.lora_start_1idx),
            "lora_end_1idx": int(det.lora_end_1idx),
            "n_lora_params": n_lora_params,
            "fold": fi,
            "protocol": proto,
            "epochs": epochs,
            "seed": seed_val,
            "eval_layout": eval_layout,
            "eval_global": eval_global,
            "oob_nat_strata": sp.oob_val_nat_strata,
            "best_epoch_1idx": best_ep,
            "bestwise_tag": str(bw["tag"]),
            "bestwise_epoch_1idx": bw_ep,
            "bestwise_alpha": bw_alpha,
            "bestep_spectrum": res.bestep_spectrum,
            "epoch_diagnostics": [
                {
                    "epoch_1idx": s.epoch_1idx,
                    "train_loss": s.train_loss,
                    "train_tau_obs": s.train_tau_obs,
                    "eff_syn_tau": s.eff_syn_tau,
                    "eff_nat_tau": s.eff_nat_tau,
                    "b_attn_norm": s.b_attn_norm,
                    "oob_metrics": s.oob_metrics,
                }
                for s in res.epoch_snapshots
            ],
            "logits": logits_by_tag,
            "oob_nat_logits": oob_nat_by_tag,
            "oob_metrics": oob_metrics_by_tag,
            "wise_curve": wise_curve,
            "elapsed_sec": round(time.time() - t0, 1),
        },
        out_pt,
    )
    del det, init_head, res
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    print(f"=== [Phase2 {job_id} on {device}] Saved {out_pt.name} in {time.time() - t0:.1f}s ===", flush=True)
    return out_pt


def build_lora_job_list(args: argparse.Namespace) -> List[Dict[str, Any]]:
    ranks = parse_int_list(args.lora_ranks)
    lora_folds = parse_int_list(args.lora_folds)
    gen_protos = parse_str_list(args.lora_gen_protocols)
    jobs: List[Dict[str, Any]] = []
    # Schedule longer 3-epoch main jobs first for tightest 2-GPU load balancing
    for fi in lora_folds:
        for r in ranks:
            jobs.append(
                {
                    "job_id": f"main_r{r}_fold{fi}",
                    "kind": "main",
                    "rank": int(r),
                    "fold": int(fi),
                    "protocol": "full",
                    "epochs": int(args.lora_epochs),
                }
            )
    for proto in gen_protos:
        for r in ranks:
            jobs.append(
                {
                    "job_id": f"gen_r{r}_{proto}_fold0",
                    "kind": "gen",
                    "rank": int(r),
                    "fold": 0,
                    "protocol": proto,
                    "epochs": int(args.lora_gen_epochs),
                }
            )
    return jobs


def run_lora_claim_queue_worker(
    ds: V4Dataset,
    jobs: List[Dict[str, Any]],
    args: argparse.Namespace,
    device: str,
    out_dir: Path,
    esm_loader_fn: Any = None,
) -> None:
    """Dynamically claim and execute pending LoRA jobs using atomic `O_CREAT|O_EXCL` claim files."""
    claims_dir = out_dir / "lora" / ".claims"
    claims_dir.mkdir(parents=True, exist_ok=True)
    for job in jobs:
        jid = str(job["job_id"])
        out_pt = out_dir / "lora" / f"{jid}.pt"
        if args.resume and out_pt.is_file():
            prev = torch.load(out_pt, map_location="cpu", weights_only=False)
            verify_artifact_provenance(prev, ds, int(args.oob_shards), str(out_pt))
            continue
        claim_p = claims_dir / f"{jid}.claim"
        try:
            fd = os.open(str(claim_p), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"pid={os.getpid()} dev={device}\n".encode("utf-8"))
            os.close(fd)
        except FileExistsError:
            continue
        run_single_lora_job(ds, job, args, device=device, out_dir=out_dir, esm_loader_fn=esm_loader_fn)


def run_phase_lora(
    ds: V4Dataset,
    args: argparse.Namespace,
    devices: Sequence[str],
    out_dir: Path,
    esm_loader_fn: Any = None,
) -> None:
    jobs = build_lora_job_list(args)
    if not jobs:
        print("[Phase2] No LoRA jobs requested.", flush=True)
        return

    claims_dir = out_dir / "lora" / ".claims"
    if claims_dir.is_dir():
        for cf in claims_dir.glob("*.claim"):
            cf.unlink(missing_ok=True)

    # Single device or injected unit-test loader -> run directly in-process
    if len(devices) <= 1 or esm_loader_fn is not None:
        run_lora_claim_queue_worker(ds, jobs, args, device=devices[0], out_dir=out_dir, esm_loader_fn=esm_loader_fn)
        return

    # Multi-GPU: spawn 1 isolated subprocess per GPU sharing the atomic claim queue (zero GIL contention!)
    jobs_json_path = out_dir / "lora" / "_pending_jobs.json"
    jobs_json_path.parent.mkdir(parents=True, exist_ok=True)
    jobs_json_path.write_text(json.dumps(jobs, indent=2) + "\n", encoding="utf-8")

    procs: List[Tuple[str, subprocess.Popen]] = []
    base_cmd = [
        sys.executable, "-u", str(Path(__file__).resolve()),
        "--phase", "lora_worker",
        "--v4-split-dir", str(args.v4_split_dir),
        "--oob-shards", str(args.oob_shards),
        "--out-dir", str(out_dir),
        "--crop-jitter-prob", str(args.crop_jitter_prob),
        "--seed", str(args.seed),
        "--lp-eos-weight", str(args.lp_eos_weight),
        "--lora-alpha-mode", str(args.lora_alpha_mode),
        "--lora-rslora-alpha", str(args.lora_rslora_alpha),
        "--lora-epochs", str(args.lora_epochs),
        "--lora-gen-epochs", str(args.lora_gen_epochs),
        "--lora-micro-batch-size", str(args.lora_micro_batch_size),
        "--lora-effective-batch-size", str(args.lora_effective_batch_size),
        "--lora-eval-batch-size", str(args.lora_eval_batch_size),
        "--lora-lr", str(args.lora_lr),
        "--lora-wd", str(args.lora_wd),
        "--lora-early-lr-mult", str(args.lora_early_lr_mult),
        "--lora-head-lr", str(args.lora_head_lr),
        "--lora-head-wd", str(args.lora_head_wd),
        "--lora-attn-dropout", str(args.lora_attn_dropout),
        "--lora-ckpt-every-n", str(args.lora_ckpt_every_n),
        "--lora-wise-alphas", str(args.lora_wise_alphas),
        "--lora-start-layer", str(args.lora_start_layer),
        "--lora-early-cutoff", str(args.lora_early_cutoff),
        "--worker-jobs-json", str(jobs_json_path),
    ]
    if not args.resume:
        base_cmd.append("--no-resume")
    if args.skip_split_gate:
        base_cmd.append("--skip-split-gate")

    print(
        f"\n=== [Phase2] Launching {len(devices)} isolated GPU LoRA queue workers over {len(jobs)} jobs ===",
        flush=True,
    )
    for dev_s in devices:
        env = os.environ.copy()
        worker_dev = dev_s
        if dev_s.startswith("cuda:"):
            gpu_idx = dev_s.split(":", 1)[1]
            env["CUDA_VISIBLE_DEVICES"] = gpu_idx
            worker_dev = "cuda:0"
        cmd = base_cmd + ["--devices", worker_dev]
        p = subprocess.Popen(cmd, env=env)
        procs.append((dev_s, p))

    # Fail-fast monitor across GPU workers
    failed_rc = 0
    while True:
        alive = 0
        for dev_s, p in procs:
            rc = p.poll()
            if rc is None:
                alive += 1
            elif rc != 0 and failed_rc == 0:
                failed_rc = rc
                print(f"[Phase2] FAIL-FAST: worker on {dev_s} exited with rc={rc}; terminating siblings...", flush=True)
                for _d2, p2 in procs:
                    if p2.poll() is None:
                        p2.terminate()
        if alive == 0:
            break
        time.sleep(3)
    for _d, p in procs:
        p.wait()
    if failed_rc != 0:
        raise RuntimeError(f"Phase 2 LoRA multi-GPU worker failed with exit code {failed_rc}")


# =============================================================================
# 5. Phase 3: Unified `v4.4` Metric Evaluator & Report Aggregator
# =============================================================================

def eval_fold_metrics_v4(
    ds: V4Dataset,
    sp: V4Split,
    syn_by_cell: Dict[str, np.ndarray],
    nat_scores: np.ndarray,
    syn_crop_scores: Optional[np.ndarray] = None,
    nat_crop_scores: Optional[np.ndarray] = None,
    oob_nat_scores: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute exact `v4.4` balanced (`25%/stratum`) & unweighted metrics, family slices, conditioning
    slices, `Nat12k`-vs-`AuxV26` FPR, crop robustness, and OOB->Test realized FPR calibration."""
    ns = np.asarray(nat_scores, dtype=np.float64)
    st_ids = np.asarray(sp.test_nat_strata, dtype=np.int64)
    valid_sids = [int(s) for s in range(len(NAT_STRATA_ORDER)) if int(np.sum(st_ids == s)) > 0]
    nat_w_bal = np.zeros(len(ns), dtype=np.float64)
    for s in valid_sids:
        m = st_ids == s
        nat_w_bal[m] = (1.0 / float(len(valid_sids))) / float(np.sum(m))

    thr_unw = float(np.quantile(ns, 0.99))
    thr_bal = weighted_quantile(ns, 0.99, nat_w_bal)
    st_thrs = {s: float(np.quantile(ns[st_ids == s], 0.99)) for s in valid_sids}
    thr_maxst = float(max(st_thrs.values())) if st_thrs else thr_unw

    per_cell: Dict[str, Dict[str, Any]] = {}
    cond_p2_bal: Dict[str, List[float]] = defaultdict(list)
    cond_tp_bal: Dict[str, List[float]] = defaultdict(list)

    for c in sp.test_cells:
        sc = np.asarray(syn_by_cell[c], dtype=np.float64)
        if len(sc) == 0:
            continue
        y = np.r_[np.ones(len(sc), dtype=np.int32), np.zeros(len(ns), dtype=np.int32)]
        scores = np.r_[sc, ns]
        w_bal = np.r_[np.full(len(sc), 1.0 / float(len(sc)), dtype=np.float64), nat_w_bal]
        p2_unw = float(roc_auc_score(y, scores, max_fpr=0.02))
        p2_bal = float(roc_auc_score(y, scores, max_fpr=0.02, sample_weight=w_bal))
        auc_bal = float(roc_auc_score(y, scores, sample_weight=w_bal))
        tp_unw = float(np.mean(sc > thr_unw))
        tp_bal = float(np.mean(sc > thr_bal))
        tp_maxst = float(np.mean(sc > thr_maxst))
        per_cell[c] = {
            "n": int(len(sc)),
            "arch": ds.cell_to_arch[c],
            "conditioning": ds.cell_to_cond[c],
            "family_group": ds.cell_to_family[c],
            "pauc2_unw": p2_unw,
            "pauc2_bal": p2_bal,
            "auroc_bal": auc_bal,
            "tpr1_unw": tp_unw,
            "tpr1_bal": tp_bal,
            "tpr1_maxst": tp_maxst,
            "tpr1_by_stratum": {NAT_STRATA_ORDER[s]: float(np.mean(sc > st_thrs[s])) for s in valid_sids},
        }
        cd = ds.cell_to_cond[c]
        cond_p2_bal[cd].append(p2_bal)
        cond_tp_bal[cd].append(tp_bal)

    cells_ok = list(per_cell.keys())
    fam_slices: Dict[str, Dict[str, float]] = {}
    for sl_nm, sl_cells in ds.family_slices.items():
        act = [c for c in sl_cells if c in per_cell]
        if not act:
            continue
        sl_entry: Dict[str, float] = {
            "n_cells": float(len(act)),
            "cb_pauc2_bal": float(np.mean([per_cell[c]["pauc2_bal"] for c in act])),
            "cb_pauc2_unw": float(np.mean([per_cell[c]["pauc2_unw"] for c in act])),
            "cb_tpr1_bal": float(np.mean([per_cell[c]["tpr1_bal"] for c in act])),
            "cb_tpr1_maxst": float(np.mean([per_cell[c]["tpr1_maxst"] for c in act])),
            "cb_auroc_bal": float(np.mean([per_cell[c]["auroc_bal"] for c in act])),
        }
        # Also compute conditioning-macro average inside `neutral_19`
        by_cd: Dict[str, List[float]] = defaultdict(list)
        by_cd_tp: Dict[str, List[float]] = defaultdict(list)
        for c in act:
            by_cd[per_cell[c]["conditioning"]].append(per_cell[c]["pauc2_bal"])
            by_cd_tp[per_cell[c]["conditioning"]].append(per_cell[c]["tpr1_bal"])
        if len(by_cd) >= 2:
            sl_entry["cond_macro_pauc2_bal"] = float(np.mean([np.mean(v) for v in by_cd.values()]))
            sl_entry["cond_macro_tpr1_bal"] = float(np.mean([np.mean(v) for v in by_cd_tp.values()]))
        fam_slices[sl_nm] = sl_entry

    # Stratum & Nat12k-vs-AuxV26 FPR at balanced 1% threshold
    te_waves = np.array([ds.waves[int(g)] for g in sp.test_nat_global.tolist()])
    fpr_st_bal: Dict[str, float] = {}
    fpr_n12_a26: Dict[str, Dict[str, float]] = {}
    for s in valid_sids:
        st_nm = NAT_STRATA_ORDER[s]
        m = st_ids == s
        fpr_st_bal[st_nm] = float(np.mean(ns[m] > thr_bal))
        m_n12 = m & (te_waves == "nat12k")
        m_a26 = m & (te_waves == "aux26")
        fpr_n12_a26[st_nm] = {
            "nat12k": float(np.mean(ns[m_n12] > thr_bal)) if np.any(m_n12) else float("nan"),
            "aux26": float(np.mean(ns[m_a26] > thr_bal)) if np.any(m_a26) else float("nan"),
        }

    # OOB -> Test calibration audit (realized test FPR at OOB balanced 1% threshold)
    oob_cal: Dict[str, Any] = {}
    if oob_nat_scores is not None and len(oob_nat_scores) > 0:
        on = np.asarray(oob_nat_scores, dtype=np.float64)
        ost = np.asarray(sp.oob_val_nat_strata, dtype=np.int64)
        o_sids = [int(s) for s in range(len(NAT_STRATA_ORDER)) if int(np.sum(ost == s)) > 0]
        ow_bal = np.zeros(len(on), dtype=np.float64)
        for s in o_sids:
            m = ost == s
            ow_bal[m] = (1.0 / float(len(o_sids))) / float(np.sum(m))
        oob_thr_bal = weighted_quantile(on, 0.99, ow_bal)
        oob_thr_unw = float(np.quantile(on, 0.99))
        oob_cal = {
            "oob_thr_bal": float(oob_thr_bal),
            "oob_thr_unw": float(oob_thr_unw),
            "test_fpr_bal_at_oob_bal1": float(np.sum(nat_w_bal * (ns > oob_thr_bal))),
            "test_fpr_unw_at_oob_unw1": float(np.mean(ns > oob_thr_unw)),
            "test_fpr_by_stratum_at_oob_bal1": {
                NAT_STRATA_ORDER[s]: float(np.mean(ns[st_ids == s] > oob_thr_bal)) for s in valid_sids
            },
            "test_cb_tpr1_at_oob_bal1": float(
                np.mean([float(np.mean(np.asarray(syn_by_cell[c]) > oob_thr_bal)) for c in cells_ok])
            ) if cells_ok else float("nan"),
        }

    crop_nat_fpr = (
        float(np.mean(np.asarray(nat_crop_scores, dtype=np.float64) > thr_bal))
        if (nat_crop_scores is not None and len(nat_crop_scores) > 0)
        else float("nan")
    )
    crop_syn_tpr = (
        float(np.mean(np.asarray(syn_crop_scores, dtype=np.float64) > thr_bal))
        if (syn_crop_scores is not None and len(syn_crop_scores) > 0)
        else float("nan")
    )

    return {
        "n_test_cells": len(cells_ok),
        "n_test_nat": int(len(ns)),
        "cb_pauc2_bal": float(np.mean([per_cell[c]["pauc2_bal"] for c in cells_ok])) if cells_ok else float("nan"),
        "cb_pauc2_unw": float(np.mean([per_cell[c]["pauc2_unw"] for c in cells_ok])) if cells_ok else float("nan"),
        "cb_tpr1_bal": float(np.mean([per_cell[c]["tpr1_bal"] for c in cells_ok])) if cells_ok else float("nan"),
        "cb_tpr1_unw": float(np.mean([per_cell[c]["tpr1_unw"] for c in cells_ok])) if cells_ok else float("nan"),
        "cb_tpr1_maxst": float(np.mean([per_cell[c]["tpr1_maxst"] for c in cells_ok])) if cells_ok else float("nan"),
        "cb_auroc_bal": float(np.mean([per_cell[c]["auroc_bal"] for c in cells_ok])) if cells_ok else float("nan"),
        "family_slices": fam_slices,
        "cond_pauc2_bal": {k: float(np.mean(v)) for k, v in sorted(cond_p2_bal.items())},
        "cond_tpr1_bal": {k: float(np.mean(v)) for k, v in sorted(cond_tp_bal.items())},
        "fpr_stratum_at_bal1": fpr_st_bal,
        "fpr_nat12k_vs_aux26_at_bal1": fpr_n12_a26,
        "oob_calibration": oob_cal,
        "crop_nat_fpr_at_bal1": crop_nat_fpr,
        "crop_syn_tpr_at_bal1": crop_syn_tpr,
        "nat_q50": float(np.quantile(ns, 0.50)),
        "nat_q99_bal": float(thr_bal),
        "nat_q99_unw": float(thr_unw),
        "nat_max": float(np.max(ns)),
        "per_cell": per_cell,
    }


def _mean_std_across_folds(fold_metrics: Dict[int, Dict[str, Any]], folds: Sequence[int]) -> Dict[str, Any]:
    use_f = [f for f in folds if f in fold_metrics]
    if not use_f:
        return {}
    keys = ("cb_pauc2_bal", "cb_pauc2_unw", "cb_tpr1_bal", "cb_tpr1_unw", "cb_tpr1_maxst", "cb_auroc_bal",
            "crop_nat_fpr_at_bal1", "crop_syn_tpr_at_bal1")
    out: Dict[str, Any] = {"folds": use_f}
    for k in keys:
        vals = [float(fold_metrics[f][k]) for f in use_f if math.isfinite(float(fold_metrics[f].get(k, float("nan"))))]
        out[f"{k}_mean"] = float(np.mean(vals)) if vals else float("nan")
        out[f"{k}_std"] = float(np.std(vals)) if vals else float("nan")
    for sl in ("non_esm_23", "neutral_19"):
        vals_p = [float(fold_metrics[f]["family_slices"][sl]["cb_pauc2_bal"]) for f in use_f if sl in fold_metrics[f]["family_slices"]]
        vals_t = [float(fold_metrics[f]["family_slices"][sl]["cb_tpr1_bal"]) for f in use_f if sl in fold_metrics[f]["family_slices"]]
        out[f"{sl}_pauc2_bal_mean"] = float(np.mean(vals_p)) if vals_p else float("nan")
        out[f"{sl}_tpr1_bal_mean"] = float(np.mean(vals_t)) if vals_t else float("nan")
    vals_cm = [
        float(fold_metrics[f]["family_slices"]["neutral_19"]["cond_macro_pauc2_bal"])
        for f in use_f
        if "neutral_19" in fold_metrics[f]["family_slices"]
        and "cond_macro_pauc2_bal" in fold_metrics[f]["family_slices"]["neutral_19"]
    ]
    out["neutral_19_cond_macro_pauc2_bal_mean"] = float(np.mean(vals_cm)) if vals_cm else float("nan")
    oob_fprs = [
        float(fold_metrics[f]["oob_calibration"]["test_fpr_bal_at_oob_bal1"])
        for f in use_f
        if fold_metrics[f].get("oob_calibration")
    ]
    out["realized_fpr_bal_at_oob1_mean"] = float(np.mean(oob_fprs)) if oob_fprs else float("nan")
    out["realized_fpr_bal_at_oob1_by_fold"] = {str(f): round(float(fold_metrics[f]["oob_calibration"]["test_fpr_bal_at_oob_bal1"]) * 100, 2) for f in use_f if fold_metrics[f].get("oob_calibration")}
    return out


def run_phase_aggregate(
    ds: V4Dataset,
    args: argparse.Namespace,
    out_dir: Path,
) -> Path:
    """Aggregate all completed Phase-1 and Phase-2 `.pt` artifacts into unified reports, JSON, and OOF TSV."""
    oob_shards = int(args.oob_shards)
    heads_dir = out_dir / "heads"
    lora_dir = out_dir / "lora"

    # mode_name -> {fold -> metrics_dict}
    main_metrics: Dict[str, Dict[int, Dict[str, Any]]] = defaultdict(dict)
    # mode_name -> {fold -> {global_idx -> logit}} for OOF TSV
    oof_logits: Dict[str, Dict[int, Dict[int, float]]] = defaultdict(lambda: defaultdict(dict))
    # mode_name -> {fold -> single_seed_stats}
    single_seed_summary: Dict[str, Dict[int, Dict[str, float]]] = defaultdict(dict)
    # lora diagnostics: (rank, fold) -> dict
    lora_diags: Dict[str, Dict[str, Any]] = {}
    # gen_metrics[protocol][mode_name] -> metrics_dict
    gen_metrics: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)

    def _record_oof(mode: str, fi: int, sp: V4Split, syn_d: Dict[str, np.ndarray], nat_s: np.ndarray) -> None:
        for gi, val in zip(sp.test_nat_global.tolist(), nat_s.tolist()):
            oof_logits[mode][fi][int(gi)] = float(val)
        for c in sp.test_cells:
            for gi, val in zip(sp.test_syn_by_cell[c].tolist(), syn_d[c].tolist()):
                oof_logits[mode][fi][int(gi)] = float(val)

    # 1. Load all main-fold frozen head artifacts
    for pt_p in sorted(heads_dir.glob("main_fold*.pt")):
        obj = torch.load(pt_p, map_location="cpu", weights_only=False)
        verify_artifact_provenance(obj, ds, oob_shards, str(pt_p))
        fi = int(obj["fold"])
        sp = build_v4_split(ds, test_fold=fi, protocol="full", oob_shards_count=oob_shards)
        layout = obj["eval_layout"]

        # Pangram LP baseline
        lp = obj["pangram_lp"]
        syn_lp, nat_lp, sc_lp, nc_lp = unpack_eval_logits(lp["ens_eval_logits"], layout)
        main_metrics["pangram_lp_ens3"][fi] = eval_fold_metrics_v4(
            ds, sp, syn_lp, nat_lp, sc_lp, nc_lp, lp["ens_oob_nat_logits"]
        )
        _record_oof("pangram_lp_ens3", fi, sp, syn_lp, nat_lp)

        # Frozen 188d heads (single seeds + 3-seed ensemble)
        for dm_raw, hd_obj in sorted(obj["heads_by_d_model"].items(), key=lambda kv: int(kv[0])):
            dm = int(dm_raw)
            seeds = hd_obj["seeds"]
            s_p2s, s_tp1s, s_neut = [], [], []
            for s_i, se in enumerate(seeds):
                syn_s, nat_s, sc_s, nc_s = unpack_eval_logits(se["eval_logits"], layout)
                ms = eval_fold_metrics_v4(ds, sp, syn_s, nat_s, sc_s, nc_s, se["oob_nat_logits"])
                s_p2s.append(ms["cb_pauc2_bal"])
                s_tp1s.append(ms["cb_tpr1_bal"])
                s_neut.append(ms["family_slices"]["neutral_19"]["cb_pauc2_bal"])
                if s_i == 0:
                    m_s0 = f"head188_d{dm}_s0"
                    main_metrics[m_s0][fi] = ms
                    _record_oof(m_s0, fi, sp, syn_s, nat_s)
            single_seed_summary[f"head188_d{dm}_1seed_avg"][fi] = {
                "n_seeds": len(seeds),
                "cb_pauc2_bal_mean": float(np.mean(s_p2s)),
                "cb_pauc2_bal_std": float(np.std(s_p2s)),
                "cb_tpr1_bal_mean": float(np.mean(s_tp1s)),
                "cb_tpr1_bal_std": float(np.std(s_tp1s)),
                "neutral_19_pauc2_bal_mean": float(np.mean(s_neut)),
            }
            syn_e, nat_e, sc_e, nc_e = unpack_eval_logits(hd_obj["ens_eval_logits"], layout)
            m_ens = f"head188_d{dm}_ens{len(seeds)}"
            main_metrics[m_ens][fi] = eval_fold_metrics_v4(
                ds, sp, syn_e, nat_e, sc_e, nc_e, hd_obj["ens_oob_nat_logits"]
            )
            _record_oof(m_ens, fi, sp, syn_e, nat_e)

    # 2. Load all main-fold LoRA artifacts
    for pt_p in sorted(lora_dir.glob("main_r*_fold*.pt")):
        obj = torch.load(pt_p, map_location="cpu", weights_only=False)
        verify_artifact_provenance(obj, ds, oob_shards, str(pt_p))
        r = int(obj["rank"])
        fi = int(obj["fold"])
        sp = build_v4_split(ds, test_fold=fi, protocol="full", oob_shards_count=oob_shards)
        layout = obj["eval_layout"]

        for tag_key in ("bestep", "bestwise"):
            mode = f"lora_r{r}_{tag_key}"
            syn_l, nat_l, sc_l, nc_l = unpack_eval_logits(obj["logits"][tag_key], layout)
            m_l = eval_fold_metrics_v4(ds, sp, syn_l, nat_l, sc_l, nc_l, obj["oob_nat_logits"][tag_key])
            m_l["oob_cb_pauc2"] = float(obj["oob_metrics"][tag_key].get("oob_cb_pauc2", float("nan")))
            main_metrics[mode][fi] = m_l
            _record_oof(mode, fi, sp, syn_l, nat_l)

        wise_eval_summary = []
        for wc in obj.get("wise_curve", []):
            syn_w, nat_w, _, _ = unpack_eval_logits(wc["eval_logits"], layout)
            mw = eval_fold_metrics_v4(ds, sp, syn_w, nat_w)
            wise_eval_summary.append(
                {
                    "alpha_tag": wc["alpha_tag"],
                    "alpha": float(wc["alpha"]),
                    "oob_cb_pauc2": float(wc["oob_metrics"].get("oob_cb_pauc2", float("nan"))),
                    "test_cb_pauc2_bal": float(mw["cb_pauc2_bal"]),
                    "test_cb_tpr1_bal": float(mw["cb_tpr1_bal"]),
                    "test_neutral19_pauc2_bal": float(mw["family_slices"]["neutral_19"]["cb_pauc2_bal"]),
                }
            )
        lora_diags[f"r{r}_fold{fi}"] = {
            "rank": r,
            "alpha": float(obj["alpha"]),
            "n_lora_params": int(obj["n_lora_params"]),
            "fold": fi,
            "best_epoch_1idx": int(obj["best_epoch_1idx"]),
            "bestwise_tag": str(obj["bestwise_tag"]),
            "bestwise_alpha": float(obj["bestwise_alpha"]),
            "spectrum": obj["bestep_spectrum"],
            "wise_curve": wise_eval_summary,
            "elapsed_sec": float(obj.get("elapsed_sec", 0.0)),
        }

    # 3. Load all Fold-0 generalization artifacts (heads + LoRA)
    for pt_p in sorted(heads_dir.glob("gen_*_fold0.pt")):
        obj = torch.load(pt_p, map_location="cpu", weights_only=False)
        verify_artifact_provenance(obj, ds, oob_shards, str(pt_p))
        proto = str(obj["protocol"])
        sp = build_v4_split(ds, test_fold=0, protocol=proto, oob_shards_count=oob_shards)
        layout = obj["eval_layout"]

        lp = obj["pangram_lp"]
        syn_lp, nat_lp, _, _ = unpack_eval_logits(lp["ens_eval_logits"], layout)
        gen_metrics[proto]["pangram_lp_ens3"] = eval_fold_metrics_v4(
            ds, sp, syn_lp, nat_lp, oob_nat_scores=lp["ens_oob_nat_logits"]
        )
        for dm_raw, hd_obj in sorted(obj["heads_by_d_model"].items(), key=lambda kv: int(kv[0])):
            dm = int(dm_raw)
            seeds = hd_obj["seeds"]
            syn_s0, nat_s0, _, _ = unpack_eval_logits(seeds[0]["eval_logits"], layout)
            gen_metrics[proto][f"head188_d{dm}_s0"] = eval_fold_metrics_v4(
                ds, sp, syn_s0, nat_s0, oob_nat_scores=seeds[0]["oob_nat_logits"]
            )
            syn_e, nat_e, _, _ = unpack_eval_logits(hd_obj["ens_eval_logits"], layout)
            gen_metrics[proto][f"head188_d{dm}_ens{len(seeds)}"] = eval_fold_metrics_v4(
                ds, sp, syn_e, nat_e, oob_nat_scores=hd_obj["ens_oob_nat_logits"]
            )

    for pt_p in sorted(lora_dir.glob("gen_r*_*_fold0.pt")):
        obj = torch.load(pt_p, map_location="cpu", weights_only=False)
        verify_artifact_provenance(obj, ds, oob_shards, str(pt_p))
        r = int(obj["rank"])
        proto = str(obj["protocol"])
        sp = build_v4_split(ds, test_fold=0, protocol=proto, oob_shards_count=oob_shards)
        layout = obj["eval_layout"]
        for tag_key in ("bestep", "bestwise"):
            syn_l, nat_l, _, _ = unpack_eval_logits(obj["logits"][tag_key], layout)
            gen_metrics[proto][f"lora_r{r}_{tag_key}"] = eval_fold_metrics_v4(
                ds, sp, syn_l, nat_l, oob_nat_scores=obj["oob_nat_logits"][tag_key]
            )

    # Order modes cleanly
    ordered_modes: List[str] = []
    for m in sorted(main_metrics.keys()):
        if m.startswith("head188_"):
            ordered_modes.append(m)
    if "pangram_lp_ens3" in main_metrics:
        ordered_modes.append("pangram_lp_ens3")
    for r in sorted({int(m.split("_")[1][1:]) for m in main_metrics if m.startswith("lora_r")}):
        for tk in ("bestep", "bestwise"):
            nm = f"lora_r{r}_{tk}"
            if nm in main_metrics:
                ordered_modes.append(nm)

    all_eval_folds = sorted({fi for fm in main_metrics.values() for fi in fm.keys()})
    lora_eval_folds = sorted({fi for m, fm in main_metrics.items() if m.startswith("lora_r") for fi in fm.keys()})
    matched_folds = lora_eval_folds if lora_eval_folds else all_eval_folds

    # Build human-readable report
    rep: List[str] = []
    rep.append("=" * 150)
    rep.append(
        f"ESM-2 650M v4.4 ARCHITECTURE & RANK SWEEP REPORT "
        f"(version={ds.split_version}, sha256={ds.split_sha256[:16]}..., oob_shards={oob_shards})"
    )
    rep.append("=" * 150)

    def _append_main_table(title: str, modes_use: Sequence[str], folds_use: Sequence[int]) -> None:
        rep.append(f"\n{title} (Folds={list(folds_use)}):")
        rep.append(
            f"  {'Mode':<22} | {'CB pA2(bal)':>13} | {'TPR@1(bal)':>12} | {'TPR@1(maxS)':>11} | "
            f"{'NonESM pA2':>10} | {'Neut19 pA2':>10} | {'N19-CM pA2':>10} | {'AUROC':>6} | {'OOB->TeFPR':>10}"
        )
        rep.append("  " + "-" * 130)
        for m in modes_use:
            agg = _mean_std_across_folds(main_metrics[m], folds_use)
            if not agg:
                continue
            p2_s = f"{agg['cb_pauc2_bal_mean']:.4f}±{agg['cb_pauc2_bal_std']:.4f}"
            tp_s = f"{agg['cb_tpr1_bal_mean'] * 100:5.2f}±{agg['cb_tpr1_bal_std'] * 100:4.2f}%"
            mx_s = f"{agg['cb_tpr1_maxst_mean'] * 100:6.2f}%"
            ne_s = f"{agg['non_esm_23_pauc2_bal_mean']:.4f}"
            n19_s = f"{agg['neutral_19_pauc2_bal_mean']:.4f}"
            cm_s = f"{agg['neutral_19_cond_macro_pauc2_bal_mean']:.4f}"
            au_s = f"{agg['cb_auroc_bal_mean']:.4f}"
            fp_s = f"{agg['realized_fpr_bal_at_oob1_mean'] * 100:5.2f}%"
            rep.append(
                f"  {m:<22} | {p2_s:>13} | {tp_s:>12} | {mx_s:>11} | {ne_s:>10} | {n19_s:>10} | {cm_s:>10} | {au_s:>6} | {fp_s:>10}"
            )

    if len(all_eval_folds) > len(matched_folds):
        head_modes = [m for m in ordered_modes if not m.startswith("lora_r")]
        _append_main_table("1a. FULL 5-FOLD CV — FROZEN 188d HEADS & PANGRAM LP", head_modes, all_eval_folds)
    _append_main_table("1b. MATCHED-FOLD COMPARISON — ALL CONDITIONS", ordered_modes, matched_folds)

    if single_seed_summary:
        rep.append("\n1c. SINGLE-SEED (MEAN ± STD ACROSS SEEDS) vs 3-SEED ENSEMBLE GAIN:")
        for k_ss, f_map in sorted(single_seed_summary.items()):
            use_f = [f for f in all_eval_folds if f in f_map]
            p2_m = float(np.mean([f_map[f]["cb_pauc2_bal_mean"] for f in use_f]))
            p2_sd = float(np.mean([f_map[f]["cb_pauc2_bal_std"] for f in use_f]))
            tp_m = float(np.mean([f_map[f]["cb_tpr1_bal_mean"] for f in use_f]))
            rep.append(
                f"  {k_ss:<26} (Folds={use_f}): 1-seed mean pAUC2(bal)={p2_m:.4f} (within-fold seed SD={p2_sd:.4f}) | TPR@1(bal)={tp_m * 100:.2f}%"
            )

    if lora_diags:
        rep.append("\n2. PANGRAM ATTENTION-LoRA DIAGNOSTICS, SPECTRUM & WiSE-FT CURVES:")
        for dk, dd in sorted(lora_diags.items()):
            sp_d = dd["spectrum"]
            rep.append(
                f"  {dk:<12} | r={dd['rank']} alpha={dd['alpha']:.1f} params={dd['n_lora_params']:,} | "
                f"bestep=ep{dd['best_epoch_1idx']} bestwise={dd['bestwise_tag']} | "
                f"erank={sp_d['erank']:.2f} send/s1={sp_d['send_over_s1']:.3f} ||dW||={sp_d['b_attn_norm']:.2f} ({dd['elapsed_sec']:.0f}s)"
            )
            curve_s = " | ".join(
                f"{w['alpha_tag']}: oob={w['oob_cb_pauc2']:.4f}/te={w['test_cb_pauc2_bal']:.4f}"
                for w in dd["wise_curve"]
            )
            rep.append(f"    WiSE-FT: {curve_s}")

    if gen_metrics:
        rep.append("\n3. FOLD-0 GENERALIZATION PROTOCOLS (LOAO / STRICT-LOFO / STRICT-LOCO — CB pAUC@2% bal / TPR@1% bal):")
        gen_modes = [m for m in ordered_modes if any(m in gm for gm in gen_metrics.values())]
        hdr = f"  {'Protocol':<28} | " + " | ".join(f"{m:<17}" for m in gen_modes)
        rep.append(hdr)
        rep.append("  " + "-" * (len(hdr) - 2))
        for proto in sorted(gen_metrics.keys()):
            row_cells = []
            for m in gen_modes:
                gm = gen_metrics[proto].get(m)
                if gm is None:
                    row_cells.append(f"{'—':<17}")
                else:
                    row_cells.append(f"{gm['cb_pauc2_bal']:.4f} ({gm['cb_tpr1_bal'] * 100:4.1f}%)   ")
            rep.append(f"  {proto:<28} | " + " | ".join(row_cells))

        # 4-Arch LOAO summary mean
        loao4 = [p for p in ("loao_PoET-2", "loao_EvoDiff", "loao_Dayhoff", "loao_ProtMamba") if p in gen_metrics]
        if len(loao4) >= 2:
            row_m = []
            for m in gen_modes:
                vals_p = [gen_metrics[p][m]["cb_pauc2_bal"] for p in loao4 if m in gen_metrics[p]]
                vals_t = [gen_metrics[p][m]["cb_tpr1_bal"] for p in loao4 if m in gen_metrics[p]]
                if len(vals_p) == len(loao4):
                    row_m.append(f"{np.mean(vals_p):.4f} ({np.mean(vals_t) * 100:4.1f}%)   ")
                else:
                    row_m.append(f"{'—':<17}")
            rep.append("  " + "-" * (len(hdr) - 2))
            rep.append(f"  {'LOAO-4 Mean':<28} | " + " | ".join(row_m))

    rep.append("\n4. SUBGROUP, NAT12K-vs-AUX26 FPR & CONSTRUCT-CROP AUDIT (MATCHED FOLDS):")
    for m in ordered_modes:
        use_f = [f for f in matched_folds if f in main_metrics[m]]
        if not use_f:
            continue
        st_strs = []
        for st_nm in NAT_STRATA_ORDER:
            fpr_v = float(np.mean([main_metrics[m][f]["fpr_stratum_at_bal1"][st_nm] for f in use_f])) * 100
            n12_v = float(np.mean([main_metrics[m][f]["fpr_nat12k_vs_aux26_at_bal1"][st_nm]["nat12k"] for f in use_f])) * 100
            a26_v = float(np.mean([main_metrics[m][f]["fpr_nat12k_vs_aux26_at_bal1"][st_nm]["aux26"] for f in use_f])) * 100
            st_strs.append(f"{st_nm[:4]}={fpr_v:.2f}%(n12:{n12_v:.2f}/a26:{a26_v:.2f})")
        cn = float(np.mean([main_metrics[m][f]["crop_nat_fpr_at_bal1"] for f in use_f])) * 100
        cs = float(np.mean([main_metrics[m][f]["crop_syn_tpr_at_bal1"] for f in use_f])) * 100
        rep.append(f"  {m:<22} | " + " ".join(st_strs) + f" | CropNat={cn:.2f}% CropSyn={cs:.1f}%")

    rep_path = out_dir / "sweep_report.txt"
    rep_path.write_text("\n".join(rep) + "\n", encoding="utf-8")

    # Write OOF predictions TSV across all evaluated folds
    oof_tsv = out_dir / "oof_predictions_esm2_v44.tsv"
    with oof_tsv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["v4_idx", "fold", "role", "cell_or_stratum", "arch", "conditioning", "wave"] + ordered_modes)
        for fi in all_eval_folds:
            sp = build_v4_split(ds, test_fold=fi, protocol="full", oob_shards_count=oob_shards)
            for gi in sp.test_nat_global.tolist():
                row_vals = [
                    f"{oof_logits[m][fi][int(gi)]:.5f}" if int(gi) in oof_logits[m].get(fi, {}) else ""
                    for m in ordered_modes
                ]
                w.writerow([gi, fi, "bg_nat", ds.nat_strata[gi], "Natural", "natural", ds.waves[gi]] + row_vals)
            for c in sp.test_cells:
                for gi in sp.test_syn_by_cell[c].tolist():
                    row_vals = [
                        f"{oof_logits[m][fi][int(gi)]:.5f}" if int(gi) in oof_logits[m].get(fi, {}) else ""
                        for m in ordered_modes
                    ]
                    w.writerow([gi, fi, "syn", c, ds.archs[gi], ds.conditionings[gi], ds.waves[gi]] + row_vals)

    summary_json = out_dir / "sweep_summary.json"
    summary_payload = {
        "split_version": ds.split_version,
        "split_sha256": ds.split_sha256,
        "oob_shards": oob_shards,
        "config": vars(args),
        "ordered_modes": ordered_modes,
        "all_eval_folds": all_eval_folds,
        "matched_folds": matched_folds,
        "main_summary_all_folds": {
            m: _mean_std_across_folds(main_metrics[m], all_eval_folds) for m in ordered_modes
        },
        "main_summary_matched_folds": {
            m: _mean_std_across_folds(main_metrics[m], matched_folds) for m in ordered_modes
        },
        "single_seed_summary": dict(single_seed_summary),
        "main_per_fold": {
            m: {str(f): {k: v for k, v in md.items() if k != "per_cell"} for f, md in fm.items()}
            for m, fm in main_metrics.items()
        },
        "main_per_cell_matched": {
            m: {str(f): main_metrics[m][f]["per_cell"] for f in matched_folds if f in main_metrics[m]}
            for m in ordered_modes
        },
        "lora_diagnostics": lora_diags,
        "generalization_fold0": {
            proto: {
                m: {k: v for k, v in md.items() if k != "per_cell"}
                for m, md in gm.items()
            }
            for proto, gm in gen_metrics.items()
        },
    }
    summary_json.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Aggregate] Wrote:\n  - {rep_path}\n  - {summary_json}\n  - {oof_tsv}", flush=True)
    return rep_path


# =============================================================================
# 6. CLI Entrypoint
# =============================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Clean v4.4-native ESM-2 650M sweep: 128d/256d frozen 188d heads (1-seed + 3-seed) + r=2,4,8 Pangram Attention-LoRA."
    )
    ap.add_argument("--phase", type=str, default="all", choices=("all", "heads", "lora", "lora_worker", "aggregate"))
    ap.add_argument("--v4-split-dir", type=str, default=str(V4_DIR_DEFAULT))
    ap.add_argument("--oob-shards", type=int, default=1, choices=(1, 2))
    ap.add_argument("--out-dir", type=str, default=str(ROUND2_DIR / "esm2_v44_sweep"))
    ap.add_argument("--devices", type=str, default="", help="Comma-separated devices, e.g. 'cuda:0,cuda:1' (default: all CUDA GPUs).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--crop-jitter-prob", type=float, default=0.35)
    ap.add_argument("--resume", dest="resume", action="store_true", default=True)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    ap.add_argument("--skip-split-gate", action="store_true", help="Unit-test only: bypass pre_gpu_split_gate.")

    # Extraction cache params
    ap.add_argument("--k-basis", type=int, default=220)
    ap.add_argument("--k-basis-l12", type=int, default=112)
    ap.add_argument("--samples-per-nat", type=int, default=20)
    ap.add_argument("--extract-batch-size", type=int, default=128)

    # Frozen 188d head params (explicit — zero hidden constants)
    ap.add_argument("--head-d-models", type=str, default="128,256")
    ap.add_argument("--head-seeds", type=int, default=3)
    ap.add_argument("--head-folds", type=str, default="0,1,2,3,4")
    ap.add_argument("--head-gen-protocols", type=str, default=DEFAULT_HEAD_GEN_PROTOCOLS)
    ap.add_argument("--head-epochs", type=int, default=16)
    ap.add_argument("--head-batch-size", type=int, default=256)
    ap.add_argument("--head-lr", type=float, default=1.2e-3)
    ap.add_argument("--head-wd", type=float, default=3e-2)
    ap.add_argument("--head-dropout", type=float, default=0.25)
    ap.add_argument("--head-n-heads", type=int, default=4)
    ap.add_argument("--head-conv-kernel", type=int, default=5)
    ap.add_argument("--head-paired-co-batch", dest="head_paired_co_batch", action="store_true", default=True)
    ap.add_argument("--no-head-paired-co-batch", dest="head_paired_co_batch", action="store_false")
    ap.add_argument("--head-paired-loss-weight", type=float, default=0.0)
    ap.add_argument("--head-paired-margin", type=float, default=1.5)
    ap.add_argument("--head-select-mode", type=str, default="best_oob", choices=("best_oob", "swa_top3", "last"))

    # Stage-A Pangram LP params
    ap.add_argument("--lp-seeds", type=int, default=3)
    ap.add_argument("--lp-epochs", type=int, default=24)
    ap.add_argument("--lp-batch-size", type=int, default=512)
    ap.add_argument("--lp-lr", type=float, default=2.0e-3)
    ap.add_argument("--lp-wd", type=float, default=3.0e-2)
    ap.add_argument("--lp-eos-weight", type=float, default=0.35)

    # Stage-B Pangram Attention-LoRA params
    ap.add_argument("--lora-ranks", type=str, default="2,4,8")
    ap.add_argument("--lora-alpha-mode", type=str, default="equal_r", choices=("equal_r", "double_r", "rslora"))
    ap.add_argument("--lora-rslora-alpha", type=float, default=4.0)
    ap.add_argument("--lora-folds", type=str, default="0,1")
    ap.add_argument("--lora-gen-protocols", type=str, default=DEFAULT_LORA_GEN_PROTOCOLS)
    ap.add_argument("--lora-epochs", type=int, default=3)
    ap.add_argument("--lora-gen-epochs", type=int, default=2)
    ap.add_argument("--lora-micro-batch-size", type=int, default=64)
    ap.add_argument("--lora-effective-batch-size", type=int, default=256)
    ap.add_argument("--lora-eval-batch-size", type=int, default=128)
    ap.add_argument("--lora-ckpt-every-n", type=int, default=0, help="Gradient checkpointing interval for L12..33 (0=off for >=40GB GPUs; 2 for 24GB GPUs).")
    ap.add_argument("--lora-lr", type=float, default=1.2e-4)
    ap.add_argument("--lora-wd", type=float, default=0.05)
    ap.add_argument("--lora-early-lr-mult", type=float, default=0.50)
    ap.add_argument("--lora-head-lr", type=float, default=2.5e-5)
    ap.add_argument("--lora-head-wd", type=float, default=0.03)
    ap.add_argument("--lora-attn-dropout", type=float, default=0.10)
    ap.add_argument("--lora-wise-alphas", type=str, default="0.35,0.50,0.65,0.80")
    ap.add_argument("--lora-start-layer", type=int, default=0, help="1-indexed start layer for LoRA (0=backbone default L12..33; 1=all layers L1..33).")
    ap.add_argument("--lora-early-cutoff", type=int, default=0, help="1-indexed early-LR cutoff layer (0=backbone default).")

    # Internal worker arg
    ap.add_argument("--worker-jobs-json", type=str, default="")
    return ap


def run_sweep(args: argparse.Namespace, esm_loader_fn: Any = None) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    devices = resolve_devices(args.devices)

    prepare_views = args.phase in ("all", "heads", "lora", "lora_worker")
    ds = load_v4_dataset(
        split_dir=Path(args.v4_split_dir),
        prepare_views=prepare_views,
        crop_jitter_prob=float(args.crop_jitter_prob),
        seed=int(args.seed),
        verify_provenance=True,
    )
    if not args.skip_split_gate and args.phase != "lora_worker":
        run_pre_gpu_split_gate(
            split_dir=Path(args.v4_split_dir),
            ds=ds,
            require_recorded_provenance=True,
            oob_shards_count=int(args.oob_shards),
            run_adversarial=False,
            quiet=False,
        )

    if args.phase == "lora_worker":
        jobs = json.loads(Path(args.worker_jobs_json).read_text(encoding="utf-8"))
        run_lora_claim_queue_worker(ds, jobs, args, device=devices[0], out_dir=out_dir, esm_loader_fn=esm_loader_fn)
        return

    if args.phase in ("all", "heads"):
        run_phase_heads(ds, args, devices=devices, out_dir=out_dir, esm_loader_fn=esm_loader_fn)
    if args.phase in ("all", "lora"):
        run_phase_lora(ds, args, devices=devices, out_dir=out_dir, esm_loader_fn=esm_loader_fn)
    if args.phase in ("all", "heads", "lora", "aggregate"):
        run_phase_aggregate(ds, args, out_dir=out_dir)


def main() -> None:
    args = build_arg_parser().parse_args()
    run_sweep(args)


if __name__ == "__main__":
    main()
