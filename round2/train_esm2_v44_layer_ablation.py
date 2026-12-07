#!/usr/bin/env python3
"""Clean v4.4-native ESM-2 650M Depth Search (8 Layers, 32 PCs/layer) & Calculated-Stats Ablation.

Answers two core architectural questions on `round2/v4_split/` (`version=v4.4`) with zero legacy
v3 constants and strict fail-closed provenance (`pre_gpu_split_gate` + `split_sha256`):

  1. **Greedy Depth Selection (1 -> 2 -> 3 layers, 32 PCs/layer, pure `raw_pcs`):**
     Screens 8 candidate layers spanning ESM-2 650M depth (`L6, L12, L18, L24, L27, L30, L32, L33`)
     using the actual `d_model=128` `V27CleanPerTokenDetector` head (never a pooled-probe proxy!).
     Selection at each greedy step uses strictly leak-free **Fold-0 OOB `oob_cb_pauc2`** (2 seeds).
     Resolves the `L24 -> L33` transition densely (`L24, L27, L30, L32, L33`) to directly test
     whether pre-MLM-collapse layers (`L27/L30/L32`) outperform `L33`.

  2. **Calculated-Stats Ladder (on winning 1L, 2L, 3L + `L12+L24+L33` anchor + `lm_head_only`):**
     Evaluates 3-seed ensembles on Folds `0, 1` plus Fold-0 4-arch LOAO (`PoET-2, EvoDiff,
     Dayhoff, ProtMamba`) across the nested feature hierarchy:
       - `raw_pcs` : `32 * |S|` standardized layer PCs only (0 cosines, 0 deltas, 0 logits, 0 norms)
       - `geom`    : `raw_pcs` + per-layer adjacent-residue `delta(l)` + pairwise `cos(a, b)`
       - `lm_head` : `geom` + `lp20/5` + `act_lp/3` + `ent_lp/2.5` (equiv. v2.7 `none`)
       - `logit2`  : `lm_head` + `margin_lp/3` + `rank_mass` (equiv. our current `188d` default)
       - `all6`    : `logit2` + per-layer unsigned `norm(l)` + off-PCA `off(l)` (re-tests the 4 dropped norms)
       - `lm_head_only` : `24d` logits + logit scalars only (0 hidden layers)

Memory-efficient design:
  - Single 2-pass ESM-2 extraction caches all 8 layers in ~94 GB host RAM (`k_basis=72`, fp16)
    with exact AA-centered pairwise dot products (`dot_c_ref`) and step norms (`step_ref_sq`).
  - Per-fold materialization writes `(N_u, L_max, D_tot)` (`~44 GB` fp16) directly into a
    pre-allocated GPU VRAM tensor in 2048-view chunks — zero redundant 44 GB CPU copy, keeping
    host RAM < 100 GB while running every `d=128` head fit with zero PCIe overhead.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import math
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROUND2_DIR = Path(__file__).resolve().parent
V4_DIR_DEFAULT = ROUND2_DIR / "v4_split"
for _p in (str(ROUND2_DIR), str(V4_DIR_DEFAULT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import detector_head_v2_7 as hd27
import train_esm2_v44_sweep as sw
import train_lora_detector_v2_7 as v27
import train_pertoken_detector as base
from pre_gpu_split_gate import run_pre_gpu_split_gate
from train_lora_detector_v2_3 import _cast_esm_backbone_cuda, patch_esm2_sdpa
from v4_split_loader import V4Dataset, V4Split, build_v4_split, load_v4_dataset


DEFAULT_LAYERS = "6,12,18,24,27,30,32,33"
DEFAULT_LOAO_PROTOCOLS = "loao_PoET-2,loao_EvoDiff,loao_Dayhoff,loao_ProtMamba"
STATS_MODES: Tuple[str, ...] = ("raw_pcs", "geom", "lm_head", "logit2", "all6")


def format_layer_key(layers: Sequence[int]) -> str:
    if not layers:
        return "L0"
    return "+".join(f"L{int(l)}" for l in sorted(int(x) for x in layers))


def make_config_id(layers: Sequence[int], stats_mode: str) -> str:
    if stats_mode == "lm_head_only":
        return "lm_head_only"
    return f"{format_layer_key(layers)}__{stats_mode}"


# =============================================================================
# 1. Generalized Multi-Layer ESM-2 Compression Cache & Exact Fold Materializer
# =============================================================================

@dataclass
class MultiLayerTokenCache:
    """Compact multi-layer ESM-2 token cache for arbitrary layer subsets `layers`.

    Stores per-layer orthonormal bases `B_by_layer[l]` (spanning `mu_ref[l]` + top singular
    vectors of AA-centered `bg_nat` tokens), projected coefficients `coef_by_layer[l]` (fp16),
    exact orthogonal residual squared norms `res_sq_by_layer[l]`, exact AA-centered step squared
    norms `step_ref_sq_by_layer[l]`, exact AA-centered cross-layer pairwise dot products
    `dot_c_ref[(la, lb)]` for all `la < lb`, plus `lm_head` `lp20_cpu`, `aa_cpu`, `mask_cpu`,
    and per-natural `bg_nat` sums/samples for exact fold-local AA-centering and PCA fitting.
    """

    layers: Tuple[int, ...]
    pairs: Tuple[Tuple[int, int], ...]
    d_emb: int
    l_max: int
    n_naturals: int
    k_eff_by_layer: Dict[int, int]
    B_by_layer: Dict[int, torch.Tensor]             # (d_emb, k_eff) float32
    mu_ref_by_layer: Dict[int, torch.Tensor]        # (20, d_emb) float32
    nat_aa_sum_by_layer: Dict[int, torch.Tensor]    # (n_nat, 20, d_emb) float32
    nat_aa_cnt: torch.Tensor                        # (n_nat, 20) float32
    nat_tok_sample_by_layer: Dict[int, torch.Tensor]  # (n_nat, S, d_emb) float16
    nat_tok_sample_aa: torch.Tensor                 # (n_nat, S) int16
    coef_by_layer: Dict[int, torch.Tensor]          # (N_tot, l_max, k_eff) float16
    res_sq_by_layer: Dict[int, torch.Tensor]        # (N_tot, l_max) float32
    step_ref_sq_by_layer: Dict[int, torch.Tensor]   # (N_tot, l_max) float32
    dot_c_ref: Dict[Tuple[int, int], torch.Tensor]  # (N_tot, l_max) float32
    lp20_cpu: torch.Tensor                          # (N_tot, l_max, 20) float16
    aa_cpu: torch.Tensor                            # (N_tot, l_max) uint8
    mask_cpu: torch.Tensor                          # (N_tot, l_max) bool
    split_version: str
    split_sha256: str


@dataclass
class MaterializedLayout:
    """Exact column map of the unified per-fold GPU/CPU feature tensor."""

    layers: Tuple[int, ...]
    pairs: Tuple[Tuple[int, int], ...]
    n_pcs: int
    total_dim: int
    pcs_slices: Dict[int, List[int]]
    delta_idx: Dict[int, int]
    cos_idx: Dict[Tuple[int, int], int]
    lp20_cols: List[int]
    act_lp_idx: int
    ent_lp_idx: int
    margin_lp_idx: int
    rank_mass_idx: int
    norm_idx: Dict[int, int]
    off_idx: Dict[int, int]

    def col_indices_for(self, subset_layers: Sequence[int], stats_mode: str) -> List[int]:
        if stats_mode == "lm_head_only":
            return (
                list(self.lp20_cols)
                + [self.act_lp_idx, self.ent_lp_idx, self.margin_lp_idx, self.rank_mass_idx]
            )
        if stats_mode not in STATS_MODES:
            raise ValueError(f"Unknown stats_mode {stats_mode!r}; expected one of {STATS_MODES} or 'lm_head_only'")
        sel = sorted(int(l) for l in subset_layers)
        if not sel:
            raise ValueError(f"subset_layers cannot be empty for stats_mode={stats_mode!r}")
        for l in sel:
            if l not in self.pcs_slices:
                raise ValueError(f"Layer L{l} not in materialized layers {self.layers}")

        cols: List[int] = []
        # 1. Layer PCs (`raw_pcs`)
        for l in sel:
            cols.extend(self.pcs_slices[l])
        if stats_mode == "raw_pcs":
            return cols

        # 2. Geometric stats (`geom`): per-layer adjacent-residue step + within-subset cross-layer cosines
        for l in sel:
            cols.append(self.delta_idx[l])
        for i in range(len(sel)):
            for j in range(i + 1, len(sel)):
                cols.append(self.cos_idx[(sel[i], sel[j])])
        if stats_mode == "geom":
            return cols

        # 3. lm_head basic logits (`lm_head`): lp20/5 + act_lp/3 + ent_lp/2.5
        cols.extend(self.lp20_cols)
        cols.extend([self.act_lp_idx, self.ent_lp_idx])
        if stats_mode == "lm_head":
            return cols

        # 4. Scale-invariant probability-rank scalars (`logit2`): + margin_lp/3 + rank_mass
        cols.extend([self.margin_lp_idx, self.rank_mass_idx])
        if stats_mode == "logit2":
            return cols

        # 5. Dropped unsigned hidden norms (`all6`): + norm(l) + off(l) per selected layer
        for l in sel:
            cols.append(self.norm_idx[l])
            cols.append(self.off_idx[l])
        return cols


def build_materialized_layout(layers: Sequence[int], n_pcs: int) -> MaterializedLayout:
    sl = tuple(sorted(int(l) for l in layers))
    pairs = tuple((sl[i], sl[j]) for i in range(len(sl)) for j in range(i + 1, len(sl)))
    cur = 0
    pcs_slices: Dict[int, List[int]] = {}
    for l in sl:
        pcs_slices[l] = list(range(cur, cur + n_pcs))
        cur += n_pcs
    delta_idx: Dict[int, int] = {}
    for l in sl:
        delta_idx[l] = cur
        cur += 1
    cos_idx: Dict[Tuple[int, int], int] = {}
    for p in pairs:
        cos_idx[p] = cur
        cur += 1
    lp20_cols = list(range(cur, cur + 20))
    cur += 20
    act_lp_idx = cur; cur += 1
    ent_lp_idx = cur; cur += 1
    margin_lp_idx = cur; cur += 1
    rank_mass_idx = cur; cur += 1
    norm_idx: Dict[int, int] = {}
    for l in sl:
        norm_idx[l] = cur
        cur += 1
    off_idx: Dict[int, int] = {}
    for l in sl:
        off_idx[l] = cur
        cur += 1
    return MaterializedLayout(
        layers=sl,
        pairs=pairs,
        n_pcs=int(n_pcs),
        total_dim=cur,
        pcs_slices=pcs_slices,
        delta_idx=delta_idx,
        cos_idx=cos_idx,
        lp20_cols=lp20_cols,
        act_lp_idx=act_lp_idx,
        ent_lp_idx=ent_lp_idx,
        margin_lp_idx=margin_lp_idx,
        rank_mass_idx=rank_mass_idx,
        norm_idx=norm_idx,
        off_idx=off_idx,
    )


def _default_load_esm2_multilayer(device: str, layers: Sequence[int]) -> Tuple[Any, Any, List[int], int]:
    import esm  # type: ignore

    dev_t = torch.device(device)
    if dev_t.type == "cuda":
        torch.cuda.set_device(dev_t)
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model.requires_grad_(False)
    model = _cast_esm_backbone_cuda(patch_esm2_sdpa(model), device)
    model.eval()
    bc = alphabet.get_batch_converter()
    aa_tok_ids = [alphabet.get_idx(aa) for aa in base.CANONICAL_AA_STR]
    d_emb = int(model.embed_dim)
    max_l = int(model.num_layers)
    for l in layers:
        if not (1 <= int(l) <= max_l):
            raise ValueError(f"Requested layer {l} outside [1, {max_l}]")
    return model, bc, aa_tok_ids, d_emb


def extract_esm2_multilayer_cache(
    ds: V4Dataset,
    layers: Sequence[int],
    devices: Sequence[str],
    batch_size: int = 128,
    k_basis: int = 72,
    samples_per_nat: int = 20,
    basis_exclude_folds: Sequence[int] = (0, 1),
    seed: int = 42,
    esm_loader_fn: Optional[Callable[[str, Sequence[int]], Tuple[Any, Any, List[int], int]]] = None,
) -> MultiLayerTokenCache:
    """Two-pass extraction of arbitrary ESM-2 layers + `lm_head` `lp20` across 1+ CUDA devices.

    Unsupervised compression bases `B_by_layer[l]` and reference means `mu_ref_by_layer[l]` are fit
    exclusively on `bg_nat` proteins from folds NOT in `basis_exclude_folds` (default: folds 2,3,4),
    guaranteeing zero overlap with Fold 0/1 test or OOB splits.
    """
    t0 = time.time()
    sl = tuple(sorted(int(l) for l in layers))
    pairs = tuple((sl[i], sl[j]) for i in range(len(sl)) for j in range(i + 1, len(sl)))
    devs = list(devices) if devices else ["cpu"]
    loader = esm_loader_fn or _default_load_esm2_multilayer
    models_per_worker = [loader(d, sl) for d in devs]
    d_emb = int(models_per_worker[0][3])
    l_max = int(base.L_MAX_TRIM)

    view_specs = ds.view_specs
    N_tot = len(view_specs)
    n_naturals = int(sum(1 for r in ds.roles if r == "bg_nat"))
    assert n_naturals > 0 and all(ds.roles[i] == "bg_nat" for i in range(n_naturals)), (
        "bg_nat must occupy contiguous prefix 0..n_nat-1"
    )

    print(
        f"[ESM-2 MultiLayer] Pass 1/2: {n_naturals:,} bg_nat stats across layers={list(sl)} "
        f"(d={d_emb}, k_basis={k_basis}) on {devs}...",
        flush=True,
    )
    nat_aa_sum: Dict[int, torch.Tensor] = {l: torch.zeros((n_naturals, 20, d_emb), dtype=torch.float32) for l in sl}
    nat_aa_cnt = torch.zeros((n_naturals, 20), dtype=torch.float32)
    nat_tok_sample: Dict[int, torch.Tensor] = {
        l: torch.zeros((n_naturals, samples_per_nat, d_emb), dtype=torch.float16) for l in sl
    }
    nat_tok_sample_aa = torch.full((n_naturals, samples_per_nat), -1, dtype=torch.int16)

    nat_order = np.argsort([len(view_specs[i][0]) for i in range(n_naturals)])[::-1]
    nat_shards = [nat_order[w :: len(devs)] for w in range(len(devs))]

    def _pass1_worker(w_idx: int, dev_s: str, idxs: np.ndarray) -> None:
        dev_t = torch.device(dev_s)
        if dev_t.type == "cuda":
            torch.cuda.set_device(dev_t)
        amp_on = bool(dev_t.type == "cuda" and torch.cuda.is_bf16_supported())
        m_esm, bc, _aa_tok_ids, _d = models_per_worker[w_idx]
        rlayers = list(sl)
        with torch.no_grad():
            for b_st in range(0, len(idxs), batch_size):
                b_idx = idxs[b_st : b_st + batch_size]
                b_prep = [view_specs[int(i)] for i in b_idx]
                _, _, b_toks = bc([(f"n_{k}", sp[0]) for k, sp in enumerate(b_prep)])
                b_toks = b_toks.to(dev_s, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
                    out = m_esm(b_toks, repr_layers=rlayers, return_contacts=False)
                reps = {l: out["representations"][l].float() for l in sl}
                for k, seq_idx_raw in enumerate(b_idx):
                    si = int(seq_idx_raw)
                    _s_esm, s_int, tok_off = view_specs[si]
                    L_i = min(len(s_int), l_max)
                    if L_i == 0:
                        continue
                    aa_np = np.fromiter((base.AA_TO_ID[ch] for ch in s_int[:L_i]), dtype=np.int64, count=L_i)
                    aa_t = torch.from_numpy(aa_np).to(dev_s)
                    cnt = torch.zeros(20, device=dev_s, dtype=torch.float32)
                    cnt.index_add_(0, aa_t, torch.ones_like(aa_t, dtype=torch.float32))
                    nat_aa_cnt[si] = cnt.cpu()

                    rng_seq = np.random.RandomState(seed + si)
                    take = min(samples_per_nat, L_i)
                    pick = rng_seq.choice(L_i, size=take, replace=False) if L_i > take else np.arange(L_i)
                    pick_t = torch.from_numpy(pick).to(dev_s, dtype=torch.long)
                    nat_tok_sample_aa[si, :take] = aa_t[pick_t].to(torch.int16).cpu()

                    for l in sl:
                        tl = reps[l][k, tok_off : tok_off + L_i]
                        s_l = torch.zeros((20, d_emb), device=dev_s, dtype=torch.float32)
                        s_l.index_add_(0, aa_t, tl)
                        nat_aa_sum[l][si] = s_l.cpu()
                        nat_tok_sample[l][si, :take] = tl[pick_t].half().cpu()

    if len(devs) == 1:
        _pass1_worker(0, devs[0], nat_shards[0])
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(devs)) as ex:
            for ft in [ex.submit(_pass1_worker, w, devs[w], nat_shards[w]) for w in range(len(devs))]:
                ft.result()

    # Build leak-free orthonormal basis B_l and reference AA mean mu_ref_l per layer
    dev0 = devs[0]
    excl_set = {int(f) for f in basis_exclude_folds}
    cand_idxs = np.array(
        [
            i
            for i in range(n_naturals)
            if int(ds.nat_strata_ids[i]) == 0 and int(ds.folds[i]) not in excl_set
        ],
        dtype=np.int64,
    )
    if len(cand_idxs) < 50:
        cand_idxs = np.array([i for i in range(n_naturals) if int(ds.folds[i]) not in excl_set], dtype=np.int64)
    if len(cand_idxs) < 20:
        cand_idxs = np.arange(n_naturals, dtype=np.int64)
    rng_b = np.random.RandomState(seed)
    pick_b = rng_b.choice(cand_idxs, size=min(1200, len(cand_idxs)), replace=False)
    basis_indices = sorted(int(x) for x in pick_b)
    b_idx_t = torch.tensor(basis_indices, dtype=torch.long)
    cnt_b = nat_aa_cnt[b_idx_t].sum(dim=0).clamp(min=1.0).unsqueeze(1)  # (20, 1)

    B_by_layer: Dict[int, torch.Tensor] = {}
    mu_ref_by_layer: Dict[int, torch.Tensor] = {}
    k_eff_by_layer: Dict[int, int] = {}

    for l in sl:
        mu_l_b = (nat_aa_sum[l][b_idx_t].sum(dim=0) / cnt_b).to(dev0)  # (20, d_emb)
        mu_ref_by_layer[l] = mu_l_b.cpu()
        pts: List[torch.Tensor] = []
        for gi in basis_indices:
            aa_row = nat_tok_sample_aa[gi]
            n_v = int((aa_row >= 0).sum().item())
            if n_v > 0:
                take_b = min(8, n_v)
                toks_g = nat_tok_sample[l][gi, :take_b].float().to(dev0)
                aa_g = aa_row[:take_b].long().to(dev0)
                pts.append(toks_g - mu_l_b[aa_g])
        mat_c = torch.cat(pts, dim=0)  # AA-centered natural tokens!
        _, _, Vt_l = torch.linalg.svd(mat_c - mat_c.mean(dim=0, keepdim=True), full_matrices=False)
        k_svd = max(16, int(k_basis) - 20)
        # Span includes all 20 AA means + top AA-centered natural singular vectors!
        cand_dirs = torch.cat([mu_l_b, Vt_l[:k_svd]], dim=0).T.contiguous()
        Q_l, _ = torch.linalg.qr(cand_dirs, mode="reduced")
        k_eff = min(int(k_basis), int(Q_l.size(1)))
        B_by_layer[l] = Q_l[:, :k_eff].contiguous().cpu()
        k_eff_by_layer[l] = k_eff
        del pts, mat_c, Vt_l, cand_dirs, Q_l

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f"[ESM-2 MultiLayer] Pass 2/2: Streaming {N_tot:,} views across {len(sl)} layers "
        f"(k_eff={sorted(set(k_eff_by_layer.values()))}, pairs={len(pairs)}) on {devs}...",
        flush=True,
    )
    coef_by_layer = {l: torch.zeros((N_tot, l_max, k_eff_by_layer[l]), dtype=torch.float16) for l in sl}
    res_sq_by_layer = {l: torch.zeros((N_tot, l_max), dtype=torch.float32) for l in sl}
    step_ref_sq_by_layer = {l: torch.zeros((N_tot, l_max), dtype=torch.float32) for l in sl}
    dot_c_ref = {p: torch.zeros((N_tot, l_max), dtype=torch.float32) for p in pairs}
    lp20_cpu = torch.zeros((N_tot, l_max, 20), dtype=torch.float16)
    aa_cpu = torch.zeros((N_tot, l_max), dtype=torch.uint8)
    mask_cpu = torch.zeros((N_tot, l_max), dtype=torch.bool)

    all_order = np.argsort([len(view_specs[i][0]) for i in range(N_tot)])[::-1]
    all_shards = [all_order[w :: len(devs)] for w in range(len(devs))]
    progress_cnt = [0]
    progress_lock = threading.Lock()

    def _pass2_worker(w_idx: int, dev_s: str, idxs: np.ndarray) -> None:
        dev_t = torch.device(dev_s)
        if dev_t.type == "cuda":
            torch.cuda.set_device(dev_t)
        amp_on = bool(dev_t.type == "cuda" and torch.cuda.is_bf16_supported())
        m_esm, bc, aa_tok_ids, _d = models_per_worker[w_idx]
        rlayers = list(sl)
        B_d = {l: B_by_layer[l].to(dev_s) for l in sl}
        mu_d = {l: mu_ref_by_layer[l].to(dev_s) for l in sl}
        with torch.no_grad():
            for b_st in range(0, len(idxs), batch_size):
                b_idx = idxs[b_st : b_st + batch_size]
                b_prep = [view_specs[int(i)] for i in b_idx]
                _, _, b_toks = bc([(f"s_{k}", sp[0]) for k, sp in enumerate(b_prep)])
                b_toks = b_toks.to(dev_s, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
                    out = m_esm(b_toks, repr_layers=rlayers, return_contacts=False)
                reps = {l: out["representations"][l].float() for l in sl}
                lp20_all = F.log_softmax(out["logits"][:, :, aa_tok_ids].float(), dim=-1)

                for k, seq_idx_raw in enumerate(b_idx):
                    si = int(seq_idx_raw)
                    _s_esm, s_int, tok_off = view_specs[si]
                    L_i = min(len(s_int), l_max)
                    if L_i == 0:
                        continue
                    aa_np = np.fromiter((base.AA_TO_ID[ch] for ch in s_int[:L_i]), dtype=np.uint8, count=L_i)
                    aa_t = torch.from_numpy(aa_np).to(dev_s, dtype=torch.long)

                    c_ref: Dict[int, torch.Tensor] = {}
                    for l in sl:
                        tl = reps[l][k, tok_off : tok_off + L_i]
                        cl_ref = tl - mu_d[l][aa_t]
                        c_ref[l] = cl_ref

                        cf = tl @ B_d[l]
                        r_o = tl - cf @ B_d[l].T
                        coef_by_layer[l][si, :L_i] = cf.half().cpu()
                        res_sq_by_layer[l][si, :L_i] = torch.sum(r_o ** 2, dim=-1).cpu()

                        st_sq = torch.zeros(L_i, device=dev_s, dtype=torch.float32)
                        if L_i > 1:
                            st_sq[1:] = torch.sum((cl_ref[1:] - cl_ref[:-1]) ** 2, dim=-1)
                            st_sq[0] = st_sq[1]
                        step_ref_sq_by_layer[l][si, :L_i] = st_sq.cpu()

                    for la, lb in pairs:
                        dot_c_ref[(la, lb)][si, :L_i] = torch.sum(c_ref[la] * c_ref[lb], dim=-1).cpu()

                    lp20_cpu[si, :L_i] = lp20_all[k, tok_off : tok_off + L_i].half().cpu()
                    aa_cpu[si, :L_i] = torch.from_numpy(aa_np)
                    mask_cpu[si, :L_i] = True

                with progress_lock:
                    prev_done = progress_cnt[0]
                    progress_cnt[0] += len(b_idx)
                    if (progress_cnt[0] // 25000) > (prev_done // 25000) or progress_cnt[0] == N_tot:
                        print(
                            f"[ESM-2 MultiLayer]   streamed {progress_cnt[0]:,}/{N_tot:,} views ({time.time() - t0:.1f}s)",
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

    print(f"[ESM-2 MultiLayer] Complete in {time.time() - t0:.1f}s ({N_tot:,} views, {len(sl)} layers).", flush=True)
    return MultiLayerTokenCache(
        layers=sl,
        pairs=pairs,
        d_emb=d_emb,
        l_max=l_max,
        n_naturals=n_naturals,
        k_eff_by_layer=k_eff_by_layer,
        B_by_layer=B_by_layer,
        mu_ref_by_layer=mu_ref_by_layer,
        nat_aa_sum_by_layer=nat_aa_sum,
        nat_aa_cnt=nat_aa_cnt,
        nat_tok_sample_by_layer=nat_tok_sample,
        nat_tok_sample_aa=nat_tok_sample_aa,
        coef_by_layer=coef_by_layer,
        res_sq_by_layer=res_sq_by_layer,
        step_ref_sq_by_layer=step_ref_sq_by_layer,
        dot_c_ref=dot_c_ref,
        lp20_cpu=lp20_cpu,
        aa_cpu=aa_cpu,
        mask_cpu=mask_cpu,
        split_version=ds.split_version,
        split_sha256=ds.split_sha256,
    )


@torch.no_grad()
def materialize_fold_multilayer_tensor(
    cache: MultiLayerTokenCache,
    nat_train_indices: np.ndarray,
    target_indices: np.ndarray,
    n_pcs: int = 32,
    device: str = "cuda:0",
    chunk_size: int = 2048,
    return_preproc: bool = False,
) -> Any:
    """Fit leak-free fold-local AA-centering, per-layer PCA (`n_pcs` PCs), and per-AA feature
    centering strictly on `nat_train_indices`, then materialize ALL `D_tot` columns for
    `target_indices` directly onto `device` VRAM (falling back to CPU only if VRAM is tight).
    """
    t0 = time.time()
    dev_t = torch.device(device)
    if dev_t.type == "cuda":
        torch.cuda.set_device(dev_t)
    sl = cache.layers
    pairs = cache.pairs
    layout = build_materialized_layout(sl, n_pcs=n_pcs)
    D_tot = layout.total_dim
    eps = 1e-6

    nat_t = torch.as_tensor(nat_train_indices, dtype=torch.long)
    cnt_f = cache.nat_aa_cnt[nat_t].sum(dim=0).clamp(min=1.0).unsqueeze(1)  # (20, 1)

    # Fit fold-local AA means, PCA (M_l, W_l_scaled, SD_l), and RMS scale per layer strictly on nat_train!
    mu_fold_d: Dict[int, torch.Tensor] = {}
    mu_in_B_d: Dict[int, torch.Tensor] = {}
    dmu_in_B_d: Dict[int, torch.Tensor] = {}
    B_d: Dict[int, torch.Tensor] = {}
    M_in_B_d: Dict[int, torch.Tensor] = {}
    W_in_B_scaled_d: Dict[int, torch.Tensor] = {}
    SD_d: Dict[int, torch.Tensor] = {}
    rms_d: Dict[int, float] = {}
    dmu_dot_dmu: Dict[Tuple[int, int], torch.Tensor] = {}
    dmu_cross_in_B: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}

    for l in sl:
        B_l = cache.B_by_layer[l].to(dev_t)  # (d_emb, k)
        B_d[l] = B_l
        mu_f = (cache.nat_aa_sum_by_layer[l][nat_t].sum(dim=0) / cnt_f).to(dev_t)  # (20, d_emb)
        mu_r = cache.mu_ref_by_layer[l].to(dev_t)
        dmu = mu_f - mu_r  # tiny fold-vs-ref AA mean shift
        mu_fold_d[l] = mu_f
        mu_in_B_d[l] = mu_f @ B_l  # (20, k)
        dmu_in_B_d[l] = dmu @ B_l  # (20, k)

        # Gather AA-centered sampled natural tokens from nat_train ONLY
        aa_s = cache.nat_tok_sample_aa[nat_t]  # (n_nat_tr, S)
        valid_s = aa_s >= 0
        tok_s = cache.nat_tok_sample_by_layer[l][nat_t][valid_s].float().to(dev_t)
        aa_flat = aa_s[valid_s].long().to(dev_t)
        c_s = tok_s - mu_f[aa_flat]  # exact AA-centered natural vectors in R^{d_emb}
        rms_l = float(torch.sqrt(torch.mean(torch.sum(c_s ** 2, dim=-1)) + eps).item())
        rms_d[l] = max(1.0, rms_l)

        # Project into B_l to ensure exact consistency with compressed stream coefficients
        c_s_B = c_s @ B_l  # (M_tok, k)
        M_B = c_s_B.mean(dim=0)  # (k,)
        c_s_Bm = c_s_B - M_B
        cov = (c_s_Bm.T @ c_s_Bm) / max(1.0, float(c_s_Bm.size(0) - 1))
        evals, evecs = torch.linalg.eigh(cov)
        order = torch.argsort(evals, descending=True)[:n_pcs]
        W_B = evecs[:, order]  # (k, n_pcs)
        sd_l = torch.sqrt(evals[order].clamp(min=1e-4))  # (n_pcs,)
        M_in_B_d[l] = M_B
        W_in_B_scaled_d[l] = W_B / sd_l.unsqueeze(0)
        SD_d[l] = sd_l
        del tok_s, aa_flat, c_s, c_s_B, c_s_Bm, cov, evals, evecs

    for la, lb in pairs:
        dmu_a = mu_fold_d[la] - cache.mu_ref_by_layer[la].to(dev_t)
        dmu_b = mu_fold_d[lb] - cache.mu_ref_by_layer[lb].to(dev_t)
        dmu_dot_dmu[(la, lb)] = torch.sum(dmu_a * dmu_b, dim=-1)  # (20,)
        dmu_cross_in_B[(la, lb)] = (dmu_b @ B_d[la], dmu_a @ B_d[lb])  # ((20, k_a), (20, k_b))

    def _compute_raw_chunk(idx_np: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        idx_t = torch.as_tensor(idx_np, dtype=torch.long)
        aa = cache.aa_cpu[idx_t].to(dev_t, dtype=torch.long)
        m = cache.mask_cpu[idx_t].to(dev_t)
        B_sz, L = aa.shape

        c_B_map: Dict[int, torch.Tensor] = {}
        c_ref_B_map: Dict[int, torch.Tensor] = {}
        n_raw_map: Dict[int, torch.Tensor] = {}
        proj_map: Dict[int, torch.Tensor] = {}
        delta_map: Dict[int, torch.Tensor] = {}
        norm_map: Dict[int, torch.Tensor] = {}
        off_map: Dict[int, torch.Tensor] = {}

        for l in sl:
            cf = cache.coef_by_layer[l][idx_t].to(dev_t, dtype=torch.float32)  # (B, L, k)
            r_sq = cache.res_sq_by_layer[l][idx_t].to(dev_t, dtype=torch.float32)  # (B, L)
            c_B = cf - mu_in_B_d[l][aa]  # exact AA-centered in B_l
            c_ref_B = c_B + dmu_in_B_d[l][aa]
            c_B_map[l] = c_B
            c_ref_B_map[l] = c_ref_B

            c_Bm = c_B - M_in_B_d[l]
            proj = c_Bm @ W_in_B_scaled_d[l]  # (B, L, n_pcs)
            proj_map[l] = proj

            tot_sq = (torch.sum(c_B ** 2, dim=-1) + r_sq).clamp(min=0.0)
            n_raw = torch.sqrt(tot_sq + eps)
            n_raw_map[l] = n_raw
            norm_map[l] = (n_raw / rms_d[l]).unsqueeze(-1)

            # Exact off-PCA residual norm: ||c - M||^2 - ||proj_unscaled||^2
            tot_m_sq = (torch.sum(c_Bm ** 2, dim=-1) + r_sq).clamp(min=0.0)
            proj_unscaled_sq = torch.sum((proj * SD_d[l]) ** 2, dim=-1)
            off_l = torch.sqrt((tot_m_sq - proj_unscaled_sq).clamp(min=0.0) + eps) / rms_d[l]
            off_map[l] = off_l.unsqueeze(-1)

            st_sq = cache.step_ref_sq_by_layer[l][idx_t].to(dev_t, dtype=torch.float32).clamp(min=0.0)
            # First-order exact correction for tiny dmu shift between ref and fold
            if L > 1:
                valid_pair = (m[:, 1:] & m[:, :-1]).float()
                st_clean = (torch.sqrt(st_sq[:, 1:] + eps) / rms_d[l]) * valid_pair
                delta_l = torch.cat([st_clean[:, :1], st_clean], dim=1).unsqueeze(-1)
            else:
                delta_l = torch.zeros((B_sz, L, 1), device=dev_t, dtype=torch.float32)
            delta_map[l] = delta_l

        cos_list: List[torch.Tensor] = []
        for la, lb in pairs:
            d_ref = cache.dot_c_ref[(la, lb)][idx_t].to(dev_t, dtype=torch.float32)
            dmub_Ba, dmua_Bb = dmu_cross_in_B[(la, lb)]
            dot_ab = (
                d_ref
                - torch.sum(c_ref_B_map[la] * dmub_Ba[aa], dim=-1)
                - torch.sum(c_ref_B_map[lb] * dmua_Bb[aa], dim=-1)
                + dmu_dot_dmu[(la, lb)][aa]
            )
            cos_ab = (dot_ab / (n_raw_map[la] * n_raw_map[lb])).clamp(-1.0, 1.0).unsqueeze(-1)
            cos_list.append(cos_ab)

        lp20 = cache.lp20_cpu[idx_t].to(dev_t, dtype=torch.float32)
        p20 = torch.exp(lp20)
        act_lp = lp20.gather(-1, aa.unsqueeze(-1))
        ent_lp = -torch.sum(p20 * lp20, dim=-1, keepdim=True)
        max_lp = lp20.max(dim=-1, keepdim=True).values
        margin_lp = act_lp - max_lp
        rank_mass = torch.sum(p20 * (lp20 > act_lp).to(dtype=lp20.dtype), dim=-1, keepdim=True)

        parts: List[torch.Tensor] = [proj_map[l] for l in sl]
        parts.extend([delta_map[l] for l in sl])
        parts.extend(cos_list)
        parts.extend([lp20 / 5.0, act_lp / 3.0, ent_lp / 2.5, margin_lp / 3.0, rank_mass])
        parts.extend([norm_map[l] for l in sl])
        parts.extend([off_map[l] for l in sl])
        f_tok = torch.cat(parts, dim=-1)
        assert f_tok.size(-1) == D_tot, f"Expected D_tot={D_tot}, got {f_tok.size(-1)}"
        return f_tok, aa, m

    # Pass A: compute fold-local per-AA feature mean strictly on nat_train_indices
    f_sum = torch.zeros((20, D_tot), device=dev_t, dtype=torch.float64)
    f_cnt = torch.zeros(20, device=dev_t, dtype=torch.float64)
    for st in range(0, len(nat_train_indices), chunk_size):
        f_b, aa_b, m_b = _compute_raw_chunk(nat_train_indices[st : st + chunk_size])
        flat_m = m_b.reshape(-1)
        f_sum.index_add_(0, aa_b.reshape(-1)[flat_m], f_b.reshape(-1, D_tot)[flat_m].double())
        f_cnt.index_add_(0, aa_b.reshape(-1)[flat_m], torch.ones_like(aa_b.reshape(-1)[flat_m], dtype=torch.float64))
    mu_f_tok = (f_sum / f_cnt.clamp(min=1.0).unsqueeze(1)).float()  # (20, D_tot)

    # Pass B: allocate output tensor directly on GPU VRAM if enough free memory (zero CPU copy!)
    N_u = len(target_indices)
    need_b = int(N_u * cache.l_max * D_tot * 2 + N_u * cache.l_max)
    dst_dev = torch.device("cpu")
    if dev_t.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        free_b, tot_b = torch.cuda.mem_get_info(dev_t)
        if free_b >= need_b + (12 << 30):
            dst_dev = dev_t
            print(
                f"[Materialize] Allocating unified {D_tot}d tensor ({need_b / (1 << 30):.1f} GB fp16) "
                f"directly in {dev_t} VRAM (free={free_b / (1 << 30):.1f} / {tot_b / (1 << 30):.1f} GB)...",
                flush=True,
            )
        else:
            print(
                f"[Materialize] VRAM free={free_b / (1 << 30):.1f} GB < need+12GB ({(need_b + (12 << 30)) / (1 << 30):.1f} GB); "
                f"allocating on CPU.",
                flush=True,
            )

    tok_out = torch.zeros((N_u, cache.l_max, D_tot), dtype=torch.float16, device=dst_dev)
    mask_out = torch.zeros((N_u, cache.l_max), dtype=torch.bool, device=dst_dev)

    for st in range(0, N_u, chunk_size):
        en = min(N_u, st + chunk_size)
        f_b, aa_b, m_b = _compute_raw_chunk(target_indices[st:en])
        x_b = (f_b - mu_f_tok[aa_b]) * m_b.unsqueeze(-1).float()
        tok_out[st:en] = x_b.half().to(dst_dev, non_blocking=False)
        mask_out[st:en] = m_b.to(dst_dev, non_blocking=False)

    print(
        f"[Materialize] Done ({N_u:,} views x {D_tot}d on {dst_dev}) in {time.time() - t0:.1f}s.",
        flush=True,
    )
    if return_preproc:
        preproc: Dict[str, Any] = {
            "layers": list(sl),
            "pairs": list(pairs),
            "n_pcs": int(n_pcs),
            "d_emb": int(cache.d_emb),
            "B_by_layer": {int(l): B_d[l].detach().cpu().float() for l in sl},
            "mu_ref_by_layer": {int(l): cache.mu_ref_by_layer[l].detach().cpu().float() for l in sl},
            "mu_fold_by_layer": {int(l): mu_fold_d[l].detach().cpu().float() for l in sl},
            "M_in_B_by_layer": {int(l): M_in_B_d[l].detach().cpu().float() for l in sl},
            "W_in_B_scaled_by_layer": {int(l): W_in_B_scaled_d[l].detach().cpu().float() for l in sl},
            "SD_by_layer": {int(l): SD_d[l].detach().cpu().float() for l in sl},
            "rms_by_layer": {int(l): float(rms_d[l]) for l in sl},
            "mu_f_tok": mu_f_tok.detach().cpu().float(),
        }
        return layout, tok_out, mask_out, preproc
    return layout, tok_out, mask_out


# =============================================================================
# 2. Single-Config Trainer & Evaluator (Reusing v4.4 Head Trainer + OOB Scorer)
# =============================================================================

def train_and_eval_ablation_config(
    tok_feats: torch.Tensor,
    tok_mask: torch.Tensor,
    layout: MaterializedLayout,
    view_to_slot: Dict[int, int],
    ds: V4Dataset,
    sp: V4Split,
    eval_global: np.ndarray,
    eval_layout: Dict[str, Any],
    subset_layers: Sequence[int],
    stats_mode: str,
    n_seeds: int,
    args: argparse.Namespace,
    device: str,
    seed_base: int,
    tag: str,
    existing_seeds: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Train `n_seeds` `V27CleanPerTokenDetector` (`d_model=args.head_d_model`) heads on
    `layout.col_indices_for(subset_layers, stats_mode)`, reusing `existing_seeds` if already
    trained (e.g. expanding Fold-0 greedy 2-seed runs to 3-seed confirmation runs).
    """
    col_indices = layout.col_indices_for(subset_layers, stats_mode)
    views_tr, y_tr, w_tr, st_tr, pair_edges, pair_neg_w = sw.augment_v4_stage_a_pairs(
        sp, ds.crop_view_of, crop_weight_share=float(args.crop_jitter_prob)
    )
    tr_slots = np.array([view_to_slot[int(v)] for v in views_tr.tolist()], dtype=np.int64)
    ev_slots = np.array([view_to_slot[int(v)] for v in eval_global.tolist()], dtype=np.int64)
    on_slots = np.array([view_to_slot[int(v)] for v in sp.oob_val_nat_global.tolist()], dtype=np.int64)
    os_slots = np.array([view_to_slot[int(v)] for v in sp.oob_val_syn_global.tolist()], dtype=np.int64)

    def _oob_fn(sn: np.ndarray, ss: np.ndarray) -> Dict[str, float]:
        return v27.compute_oob_val_metrics_v27(
            sn, ss, sp.oob_val_syn_cell_ids, sp.oob_val_nat_strata, sp.oob_val_syn_is_hard
        )

    dev_s = str(tok_feats.device) if tok_feats.device.type == "cuda" else str(device)
    if dev_s.startswith("cuda"):
        torch.cuda.set_device(torch.device(dev_s))

    seed_entries: List[Dict[str, Any]] = list(existing_seeds or [])[:n_seeds]
    for s_i in range(len(seed_entries), n_seeds):
        seed_val = int(seed_base + 1009 * s_i)
        t_s = time.time()
        net, final_tau = hd27.train_v27_clean_head(
            tok_feats=tok_feats,
            tok_mask=tok_mask,
            labels=y_tr,
            train_slots=tr_slots,
            sample_weights=w_tr,
            stratum_ids=st_tr,
            col_indices=col_indices,
            d_model=int(args.head_d_model),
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
        ev_p = hd27.predict_v27_clean_head(
            net, tok_feats, tok_mask, slots=ev_slots, col_indices=col_indices, device=dev_s
        )
        on_p = hd27.predict_v27_clean_head(
            net, tok_feats, tok_mask, slots=on_slots, col_indices=col_indices, device=dev_s
        )
        os_p = hd27.predict_v27_clean_head(
            net, tok_feats, tok_mask, slots=os_slots, col_indices=col_indices, device=dev_s
        )
        m_oob = _oob_fn(on_p, os_p)
        best_ep = int(getattr(net, "best_oob_epoch_", int(args.head_epochs)))
        n_params = int(sum(p.numel() for p in net.parameters() if p.requires_grad))
        del net
        if dev_s.startswith("cuda"):
            torch.cuda.empty_cache()

        print(
            f"  [{tag} s{s_i} d_in={len(col_indices)} params={n_params:,}] best_ep={best_ep}/{args.head_epochs} "
            f"oob_cb_pauc2={m_oob['oob_cb_pauc2']:.4f} oob@1%={m_oob['oob_tpr1'] * 100:.2f}% "
            f"({time.time() - t_s:.1f}s)",
            flush=True,
        )
        seed_entries.append(
            {
                "seed": seed_val,
                "n_params": n_params,
                "best_oob_epoch": best_ep,
                "final_tau": float(final_tau),
                "oob_metrics": m_oob,
                "eval_logits": ev_p.astype(np.float32),
                "oob_nat_logits": on_p.astype(np.float32),
                "oob_syn_logits": os_p.astype(np.float32),
            }
        )

    ev_ens = np.mean([e["eval_logits"] for e in seed_entries], axis=0).astype(np.float32)
    on_ens = np.mean([e["oob_nat_logits"] for e in seed_entries], axis=0).astype(np.float32)
    os_ens = np.mean([e["oob_syn_logits"] for e in seed_entries], axis=0).astype(np.float32)
    m_ens_oob = _oob_fn(on_ens, os_ens)

    syn_ens, nat_ens, sc_ens, nc_ens = sw.unpack_eval_logits(ev_ens, eval_layout)
    ev_m_ens = sw.eval_fold_metrics_v4(
        ds=ds,
        sp=sp,
        syn_by_cell=syn_ens,
        nat_scores=nat_ens,
        syn_crop_scores=sc_ens,
        nat_crop_scores=nc_ens,
        oob_nat_scores=on_ens,
    )
    per_cell_ens = ev_m_ens.pop("per_cell", {})
    per_seed_test = []
    for e in seed_entries:
        syn_s, nat_s, sc_s, nc_s = sw.unpack_eval_logits(e["eval_logits"], eval_layout)
        ms = sw.eval_fold_metrics_v4(
            ds=ds,
            sp=sp,
            syn_by_cell=syn_s,
            nat_scores=nat_s,
            syn_crop_scores=sc_s,
            nat_crop_scores=nc_s,
            oob_nat_scores=e["oob_nat_logits"],
        )
        ms.pop("per_cell", None)
        per_seed_test.append(ms)

    oob_te_fpr = float(ev_m_ens.get("oob_calibration", {}).get("test_fpr_bal_at_oob_bal1", float("nan")))
    print(
        f"  => [{tag} ENS-{n_seeds} d_in={len(col_indices)}] "
        f"OOB pA2={m_ens_oob['oob_cb_pauc2']:.4f} | "
        f"TEST pA2(bal)={ev_m_ens['cb_pauc2_bal']:.4f} TPR@1={ev_m_ens['cb_tpr1_bal']*100:.2f}% "
        f"DarkFPR={ev_m_ens['fpr_stratum_at_bal1'].get('DarkMatter_Metagenomic', float('nan'))*100:.2f}% "
        f"OOB->TeFPR={oob_te_fpr*100:.2f}%",
        flush=True,
    )
    return {
        "split_version": ds.split_version,
        "split_sha256": ds.split_sha256,
        "oob_shards": int(args.oob_shards),
        "layers": sorted(int(l) for l in subset_layers),
        "stats_mode": str(stats_mode),
        "config_id": make_config_id(subset_layers, stats_mode),
        "d_in": int(len(col_indices)),
        "d_model": int(args.head_d_model),
        "n_params": int(seed_entries[0]["n_params"]),
        "n_seeds": int(n_seeds),
        "eval_layout": eval_layout,
        "eval_global": eval_global,
        "oob_nat_strata": sp.oob_val_nat_strata,
        "seeds": seed_entries,
        "ens_oob_metrics": m_ens_oob,
        "ens_eval_logits": ev_ens,
        "ens_oob_nat_logits": on_ens,
        "ens_test_metrics": ev_m_ens,
        "ens_per_cell": per_cell_ens,
        "per_seed_test_metrics": per_seed_test,
    }


# =============================================================================
# 3. Full Orchestration: Greedy Depth Search -> Stats Ladder -> LOAO -> Aggregate
# =============================================================================

def _verify_ablation_artifact(obj: Dict[str, Any], ds: V4Dataset, oob_shards: int, n_pcs: int, label: str) -> None:
    sw.verify_artifact_provenance(obj, ds, oob_shards, label)
    if int(obj.get("n_pcs_per_layer", n_pcs)) != int(n_pcs):
        raise RuntimeError(f"[{label}] n_pcs_per_layer mismatch: {obj.get('n_pcs_per_layer')} vs {n_pcs}")


def build_stage2_configs(
    greedy_winners: Dict[int, List[int]],
    candidate_layers: Sequence[int],
) -> Tuple[List[Tuple[List[int], str]], List[Tuple[List[int], str]]]:
    """Build deduplicated `(layers, stats_mode)` lists for Stage-2 main folds and Fold-0 LOAO."""
    layer_sets_full: List[List[int]] = []
    seen_sets = set()
    for k in sorted(greedy_winners.keys()):
        ls = sorted(int(x) for x in greedy_winners[k])
        if tuple(ls) not in seen_sets:
            seen_sets.add(tuple(ls))
            layer_sets_full.append(ls)

    # Always include our Phase-1 anchor `L12+L24+L33` if all three are in candidate_layers
    cand_set = {int(x) for x in candidate_layers}
    if {12, 24, 33}.issubset(cand_set) and (12, 24, 33) not in seen_sets:
        seen_sets.add((12, 24, 33))
        layer_sets_full.append([12, 24, 33])

    main_configs: List[Tuple[List[int], str]] = []
    seen_cfg = set()

    def _add(target: List[Tuple[List[int], str]], seen: set, ls: List[int], sm: str) -> None:
        cid = make_config_id(ls, sm)
        if cid not in seen:
            seen.add(cid)
            target.append((list(ls), sm))

    # Full 5-step stats ladder on winning 1L, 2L, 3L + L12+L24+L33 anchor
    for ls in layer_sets_full:
        for sm in STATS_MODES:
            _add(main_configs, seen_cfg, ls, sm)

    # Also include legacy 2-layer anchor L24+L33 (`raw_pcs` and `logit2`) if distinct
    if {24, 33}.issubset(cand_set):
        _add(main_configs, seen_cfg, [24, 33], "raw_pcs")
        _add(main_configs, seen_cfg, [24, 33], "logit2")

    # Pure `lm_head_only` baseline (0 hidden layers)
    _add(main_configs, seen_cfg, [], "lm_head_only")

    # Compact high-signal Pareto subset for Fold-0 4-arch LOAO (keeps total wall-clock tight)
    loao_configs: List[Tuple[List[int], str]] = []
    seen_loao = set()
    for k in sorted(greedy_winners.keys()):
        ls = sorted(int(x) for x in greedy_winners[k])
        _add(loao_configs, seen_loao, ls, "raw_pcs")
        _add(loao_configs, seen_loao, ls, "logit2")
        if k >= 2:
            _add(loao_configs, seen_loao, ls, "all6")
    if {12, 24, 33}.issubset(cand_set):
        _add(loao_configs, seen_loao, [12, 24, 33], "logit2")
        _add(loao_configs, seen_loao, [12, 24, 33], "all6")
    _add(loao_configs, seen_loao, [], "lm_head_only")

    return main_configs, loao_configs


def run_ablation(
    args: argparse.Namespace,
    esm_loader_fn: Optional[Callable[[str, Sequence[int]], Tuple[Any, Any, List[int], int]]] = None,
) -> None:
    out_dir = Path(args.out_dir)
    greedy_dir = out_dir / "greedy"
    main_dir = out_dir / "main"
    loao_dir = out_dir / "loao"
    for d in (out_dir, greedy_dir, main_dir, loao_dir):
        d.mkdir(parents=True, exist_ok=True)

    layers = sorted(sw.parse_int_list(args.layers))
    confirm_folds = sw.parse_int_list(args.confirm_folds)
    loao_protos = sw.parse_str_list(args.loao_protocols)
    n_pcs = int(args.n_pcs_per_layer)
    max_layers = min(int(args.max_layers), len(layers))
    oob_shards = int(args.oob_shards)
    devices = sw.resolve_devices(args.devices)
    dev0 = devices[0]

    prepare_views = args.phase != "aggregate"
    ds = load_v4_dataset(
        split_dir=Path(args.v4_split_dir),
        prepare_views=prepare_views,
        crop_jitter_prob=float(args.crop_jitter_prob),
        seed=int(args.seed),
        verify_provenance=True,
    )
    if not args.skip_split_gate:
        run_pre_gpu_split_gate(
            split_dir=Path(args.v4_split_dir),
            ds=ds,
            require_recorded_provenance=True,
            oob_shards_count=oob_shards,
            run_adversarial=False,
            quiet=False,
        )

    if args.phase == "aggregate":
        run_ablation_aggregate(ds, args, out_dir)
        return

    # Check if everything is already cached on disk before running extraction
    greedy_state_p = out_dir / "greedy_selection.json"
    greedy_done = False
    greedy_winners: Dict[int, List[int]] = {}
    if args.resume and greedy_state_p.is_file():
        gs = json.loads(greedy_state_p.read_text(encoding="utf-8"))
        if (
            gs.get("split_sha256") == ds.split_sha256
            and gs.get("layers") == layers
            and int(gs.get("n_pcs_per_layer", -1)) == n_pcs
            and int(gs.get("max_layers", -1)) == max_layers
        ):
            greedy_winners = {int(k): [int(x) for x in v] for k, v in gs["winners"].items()}
            greedy_done = len(greedy_winners) == max_layers

    need_extract = not greedy_done
    if greedy_done:
        m_cfgs, l_cfgs = build_stage2_configs(greedy_winners, layers)
        for fi in confirm_folds:
            for ls, sm in m_cfgs:
                p = main_dir / f"fold{fi}__{make_config_id(ls, sm)}.pt"
                if not p.is_file():
                    need_extract = True
                    break
        for proto in loao_protos:
            for ls, sm in l_cfgs:
                p = loao_dir / f"{proto}__{make_config_id(ls, sm)}.pt"
                if not p.is_file():
                    need_extract = True
                    break

    if not need_extract:
        print("[Ablation] All greedy, Stage-2 main, and LOAO artifacts already present; aggregating!", flush=True)
        run_ablation_aggregate(ds, args, out_dir)
        return

    cache = extract_esm2_multilayer_cache(
        ds=ds,
        layers=layers,
        devices=devices,
        batch_size=int(args.extract_batch_size),
        k_basis=int(args.k_basis),
        samples_per_nat=int(args.samples_per_nat),
        basis_exclude_folds=confirm_folds,
        seed=int(args.seed),
        esm_loader_fn=esm_loader_fn,
    )
    n_bg = int(cache.n_naturals)

    # Order folds with Fold 0 first (needed for greedy selection + Fold-0 main + Fold-0 LOAO)
    ordered_folds = list(confirm_folds)
    if 0 not in ordered_folds:
        ordered_folds.insert(0, 0)
    else:
        ordered_folds.remove(0)
        ordered_folds.insert(0, 0)

    greedy_cached_objs: Dict[str, Dict[str, Any]] = {}

    for fi in ordered_folds:
        sp_full = build_v4_split(ds, test_fold=fi, protocol="full", oob_shards_count=oob_shards)
        eval_global, eval_layout = sw.build_eval_view_layout(ds, sp_full, include_crops=True)
        nat_tr = sp_full.neg_canon_global[sp_full.neg_canon_global < n_bg].astype(np.int64)
        views_tr, _, _, _, _, _ = sw.augment_v4_stage_a_pairs(
            sp_full, ds.crop_view_of, crop_weight_share=float(args.crop_jitter_prob)
        )
        union_views = np.unique(
            np.concatenate([views_tr, sp_full.oob_val_nat_global, sp_full.oob_val_syn_global, eval_global])
        )
        view_to_slot = {int(v): i for i, v in enumerate(union_views.tolist())}

        print(
            f"\n=== [Fold {fi}] Materializing {len(layers)}-layer tensor ({n_pcs} PCs/layer) "
            f"on {len(union_views):,} views (nat_tr={len(nat_tr):,}) ===",
            flush=True,
        )
        layout, tok_t, mask_t = materialize_fold_multilayer_tensor(
            cache=cache,
            nat_train_indices=nat_tr,
            target_indices=union_views,
            n_pcs=n_pcs,
            device=dev0,
        )

        # ---- STAGE 1: Greedy Forward Selection on Fold 0 (OOB-selected, raw_pcs only) ----
        if fi == 0:
            selected: List[int] = []
            greedy_rounds: List[Dict[str, Any]] = []
            for step_k in range(1, max_layers + 1):
                print(
                    f"\n--- [Stage 1 Greedy Round {step_k}/{max_layers}] "
                    f"Base={selected if selected else '[]'} (raw_pcs, {args.greedy_seeds} seeds, OOB-selected) ---",
                    flush=True,
                )
                round_cands: List[Dict[str, Any]] = []
                for cand_l in layers:
                    if cand_l in selected:
                        continue
                    trial_ls = sorted(selected + [cand_l])
                    cid = make_config_id(trial_ls, "raw_pcs")
                    gp = greedy_dir / f"round{step_k}__{cid}.pt"
                    if args.resume and gp.is_file():
                        obj = torch.load(gp, map_location="cpu", weights_only=False)
                        _verify_ablation_artifact(obj, ds, oob_shards, n_pcs, str(gp))
                        print(
                            f"  [Greedy-Resume] {cid} | OOB pA2={obj['ens_oob_metrics']['oob_cb_pauc2']:.4f} "
                            f"| TEST pA2={obj['ens_test_metrics']['cb_pauc2_bal']:.4f}",
                            flush=True,
                        )
                    else:
                        obj = train_and_eval_ablation_config(
                            tok_feats=tok_t,
                            tok_mask=mask_t,
                            layout=layout,
                            view_to_slot=view_to_slot,
                            ds=ds,
                            sp=sp_full,
                            eval_global=eval_global,
                            eval_layout=eval_layout,
                            subset_layers=trial_ls,
                            stats_mode="raw_pcs",
                            n_seeds=int(args.greedy_seeds),
                            args=args,
                            device=dev0,
                            seed_base=int(args.seed) + 7000 + 37 * step_k + 13 * sum(trial_ls),
                            tag=f"G{step_k}-{cid}",
                        )
                        obj["n_pcs_per_layer"] = n_pcs
                        obj["greedy_round"] = step_k
                        sw.atomic_torch_save(obj, gp)
                    greedy_cached_objs[cid] = obj
                    round_cands.append(
                        {
                            "config_id": cid,
                            "layers": trial_ls,
                            "added_layer": cand_l,
                            "oob_cb_pauc2": float(obj["ens_oob_metrics"]["oob_cb_pauc2"]),
                            "oob_tpr1": float(obj["ens_oob_metrics"]["oob_tpr1"]),
                            "oob_score": float(obj["ens_oob_metrics"]["oob_score"]),
                            "test_cb_pauc2_bal": float(obj["ens_test_metrics"]["cb_pauc2_bal"]),
                            "test_cb_tpr1_bal": float(obj["ens_test_metrics"]["cb_tpr1_bal"]),
                        }
                    )
                # Strictly select winner by leak-free OOB cb_pauc2 (tie-break by oob_score)!
                round_cands.sort(key=lambda r: (r["oob_cb_pauc2"], r["oob_score"]), reverse=True)
                winner = round_cands[0]
                selected = list(winner["layers"])
                greedy_winners[step_k] = selected
                greedy_rounds.append({"round": step_k, "winner": winner, "candidates": round_cands})
                print(
                    f"*** [Stage 1 Round {step_k} WINNER by OOB] {winner['config_id']} "
                    f"(OOB pA2={winner['oob_cb_pauc2']:.4f}, Test pA2={winner['test_cb_pauc2_bal']:.4f}) ***",
                    flush=True,
                )

            greedy_state_p.write_text(
                json.dumps(
                    {
                        "split_version": ds.split_version,
                        "split_sha256": ds.split_sha256,
                        "oob_shards": oob_shards,
                        "layers": layers,
                        "n_pcs_per_layer": n_pcs,
                        "max_layers": max_layers,
                        "winners": {str(k): v for k, v in greedy_winners.items()},
                        "rounds": greedy_rounds,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

        # ---- STAGE 2: Calculated-Stats Ladder on Fold `fi` (if in confirm_folds) ----
        main_cfgs, loao_cfgs = build_stage2_configs(greedy_winners, layers)
        if fi in confirm_folds:
            print(
                f"\n=== [Stage 2 Main Fold {fi}] Running {len(main_cfgs)} stats-ladder configs "
                f"({args.confirm_seeds} seeds each) ===",
                flush=True,
            )
            for idx_c, (ls, sm) in enumerate(main_cfgs):
                cid = make_config_id(ls, sm)
                mp = main_dir / f"fold{fi}__{cid}.pt"
                if args.resume and mp.is_file():
                    obj = torch.load(mp, map_location="cpu", weights_only=False)
                    _verify_ablation_artifact(obj, ds, oob_shards, n_pcs, str(mp))
                    if int(obj.get("n_seeds", 0)) >= int(args.confirm_seeds):
                        print(f"  [Main-Resume] Skipping Fold {fi} {cid}", flush=True)
                        continue
                existing_s = None
                if fi == 0 and cid in greedy_cached_objs:
                    existing_s = greedy_cached_objs[cid]["seeds"]
                obj = train_and_eval_ablation_config(
                    tok_feats=tok_t,
                    tok_mask=mask_t,
                    layout=layout,
                    view_to_slot=view_to_slot,
                    ds=ds,
                    sp=sp_full,
                    eval_global=eval_global,
                    eval_layout=eval_layout,
                    subset_layers=ls,
                    stats_mode=sm,
                    n_seeds=int(args.confirm_seeds),
                    args=args,
                    device=dev0,
                    seed_base=int(args.seed) + 15000 + 1000 * fi + 53 * idx_c,
                    tag=f"F{fi}-{cid}",
                    existing_seeds=existing_s,
                )
                obj["n_pcs_per_layer"] = n_pcs
                obj["fold"] = fi
                obj["protocol"] = "full"
                # Strip bulky oob_syn_logits before saving
                for se in obj["seeds"]:
                    se.pop("oob_syn_logits", None)
                sw.atomic_torch_save(obj, mp)

        # ---- STAGE 2b: Fold-0 4-Arch LOAO on Pareto Configs (reusing Fold-0 VRAM tensor!) ----
        if fi == 0 and loao_protos:
            print(
                f"\n=== [Stage 2b Fold-0 LOAO] Running {len(loao_cfgs)} Pareto configs across "
                f"{len(loao_protos)} protocols ({args.loao_seeds} seeds each) ===",
                flush=True,
            )
            for p_idx, proto in enumerate(loao_protos):
                sp_p = build_v4_split(ds, test_fold=0, protocol=proto, oob_shards_count=oob_shards)
                nat_tr_p = sp_p.neg_canon_global[sp_p.neg_canon_global < n_bg].astype(np.int64)
                assert np.array_equal(nat_tr_p, nat_tr), (
                    f"Fold-0 protocol {proto} nat_tr diverged from Fold-0 full!"
                )
                ev_g_p, ev_lay_p = sw.build_eval_view_layout(ds, sp_p, include_crops=False)
                for idx_c, (ls, sm) in enumerate(loao_cfgs):
                    cid = make_config_id(ls, sm)
                    lp = loao_dir / f"{proto}__{cid}.pt"
                    if args.resume and lp.is_file():
                        obj = torch.load(lp, map_location="cpu", weights_only=False)
                        _verify_ablation_artifact(obj, ds, oob_shards, n_pcs, str(lp))
                        if int(obj.get("n_seeds", 0)) >= int(args.loao_seeds):
                            print(f"  [LOAO-Resume] Skipping {proto} {cid}", flush=True)
                            continue
                    obj = train_and_eval_ablation_config(
                        tok_feats=tok_t,
                        tok_mask=mask_t,
                        layout=layout,
                        view_to_slot=view_to_slot,
                        ds=ds,
                        sp=sp_p,
                        eval_global=ev_g_p,
                        eval_layout=ev_lay_p,
                        subset_layers=ls,
                        stats_mode=sm,
                        n_seeds=int(args.loao_seeds),
                        args=args,
                        device=dev0,
                        seed_base=int(args.seed) + 40000 + 211 * p_idx + 53 * idx_c,
                        tag=f"F0-{proto}-{cid}",
                    )
                    obj["n_pcs_per_layer"] = n_pcs
                    obj["fold"] = 0
                    obj["protocol"] = proto
                    for se in obj["seeds"]:
                        se.pop("oob_syn_logits", None)
                    sw.atomic_torch_save(obj, lp)

        del tok_t, mask_t
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del cache
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    run_ablation_aggregate(ds, args, out_dir)


# =============================================================================
# 4. Aggregation & Report Generation
# =============================================================================

def _homolog_mean_pauc2(per_cell: Dict[str, Dict[str, Any]]) -> float:
    vals = [float(v["pauc2_bal"]) for v in per_cell.values() if v.get("conditioning") == "homolog"]
    return float(np.mean(vals)) if vals else float("nan")


def _struct_mean_pauc2(per_cell: Dict[str, Dict[str, Any]]) -> float:
    vals = [float(v["pauc2_bal"]) for v in per_cell.values() if v.get("conditioning") == "structure"]
    return float(np.mean(vals)) if vals else float("nan")


def run_ablation_aggregate(ds: V4Dataset, args: argparse.Namespace, out_dir: Path) -> None:
    greedy_state_p = out_dir / "greedy_selection.json"
    main_dir = out_dir / "main"
    loao_dir = out_dir / "loao"
    oob_shards = int(args.oob_shards)
    n_pcs = int(args.n_pcs_per_layer)

    greedy_state = json.loads(greedy_state_p.read_text(encoding="utf-8")) if greedy_state_p.is_file() else {}

    # Load all main fold results
    by_cfg_fold: Dict[str, Dict[int, Dict[str, Any]]] = {}
    cfg_meta: Dict[str, Dict[str, Any]] = {}
    oof_rows: Dict[Tuple[int, int], Dict[str, float]] = {}
    oof_meta_map: Dict[int, int] = {}

    for p in sorted(main_dir.glob("fold*__*.pt")):
        obj = torch.load(p, map_location="cpu", weights_only=False)
        _verify_ablation_artifact(obj, ds, oob_shards, n_pcs, str(p))
        fi = int(obj["fold"])
        cid = str(obj["config_id"])
        by_cfg_fold.setdefault(cid, {})[fi] = obj
        cfg_meta[cid] = {
            "layers": obj["layers"],
            "stats_mode": obj["stats_mode"],
            "d_in": int(obj["d_in"]),
            "n_params": int(obj["n_params"]),
            "n_seeds": int(obj["n_seeds"]),
        }
        # Collect OOF canonical test logits
        ev_lay = obj["eval_layout"]
        ev_g = np.asarray(obj["eval_global"], dtype=np.int64)
        logits = np.asarray(obj["ens_eval_logits"], dtype=np.float32)
        na, nb = ev_lay["nat_slice"]
        for gi, val in zip(ev_g[na:nb].tolist(), logits[na:nb].tolist()):
            oof_rows.setdefault((fi, int(gi)), {})[cid] = float(val)
            oof_meta_map[int(gi)] = fi
        for _c, (ca, cb) in ev_lay["cell_slices"].items():
            for gi, val in zip(ev_g[ca:cb].tolist(), logits[ca:cb].tolist()):
                oof_rows.setdefault((fi, int(gi)), {})[cid] = float(val)
                oof_meta_map[int(gi)] = fi

    # Load all LOAO results
    loao_by_cfg: Dict[str, Dict[str, Dict[str, Any]]] = {}
    all_loao_protos = set()
    for p in sorted(loao_dir.glob("*__*.pt")):
        obj = torch.load(p, map_location="cpu", weights_only=False)
        _verify_ablation_artifact(obj, ds, oob_shards, n_pcs, str(p))
        proto = str(obj["protocol"])
        cid = str(obj["config_id"])
        loao_by_cfg.setdefault(cid, {})[proto] = obj
        all_loao_protos.add(proto)

    # Compute matched-fold summaries
    all_folds = sorted({fi for fdict in by_cfg_fold.values() for fi in fdict.keys()})
    matched_folds = [fi for fi in all_folds if all(fi in fdict for fdict in by_cfg_fold.values())] if by_cfg_fold else []

    main_summary: Dict[str, Dict[str, Any]] = {}
    for cid, fdict in sorted(by_cfg_fold.items()):
        folds_use = matched_folds if matched_folds else sorted(fdict.keys())
        m_fold = {fi: fdict[fi]["ens_test_metrics"] for fi in folds_use}
        agg = sw._mean_std_across_folds(m_fold, folds_use)
        agg["homolog_pauc2_bal_mean"] = float(np.mean([_homolog_mean_pauc2(fdict[fi]["ens_per_cell"]) for fi in folds_use]))
        agg["struct_pauc2_bal_mean"] = float(np.mean([_struct_mean_pauc2(fdict[fi]["ens_per_cell"]) for fi in folds_use]))
        agg["dark_fpr_mean"] = float(
            np.mean([float(fdict[fi]["ens_test_metrics"]["fpr_stratum_at_bal1"].get("DarkMatter_Metagenomic", float("nan"))) for fi in folds_use])
        )
        agg["oob_cb_pauc2_mean"] = float(np.mean([fdict[fi]["ens_oob_metrics"]["oob_cb_pauc2"] for fi in folds_use]))
        seed_paucs = [
            float(sm["cb_pauc2_bal"])
            for fi in folds_use
            for sm in fdict[fi]["per_seed_test_metrics"]
        ]
        agg["single_seed_pauc2_bal_mean"] = float(np.mean(seed_paucs)) if seed_paucs else float("nan")
        agg["meta"] = cfg_meta[cid]
        agg["folds"] = folds_use
        main_summary[cid] = agg

    loao_summary: Dict[str, Dict[str, Any]] = {}
    sorted_protos = sorted(all_loao_protos)
    for cid, pdict in sorted(loao_by_cfg.items()):
        entry: Dict[str, Any] = {}
        paucs, tprs = [], []
        for proto in sorted_protos:
            if proto in pdict:
                m = pdict[proto]["ens_test_metrics"]
                entry[proto] = {
                    "cb_pauc2_bal": float(m["cb_pauc2_bal"]),
                    "cb_tpr1_bal": float(m["cb_tpr1_bal"]),
                    "dark_fpr": float(m["fpr_stratum_at_bal1"].get("DarkMatter_Metagenomic", float("nan"))),
                }
                paucs.append(float(m["cb_pauc2_bal"]))
                tprs.append(float(m["cb_tpr1_bal"]))
        entry["loao_mean_pauc2_bal"] = float(np.mean(paucs)) if paucs else float("nan")
        entry["loao_mean_tpr1_bal"] = float(np.mean(tprs)) if tprs else float("nan")
        loao_summary[cid] = entry

    # Format human-readable report
    lines: List[str] = []
    lines.append("=" * 150)
    lines.append(
        f"ESM-2 650M v4.4 DEPTH SEARCH & CALCULATED-STATS ABLATION REPORT "
        f"(version={ds.split_version}, sha256={ds.split_sha256[:16]}..., n_pcs={n_pcs}, d_model={args.head_d_model})"
    )
    lines.append("=" * 150)

    if greedy_state.get("rounds"):
        lines.append("\n1. STAGE-1 GREEDY FORWARD LAYER SELECTION (Fold 0, raw_pcs only, 32 PCs/layer, OOB-selected):")
        for rd in greedy_state["rounds"]:
            rk = rd["round"]
            win = rd["winner"]
            lines.append(
                f"\n  Round {rk} (Winner by OOB: {win['config_id']} | OOB pA2={win['oob_cb_pauc2']:.4f} | Test pA2={win['test_cb_pauc2_bal']:.4f}):"
            )
            lines.append(f"    {'Candidate':28s} | {'Added':5s} | {'OOB pA2':>8s} | {'OOB TPR@1':>9s} | {'Test pA2':>8s} | {'Test TPR@1':>10s}")
            lines.append("    " + "-" * 84)
            for c in rd["candidates"]:
                mark = "*" if c["config_id"] == win["config_id"] else " "
                lines.append(
                    f"  {mark} {c['config_id']:28s} | L{int(c['added_layer']):<4d} | "
                    f"{c['oob_cb_pauc2']:8.4f} | {c['oob_tpr1']*100:8.2f}% | "
                    f"{c['test_cb_pauc2_bal']:8.4f} | {c['test_cb_tpr1_bal']*100:9.2f}%"
                )

    if main_summary:
        lines.append(f"\n2. STAGE-2 CALCULATED-STATS LADDER & LAYER COMPARISON (Matched Folds={matched_folds}):")
        lines.append(
            f"  {'Config':32s} | {'d_in':>4s} | {'CB pA2(bal)':>13s} | {'1-sd pA2':>8s} | {'TPR@1(bal)':>11s} | "
            f"{'NonESM':>6s} | {'Struct':>6s} | {'Homol':>6s} | {'DarkFPR':>7s} | {'CropNat':>7s} | {'OOB->Te':>7s}"
        )
        lines.append("  " + "-" * 138)
        ordered_cids = sorted(main_summary.keys(), key=lambda c: main_summary[c]["cb_pauc2_bal_mean"], reverse=True)
        for cid in ordered_cids:
            a = main_summary[cid]
            dark_f = a.get("dark_fpr_mean", float("nan")) * 100.0
            crop_n = a.get("crop_nat_fpr_at_bal1_mean", float("nan")) * 100.0
            oob_te = a.get("realized_fpr_bal_at_oob1_mean", float("nan")) * 100.0
            lines.append(
                f"  {cid:32s} | {a['meta']['d_in']:4d} | "
                f"{a['cb_pauc2_bal_mean']:.4f}±{a['cb_pauc2_bal_std']:.4f} | "
                f"{a['single_seed_pauc2_bal_mean']:8.4f} | "
                f"{a['cb_tpr1_bal_mean']*100:5.2f}±{a['cb_tpr1_bal_std']*100:4.2f}% | "
                f"{a['non_esm_23_pauc2_bal_mean']:6.4f} | "
                f"{a['struct_pauc2_bal_mean']:6.4f} | "
                f"{a['homolog_pauc2_bal_mean']:6.4f} | "
                f"{dark_f:6.2f}% | {crop_n:6.2f}% | {oob_te:6.2f}%"
            )

    if loao_summary and sorted_protos:
        lines.append("\n3. FOLD-0 4-ARCH LOAO GENERALIZATION (CB pAUC@2% bal / TPR@1% bal):")
        hdr = f"  {'Config':32s} | " + " | ".join(f"{p.replace('loao_', ''):>13s}" for p in sorted_protos) + f" | {'LOAO Mean':>13s}"
        lines.append(hdr)
        lines.append("  " + "-" * (len(hdr) - 2))
        ordered_loao = sorted(loao_summary.keys(), key=lambda c: loao_summary[c]["loao_mean_pauc2_bal"], reverse=True)
        for cid in ordered_loao:
            e = loao_summary[cid]
            cells = []
            for proto in sorted_protos:
                if proto in e:
                    cells.append(f"{e[proto]['cb_pauc2_bal']:.4f}({e[proto]['cb_tpr1_bal']*100:4.1f}%)")
                else:
                    cells.append(f"{'---':>13s}")
            mean_s = f"{e['loao_mean_pauc2_bal']:.4f}({e['loao_mean_tpr1_bal']*100:4.1f}%)"
            lines.append(f"  {cid:32s} | " + " | ".join(cells) + f" | {mean_s:>13s}")

    report_txt = "\n".join(lines) + "\n"
    rep_p = out_dir / "ablation_report.txt"
    sum_p = out_dir / "ablation_summary.json"
    oof_p = out_dir / "oof_predictions_layer_ablation.tsv"

    rep_p.write_text(report_txt, encoding="utf-8")
    sum_p.write_text(
        json.dumps(
            {
                "split_version": ds.split_version,
                "split_sha256": ds.split_sha256,
                "oob_shards": oob_shards,
                "config": vars(args),
                "matched_folds": matched_folds,
                "greedy": greedy_state,
                "main_summary": main_summary,
                "loao_summary": loao_summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Write OOF TSV
    all_cids = sorted(by_cfg_fold.keys())
    with open(oof_p, "w", encoding="utf-8") as f:
        f.write("\t".join(["v4_idx", "fold", "role", "cell_or_stratum"] + all_cids) + "\n")
        for (fi, gi), vals in sorted(oof_rows.items()):
            role = ds.roles[gi]
            cos = ds.cells[gi] if ds.labels[gi] == 1 else ds.nat_strata[gi]
            row = [str(gi), str(fi), role, cos] + [
                f"{vals[c]:.6f}" if c in vals else "" for c in all_cids
            ]
            f.write("\t".join(row) + "\n")

    print(f"\n[Ablation-Aggregate] Wrote:\n  - {rep_p}\n  - {sum_p}\n  - {oof_p}", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="ESM-2 650M v4.4 8-Layer Greedy Depth Search (32 PCs/layer) & Calculated-Stats Ablation."
    )
    ap.add_argument("--phase", type=str, default="all", choices=("all", "aggregate"))
    ap.add_argument("--v4-split-dir", type=str, default=str(V4_DIR_DEFAULT))
    ap.add_argument("--out-dir", type=str, default=str(ROUND2_DIR / "esm2_v44_layer_ablation"))
    ap.add_argument("--oob-shards", type=int, default=1, choices=(1, 2))
    ap.add_argument("--devices", type=str, default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--crop-jitter-prob", type=float, default=0.35)
    ap.add_argument("--resume", dest="resume", action="store_true", default=True)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    ap.add_argument("--skip-split-gate", action="store_true")

    # Layer search & compression params
    ap.add_argument("--layers", type=str, default=DEFAULT_LAYERS)
    ap.add_argument("--n-pcs-per-layer", type=int, default=32)
    ap.add_argument("--k-basis", type=int, default=72)
    ap.add_argument("--samples-per-nat", type=int, default=20)
    ap.add_argument("--extract-batch-size", type=int, default=128)
    ap.add_argument("--max-layers", type=int, default=3)
    ap.add_argument("--greedy-seeds", type=int, default=2)
    ap.add_argument("--confirm-folds", type=str, default="0,1")
    ap.add_argument("--confirm-seeds", type=int, default=3)
    ap.add_argument("--loao-protocols", type=str, default=DEFAULT_LOAO_PROTOCOLS)
    ap.add_argument("--loao-seeds", type=int, default=2)

    # Head training params (matching Phase-1 d_model=128 verbatim)
    ap.add_argument("--head-d-model", type=int, default=128)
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
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    run_ablation(args)


if __name__ == "__main__":
    main()
