#!/usr/bin/env python3
"""Compressed `L12` (`k_basis_l12=112`) RawTokenCache extension & fold-local `186d` (`L12+L24+L33`)
preprocessor/tensor materializer for PerTokenDetector v2.7.

Design goals:
  1. Single ESM-2 forward pass per sequence (`repr_layers=[l12_layer, l24_layer, l33_layer]`)—zero extra
     backbone compute compared to `extract_v24_raw_cache`.
  2. Memory-safe host RAM footprint: `k_basis_l12=112` (`float16`) adds only ~12.8 GB for 115k views
     (vs ~35 GB for uncompressed 1280d), fitting comfortably on 192 GB (and 160 GB) Vast hosts.
  3. Exact fold-local natural statistics (`nat_train_indices` only) for `mu_12`, `M12`, `W12_scaled`, and
     `mu_f_tok` (`186d`), matching `V27CleanTokenPreprocessor(n_pcs=64, n_pcs_l12=32)` for seamless
     Stage-A (`152d` vs `186d` ablation) AND Stage-B `ESM2LoRADetectorV27` end-to-end LoRA handoff.
"""
from __future__ import annotations

import concurrent.futures
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import detector_head_v2_7 as hd27
import train_lora_detector_v2_6 as v26
import train_pertoken_detector as base
from common import CANONICAL_AA_STR
from construct_normalizer import strip_construct_tags
from train_lora_detector_v2_3 import _cast_esm_backbone_cuda, _default_esm_loader, patch_esm2_sdpa

D_EMB = base.D_EMB
L_MAX_TRIM = base.L_MAX_TRIM
AA_TO_ID = base.AA_TO_ID
SEED = base.SEED


@dataclass
class L12TokenCache:
    """Compact CPU-resident L12 companion cache aligned row-for-row with `base.RawTokenCache`."""
    nat_aa_sum12: torch.Tensor      # (N_nat, 20, D_EMB) float32
    nat_tok_sample12: torch.Tensor  # (N_nat, samples_per_nat, D_EMB) float16
    B12: torch.Tensor               # (D_EMB, k_l12) float32 orthonormal basis
    coef12_cpu: torch.Tensor        # (N_tot, L_MAX_TRIM, k_l12) float16
    res12_sq_cpu: torch.Tensor      # (N_tot, L_MAX_TRIM) float32
    dot12_24_cpu: torch.Tensor      # (N_tot, L_MAX_TRIM) float32  (<t12, t24> exact)
    dot12_33_cpu: torch.Tensor      # (N_tot, L_MAX_TRIM) float32  (<t12, t33> exact)


def save_l12_cache_dir(cache_dir: Path, sig: str, l12_cache: L12TokenCache) -> None:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "sig": sig,
            "nat_aa_sum12": l12_cache.nat_aa_sum12,
            "nat_tok_sample12": l12_cache.nat_tok_sample12,
            "B12": l12_cache.B12,
            "coef12_cpu": l12_cache.coef12_cpu,
            "res12_sq_cpu": l12_cache.res12_sq_cpu,
            "dot12_24_cpu": l12_cache.dot12_24_cpu,
            "dot12_33_cpu": l12_cache.dot12_33_cpu,
        },
        cache_dir / "l12_cache.pt",
    )


def load_l12_cache_dir(cache_dir: Path, sig: Optional[str] = None) -> Optional[L12TokenCache]:
    p = Path(cache_dir) / "l12_cache.pt"
    if not p.is_file():
        return None
    d = torch.load(p, map_location="cpu", weights_only=False)
    if sig is not None and d.get("sig") != sig:
        return None
    return L12TokenCache(
        nat_aa_sum12=d["nat_aa_sum12"],
        nat_tok_sample12=d["nat_tok_sample12"],
        B12=d["B12"],
        coef12_cpu=d["coef12_cpu"],
        res12_sq_cpu=d["res12_sq_cpu"],
        dot12_24_cpu=d["dot12_24_cpu"],
        dot12_33_cpu=d["dot12_33_cpu"],
    )


def extract_v27_raw_cache(
    all_seqs: List[str],
    n_naturals: int,
    esm_loader_fn: Any = None,
    devices: Optional[Sequence[str]] = None,
    batch_size: int = 80,
    k_basis: int = 256,
    k_basis_l12: int = 112,
    samples_per_nat: int = 20,
    trim_mode: str = "pre_esm",
    crop_jitter_prob: float = 0.35,
    indist_nat_indices: Optional[np.ndarray] = None,
    strip_tags: bool = True,
    include_l12: bool = True,
) -> Tuple[base.RawTokenCache, Optional[L12TokenCache], np.ndarray, List[Tuple[str, str, int]]]:
    """Single-pass multi-GPU SDPA extractor producing standard `RawTokenCache` (`L24+L33+lp20`)
    plus optional compressed `L12TokenCache` (`k_basis_l12=112`) for `186d` (`L12+L24+L33`).
    """
    if esm_loader_fn is None:
        esm_loader_fn = _default_esm_loader
    if devices is None or len(devices) == 0:
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
        else:
            devices = ["cpu"]
    devs = list(devices)

    t0 = time.time()
    N = len(all_seqs)
    if strip_tags:
        n_strip_nat = sum(1 for s in all_seqs[:n_naturals] if strip_construct_tags(s).was_stripped)
        n_strip_syn = sum(1 for s in all_seqs[n_naturals:] if strip_construct_tags(s).was_stripped)
        print(
            f"[ConstructStrip] Stripped terminal cloning tags/leaders from "
            f"{n_strip_nat}/{n_naturals} naturals and {n_strip_syn}/{N - n_naturals} synthetics",
            flush=True,
        )

    view_specs, crop_view_of = base.plan_two_view_inputs(
        all_seqs, trim_mode=trim_mode, crop_jitter_prob=crop_jitter_prob, seed=SEED, strip_tags=strip_tags
    )
    N_tot = len(view_specs)
    load_lock = threading.Lock()

    l12_tag = f" + L12(k={k_basis_l12})" if include_l12 else ""
    print(f"[ESM-2 v2.7] Pass 1/2: Extracting {n_naturals} natural stats (L24+L33{l12_tag}) across {devs}...", flush=True)
    nat_aa_sum24 = torch.zeros((n_naturals, 20, D_EMB), dtype=torch.float32)
    nat_aa_sum33 = torch.zeros((n_naturals, 20, D_EMB), dtype=torch.float32)
    nat_aa_sum12 = torch.zeros((n_naturals, 20, D_EMB), dtype=torch.float32) if include_l12 else None
    nat_aa_cnt = torch.zeros((n_naturals, 20), dtype=torch.float32)
    nat_tok_sample24 = torch.zeros((n_naturals, samples_per_nat, D_EMB), dtype=torch.float16)
    nat_tok_sample33 = torch.zeros((n_naturals, samples_per_nat, D_EMB), dtype=torch.float16)
    nat_tok_sample12 = torch.zeros((n_naturals, samples_per_nat, D_EMB), dtype=torch.float16) if include_l12 else None
    nat_tok_sample_aa = torch.full((n_naturals, samples_per_nat), -1, dtype=torch.int16)

    nat_order = np.argsort([len(view_specs[i][0]) for i in range(n_naturals)])[::-1]
    nat_shards = [nat_order[w :: len(devs)] for w in range(len(devs))]

    models_per_worker: List[Tuple[nn.Module, Any, torch.Tensor, int, int, int]] = []
    for dev_s in devs:
        with load_lock:
            m_esm, alphabet = esm_loader_fn()
        m_esm.requires_grad_(False)
        m_esm = _cast_esm_backbone_cuda(patch_esm2_sdpa(m_esm), dev_s)
        bc = alphabet.get_batch_converter()
        aa_tok_ids = torch.tensor([alphabet.get_idx(aa) for aa in CANONICAL_AA_STR], device=dev_s, dtype=torch.long)
        last_layer = len(m_esm.layers)
        l24_layer = min(last_layer, max(1, (last_layer * 24) // 33))
        l12_layer = min(last_layer, max(1, (last_layer * 12) // 33))
        models_per_worker.append((m_esm, bc, aa_tok_ids, l12_layer, l24_layer, last_layer))

    def _pass1_worker(w_idx: int, dev_s: str, idxs: np.ndarray) -> None:
        with torch.no_grad():
            m_esm, bc, _aa_tok_ids, l12_layer, l24_layer, last_layer = models_per_worker[w_idx]
            rlayers = sorted(set([l12_layer, l24_layer, last_layer] if include_l12 else [l24_layer, last_layer]))
            for b_st in range(0, len(idxs), batch_size):
                b_idx = idxs[b_st : b_st + batch_size]
                b_prep = [view_specs[int(i)] for i in b_idx]
                _, _, b_toks = bc([(f"n_{k}", s_esm) for k, (s_esm, _, _) in enumerate(b_prep)])
                b_toks = b_toks.to(dev_s)
                out = m_esm(b_toks, repr_layers=rlayers, return_contacts=False)
                r24 = out["representations"][l24_layer].float()
                r33 = out["representations"][last_layer].float()
                r12 = out["representations"][l12_layer].float() if include_l12 else None

                for k, seq_idx_raw in enumerate(b_idx):
                    seq_idx = int(seq_idx_raw)
                    _s_esm, s_int, tok_offset = view_specs[seq_idx]
                    L_i = len(s_int)
                    if L_i == 0:
                        continue
                    t24 = r24[k, tok_offset : tok_offset + L_i]
                    t33 = r33[k, tok_offset : tok_offset + L_i]
                    aa_np = np.fromiter((AA_TO_ID[ch] for ch in s_int), dtype=np.int64, count=L_i)
                    aa_t = torch.from_numpy(aa_np).to(dev_s)

                    s24 = torch.zeros((20, D_EMB), device=dev_s, dtype=torch.float32)
                    s33 = torch.zeros((20, D_EMB), device=dev_s, dtype=torch.float32)
                    cnt = torch.zeros(20, device=dev_s, dtype=torch.float32)
                    s24.index_add_(0, aa_t, t24)
                    s33.index_add_(0, aa_t, t33)
                    cnt.index_add_(0, aa_t, torch.ones_like(aa_t, dtype=torch.float32))
                    nat_aa_sum24[seq_idx] = s24.cpu()
                    nat_aa_sum33[seq_idx] = s33.cpu()
                    nat_aa_cnt[seq_idx] = cnt.cpu()

                    rng_seq = np.random.RandomState(SEED + seq_idx)
                    take = min(samples_per_nat, L_i)
                    pick = rng_seq.choice(L_i, size=take, replace=False)
                    pick_t = torch.from_numpy(pick).to(dev_s, dtype=torch.long)
                    nat_tok_sample24[seq_idx, :take] = t24[pick_t].half().cpu()
                    nat_tok_sample33[seq_idx, :take] = t33[pick_t].half().cpu()
                    nat_tok_sample_aa[seq_idx, :take] = aa_t[pick_t].to(torch.int16).cpu()

                    if include_l12:
                        assert r12 is not None and nat_aa_sum12 is not None and nat_tok_sample12 is not None
                        t12 = r12[k, tok_offset : tok_offset + L_i]
                        s12 = torch.zeros((20, D_EMB), device=dev_s, dtype=torch.float32)
                        s12.index_add_(0, aa_t, t12)
                        nat_aa_sum12[seq_idx] = s12.cpu()
                        nat_tok_sample12[seq_idx, :take] = t12[pick_t].half().cpu()

    if len(devs) == 1:
        _pass1_worker(0, devs[0], nat_shards[0])
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(devs)) as ex:
            for ft in [ex.submit(_pass1_worker, w, devs[w], nat_shards[w]) for w in range(len(devs))]:
                ft.result()

    dev0 = devs[0]
    if indist_nat_indices is not None and len(indist_nat_indices) > 0:
        rng_b = np.random.RandomState(SEED)
        pick_b = (
            rng_b.choice(indist_nat_indices, size=1000, replace=False)
            if len(indist_nat_indices) > 1000
            else indist_nat_indices
        )
        basis_indices = sorted(int(x) for x in pick_b)
    else:
        basis_indices = list(range(min(1000, n_naturals)))

    bp24, bp33, bp12 = [], [], []
    for gi in basis_indices:
        n_v = int((nat_tok_sample_aa[gi] >= 0).sum().item())
        if n_v > 0:
            bp24.append(nat_tok_sample24[gi, : min(8, n_v)].float())
            bp33.append(nat_tok_sample33[gi, : min(8, n_v)].float())
            if include_l12 and nat_tok_sample12 is not None:
                bp12.append(nat_tok_sample12[gi, : min(8, n_v)].float())
    mat24 = torch.cat(bp24, dim=0).to(dev0)
    mat33 = torch.cat(bp33, dim=0).to(dev0)
    b_idx_t = torch.tensor(basis_indices, dtype=torch.long)
    cnt_b = nat_aa_cnt[b_idx_t].sum(dim=0).clamp(min=1.0).unsqueeze(1)
    mu24_b = (nat_aa_sum24[b_idx_t].sum(dim=0) / cnt_b).to(dev0)
    mu33_b = (nat_aa_sum33[b_idx_t].sum(dim=0) / cnt_b).to(dev0)
    _, _, Vt24 = torch.linalg.svd(mat24 - mat24.mean(dim=0, keepdim=True), full_matrices=False)
    _, _, Vt33 = torch.linalg.svd(mat33 - mat33.mean(dim=0, keepdim=True), full_matrices=False)
    mu12_b: Optional[torch.Tensor] = None
    if include_l12:
        assert nat_aa_sum12 is not None
        mu12_b = (nat_aa_sum12[b_idx_t].sum(dim=0) / cnt_b).to(dev0)
        k_half = max(32, (k_basis - 60) // 2)
        cand_dirs = torch.cat([mu24_b, mu33_b, mu12_b, Vt24[:k_half], Vt33[:k_half]], dim=0).T.contiguous()
    else:
        k_half = max(32, (k_basis - 40) // 2)
        cand_dirs = torch.cat([mu24_b, mu33_b, Vt24[:k_half], Vt33[:k_half]], dim=0).T.contiguous()
    Q_joint, _ = torch.linalg.qr(cand_dirs, mode="reduced")
    k_eff = min(k_basis, Q_joint.size(1))
    B24_cpu = Q_joint[:, :k_eff].contiguous().cpu()
    B33_cpu = B24_cpu.clone()
    del bp24, bp33, mat24, mat33, Vt24, Vt33, cand_dirs, Q_joint

    B12_cpu: Optional[torch.Tensor] = None
    k_eff_l12 = 0
    if include_l12:
        assert nat_aa_sum12 is not None and mu12_b is not None
        mat12 = torch.cat(bp12, dim=0).to(dev0)
        _, _, Vt12 = torch.linalg.svd(mat12 - mat12.mean(dim=0, keepdim=True), full_matrices=False)
        k_v12 = max(36, k_basis_l12 - 60)
        # Span mu12_b, mu24_b, mu33_b + top L12 PCs so <r12_orth, mu24> and <r12_orth, mu33> vanish!
        cand12 = torch.cat([mu12_b, mu24_b, mu33_b, Vt12[:k_v12]], dim=0).T.contiguous()
        Q12, _ = torch.linalg.qr(cand12, mode="reduced")
        k_eff_l12 = min(k_basis_l12, Q12.size(1))
        B12_cpu = Q12[:, :k_eff_l12].contiguous().cpu()
        del bp12, mat12, Vt12, cand12, Q12

    print(
        f"[ESM-2 v2.7] Pass 2/2: Streaming {N_tot} views into k={k_eff}"
        f"{f' + L12 k={k_eff_l12}' if include_l12 else ''} cache across {devs}...",
        flush=True,
    )
    embs_trim_out = np.zeros((N_tot, D_EMB), dtype=np.float32)
    coef24_cpu = torch.zeros((N_tot, L_MAX_TRIM, k_eff), dtype=torch.float16)
    res24_sq_cpu = torch.zeros((N_tot, L_MAX_TRIM), dtype=torch.float32)
    coef33_cpu = torch.zeros((N_tot, L_MAX_TRIM, k_eff), dtype=torch.float16)
    res33_sq_cpu = torch.zeros((N_tot, L_MAX_TRIM), dtype=torch.float32)
    dot24_33_cpu = torch.zeros((N_tot, L_MAX_TRIM), dtype=torch.float32)
    step33_sq_cpu = torch.zeros((N_tot, L_MAX_TRIM), dtype=torch.float32)
    lp20_cpu = torch.zeros((N_tot, L_MAX_TRIM, 20), dtype=torch.float16)
    aa_cpu = torch.zeros((N_tot, L_MAX_TRIM), dtype=torch.uint8)
    mask_cpu = torch.zeros((N_tot, L_MAX_TRIM), dtype=torch.bool)

    coef12_cpu = torch.zeros((N_tot, L_MAX_TRIM, k_eff_l12), dtype=torch.float16) if include_l12 else None
    res12_sq_cpu = torch.zeros((N_tot, L_MAX_TRIM), dtype=torch.float32) if include_l12 else None
    dot12_24_cpu = torch.zeros((N_tot, L_MAX_TRIM), dtype=torch.float32) if include_l12 else None
    dot12_33_cpu = torch.zeros((N_tot, L_MAX_TRIM), dtype=torch.float32) if include_l12 else None

    all_order = np.argsort([len(view_specs[i][0]) for i in range(N_tot)])[::-1]
    all_shards = [all_order[w :: len(devs)] for w in range(len(devs))]

    def _pass2_worker(w_idx: int, dev_s: str, idxs: np.ndarray) -> None:
        with torch.no_grad():
            m_esm, bc, aa_tok_ids, l12_layer, l24_layer, last_layer = models_per_worker[w_idx]
            rlayers = sorted(set([l12_layer, l24_layer, last_layer] if include_l12 else [l24_layer, last_layer]))
            B24_d = B24_cpu.to(dev_s)
            B33_d = B33_cpu.to(dev_s)
            B12_d = B12_cpu.to(dev_s) if (include_l12 and B12_cpu is not None) else None
            for b_st in range(0, len(idxs), batch_size):
                b_idx = idxs[b_st : b_st + batch_size]
                b_prep = [view_specs[int(i)] for i in b_idx]
                _, _, b_toks = bc([(f"s_{k}", s_esm) for k, (s_esm, _, _) in enumerate(b_prep)])
                b_toks = b_toks.to(dev_s)
                out = m_esm(b_toks, repr_layers=rlayers, return_contacts=False)
                r24 = out["representations"][l24_layer].float()
                r33 = out["representations"][last_layer].float()
                r12 = out["representations"][l12_layer].float() if include_l12 else None
                lp20_all = F.log_softmax(out["logits"][:, :, aa_tok_ids].float(), dim=-1)

                for k, seq_idx_raw in enumerate(b_idx):
                    seq_idx = int(seq_idx_raw)
                    _s_esm, s_int, tok_offset = view_specs[seq_idx]
                    L_i = len(s_int)
                    if L_i == 0:
                        continue
                    t24 = r24[k, tok_offset : tok_offset + L_i]
                    t33 = r33[k, tok_offset : tok_offset + L_i]
                    lp20 = lp20_all[k, tok_offset : tok_offset + L_i]
                    embs_trim_out[seq_idx] = t33.mean(dim=0).cpu().numpy()

                    c24 = t24 @ B24_d
                    r24_o = t24 - c24 @ B24_d.T
                    c33 = t33 @ B33_d
                    r33_o = t33 - c33 @ B33_d.T

                    step_sq = torch.zeros(L_i, device=dev_s, dtype=torch.float32)
                    if L_i > 1:
                        step_sq[1:] = torch.sum((r33_o[1:] - r33_o[:-1]) ** 2, dim=-1)
                        step_sq[0] = step_sq[1]

                    aa_np = np.fromiter((AA_TO_ID[ch] for ch in s_int), dtype=np.uint8, count=L_i)
                    coef24_cpu[seq_idx, :L_i] = c24.half().cpu()
                    res24_sq_cpu[seq_idx, :L_i] = torch.sum(r24_o ** 2, dim=-1).cpu()
                    coef33_cpu[seq_idx, :L_i] = c33.half().cpu()
                    res33_sq_cpu[seq_idx, :L_i] = torch.sum(r33_o ** 2, dim=-1).cpu()
                    dot24_33_cpu[seq_idx, :L_i] = torch.sum(r24_o * r33_o, dim=-1).cpu()
                    step33_sq_cpu[seq_idx, :L_i] = step_sq.cpu()
                    lp20_cpu[seq_idx, :L_i] = lp20.half().cpu()
                    aa_cpu[seq_idx, :L_i] = torch.from_numpy(aa_np)
                    mask_cpu[seq_idx, :L_i] = True

                    if include_l12:
                        assert r12 is not None and B12_d is not None
                        assert coef12_cpu is not None and res12_sq_cpu is not None
                        assert dot12_24_cpu is not None and dot12_33_cpu is not None
                        t12 = r12[k, tok_offset : tok_offset + L_i]
                        c12 = t12 @ B12_d
                        r12_o = t12 - c12 @ B12_d.T
                        coef12_cpu[seq_idx, :L_i] = c12.half().cpu()
                        res12_sq_cpu[seq_idx, :L_i] = torch.sum(r12_o ** 2, dim=-1).cpu()
                        dot12_24_cpu[seq_idx, :L_i] = torch.sum(t12 * t24, dim=-1).cpu()
                        dot12_33_cpu[seq_idx, :L_i] = torch.sum(t12 * t33, dim=-1).cpu()

    if len(devs) == 1:
        _pass2_worker(0, devs[0], all_shards[0])
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(devs)) as ex:
            for ft in [ex.submit(_pass2_worker, w, devs[w], all_shards[w]) for w in range(len(devs))]:
                ft.result()

    for m_esm, _, _, _, _, _ in models_per_worker:
        del m_esm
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
        crop_view_of=crop_view_of,
    )
    l12_cache: Optional[L12TokenCache] = None
    if include_l12:
        assert nat_aa_sum12 is not None and nat_tok_sample12 is not None and B12_cpu is not None
        assert coef12_cpu is not None and res12_sq_cpu is not None
        assert dot12_24_cpu is not None and dot12_33_cpu is not None
        l12_cache = L12TokenCache(
            nat_aa_sum12=nat_aa_sum12,
            nat_tok_sample12=nat_tok_sample12,
            B12=B12_cpu,
            coef12_cpu=coef12_cpu,
            res12_sq_cpu=res12_sq_cpu,
            dot12_24_cpu=dot12_24_cpu,
            dot12_33_cpu=dot12_33_cpu,
        )
    print(f"[ESM-2 v2.7] Extraction complete in {time.time() - t0:.1f}s ({N_tot} views).", flush=True)
    return raw_cache, l12_cache, embs_trim_out, view_specs


@torch.no_grad()
def fit_v27_fold_preprocessor_and_tensors(
    cache: base.RawTokenCache,
    l12_cache: Optional[L12TokenCache],
    nat_train_indices: np.ndarray,
    embs_trim_all: np.ndarray,
    train_all_indices: np.ndarray,
    target_indices: np.ndarray,
    adapter_r: int = 16,
    adapter_dropout: float = 0.10,
    n_pcs_l12: int = hd27.N_PCS_L12_DEFAULT,
    device: str = "cuda",
    keep_on_cpu: bool = True,
    include_legacy_scalars: bool = False,
    legacy_scalar_mode: Optional[str] = None,
) -> Tuple[hd27.V27CleanTokenPreprocessor, hd27.V27CleanTokenPreprocessor, torch.Tensor, torch.Tensor]:
    """Fit fold-local `152d`/`154d`/`158d` AND (when `l12_cache` is provided) `186d`/`188d`/`192d`
    `V27CleanTokenPreprocessor` instances + materialize CPU `float16` feature tensor `(N_tgt, L, d_full)`
    in a single VRAM-safe pass!

    Returns `(prep_152, prep_full, out_feats_cpu, out_mask_cpu)` where `prep_full` includes L12 if
    `l12_cache is not None` (and trailing `logit2` or `all6` scalars according to `legacy_scalar_mode`).
    """
    sc_mode = hd27.resolve_legacy_scalar_mode(include_legacy_scalars, legacy_scalar_mode)
    has_sc = sc_mode != "none"

    # Fit fold-local L24+L33 stats with target_indices=[] so we NEVER allocate a redundant 15 GB `tok_158_cpu`!
    prep_158, _, _ = v26.fit_v26_fold_preprocessor_and_tensors(
        cache,
        nat_train_indices=nat_train_indices,
        embs_trim_all=embs_trim_all,
        train_all_indices=train_all_indices,
        target_indices=np.empty(0, dtype=np.int64),
        device=device,
        keep_on_cpu=True,
    )
    prep_152 = hd27.V27CleanTokenPreprocessor.from_v24_preprocessor(
        prep_158,
        adapter_r=adapter_r,
        adapter_dropout=adapter_dropout,
        legacy_scalar_mode=sc_mode,
    ).to(device)
    prep_158_g = prep_158.to(device) if has_sc else None
    del prep_158

    B24_g = cache.B24.to(device).float()
    B33_g = cache.B33.to(device).float()
    B24_B33 = B24_g.T @ B33_g
    mu24_in_B24 = prep_152.mu_24 @ B24_g
    mu33_in_B33 = prep_152.mu_33 @ B33_g
    shift24_in_B = (prep_152.mu_24 + prep_152.M24.unsqueeze(0)) @ B24_g
    shift33_in_B = (prep_152.mu_33 + prep_152.M33.unsqueeze(0)) @ B33_g
    v24_scaled = B24_g.T @ prep_152.W24_scaled
    v33_scaled = B33_g.T @ prep_152.W33_scaled
    mu_f152 = prep_152.mu_f_tok[:, : hd27.D_TOK_V27_BASE]

    if has_sc:
        assert prep_158_g is not None
        leg_cols = hd27.V27_LOGIT2_SCALAR_INDICES if sc_mode == "logit2" else hd27.V27_LEGACY_SCALAR_INDICES
        leg_idx_t = torch.tensor(leg_cols, dtype=torch.long, device=device)
        mu_fleg = prep_158_g.mu_f158.index_select(1, leg_idx_t)
        if sc_mode == "all6":
            shift24_aa = prep_158_g.mu_24 + prep_158_g.M24.unsqueeze(0)
            shift33_aa = prep_158_g.mu_33 + prep_158_g.M33.unsqueeze(0)
            shift24_orth = shift24_aa - shift24_in_B @ B24_g.T
            shift33_orth = shift33_aa - shift33_in_B @ B33_g.T
            shift24_orth_sq = torch.sum(shift24_orth ** 2, dim=-1)
            shift33_orth_sq = torch.sum(shift33_orth ** 2, dim=-1)
            shift24_orth_W = shift24_orth @ prep_158_g.W24
            shift33_orth_W = shift33_orth @ prep_158_g.W33
            B24_W24 = B24_g.T @ prep_158_g.W24
            B33_W33 = B33_g.T @ prep_158_g.W33
            mu24_orth_sq = torch.sum((prep_158_g.mu_24 - mu24_in_B24 @ B24_g.T) ** 2, dim=-1)
            mu33_orth_sq = torch.sum((prep_158_g.mu_33 - mu33_in_B33 @ B33_g.T) ** 2, dim=-1)

    def _chunk_legacy_scalars(idx_arr: np.ndarray) -> torch.Tensor:
        eps = 1e-8
        idx_t = torch.tensor(idx_arr, dtype=torch.long)
        lp20 = cache.lp20_cpu[idx_t].to(device, non_blocking=True).float()
        aa = cache.aa_cpu[idx_t].to(device, non_blocking=True).long()
        m = cache.mask_cpu[idx_t].to(device, non_blocking=True)
        p20 = torch.exp(lp20)
        act_lp = lp20.gather(-1, aa.unsqueeze(-1))
        margin_lp = act_lp - lp20.max(dim=-1, keepdim=True).values
        rank_mass = torch.sum(p20 * (lp20 > act_lp).float(), dim=-1, keepdim=True)

        if sc_mode == "logit2":
            fleg = torch.cat([margin_lp / 3.0, rank_mass], dim=-1)
            return torch.where(m.unsqueeze(-1), fleg - mu_fleg[aa], torch.zeros_like(fleg))

        c24 = cache.coef24_cpu[idx_t].to(device, non_blocking=True).float()
        r24_sq = cache.res24_sq_cpu[idx_t].to(device, non_blocking=True).float()
        c33 = cache.coef33_cpu[idx_t].to(device, non_blocking=True).float()
        r33_sq = cache.res33_sq_cpu[idx_t].to(device, non_blocking=True).float()

        c24_m_B = c24 - shift24_in_B[aa]
        proj24_raw = c24_m_B @ B24_W24 - shift24_orth_W[aa]
        tot_c24_m_sq = torch.sum(c24_m_B ** 2, dim=-1) + r24_sq + shift24_orth_sq[aa]
        off24 = torch.sqrt((tot_c24_m_sq - torch.sum(proj24_raw ** 2, dim=-1)).clamp(min=0.0) + eps).unsqueeze(-1) / 20.0

        c33_m_B = c33 - shift33_in_B[aa]
        proj33_raw = c33_m_B @ B33_W33 - shift33_orth_W[aa]
        tot_c33_m_sq = torch.sum(c33_m_B ** 2, dim=-1) + r33_sq + shift33_orth_sq[aa]
        off33 = torch.sqrt((tot_c33_m_sq - torch.sum(proj33_raw ** 2, dim=-1)).clamp(min=0.0) + eps).unsqueeze(-1) / 20.0

        c24_B = c24 - mu24_in_B24[aa]
        c33_B = c33 - mu33_in_B33[aa]
        norm24 = (torch.sqrt((torch.sum(c24_B ** 2, dim=-1) + r24_sq + mu24_orth_sq[aa]).clamp(min=0.0) + eps) / 25.0).unsqueeze(-1)
        norm33 = (torch.sqrt((torch.sum(c33_B ** 2, dim=-1) + r33_sq + mu33_orth_sq[aa]).clamp(min=0.0) + eps) / 25.0).unsqueeze(-1)

        fleg = torch.cat([margin_lp / 3.0, rank_mass, off24, off33, norm24, norm33], dim=-1)
        return torch.where(m.unsqueeze(-1), fleg - mu_fleg[aa], torch.zeros_like(fleg))

    def _chunk_152(idx_arr: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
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

        proj24 = (c24 - shift24_in_B[aa]) @ v24_scaled
        proj33 = (c33 - shift33_in_B[aa]) @ v33_scaled

        c24_B = c24 - mu24_in_B24[aa]
        c33_B = c33 - mu33_in_B33[aa]
        n24_raw = torch.sqrt((torch.sum(c24_B ** 2, dim=-1) + r24_sq).clamp(min=0.0) + eps)
        n33_raw = torch.sqrt((torch.sum(c33_B ** 2, dim=-1) + r33_sq).clamp(min=0.0) + eps)
        dot_tot = torch.sum((c24_B @ B24_B33) * c33_B, dim=-1) + d24_33_orth
        cos24_33 = (dot_tot / (n24_raw * n33_raw)).clamp(-1.0, 1.0).unsqueeze(-1)

        delta33 = torch.zeros((c24.size(0), c24.size(1), 1), device=device, dtype=torch.float32)
        if c24.size(1) > 1:
            diff_B_sq = torch.sum((c33_B[:, 1:] - c33_B[:, :-1]) ** 2, dim=-1)
            step_val = torch.sqrt((diff_B_sq + st33_orth_sq[:, 1:]).clamp(min=0.0) + eps) / 25.0
            valid_pair = (m[:, 1:] & m[:, :-1]).float()
            step_clean = step_val * valid_pair
            delta33[:, 1:, 0] = step_clean
            delta33[:, 0, 0] = step_clean[:, 0]

        act_lp = lp20.gather(-1, aa.unsqueeze(-1))
        ent_lp = -torch.sum(p20 * lp20, dim=-1, keepdim=True)
        f152 = torch.cat([proj24, proj33, lp20 / 5.0, act_lp / 3.0, ent_lp / 2.5, cos24_33, delta33], dim=-1)
        x152 = torch.where(m.unsqueeze(-1), f152 - mu_f152[aa], torch.zeros_like(f152))
        return x152, m

    n_tgt = len(target_indices)
    tgt_dev = "cpu" if keep_on_cpu else device
    d_leg = hd27.n_scalars_for_mode(sc_mode)

    if l12_cache is None or n_pcs_l12 <= 0:
        d_base_tot = hd27.D_TOK_V27_BASE + d_leg
        out_152 = torch.zeros((n_tgt, L_MAX_TRIM, d_base_tot), device=tgt_dev, dtype=torch.float16)
        out_mask = torch.zeros((n_tgt, L_MAX_TRIM), device=tgt_dev, dtype=torch.bool)
        for st_i in range(0, n_tgt, 512):
            en_i = min(n_tgt, st_i + 512)
            chunk_idx = target_indices[st_i:en_i]
            x152, m_b = _chunk_152(chunk_idx)
            out_152[st_i:en_i, :, : hd27.D_TOK_V27_BASE] = x152.half().to(tgt_dev)
            if has_sc:
                xleg = _chunk_legacy_scalars(chunk_idx)
                out_152[st_i:en_i, :, hd27.D_TOK_V27_BASE :] = xleg.half().to(tgt_dev)
            out_mask[st_i:en_i] = m_b.to(tgt_dev)
        p152_cpu = prep_152.cpu()
        return p152_cpu, p152_cpu, out_152, out_mask

    # Build 186d / 188d (`logit2`) / 192d (`all6`) preprocessor inheriting exact L24+L33 buffers from `prep_152` + fold-local L12 buffers
    prep_186 = hd27.V27CleanTokenPreprocessor(
        n_pcs=64,
        n_pcs_l12=n_pcs_l12,
        d_emb=D_EMB,
        adapter_r=adapter_r,
        adapter_dropout=adapter_dropout,
        legacy_scalar_mode=sc_mode,
    ).to(device)
    prep_186.mu_24.copy_(prep_152.mu_24)
    prep_186.mu_33.copy_(prep_152.mu_33)
    prep_186.M24.copy_(prep_152.M24)
    prep_186.M33.copy_(prep_152.M33)
    prep_186.W24_scaled.copy_(prep_152.W24_scaled)
    prep_186.W33_scaled.copy_(prep_152.W33_scaled)
    if sc_mode == "all6":
        prep_186.SD24.copy_(prep_152.SD24)
        prep_186.SD33.copy_(prep_152.SD33)

    nat_tr_t = torch.tensor(nat_train_indices, dtype=torch.long)
    B12_g = l12_cache.B12.to(device).float()

    cnt_fold = cache.nat_aa_cnt[nat_tr_t].sum(dim=0).clamp(min=1.0).unsqueeze(1)
    mu12_raw = (l12_cache.nat_aa_sum12[nat_tr_t].sum(dim=0) / cnt_fold).to(device).float()
    mu12_in_B = mu12_raw @ B12_g
    prep_186.mu_12.copy_(mu12_in_B @ B12_g.T)

    mu24_in_B12 = prep_186.mu_24 @ B12_g
    mu33_in_B12 = prep_186.mu_33 @ B12_g
    mu12_in_B24 = prep_186.mu_12 @ B24_g
    mu12_in_B33 = prep_186.mu_12 @ B33_g
    dot_mu12_mu24 = torch.sum(prep_186.mu_12 * prep_186.mu_24, dim=-1)  # (20,)
    dot_mu12_mu33 = torch.sum(prep_186.mu_12 * prep_186.mu_33, dim=-1)  # (20,)

    s12 = l12_cache.nat_tok_sample12[nat_tr_t].reshape(-1, D_EMB).to(device, non_blocking=True).float()
    saa = cache.nat_tok_sample_aa[nat_tr_t].reshape(-1).to(device, non_blocking=True).long()
    valid = saa >= 0
    u12 = (s12[valid] @ B12_g) - mu12_in_B[saa[valid]]
    mean_u12 = u12.mean(dim=0)
    u12_c = u12 - mean_u12.unsqueeze(0)
    cov12 = (u12_c.T @ u12_c) / max(1, u12_c.size(0) - 1)
    evals12, evecs12 = torch.linalg.eigh(cov12)
    take12 = min(int(n_pcs_l12), int(u12.size(1)))
    v12_k = evecs12[:, -take12:].flip(1).contiguous()
    var12 = evals12[-take12:].flip(0).clamp(min=0.0)
    w12_full = B12_g @ v12_k
    max_i12 = torch.argmax(torch.abs(w12_full), dim=0)
    signs12 = torch.sign(w12_full[max_i12, torch.arange(take12, device=device)])
    signs12 = torch.where(signs12 == 0, torch.ones_like(signs12), signs12)
    w12_full = w12_full * signs12.unsqueeze(0)
    v12_k = v12_k * signs12.unsqueeze(0)
    sd12 = torch.sqrt(var12 + 1e-6)

    if take12 < n_pcs_l12:
        w12_pad = torch.zeros((D_EMB, n_pcs_l12), device=device, dtype=torch.float32)
        w12_pad[:, :take12] = w12_full / sd12.unsqueeze(0)
        v12_pad = torch.zeros((B12_g.size(1), n_pcs_l12), device=device, dtype=torch.float32)
        v12_pad[:, :take12] = v12_k / sd12.unsqueeze(0)
        v12_scaled = v12_pad
        prep_186.W12_scaled.copy_(w12_pad)
    else:
        v12_scaled = v12_k / sd12.unsqueeze(0)
        prep_186.W12_scaled.copy_(w12_full / sd12.unsqueeze(0))
    prep_186.M12.copy_(mean_u12 @ B12_g.T)
    shift12_in_B = (prep_186.mu_12 + prep_186.M12.unsqueeze(0)) @ B12_g
    del s12, saa, u12, u12_c

    d_extra = int(n_pcs_l12) + 2

    def _chunk_l12_extra(idx_arr: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        eps = 1e-8
        idx_t = torch.tensor(idx_arr, dtype=torch.long)
        c12 = l12_cache.coef12_cpu[idx_t].to(device, non_blocking=True).float()
        r12_sq = l12_cache.res12_sq_cpu[idx_t].to(device, non_blocking=True).float()
        d12_24_f = l12_cache.dot12_24_cpu[idx_t].to(device, non_blocking=True).float()
        d12_33_f = l12_cache.dot12_33_cpu[idx_t].to(device, non_blocking=True).float()
        c24 = cache.coef24_cpu[idx_t].to(device, non_blocking=True).float()
        r24_sq = cache.res24_sq_cpu[idx_t].to(device, non_blocking=True).float()
        c33 = cache.coef33_cpu[idx_t].to(device, non_blocking=True).float()
        r33_sq = cache.res33_sq_cpu[idx_t].to(device, non_blocking=True).float()
        aa = cache.aa_cpu[idx_t].to(device, non_blocking=True).long()
        m = cache.mask_cpu[idx_t].to(device, non_blocking=True)

        proj12 = (c12 - shift12_in_B[aa]) @ v12_scaled

        c12_B = c12 - mu12_in_B[aa]
        c24_B = c24 - mu24_in_B24[aa]
        c33_B = c33 - mu33_in_B33[aa]
        n12_raw = torch.sqrt((torch.sum(c12_B ** 2, dim=-1) + r12_sq).clamp(min=0.0) + eps)
        n24_raw = torch.sqrt((torch.sum(c24_B ** 2, dim=-1) + r24_sq).clamp(min=0.0) + eps)
        n33_raw = torch.sqrt((torch.sum(c33_B ** 2, dim=-1) + r33_sq).clamp(min=0.0) + eps)

        # <t12 - mu12, t24 - mu24> = <t12, t24> - <t12, mu24> - <mu12, t24> + <mu12, mu24>
        dot_12_24 = (
            d12_24_f
            - torch.sum(c12 * mu24_in_B12[aa], dim=-1)
            - torch.sum(c24 * mu12_in_B24[aa], dim=-1)
            + dot_mu12_mu24[aa]
        )
        dot_12_33 = (
            d12_33_f
            - torch.sum(c12 * mu33_in_B12[aa], dim=-1)
            - torch.sum(c33 * mu12_in_B33[aa], dim=-1)
            + dot_mu12_mu33[aa]
        )
        cos12_24 = (dot_12_24 / (n12_raw * n24_raw)).clamp(-1.0, 1.0).unsqueeze(-1)
        cos12_33 = (dot_12_33 / (n12_raw * n33_raw)).clamp(-1.0, 1.0).unsqueeze(-1)
        f_ext = torch.cat([proj12, cos12_24, cos12_33], dim=-1)
        return f_ext, aa, m

    ext_sum = torch.zeros((20, d_extra), device=device, dtype=torch.float64)
    ext_cnt = torch.zeros(20, device=device, dtype=torch.float64)
    for st_i in range(0, len(nat_train_indices), 512):
        f_b, aa_b, m_b = _chunk_l12_extra(nat_train_indices[st_i : st_i + 512])
        flat_m = m_b.reshape(-1)
        ext_sum.index_add_(0, aa_b.reshape(-1)[flat_m], f_b.reshape(-1, d_extra)[flat_m].double())
        ext_cnt.index_add_(0, aa_b.reshape(-1)[flat_m], torch.ones_like(aa_b.reshape(-1)[flat_m], dtype=torch.float64))
    mu_ext = (ext_sum / ext_cnt.clamp(min=1.0).unsqueeze(1)).float()

    d_l12_end = hd27.D_TOK_V27_BASE + d_extra
    prep_186.mu_f_tok[:, : hd27.D_TOK_V27_BASE].copy_(prep_152.mu_f_tok[:, : hd27.D_TOK_V27_BASE])
    prep_186.mu_f_tok[:, hd27.D_TOK_V27_BASE : d_l12_end].copy_(mu_ext)
    if has_sc:
        prep_186.mu_f_tok[:, d_l12_end:].copy_(mu_fleg)
    prep_186.set_adapters_trainable(False)

    d_full = d_l12_end + d_leg
    out_feats = torch.zeros((n_tgt, L_MAX_TRIM, d_full), device=tgt_dev, dtype=torch.float16)
    out_mask = torch.zeros((n_tgt, L_MAX_TRIM), device=tgt_dev, dtype=torch.bool)

    for st_i in range(0, n_tgt, 512):
        en_i = min(n_tgt, st_i + 512)
        chunk_idx = target_indices[st_i:en_i]
        x152, m_b = _chunk_152(chunk_idx)
        f_ext, aa_b, _ = _chunk_l12_extra(chunk_idx)
        x_ext = (f_ext - mu_ext[aa_b]) * m_b.unsqueeze(-1).float()
        out_feats[st_i:en_i, :, : hd27.D_TOK_V27_BASE] = x152.half().to(tgt_dev)
        out_feats[st_i:en_i, :, hd27.D_TOK_V27_BASE : d_l12_end] = x_ext.half().to(tgt_dev)
        if has_sc:
            xleg = _chunk_legacy_scalars(chunk_idx)
            out_feats[st_i:en_i, :, d_l12_end:] = xleg.half().to(tgt_dev)
        out_mask[st_i:en_i] = m_b.to(tgt_dev)

    return prep_152.cpu(), prep_186.cpu(), out_feats, out_mask
