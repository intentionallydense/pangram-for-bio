#!/usr/bin/env python3
"""v2.3 Detector Training & Benchmark: Frozen 64-PC (v2.2) vs. Frozen Full-1280d Control vs. LoRA L16-33.

Purpose:
  Cleanly disentangles two hypotheses for breaking past the v2.2 hard-evader ceiling:
    1. `full1280_posneg_scr` (Frozen Full-1280d Control): Removes `FoldTokenPreprocessor`'s 64-PC natural
       subspace compression (`W24`, `W33`), feeding all 1,280 per-AA-centered dimensions of Layer 24 and
       Layer 33 + 28 logit/trajectory features (`d_in=2588`) into `PerTokenDetector` on the exact same
       leak-free Wave-5.5 `Pos+Neg` OOB-mined split as `v22_posneg_scr`.
    2. `lora_L16_33_r8` (LP-FT LoRA on ESM-2 Layers 16..33): Warm-starts directly from `full1280_posneg_scr`
       (`lora_B = 0` at step 0 => exact function preservation, zero random-head gradient shock) and
       fine-tunes rank-8 LoRA adapters (`q_proj, k_proj, v_proj, out_proj`) across the upper 18 layers
       (`layers[15..32]`, 1-indexed L16..33) while keeping `embed_tokens`, `layers[0..14]` (L1..15),
       `emb_layer_norm_after`, and `lm_head` strictly frozen.
    3. `lora_L16_33_wise` (WiSE-FT 0.5 interpolation): Weight-space interpolation (`alpha=0.5`) between
       `full1280_posneg_scr` and `lora_L16_33_r8` at zero extra training cost, guarding against natural-tail
       (`DarkMatter` / `Excised_Domains`) threshold drift and unseen-architecture OOD over-rotation.

Zero-Leakage & Multi-GPU Design:
  - Reuses the exact sequence loaders, `pre_esm` construct normalizer (`N-10/C-5`, RoPE buffer `(2,2)`),
    View-1/View-2 construct-crop planner, 5-fold stratified splits, and 2-split OOB Wave-5.5 `Pos+Neg`
    rejection miner from `train_pertoken_detector.py`.
  - Shards initial frozen ESM-2 extraction across all GPUs (`cuda:0..K-1`) using PyTorch SDPA
    FlashAttention, building both `RawTokenCache` (for `trim`, `v21_fused`, `v22_posneg_scr`, and OOB mining)
    and a ragged disk-backed `np.memmap` `Full1280TokenStore` (zero padding waste, auto-cached by Linux page cache).
  - Schedules 5-fold Part B + Final Production Fit + optional Headline 4-Arch Hard-Evader Mini-LOAO
    (`PoET-2`, `EvoDiff`, `Dayhoff`, `ProtMamba`) across multi-GPU workers in 2 parallel waves.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
import json
import math
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import types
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
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

import train_pertoken_detector as base  # noqa: E402
from common import CANONICAL_AA_STR, is_valid_synthetic_seq, parse_fasta  # noqa: E402
from construct_normalizer import normalize_construct_seq, sanitize_aa_seq, strip_construct_tags  # noqa: E402

D_EMB = base.D_EMB
D_SCAL = 28
D_FULL_TOK = 2 * D_EMB + D_SCAL  # 2588
AA_TO_ID = base.AA_TO_ID
SEED = base.SEED
L_MAX_TRIM = base.L_MAX_TRIM
ROPE_BUF_N = base.ROPE_BUF_N
ROPE_BUF_C = base.ROPE_BUF_C


# =============================================================================
# 1. PyTorch SDPA FlashAttention Patch & LoRA Modules for Fair-ESM ESM-2
# =============================================================================

def _sdpa_self_attn_forward(
    self: nn.Module,
    query: torch.Tensor,
    key: Optional[torch.Tensor] = None,
    value: Optional[torch.Tensor] = None,
    key_padding_mask: Optional[torch.Tensor] = None,
    incremental_state: Optional[Dict[str, Dict[str, Optional[torch.Tensor]]]] = None,
    need_weights: bool = True,
    static_kv: bool = False,
    attn_mask: Optional[torch.Tensor] = None,
    before_softmax: bool = False,
    need_head_weights: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Drop-in SDPA replacement for `esm.multihead_attention.MultiheadAttention.forward` when
    attention weights are not explicitly requested (`need_head_weights=False`, `before_softmax=False`,
    `attn_mask=None`), eliminating `(B*H, T, T)` memory allocations and dispatching to FlashAttention-2.
    """
    if (
        need_head_weights
        or before_softmax
        or incremental_state is not None
        or static_kv
        or attn_mask is not None
        or self.bias_k is not None
        or self.add_zero_attn
        or (key is not None and key is not query)
        or (value is not None and value is not query)
    ):
        return self._orig_mha_forward(
            query=query,
            key=key,
            value=value,
            key_padding_mask=key_padding_mask,
            incremental_state=incremental_state,
            need_weights=need_weights,
            static_kv=static_kv,
            attn_mask=attn_mask,
            before_softmax=before_softmax,
            need_head_weights=need_head_weights,
        )

    self._sdpa_calls = getattr(self, "_sdpa_calls", 0) + 1
    tgt_len, bsz, embed_dim = query.size()
    H = self.num_heads
    D = self.head_dim

    q = self.q_proj(query) * self.scaling
    k = self.k_proj(query)
    v = self.v_proj(query)

    # (T, B, H*D) -> (B*H, T, D) for RoPE compatibility with fair-esm RotaryEmbedding
    q = q.contiguous().view(tgt_len, bsz * H, D).transpose(0, 1)
    k = k.contiguous().view(tgt_len, bsz * H, D).transpose(0, 1)
    v = v.contiguous().view(tgt_len, bsz * H, D).transpose(0, 1)

    if self.rot_emb is not None:
        # Execute RoPE strictly in FP32 outside autocast so positions >= 257 never round in bfloat16
        with torch.amp.autocast("cuda", enabled=False):
            q, k = self.rot_emb(q.float(), k.float())
        if q.dtype != v.dtype:
            q = q.to(v.dtype)
        if k.dtype != v.dtype:
            k = k.to(v.dtype)

    q4 = q.view(bsz, H, tgt_len, D)
    k4 = k.view(bsz, H, tgt_len, D)
    v4 = v.view(bsz, H, tgt_len, D)

    if key_padding_mask is not None and key_padding_mask.dim() > 0:
        # PyTorch SDPA boolean mask: True = keep/attend, False = mask out
        sdpa_mask: Optional[torch.Tensor] = ~key_padding_mask.to(torch.bool)[:, None, None, :]
    else:
        sdpa_mask = None

    drop_p = float(self.dropout) if self.training else 0.0
    # Note: q was already scaled by `1 / sqrt(D)` above, so pass `scale=1.0`
    attn_out = F.scaled_dot_product_attention(
        q4, k4, v4, attn_mask=sdpa_mask, dropout_p=drop_p, is_causal=False, scale=1.0
    )
    # (B, H, T, D) -> (T, B, E)
    attn_out = attn_out.permute(2, 0, 1, 3).contiguous().view(tgt_len, bsz, embed_dim)
    attn_out = self.out_proj(attn_out)
    return attn_out, None


def _fast_transformer_layer_forward(
    self: nn.Module,
    x: torch.Tensor,
    self_attn_mask: Optional[torch.Tensor] = None,
    self_attn_padding_mask: Optional[torch.Tensor] = None,
    need_head_weights: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Avoid forcing `need_weights=True` inside `TransformerLayer.forward` when `need_head_weights=False`."""
    residual = x
    x = self.self_attn_layer_norm(x)
    x, attn = self.self_attn(
        query=x,
        key=x,
        value=x,
        key_padding_mask=self_attn_padding_mask,
        need_weights=need_head_weights,
        need_head_weights=need_head_weights,
        attn_mask=self_attn_mask,
    )
    x = residual + x

    residual = x
    x = self.final_layer_norm(x)
    x = F.gelu(self.fc1(x), approximate="none") if not hasattr(self, "_esm_gelu") else self._esm_gelu(self.fc1(x))
    x = self.fc2(x)
    x = residual + x
    return x, attn


def patch_esm2_sdpa(esm_model: nn.Module) -> nn.Module:
    """Patch all `ESM2` transformer layers in-place to use PyTorch SDPA without materializing `(B*H, T, T)`."""
    from esm.modules import gelu as esm_gelu

    for layer in esm_model.layers:
        layer._esm_gelu = esm_gelu
        if not hasattr(layer, "_orig_layer_forward"):
            layer._orig_layer_forward = layer.forward
            layer.forward = types.MethodType(_fast_transformer_layer_forward, layer)
        mha = layer.self_attn
        mha.enable_torch_version = False
        if not hasattr(mha, "_orig_mha_forward"):
            mha._orig_mha_forward = mha.forward
            mha.forward = types.MethodType(_sdpa_self_attn_forward, mha)
    return esm_model


def _cast_esm_backbone_cuda(
    esm_model: nn.Module,
    device: str | torch.device,
    force_dtype: Optional[torch.dtype] = None,
) -> nn.Module:
    """Cast ESM-2 weights to bf16/fp16 while keeping `RotaryEmbedding.inv_freq` strictly in FP32
    so sequence positions >= 257 never suffer 7-bit bfloat16 integer rounding collisions.
    """
    esm_model = esm_model.eval().to(device)
    target_dtype = force_dtype
    if target_dtype is None and str(device).startswith("cuda"):
        target_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if target_dtype is not None:
        esm_model = esm_model.to(target_dtype)
        for mod in esm_model.modules():
            if hasattr(mod, "inv_freq") and isinstance(mod.inv_freq, torch.Tensor):
                mod.inv_freq = mod.inv_freq.float()
                if hasattr(mod, "_seq_len_cached"):
                    mod._seq_len_cached = None
                if hasattr(mod, "_cos_cached"):
                    mod._cos_cached = None
                if hasattr(mod, "_sin_cached"):
                    mod._sin_cached = None
    return esm_model


class LoRALinear(nn.Module):
    """FP32-master-weight Low-Rank Adapter wrapping a frozen `nn.Linear` layer."""

    def __init__(
        self,
        base_linear: nn.Linear,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / max(1, self.r)
        self.lora_scale_mult: float = 1.0
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        dev = base_linear.weight.device
        self.lora_A = nn.Parameter(torch.empty((self.r, self.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    def reset_lora_zero(self) -> None:
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)
        self.lora_scale_mult = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.r > 0 and self.lora_scale_mult != 0.0:
            # Cast tiny (r, d) FP32 master weights to `x.dtype` (40 KB) instead of casting `(T, B, d)` activations to FP32!
            x_d = self.drop(x)
            a_w = self.lora_A.to(dtype=x_d.dtype)
            b_w = self.lora_B.to(dtype=x_d.dtype)
            delta = F.linear(F.linear(x_d, a_w), b_w) * (self.scaling * self.lora_scale_mult)
            out = out + delta.to(out.dtype)
        return out


def inject_esm2_lora(
    esm_model: nn.Module,
    start_layer_1idx: int = 16,
    end_layer_1idx: int = 33,
    r: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.15,
    target_projs: Tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "out_proj"),
) -> List[LoRALinear]:
    """Freeze 100% of `esm_model` and wrap `self_attn.{q,k,v,out}_proj` in `layers[start-1 : end]` with `LoRALinear`."""
    for p in esm_model.parameters():
        p.requires_grad_(False)

    n_layers = len(esm_model.layers)
    st0 = max(0, int(start_layer_1idx) - 1)
    en0 = min(n_layers, int(end_layer_1idx))
    injected: List[LoRALinear] = []
    for li in range(st0, en0):
        mha = esm_model.layers[li].self_attn
        mha.enable_torch_version = False
        for pname in target_projs:
            mod = getattr(mha, pname)
            if isinstance(mod, LoRALinear):
                mod.reset_lora_zero()
                injected.append(mod)
            elif isinstance(mod, nn.Linear):
                wrapped = LoRALinear(mod, r=r, alpha=alpha, dropout=dropout)
                setattr(mha, pname, wrapped)
                injected.append(wrapped)
            else:
                raise TypeError(f"Unexpected module type for layer {li + 1} {pname}: {type(mod)}")
    return injected


def extract_lora_state_dict(esm_model: nn.Module) -> Dict[str, torch.Tensor]:
    """Extract only `lora_A` / `lora_B` tensors (~6 MB fp32) from `esm_model`."""
    out: Dict[str, torch.Tensor] = {}
    for name, mod in esm_model.named_modules():
        if isinstance(mod, LoRALinear):
            out[f"{name}.lora_A"] = mod.lora_A.detach().cpu().clone()
            out[f"{name}.lora_B"] = mod.lora_B.detach().cpu().clone()
    return out


def load_lora_state_dict(esm_model: nn.Module, lora_sd: Dict[str, torch.Tensor]) -> None:
    """Load `lora_A` / `lora_B` tensors into an `inject_esm2_lora`-prepared `esm_model`."""
    mod_map = dict(esm_model.named_modules())
    for key, val in lora_sd.items():
        mod_name, param_name = key.rsplit(".", 1)
        mod = mod_map[mod_name]
        assert isinstance(mod, LoRALinear)
        getattr(mod, param_name).data.copy_(val.to(getattr(mod, param_name).device))


def set_lora_scale_mult(esm_model: nn.Module, scale_mult: float) -> None:
    for mod in esm_model.modules():
        if isinstance(mod, LoRALinear):
            mod.lora_scale_mult = float(scale_mult)


def set_lora_train_mode(esm_model: nn.Module, training: bool) -> None:
    """Keep frozen ESM-2 backbone deterministic (`eval()`), toggling ONLY `LoRALinear.drop`."""
    esm_model.eval()
    for mod in esm_model.modules():
        if isinstance(mod, LoRALinear):
            mod.drop.train(training)


# =============================================================================
# 2. Differentiable Full-1280d Preprocessor & Detector Head (`d_in = 2588`)
# =============================================================================

class FullTokenPreprocessor(nn.Module):
    """Strictly fold-local, fully differentiable per-AA centering & scaling on full 1280d `L24 + L33` + 28 scalars.

    Preserves 100% of the 1,280 directions of Layer 24 and Layer 33 (eliminating the 64-PC natural
    subspace bottleneck) while matching the L2 energy balance (`E[||c24_scaled||^2] == 64`) of
    `FoldTokenPreprocessor` so the 28 logit/trajectory scalars keep identical relative scale.
    """

    def __init__(self, d_emb: int = D_EMB, d_scal: int = D_SCAL):
        super().__init__()
        self.d_emb = d_emb
        self.d_scal = d_scal
        self.d_tok = 2 * d_emb + d_scal

        self.register_buffer("mu_24", torch.zeros(20, d_emb))
        self.register_buffer("mu_33", torch.zeros(20, d_emb))
        self.register_buffer("scale_24", torch.tensor(1.0))
        self.register_buffer("scale_33", torch.tensor(1.0))
        self.register_buffer("mu_scal28", torch.zeros(20, d_scal))
        self.register_buffer("emb_mean", torch.zeros(d_emb))
        self.register_buffer("emb_std", torch.ones(d_emb))

    @staticmethod
    def compute_scal28(
        raw_c24: torch.Tensor,
        raw_c33: torch.Tensor,
        lp20: torch.Tensor,
        aa_ids: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Differentiable 28-dim logit + norm/trajectory feature block for `(B, L, ...)` or `(L, ...)`."""
        squeeze_b = False
        if raw_c24.dim() == 2:
            raw_c24 = raw_c24.unsqueeze(0)
            raw_c33 = raw_c33.unsqueeze(0)
            lp20 = lp20.unsqueeze(0)
            aa_ids = aa_ids.unsqueeze(0)
            if mask is not None:
                mask = mask.unsqueeze(0)
            squeeze_b = True

        B, L, _ = raw_c24.shape
        p20 = torch.exp(lp20)
        act_lp = lp20.gather(-1, aa_ids.unsqueeze(-1))
        max_lp = lp20.max(dim=-1, keepdim=True).values
        margin_lp = act_lp - max_lp
        ent_lp = -torch.sum(p20 * lp20, dim=-1, keepdim=True)
        # Smooth differentiable rank-probability mass (temperature=5.0)
        soft_rank = torch.sum(p20 * torch.sigmoid((lp20 - act_lp) * 5.0), dim=-1, keepdim=True)

        norm24 = torch.norm(raw_c24, dim=-1, keepdim=True) / 25.0
        norm33 = torch.norm(raw_c33, dim=-1, keepdim=True) / 25.0
        cos24_33 = F.cosine_similarity(raw_c24, raw_c33, dim=-1, eps=1e-6).unsqueeze(-1)

        if L > 1:
            step = torch.norm(raw_c33[:, 1:] - raw_c33[:, :-1], dim=-1, keepdim=True) / 25.0
            delta33 = torch.cat([step[:, :1], step], dim=1)
            if mask is not None and L >= 2:
                # If seq has L_i == 1 valid token, zero out step[0] cleanly without in-place mutation
                valid_pair = (mask[:, :1] & mask[:, 1:2]).unsqueeze(-1).to(delta33.dtype)
                delta33 = torch.cat([delta33[:, :1] * valid_pair, delta33[:, 1:]], dim=1)
        else:
            delta33 = torch.zeros((B, L, 1), device=raw_c24.device, dtype=raw_c24.dtype)

        scal28 = torch.cat(
            [
                lp20 / 5.0,
                act_lp / 3.0,
                margin_lp / 3.0,
                ent_lp / 2.5,
                soft_rank,
                norm24,
                norm33,
                cos24_33,
                delta33,
            ],
            dim=-1,
        )
        return scal28.squeeze(0) if squeeze_b else scal28

    def forward(
        self,
        t24: torch.Tensor,
        t33: torch.Tensor,
        lp20: torch.Tensor,
        aa_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Differentiable transform: `(B, L, 1280)` -> `(x_tok: (B, L, 2588), x_global: (B, 1280))`."""
        mask_f = mask.unsqueeze(-1).float()
        t24_f = t24.float()
        t33_f = t33.float()
        lp20_f = lp20.float()

        raw_c24 = (t24_f - self.mu_24[aa_ids]) * mask_f
        raw_c33 = (t33_f - self.mu_33[aa_ids]) * mask_f

        c24_scaled = raw_c24 / self.scale_24.clamp(min=1e-4)
        c33_scaled = raw_c33 / self.scale_33.clamp(min=1e-4)

        scal28 = self.compute_scal28(raw_c24, raw_c33, lp20_f, aa_ids, mask=mask)
        scal28_c = (scal28 - self.mu_scal28[aa_ids]) * mask_f

        x_tok = torch.cat([c24_scaled, c33_scaled, scal28_c], dim=-1) * mask_f
        lengths = mask.sum(dim=1, keepdim=True).clamp(min=1).float()
        emb_trim = (t33_f * mask_f).sum(dim=1) / lengths
        x_global = (emb_trim - self.emb_mean) / self.emb_std
        return x_tok, x_global


class FullPerTokenDetector(base.PerTokenDetector):
    """`PerTokenDetector` with coordinate dropout (`coord_drop=0.20`) before `in_proj: Linear(2588 -> 128)`
    so the 16x wider input layer doesn't overfit low-variance coordinate noise on frozen or LoRA states.
    """

    def __init__(
        self,
        d_in: int = D_FULL_TOK,
        d_global: int = D_EMB,
        d_model: int = 128,
        n_heads: int = 4,
        dropout: float = 0.25,
        coord_drop: float = 0.20,
    ):
        super().__init__(d_in=d_in, d_global=d_global, d_model=d_model, n_heads=n_heads, dropout=dropout)
        self.coord_drop_prob = float(coord_drop)
        self.coord_drop = nn.Dropout(coord_drop) if coord_drop > 0.0 else nn.Identity()

    def forward(
        self,
        x_tok: torch.Tensor,
        mask: torch.Tensor,
        x_global: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.training and self.coord_drop_prob > 0.0:
            # Apply feature-Dropout only to the 2560 high-dim hidden coordinates, keeping 28 summary scalars intact
            x_hd = self.coord_drop(x_tok[..., : 2 * D_EMB])
            x_tok = torch.cat([x_hd, x_tok[..., 2 * D_EMB :]], dim=-1)
        return super().forward(x_tok, mask, x_global)


# =============================================================================
# 3. Ragged Disk-Backed `Full1280TokenStore` + Sharded Multi-GPU Extraction
# =============================================================================

class Full1280TokenStore:
    """Zero-padding-waste `np.memmap` store of exact fp16 `(t24, t33, lp20, aa)` per trimmed sequence view.

    Uses ~75 GB on NVMe for 70k views (~15.5M tokens), automatically cached in OS page cache on high-RAM
    instances without ever risking Python RSS / `/dev/shm` OOM when multi-GPU workers run concurrently.
    """

    def __init__(self, store_dir: Path, offsets: np.ndarray, mode: str = "r"):
        self.store_dir = Path(store_dir)
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self.n_views = len(self.offsets) - 1
        self.total_tokens = int(self.offsets[-1])
        t_shape = (max(1, self.total_tokens), D_EMB)
        lp_shape = (max(1, self.total_tokens), 20)
        aa_shape = (max(1, self.total_tokens),)

        self.t24_mm = np.memmap(self.store_dir / "t24.fp16.bin", dtype=np.float16, mode=mode, shape=t_shape)
        self.t33_mm = np.memmap(self.store_dir / "t33.fp16.bin", dtype=np.float16, mode=mode, shape=t_shape)
        self.lp20_mm = np.memmap(self.store_dir / "lp20.fp16.bin", dtype=np.float16, mode=mode, shape=lp_shape)
        self.aa_mm = np.memmap(self.store_dir / "aa.u8.bin", dtype=np.uint8, mode=mode, shape=aa_shape)

    @classmethod
    def open_existing(cls, store_dir: Path) -> "Full1280TokenStore":
        offsets = np.load(Path(store_dir) / "offsets.npy")
        return cls(store_dir=store_dir, offsets=offsets, mode="r")

    def lengths_for(self, indices: np.ndarray) -> np.ndarray:
        return (self.offsets[indices + 1] - self.offsets[indices]).astype(np.int32)

    def load_padded_batch(
        self,
        indices: np.ndarray,
        device: str | torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Load a dynamically padded batch `(B, L_batch_max, ...)` onto `device`."""
        B = len(indices)
        st_arr = self.offsets[indices]
        en_arr = self.offsets[indices + 1]
        lens = (en_arr - st_arr).astype(np.int64)
        L_max = max(1, int(lens.max()) if B > 0 else 1)

        t24_b = np.zeros((B, L_max, D_EMB), dtype=np.float16)
        t33_b = np.zeros((B, L_max, D_EMB), dtype=np.float16)
        lp20_b = np.zeros((B, L_max, 20), dtype=np.float16)
        aa_b = np.zeros((B, L_max), dtype=np.int64)
        mask_b = np.zeros((B, L_max), dtype=bool)

        for i in range(B):
            s_i = int(st_arr[i])
            e_i = int(en_arr[i])
            L_i = e_i - s_i
            if L_i > 0:
                t24_b[i, :L_i] = self.t24_mm[s_i:e_i]
                t33_b[i, :L_i] = self.t33_mm[s_i:e_i]
                lp20_b[i, :L_i] = self.lp20_mm[s_i:e_i]
                aa_b[i, :L_i] = self.aa_mm[s_i:e_i]
                mask_b[i, :L_i] = True

        return (
            torch.from_numpy(t24_b).to(device=device, non_blocking=True),
            torch.from_numpy(t33_b).to(device=device, non_blocking=True),
            torch.from_numpy(lp20_b).to(device=device, non_blocking=True),
            torch.from_numpy(aa_b).to(device=device, dtype=torch.long, non_blocking=True),
            torch.from_numpy(mask_b).to(device=device, non_blocking=True),
        )


@torch.no_grad()
def fit_full_preprocessor(
    store: Full1280TokenStore,
    nat_train_global_indices: np.ndarray,
    embs_trim_all: np.ndarray,
    train_all_indices: np.ndarray,
    device: str | torch.device,
    batch_size: int = 256,
) -> FullTokenPreprocessor:
    """Strictly fold-local fitting of `FullTokenPreprocessor` ONLY on canonical View-1 `nat_train_global_indices`."""
    prep = FullTokenPreprocessor().to(device)

    emb_tr = torch.tensor(embs_trim_all[train_all_indices], device=device, dtype=torch.float32)
    prep.emb_mean.copy_(emb_tr.mean(dim=0))
    prep.emb_std.copy_(emb_tr.std(dim=0).clamp(min=1e-6))
    del emb_tr

    sum_24 = torch.zeros((20, D_EMB), device=device, dtype=torch.float64)
    sum_33 = torch.zeros((20, D_EMB), device=device, dtype=torch.float64)
    cnt_aa = torch.zeros((20,), device=device, dtype=torch.float64)

    for st in range(0, len(nat_train_global_indices), batch_size):
        b_idx = nat_train_global_indices[st : st + batch_size]
        t24, t33, _, aa, mask = store.load_padded_batch(b_idx, device)
        valid_aa = aa[mask]
        sum_24.index_add_(0, valid_aa, t24[mask].double())
        sum_33.index_add_(0, valid_aa, t33[mask].double())
        cnt_aa.index_add_(0, valid_aa, torch.ones_like(valid_aa, dtype=torch.float64))

    denom = cnt_aa.clamp(min=1.0).unsqueeze(-1)
    prep.mu_24.copy_((sum_24 / denom).float())
    prep.mu_33.copy_((sum_33 / denom).float())

    # Pass 2 over fold naturals: compute isotropic RMS scale (`E[||c_scaled||^2] == 64.0`) + per-AA `mu_scal28`
    sq_sum_24 = 0.0
    sq_sum_33 = 0.0
    tot_tok = 0
    sum_scal = torch.zeros((20, D_SCAL), device=device, dtype=torch.float64)

    for st in range(0, len(nat_train_global_indices), batch_size):
        b_idx = nat_train_global_indices[st : st + batch_size]
        t24, t33, lp20, aa, mask = store.load_padded_batch(b_idx, device)
        mask_f = mask.unsqueeze(-1).float()
        raw_c24 = (t24.float() - prep.mu_24[aa]) * mask_f
        raw_c33 = (t33.float() - prep.mu_33[aa]) * mask_f

        sq_sum_24 += float((raw_c24[mask] ** 2).sum().item())
        sq_sum_33 += float((raw_c33[mask] ** 2).sum().item())
        tot_tok += int(mask.sum().item())

        scal28 = FullTokenPreprocessor.compute_scal28(raw_c24, raw_c33, lp20.float(), aa, mask=mask)
        sum_scal.index_add_(0, aa[mask], scal28[mask].double())

    tot_tok = max(1, tot_tok)
    # Match L2 energy of 64 unit-variance PCs (`sum_{j=1..1280} E[(c_j / scale)^2] == 64.0`)
    rms24 = math.sqrt(sq_sum_24 / (tot_tok * float(D_EMB)))
    rms33 = math.sqrt(sq_sum_33 / (tot_tok * float(D_EMB)))
    target_factor = math.sqrt(float(D_EMB) / 64.0)  # sqrt(20) = 4.472136
    prep.scale_24.fill_(max(1e-4, rms24 * target_factor))
    prep.scale_33.fill_(max(1e-4, rms33 * target_factor))
    prep.mu_scal28.copy_((sum_scal / denom).float())
    return prep


def _default_esm_loader() -> Tuple[nn.Module, Any]:
    """Load `esm2_t33_650M_UR50D` (or a deterministic tiny `ESM2` when `V23_TINY_ESM_LAYERS` is set in tests)."""
    import esm

    tiny_layers = os.environ.get("V23_TINY_ESM_LAYERS")
    if tiny_layers:
        from esm.model.esm2 import ESM2

        st = torch.random.get_rng_state()
        try:
            torch.manual_seed(12345)
            alphabet = esm.data.Alphabet.from_architecture("ESM-1b")
            model = ESM2(
                num_layers=int(tiny_layers),
                embed_dim=D_EMB,
                attention_heads=20,
                alphabet=alphabet,
                token_dropout=True,
            ).eval()
        finally:
            torch.random.set_rng_state(st)
        return model, alphabet
    return esm.pretrained.esm2_t33_650M_UR50D()


@torch.no_grad()
def extract_v23_caches(
    all_seqs: List[str],
    n_naturals: int,
    store_dir: Path,
    esm_loader_fn: Any = None,
    devices: Optional[Sequence[str]] = None,
    batch_size: int = 64,
    k_basis: int = 192,
    samples_per_nat: int = 20,
    trim_mode: str = "pre_esm",
    crop_jitter_prob: float = 0.35,
    indist_nat_indices: Optional[np.ndarray] = None,
    strip_tags: bool = True,
) -> Tuple[base.RawTokenCache, Full1280TokenStore, np.ndarray, List[Tuple[str, str, int]]]:
    """Extract both `RawTokenCache` (for exact v2.1/v2.2 parity & OOB mining) and `Full1280TokenStore`
    in a single sharded multi-GPU pass with SDPA FlashAttention.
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
            f"{n_strip_nat}/{n_naturals} naturals and {n_strip_syn}/{N - n_naturals} synthetics"
        )

    view_specs, crop_view_of = base.plan_two_view_inputs(
        all_seqs,
        trim_mode=trim_mode,
        crop_jitter_prob=crop_jitter_prob,
        seed=SEED,
        strip_tags=strip_tags,
    )
    N_tot = len(view_specs)
    lens_int = np.array([len(v[1]) for v in view_specs], dtype=np.int64)
    offsets = np.zeros(N_tot + 1, dtype=np.int64)
    np.cumsum(lens_int, out=offsets[1:])
    total_tokens = int(offsets[-1])

    store_dir = Path(store_dir)
    if store_dir.exists():
        shutil.rmtree(store_dir)
    store_dir.mkdir(parents=True, exist_ok=True)
    np.save(store_dir / "offsets.npy", offsets)
    full_store = Full1280TokenStore(store_dir=store_dir, offsets=offsets, mode="w+")

    print(
        f"[ESM-2 v2.3] Extracting {N_tot} views ({total_tokens:,} trimmed tokens) across {devs} "
        f"(batch_size={batch_size}, SDPA=on)..."
    )

    embs_trim_out = np.zeros((N_tot, D_EMB), dtype=np.float32)
    nat_aa_sum24 = torch.zeros((n_naturals, 20, D_EMB), dtype=torch.float32)
    nat_aa_sum33 = torch.zeros((n_naturals, 20, D_EMB), dtype=torch.float32)
    nat_aa_cnt = torch.zeros((n_naturals, 20), dtype=torch.float32)
    nat_tok_sample24 = torch.zeros((n_naturals, samples_per_nat, D_EMB), dtype=torch.float16)
    nat_tok_sample33 = torch.zeros((n_naturals, samples_per_nat, D_EMB), dtype=torch.float16)
    nat_tok_sample_aa = torch.full((n_naturals, samples_per_nat), -1, dtype=torch.int16)

    # Sort descending by s_esm length and interleave round-robin across devices for balanced load
    order = np.argsort([len(view_specs[i][0]) for i in range(N_tot)])[::-1]
    shards = [order[w::len(devs)] for w in range(len(devs))]

    load_lock = threading.Lock()

    def _extract_worker(w_id: int, dev_s: str, idxs: np.ndarray) -> None:
        # CRITICAL: `torch.no_grad()` is thread-local in PyTorch! Explicitly disable autograd inside each
        # ThreadPoolExecutor worker thread AND freeze `m_esm` parameters so zero activation graph is retained.
        with torch.no_grad():
            with load_lock:
                m_esm, alphabet = esm_loader_fn()
            m_esm.requires_grad_(False)
            m_esm = _cast_esm_backbone_cuda(patch_esm2_sdpa(m_esm), dev_s)
            bc = alphabet.get_batch_converter()
            aa_tok_ids = torch.tensor([alphabet.get_idx(aa) for aa in CANONICAL_AA_STR], device=dev_s, dtype=torch.long)
            last_layer = len(m_esm.layers)
            mid_layer = min(24, max(1, (last_layer * 24) // 33))

            for b_st in range(0, len(idxs), batch_size):
                b_idx = idxs[b_st : b_st + batch_size]
                b_prep = [view_specs[int(i)] for i in b_idx]
                _, _, b_toks = bc([(f"s_{k}", s_esm) for k, (s_esm, _, _) in enumerate(b_prep)])
                b_toks = b_toks.to(dev_s)

                out = m_esm(b_toks, repr_layers=[mid_layer, last_layer], return_contacts=False)
                r24 = out["representations"][mid_layer].float()
                r33 = out["representations"][last_layer].float()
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
                    aa_np = np.fromiter((AA_TO_ID[ch] for ch in s_int), dtype=np.uint8, count=L_i)

                    embs_trim_out[seq_idx] = t33.mean(dim=0).cpu().numpy()

                    off_s = int(offsets[seq_idx])
                    off_e = int(offsets[seq_idx + 1])
                    full_store.t24_mm[off_s:off_e] = t24.half().cpu().numpy()
                    full_store.t33_mm[off_s:off_e] = t33.half().cpu().numpy()
                    full_store.lp20_mm[off_s:off_e] = lp20.half().cpu().numpy()
                    full_store.aa_mm[off_s:off_e] = aa_np

                    if seq_idx < n_naturals:
                        aa_t = torch.from_numpy(aa_np.astype(np.int64)).to(dev_s)
                        s24 = torch.zeros((20, t24.size(-1)), device=dev_s, dtype=torch.float32)
                        s33 = torch.zeros((20, t33.size(-1)), device=dev_s, dtype=torch.float32)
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

            del m_esm
            if dev_s.startswith("cuda"):
                with torch.cuda.device(dev_s):
                    torch.cuda.empty_cache()

    if len(devs) == 1:
        _extract_worker(0, devs[0], shards[0])
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(devs)) as ex:
            futs = [ex.submit(_extract_worker, w, devs[w], shards[w]) for w in range(len(devs))]
            for ft in futs:
                ft.result()

    full_store.t24_mm.flush()
    full_store.t33_mm.flush()
    full_store.lp20_mm.flush()
    full_store.aa_mm.flush()
    print(f"[ESM-2 v2.3] Finished full-token extraction in {time.time() - t0:.1f}s; building 158d RawTokenCache...")

    # Build `B24, B33` and `RawTokenCache` from `full_store` (pure GPU matrix ops, ~8s, zero 2nd ESM pass!)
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

    bp24, bp33 = [], []
    for gi in basis_indices:
        valid_m = nat_tok_sample_aa[gi] >= 0
        n_v = int(valid_m.sum().item())
        if n_v > 0:
            bp24.append(nat_tok_sample24[gi, : min(8, n_v)].float())
            bp33.append(nat_tok_sample33[gi, : min(8, n_v)].float())
    mat24 = torch.cat(bp24, dim=0).to(dev0)
    mat33 = torch.cat(bp33, dim=0).to(dev0)
    _, _, Vt24 = torch.linalg.svd(mat24 - mat24.mean(dim=0, keepdim=True), full_matrices=False)
    _, _, Vt33 = torch.linalg.svd(mat33 - mat33.mean(dim=0, keepdim=True), full_matrices=False)
    k_eff = min(k_basis, Vt24.size(0), Vt24.size(1))
    B24 = Vt24[:k_eff].T.contiguous()
    B33 = Vt33[:k_eff].T.contiguous()
    del bp24, bp33, mat24, mat33, Vt24, Vt33

    coef24_cpu = torch.zeros((N_tot, L_MAX_TRIM, k_eff), dtype=torch.float16)
    res24_sq_cpu = torch.zeros((N_tot, L_MAX_TRIM), dtype=torch.float32)
    coef33_cpu = torch.zeros((N_tot, L_MAX_TRIM, k_eff), dtype=torch.float16)
    res33_sq_cpu = torch.zeros((N_tot, L_MAX_TRIM), dtype=torch.float32)
    dot24_33_cpu = torch.zeros((N_tot, L_MAX_TRIM), dtype=torch.float32)
    step33_sq_cpu = torch.zeros((N_tot, L_MAX_TRIM), dtype=torch.float32)
    lp20_cpu = torch.zeros((N_tot, L_MAX_TRIM, 20), dtype=torch.float16)
    aa_cpu = torch.zeros((N_tot, L_MAX_TRIM), dtype=torch.uint8)
    mask_cpu = torch.zeros((N_tot, L_MAX_TRIM), dtype=torch.bool)

    all_idx_arr = np.arange(N_tot, dtype=np.int64)
    for st in range(0, N_tot, 256):
        b_i = all_idx_arr[st : st + 256]
        t24_b, t33_b, lp20_b, aa_b, mask_b = full_store.load_padded_batch(b_i, dev0)
        t24_f = t24_b.float()
        t33_f = t33_b.float()
        L_b = t24_f.size(1)

        c24 = torch.matmul(t24_f, B24)
        r24_o = t24_f - torch.matmul(c24, B24.T)
        c33 = torch.matmul(t33_f, B33)
        r33_o = t33_f - torch.matmul(c33, B33.T)

        step_sq = torch.zeros((len(b_i), L_b), device=dev0, dtype=torch.float32)
        if L_b > 1:
            step_sq[:, 1:] = torch.sum((r33_o[:, 1:] - r33_o[:, :-1]) ** 2, dim=-1)
            step_sq[:, 0] = step_sq[:, 1]

        sl = slice(st, st + len(b_i))
        coef24_cpu[sl, :L_b] = c24.half().cpu()
        res24_sq_cpu[sl, :L_b] = torch.sum(r24_o ** 2, dim=-1).cpu()
        coef33_cpu[sl, :L_b] = c33.half().cpu()
        res33_sq_cpu[sl, :L_b] = torch.sum(r33_o ** 2, dim=-1).cpu()
        dot24_33_cpu[sl, :L_b] = torch.sum(r24_o * r33_o, dim=-1).cpu()
        step33_sq_cpu[sl, :L_b] = step_sq.cpu()
        lp20_cpu[sl, :L_b] = lp20_b.cpu()
        aa_cpu[sl, :L_b] = aa_b.to(torch.uint8).cpu()
        mask_cpu[sl, :L_b] = mask_b.cpu()

    raw_cache = base.RawTokenCache(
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
    reopened_store = Full1280TokenStore.open_existing(store_dir)
    return raw_cache, reopened_store, embs_trim_out, view_specs


# =============================================================================
# 4. Training & Evaluation: `full1280_posneg_scr` Control & `lora_L16_33` LP-FT
# =============================================================================

def train_full1280_frozen_detector(
    store: Full1280TokenStore,
    prep: FullTokenPreprocessor,
    train_view_indices: np.ndarray,
    labels: np.ndarray,
    sample_weights: Optional[np.ndarray] = None,
    epochs: int = 16,
    batch_size: int = 256,
    lr: float = 1.2e-3,
    weight_decay: float = 2e-2,
    global_drop_prob: float = 0.30,
    coord_drop_prob: float = 0.20,
    device: str = "cuda",
    seed: int = SEED,
) -> FullPerTokenDetector:
    """Train `FullPerTokenDetector` (`d_in=2588`) on frozen full-1280d `L24+L33+lp20` representations."""
    torch.manual_seed(seed)
    if str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    rng = np.random.RandomState(seed)

    net = FullPerTokenDetector(
        d_in=prep.d_tok,
        d_global=D_EMB,
        d_model=128,
        n_heads=4,
        dropout=0.25,
        coord_drop=coord_drop_prob,
    ).to(device)
    net.global_drop_prob = float(global_drop_prob)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    N = len(train_view_indices)
    y_arr = np.asarray(labels, dtype=np.float32)
    w_arr = np.asarray(sample_weights, dtype=np.float32) if sample_weights is not None else None

    net.train()
    for _ep in range(epochs):
        perm = rng.permutation(N)
        for st in range(0, N, batch_size):
            sel = perm[st : st + batch_size]
            v_idx = train_view_indices[sel]
            t24, t33, lp20, aa, mask = store.load_padded_batch(v_idx, device)
            with torch.no_grad():
                x_tok, x_glob = prep(t24, t33, lp20, aa, mask)

            by = torch.from_numpy(y_arr[sel]).to(device=device, dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            s_seq, _, s_tok = net(x_tok, mask, x_glob)
            lengths = mask.sum(dim=1).clamp(min=1).float()
            s_tok_mean = (s_tok * mask.float()).sum(dim=1) / lengths

            loss_seq = F.binary_cross_entropy_with_logits(s_seq, by, reduction="none")
            loss_tok = F.binary_cross_entropy_with_logits(s_tok_mean, by, reduction="none")
            per_ex = loss_seq + 0.25 * loss_tok
            if w_arr is not None:
                bw = torch.from_numpy(w_arr[sel]).to(device=device, dtype=torch.float32)
                loss = (per_ex * bw).sum() / bw.sum().clamp(min=1e-6)
            else:
                loss = per_ex.mean()

            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()

    net.eval()
    return net


@torch.no_grad()
def predict_full1280_frozen(
    net: FullPerTokenDetector,
    prep: FullTokenPreprocessor,
    store: Full1280TokenStore,
    eval_view_indices: np.ndarray,
    device: str = "cuda",
    batch_size: int = 256,
) -> np.ndarray:
    net.eval()
    N = len(eval_view_indices)
    out = np.zeros(N, dtype=np.float32)
    for st in range(0, N, batch_size):
        v_idx = eval_view_indices[st : st + batch_size]
        t24, t33, lp20, aa, mask = store.load_padded_batch(v_idx, device)
        x_tok, x_glob = prep(t24, t33, lp20, aa, mask)
        s_seq, _, _ = net(x_tok, mask, x_glob)
        out[st : st + len(v_idx)] = s_seq.float().cpu().numpy()
    return out


class ESM2LoRADetector(nn.Module):
    """End-to-end ESM-2 (`L1..15` frozen no-grad + `L16..33` LoRA) -> `FullTokenPreprocessor` -> `FullPerTokenDetector`."""

    def __init__(
        self,
        esm_model: nn.Module,
        alphabet: Any,
        prep: FullTokenPreprocessor,
        head: FullPerTokenDetector,
        lora_start_1idx: int = 16,
        lora_end_1idx: int = 33,
        lora_r: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.15,
    ):
        super().__init__()
        self.esm_model = patch_esm2_sdpa(esm_model)
        self.alphabet = alphabet
        self.lora_start_1idx = int(lora_start_1idx)
        self.lora_end_1idx = int(lora_end_1idx)
        self.lora_r = int(lora_r)
        self.lora_alpha = float(lora_alpha)
        self.lora_dropout = float(lora_dropout)

        self.lora_modules = inject_esm2_lora(
            self.esm_model,
            start_layer_1idx=self.lora_start_1idx,
            end_layer_1idx=self.lora_end_1idx,
            r=self.lora_r,
            alpha=self.lora_alpha,
            dropout=self.lora_dropout,
        )
        self.prep = prep
        self.head = head

        n_layers = len(self.esm_model.layers)
        self.split_idx = max(0, self.lora_start_1idx - 1)
        self.mid_layer_0idx = min(n_layers - 1, max(0, (n_layers * 24) // 33 - 1))
        aa_tok_ids = torch.tensor([alphabet.get_idx(aa) for aa in CANONICAL_AA_STR], dtype=torch.long)
        self.register_buffer("esm_aa_tok_ids", aa_tok_ids, persistent=False)

    def set_mode_train(self, is_train: bool) -> None:
        set_lora_train_mode(self.esm_model, is_train)
        self.prep.eval()
        self.head.train(is_train)

    def forward_batch_specs(
        self,
        b_specs: Sequence[Tuple[str, str, int]],
        batch_converter: Any,
        device: str | torch.device,
        use_bf16_autocast: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run end-to-end forward (`L0..split-1` in `no_grad`, `L_split..end` in autograd) on `b_specs`."""
        B = len(b_specs)
        _, _, b_toks = batch_converter([(f"x_{i}", sp[0]) for i, sp in enumerate(b_specs)])
        b_toks = b_toks.to(device, non_blocking=True)

        padding_mask = b_toks.eq(self.esm_model.padding_idx)
        attn_pad_mask = padding_mask if bool(padding_mask.any().item()) else None

        amp_enabled = bool(use_bf16_autocast and str(device).startswith("cuda") and torch.cuda.is_bf16_supported())

        # Frozen prefix (`embed_tokens` + `layers[0 : split_idx]`): zero autograd graph needed
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                x = self.esm_model.embed_scale * self.esm_model.embed_tokens(b_toks)
                if self.esm_model.token_dropout:
                    x = x.masked_fill((b_toks == self.esm_model.mask_idx).unsqueeze(-1), 0.0)
                    mask_ratio_train = 0.15 * 0.8
                    src_lengths = (~padding_mask).sum(-1).clamp(min=1)
                    mask_ratio_obs = (b_toks == self.esm_model.mask_idx).sum(-1).to(x.dtype) / src_lengths
                    x = x * ((1.0 - mask_ratio_train) / (1.0 - mask_ratio_obs)[:, None, None]).to(x.dtype)
                if attn_pad_mask is not None:
                    x = x * (1 - padding_mask.unsqueeze(-1).type_as(x))
                x = x.transpose(0, 1)  # (T, B, E)
                r_mid_tbe: Optional[torch.Tensor] = None
                for li in range(0, self.split_idx):
                    x, _ = self.esm_model.layers[li](
                        x, self_attn_padding_mask=attn_pad_mask, need_head_weights=False
                    )
                    if li == self.mid_layer_0idx:
                        r_mid_tbe = x

        x = x.detach()
        use_ckpt = torch.is_grad_enabled()
        # Trainable upper trunk (`layers[split_idx : n_layers]` + `emb_layer_norm_after` + `lm_head`)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            for li in range(self.split_idx, len(self.esm_model.layers)):
                layer_mod = self.esm_model.layers[li]
                if use_ckpt:
                    x = torch.utils.checkpoint.checkpoint(
                        lambda h, _m=layer_mod: _m(h, self_attn_padding_mask=attn_pad_mask, need_head_weights=False)[0],
                        x,
                        use_reentrant=False,
                    )
                else:
                    x, _ = layer_mod(x, self_attn_padding_mask=attn_pad_mask, need_head_weights=False)
                if li == self.mid_layer_0idx:
                    r_mid_tbe = x
            assert r_mid_tbe is not None
            r24_full = r_mid_tbe.transpose(0, 1)  # (B, T, E)
            x_ln = self.esm_model.emb_layer_norm_after(x).transpose(0, 1)  # (B, T, E)
            logits_aa = self.esm_model.lm_head(x_ln).index_select(-1, self.esm_aa_tok_ids)

        lp20_full = F.log_softmax(logits_aa.float(), dim=-1)
        r24_f = r24_full.float()
        r33_f = x_ln.float()

        # Vectorized gather of trimmed interior slices `[tok_offset : tok_offset + L_i]`
        lens = [len(sp[1]) for sp in b_specs]
        L_max = max(1, max(lens))
        T_tot = r33_f.size(1)

        gather_idx = torch.zeros((B, L_max), dtype=torch.long)
        aa_mat = torch.zeros((B, L_max), dtype=torch.long)
        mask_mat = torch.zeros((B, L_max), dtype=torch.bool)
        for i, (_s_esm, s_int, tok_off) in enumerate(b_specs):
            L_i = len(s_int)
            if L_i > 0:
                pos = torch.arange(tok_off, tok_off + L_i, dtype=torch.long).clamp(max=T_tot - 1)
                gather_idx[i, :L_i] = pos
                aa_mat[i, :L_i] = torch.tensor([AA_TO_ID[ch] for ch in s_int], dtype=torch.long)
                mask_mat[i, :L_i] = True

        g_dev = gather_idx.to(device, non_blocking=True)
        aa_dev = aa_mat.to(device, non_blocking=True)
        mask_dev = mask_mat.to(device, non_blocking=True)

        t24_trim = torch.gather(r24_f, 1, g_dev.unsqueeze(-1).expand(-1, -1, r24_f.size(-1)))
        t33_trim = torch.gather(r33_f, 1, g_dev.unsqueeze(-1).expand(-1, -1, r33_f.size(-1)))
        lp20_trim = torch.gather(lp20_full, 1, g_dev.unsqueeze(-1).expand(-1, -1, 20))

        # Run head in pure fp32 for crisp quantile logsumexp & BCE stability
        x_tok, x_glob = self.prep(t24_trim, t33_trim, lp20_trim, aa_dev, mask_dev)
        s_seq, _, s_tok = self.head(x_tok, mask_dev, x_glob)
        lengths = mask_dev.sum(dim=1).clamp(min=1).float()
        s_tok_mean = (s_tok * mask_dev.float()).sum(dim=1) / lengths
        return s_seq, s_tok_mean


def train_esm2_lora_lpft(
    esm_model: nn.Module,
    alphabet: Any,
    prep: FullTokenPreprocessor,
    warm_head: FullPerTokenDetector,
    view_specs: Sequence[Tuple[str, str, int]],
    train_view_indices: np.ndarray,
    labels: np.ndarray,
    sample_weights: Optional[np.ndarray] = None,
    lora_start_1idx: int = 16,
    lora_end_1idx: int = 33,
    lora_r: int = 8,
    lora_alpha: float = 16.0,
    lora_dropout: float = 0.15,
    epochs: int = 5,
    micro_batch_size: int = 32,
    effective_batch_size: int = 256,
    lora_lr: float = 1.0e-4,
    head_lr: float = 5.0e-5,
    lora_wd: float = 0.05,
    head_wd: float = 0.02,
    global_drop_prob: float = 0.30,
    device: str = "cuda",
    seed: int = SEED,
    log_prefix: str = "",
) -> ESM2LoRADetector:
    """LP-FT Stage B: Fine-tune `L16..33` LoRA + warm-started `FullPerTokenDetector` head with length-bucketing."""
    torch.manual_seed(seed)
    if str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    rng = np.random.RandomState(seed)

    head_copy = FullPerTokenDetector(
        d_in=prep.d_tok,
        d_global=D_EMB,
        d_model=warm_head.d_model,
        n_heads=warm_head.n_heads,
        dropout=0.25,
        coord_drop=warm_head.coord_drop_prob,
    ).to(device)
    head_copy.load_state_dict({k: v.detach().clone() for k, v in warm_head.state_dict().items()}, strict=True)
    head_copy.global_drop_prob = float(global_drop_prob)

    lora_det = ESM2LoRADetector(
        esm_model=esm_model,
        alphabet=alphabet,
        prep=prep,
        head=head_copy,
        lora_start_1idx=lora_start_1idx,
        lora_end_1idx=lora_end_1idx,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
    ).to(device)

    lora_params = [p for m in lora_det.lora_modules for p in m.parameters() if p.requires_grad]
    head_params = [p for p in lora_det.head.parameters() if p.requires_grad]
    assert len(lora_params) > 0, "No trainable LoRA parameters found!"

    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": lora_lr, "weight_decay": lora_wd},
            {"params": head_params, "lr": head_lr, "weight_decay": head_wd},
        ]
    )

    N = len(train_view_indices)
    grad_accum = max(1, (effective_batch_size + micro_batch_size - 1) // micro_batch_size)
    micro_steps_per_ep = max(1, (N + micro_batch_size - 1) // micro_batch_size)
    opt_steps_per_ep = max(1, (micro_steps_per_ep + grad_accum - 1) // grad_accum)
    total_opt_steps = max(2, epochs * opt_steps_per_ep)
    warmup_steps = max(1, int(round(0.12 * total_opt_steps)))

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return 0.15 + 0.85 * float(step_idx + 1) / float(warmup_steps)
        prog = float(step_idx - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    y_arr = np.asarray(labels, dtype=np.float32)
    w_arr = np.asarray(sample_weights, dtype=np.float32) if sample_weights is not None else None
    batch_converter = alphabet.get_batch_converter()

    # Megabatch length-bucketing (`pool = 8 * micro_batch`) cuts attention padding waste ~2.5x while keeping SGD stochastic
    mega_size = micro_batch_size * 8
    esm_lens = np.array([len(view_specs[int(vi)][0]) for vi in train_view_indices], dtype=np.int32)

    lora_det.set_mode_train(True)
    for ep in range(epochs):
        t_ep = time.time()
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

            loss_seq = F.binary_cross_entropy_with_logits(s_seq, by, reduction="none")
            loss_tok = F.binary_cross_entropy_with_logits(s_tok_mean, by, reduction="none")
            per_ex = loss_seq + 0.25 * loss_tok
            if w_arr is not None:
                bw = torch.from_numpy(w_arr[sel]).to(device=device, dtype=torch.float32)
                loss = (per_ex * bw).sum() / bw.sum().clamp(min=1e-6)
            else:
                loss = per_ex.mean()

            ep_loss_sum += float(loss.detach().item())
            is_step_end = ((mb_i + 1) % grad_accum == 0) or (mb_i + 1 == n_mb)
            win_start = (mb_i // grad_accum) * grad_accum
            denom_acc = min(grad_accum, n_mb - win_start)
            (loss / float(denom_acc)).backward()

            if is_step_end:
                nn.utils.clip_grad_norm_(lora_params + head_params, 1.5)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

        if log_prefix:
            print(
                f"    {log_prefix} LoRA ep {ep + 1}/{epochs} | mean_loss={ep_loss_sum / max(1, n_mb):.4f} "
                f"| {time.time() - t_ep:.1f}s",
                flush=True,
            )

    lora_det.set_mode_train(False)
    return lora_det


@torch.no_grad()
def predict_esm2_lora(
    lora_det: ESM2LoRADetector,
    view_specs: Sequence[Tuple[str, str, int]],
    eval_view_indices: np.ndarray,
    device: str = "cuda",
    batch_size: int = 64,
) -> np.ndarray:
    """Length-sorted batched inference through `ESM2LoRADetector`."""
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
def predict_esm2_lora_wise(
    lora_det: ESM2LoRADetector,
    lp_head_sd: Dict[str, torch.Tensor],
    ft_head_sd: Dict[str, torch.Tensor],
    view_specs: Sequence[Tuple[str, str, int]],
    eval_view_indices: np.ndarray,
    wise_alpha: float = 0.5,
    device: str = "cuda",
    batch_size: int = 64,
) -> np.ndarray:
    """Evaluate WiSE-FT (`(1 - alpha) * LP + alpha * FT`) in weight space, then restore exact FT state."""
    a = float(wise_alpha)
    interp_sd = {
        k: ((1.0 - a) * lp_head_sd[k].to(device) + a * ft_head_sd[k].to(device))
        for k in ft_head_sd
    }
    lora_det.head.load_state_dict(interp_sd, strict=True)
    set_lora_scale_mult(lora_det.esm_model, a)
    try:
        preds = predict_esm2_lora(lora_det, view_specs, eval_view_indices, device=device, batch_size=batch_size)
    finally:
        lora_det.head.load_state_dict({k: v.to(device) for k, v in ft_head_sd.items()}, strict=True)
        set_lora_scale_mult(lora_det.esm_model, 1.0)
    return preds


# =============================================================================
# 5. Compact Checkpoint Serialization & Standalone `--predict-fasta` Inference
# =============================================================================

def save_v23_checkpoint(
    out_path: Path,
    variant: str,
    prep: FullTokenPreprocessor,
    head: FullPerTokenDetector,
    thresholds: Dict[str, float],
    metadata: Dict[str, Any],
    lora_state_dict: Optional[Dict[str, torch.Tensor]] = None,
    lora_config: Optional[Dict[str, Any]] = None,
    wise_scale_mult: float = 1.0,
) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": "v2.3",
        "variant": variant,
        "esm_model_name": "esm2_t33_650M_UR50D",
        "max_len": base.MAX_LEN,
        "trim_n": base.TRIM_N,
        "trim_c": base.TRIM_C,
        "trim_mode": "pre_esm",
        "strip_tags": True,
        "rope_buf_n": ROPE_BUF_N,
        "rope_buf_c": ROPE_BUF_C,
        "d_tok": prep.d_tok,
        "d_global": D_EMB,
        "d_model": head.d_model,
        "n_heads": head.n_heads,
        "coord_drop": head.coord_drop_prob,
        "preprocessor_state_dict": {k: v.detach().cpu().clone() for k, v in prep.state_dict().items()},
        "head_state_dict": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
        "lora_config": lora_config,
        "lora_state_dict": lora_state_dict,
        "lora_scale_mult": float(wise_scale_mult),
        "thresholds": dict(thresholds),
        "metadata": dict(metadata),
    }
    torch.save(payload, out_path)
    print(f"[saved] v2.3 checkpoint ({variant}) -> {out_path}", flush=True)


@torch.no_grad()
def score_fasta_with_v23_checkpoint(
    checkpoint_path: Path,
    fasta_path: Path,
    out_tsv: Optional[Path] = None,
    device: str = "cuda",
    batch_size: int = 64,
    esm_loader_fn: Any = None,
) -> List[Dict[str, Any]]:
    if esm_loader_fn is None:
        esm_loader_fn = _default_esm_loader

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    prep = FullTokenPreprocessor(d_emb=ckpt["d_global"], d_scal=D_SCAL).to(device)
    prep.load_state_dict(ckpt["preprocessor_state_dict"], strict=True)
    prep.eval()

    head = FullPerTokenDetector(
        d_in=ckpt["d_tok"],
        d_global=ckpt["d_global"],
        d_model=ckpt["d_model"],
        n_heads=ckpt["n_heads"],
        coord_drop=ckpt.get("coord_drop", 0.20),
    ).to(device)
    head.load_state_dict(ckpt["head_state_dict"], strict=True)
    head.eval()

    esm_model, alphabet = esm_loader_fn()
    esm_model = _cast_esm_backbone_cuda(patch_esm2_sdpa(esm_model), device)

    lcfg = ckpt.get("lora_config")
    lsd = ckpt.get("lora_state_dict")
    if lcfg and lsd:
        lora_det = ESM2LoRADetector(
            esm_model=esm_model,
            alphabet=alphabet,
            prep=prep,
            head=head,
            lora_start_1idx=lcfg["start_layer_1idx"],
            lora_end_1idx=lcfg["end_layer_1idx"],
            lora_r=lcfg["r"],
            lora_alpha=lcfg["alpha"],
            lora_dropout=0.0,
        ).to(device)
        load_lora_state_dict(lora_det.esm_model, lsd)
        set_lora_scale_mult(lora_det.esm_model, float(ckpt.get("lora_scale_mult", 1.0)))
    else:
        lora_det = ESM2LoRADetector(
            esm_model=esm_model,
            alphabet=alphabet,
            prep=prep,
            head=head,
            lora_start_1idx=len(esm_model.layers),
            lora_end_1idx=len(esm_model.layers),
            lora_r=1,
            lora_alpha=1.0,
            lora_dropout=0.0,
        ).to(device)
        set_lora_scale_mult(lora_det.esm_model, 0.0)

    recs = parse_fasta(fasta_path)
    specs = [
        base.prepare_esm_input(
            seq,
            trim_mode=ckpt.get("trim_mode", "pre_esm"),
            trim_n=ckpt.get("trim_n", base.TRIM_N),
            trim_c=ckpt.get("trim_c", base.TRIM_C),
            rope_buf_n=ckpt.get("rope_buf_n", ROPE_BUF_N),
            rope_buf_c=ckpt.get("rope_buf_c", ROPE_BUF_C),
            strip_tags=ckpt.get("strip_tags", True),
        )
        for _, seq in recs
    ]
    valid_idx = np.array([i for i, sp in enumerate(specs) if len(sp[1]) > 0], dtype=np.int64)
    logits = np.full(len(specs), np.nan, dtype=np.float32)
    if len(valid_idx) > 0:
        logits[valid_idx] = predict_esm2_lora(lora_det, specs, valid_idx, device=device, batch_size=batch_size)
    thr_1 = float(ckpt["thresholds"]["logit_1pct_fpr"])
    rows = []
    for i, (hdr, seq) in enumerate(recs):
        lg = float(logits[i])
        if math.isnan(lg):
            prob = float("nan")
            pred_flag = 0
        else:
            prob = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, lg))))
            pred_flag = int(lg > thr_1)
        rows.append(
            {
                "id": hdr.split()[0],
                "len": len(seq),
                "logit": lg,
                "prob": prob,
                "pred_1pct_fpr": pred_flag,
            }
        )
    if out_tsv is not None:
        out_p = Path(out_tsv)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        lines = ["id\tlen\tlogit\tprob\tpred_1pct_fpr"] + [
            f"{r['id']}\t{r['len']}\t{r['logit']:.5f}\t{r['prob']:.6f}\t{r['pred_1pct_fpr']}" for r in rows
        ]
        out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


# =============================================================================
# 6. Single-Split Worker Logic (Subprocess-Safe for Multi-GPU Parallelism)
# =============================================================================

V23_MODES: Tuple[str, ...] = (
    "trim",
    "v21_fused",
    "v22_posneg_scr",
    "full1280_posneg_scr",
    "lora_L16_33_r8",
    "lora_L16_33_wise",
)


def fit_and_eval_v23_split(
    raw_cache: base.RawTokenCache,
    full_store: Full1280TokenStore,
    embs_trim_all: np.ndarray,
    view_specs: Sequence[Tuple[str, str, int]],
    nat_global_idx: np.ndarray,
    nat_tr_local: np.ndarray,
    tr_global_base: np.ndarray,
    y_tr_base: np.ndarray,
    anchor_syn_global: np.ndarray,
    eval_global: np.ndarray,
    w55_elig_by_cell: Dict[str, Tuple[np.ndarray, int]],
    aux_nat_elig_by_stratum: Optional[Dict[str, Tuple[np.ndarray, int]]],
    forbidden_test_views: Optional[set[int]],
    args: argparse.Namespace,
    split_device: str,
    seed_offset: int = 0,
    label_tag: str = "Fold0",
    precomputed_nat_oob: Optional[np.ndarray] = None,
    precomputed_w55_oob: Optional[Dict[str, np.ndarray]] = None,
    precomputed_aux_nat_oob: Optional[Dict[str, np.ndarray]] = None,
    return_models: bool = False,
    esm_loader_fn: Any = None,
    display_device: Optional[str] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Leak-free fitting and evaluation of all 6 v2.3 modes on a single fold / LOAO / final split."""
    if esm_loader_fn is None:
        esm_loader_fn = _default_esm_loader
    disp_dev = display_device or split_device

    t_split = time.time()
    out_logits: Dict[str, np.ndarray] = {}
    tr_global, y_tr = base.augment_with_crop_views(tr_global_base, y_tr_base, raw_cache.crop_view_of)

    # 1. `trim` linear baseline
    if len(eval_global) > 0:
        sc_trim = StandardScaler().fit(embs_trim_all[tr_global])
        clf_trim = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs", random_state=SEED)
        clf_trim.fit(sc_trim.transform(embs_trim_all[tr_global]), y_tr)
        out_logits["trim"] = clf_trim.decision_function(sc_trim.transform(embs_trim_all[eval_global])).astype(np.float32)

    # Build 158d union tensor for `v21_fused`, OOB Wave-5.5 mining, and `v22_posneg_scr`
    nat_tr_global_c = nat_global_idx[nat_tr_local]
    extra_canon_parts: List[np.ndarray] = [nat_tr_global_c]
    for g_w, _cap_w in w55_elig_by_cell.values():
        if len(g_w) > 0:
            extra_canon_parts.append(g_w)
    if aux_nat_elig_by_stratum is not None:
        for g_n, _cap_n in aux_nat_elig_by_stratum.values():
            if len(g_n) > 0:
                extra_canon_parts.append(g_n)

    pool_canon = np.unique(np.concatenate(extra_canon_parts))
    pool_all_views, _ = base.augment_with_crop_views(
        pool_canon, np.zeros(len(pool_canon), dtype=np.float32), raw_cache.crop_view_of
    )
    if forbidden_test_views is not None:
        assert forbidden_test_views.isdisjoint(pool_all_views.tolist()), (
            f"{label_tag}: test view leaked into fold-local mining pool!"
        )
        assert forbidden_test_views.isdisjoint(tr_global.tolist()), (
            f"{label_tag}: test view leaked into fold-local training set!"
        )

    concat_u = np.concatenate([tr_global, eval_global, pool_all_views])
    _, first_pos = np.unique(concat_u, return_index=True)
    union_idx = concat_u[np.sort(first_pos)].astype(np.int64)

    slot_of_global = np.full(len(embs_trim_all), -1, dtype=np.int64)
    slot_of_global[union_idx] = np.arange(len(union_idx), dtype=np.int64)
    tr_slots_t = torch.tensor(slot_of_global[tr_global], device=split_device, dtype=torch.long)
    ev_slots_t = torch.tensor(slot_of_global[eval_global], device=split_device, dtype=torch.long)

    prep_158, union_tok, union_mask = base.fit_fold_preprocessor_and_build_tensors(
        raw_cache,
        nat_train_indices=nat_tr_local,
        embs_trim_all=embs_trim_all,
        train_all_indices=tr_global,
        target_indices=union_idx,
        device=split_device,
        seed=SEED,
    )
    emb_u_s = (torch.tensor(embs_trim_all[union_idx], device=split_device, dtype=torch.float32) - prep_158.emb_mean) / prep_158.emb_std

    # 2. `v21_fused` (`pertoken_fused` anchor baseline)
    net_v21 = base.train_pertoken_detector(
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
    if len(eval_global) > 0:
        out_logits["v21_fused"] = base.predict_logits(net_v21, union_tok, union_mask, emb_u_s, slots=ev_slots_t)

    # Leak-free Wave 5.5 `Pos+Neg` OOB mining (exact same split for `v22_posneg_scr`, `full1280`, and `lora`!)
    w55_split = base.mine_wave55_and_build_v22_split(
        union_tok=union_tok,
        union_mask=union_mask,
        union_glob=emb_u_s,
        slot_of_global=slot_of_global,
        nat_tr_global=nat_tr_global_c,
        anchor_syn_global=anchor_syn_global,
        net_teacher=net_v21,
        w55_elig_by_cell=w55_elig_by_cell,
        crop_view_of=raw_cache.crop_view_of,
        mine_margin=args.wave55_mine_margin,
        oob_epochs=args.oob_epochs,
        batch_size=args.train_batch_size,
        global_drop_prob=args.global_drop_prob,
        hard_nat_top_frac=args.hard_nat_top_frac,
        hard_nat_rel_weight=args.hard_nat_weight,
        precomputed_nat_oob=precomputed_nat_oob,
        precomputed_w55_oob=precomputed_w55_oob,
        aux_nat_elig_by_stratum=aux_nat_elig_by_stratum,
        precomputed_aux_nat_oob=precomputed_aux_nat_oob,
        posneg_rel_weight=args.posneg_nat_weight,
        seed=SEED + 500 + seed_offset,
    )

    if w55_split.posneg_slots is not None and w55_split.posneg_labels is not None and w55_split.posneg_weights is not None:
        pn_slots = w55_split.posneg_slots
        pn_labels = w55_split.posneg_labels
        pn_weights = w55_split.posneg_weights
    else:
        pn_slots = w55_split.slots
        pn_labels = w55_split.labels
        pn_weights = w55_split.weights

    pn_view_indices = union_idx[pn_slots]
    if forbidden_test_views is not None:
        assert forbidden_test_views.isdisjoint(pn_view_indices.tolist()), (
            f"{label_tag}: test view leaked into posneg mined split!"
        )

    # 3. `v22_posneg_scr` (158d 64-PC frozen)
    sl_pn_t = torch.tensor(pn_slots, device=split_device, dtype=torch.long)
    net_v22_pn = base.train_pertoken_detector(
        union_tok,
        union_mask,
        emb_u_s,
        pn_labels,
        epochs=args.epochs,
        batch_size=args.train_batch_size,
        global_drop_prob=args.global_drop_prob,
        seed=SEED + 810 + seed_offset,
        sample_weights=pn_weights,
        init_state_dict=None,
        train_slots=sl_pn_t,
    )
    if len(eval_global) > 0:
        out_logits["v22_posneg_scr"] = base.predict_logits(net_v22_pn, union_tok, union_mask, emb_u_s, slots=ev_slots_t)

    # Free 158d GPU union tensors before loading ESM-2 LoRA onto GPU!
    del union_tok, union_mask, emb_u_s, net_v21, net_v22_pn
    if str(split_device).startswith("cuda"):
        with torch.cuda.device(split_device):
            torch.cuda.empty_cache()

    # 4. `full1280_posneg_scr` (Frozen Full-1280d Control — exact same `pn_view_indices`, `pn_labels`, `pn_weights`)
    t_f1280 = time.time()
    prep_full = fit_full_preprocessor(
        store=full_store,
        nat_train_global_indices=nat_tr_global_c,
        embs_trim_all=embs_trim_all,
        train_all_indices=tr_global,
        device=split_device,
    )
    net_full1280 = train_full1280_frozen_detector(
        store=full_store,
        prep=prep_full,
        train_view_indices=pn_view_indices,
        labels=pn_labels,
        sample_weights=pn_weights,
        epochs=args.epochs,
        batch_size=args.train_batch_size,
        lr=args.full1280_lr,
        weight_decay=args.full1280_wd,
        global_drop_prob=args.global_drop_prob,
        coord_drop_prob=args.coord_drop_prob,
        device=split_device,
        seed=SEED + 1110 + seed_offset,
    )
    if len(eval_global) > 0:
        out_logits["full1280_posneg_scr"] = predict_full1280_frozen(
            net_full1280, prep_full, full_store, eval_global, device=split_device, batch_size=args.train_batch_size
        )
    lp_head_sd_cpu = {k: v.detach().cpu().clone() for k, v in net_full1280.state_dict().items()}
    print(
        f"  [{label_tag} on {disp_dev}] Fitted v21/v22 + full1280_frozen ({time.time() - t_f1280:.1f}s); "
        f"starting LP-FT LoRA L{args.lora_start_layer}-{args.lora_end_layer} (r={args.lora_r}, ep={args.lora_epochs})...",
        flush=True,
    )

    # 5 & 6. `lora_L16_33_r8` (LP-FT) & `lora_L16_33_wise` (WiSE-FT 0.5 interpolation)
    esm_model, alphabet = esm_loader_fn()
    esm_model = _cast_esm_backbone_cuda(patch_esm2_sdpa(esm_model), split_device)

    lora_det = train_esm2_lora_lpft(
        esm_model=esm_model,
        alphabet=alphabet,
        prep=prep_full,
        warm_head=net_full1280,
        view_specs=view_specs,
        train_view_indices=pn_view_indices,
        labels=pn_labels,
        sample_weights=pn_weights,
        lora_start_1idx=args.lora_start_layer,
        lora_end_1idx=args.lora_end_layer,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        epochs=args.lora_epochs,
        micro_batch_size=args.lora_micro_batch,
        effective_batch_size=args.train_batch_size,
        lora_lr=args.lora_lr,
        head_lr=args.lora_head_lr,
        global_drop_prob=args.global_drop_prob,
        device=split_device,
        seed=SEED + 1410 + seed_offset,
        log_prefix=f"[{label_tag} {disp_dev}]",
    )
    ft_head_sd_cpu = {k: v.detach().cpu().clone() for k, v in lora_det.head.state_dict().items()}
    lora_sd_cpu = extract_lora_state_dict(lora_det.esm_model)

    if len(eval_global) > 0:
        out_logits["lora_L16_33_r8"] = predict_esm2_lora(
            lora_det, view_specs, eval_global, device=split_device, batch_size=args.eval_batch_size
        )
        out_logits["lora_L16_33_wise"] = predict_esm2_lora_wise(
            lora_det,
            lp_head_sd=lp_head_sd_cpu,
            ft_head_sd=ft_head_sd_cpu,
            view_specs=view_specs,
            eval_view_indices=eval_global,
            wise_alpha=args.wise_alpha,
            device=split_device,
            batch_size=args.eval_batch_size,
        )

    meta: Dict[str, Any] = {
        "n_mined_syn": int(w55_split.n_mined_syn_canon),
        "n_mined_aux_nat": int(w55_split.n_mined_aux_nat_canon),
        "per_cell_mined": dict(w55_split.per_cell_mined),
        "per_stratum_mined_nat": dict(w55_split.per_stratum_mined_nat) if w55_split.per_stratum_mined_nat else None,
        "thr_oob_q99": float(w55_split.thr_oob_q99),
        "elapsed_sec": float(time.time() - t_split),
        "preprocessor_state_dict": {k: v.detach().cpu().clone() for k, v in prep_full.state_dict().items()},
        "full1280_head_state_dict": lp_head_sd_cpu,
        "lora_ft_head_state_dict": ft_head_sd_cpu,
        "lora_state_dict": lora_sd_cpu,
    }
    if return_models:
        meta["prep_full"] = prep_full.cpu()
        meta["net_full1280"] = net_full1280.cpu()
        meta["lora_head"] = lora_det.head.cpu()

    del lora_det, esm_model, net_full1280
    if str(split_device).startswith("cuda"):
        with torch.cuda.device(split_device):
            torch.cuda.empty_cache()

    print(
        f"  [{label_tag} on {disp_dev}] Completed all 6 modes in {meta['elapsed_sec']:.1f}s "
        f"(mined_syn={meta['n_mined_syn']}, mined_aux_nat={meta['n_mined_aux_nat']})",
        flush=True,
    )
    return out_logits, meta


# =============================================================================
# 7. Orchestrator: Multi-GPU Extraction -> Wave 1 & 2 Benchmark -> Checkpoints & Report
# =============================================================================

def run_v23_pipeline(args: argparse.Namespace, esm_loader_fn: Any = None) -> Dict[str, Any]:
    t_start = time.time()
    is_worker = bool(args.worker_task_json)

    nat_fasta_path = base.resolve_default_natural_fasta(args.natural_fasta)
    wave5_dir = Path(args.wave5_dir) if args.wave5_dir else None
    if wave5_dir is not None and not wave5_dir.is_absolute():
        wave5_dir = REPO_ROOT / wave5_dir
    wave55_dir = Path(args.wave55_dir) if args.wave55_dir else None
    if wave55_dir is not None and not wave55_dir.is_absolute():
        wave55_dir = REPO_ROOT / wave55_dir
    aux_nat_path = Path(args.aux_natural_fasta) if args.aux_natural_fasta else None
    if aux_nat_path is not None and not aux_nat_path.is_absolute():
        aux_nat_path = REPO_ROOT / aux_nat_path

    import contextlib
    import io as _io

    with (contextlib.redirect_stdout(_io.StringIO()) if is_worker else contextlib.nullcontext()):
        cells, nat = base.load_pertoken_benchmark_sequences(nat_fasta_path, wave5_dir=wave5_dir)
        clean_names = list(cells.keys())
        dropped_w3 = base.filter_wave3_near_nat_90(cells)
        n_clean_syn_check = sum(len(cells[n].seqs) for n in clean_names)
        print(
            f"[CleanPool] {len(clean_names)} clean synthetic cells "
            f"({n_clean_syn_check} seqs, dropped_w3={dropped_w3}) + {len(nat.seqs)} naturals"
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
            base.load_aux_natural_mining_pool(
                aux_nat_path, cap_per_stratum=args.aux_nat_cap_per_stratum, extra_seen=seen_plus_w55
            )
            if w55_pools
            else {}
        )
        aux_nat_strata_names = list(aux_nat_pools.keys())

    # Assemble global sequence array matching `train_pertoken_detector.py` layout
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
    n_total_syn_seqs = n_locked_benchmark - len(nat.seqs)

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
    w55_all_mine_global = (
        np.concatenate([w55_mine_offsets[c] for c in w55_cell_names if len(w55_mine_offsets[c]) > 0])
        if w55_cell_names
        else np.empty(0, dtype=np.int64)
    )

    aux_nat_offsets: Dict[str, np.ndarray] = {}
    for st_n in aux_nat_strata_names:
        ap = aux_nat_pools[st_n]
        aux_nat_offsets[st_n] = np.arange(cur, cur + len(ap.seqs), dtype=np.int64)
        all_seqs.extend(ap.seqs)
        cur += len(ap.seqs)
    aux_nat_all_global = (
        np.concatenate([aux_nat_offsets[st_n] for st_n in aux_nat_strata_names if len(aux_nat_offsets[st_n]) > 0])
        if aux_nat_strata_names
        else np.empty(0, dtype=np.int64)
    )

    N_FOLDS = int(args.n_folds)
    nat_folds = base.get_nat_folds(nat, n_folds=N_FOLDS, seed=SEED)
    syn_folds = base.per_cell_folds(cells, clean_names, n_folds=N_FOLDS, seed=SEED)
    strata = np.array(nat.strata)
    has_excised_domains = "Excised_Domains" in nat.stratum_indices

    raw_cache_dir = Path(args.raw_cache_dir)
    full_store_dir = Path(args.full_store_dir)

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

    def _execute_split_task(
        task_spec: Dict[str, Any],
        rc: base.RawTokenCache,
        fs: Full1280TokenStore,
        embs_arr: np.ndarray,
        vspecs: Sequence[Tuple[str, str, int]],
        run_args: argparse.Namespace,
        dev_w: str,
        disp_dev: str,
        out_npz: Path,
    ) -> None:
        kind = task_spec["kind"]
        crop_map = rc.crop_view_of
        if kind == "partb_fold":
            fi = int(task_spec["fold"])
            nat_tr, nat_te = nat_folds[fi]
            rng_f = np.random.RandomState(SEED + 7 * fi)
            tr_sub = {n: syn_folds[n][fi][0] for n in clean_names}
            syn_tr_global = base.sample_weighted_cell_indices(
                clean_names, cells, cell_global_offsets, 0, rng_f, subset_indices=tr_sub, sampling_mode="tiered", n_folds=N_FOLDS
            )
            tr_global = np.concatenate([syn_tr_global, nat_global_idx[nat_tr]])
            y_tr = np.r_[np.ones(len(syn_tr_global)), np.zeros(len(nat_tr))]

            syn_te_all_global = np.concatenate([cell_global_offsets[n][syn_folds[n][fi][1]] for n in clean_names])
            syn_te_crops = crop_map[syn_te_all_global][crop_map[syn_te_all_global] >= 0] if crop_map is not None else np.empty(0, dtype=np.int64)
            nat_te_crops = crop_map[nat_global_idx[nat_te]][crop_map[nat_global_idx[nat_te]] >= 0] if crop_map is not None else np.empty(0, dtype=np.int64)
            w55_ev_crops = crop_map[w55_all_eval_global][crop_map[w55_all_eval_global] >= 0] if (crop_map is not None and len(w55_all_eval_global) > 0) else np.empty(0, dtype=np.int64)

            forbidden_te = set(
                np.concatenate([syn_te_all_global, nat_global_idx[nat_te], syn_te_crops, nat_te_crops, w55_all_eval_global, w55_ev_crops]).tolist()
            )
            # Evaluate ONLY sequences actually consumed in Part-B / W5.5 / Crop / Nat-R2 metrics (~19.7k vs 52.2k)
            eval_and_tr = np.concatenate(
                [syn_te_all_global, nat_global_idx[nat_te], nat_global_idx[nat_tr], syn_te_crops, nat_te_crops, w55_all_eval_global]
            )
            w55_elig = {
                c: (w55_mine_offsets[c], max(1, int(round(w55_pools[c].mined_cap_full * (N_FOLDS - 1) / float(N_FOLDS)))))
                for c in w55_cell_names
            }
            aux_elig = (
                {
                    s: (aux_nat_offsets[s], max(1, int(round(aux_nat_pools[s].mined_cap_full * (N_FOLDS - 1) / float(N_FOLDS)))))
                    for s in aux_nat_strata_names
                }
                if aux_nat_pools
                else None
            )
            lg_dict, meta = fit_and_eval_v23_split(
                raw_cache=rc,
                full_store=fs,
                embs_trim_all=embs_arr,
                view_specs=vspecs,
                nat_global_idx=nat_global_idx,
                nat_tr_local=nat_tr,
                tr_global_base=tr_global,
                y_tr_base=y_tr,
                anchor_syn_global=syn_tr_global,
                eval_global=eval_and_tr,
                w55_elig_by_cell=w55_elig,
                aux_nat_elig_by_stratum=aux_elig,
                forbidden_test_views=forbidden_te,
                args=run_args,
                split_device=dev_w,
                seed_offset=fi,
                label_tag=f"PartB-Fold{fi}",
                esm_loader_fn=esm_loader_fn,
                display_device=disp_dev,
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
                tr_cells, cells, cell_global_offsets, 0, rng_l, subset_indices=tr_sub, sampling_mode="tiered", n_folds=N_FOLDS
            )
            tr_global = np.concatenate([syn_tr_global, nat_global_idx[nat_tr]])
            y_tr = np.r_[np.ones(len(syn_tr_global)), np.zeros(len(nat_tr))]
            syn_te_global = np.concatenate([cell_global_offsets[c][syn_folds[c][fi][1]] for c in te_cells])
            eval_global = np.concatenate([syn_te_global, nat_global_idx[nat_te]])

            held_all = np.concatenate([cell_global_offsets[c] for c in te_cells])
            held_crops = crop_map[held_all][crop_map[held_all] >= 0] if crop_map is not None else np.empty(0, dtype=np.int64)
            nat_te_crops = crop_map[nat_global_idx[nat_te]][crop_map[nat_global_idx[nat_te]] >= 0] if crop_map is not None else np.empty(0, dtype=np.int64)
            forbidden_l = set(np.concatenate([held_all, held_crops, nat_global_idx[nat_te], nat_te_crops]).tolist())

            w55_elig = {
                c: (w55_mine_offsets[c], max(1, int(round(w55_pools[c].mined_cap_full * (N_FOLDS - 1) / float(N_FOLDS)))))
                for c in w55_cell_names
                if w55_pools[c].arch != held_arch
            }
            aux_elig = (
                {
                    s: (aux_nat_offsets[s], max(1, int(round(aux_nat_pools[s].mined_cap_full * (N_FOLDS - 1) / float(N_FOLDS)))))
                    for s in aux_nat_strata_names
                }
                if aux_nat_pools
                else None
            )
            lg_dict, meta = fit_and_eval_v23_split(
                raw_cache=rc,
                full_store=fs,
                embs_trim_all=embs_arr,
                view_specs=vspecs,
                nat_global_idx=nat_global_idx,
                nat_tr_local=nat_tr,
                tr_global_base=tr_global,
                y_tr_base=y_tr,
                anchor_syn_global=syn_tr_global,
                eval_global=eval_global,
                w55_elig_by_cell=w55_elig,
                aux_nat_elig_by_stratum=aux_elig,
                forbidden_test_views=forbidden_l,
                args=run_args,
                split_device=dev_w,
                seed_offset=200 + fi,
                label_tag=f"MiniLOAO-{held_arch}",
                esm_loader_fn=esm_loader_fn,
                display_device=disp_dev,
            )
            for k_rm in ("preprocessor_state_dict", "full1280_head_state_dict", "lora_ft_head_state_dict", "lora_state_dict"):
                meta.pop(k_rm, None)
            torch.save({"logits": lg_dict, "meta": meta, "te_cells": te_cells}, out_npz)

        elif kind == "final_prod":
            rng_fin = np.random.RandomState(SEED + 999)
            syn_full = base.sample_weighted_cell_indices(
                clean_names, cells, cell_global_offsets, 0, rng_fin, subset_indices=None, sampling_mode="tiered", n_folds=N_FOLDS
            )
            full_tr = np.concatenate([syn_full, nat_global_idx])
            full_y = np.r_[np.ones(len(syn_full)), np.zeros(len(nat.seqs))]
            w55_full_elig = {c: (w55_mine_offsets[c], w55_pools[c].mined_cap_full) for c in w55_cell_names}
            aux_full_elig = {s: (aux_nat_offsets[s], aux_nat_pools[s].mined_cap_full) for s in aux_nat_strata_names} if aux_nat_pools else None

            _, meta = fit_and_eval_v23_split(
                raw_cache=rc,
                full_store=fs,
                embs_trim_all=embs_arr,
                view_specs=vspecs,
                nat_global_idx=nat_global_idx,
                nat_tr_local=np.arange(len(nat.seqs), dtype=np.int64),
                tr_global_base=full_tr,
                y_tr_base=full_y,
                anchor_syn_global=syn_full,
                eval_global=np.empty(0, dtype=np.int64),
                w55_elig_by_cell=w55_full_elig,
                aux_nat_elig_by_stratum=aux_full_elig,
                forbidden_test_views=None,
                args=run_args,
                split_device=dev_w,
                seed_offset=999,
                label_tag="FinalProd",
                esm_loader_fn=esm_loader_fn,
                display_device=disp_dev,
            )
            torch.save({"meta": meta, "n_anchor_syn": int(len(syn_full))}, out_npz)
        else:
            raise ValueError(f"Unknown worker task kind={kind!r}")

    # Worker subprocess branch: attach to pre-extracted `RawTokenCache` + `Full1280TokenStore` via mmap!
    if is_worker:
        loaded_pair = base.load_raw_token_cache_dir(raw_cache_dir, sig=None, load_s_int=False)
        if loaded_pair is None:
            raise RuntimeError(f"Worker failed to load RawTokenCache from {raw_cache_dir}")
        raw_cache, embs_trim_all = loaded_pair
        view_specs, _ = base.plan_two_view_inputs(
            all_seqs, trim_mode="pre_esm", crop_jitter_prob=args.crop_jitter_prob, seed=SEED, strip_tags=True
        )
        full_store = Full1280TokenStore.open_existing(full_store_dir)
        task_spec = json.loads(Path(args.worker_task_json).read_text(encoding="utf-8"))
        dev_w = str(task_spec["device"])
        disp_dev = str(task_spec.get("display_device") or dev_w)
        out_npz = Path(task_spec["out_npz"])
        _execute_split_task(task_spec, raw_cache, full_store, embs_trim_all, view_specs, args, dev_w, disp_dev, out_npz)
        return {}

    # -------------------------------------------------------------------------
    # Coordinator Process: Extract Caches Once -> Dispatch Parallel GPU Tasks
    # -------------------------------------------------------------------------
    print(
        f"=== PerTokenDetector v2.3 BENCHMARK: Frozen-158d (v2.2) vs Frozen-Full1280d Control vs LoRA L{args.lora_start_layer}-{args.lora_end_layer} "
        f"(extract_gpus={extract_devs}, worker_slots={worker_slots}) ===",
        flush=True,
    )
    indist_idx = nat.stratum_indices.get("Pre2021_InDist")
    raw_cache, full_store, embs_trim_all, view_specs = extract_v23_caches(
        all_seqs=all_seqs,
        n_naturals=len(nat.seqs),
        store_dir=full_store_dir,
        esm_loader_fn=esm_loader_fn,
        devices=extract_devs,
        batch_size=args.extract_batch_size,
        crop_jitter_prob=args.crop_jitter_prob,
        indist_nat_indices=indist_idx,
        strip_tags=True,
    )
    coord_crop_map = raw_cache.crop_view_of.copy() if raw_cache.crop_view_of is not None else None
    use_subprocs = bool(args.force_subproc_workers) or ((len(worker_slots) > 1) and (esm_loader_fn is None))
    if use_subprocs:
        h_sig = hashlib.sha256()
        h_sig.update(f"v23|{len(all_seqs)}|{len(nat.seqs)}|{args.crop_jitter_prob:.4f}".encode("utf-8"))
        if all_seqs:
            h_sig.update(all_seqs[0].encode("ascii", errors="ignore"))
            h_sig.update(all_seqs[-1].encode("ascii", errors="ignore"))
        cache_sig = h_sig.hexdigest()[:24]
        if raw_cache_dir.exists():
            shutil.rmtree(raw_cache_dir)
        base.save_raw_token_cache_dir(raw_cache_dir, cache_sig, raw_cache, embs_trim_all)
        # Release 30.3 GiB coordinator RawTokenCache before spawning mmap worker subprocesses
        del raw_cache
        gc.collect()

    work_dir = full_store_dir / "_worker_tasks"
    work_dir.mkdir(parents=True, exist_ok=True)

    mini_arches = (
        []
        if args.skip_loao
        else [a.strip() for a in args.mini_loao_archs.split(",") if a.strip()]
    )
    avail_arches = sorted({cells[n].spec.arch for n in clean_names})
    mini_arches = [a for a in mini_arches if a in avail_arches]

    # Build task queue: 5 Part-B folds (priority first), FinalProd, and Mini-LOAO architectures
    all_tasks: List[Dict[str, Any]] = []
    for fi in range(N_FOLDS):
        all_tasks.append({"kind": "partb_fold", "fold": fi, "name": f"partb_fold_{fi}"})
    if not args.skip_final_prod:
        all_tasks.append({"kind": "final_prod", "name": "final_prod"})
    for arch_s in mini_arches:
        all_tasks.append({"kind": "mini_loao", "arch": arch_s, "fold": 0, "name": f"loao_{arch_s}"})

    print(
        f"\n[Schedule] Running {len(all_tasks)} tasks ({N_FOLDS} Part-B folds"
        f"{' + FinalProd' if not args.skip_final_prod else ''}"
        f"{f' + {len(mini_arches)} Mini-LOAO ({mini_arches})' if mini_arches else ''}) across {worker_slots}...",
        flush=True,
    )

    task_outputs: Dict[str, Path] = {}
    if use_subprocs:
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
                    phys_gpu = dev_s.split(":", 1)[1]
                    sub_env["CUDA_VISIBLE_DEVICES"] = phys_gpu
                    inner_dev = "cuda:0"
                else:
                    inner_dev = dev_s
                spec_payload = {**tsk, "device": inner_dev, "display_device": dev_s, "out_npz": str(t_out)}
                t_json.write_text(json.dumps(spec_payload), encoding="utf-8")
                cmd = [
                    sys.executable,
                    "-u",
                    str(Path(__file__).resolve()),
                    "--natural-fasta",
                    str(nat_fasta_path),
                    "--raw-cache-dir",
                    str(raw_cache_dir),
                    "--full-store-dir",
                    str(full_store_dir),
                    "--crop-jitter-prob",
                    str(args.crop_jitter_prob),
                    "--global-drop-prob",
                    str(args.global_drop_prob),
                    "--coord-drop-prob",
                    str(args.coord_drop_prob),
                    "--wave55-holdout-frac",
                    str(args.wave55_holdout_frac),
                    "--wave55-mine-margin",
                    str(args.wave55_mine_margin),
                    "--aux-nat-cap-per-stratum",
                    str(args.aux_nat_cap_per_stratum),
                    "--hard-nat-top-frac",
                    str(args.hard_nat_top_frac),
                    "--hard-nat-weight",
                    str(args.hard_nat_weight),
                    "--posneg-nat-weight",
                    str(args.posneg_nat_weight),
                    "--full1280-lr",
                    str(args.full1280_lr),
                    "--full1280-wd",
                    str(args.full1280_wd),
                    "--n-folds",
                    str(N_FOLDS),
                    "--epochs",
                    str(args.epochs),
                    "--oob-epochs",
                    str(args.oob_epochs),
                    "--train-batch-size",
                    str(args.train_batch_size),
                    "--eval-batch-size",
                    str(args.eval_batch_size),
                    "--lora-start-layer",
                    str(args.lora_start_layer),
                    "--lora-end-layer",
                    str(args.lora_end_layer),
                    "--lora-r",
                    str(args.lora_r),
                    "--lora-alpha",
                    str(args.lora_alpha),
                    "--lora-dropout",
                    str(args.lora_dropout),
                    "--lora-epochs",
                    str(args.lora_epochs),
                    "--lora-micro-batch",
                    str(args.lora_micro_batch),
                    "--lora-lr",
                    str(args.lora_lr),
                    "--lora-head-lr",
                    str(args.lora_head_lr),
                    "--wise-alpha",
                    str(args.wise_alpha),
                    "--worker-task-json",
                    str(t_json),
                ]
                if wave5_dir is not None:
                    cmd.extend(["--wave5-dir", str(wave5_dir)])
                if wave55_dir is not None:
                    cmd.extend(["--wave55-dir", str(wave55_dir)])
                if aux_nat_path is not None:
                    cmd.extend(["--aux-natural-fasta", str(aux_nat_path)])
                proc = subprocess.run(cmd, env=sub_env)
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
        # In-process execution (single GPU or unit-test synthetic ESM loader)
        dev0 = worker_slots[0]
        for tsk in all_tasks:
            tname = tsk["name"]
            t_out = work_dir / f"{tname}.pt"
            _execute_split_task(tsk, raw_cache, full_store, embs_trim_all, view_specs, args, dev0, dev0, t_out)
            task_outputs[tname] = t_out

    # -------------------------------------------------------------------------
    # Aggregate 5-Fold Part B, Wave-5.5 Stress-Test, Subgroup FPR & Z-Match
    # -------------------------------------------------------------------------
    s_int_locked = [view_specs[i][1] for i in range(n_locked_benchmark)]
    Z_trim_all = base.compute_z24_features(s_int_locked, embs_trim_all[:n_locked_benchmark])

    res_b: Dict[str, Dict[str, List[float]]] = {m: defaultdict(list) for m in V23_MODES}
    res_b_cells: Dict[str, Dict[str, Dict[str, List[float]]]] = {
        c: {m: defaultdict(list) for m in V23_MODES} for c in clean_names
    }
    res_w55_cells: Dict[str, Dict[str, Dict[str, List[float]]]] = {
        c: {m: defaultdict(list) for m in V23_MODES} for c in w55_cell_names
    }

    oof_logits: Dict[str, np.ndarray] = {
        m: np.full(n_locked_benchmark, np.nan, dtype=np.float32) for m in V23_MODES
    }
    oof_fold_thr: Dict[str, np.ndarray] = {
        m: np.full(n_locked_benchmark, np.nan, dtype=np.float32) for m in V23_MODES
    }
    oof_fold_idx = np.full(n_locked_benchmark, -1, dtype=np.int32)
    w55_ens_logits: Dict[str, np.ndarray] = {
        m: np.zeros(len(w55_all_eval_global), dtype=np.float32) for m in V23_MODES
    }
    fold_ckpt_entries: List[Dict[str, Any]] = []

    w55_eval_slices: List[Tuple[str, int, int]] = []
    cur_we = 0
    for cname in w55_cell_names:
        k_e = len(w55_eval_offsets[cname])
        if k_e > 0:
            w55_eval_slices.append((cname, cur_we, cur_we + k_e))
            cur_we += k_e

    for fi in range(N_FOLDS):
        fold_payload = torch.load(task_outputs[f"partb_fold_{fi}"], map_location="cpu", weights_only=False)
        all_lg = fold_payload["logits"]
        fold_meta = fold_payload["meta"]

        nat_tr, nat_te = nat_folds[fi]
        rng_f = np.random.RandomState(SEED + 7 * fi)
        tr_sub = {n: syn_folds[n][fi][0] for n in clean_names}
        syn_tr_global = base.sample_weighted_cell_indices(
            clean_names, cells, cell_global_offsets, 0, rng_f, subset_indices=tr_sub, sampling_mode="tiered", n_folds=N_FOLDS
        )
        tr_global = np.concatenate([syn_tr_global, nat_global_idx[nat_tr]])
        y_tr = np.r_[np.ones(len(syn_tr_global)), np.zeros(len(nat_tr))]
        nat_m_tr = y_tr == 0

        cell_te_globals = []
        cell_slices = []
        cur_c = 0
        for n in clean_names:
            te_local = syn_folds[n][fi][1]
            g_arr = cell_global_offsets[n][te_local]
            cell_te_globals.append(g_arr)
            cell_slices.append((n, cur_c, cur_c + len(g_arr), te_local))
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

        for m in V23_MODES:
            lg_ev = all_lg[m][:n_eval_tot]
            lg_nat_tr = all_lg[m][n_eval_tot : n_eval_tot + n_nat_tr]
            lg_syn_crop = all_lg[m][n_eval_tot + n_nat_tr : n_eval_tot + n_nat_tr + n_syn_crop]
            lg_nat_crop = all_lg[m][n_eval_tot + n_nat_tr + n_syn_crop : w55_ev_st]
            lg_w55_ev = all_lg[m][w55_ev_st : w55_ev_st + n_w55_ev] if n_w55_ev > 0 else np.empty(0, dtype=np.float32)

            syn_s = lg_ev[:n_syn_eval]
            nat_s = lg_ev[n_syn_eval:]
            thr_pool = float(np.quantile(nat_s, 0.99))
            oof_logits[m][ev_canon_global] = lg_ev
            oof_fold_thr[m][ev_canon_global] = thr_pool
            if n_w55_ev > 0:
                w55_ens_logits[m] += lg_w55_ev / float(N_FOLDS)

            strat_s = {st: nat_s[te_strata == st] for st in np.unique(te_strata)}
            thr_indist = float(np.quantile(strat_s["Pre2021_InDist"], 0.99)) if "Pre2021_InDist" in strat_s else thr_pool
            thr_post = float(np.quantile(strat_s["Post2021_Temporal"], 0.99)) if "Post2021_Temporal" in strat_s else thr_pool
            thr_dark = float(np.quantile(strat_s["DarkMatter_Metagenomic"], 0.99)) if "DarkMatter_Metagenomic" in strat_s else thr_pool
            thr_dom = float(np.quantile(strat_s["Excised_Domains"], 0.99)) if "Excised_Domains" in strat_s else float("nan")
            nat_9k_m = np.isin(te_strata, ["Pre2021_InDist", "Post2021_Temporal", "DarkMatter_Metagenomic"])
            thr_pool9k = float(np.quantile(nat_s[nat_9k_m], 0.99)) if np.any(nat_9k_m) else thr_pool

            res_b[m]["fold_q99_pool"].append(thr_pool)
            res_b[m]["tpr_1pct_pool"].append(float(np.mean(syn_s > thr_pool)))
            res_b[m]["tpr_1pct_pool9k"].append(float(np.mean(syn_s > thr_pool9k)))
            res_b[m]["tpr_1pct_indist"].append(float(np.mean(syn_s > thr_indist)))
            res_b[m]["tpr_1pct_post"].append(float(np.mean(syn_s > thr_post)))
            res_b[m]["tpr_1pct_dark"].append(float(np.mean(syn_s > thr_dark)))
            res_b[m]["tpr_1pct_domains"].append(float(np.mean(syn_s > thr_dom)) if not np.isnan(thr_dom) else float("nan"))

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

            n_bal = rng_f.choice(len(nat_s), min(len(syn_s), len(nat_s)), replace=False)
            y_bal = np.r_[np.ones(len(syn_s)), np.zeros(len(n_bal))]
            res_b[m]["auroc"].append(float(roc_auc_score(y_bal, np.r_[syn_s, nat_s[n_bal]])))
            res_b[m]["pauroc_2pct"].append(float(roc_auc_score(np.r_[np.ones(len(syn_s)), np.zeros(len(nat_s))], np.r_[syn_s, nat_s], max_fpr=0.02)))

            c_auroc, c_pool, c_indist, c_post, c_dark, c_dom = [], [], [], [], [], []
            v1_parts = []
            for cname, st_c, en_c, te_local in cell_slices:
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
                v1_cnt = cells[cname].v1_count
                if v1_cnt > 0 and np.any(te_local < v1_cnt):
                    v1_parts.append(lg_c[te_local < v1_cnt])

            res_b[m]["cell_bal_auroc"].append(float(np.mean(c_auroc)))
            res_b[m]["cell_bal_tpr_1pct_pool"].append(float(np.mean(c_pool)))
            res_b[m]["cell_bal_tpr_1pct_indist"].append(float(np.mean(c_indist)))
            res_b[m]["cell_bal_tpr_1pct_post"].append(float(np.mean(c_post)))
            res_b[m]["cell_bal_tpr_1pct_dark"].append(float(np.mean(c_dark)))
            res_b[m]["cell_bal_tpr_1pct_domains"].append(float(np.nanmean(c_dom)) if np.any(~np.isnan(c_dom)) else float("nan"))

            if v1_parts:
                syn_v1_s = np.concatenate(v1_parts)
                res_b[m]["v1_27_tpr_1pct_pool"].append(float(np.mean(syn_v1_s > thr_pool)))
                res_b[m]["v1_27_tpr_1pct_indist"].append(float(np.mean(syn_v1_s > thr_indist)))

            res_b[m]["z_matched_auroc"].append(float(roc_auc_score(y_matched, np.r_[syn_s[matched_syn], nat_s])))
            reg_oos = Ridge(alpha=10.0).fit(Z_tr_s[nat_m_tr], lg_nat_tr)
            res_b[m]["oos_r2_nat"].append(float(r2_score(nat_s, reg_oos.predict(Z_nat_te_s))))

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

        fold_ckpt_entries.append(
            {
                "fold": fi,
                "preprocessor_state_dict": fold_meta["preprocessor_state_dict"],
                "full1280_head_state_dict": fold_meta["full1280_head_state_dict"],
                "lora_ft_head_state_dict": fold_meta["lora_ft_head_state_dict"],
                "lora_state_dict": fold_meta["lora_state_dict"],
                "test_nat_q99_lora": float(res_b["lora_L16_33_r8"]["fold_q99_pool"][-1]),
                "test_nat_q99_wise": float(res_b["lora_L16_33_wise"]["fold_q99_pool"][-1]),
            }
        )

    # Aggregate Mini-LOAO results (if run)
    mini_loao_res: Dict[str, Dict[str, Dict[str, float]]] = {}
    for arch_s in mini_arches:
        lp = torch.load(task_outputs[f"loao_{arch_s}"], map_location="cpu", weights_only=False)
        lg_l = lp["logits"]
        te_cells = lp["te_cells"]
        nat_te0 = nat_folds[0][1]
        n_syn_l = sum(len(syn_folds[c][0][1]) for c in te_cells)
        mini_loao_res[arch_s] = {}
        for m in V23_MODES:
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
            mini_loao_res[arch_s][m] = {
                "auroc": float(np.mean(c_aucs)),
                "tpr_1pct_pool": float(np.mean(c_tprs)),
            }

    # Compute OOF thresholds & Save Production Checkpoints
    def _nat_thresholds_for(mode_s: str) -> Dict[str, float]:
        nat_lg = oof_logits[mode_s][nat_global_idx]
        th = {
            "logit_1pct_fpr": float(np.quantile(nat_lg, 0.99)),
            "logit_0p5pct_fpr": float(np.quantile(nat_lg, 0.995)),
        }
        if "Pre2021_InDist" in nat.stratum_indices:
            th["logit_1pct_fpr_indist"] = float(np.quantile(nat_lg[strata == "Pre2021_InDist"], 0.99))
        if "DarkMatter_Metagenomic" in nat.stratum_indices:
            th["logit_1pct_fpr_darkmatter"] = float(np.quantile(nat_lg[strata == "DarkMatter_Metagenomic"], 0.99))
        if has_excised_domains:
            m9 = np.isin(strata, ["Pre2021_InDist", "Post2021_Temporal", "DarkMatter_Metagenomic"])
            th["logit_1pct_fpr_pool9k"] = float(np.quantile(nat_lg[m9], 0.99))
            th["logit_1pct_fpr_domains"] = float(np.quantile(nat_lg[strata == "Excised_Domains"], 0.99))
        return th

    winner_mode = "lora_L16_33_r8"
    cand_modes = ("full1280_posneg_scr", "lora_L16_33_r8", "lora_L16_33_wise")
    scored_v23 = []
    for cm in cand_modes:
        cb_p = float(np.mean(res_b[cm]["cell_bal_tpr_1pct_pool"]))
        dm_f = float(np.nanmean(res_b[cm]["fpr_dark_at_indist1"]))
        ex_f = float(np.nanmean(res_b[cm]["fpr_domains_at_indist1"]))
        ok_f = (np.isnan(dm_f) or dm_f <= 0.025) and (np.isnan(ex_f) or ex_f <= 0.025)
        scored_v23.append(((1 if ok_f else 0, cb_p), cm))
    scored_v23.sort(key=lambda x: x[0], reverse=True)
    winner_mode = scored_v23[0][1]

    ckpt_out = Path(args.checkpoint_out)
    lora_cfg = {
        "start_layer_1idx": int(args.lora_start_layer),
        "end_layer_1idx": int(args.lora_end_layer),
        "r": int(args.lora_r),
        "alpha": float(args.lora_alpha),
        "dropout": float(args.lora_dropout),
    }

    if not args.skip_final_prod and "final_prod" in task_outputs:
        fp = torch.load(task_outputs["final_prod"], map_location="cpu", weights_only=False)
        fmeta = fp["meta"]
        prep_fin = FullTokenPreprocessor()
        prep_fin.load_state_dict(fmeta["preprocessor_state_dict"], strict=True)
        head_lp_fin = FullPerTokenDetector(coord_drop=args.coord_drop_prob)
        head_lp_fin.load_state_dict(fmeta["full1280_head_state_dict"], strict=True)
        head_ft_fin = FullPerTokenDetector(coord_drop=args.coord_drop_prob)
        head_ft_fin.load_state_dict(fmeta["lora_ft_head_state_dict"], strict=True)
        head_wise_fin = FullPerTokenDetector(coord_drop=args.coord_drop_prob)
        a_w = float(args.wise_alpha)
        head_wise_fin.load_state_dict(
            {
                k: (1.0 - a_w) * fmeta["full1280_head_state_dict"][k] + a_w * fmeta["lora_ft_head_state_dict"][k]
                for k in fmeta["lora_ft_head_state_dict"]
            },
            strict=True,
        )

        common_meta = {
            "n_clean_cells": len(clean_names),
            "n_naturals": len(nat.seqs),
            "n_anchor_syn_seqs": fp["n_anchor_syn"],
            "n_mined_syn_seqs": fmeta["n_mined_syn"],
            "n_mined_aux_nat_seqs": fmeta["n_mined_aux_nat"],
            "lora_config": lora_cfg,
        }
        full1280_path = ckpt_out.with_name(f"{ckpt_out.stem}_full1280{ckpt_out.suffix}")
        lora_path = ckpt_out.with_name(f"{ckpt_out.stem}_lora{ckpt_out.suffix}")
        wise_path = ckpt_out.with_name(f"{ckpt_out.stem}_lora_wise{ckpt_out.suffix}")

        save_v23_checkpoint(
            full1280_path, "full1280_posneg_scr", prep_fin, head_lp_fin,
            thresholds=_nat_thresholds_for("full1280_posneg_scr"),
            metadata={**common_meta, "cell_bal_tpr_1pct_pool_5fold": float(np.mean(res_b["full1280_posneg_scr"]["cell_bal_tpr_1pct_pool"]))},
            lora_state_dict=None, lora_config=None,
        )
        save_v23_checkpoint(
            lora_path, "lora_L16_33_r8", prep_fin, head_ft_fin,
            thresholds=_nat_thresholds_for("lora_L16_33_r8"),
            metadata={**common_meta, "cell_bal_tpr_1pct_pool_5fold": float(np.mean(res_b["lora_L16_33_r8"]["cell_bal_tpr_1pct_pool"]))},
            lora_state_dict=fmeta["lora_state_dict"], lora_config=lora_cfg, wise_scale_mult=1.0,
        )
        save_v23_checkpoint(
            wise_path, "lora_L16_33_wise", prep_fin, head_wise_fin,
            thresholds=_nat_thresholds_for("lora_L16_33_wise"),
            metadata={**common_meta, "cell_bal_tpr_1pct_pool_5fold": float(np.mean(res_b["lora_L16_33_wise"]["cell_bal_tpr_1pct_pool"]))},
            lora_state_dict=fmeta["lora_state_dict"], lora_config=lora_cfg, wise_scale_mult=a_w,
        )
        win_src = {"full1280_posneg_scr": full1280_path, "lora_L16_33_r8": lora_path, "lora_L16_33_wise": wise_path}[winner_mode]
        shutil.copy2(win_src, ckpt_out)
        print(f"[Select v2.3 Winner] Selected `{winner_mode}` -> {ckpt_out}", flush=True)

    if args.fold_checkpoints_out:
        f_out = Path(args.fold_checkpoints_out)
        f_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format_version": "v2.3_folds",
                "selected_winner": winner_mode,
                "lora_config": lora_cfg,
                "wise_alpha": float(args.wise_alpha),
                "folds": fold_ckpt_entries,
            },
            f_out,
        )
        print(f"[saved] 5-fold v2.3 ensemble checkpoints -> {f_out}", flush=True)

    # Write OOF predictions TSV
    if args.oof_out:
        oof_p = Path(args.oof_out)
        oof_p.parent.mkdir(parents=True, exist_ok=True)
        m_cols = []
        for m in V23_MODES:
            m_cols.extend([f"logit_{m}", f"fold_thr_1pct_{m}", f"pred_1pct_{m}"])
        hdr = ["kind", "source", "arch", "conditioning", "local_idx", "global_idx", "fold", "raw_len", "int_len"] + m_cols
        lines = ["\t".join(hdr)]

        def _row(kind_s: str, src_s: str, arch_s: str, cond_s: str, loc_i: int, gi: int) -> str:
            vals = [
                kind_s, src_s, arch_s, cond_s, str(loc_i), str(gi), str(int(oof_fold_idx[gi])),
                str(len(all_seqs[gi])), str(len(view_specs[gi][1])),
            ]
            for m in V23_MODES:
                lg = float(oof_logits[m][gi])
                th = float(oof_fold_thr[m][gi])
                pr = int(not math.isnan(lg) and not math.isnan(th) and lg > th)
                vals.extend([f"{lg:.5f}", f"{th:.5f}", str(pr)])
            return "\t".join(vals)

        for li in range(len(nat.seqs)):
            lines.append(_row("natural", nat.strata[li], "Natural", "natural", li, int(nat_global_idx[li])))
        for cname in clean_names:
            sp = cells[cname].spec
            offs = cell_global_offsets[cname]
            for li, gi in enumerate(offs):
                lines.append(_row("synthetic", cname, sp.arch, sp.conditioning, li, int(gi)))
        oof_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[written] OOF predictions ({len(lines) - 1} rows) -> {oof_p}", flush=True)

    if args.w55_stress_out and len(w55_all_eval_global) > 0 and w55_eval_slices:
        w55_p = Path(args.w55_stress_out)
        w55_p.parent.mkdir(parents=True, exist_ok=True)
        w_hdr = ["cell", "arch", "conditioning", "local_idx", "global_idx", "raw_len", "int_len"] + [
            f"ens_logit_{m}" for m in V23_MODES
        ]
        w_lines = ["\t".join(w_hdr)]
        for cname, st_we, en_we in w55_eval_slices:
            wp = w55_pools[cname]
            e_offs = w55_eval_offsets[cname]
            for k_i, gi in enumerate(e_offs):
                pos_we = st_we + k_i
                row_w = [
                    cname, wp.arch, wp.conditioning, str(k_i), str(int(gi)),
                    str(len(all_seqs[int(gi)])), str(len(view_specs[int(gi)][1])),
                ] + [f"{float(w55_ens_logits[m][pos_we]):.5f}" for m in V23_MODES]
                w_lines.append("\t".join(row_w))
        w55_p.write_text("\n".join(w_lines) + "\n", encoding="utf-8")
        print(f"[written] Wave-5.5 unseen stress-eval predictions ({len(w_lines) - 1} rows) -> {w55_p}", flush=True)

    # Format Comprehensive Report
    def mv(m: str, k: str) -> float:
        arr = np.asarray(res_b[m].get(k, []), dtype=np.float64)
        if arr.size == 0 or bool(np.all(np.isnan(arr))):
            return float("nan")
        return float(np.nanmean(arr))

    def fpct(v: float, w: int = 7) -> str:
        return f"{'n/a':>{w}}" if math.isnan(v) else f"{v * 100:{w - 1}.1f}%"

    rep: List[str] = []
    rep.append("=" * 150)
    rep.append(
        f"PER-TOKEN DETECTOR v2.3 REPORT: FROZEN 64-PC (v2.2) vs. FROZEN FULL-1280D CONTROL vs. ESM-2 LoRA L{args.lora_start_layer}-{args.lora_end_layer}"
    )
    rep.append("=" * 150)
    rep.append(
        f"  Protocol: trim_mode=pre_esm (N-10/C-5, RoPE=(2,2), strip_tags=True), crop_jitter={args.crop_jitter_prob}, "
        f"LoRA=L{args.lora_start_layer}-{args.lora_end_layer} (r={args.lora_r}, alpha={args.lora_alpha}, drop={args.lora_dropout}, "
        f"ep={args.lora_epochs}, lr={args.lora_lr}, head_lr={args.lora_head_lr}, WiSE={args.wise_alpha})"
    )
    rep.append(
        f"  Dataset : {nat_fasta_path.name} ({len(nat.seqs)} nat), {len(clean_names)} clean cells ({n_total_syn_seqs} syn), "
        f"Wave-5.5 ({len(w55_all_mine_global)} mine + {len(w55_all_eval_global)} stress_eval), AuxNat={len(aux_nat_all_global)} | Winner={winner_mode}"
    )
    rep.append("")
    rep.append("1. HEADLINE PART B: CELL-BALANCED (31 CELLS) & POOLED OPERATING POINTS (5-FOLD CV):")
    rep.append(
        f"  {'Mode':<20} | {'CB AUROC':>8} | {'pAUC@2%':>7} | {'CB@1%Pool':>9} | {'FoldSD':>6} | {'CB@1%InD':>8} | "
        f"{'CB@1%Post':>9} | {'CB@1%Dark':>9} | {'CB@1%Dom':>8} | {'Z-Match':>7} | {'Nat R2':>7}"
    )
    rep.append("  " + "-" * 124)
    for m in V23_MODES:
        fsd = float(np.std(res_b[m]["cell_bal_tpr_1pct_pool"])) * 100.0
        rep.append(
            f"  {m:<20} | {mv(m,'cell_bal_auroc'):8.3f} | {mv(m,'pauroc_2pct'):7.4f} | "
            f"{mv(m,'cell_bal_tpr_1pct_pool')*100:8.2f}% | {fsd:5.2f}% | "
            f"{mv(m,'cell_bal_tpr_1pct_indist')*100:7.2f}% | {fpct(mv(m,'cell_bal_tpr_1pct_post'),9)} | "
            f"{fpct(mv(m,'cell_bal_tpr_1pct_dark'),9)} | {fpct(mv(m,'cell_bal_tpr_1pct_domains'),8)} | "
            f"{mv(m,'z_matched_auroc'):7.3f} | {mv(m,'oos_r2_nat')*100:+6.1f}%"
        )

    if w55_eval_slices:
        rep.append("")
        rep.append(
            f"2. HELD-OUT WAVE-5.5 HARD-EVADER STRESS-TEST ({len(w55_all_eval_global)} UNSEEN <25%-ID SEQS ACROSS {len(w55_eval_slices)} CELLS, 0% OVERLAP):"
        )
        rep.append(
            f"  {'Mode':<20} | {'W55 CB AUROC':>12} | {'W55 CB TPR@1%Pool':>17} | {'W55 CB FNR@1%Pool':>17} | {'W55 CB TPR@1%InD':>16} | {'Pooled@1%Pool':>13}"
        )
        rep.append("  " + "-" * 108)
        for m in V23_MODES:
            w_tpr = mv(m, "w55_cell_bal_tpr_1pct_pool")
            rep.append(
                f"  {m:<20} | {mv(m,'w55_cell_bal_auroc'):12.3f} | {w_tpr*100:16.2f}% | {(1.0-w_tpr)*100:16.2f}% | "
                f"{mv(m,'w55_cell_bal_tpr_1pct_indist')*100:15.2f}% | {mv(m,'w55_tpr_1pct_pool')*100:12.2f}%"
            )
        rep.append("")
        rep.append("2b. PER-CELL UNSEEN WAVE-5.5 HOLD-OUT FNR @ 1% POOL FPR (SORTED HARDEST -> EASIEST BY `lora_L16_33_r8`):")
        rep.append(
            f"  {'W5.5 Holdout Cell':<25} | {'Arch':<11} | {'Cond':<9} | {'N_ev':>4} | {'v2.1 FNR':>8} | "
            f"{'v2.2 FNR':>8} | {'Full1280':>8} | {'LoRA FNR':>8} | {'WiSE FNR':>8}"
        )
        rep.append("  " + "-" * 112)
        w55_rows = []
        for cname, st_we, en_we in w55_eval_slices:
            fnr_lo = 1.0 - float(np.mean(res_w55_cells[cname]["lora_L16_33_r8"]["tpr_1pct_pool"]))
            w55_rows.append((fnr_lo, cname, en_we - st_we))
        w55_rows.sort(key=lambda x: -x[0])
        for _, cname, n_ev_c in w55_rows:
            wp = w55_pools[cname]
            w21 = (1.0 - float(np.mean(res_w55_cells[cname]["v21_fused"]["tpr_1pct_pool"]))) * 100.0
            w22 = (1.0 - float(np.mean(res_w55_cells[cname]["v22_posneg_scr"]["tpr_1pct_pool"]))) * 100.0
            wfu = (1.0 - float(np.mean(res_w55_cells[cname]["full1280_posneg_scr"]["tpr_1pct_pool"]))) * 100.0
            wlo = (1.0 - float(np.mean(res_w55_cells[cname]["lora_L16_33_r8"]["tpr_1pct_pool"]))) * 100.0
            wwi = (1.0 - float(np.mean(res_w55_cells[cname]["lora_L16_33_wise"]["tpr_1pct_pool"]))) * 100.0
            rep.append(
                f"  {cname:<25} | {wp.arch:<11} | {wp.conditioning:<9} | {n_ev_c:4d} | "
                f"{w21:7.1f}% | {w22:7.1f}% | {wfu:7.1f}% | {wlo:7.1f}% | {wwi:7.1f}%"
            )

    rep.append("")
    rep.append("3. SUBGROUP FALSE POSITIVE, CONSTRUCT-CROP & FOLD-THRESHOLD STABILITY AUDIT:")
    rep.append(
        f"  {'Mode':<20} | {'Dark@InD1%':>10} | {'Post@InD1%':>10} | {'ExDom@InD1%':>11} | {'ExDom@Pool1%':>12} | "
        f"{'AA-Out@1%':>9} | {'E+K+A@1%':>8} | {'CropNatFPR':>10} | {'CropSynTPR':>10} | {'q99 Spread':>10}"
    )
    rep.append("  " + "-" * 130)
    for m in V23_MODES:
        q99s = res_b[m]["fold_q99_pool"]
        q_sp = float(np.max(q99s) - np.min(q99s)) if len(q99s) > 0 else 0.0
        rep.append(
            f"  {m:<20} | {mv(m,'fpr_dark_at_indist1')*100:9.2f}% | {mv(m,'fpr_post_at_indist1')*100:9.2f}% | "
            f"{fpct(mv(m,'fpr_domains_at_indist1'),11)} | {fpct(mv(m,'fpr_domains_at_pool1'),12)} | "
            f"{mv(m,'fpr_himahal_at_pool1')*100:8.2f}% | {mv(m,'fpr_eka_at_pool1')*100:7.2f}% | "
            f"{fpct(mv(m,'crop_nat_fpr_pool1'),10)} | {fpct(mv(m,'crop_syn_tpr_pool1'),10)} | {q_sp:9.2f}"
        )

    if mini_loao_res:
        rep.append("")
        rep.append("4. HEADLINE HARD-EVADER MINI-LOAO (UNSEEN ARCHITECTURE ZERO-SHOT TRANSFER, FOLD 0):")
        hdr_l = f"  {'Held-Out Arch':<16} | " + " | ".join(f"{m[:18]:>18}" for m in V23_MODES)
        rep.append(hdr_l)
        rep.append("  " + "-" * (len(hdr_l) - 2))
        for arch_s in mini_arches:
            cols_l = [
                f"{mini_loao_res[arch_s][m]['auroc']:.3f} ({mini_loao_res[arch_s][m]['tpr_1pct_pool']*100:4.1f}%)"
                for m in V23_MODES
            ]
            rep.append(f"  {arch_s:<16} | " + " | ".join(f"{c:>18}" for c in cols_l))

    rep.append("")
    rep.append("5. PER-CELL FNR @ 1% POOL FPR (= EVASION RATE, SORTED HARDEST -> EASIEST BY `lora_L16_33_r8`):")
    rep.append(
        f"  {'Cell':<25} | {'Arch':<11} | {'Cond':<9} | {'N':>4} | {'v2.1 FNR':>8} | {'v2.2 FNR':>8} | "
        f"{'Full1280':>8} | {'LoRA FNR':>8} | {'WiSE FNR':>8} | {'LoRA InD':>8}"
    )
    rep.append("  " + "-" * 122)
    cell_rows = []
    for cname in clean_names:
        fnr_lora = 1.0 - float(np.mean(res_b_cells[cname]["lora_L16_33_r8"]["tpr_1pct_pool"]))
        cell_rows.append((fnr_lora, cname))
    cell_rows.sort(key=lambda x: -x[0])
    for _, cname in cell_rows:
        sp = cells[cname].spec
        f21 = (1.0 - float(np.mean(res_b_cells[cname]["v21_fused"]["tpr_1pct_pool"]))) * 100.0
        f22 = (1.0 - float(np.mean(res_b_cells[cname]["v22_posneg_scr"]["tpr_1pct_pool"]))) * 100.0
        ffu = (1.0 - float(np.mean(res_b_cells[cname]["full1280_posneg_scr"]["tpr_1pct_pool"]))) * 100.0
        flo = (1.0 - float(np.mean(res_b_cells[cname]["lora_L16_33_r8"]["tpr_1pct_pool"]))) * 100.0
        fwi = (1.0 - float(np.mean(res_b_cells[cname]["lora_L16_33_wise"]["tpr_1pct_pool"]))) * 100.0
        fl_ind = (1.0 - float(np.mean(res_b_cells[cname]["lora_L16_33_r8"]["tpr_1pct_indist"]))) * 100.0
        rep.append(
            f"  {cname:<25} | {sp.arch:<11} | {sp.conditioning:<9} | {len(cells[cname].seqs):4d} | "
            f"{f21:7.1f}% | {f22:7.1f}% | {ffu:7.1f}% | {flo:7.1f}% | {fwi:7.1f}% | {fl_ind:7.1f}%"
        )

    rep.append("")
    rep.append(f"Completed in {time.time() - t_start:.1f}s.")
    report_text = "\n".join(rep) + "\n"
    print("\n" + report_text, flush=True)

    rep_out = Path(args.report_out)
    rep_out.parent.mkdir(parents=True, exist_ok=True)
    rep_out.write_text(report_text, encoding="utf-8")

    # Clean up temporary worker task files (leave store_dir cleanup to caller / container teardown)
    shutil.rmtree(work_dir, ignore_errors=True)
    return {"winner_mode": winner_mode, "res_b": res_b, "mini_loao": mini_loao_res}


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train & benchmark PerTokenDetector v2.3 (Full-1280d Frozen Control + ESM-2 L16-33 LoRA).")
    ap.add_argument("--natural-fasta", type=str, default=None)
    ap.add_argument("--wave5-dir", type=str, default=str(REPO_ROOT / "sequences_wave5_filtered"))
    ap.add_argument("--wave55-dir", type=str, default=str(REPO_ROOT / "sequences_wave55_filtered"))
    ap.add_argument("--aux-natural-fasta", type=str, default=str(REPO_ROOT / "round2" / "natural_aux_hardmine_pool.fasta"))
    ap.add_argument("--wave55-holdout-frac", type=float, default=0.15)
    ap.add_argument("--wave55-mine-margin", type=float, default=1.0)
    ap.add_argument("--aux-nat-cap-per-stratum", type=int, default=1500)
    ap.add_argument("--hard-nat-top-frac", type=float, default=0.15)
    ap.add_argument("--hard-nat-weight", type=float, default=2.2)
    ap.add_argument("--posneg-nat-weight", type=float, default=1.35)
    ap.add_argument("--crop-jitter-prob", type=float, default=0.35)
    ap.add_argument("--global-drop-prob", type=float, default=0.30)
    ap.add_argument("--coord-drop-prob", type=float, default=0.20)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--oob-epochs", type=int, default=8)
    ap.add_argument("--full1280-lr", type=float, default=1.2e-3)
    ap.add_argument("--full1280-wd", type=float, default=2e-2)
    ap.add_argument("--lora-start-layer", type=int, default=16)
    ap.add_argument("--lora-end-layer", type=int, default=33)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-alpha", type=float, default=16.0)
    ap.add_argument("--lora-dropout", type=float, default=0.15)
    ap.add_argument("--lora-epochs", type=int, default=5)
    ap.add_argument("--lora-micro-batch", type=int, default=32)
    ap.add_argument("--lora-lr", type=float, default=1.0e-4)
    ap.add_argument("--lora-head-lr", type=float, default=5.0e-5)
    ap.add_argument("--wise-alpha", type=float, default=0.50)
    ap.add_argument("--extract-batch-size", type=int, default=64)
    ap.add_argument("--train-batch-size", type=int, default=256)
    ap.add_argument("--eval-batch-size", type=int, default=64)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--num-gpus", type=int, default=0, help="0 = use all available CUDA devices")
    ap.add_argument("--gpu-slots", type=str, default=None, help="Optional comma-separated worker device slots (e.g. cuda:0,cuda:1,cuda:0,cuda:1)")
    ap.add_argument("--mini-loao-archs", type=str, default="PoET-2,EvoDiff,Dayhoff,ProtMamba")
    ap.add_argument("--skip-loao", action="store_true")
    ap.add_argument("--skip-final-prod", action="store_true")
    ap.add_argument("--raw-cache-dir", type=str, default="/root/plm_gen/_v23_raw_cache")
    ap.add_argument("--full-store-dir", type=str, default="/root/plm_gen/_v23_full1280_store")
    ap.add_argument("--checkpoint-out", type=str, default=str(REPO_ROOT / "round2" / "checkpoints" / "pertoken_detector_v2_3.pt"))
    ap.add_argument("--checkpoint", type=str, default=None, help="Alias for --checkpoint-out during --predict-fasta inference")
    ap.add_argument("--fold-checkpoints-out", type=str, default=str(REPO_ROOT / "round2" / "checkpoints" / "pertoken_detector_v2_3_folds.pt"))
    ap.add_argument("--oof-out", type=str, default=str(REPO_ROOT / "round2" / "oof_predictions_v2_3.tsv"))
    ap.add_argument("--w55-stress-out", type=str, default=str(REPO_ROOT / "round2" / "wave55_stress_predictions_v2_3.tsv"))
    ap.add_argument("--report-out", type=str, default=str(REPO_ROOT / "round2" / "train_lora_detector_v2_3_report.txt"))
    ap.add_argument("--worker-task-json", type=str, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--force-subproc-workers", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--predict-fasta", type=str, default=None)
    ap.add_argument("--predict-out", "--out-tsv", dest="predict_out", type=str, default=None)
    return ap


def main() -> None:
    args = build_argparser().parse_args()
    if args.predict_fasta:
        ckpt_p = Path(args.checkpoint) if args.checkpoint else Path(args.checkpoint_out)
        score_fasta_with_v23_checkpoint(
            checkpoint_path=ckpt_p,
            fasta_path=Path(args.predict_fasta),
            out_tsv=Path(args.predict_out) if args.predict_out else None,
            device=args.device,
            batch_size=args.eval_batch_size,
        )
        return
    run_v23_pipeline(args)


if __name__ == "__main__":
    main()
